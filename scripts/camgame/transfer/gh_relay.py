"""Results relay between the two workstations through a DRAFT release of the team's private GitHub repository
(gcrisolo/cmsc848x-hide-and-seek, Gavin's; Kevin 2026-12-08; override with $DC_RELAY_REPO): the A6000 machine publishes every finished job and every new evaluation as a release asset; Kevin's
machine fetches, verifies and unpacks them as they come. A draft release is visible only to accounts with write access.

    publish  (A6000 machine)  python scripts/camgame/transfer/gh_relay.py publish --machine a6000 [--every 300]
    fetch    (Kevin's A5000)  python scripts/camgame/transfer/gh_relay.py fetch [--every 180]
    selftest (either)         python scripts/camgame/transfer/gh_relay.py selftest
    upload   (either)         python scripts/camgame/transfer/gh_relay.py upload FILE --name NAME   (split above 1.9 GB)
    download (either)         python scripts/camgame/transfer/gh_relay.py download NAME DEST         (joins, checks)

The fetcher only unpacks redesign units (WM-*, GR-*, VR-*, evals-*, status-*); other assets (the transfer file,
iteration-1 results) are moved only by explicit upload / download.

Units (one asset each, never re-uploaded under the same name):
  - a world-model job (kind tracker) as soon as it is done: its final checkpoint, run_meta.json, metrics, log, eval/;
  - a policy job as soon as it is done: metrics, logs, run metadata, snapshot records and its c<target>.pt;
  - evals-<n>.tgz: every evaluation / diagnosis JSON written since the previous one;
  - status-<machine>.json: the machine's manifest and the tail of its runner log (replaced on every pass).
Each asset's label holds its sha256; the fetcher refuses an asset whose bytes do not match, extracts only regular
files under runs/camgame/, never overwrites a different existing file, and moves checkpoints in before run_meta.json
so a runner never sees a half-written world model. The token comes from $GH_TOKEN, else from the file named by
$GH_TOKEN_FILE, else from `gh auth token`, else from git's credential store; it is never printed.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import time
import re
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parents[3]
os.environ.setdefault("DC_JOBS_DIR", "runs/camgame/jobs_r1")
os.environ.setdefault("DC_EXPERIMENT", "redesign_r1")
REPO = os.environ.get("DC_RELAY_REPO", "gcrisolo/cmsc848x-hide-and-seek")
RELEASE = "r1-results"
STATE = ROOT / "runs/camgame/jobs_r1/relay"
UNIT = re.compile(r"^((WM|GR|VR)-[A-Za-z0-9-]+\.tgz|evals-[a-z0-9]+-\d+\.tgz|status-[a-z0-9]+\.json)$")
PART = 1900 * 1024 * 1024
EVAL_GLOBS = ["runs/camgame/eval/matched_*R_c*/*.json", "runs/camgame/eval/curves_*R/*.json",
              "runs/camgame/diagnosis/stage_r1/*.json", "runs/camgame/diagnosis/matched_*R_c*/*.json"]


def log(msg: str) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%m-%d %H:%M')} {msg}"
    print(line, flush=True)
    with open(STATE / "relay.log", "a") as f:
        f.write(line + "\n")


def token() -> str:
    if os.environ.get("GH_TOKEN"):
        return os.environ["GH_TOKEN"].strip()
    if os.environ.get("GH_TOKEN_FILE"):
        return pathlib.Path(os.environ["GH_TOKEN_FILE"]).expanduser().read_text().strip()
    if shutil.which("gh"):
        r = subprocess.run(["gh", "auth", "token", "--hostname", "github.com"], capture_output=True, text=True, timeout=20)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    out = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n", capture_output=True,
                         text=True, timeout=20).stdout
    for line in out.splitlines():
        if line.startswith("password="):
            return line.split("=", 1)[1]
    raise SystemExit("no GitHub token: set GH_TOKEN or GH_TOKEN_FILE")


def api(method: str, path: str, body=None, host: str = "api.github.com", headers: dict | None = None,
        length: int | None = None, follow: bool = True):
    """One HTTPS request; returns (status, headers, bytes). ``body`` may be bytes, a dict (JSON) or a file object."""
    h = {"Authorization": f"Bearer {token()}", "Accept": "application/vnd.github+json", "User-Agent": "dc-relay",
         "X-GitHub-Api-Version": "2022-11-28", **(headers or {})}
    if isinstance(body, dict):
        body = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    if isinstance(body, bytes):
        h["Content-Length"] = str(len(body))
    elif body is not None:
        h["Content-Length"] = str(length)
    c = http.client.HTTPSConnection(host, timeout=600)
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    data = r.read()
    if follow and r.status in (301, 302, 307) and r.getheader("Location"):
        u = urllib.parse.urlparse(r.getheader("Location"))
        c2 = http.client.HTTPSConnection(u.netloc, timeout=600)  # signed storage URL: no Authorization header
        c2.request("GET", u.path + ("?" + u.query if u.query else ""), headers={"User-Agent": "dc-relay"})
        r2 = c2.getresponse()
        return r2.status, dict(r2.getheaders()), r2.read()
    return r.status, dict(r.getheaders()), data


def release(create: bool = False) -> dict:
    st, _, data = api("GET", f"/repos/{REPO}/releases?per_page=100")
    if st != 200:
        raise SystemExit(f"cannot list releases of {REPO}: HTTP {st}")
    for rel in json.loads(data):
        if rel["name"] == RELEASE:
            return rel
    if not create:
        raise SystemExit(f"no draft release named {RELEASE} in {REPO} (Kevin creates it; no access with this token?)")
    st, _, data = api("POST", f"/repos/{REPO}/releases", {"tag_name": f"{RELEASE}-draft", "name": RELEASE, "draft": True,
                                                          "body": "DreamCatcher redesign results relay (draft; never published)."})
    if st != 201:
        raise SystemExit(f"cannot create the draft release: HTTP {st} {data[:200]!r}")
    return json.loads(data)


def assets(rel: dict) -> dict[str, dict]:
    out, page = {}, 1
    while True:
        st, _, data = api("GET", f"/repos/{REPO}/releases/{rel['id']}/assets?per_page=100&page={page}")
        if st != 200:
            raise RuntimeError(f"assets HTTP {st}")
        got = json.loads(data)
        out.update({a["name"]: a for a in got})
        if len(got) < 100:
            return out
        page += 1


def sha_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def upload(rel: dict, path: pathlib.Path, name: str, existing: dict) -> None:
    if name in existing:  # a re-pass of a replaced unit (status) or an interrupted upload
        api("DELETE", f"/repos/{REPO}/releases/assets/{existing[name]['id']}")
    digest = sha_file(path)
    q = urllib.parse.urlencode({"name": name, "label": f"sha256 {digest}"})
    with open(path, "rb") as f:
        st, _, data = api("POST", f"/repos/{REPO}/releases/{rel['id']}/assets?{q}", f, host="uploads.github.com",
                          headers={"Content-Type": "application/octet-stream"}, length=path.stat().st_size)
    if st != 201:
        raise RuntimeError(f"upload {name}: HTTP {st} {data[:200]!r}")


# ---------------------------------------------------------------- publish (A6000 machine)

def job_files(j: dict) -> list[pathlib.Path]:
    L = ROOT / j["logdir"]
    if j.get("kind") == "tracker":
        fs = [ROOT / j["output"], L / "run_meta.json", L / "metrics.jsonl", L / "train.log", L / "exit_code"]
        fs += sorted((L / "eval").rglob("*")) if (L / "eval").exists() else []
    else:
        t = j["target_cycle"]
        fs = [L / n for n in ("metrics.jsonl", "exit_code")] + sorted(L.glob("train*.log")) + sorted(L.glob("run_meta*.json")) \
            + sorted(L.glob(f"snapshot_c{t}.json"))
        for arm in j.get("arms", ["belief"]):
            fs += [L / arm / f"c{t}.pt"] + sorted((L / arm).glob("run_meta*.json"))
    return [f for f in fs if f.is_file()]


def make_tgz(files: list[pathlib.Path], out: pathlib.Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    with tarfile.open(tmp, "w:gz", compresslevel=1) as t:
        for f in files:
            t.add(f, arcname=str(f.relative_to(ROOT)), recursive=False)
    tmp.replace(out)


def publish_pass(machine: str) -> bool:
    sys.path.insert(0, str(ROOT / "scripts/camgame"))
    import jobs as J

    state_p = STATE / "published.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {"units": [], "eval_files": [], "evals_n": 0}
    rel = release()
    have = assets(rel)
    out_dir = STATE / "outbox"
    m = J.load()
    mine = [j for j in m["jobs"] if j.get("machine") == machine]
    for j in mine:
        name = f"{j['id']}.tgz"
        if j["status"] != "done" or name in state["units"]:
            continue
        ok, why = J.verify(j)
        if not ok:
            log(f"{j['id']} recorded done but does not verify ({why}); not published")
            continue
        p = out_dir / name
        make_tgz(job_files(j), p)
        upload(rel, p, name, have)
        state["units"].append(name)
        state_p.write_text(json.dumps(state, indent=1))
        p.unlink()
        log(f"published {name}")
    new = []
    for g in EVAL_GLOBS:
        for f in sorted(ROOT.glob(g)):
            rel_f = str(f.relative_to(ROOT))
            if rel_f in state["eval_files"] or f.stat().st_size == 0 or f.with_suffix(".running").exists():
                continue
            new.append(f)
    if new:
        state["evals_n"] += 1
        name = f"evals-{machine}-{state['evals_n']:03d}.tgz"
        p = out_dir / name
        make_tgz(new, p)
        upload(rel, p, name, have)
        state["eval_files"] += [str(f.relative_to(ROOT)) for f in new]
        state_p.write_text(json.dumps(state, indent=1))
        p.unlink()
        log(f"published {name} ({len(new)} evaluation files)")
    runner_log = J.JOBS_DIR / "runner.log"
    status = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "machine": machine,
              "jobs": [{k: j.get(k) for k in ("id", "status", "gpu", "updated")} for j in mine],
              "runner_log_tail": runner_log.read_text().splitlines()[-25:] if runner_log.exists() else []}
    p = out_dir / f"status-{machine}.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(status, indent=1))
    upload(rel, p, p.name, assets(rel))
    terminal = all(j["status"] in ("done", "failed", "blocked", "superseded") for j in mine)
    return terminal and all(f"{j['id']}.tgz" in state["units"] for j in mine if j["status"] == "done")


# ---------------------------------------------------------------- fetch (Kevin's machine)

def grown(old: pathlib.Path, new: pathlib.Path) -> bool:
    """True when ``new`` starts with the whole content of ``old`` (an append-only file that kept growing)."""
    n = old.stat().st_size
    if new.stat().st_size < n:
        return False
    with open(old, "rb") as a, open(new, "rb") as b:
        while True:
            x = a.read(1 << 20)
            if not x:
                return True
            if b.read(len(x)) != x:
                return False


def safe_extract(tgz: pathlib.Path) -> list[str]:
    """Regular files under runs/camgame/ only; identical existing files are skipped, an append-only file that grew (or a
    run's replaced train.log) is updated, any other different file is kept and reported."""
    stage = STATE / "staging" / tgz.stem
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    moved, conflicts = [], []
    with tarfile.open(tgz, "r:gz") as t:
        members = t.getmembers()
        for mem in members:
            p = pathlib.PurePosixPath(mem.name)
            if not mem.isfile() or p.is_absolute() or ".." in p.parts or p.parts[:2] != ("runs", "camgame") \
                    or p.parts[2] in ("jobs", "jobs_r1"):
                raise RuntimeError(f"{tgz.name}: refusing member {mem.name}")
        for mem in members:
            src = t.extractfile(mem)
            dst = stage / mem.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(dst, "wb") as f:
                shutil.copyfileobj(src, f)
    files = sorted((f for f in stage.rglob("*") if f.is_file()), key=lambda f: f.name == "run_meta.json")
    for f in files:
        rel_f = f.relative_to(stage)
        dst = ROOT / rel_f
        if dst.exists():
            if sha_file(dst) == sha_file(f):
                continue
            if not grown(dst, f) and dst.name != "train.log":
                conflicts.append(str(rel_f))
                continue
            # a resumed run's append-only files (metrics.jsonl grows; train.log is replaced, its predecessor travels
            # as train_before_*.log): take the newer copy
            os.replace(f, dst)
            moved.append(str(rel_f))
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(f, dst)
        moved.append(str(rel_f))
    shutil.rmtree(stage, ignore_errors=True)
    if conflicts:
        log(f"{tgz.name}: kept {len(conflicts)} existing different files: {conflicts[:5]}")
    return moved


def fetch_pass() -> None:
    state_p = STATE / "fetched.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {"assets": {}}
    rel = release()
    inbox = ROOT / "runs/camgame/transfer/incoming_r1"
    inbox.mkdir(parents=True, exist_ok=True)
    for name, a in sorted(assets(rel).items()):
        if a["state"] != "uploaded" or not UNIT.match(name):
            continue
        is_status = name.startswith("status-")
        if not is_status and name in state["assets"]:
            continue
        if is_status and state["assets"].get(name) == a["updated_at"]:
            continue
        st, _, data = api("GET", f"/repos/{REPO}/releases/assets/{a['id']}", headers={"Accept": "application/octet-stream"})
        if st != 200:
            log(f"download {name}: HTTP {st}")
            continue
        want = (a.get("label") or "").removeprefix("sha256 ").strip()
        got = hashlib.sha256(data).hexdigest()
        if want != got:
            log(f"{name}: sha256 mismatch (label {want[:12]}, bytes {got[:12]}); not used")
            continue
        p = inbox / name
        p.write_bytes(data)
        if is_status:
            s = json.loads(data)
            counts = {}
            for j in s["jobs"]:
                counts[j["status"]] = counts.get(j["status"], 0) + 1
            log(f"{name} at {s['time']}: {counts}; runner: {s['runner_log_tail'][-1] if s['runner_log_tail'] else '-'}")
            state["assets"][name] = a["updated_at"]
        else:
            moved = safe_extract(p)
            log(f"fetched {name} (sha256 ok): {len(moved)} new files")
            state["assets"][name] = got
        state_p.write_text(json.dumps(state, indent=1))


def upload_file(path: pathlib.Path, name: str) -> None:
    """One asset, or NAME.part00, NAME.part01, ... of at most 1.9 GB each (GitHub's limit is 2 GiB per asset)."""
    rel = release()
    size = path.stat().st_size
    if size <= PART:
        upload(rel, path, name, assets(rel))
        print(f"uploaded {name} ({size} bytes, sha256 {sha_file(path)})")
        return
    tmp = STATE / "outbox" / "parts"
    tmp.mkdir(parents=True, exist_ok=True)
    with open(path, "rb") as f:
        k = 0
        while True:
            part = tmp / f"{name}.part{k:02d}"
            with open(part, "wb") as g:
                left = PART
                while left and (b := f.read(min(left, 1 << 22))):
                    g.write(b)
                    left -= len(b)
            if part.stat().st_size == 0:
                part.unlink()
                break
            upload(rel, part, part.name, assets(rel))
            print(f"uploaded {part.name}", flush=True)
            part.unlink()
            k += 1
    print(f"uploaded {name} in {k} parts ({size} bytes, whole-file sha256 {sha_file(path)})")


def download_file(name: str, dest: pathlib.Path) -> None:
    have = assets(release())
    names = [name] if name in have else sorted(n for n in have if n.startswith(name + ".part"))
    if not names:
        raise SystemExit(f"no asset {name}")
    tmp = dest.with_name(dest.name + ".download")
    with open(tmp, "wb") as out:
        for n in names:
            a = have[n]
            st, _, data = api("GET", f"/repos/{REPO}/releases/assets/{a['id']}", headers={"Accept": "application/octet-stream"})
            if st != 200 or hashlib.sha256(data).hexdigest() != (a.get("label") or "").removeprefix("sha256 ").strip():
                raise SystemExit(f"{n}: HTTP {st} or sha256 mismatch")
            out.write(data)
            print(f"downloaded {n} (sha256 ok)", flush=True)
    tmp.replace(dest)
    print(f"{dest}: {dest.stat().st_size} bytes, sha256 {sha_file(dest)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["publish", "fetch", "create-release", "selftest", "upload", "download"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--name", default="")
    ap.add_argument("--machine", default="a6000")
    ap.add_argument("--every", type=int, default=0, help="seconds between passes (0: one pass)")
    a = ap.parse_args()
    if a.cmd == "upload":
        p = pathlib.Path(a.args[0]).expanduser()
        upload_file(p, a.name or p.name)
        return
    if a.cmd == "download":
        download_file(a.args[0], pathlib.Path(a.args[1]).expanduser())
        return
    if a.cmd == "create-release":
        print(release(create=True)["html_url"])
        return
    if a.cmd == "selftest":
        rel = release()
        p = STATE / "outbox" / "selftest.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"relay self-test {time.time()}\n")
        name = f"selftest-{a.machine}.txt"
        upload(rel, p, name, assets(rel))
        got = assets(rel)[name]
        st, _, data = api("GET", f"/repos/{REPO}/releases/assets/{got['id']}", headers={"Accept": "application/octet-stream"})
        ok = st == 200 and hashlib.sha256(data).hexdigest() == got["label"].removeprefix("sha256 ")
        api("DELETE", f"/repos/{REPO}/releases/assets/{got['id']}")
        print("relay self-test", "OK (upload, download, sha256, delete)" if ok else f"FAILED (HTTP {st})")
        sys.exit(0 if ok else 1)
    while True:
        try:
            if a.cmd == "publish":
                if publish_pass(a.machine):
                    log("publish: every job of this machine is finished and published")
                    if not a.every:
                        return
            else:
                fetch_pass()
        except Exception as e:  # network or API trouble: log and try again next pass
            log(f"{a.cmd} pass failed: {type(e).__name__}: {e}")
        if not a.every:
            return
        time.sleep(a.every)


if __name__ == "__main__":
    main()
