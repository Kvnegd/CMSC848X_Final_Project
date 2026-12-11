"""Authoritative job manifest for the 2x2 comparison across machines (docs/CAMGAME_AUDIT.md 10.10).

The manifest (``runs/camgame/jobs/manifest.json`` on the A5000 workstation; a copy travels with each transfer) lists
every training job once: family (G ours, V vanilla), role, seed, target cycle, the machine it is assigned to, its input
world-model checkpoint and sha256, its output directory and its status. A runner only ever launches jobs assigned to
its own machine. Completion is verified, never assumed from marker files: the run's metrics must reach the target
cycle, both arms must hold a loadable ``c<target>.pt`` (and ``final.pt``) of that cycle with the same shared world-model
hash, and, for 30-cycle Seekers, the saved replays must be at that cycle.

    python scripts/camgame/jobs.py init                 # write the manifest (refuses to overwrite)
    python scripts/camgame/jobs.py status               # verify every job from its files
    python scripts/camgame/jobs.py next --machine a5000 # print the next runnable job id for that machine (or nothing)
    python scripts/camgame/jobs.py set <job> key=value  # e.g. machine=a6000 gpu=1 status=running
    python scripts/camgame/jobs.py release <family>      # held jobs of a family (e.g. VR) become pending
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
import os as _os

# One scheduler directory per experiment (review round 2, RD-01): iteration 1 uses runs/camgame/jobs; the redesign
# runs with DC_JOBS_DIR=runs/camgame/jobs_r1, so neither runner can read or rewrite the other's manifest.
JOBS_DIR = ROOT / _os.environ.get("DC_JOBS_DIR", "runs/camgame/jobs")
MANIFEST = JOBS_DIR / "manifest.json"
EXPERIMENT = _os.environ.get("DC_EXPERIMENT", "iteration1")
WM = {("G", "seeker"): "runs/camgame/tracker_A/seeker_s0/ckpt_15000.pt", ("G", "hider"): "runs/camgame/tracker_A/hider_s0/ckpt_21000.pt",
      ("V", "seeker"): "runs/camgame/tracker_VA/seeker_s0/ckpt_15000.pt", ("V", "hider"): "runs/camgame/tracker_VA/hider_s0/ckpt_21000.pt"}
BLOCKS = {("G", "seeker"): "camgame recipe_v2 ent_1e3 cov_bonus exposure", ("G", "hider"): "camgame recipe_v2 ent_1e3 hider_exposure",
          ("V", "seeker"): "camgame recipe_v2 ent_1e3 cov_bonus exposure probe_belief",
          ("V", "hider"): "camgame recipe_v2 ent_1e3 hider_exposure probe_belief"}


def sha(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def job_id(fam: str, role: str, seed: int, target: int) -> str:
    return f"{fam}-{role}-s{seed}-c{target}"


WM2 = {("G2", "seeker"): "runs/camgame/tracker_B/seeker_s0/ckpt_21000.pt", ("G2", "hider"): "runs/camgame/tracker_B/hider_s0/ckpt_27000.pt",
       ("V2", "seeker"): "runs/camgame/tracker_VB/seeker_s0/ckpt_21000.pt", ("V2", "hider"): "runs/camgame/tracker_VB/hider_s0/ckpt_27000.pt"}


# Redesign (docs/REDESIGN_PLAN.md): open maps, 150 s rounds, 8 s freeze; data runs/camgame/chases/r1; world models from
# scratch (18k updates); two conditions: ours (GR, belief-reading actor) and vanilla Dreamer (VR, uniform-grid actor).
WM_R = {("GR", "seeker"): "runs/camgame/tracker_R/seeker_s0/ckpt_18000.pt", ("GR", "hider"): "runs/camgame/tracker_R/hider_s0/ckpt_18000.pt",
        ("VR", "seeker"): "runs/camgame/tracker_VR/seeker_s0/ckpt_18000.pt", ("VR", "hider"): "runs/camgame/tracker_VR/hider_s0/ckpt_18000.pt"}
BLOCKS_R = {("GR", "seeker"): "camgame recipe_v3 ent_1e3 cov_bonus exposure", ("GR", "hider"): "camgame recipe_v3 ent_1e3 hider_exposure_r",
            ("VR", "seeker"): "camgame recipe_v3 ent_1e3 cov_bonus exposure probe_belief",
            ("VR", "hider"): "camgame recipe_v3 ent_1e3 hider_exposure_r probe_belief"}


TRACKER_CFG = {"GR": "camgame exposure", "VR": "camgame probe_belief exposure"}
TRACKER_UPDATES = 18000


def HELD_STATUS(fam: str, kind: str = "matched") -> str:
    """Kevin 2026-12-08: all four world models train at once on the A6000 machine (ours first); the vanilla (VR) policy
    jobs are held until he releases them after the first round of analysis of ours (``redesign.sh release VR``). Their
    recipe and budget are already fixed here and do not change."""
    return "held" if fam == "VR" and kind == "matched" else "pending"


def release(family: str) -> None:
    """Make every held job of ``family`` pending, so the running runners pick it up (Kevin's decision only)."""
    with _Lock():
        m = load()
        n = 0
        for j in m["jobs"]:
            if j.get("family") == family and j["status"] == "held":
                j["status"] = "pending"
                j["released"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                n += 1
        save(m)
    print(f"released {n} held {family} jobs")


def init_redesign() -> None:
    """Redesign manifest (docs/REDESIGN_PLAN.md): 4 world-model jobs (tracker kind) and 18 policy jobs. Allocation
    (Kevin 2026-12-08): the A6000 machine trains every world model and the Seeker runs; the A5000 the Hider runs
    (it receives the two Hider world models from the A6000 machine)."""
    if EXPERIMENT != "redesign_r1" or JOBS_DIR.name != "jobs_r1":
        raise SystemExit("init-redesign needs DC_JOBS_DIR=runs/camgame/jobs_r1 and DC_EXPERIMENT=redesign_r1 (scripts/camgame/redesign.sh)")
    if MANIFEST.exists():
        raise SystemExit(f"{MANIFEST} exists")
    jobs = []
    for fam in ("GR", "VR"):  # ours' two world models first (the runner keeps this order among world models)
        for role in ("hider", "seeker"):
            out = f"runs/camgame/{'tracker_R' if fam == 'GR' else 'tracker_VR'}/{role}_s0"
            jobs.append({"id": f"WM-{fam}-{role}", "kind": "tracker", "family": fam, "role": role, "seed": 0,
                         "logdir": out, "output": f"{out}/ckpt_{TRACKER_UPDATES}.pt", "output_sha256": None,
                         "updates": TRACKER_UPDATES, "configs": TRACKER_CFG[fam], "data": "runs/camgame/chases/r1",
                         "machine": "a6000", "gpu": None, "status": HELD_STATUS(fam, "tracker"), "depends_on": None})
    for fam in ("GR", "VR"):
        for seed in (0, 1, 2):
            for role in ("seeker", "hider"):
                for t in ((30, 60) if role == "seeker" else (30,)):
                    wm_job = f"WM-{fam}-{role}"
                    jobs.append({"id": job_id(fam, role, seed, t), "kind": "matched", "family": fam, "role": role, "seed": seed,
                                 "target_cycle": t, "resume_from": 30 if t == 60 else None,
                                 "depends_on": job_id(fam, role, seed, 30) if t == 60 else wm_job, "wm_job": wm_job,
                                 "configs": BLOCKS_R[(fam, role)], "wm": WM_R[(fam, role)], "wm_sha256": None,
                                 "logdir": f"runs/camgame/matched_{fam}/{role}/s{seed}", "eval_dir": f"runs/camgame/eval/matched_{fam}_c{t}",
                                 "data": "runs/camgame/chases/r1", "machine": "a6000" if role == "seeker" else "a5000",
                                 "gpu": None, "status": HELD_STATUS(fam), "arms": ["belief"] if fam == "GR" else ["prior"],
                                 "train_args": ["--envs", "8", "--updates-per-cycle", "188"],
                                 "final": role == "hider" or t == 60})
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    save({"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "design": "redesign r1", "experiment": "redesign_r1",
          "rules": {"round_steps": 750, "freeze_steps": 40, "openness": 1.0}, "jobs": jobs})


def init(iteration: int = 1) -> None:
    """Iteration 1: families G, V on the tracker_A / tracker_VA world models. Iteration 2 (audit 10.12): families G2,
    V2 on the retrained tracker_B / tracker_VB world models (same configs); the iteration-1 manifest is archived."""
    if MANIFEST.exists():
        if iteration == 2 and not (MANIFEST.parent / "manifest_iter1.json").exists():
            MANIFEST.rename(MANIFEST.parent / "manifest_iter1.json")
        else:
            raise SystemExit(f"{MANIFEST} exists")
    fams = ("G", "V") if iteration == 1 else ("G2", "V2")
    wm = WM if iteration == 1 else WM2
    jobs = []
    for fam in fams:
        for seed in (0, 1, 2):
            for role in ("seeker", "hider"):
                targets = (30, 60) if role == "seeker" else (30,)
                for t in targets:
                    jobs.append({"id": job_id(fam, role, seed, t), "family": fam, "role": role, "seed": seed, "target_cycle": t,
                                 "resume_from": 30 if t == 60 else None, "depends_on": job_id(fam, role, seed, 30) if t == 60 else None,
                                 "configs": BLOCKS[(fam[0], role)], "wm": wm[(fam, role)], "wm_sha256": sha(ROOT / wm[(fam, role)]),
                                 "logdir": f"runs/camgame/matched_{fam}/{role}/s{seed}",
                                 "eval_dir": f"runs/camgame/eval/matched_{fam}_c{t}", "machine": None, "gpu": None, "status": "pending",
                                 # iteration 2 (audit 10.13): one actor per run; ours reads the belief, vanilla the uniform grid;
                                 # 8 rounds and 113 world-model + 113 actor updates per cycle, as each arm of an iteration-1 pair
                                 "arms": ["belief", "prior"] if iteration == 1 else (["belief"] if fam == "G2" else ["prior"]),
                                 "train_args": [] if iteration == 1 else ["--envs", "8", "--updates-per-cycle", "113"]})
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "jobs": jobs}, indent=1))


def load() -> dict:
    m = json.loads(MANIFEST.read_text())
    if m.get("experiment", "iteration1") != EXPERIMENT:
        raise SystemExit(f"{MANIFEST} belongs to experiment {m.get('experiment', 'iteration1')!r}, this process to {EXPERIMENT!r}")
    from hideseek.camgame import constants as C

    rules = m.get("rules", {"round_steps": 450, "freeze_steps": 25})  # iteration-1 manifests predate the field
    if (rules["round_steps"], rules["freeze_steps"]) != (C.ROUND_STEPS, C.FREEZE_STEPS):  # review round 3, RD-01B
        raise SystemExit(f"{MANIFEST} expects {rules['round_steps']}-step rounds and a {rules['freeze_steps']}-step freeze; "
                         f"this checkout plays {C.ROUND_STEPS} and {C.FREEZE_STEPS}")
    return m


def save(m: dict) -> None:
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=1))
    tmp.replace(MANIFEST)


class _Lock:
    """Exclusive per-experiment lock around every read-modify-write of the manifest (review round 3, RD-17)."""

    def __enter__(self):
        import fcntl

        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(MANIFEST.with_suffix(".lock"), "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl

        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def verify_tracker(job: dict) -> tuple[bool, str]:
    """A world-model job is done when its output checkpoint loads, holds the planned number of updates, and its run
    metadata names the role, the supervision family and the validated data (review round 3, RD-07)."""
    import torch

    out = ROOT / job["output"]
    meta_p = out.parent / "run_meta.json"
    if not out.exists() or not meta_p.exists():
        return False, "no checkpoint or metadata"
    try:
        c = torch.load(out, map_location="cpu", weights_only=False)
    except Exception as e:
        return False, f"checkpoint does not load ({type(e).__name__})"
    meta = json.loads(meta_p.read_text())
    want_grad = "probe_belief" not in job["configs"]
    checks = {"updates": int(c.get("updates", -1)) == job["updates"], "role": meta.get("role") == job["role"],
              "belief_grad": bool(meta["config"].get("belief_grad", True)) == want_grad,
              "data": str(meta.get("data")) == job["data"]}
    bad = [k for k, ok in checks.items() if not ok]
    return (not bad), ("verified" if not bad else f"mismatch: {bad}")


def verify(job: dict) -> tuple[bool, str]:
    """Is the job's target complete on disk? World models: :func:`verify_tracker`. Policies: metrics, every arm's
    checkpoint of the target cycle with one shared world-model hash and, for a resume boundary, the published
    snapshot of that cycle (review round 3, RD-04)."""
    import torch

    if job.get("kind") == "tracker":
        return verify_tracker(job)
    L = ROOT / job["logdir"]
    t = job["target_cycle"]
    mp = L / "metrics.jsonl"
    if not mp.exists():
        return False, "no metrics"
    last = 0
    for line in open(mp):
        try:
            last = max(last, json.loads(line)["cycle"])
        except Exception:
            pass
    if last < t:
        return False, f"metrics at cycle {last}"
    digests = set()
    for arm in job.get("arms", ["belief", "prior"]):
        ck = L / arm / f"c{t}.pt"
        if not ck.exists():
            return False, f"{arm}/c{t}.pt missing"
        try:
            c = torch.load(ck, map_location="cpu", weights_only=False)
        except Exception as e:  # truncated or being written
            return False, f"{arm}/c{t}.pt does not load ({type(e).__name__})"
        if int(c.get("cycle", -1)) != t:
            return False, f"{arm}/c{t}.pt holds cycle {c.get('cycle')}"
        digests.add(c.get("wm_sha256"))
        if job.get("kind") == "matched" and job["role"] == "seeker" and t == 30:
            snap = L / "snapshot_c30.json"
            if not snap.exists():
                return False, "no published cycle-30 snapshot"
        elif job["role"] == "seeker" and t == 30:
            rc = L / arm / "replay_cycle.json"
            st = L / arm / "replay.npz.state.pkl"
            if not (rc.exists() and st.exists() and (L / arm / "replay.npz").exists()):
                return False, f"{arm} replay files missing"
            if json.loads(rc.read_text())["cycle"] < 30:
                return False, f"{arm} replay at cycle {json.loads(rc.read_text())['cycle']}"
    if len(digests) != 1:
        return False, f"arms hold different world models {digests}"
    return True, f"cycle {t} complete (wm {next(iter(digests))[:12]})"


def status() -> None:
    """Read-only: the recorded status of every job and what its files show (review round 3, RD-17)."""
    for j in load()["jobs"]:
        ok, why = verify(j)
        print(f"{j['id']:18s} {str(j.get('machine')):6s} gpu={str(j.get('gpu')):4s} {j['status']:9s} files: {why}")


def block_dependents() -> list[str]:
    """Mark pending jobs whose prerequisite failed as blocked (terminal) and return their ids (review RD-16)."""
    with _Lock():
        return _block_dependents()


def _block_dependents() -> list[str]:
    m = load()
    failed = {j["id"] for j in m["jobs"] if j["status"] in ("failed", "blocked")}
    out = []
    for j in m["jobs"]:
        if j["status"] == "pending" and j.get("depends_on") in failed:
            j["status"] = "blocked"
            j["blocked_by"] = j["depends_on"]
            out.append(j["id"])
    if out:
        save(m)
    return out


def dependency_done(m: dict, dep_id: str) -> bool:
    """A prerequisite is done when recorded so, or when its files verify (a world model produced on another machine
    and copied here). Verifying it here also records its output digest (review round 3, RD-07)."""
    dep = next(j for j in m["jobs"] if j["id"] == dep_id)
    if dep["status"] == "done":
        return True
    ok, _ = verify(dep)
    if ok:
        with _Lock():
            m2 = load()
            d2 = next(j for j in m2["jobs"] if j["id"] == dep_id)
            d2["status"] = "done"
            if d2.get("kind") == "tracker":
                d2["output_sha256"] = sha(ROOT / d2["output"])
                for j in m2["jobs"]:
                    if j.get("wm_job") == dep_id and j.get("wm_sha256") is None:
                        j["wm_sha256"] = d2["output_sha256"]
            save(m2)
    return ok


def next_job(machine: str) -> None:
    m = load()
    done = {j["id"] for j in m["jobs"] if j["status"] == "done"}
    for j in m["jobs"]:
        if j["machine"] != machine or j["status"] not in ("pending",):
            continue
        if j["depends_on"] and j["depends_on"] not in done:
            continue
        print(j["id"])
        return


def set_fields(jid: str, kv: list[str]) -> None:
    with _Lock():
        _set_fields(jid, kv)


def _set_fields(jid: str, kv: list[str]) -> None:
    m = load()
    js = [j for j in m["jobs"] if j["id"] == jid]
    if len(js) != 1:
        raise SystemExit(f"no job {jid}")
    for item in kv:
        k, v = item.split("=", 1)
        js[0][k] = None if v == "None" else (int(v) if v.isdigit() else v)
    js[0]["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save(m)


def get(jid: str, key: str) -> None:
    print(next(j for j in load()["jobs"] if j["id"] == jid)[key])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "init-redesign":
        init_redesign()
    elif cmd == "init":
        init(int(sys.argv[sys.argv.index("--iter") + 1]) if "--iter" in sys.argv else 1)
    elif cmd == "status":
        status()
    elif cmd == "next":
        next_job(sys.argv[sys.argv.index("--machine") + 1])
    elif cmd == "release":
        release(sys.argv[2])
    elif cmd == "set":
        set_fields(sys.argv[2], sys.argv[3:])
    elif cmd == "get":
        get(sys.argv[2], sys.argv[3])
    elif cmd == "verify":
        print(*verify(next(j for j in load()["jobs"] if j["id"] == sys.argv[2])))
