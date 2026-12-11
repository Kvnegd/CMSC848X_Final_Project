"""Manifest-driven runner for one machine (docs/CAMGAME_AUDIT.md 10.10).

Launches only the jobs that ``runs/camgame/jobs/manifest.json`` assigns to ``--machine``, one training process per GPU
in ``--gpus`` (``CUDA_VISIBLE_DEVICES`` pinned), each matched pair in one process with its shared world model. A job
is done only when ``scripts/camgame/jobs.py`` verifies its target cycle on disk. Seekers run to 30 cycles, then a
separate 30->60 job resumes from the saved 30-cycle state (``--resume``; both arms' 30-cycle finals are kept as
``final_c30.pt``), the same procedure for every Seeker condition. A failed or killed run is retried once with
``--resume``, then marked failed. After a job is done, its evaluations run one at a time (host memory), into
directories named by budget and evaluating the ``c<target>.pt`` checkpoints (never a later ``final.pt``):

* test: 200 rounds against the scripted opponent on training and held-out maps, greedy and sampled ->
  ``runs/camgame/eval/matched_<fam>_c<target>/``;
* tracking: the shared world model on 100 ``v6/heldout_unseen`` rounds -> ``runs/camgame/diagnosis/matched_<fam>_c<target>/``;
* development curves: every kept checkpoint (c10, c20, ...) on the 40 development rounds, greedy (sampled at the target)
  and the shared world model on 50 ``v6/heldout`` rounds -> ``runs/camgame/eval/curves_<fam>/``.

    python scripts/camgame/run_jobs.py --machine a5000 --gpus 0
    python scripts/camgame/run_jobs.py --machine a6000 --gpus 0 1 --no-scope
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.camgame import jobs as J  # noqa: E402

PY = sys.executable


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M')} {msg}"
    print(line, flush=True)
    with open(J.JOBS_DIR / "runner.log", "a") as f:
        f.write(line + "\n")


def mem_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1048576
    return 0.0


def pgid_alive(L: pathlib.Path) -> bool:
    p = L / "run.pid"
    if not p.exists():
        return False
    return subprocess.run(["pgrep", "-g", p.read_text().strip()], capture_output=True).returncode == 0


def launch_tracker(job: dict, gpu: int, a) -> None:
    """A world-model job: train_tracker.py from scratch in a fresh directory (review round 3, RD-07)."""
    L = ROOT / job["logdir"]
    if L.exists() and any(L.glob("ckpt_*.pt")):
        raise SystemExit(f"{job['id']}: {L} already holds checkpoints; refusing to train into it")
    L.mkdir(parents=True, exist_ok=True)
    (L / "exit_code").unlink(missing_ok=True)
    cmd = ["python", "scripts/camgame/train_tracker.py", "--role", job["role"], "--data", job["data"], "--updates", str(job["updates"]),
           "--eval-every", "6000", "--eval-rounds", "100", "--no-unseen-eval", "--seed", str(job["seed"]),
           "--configs", *job["configs"].split(), "--logdir", job["logdir"]]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), DREAMCATCHER_GPU_FRACTION=str(a.gpu_fraction),
               DC_JOBS_DIR=str(J.JOBS_DIR.relative_to(ROOT)))
    pre = ["systemd-run", "--user", "--scope", "-q", "--collect", f"--unit=dc-job-{job['id']}-{int(time.time())}", "--"] if a.scope else []
    subprocess.run(pre + ["scripts/camgame/launch.sh", job["logdir"], *cmd], cwd=ROOT, env=env, check=True)
    J.set_fields(job["id"], ["status=running", f"gpu={gpu}", f"machine={a.machine}"])
    log(f"launched {job['id']} on gpu {gpu}: {' '.join(cmd[2:])}")


def launch(job: dict, gpu: int, resume: bool, a) -> None:
    if job.get("kind") == "tracker":
        return launch_tracker(job, gpu, a)
    L = ROOT / job["logdir"]
    L.mkdir(parents=True, exist_ok=True)
    if job.get("wm_job") and not job.get("wm_sha256"):
        raise SystemExit(f"{job['id']}: its world model {job['wm_job']} has no verified digest yet")
    if job.get("wm_sha256") and J.sha(ROOT / job["wm"]) != job["wm_sha256"]:  # review RD-07
        raise SystemExit(f"{job['id']}: {job['wm']} does not match the manifest's sha256")
    if resume and job["resume_from"]:
        # retry of an extension (review RD-04): roll back to the intact cycle-30 snapshot (c30 weights and optimizers,
        # the cycle-30 replays and RNG states, which are only overwritten when the extension completes)
        for arm in job.get("arms", ["belief", "prior"]):
            shutil.copy2(L / arm / f"c{job['resume_from']}.pt", L / arm / "latest.pt")
    if job["resume_from"]:
        for arm in job.get("arms", ["belief", "prior"]):
            f30, keep = L / arm / "final.pt", L / arm / "final_c30.pt"
            if not keep.exists():
                shutil.copy2(f30, keep)
    for old in ("exit_code",):
        (L / old).unlink(missing_ok=True)
    if (L / "train.log").exists():
        (L / "train.log").rename(L / f"train_before_{time.strftime('%m%d_%H%M%S')}.log")
    cmd = ["python", "scripts/camgame/train_matched.py", "--role", job["role"], "--seed", str(job["seed"]),
           "--cycles", str(job["target_cycle"]), "--wm", job["wm"], "--opponents", "scripted_medium",
           "--configs", *job["configs"].split(), "--preload", job.get("data", "runs/camgame/chases/v6"), "--preload-rounds", "200",
           "--dev-data", job.get("data", "runs/camgame/chases/v6"),
           "--save-every", "5", "--logdir", job["logdir"], "--arms", *job.get("arms", ["belief", "prior"]), *job.get("train_args", [])]
    if resume or job["resume_from"]:
        cmd.append("--resume")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), DREAMCATCHER_GPU_FRACTION=str(a.gpu_fraction))
    pre = ["systemd-run", "--user", "--scope", "-q", "--collect", f"--unit=dc-job-{job['id']}-{int(time.time())}", "--"] if a.scope else []
    env["DC_JOBS_DIR"] = str(J.JOBS_DIR.relative_to(ROOT))
    subprocess.run(pre + ["scripts/camgame/launch.sh", job["logdir"], *cmd], cwd=ROOT, env=env, check=True)
    J.set_fields(job["id"], [f"status=running", f"gpu={gpu}", f"machine={a.machine}"])
    log(f"launched {job['id']} on gpu {gpu}{' (resume)' if resume or job['resume_from'] else ''}: {' '.join(cmd[2:])}")


def eval_commands(job: dict) -> list[tuple[pathlib.Path, list[str]]]:
    """(output, command) for every evaluation of a done job that is still missing."""
    if job.get("kind") == "tracker":  # development diagnostics of the world model at 6k / 12k / 18k (r1/heldout only)
        opp = "2.85" if job["role"] == "seeker" else "3.0"
        out = []
        for u in range(6000, job["updates"] + 1, 6000):
            o = ROOT / f"runs/camgame/diagnosis/stage_r1/{job['family']}_{job['role']}_ckpt_{u}.json"
            out.append((o, [PY, "scripts/camgame/diagnose_world_model.py", "--ckpt", f"{job['logdir']}/ckpt_{u}.pt", "--data",
                            f"{job['data']}/heldout", "--rounds", "50", "--threads", "4", "--opp-speed", opp, "--out", str(o.relative_to(ROOT))]))
        return [(o, c) for o, c in out if not (o.exists() and o.stat().st_size > 0) and not running_marker(o) and not given_up(o)]
    fam, role, seed, t = job["family"], job["role"], job["seed"], job["target_cycle"]
    L = job["logdir"]
    out = []
    E = ROOT / job["eval_dir"]
    arms = job.get("arms", ["belief", "prior"])
    wm_arm = arms[0]
    final = job.get("final", True)  # review RD-14: the test suite only at final budgets (iteration-1 jobs: all)
    for arm in (arms if final else []):
        ck = f"{L}/{arm}/c{t}.pt"
        for maps in ("train", "heldout"):
            for mode in ("agent", "agent_sample"):
                o = E / f"{role}_s{seed}_{arm}_{mode}__scripted_medium__{maps}.json"
                sides = ["--seeker", f"{mode}:{ck}", "--hider", "scripted_medium"] if role == "seeker" else \
                        ["--seeker", "scripted_medium", "--hider", f"{mode}:{ck}"]
                out.append((o, [PY, "scripts/camgame/evaluate.py", *sides, "--rounds", "200", "--envs", "20", "--workers", "6",
                                "--maps", maps, "--out", str(o.relative_to(ROOT))]))
    opp = "2.85" if role == "seeker" else "3.0"
    o = ROOT / f"runs/camgame/diagnosis/matched_{fam}_c{t}/{role}_s{seed}__v6_heldout_unseen.json"
    if final:
        out.append((o, [PY, "scripts/camgame/diagnose_world_model.py", "--ckpt", f"{L}/{wm_arm}/c{t}.pt", "--data",
                        f"{job.get('data', 'runs/camgame/chases/v6')}/heldout_unseen", "--rounds", "100", "--threads", "4",
                        "--opp-speed", opp, "--camera-baseline", "--out", str(o.relative_to(ROOT))]))
    C = ROOT / f"runs/camgame/eval/curves_{fam}"
    for c in range(10, t + 1, 10):
        for arm in arms:
            ck = f"{L}/{arm}/c{c}.pt"
            for mode in (("agent", "greedy"),) + ((("agent_sample", "sampled"),) if c == t else ()):
                o = C / f"{role}_s{seed}_{arm}_c{c}_{mode[1]}.json"
                sides = ["--seeker", f"{mode[0]}:{ck}", "--hider", "scripted_medium"] if role == "seeker" else \
                        ["--seeker", "scripted_medium", "--hider", f"{mode[0]}:{ck}"]
                out.append((o, [PY, "scripts/camgame/evaluate.py", *sides, "--rounds", "40", "--seed0", "30000", "--envs", "20",
                                "--workers", "4", "--maps", "train", "--out", str(o.relative_to(ROOT))]))
        o = C / f"{role}_s{seed}_wm_c{c}_tracking.json"
        out.append((o, [PY, "scripts/camgame/diagnose_world_model.py", "--ckpt", f"{L}/{wm_arm}/c{c}.pt", "--data",
                        f"{job.get('data', 'runs/camgame/chases/v6')}/heldout", "--rounds", "50", "--threads", "4", "--opp-speed", opp, "--out", str(o.relative_to(ROOT))]))
    return [(o, c) for o, c in out if not (o.exists() and o.stat().st_size > 0) and not running_marker(o) and not given_up(o)]


def given_up(o: pathlib.Path, max_tries: int = 2) -> bool:
    """An evaluation that already failed ``max_tries`` times is reported and skipped (review round 3, RD-18)."""
    f = o.with_suffix(".failures")
    return f.exists() and int(f.read_text() or 0) >= max_tries


def running_marker(o: pathlib.Path) -> bool:
    """An evaluation already in progress (possibly started by an earlier runner): <out>.running holds its pid."""
    mk = o.with_suffix(".running")
    if not mk.exists():
        return False
    try:
        os.kill(int(mk.read_text().strip()), 0)
        return True
    except (ValueError, ProcessLookupError, PermissionError):
        mk.unlink(missing_ok=True)
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    ap.add_argument("--gpus", nargs="+", type=int, required=True)
    ap.add_argument("--gpu-fraction", type=float, default=0.6)
    ap.add_argument("--train-mem-gb", type=float, default=9.0, help="available host memory needed to start a training run")
    ap.add_argument("--eval-mem-gb", type=float, default=8.0, help="available host memory needed to start an evaluation")
    ap.add_argument("--no-scope", dest="scope", action="store_false", help="no systemd user scopes (machines without them)")
    ap.add_argument("--eval-slots", type=int, default=1, help="evaluations at once (each needs --eval-mem-gb available)")
    a = ap.parse_args()
    J.JOBS_DIR.mkdir(parents=True, exist_ok=True)
    log(f"runner start: machine {a.machine}, gpus {a.gpus}, commit {subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, text=True).strip()}")
    evs: list = []  # (process, output)
    retried: set[str] = set()
    waiting_logged = False
    while True:
        m = J.load()
        mine = [j for j in m["jobs"] if j["machine"] == a.machine]
        # 1. finished or dead training runs
        for j in mine:
            if j["status"] != "running":
                continue
            L = ROOT / j["logdir"]
            if pgid_alive(L):
                continue
            ok, why = J.verify(j)
            if ok:
                if j.get("kind") == "tracker":
                    J.dependency_done(J.load(), j["id"])  # records its digest for the policy jobs that use it
                else:
                    J.set_fields(j["id"], ["status=done"])
                log(f"done {j['id']}: {why}")
            elif j["id"] not in retried and (L / j.get("arms", ["belief"])[0] / "latest.pt").exists():
                retried.add(j["id"])
                log(f"{j['id']} ended without its target ({why}, exit {(L / 'exit_code').read_text().strip() if (L / 'exit_code').exists() else 'none'}); retrying with --resume")
                launch(j, j["gpu"], True, a)
            else:
                J.set_fields(j["id"], ["status=failed"])
                log(f"FAILED {j['id']}: {why}")
        for bid in J.block_dependents():
            log(f"BLOCKED {bid}: its prerequisite failed")
        # 2. free GPUs
        m = J.load()
        busy = {j["gpu"] for j in m["jobs"] if j["machine"] == a.machine and j["status"] == "running"}
        for g in a.gpus:
            if g in busy:
                continue
            done = {j["id"] for j in m["jobs"] if j["status"] == "done"}
            cand = [j for j in m["jobs"] if j["machine"] == a.machine and j["status"] == "pending"
                    and (not j["depends_on"] or j["depends_on"] in done or J.dependency_done(m, j["depends_on"]))]
            # priority: world models first, then every matched condition and seed to 30 cycles, then the 60-cycle budgets
            cand.sort(key=lambda j: (j.get("kind") != "tracker", j.get("target_cycle", 0)))
            m = J.load()
            cand = [next(x for x in m["jobs"] if x["id"] == c["id"]) for c in cand]
            if not cand:
                break
            if mem_gb() < a.train_mem_gb:
                break
            launch(cand[0], g, False, a)
            busy.add(g)
            m = J.load()
        # 3. evaluations: at most --eval-slots at once, each only with enough available host memory
        for p, o in list(evs):
            if p.poll() is not None:
                o.with_suffix(".running").unlink(missing_ok=True)
                ok = o.exists() and o.stat().st_size > 0 and p.returncode == 0
                if not ok:
                    fp = o.with_suffix(".failures")
                    n = int(fp.read_text() or 0) + 1 if fp.exists() else 1
                    fp.write_text(str(n))
                log(f"eval {o.relative_to(ROOT)} {'ok' if ok else f'FAILED (exit {p.returncode})'}")
                evs.remove((p, o))
        while len(evs) < a.eval_slots and mem_gb() >= a.eval_mem_gb:
            started = False
            for j in J.load()["jobs"]:
                if j["machine"] != a.machine or j["status"] != "done":
                    continue
                todo = eval_commands(j)
                if todo:
                    ev_out, cmd = todo[0]
                    ev_out.parent.mkdir(parents=True, exist_ok=True)
                    env = dict(os.environ, OMP_NUM_THREADS="2", PYTHONPATH=str(ROOT))
                    if "diagnose_world_model" in cmd[1]:
                        env["CUDA_VISIBLE_DEVICES"] = ""
                    pre = ["systemd-run", "--user", "--scope", "-q", "--collect", "-p", "MemoryMax=6G",
                           f"--unit=dc-ev-{ev_out.stem}-{int(time.time())}", "--"] if a.scope else []
                    proc = subprocess.Popen(pre + cmd, cwd=ROOT, env=env, stdout=open(ev_out.with_suffix(".log"), "w"),
                                            stderr=subprocess.STDOUT)
                    ev_out.with_suffix(".running").write_text(str(proc.pid))
                    evs.append((proc, ev_out))
                    started = True
                    break
            if not started:
                break
            time.sleep(20)  # let the new evaluation allocate before checking memory again
        mine = [j for j in J.load()["jobs"] if j["machine"] == a.machine]
        held = [j["id"] for j in mine if j["status"] == "held"]
        if held and not waiting_logged and all(j["status"] in ("done", "failed", "blocked", "superseded", "held") for j in mine) \
                and not evs:
            log(f"runner: waiting for release of {len(held)} held jobs ({', '.join(sorted({j['family'] for j in mine if j['status'] == 'held'}))}); "
                "Kevin decides; then `redesign.sh release <family>`")
            waiting_logged = True
        if not held:
            waiting_logged = False
        if all(j["status"] in ("done", "failed", "blocked", "superseded") for j in mine) and not evs and \
                not any(eval_commands(j) for j in mine if j["status"] == "done"):
            log("runner: all jobs and evaluations of this machine finished")
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
