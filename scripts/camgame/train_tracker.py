"""Train one role's world model + opponent belief on recorded scripted chases (docs/CAMGAME.md step 3).

World-model updates only (image/pose/clock reconstruction, reward, continuation, KL, belief
cross-entropy); no actor. The belief is scored on the held-out rounds against the uniform prior and
the last-seen tracker at every evaluation, on identical histories.

    pixi run python scripts/camgame/train_tracker.py --role seeker --updates 20000 \
        --data runs/camgame/chases/v1 --logdir runs/camgame/tracker/seeker_s0
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from dreamer.camgame_agent import CamAgent, load_config  # noqa: E402
from hideseek.camgame import belief_eval as BE  # noqa: E402
from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.replay import RoundReplay, role_episode  # noqa: E402


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=C.ROLE_NAMES, required=True)
    ap.add_argument("--data", default="runs/camgame/chases/v1")
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--updates", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-rounds", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--configs", nargs="+", default=["camgame"])
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--extra-train", nargs="*", default=[], help="more recorded chase directories (their train split)")
    ap.add_argument("--extra-replays", nargs="*", default=[], help="saved RoundReplay files (replay.npz) of learned agents of this role")
    ap.add_argument("--init", default="", help="continue from this checkpoint's world model (heads it lacks start fresh)")
    ap.add_argument("--start-update", type=int, default=0, help="update count of --init (checkpoint names continue from it)")
    ap.add_argument("--no-unseen-eval", action="store_true", help="do not score heldout_unseen (kept for the final test)")
    a = ap.parse_args()
    role = C.ROLE_NAMES.index(a.role)
    logdir = ROOT / a.logdir
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / "eval").mkdir(exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    frac = float(os.environ.get("DREAMCATCHER_GPU_FRACTION", "0") or 0)
    if frac > 0 and torch.cuda.is_available():  # share the GPU with another run
        torch.cuda.set_per_process_memory_fraction(frac)
    torch.backends.cuda.matmul.allow_tf32 = True  # measured: ~5% faster, same precision class as cuDNN default
    torch.backends.cudnn.allow_tf32 = True
    cfg = load_config(a.configs, seed=a.seed, role=a.role)  # role: the filtered belief's field of view

    data = ROOT / a.data
    layout = json.loads((data / "manifest_train.json").read_text()).get("layout", "D")  # v1/v2 chases predate the field
    # Since 2026-12-07 every map shares one belief canvas and each round carries its own map, so any model fits any data.
    t0 = time.time()
    # Stream rounds into the replay one at a time: holding them all as a list first doubled peak memory
    # (two hallway trackers at once ran the 31 GB workstation out of memory on 2026-12-07).
    from hideseek.camgame.inventory import checked_files

    files = checked_files(data, "train", a.train_limit)  # validated inventory when the data has one (review RD-02)
    for extra in a.extra_train:
        files += sorted((ROOT / extra / "train").glob("round_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    T1 = len(BE.load_round(files[0])["tag"])
    from hideseek.camgame.replay import saved_rounds

    n_learned = 0
    for rp in a.extra_replays:  # count first: the buffer is allocated once
        import pickle

        with open(str(ROOT / rp) + ".state.pkl", "rb") as fh:
            n_learned += pickle.load(fh)["size"]
    rb = RoundReplay((len(files) + n_learned) * T1, T1, seed=a.seed)
    for f in files:
        rb.add(role_episode(BE.load_round(f), role))
    for rp in a.extra_replays:
        for ep in saved_rounds(ROOT / rp):
            rb.add(ep, {"source": rp})
    held = BE.load_split(data, "heldout", a.eval_rounds)
    held_unseen = BE.load_split(data, "heldout_unseen", a.eval_rounds) if (data / "heldout_unseen").exists() and not a.no_unseen_eval else []
    load_s = time.time() - t0

    meta = {
        "kind": "tracker", "role": a.role, "layout": layout, "argv": sys.argv, "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")), "config": {k: v for k, v in vars(cfg).items()},
        "data": str(a.data), "manifests": {s: json.loads((data / f"manifest_{s}.json").read_text())["commit"] for s in ("train", "heldout")},
        "train_rounds": rb.size, "heldout_rounds": len(held), "host": platform.node(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "torch": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "start": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "load_s": round(load_s, 1), "extra_train": a.extra_train, "extra_replays": a.extra_replays, "learned_rounds": n_learned, "init": a.init, "start_update": a.start_update,
    }
    (logdir / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))

    agent = CamAgent(cfg)
    if a.init:
        from dreamer.camgame_agent import load_world_model

        missing = load_world_model(agent, ROOT / a.init)
        print(f"[{a.role}] world model from {a.init} (new heads: {missing})", flush=True)
        agent.updates = a.start_update
    log = open(logdir / "metrics.jsonl", "a")
    t_start = time.time()
    acc: dict[str, list[float]] = {}
    for u in range(a.start_update + 1, a.updates + 1):
        batch, _ = rb.sample(cfg.batch_size, cfg.batch_length)
        m = agent.train_step(batch, world_model=True, actor=False)
        for k, v in m.items():
            acc.setdefault(k, []).append(v)
        if u % 100 == 0:
            row = {"update": u, "wall_s": round(time.time() - t_start, 1),
                   "updates_per_s": round((u - a.start_update) / (time.time() - t_start), 3)}
            row.update({k: float(np.mean(v)) for k, v in acc.items()})
            acc = {}
            log.write(json.dumps(row) + "\n")
            log.flush()
        if u % a.eval_every == 0 or u == a.updates:
            ck = logdir / f"ckpt_{u}.pt"
            if not ck.exists():
                agent.save(ck, {"role": a.role, "commit": meta["commit"], "seed": a.seed, "configs": list(a.configs)})
            agent.save(logdir / "latest.pt", {"role": a.role, "commit": meta["commit"], "seed": a.seed, "configs": list(a.configs)})
            agent.eval()
            res = BE.evaluate_all(held, role, agent, seed=a.seed, layout=layout)
            agent.train()
            res.update({"update": u, "checkpoint": ck.name, "commit": meta["commit"], "run": str(a.logdir)})
            (logdir / "eval" / f"belief_u{u}.json").write_text(json.dumps(res, indent=1))
            if held_unseen:
                agent.eval()
                ru = BE.evaluate_all(held_unseen, role, agent, seed=a.seed)
                agent.train()
                ru.update({"update": u, "checkpoint": ck.name, "commit": meta["commit"], "run": str(a.logdir), "maps": "unseen"})
                (logdir / "eval" / f"belief_unseen_u{u}.json").write_text(json.dumps(ru, indent=1))
            m_all = res["model"]["seen_then_lost"]
            print(f"[{a.role}] u={u} {(u - a.start_update) / (time.time() - t_start):.2f} upd/s | seen-then-lost p_true "
                  f"model {m_all['p_true']['mean']:.3f} last_seen {res['last_seen']['seen_then_lost']['p_true']['mean']:.3f} "
                  f"uniform {res['uniform']['seen_then_lost']['p_true']['mean']:.4f} | err_mean model "
                  f"{m_all['err_mean_m']['mean']:.2f} m last_seen {res['last_seen']['seen_then_lost']['err_mean_m']['mean']:.2f} m",
                  flush=True)
    (logdir / "done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"))


if __name__ == "__main__":
    main()
