"""Matched-actor arms on a frozen common world model (docs/CAMGAME.md step 5).

Both arms load the SAME world model and belief head (``--wm``, e.g. a self-play snapshot of the role),
keep it frozen, and train a fresh actor-critic with the same seed (identical initial weights), budget,
reward, replay settings and fixed training opponents. The only difference is the grid the actor reads:
``--arm belief`` gets the predicted belief, ``--arm prior`` the uniform map prior of the same shape.

    pixi run python scripts/camgame/train_arms.py --role seeker --arm belief --seed 0 \
        --wm runs/camgame/selfplay/pilot_s0/latest_seeker.pt \
        --opponents runs/camgame/selfplay/pilot_s0/gens/gen8_hider.pt scripted_medium \
        --cycles 40 --logdir runs/camgame/arms/seeker/belief_s0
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


def _maps(spec: str) -> tuple[str, ...]:
    from hideseek.camgame.maps import pools

    return tuple(pools()[spec]) if spec in ("train", "heldout", "web") else (spec,)

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.core import CamGameConfig  # noqa: E402
from hideseek.camgame.vecenv import VecCamGame  # noqa: E402


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=C.ROLE_NAMES, required=True)
    ap.add_argument("--arm", choices=("belief", "prior"), required=True)
    ap.add_argument("--wm", required=True, help="checkpoint providing the frozen world model + belief head")
    ap.add_argument("--opponents", nargs="+", required=True, help="fixed training opponents (*.pt or scripted specs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=40)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--replay-ratio", type=float, default=16.0)
    ap.add_argument("--capacity", type=int, default=100_000)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--configs", nargs="+", default=["camgame"])
    ap.add_argument("--round-steps", type=int, default=C.ROUND_STEPS, help="shorter rounds for smoke tests only")
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--maps", default="train", help="map pool: train / heldout / web, or one layout name")
    a = ap.parse_args()
    role = C.ROLE_NAMES.index(a.role)
    logdir = ROOT / a.logdir
    logdir.mkdir(parents=True, exist_ok=True)
    game = CamGameConfig(round_steps=a.round_steps, layouts=_maps(a.maps))
    vec = VecCamGame(a.envs, a.workers, game)

    import torch

    from dreamer.camgame_agent import CamAgent, load_config
    from dreamer.camgame_selfplay import AgentController, Pool, collect_round, episode_rows, rss_mb, summarize_rounds
    from hideseek.camgame.replay import RoundReplay

    frac = float(os.environ.get("DREAMCATCHER_GPU_FRACTION", "0") or 0)
    if frac > 0 and torch.cuda.is_available():  # share the GPU: the caching allocator frees cached blocks at this cap
        torch.cuda.set_per_process_memory_fraction(frac)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = load_config(a.configs + [f"arm_{a.arm}"], seed=a.seed)
    torch.manual_seed(a.seed)  # same seed -> identical initial actor/critic weights in both arms
    learner = CamAgent(cfg)
    ck = torch.load(ROOT / a.wm, map_location=cfg.device)
    wm_state = {k[len("_wm."):]: v for k, v in ck["agent_state_dict"].items() if k.startswith("_wm.")}
    learner._wm.load_state_dict(wm_state, strict=True)
    for p in learner._wm.parameters():
        p.requires_grad_(False)
    pool = Pool(logdir, load_config(a.configs, seed=a.seed))
    T1 = game.round_steps + 1
    replay = RoundReplay(a.capacity, T1, seed=a.seed)
    me = AgentController(learner, role, f"arm_{a.arm}", training=True)
    opp_role = 1 - role
    assign = [a.opponents[e % len(a.opponents)] for e in range(a.envs)]  # fixed, balanced over envs
    meta = {
        "kind": "arm", "role": a.role, "arm": a.arm, "argv": sys.argv, "args": vars(a), "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")), "config": vars(cfg), "game": dict(game.__dict__),
        "wm_checkpoint": a.wm, "wm_checkpoint_meta": {k: v for k, v in ck.items() if k != "agent_state_dict"},
        "opponents_by_env": assign, "host": platform.node(), "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu_memory_fraction": frac or None, "start": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    from dreamer.camgame_provenance import sha256_file

    meta["wm_sha256"] = sha256_file(ROOT / a.wm)
    (logdir / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    # Provenance stored in every checkpoint (dreamer/camgame_provenance.py reads it before building the actor).
    ck_meta = {"commit": meta["commit"], "arm": a.arm, "role": a.role, "actor_input": cfg.actor_input, "seed": a.seed,
               "configs": list(a.configs), "wm_checkpoint": a.wm, "wm_sha256": meta["wm_sha256"]}
    B, L = cfg.batch_size, cfg.batch_length
    n_updates = max(1, int(round(a.envs * T1 * a.replay_ratio / (B * L))))
    log = open(logdir / "metrics.jsonl", "a")
    t_run = time.time()
    for cycle in range(1, a.cycles + 1):
        t0 = time.time()
        specs = []
        controllers = [me]
        me.start(np.arange(a.envs))
        groups: dict[str, list[int]] = {}
        for e, opp in enumerate(assign):
            pair = [None, None]
            pair[role] = "current"
            pair[opp_role] = opp
            specs.append(tuple(pair))
            if opp.endswith(".pt"):
                groups.setdefault(opp, []).append(e)
        for path, envs in groups.items():
            c = AgentController(pool.load(ROOT / path, expect_role=opp_role), opp_role, path, training=False)
            c.start(np.array(envs))
            controllers.append(c)
        seeds = [20_000_000 + 1_000_000 * a.seed + cycle * 1000 + e for e in range(a.envs)]
        buf = collect_round(vec, seeds, specs, controllers)
        t_collect = time.time() - t0
        for e in range(a.envs):
            replay.add(episode_rows(buf, e, role), {"cycle": cycle, "opponent": assign[e], "version": learner.updates})
        t1 = time.time()
        acc: dict[str, list] = {}
        if cycle > 1:  # the first batch only fills the replay
            for _ in range(n_updates):
                batch, _ = replay.sample(B, L, coverage=getattr(cfg, "replay_coverage", "chunk"))
                for k, v in learner.train_step(batch, world_model=False, actor=True).items():
                    acc.setdefault(k, []).append(v)
        torch.cuda.synchronize()
        named = [(s[0].replace(str(ROOT) + "/", ""), s[1].replace(str(ROOT) + "/", "")) for s in specs]
        row = {"cycle": cycle, "wall_s": round(time.time() - t_run, 1), "collect_s": round(t_collect, 1),
               "update_s": round(time.time() - t1, 1), "updates": learner.updates,
               "matchups": summarize_rounds(buf, named),
               "learner": {k: float(np.mean(v)) for k, v in acc.items() if k in (
                   "actor_entropy", "value_mean", "imag_reward_mean", "EMA_005", "EMA_095")},
               "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "host_rss_mb": round(rss_mb([os.getpid()] + [p.pid for p in vec._procs]), 0)}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"[{a.role}/{a.arm}/s{a.seed}] cycle {cycle}: " + " ".join(
            f"{k}: tags {v['mean_tags']:.2f}" for k, v in row["matchups"].items()), flush=True)
        if cycle % a.save_every == 0 or cycle == a.cycles:
            learner.save(logdir / "latest.pt", {"cycle": cycle, **ck_meta})
    learner.save(logdir / "final.pt", {"cycle": a.cycles, **ck_meta})
    vec.close()
    (logdir / "done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"))


if __name__ == "__main__":
    main()
