"""Bounded self-play for the camera game: both roles learn from each other (docs/CAMGAME_AUDIT.md 10).

Protocol (version 2, 2026-12-08; the previous-game run ``selfplay/G_s0`` used the earlier protocol at ``febfb69``):

* Each role keeps its own world model and actor, initialised together from one compatible checkpoint (a matched
  pilot's ``final.pt``: the actor was trained on that world model), and both keep learning. ``--actor-input`` names
  the condition (belief or prior) and must match both initial actors.
* Training rewards per role: Seeker ``--seeker-configs`` (tags + the coverage bonus), Hider ``--hider-configs``
  (tags + the exposure penalty). A new exposure head is fit on the store and validated on development rounds
  before any actor update.
* Each cycle plays ``--envs`` rounds: ``--n-self`` current vs current; the rest split between the Seeker against an
  opponent drawn for it and the Hider against an opponent drawn for it. A drawn opponent is a frozen snapshot of the
  other role (``gens/``; gen1 = the initial agent, saved at cycle 0) with probability ``--p-snapshot``, else a scripted controller from
  that role's list (``--seeker-scripted``: scripted Hiders the Seeker meets; ``--hider-scripted``: scripted Seekers
  the Hider meets).
* World-model batches: half a fixed store of scripted rounds (never overwritten), half own rounds; actor batches:
  half own, half store (the matched experiment's mix). The same number of world-model and actor updates per role.
* Snapshots every ``--snapshot-every`` cycles; ``latest_<role>.pt`` (with optimizer states) every ``--save-every``;
  ``--resume`` continues from them (replays restart empty). ``--stop-at`` (local ISO time) ends the run cleanly
  before a cycle that would not finish in time.

Progress is judged outside this script, from the snapshots, against frozen opponents on paired starts
(``scripts/camgame/eval_selfplay.py``).

Benchmark: ``--benchmark-cycles 2`` times two full cycles after one filling cycle and writes ``benchmark.json``.
"""

from __future__ import annotations

import argparse
import datetime as dt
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

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.core import CamGameConfig  # noqa: E402
from hideseek.camgame.vecenv import VecCamGame  # noqa: E402

ROLES = (C.SEEKER, C.HIDER)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cycles", type=int, default=1000, help="upper bound; --stop-at usually ends the run")
    ap.add_argument("--stop-at", default="", help="local time YYYY-MM-DDTHH:MM: no cycle starts that would end after it")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-self", type=int, default=6, help="rounds per cycle with both current learners")
    ap.add_argument("--p-snapshot", type=float, default=0.5, help="drawn opponent: snapshot (else scripted)")
    ap.add_argument("--seeker-scripted", nargs="+", default=["scripted_easy", "scripted_medium"],
                    help="scripted Hiders the Seeker meets")
    ap.add_argument("--hider-scripted", nargs="+", default=["scripted_medium", "scripted_hard", "lastseen_cam"],
                    help="scripted Seekers the Hider meets")
    ap.add_argument("--replay-ratio", type=float, default=16.0, help="replayed frames per collected frame, per role")
    ap.add_argument("--capacity", type=int, default=75_000, help="own-round replay per role (observation steps)")
    ap.add_argument("--snapshot-every", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--init-seeker", required=True)
    ap.add_argument("--init-hider", required=True)
    ap.add_argument("--actor-input", choices=("belief", "prior"), required=True)
    ap.add_argument("--seeker-configs", nargs="+", default=["camgame", "recipe_v2", "ent_1e3", "cov_bonus", "exposure"])
    ap.add_argument("--hider-configs", nargs="+", default=["camgame", "recipe_v2", "ent_1e3", "hider_exposure"])
    ap.add_argument("--store", default="runs/camgame/chases/v6", help="recorded chases: the fixed scripted store (train split)")
    ap.add_argument("--store-rounds", type=int, default=200)
    ap.add_argument("--dev-data", default="runs/camgame/chases/v6", help="heldout split validates a new exposure head")
    ap.add_argument("--exposure-warmup", type=int, default=1000)
    ap.add_argument("--exposure-min-auc", type=float, default=0.75)
    ap.add_argument("--maps", default="train")
    ap.add_argument("--benchmark-cycles", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    assert 0 <= a.n_self <= a.envs and (a.envs - a.n_self) % 2 == 0
    logdir = ROOT / a.logdir
    (logdir / "gens").mkdir(parents=True, exist_ok=True)
    from hideseek.camgame.maps import pools

    maps = tuple(pools()[a.maps]) if a.maps in ("train", "heldout", "web") else (a.maps,)
    game_cfg = CamGameConfig(layouts=maps)
    vec = VecCamGame(a.envs, a.workers, game_cfg)  # before any CUDA initialisation

    import torch

    from dreamer.camgame_agent import CamAgent, load_config, load_world_model
    from dreamer.camgame_provenance import resolve, sha256_file
    from dreamer.camgame_selfplay import CURRENT, AgentController, Pool, collect_round, episode_rows, rss_mb, summarize_rounds
    from hideseek.camgame.belief_eval import load_round, load_split
    from hideseek.camgame.replay import RoundReplay, role_episode
    from scripts.camgame.train_matched import exposure_check, load_optimizer_states, optimizer_states, real_components

    frac = float(os.environ.get("DREAMCATCHER_GPU_FRACTION", "0") or 0)
    if frac > 0 and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(frac)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    rng = np.random.default_rng([a.seed, 12345])
    role_configs = {C.SEEKER: list(a.seeker_configs), C.HIDER: list(a.hider_configs)}
    inits = {C.SEEKER: a.init_seeker, C.HIDER: a.init_hider}
    learners, new_heads = {}, {}
    for r in ROLES:
        prov = resolve(ROOT / inits[r], expect_role=C.ROLE_NAMES[r], root=ROOT)
        if prov.actor_input != a.actor_input:
            raise SystemExit(f"{inits[r]}: its actor reads {prov.actor_input!r}, this run is {a.actor_input!r}")
        cfg_r = load_config(role_configs[r], seed=a.seed, actor_input=a.actor_input, **({"device": a.device} if a.device else {}))
        ag = CamAgent(cfg_r)
        # the whole agent (world model, actor, critic) from one checkpoint: the actor stays with its world model
        new_heads[r] = load_world_model(ag, ROOT / inits[r])
        ck = torch.load(ROOT / inits[r], map_location=cfg_r.device)
        beh = {k: v for k, v in ck["agent_state_dict"].items() if not k.startswith("_wm.")}
        res = ag.load_state_dict(beh, strict=False)
        # missing: the world model (loaded above, also referenced inside the behaviour module) and a new exposure head
        bad = [k for k in res.missing_keys if not (k.startswith("_wm.") or k.startswith("_task_behavior._world_model."))]
        bad += list(res.unexpected_keys)
        if bad:
            raise SystemExit(f"{inits[r]}: actor/critic keys do not match: {bad[:5]}")
        ag.updates = 0
        learners[r] = ag
    cfgs = {r: learners[r]._config for r in ROLES}
    B, L = cfgs[C.SEEKER].batch_size, cfgs[C.SEEKER].batch_length
    T1 = game_cfg.round_steps + 1
    kappa = float(getattr(cfgs[C.HIDER], "exposure_penalty", 0.0) or 0.0)
    cbs = {r: (getattr(cfgs[r], "coverage_bonus", None) or {}) for r in ROLES}
    if float(cbs[C.HIDER].get("scale", 0.0)) > 0 or float(getattr(cfgs[C.SEEKER], "exposure_penalty", 0.0) or 0.0) > 0:
        raise SystemExit("coverage bonus is Seeker-only and the exposure penalty Hider-only (docs/CAMGAME_AUDIT.md 10)")

    replays = {r: RoundReplay(a.capacity, T1, seed=a.seed + 7 * r) for r in ROLES}
    stores = {r: RoundReplay(a.store_rounds * T1, T1, seed=a.seed + 11 * r + 3) for r in ROLES}
    files = sorted((ROOT / a.store / "train").glob("round_*.npz"), key=lambda p: int(p.stem.split("_")[1]))[:a.store_rounds]
    for f in files:  # streamed: never hold all rounds at once
        rec = load_round(f)
        for r in ROLES:
            stores[r].add(role_episode(rec, r), {"source": "scripted_store", "file": f.name})
    coverage = getattr(cfgs[C.SEEKER], "replay_coverage", "chunk")

    pool = Pool(logdir / "gens", cfgs[C.SEEKER])
    start_cycle = 1
    if a.resume and all((logdir / f"latest_{C.ROLE_NAMES[r]}.pt").exists() for r in ROLES):
        for r in ROLES:
            ck = learners[r].load(logdir / f"latest_{C.ROLE_NAMES[r]}.pt", strict=True)
            load_optimizer_states(learners[r], ck["optimizers"])
            start_cycle = int(ck["cycle"]) + 1
            new_heads[r] = []
        for r in ROLES:
            pool.gens[r] = sorted((logdir / "gens").glob(f"gen*_{C.ROLE_NAMES[r]}.pt"), key=lambda p: int(p.stem[3:].split("_")[0]))
        print(f"resumed after cycle {start_cycle - 1} (replays restart empty)", flush=True)

    # Exposure head: fit on the latent it will be used with (this role's world model) before any actor update.
    exposure_fit = {}
    for r in ROLES:
        if "exposure" not in learners[r]._wm.heads:
            continue
        if any(k.startswith("heads.exposure.") for k in new_heads[r]):
            for _ in range(a.exposure_warmup):
                learners[r].train_step(stores[r].sample(B, L, coverage=coverage)[0], world_model=True, actor=False)
        dev = load_split(ROOT / a.dev_data, "heldout", 20)
        exposure_fit[C.ROLE_NAMES[r]] = {"warmup_updates": a.exposure_warmup if new_heads[r] else 0,
                                         "dev_heldout_20": exposure_check(learners[r], dev, r)}
        del dev
        print(f"[{C.ROLE_NAMES[r]}] exposure head on dev rounds: {exposure_fit[C.ROLE_NAMES[r]]['dev_heldout_20']}", flush=True)
        if r == C.HIDER and kappa > 0 and (exposure_fit["hider"]["dev_heldout_20"]["auc"] or 0.0) < a.exposure_min_auc:
            raise SystemExit(f"Hider exposure head AUC {exposure_fit['hider']['dev_heldout_20']['auc']} < {a.exposure_min_auc}")

    meta = {
        "kind": "selfplay", "protocol": 2, "argv": sys.argv, "args": vars(a), "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "config": {C.ROLE_NAMES[r]: vars(cfgs[r]) for r in ROLES}, "game": dict(game_cfg.__dict__),
        "inits": {C.ROLE_NAMES[r]: {"path": inits[r], "sha256": sha256_file(ROOT / inits[r])} for r in ROLES},
        "new_heads": {C.ROLE_NAMES[r]: new_heads[r] for r in ROLES}, "exposure_fit": exposure_fit,
        "rewards": {"seeker": {"tag": 1.0, "coverage_bonus": dict(cbs[C.SEEKER])}, "hider": {"tag": -1.0, "exposure_penalty": kappa}},
        "store": {"dir": a.store, "rounds": len(files), "batch_mix": "world model 1/2 store + 1/2 own; actor 1/2 own + 1/2 store"},
        "host": platform.node(), "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "gpu_memory_fraction": frac or None,
        "start": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "start_cycle": start_cycle,
    }
    (logdir / ("run_meta.json" if start_cycle == 1 else f"run_meta_resume_c{start_cycle}.json")).write_text(
        json.dumps(meta, indent=1, default=str))

    def snap_meta(r: int, cycle: int) -> dict:
        return {"cycle": cycle, "updates": learners[r].updates, "commit": meta["commit"], "seed": a.seed,
                "configs": role_configs[r], "actor_input": a.actor_input, "kind": "selfplay"}

    if start_cycle == 1 and not a.benchmark_cycles:
        for r in ROLES:  # gen0: the initial agents (after the exposure fit), the first frozen opponents
            pool.add(r, learners[r], snap_meta(r, 0))

    n_upd = max(1, int(round(a.envs * T1 * a.replay_ratio / (B * L))))  # per role: world-model and actor updates
    current = {r: AgentController(learners[r], r, CURRENT, training=True) for r in ROLES}
    scripted_for = {C.SEEKER: list(a.seeker_scripted), C.HIDER: list(a.hider_scripted)}  # opponents each role meets
    log = open(logdir / "metrics.jsonl", "a")
    worker_pids = [p.pid for p in vec._procs]
    stop_at = dt.datetime.fromisoformat(a.stop_at).timestamp() if a.stop_at else None
    bench_rows, cycle_s = [], []
    last = start_cycle + (a.benchmark_cycles + 1 if a.benchmark_cycles else a.cycles) - 1
    t_run = time.time()
    cycle = start_cycle - 1
    for cycle in range(start_cycle, last + 1):
        if stop_at is not None and cycle_s and time.time() + 1.2 * float(np.mean(cycle_s[-5:])) > stop_at:
            print(f"stop-at {a.stop_at}: no time for cycle {cycle}", flush=True)
            cycle -= 1
            break
        t0 = time.time()
        # 1. matchups: current vs current, then the Seeker vs a drawn Hider, then the Hider vs a drawn Seeker
        specs = [(CURRENT, CURRENT)] * a.n_self
        k = (a.envs - a.n_self) // 2

        def draw(opp_role: int, learner_role: int) -> str:
            if pool.gens[opp_role] and rng.random() < a.p_snapshot:
                return str(pool.gens[opp_role][int(rng.integers(len(pool.gens[opp_role])))])
            return str(rng.choice(scripted_for[learner_role]))

        specs += [(CURRENT, draw(C.HIDER, C.SEEKER)) for _ in range(k)]
        specs += [(draw(C.SEEKER, C.HIDER), CURRENT) for _ in range(k)]
        controllers = []
        for r in ROLES:
            groups: dict[str, list[int]] = {}
            for e, sp in enumerate(specs):
                if sp[r] == CURRENT or sp[r].endswith(".pt"):
                    groups.setdefault(sp[r], []).append(e)
            for spec, envs in groups.items():
                c = current[r] if spec == CURRENT else AgentController(pool.load(spec, expect_role=r), r, spec, training=False)
                c.start(np.array(envs))
                controllers.append(c)
        seeds = [40_000_000 + 1_000_000 * a.seed + cycle * 1000 + e for e in range(a.envs)]
        versions = {C.ROLE_NAMES[r]: learners[r].updates for r in ROLES}
        buf = collect_round(vec, seeds, specs, controllers)
        t_collect = time.time() - t0
        own = {r: [e for e, sp in enumerate(specs) if sp[r] == CURRENT] for r in ROLES}
        for r in ROLES:
            for e in own[r]:
                replays[r].add(episode_rows(buf, e, r), {"cycle": cycle, "versions": versions, "matchup": specs[e]})
        # 2. updates (the first cycle of a run or resume only fills the replays)
        t1 = time.time()
        acc: dict[str, dict[str, list]] = {C.ROLE_NAMES[r]: {} for r in ROLES}
        if cycle > start_cycle:
            h = max(1, B // 2)
            for r in ROLES:
                name = C.ROLE_NAMES[r]
                for _ in range(n_upd):  # world model: half store, half own rounds
                    parts = [stores[r].sample(B - h, L, coverage=coverage)[0], replays[r].sample(h, L, coverage=coverage)[0]]
                    batch = {kk: np.concatenate([p[kk] for p in parts], 0) for kk in parts[0]}
                    for kk, v in learners[r].train_step(batch, world_model=True, actor=False).items():
                        acc[name].setdefault(kk, []).append(v)
                for _ in range(n_upd):  # actor-critic: half own rounds, half store
                    parts = [replays[r].sample(h, L, coverage=coverage)[0], stores[r].sample(B - h, L, coverage=coverage)[0]]
                    batch = {kk: np.concatenate([p[kk] for p in parts], 0) for kk in parts[0]}
                    batch["src"] = np.array([1] * h + [0] * (B - h))
                    for kk, v in learners[r].train_step(batch, world_model=False, actor=True).items():
                        acc[name].setdefault(kk, []).append(v)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_update = time.time() - t1
        cycle_s.append(time.time() - t0)
        keys = ("belief_ce", "belief_p_true", "image_loss", "reward_loss", "kl", "exposure_loss", "exposure_pred_mean",
                "exposure_rate", "actor_entropy", "value_mean", "imag_reward_mean", "imag_bonus_mean", "imag_exposure_mean",
                "imag_tag_reward_store", "imag_tag_reward_own", "imag_tag_freezes")
        row = {
            "cycle": cycle, "wall_s": round(time.time() - t_run, 1), "collect_s": round(t_collect, 2),
            "update_s": round(t_update, 2), "updates_per_role": n_upd, "versions_at_collection": versions,
            "matchups": summarize_rounds(buf, specs),
            "real_returns_per_round": {C.ROLE_NAMES[r]: real_components(buf, np.array(own[r]), r, kappa if r == C.HIDER else 0.0, cbs[r])
                                       for r in ROLES},
            "learner": {name: {kk: float(np.mean(v)) for kk, v in d.items() if kk in keys} for name, d in acc.items()},
            "pool": {C.ROLE_NAMES[r]: len(pool.gens[r]) for r in ROLES},
            "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
            "host_rss_mb": round(rss_mb([os.getpid()] + worker_pids), 0),
        }
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"cycle {cycle}: {cycle_s[-1]:.0f}s | " + " ".join(f"{kk}: {v['mean_tags']:.2f}" for kk, v in row["matchups"].items()),
              flush=True)
        if a.benchmark_cycles:
            if cycle > start_cycle:
                bench_rows.append(row)
            continue
        if cycle % a.snapshot_every == 0:
            for r in ROLES:
                pool.add(r, learners[r], snap_meta(r, cycle))
        if cycle % a.save_every == 0:
            for r in ROLES:
                learners[r].save(logdir / f"latest_{C.ROLE_NAMES[r]}.pt", {**snap_meta(r, cycle), "role": C.ROLE_NAMES[r],
                                                                          "optimizers": optimizer_states(learners[r])})
    if a.benchmark_cycles:
        res = {"commit": meta["commit"], "envs": a.envs, "workers": a.workers, "updates_per_role": n_upd, "batch": [B, L],
               "actor_input": a.actor_input,
               "cycle_s": round(float(np.mean([r["collect_s"] + r["update_s"] for r in bench_rows])), 1),
               "collect_s": float(np.mean([r["collect_s"] for r in bench_rows])),
               "update_s": float(np.mean([r["update_s"] for r in bench_rows])),
               "gpu_peak_gib": max(r["gpu_peak_gib"] or 0 for r in bench_rows),
               "host_rss_mb": max(r["host_rss_mb"] for r in bench_rows), "rows": bench_rows}
        (logdir / "benchmark.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({kk: v for kk, v in res.items() if kk != "rows"}, indent=1))
    elif cycle >= start_cycle:
        for r in ROLES:
            learners[r].save(logdir / f"latest_{C.ROLE_NAMES[r]}.pt", {**snap_meta(r, cycle), "role": C.ROLE_NAMES[r],
                                                                      "optimizers": optimizer_states(learners[r])})
            if cycle % a.snapshot_every != 0:
                pool.add(r, learners[r], snap_meta(r, cycle))  # the last state is always a snapshot
    vec.close()
    (logdir / "done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"))


if __name__ == "__main__":
    main()
