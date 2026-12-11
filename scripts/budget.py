"""Compute budget and throughput estimator (AGENTS.md §10).

Two subcommands:

  measure   Time the real NM512 agent on this machine's GPU:
            * full learner updates/s (world model + actor-critic), as in training
            * world-model-only updates/s (Stage 2 warm-up phase)
            * env steps/s with random actions (prefill) and with the agent's policy
              (8 envs + scripted opponent, as in training)
            * peak GPU memory of one run
            The result goes to runs/budget/measure_<tag>.json.

  project   Project wall-clock and GPU-hours for Stage 1 and Stage 2 from a measurement JSON
            (or numbers given on the command line). It reports the local GPU and a Zaratan
            A100, scaled by --a100-speedup. That factor is an ASSUMPTION until it is
            re-measured on an A100 with `measure`.

Cost model for one NM512 run, which interleaves env stepping and learning in one process:
    updates = pretrain + (steps - prefill) * train_ratio / (batch_size * batch_length)
    hours   = [prefill / env_sps_random + (steps - prefill) / env_sps_policy + updates / ups] / 3600
PPO throughput comes from the ``throughput.json`` files that ``baselines/ppo_lstm_asym.py`` writes
(``--ppo-measurement``; it falls back to ``--ppo-sps``). PPO is env-bound: the scripted opponent
runs in Python, so its speed is close to the same on the 4070 and on the A100.

Examples:
    pixi run python scripts/budget.py measure --tag rtx4070
    pixi run python scripts/budget.py project --measurement runs/budget/measure_rtx4070.json
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import tempfile
import time
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "runs" / "budget"


# ----------------------------------------------------------------------------------------------
# measure
# ----------------------------------------------------------------------------------------------
def _import_nm512():
    import importlib.util

    for p in (str(ROOT), str(ROOT / "dreamer"), str(ROOT / "dreamer" / "nm512")):
        if p not in sys.path:
            sys.path.append(p)
    if "nm512_dreamer" not in sys.modules:
        spec = importlib.util.spec_from_file_location("nm512_dreamer", ROOT / "dreamer" / "nm512" / "dreamer.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["nm512_dreamer"] = mod
        spec.loader.exec_module(mod)
    import hideseek_suite
    import tools
    from parallel import Damy

    return sys.modules["nm512_dreamer"], hideseek_suite, tools, Damy


def measure(args: argparse.Namespace) -> dict:
    """Time the real agent on this machine. Returns (and saves) a measurement dict."""
    import torch

    dreamer, suite, tools, Damy = _import_nm512()
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="budget_"))
    cfg = suite.load_config(
        ["hideseek", args.method],
        device=args.device,
        compile=args.compile,
        task=f"hideseek_{args.role}",
        logdir=str(tmp),
    )
    cfg.traindir = tmp / "train_eps"
    cfg.evaldir = tmp / "eval_eps"
    cfg.num_actions = 9
    tools.set_seed_everywhere(0)
    envs = [Damy(dreamer.make_env(cfg, "train", i)) for i in range(cfg.envs)]
    logger = tools.Logger(tmp, 0)
    cache: collections.OrderedDict = collections.OrderedDict()
    sync = torch.cuda.synchronize if cfg.device.startswith("cuda") else (lambda: None)

    random_actor = tools.OneHotDist(torch.zeros(cfg.num_actions).repeat(cfg.envs, 1))

    def random_agent(o, d, s):
        a = random_actor.sample()
        return {"action": a, "logprob": random_actor.log_prob(a)}, None

    t0 = time.perf_counter()
    tools.simulate(random_agent, envs, cache, cfg.traindir, logger, limit=cfg.dataset_size, steps=args.prefill)
    env_sps_random = args.prefill / (time.perf_counter() - t0)

    if cfg.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    agent = dreamer.Dreamer(envs[0].observation_space, envs[0].action_space, cfg, logger, dreamer.make_dataset(cache, cfg)).to(cfg.device)
    agent.requires_grad_(requires_grad=False)
    dataset = agent._dataset

    def time_updates(fn, n: int) -> float:
        for _ in range(args.warmup):
            fn(next(dataset))
        sync()
        t = time.perf_counter()
        for _ in range(n):
            fn(next(dataset))
        sync()
        return n / (time.perf_counter() - t)

    ups_full = time_updates(agent._train, args.updates)
    ups_wm = time_updates(lambda d: agent._wm._train(d), args.updates)

    policy = lambda o, d, s: agent._policy(o, s, training=True)  # noqa: E731
    t0 = time.perf_counter()
    tools.simulate(policy, envs, cache, cfg.traindir, logger, limit=cfg.dataset_size, steps=args.policy_steps)
    sync()
    env_sps_policy = args.policy_steps / (time.perf_counter() - t0)

    mem = {}
    if cfg.device.startswith("cuda"):
        mem = {
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
            "gpu_name": torch.cuda.get_device_name(),
        }
    n_params = sum(p.numel() for p in agent.parameters())
    result = {
        "tag": args.tag,
        "method": args.method,
        "role": args.role,
        "device": cfg.device,
        "compile": bool(cfg.compile),
        "envs": cfg.envs,
        "batch_size": cfg.batch_size,
        "batch_length": cfg.batch_length,
        "train_ratio": cfg.train_ratio,
        "params_millions": n_params / 1e6,
        "updates_per_s": ups_full,
        "wm_updates_per_s": ups_wm,
        "env_steps_per_s_random": env_sps_random,
        "env_steps_per_s_policy": env_sps_policy,
        **mem,
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    DEFAULT_OUT.mkdir(parents=True, exist_ok=True)
    out = DEFAULT_OUT / f"measure_{args.tag}.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"wrote {out}")
    del agent
    if cfg.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return result


# ----------------------------------------------------------------------------------------------
# project
# ----------------------------------------------------------------------------------------------
@dataclass
class Throughput:
    """Speeds of one run on one device."""

    name: str
    ups: float  # full learner updates / s
    wm_ups: float  # world-model-only updates / s
    env_sps_random: float  # env steps / s, random actions
    env_sps_policy: float  # env steps / s, agent policy (inference on GPU)
    mem_gb: float  # peak GPU memory of one run
    gpu_mem_gb: float  # device memory
    ppo_sps: float  # PPO env steps / s, including its updates (ASSUMED until measured)


def dreamer_run_hours(t: Throughput, steps: float, prefill: float, pretrain: int, ratio: float,
                      batch: int, length: int, wm_only_updates: int = 0, prefill_with_policy: bool = False) -> tuple[float, float]:
    """(hours, learner updates) for one NM512 run on one GPU."""
    updates = pretrain + (steps - prefill) * ratio / (batch * length)
    pre_sps = t.env_sps_policy if prefill_with_policy else t.env_sps_random
    sec = prefill / pre_sps + (steps - prefill) / t.env_sps_policy + updates / t.ups + wm_only_updates / t.wm_ups
    return sec / 3600.0, updates


def project(args: argparse.Namespace) -> None:
    """Print the Stage 1 / Stage 2 budget tables."""
    ppo_note = "ASSUMED (no --ppo-measurement given)"
    if args.ppo_measurement:
        runs = [json.loads(pathlib.Path(f).read_text()) for f in args.ppo_measurement]
        args.ppo_sps = sum(r["env_steps_per_s"] for r in runs) / len(runs)
        ppo_note = f"MEASURED (mean of {len(runs)} run(s): " + ", ".join(
            f"{r['role']} {r['env_steps_per_s']:.0f} on {r.get('gpu_name') or r['device']}" for r in runs) + ")"
    if args.measurement:
        m = json.loads(pathlib.Path(args.measurement).read_text())
        local = Throughput(
            name=m.get("gpu_name", m["tag"]), ups=m["updates_per_s"], wm_ups=m["wm_updates_per_s"],
            env_sps_random=m["env_steps_per_s_random"], env_sps_policy=m["env_steps_per_s_policy"],
            mem_gb=m.get("peak_reserved_gb", 0.0), gpu_mem_gb=args.local_gpu_mem, ppo_sps=args.ppo_sps,
        )
        b, L, ratio = m["batch_size"], m["batch_length"], m["train_ratio"]
    else:
        local = Throughput("given", args.ups, args.wm_ups or args.ups * 2, args.env_sps, args.env_sps,
                           args.mem_gb, args.local_gpu_mem, args.ppo_sps)
        b, L, ratio = args.batch_size, args.batch_length, args.train_ratio
    f = args.a100_speedup
    # Learner work scales with the GPU. Env stepping is CPU-bound (scripted opponent in Python);
    # with --env-speedup 1.0 we assume Zaratan CPU cores match the local ones.
    a100 = Throughput(f"A100 (x{f:g} learner, ASSUMED)", local.ups * f, local.wm_ups * f,
                      local.env_sps_random * args.env_speedup, local.env_sps_policy * args.env_speedup,
                      local.mem_gb, args.a100_mem, args.ppo_sps * args.env_speedup)  # PPO is env-bound

    print("Assumptions")
    print(f"  batch {b} x {L}, train_ratio {ratio}: {ratio / (b * L):.3f} learner updates per env step")
    print(f"  Stage 1: {args.s1_steps:,.0f} steps x {args.seeds} seeds x 2 roles x methods {args.methods}")
    print(f"  Stage 2: {args.s2_phases} phases x {args.s2_steps:,.0f} steps x {len(args.s2_models)} models "
          f"{args.s2_models} x {args.s2_seeds} seeds; per phase {args.s2_prefill:,.0f} policy-prefill steps + "
          f"{args.s2_wm_updates:,} WM-only updates; cross-play {args.crossplay_episodes} episodes/cell")
    print(f"  PPO throughput {args.ppo_sps:,.0f} env steps/s incl. updates: {ppo_note}")
    print(f"  A100 learner speed-up x{f:g} over the local GPU: ASSUMED; re-run `measure` on Zaratan")
    print(f"  Packing: up to {args.pack} runs/GPU at {args.pack_efficiency:.0%} solo speed each: ASSUMED")
    print()

    for dev, n_gpus in ((local, args.local_gpus), (a100, args.gpus)):
        pack = max(1, min(args.pack, int(dev.gpu_mem_gb * 0.9 // max(dev.mem_gb, 1e-3)))) if dev.mem_gb else args.pack
        # Packed runs share the GPU: each runs at pack_eff of its solo speed (ASSUMED; the solo
        # learner already leaves part of the GPU idle on kernel-launch overhead).
        eff = 1.0 if pack == 1 else args.pack_efficiency
        print(f"=== {dev.name}: {dev.ups:.1f} upd/s, {dev.wm_ups:.1f} WM upd/s, env {dev.env_sps_policy:.0f} steps/s "
              f"(policy) / {dev.env_sps_random:.0f} (random); peak {dev.mem_gb:.2f} GB of {dev.gpu_mem_gb:.0f} GB "
              f"-> pack {pack} run(s)/GPU")
        # Stage 1
        h_dv3, upd = dreamer_run_hours(dev, args.s1_steps, args.s1_prefill, args.pretrain, ratio, b, L)
        h_ppo = args.s1_steps / dev.ppo_sps / 3600.0
        rows = []
        total_gpu_h = 0.0
        for meth in args.methods:
            n = args.seeds * 2
            h = h_ppo if meth == "ppo" else h_dv3
            gpu_h = n * h * args.ppo_gpu_share if meth == "ppo" else n * h / eff / pack
            total_gpu_h += gpu_h
            rows.append((meth, n, h, gpu_h))
        print(f"  Stage 1 (one Dreamer run: {upd:,.0f} updates)")
        print(f"    {'method':<8}{'runs':>6}{'h/run':>10}{'GPU-h':>10}")
        for meth, n, h, g in rows:
            print(f"    {meth:<8}{n:>6}{h:>10.2f}{g:>10.1f}")
        # Stage 2
        phase_h, phase_upd = dreamer_run_hours(dev, args.s2_steps, args.s2_prefill, 0, ratio, b, L,
                                               wm_only_updates=args.s2_wm_updates, prefill_with_policy=True)
        gens = range(1, args.s2_phases + 1)
        cells = sum(k for k in gens)  # cross-play vs every existing generation of the other role
        xp_h = cells * args.crossplay_episodes * 150 / dev.env_sps_policy / 3600.0
        run_h = args.s2_phases * phase_h + xp_h
        n2 = len(args.s2_models) * args.s2_seeds
        s2_gpu_h = n2 * run_h / eff / pack
        print(f"  Stage 2: {phase_h:.2f} h/phase ({phase_upd:,.0f} updates + {args.s2_wm_updates:,} WM-only), "
              f"cross-play {xp_h:.2f} h, {run_h:.1f} h per sequential chain; {n2} chains -> {s2_gpu_h:.1f} GPU-h")
        total = total_gpu_h + s2_gpu_h
        wall = total / max(n_gpus, 1)
        print(f"  TOTAL {total:.1f} GPU-h; ~{wall:.1f} h wall on {n_gpus} GPU(s) "
              f"(packed runs at {eff:.0%} solo speed; a Stage 2 chain is sequential: >= {run_h / eff:.1f} h wall)")
        print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="time the real agent on this GPU")
    m.add_argument("--tag", default="local")
    m.add_argument("--method", default="ours", choices=["ours", "dv3"])
    m.add_argument("--role", default="seeker", choices=["seeker", "hider"])
    m.add_argument("--device", default="cuda:0")
    m.add_argument("--compile", action="store_true", help="torch.compile like the A100 config (slow start)")
    m.add_argument("--prefill", type=int, default=2000)
    m.add_argument("--warmup", type=int, default=10)
    m.add_argument("--updates", type=int, default=100)
    m.add_argument("--policy-steps", type=int, default=2000)
    p = sub.add_parser("project", help="project Stage 1 + Stage 2 hours")
    p.add_argument("--measurement", help="JSON written by `measure`")
    p.add_argument("--ups", type=float, help="learner updates/s (if no --measurement)")
    p.add_argument("--wm-ups", type=float, default=None)
    p.add_argument("--env-sps", type=float, default=300.0)
    p.add_argument("--mem-gb", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--batch-length", type=int, default=64)
    p.add_argument("--train-ratio", type=float, default=256)
    p.add_argument("--local-gpu-mem", type=float, default=8.0, help="GB (RTX 4070 Laptop = 8)")
    p.add_argument("--a100-mem", type=float, default=40.0, help="GB (40 or 80)")
    p.add_argument("--a100-speedup", type=float, default=2.0, help="ASSUMED learner speed-up of an A100 over the local GPU")
    p.add_argument("--env-speedup", type=float, default=1.0, help="ASSUMED Zaratan/local CPU env speed ratio")
    p.add_argument("--pack", type=int, default=2, help="max runs packed per GPU (§10)")
    p.add_argument("--pack-efficiency", type=float, default=0.7, help="ASSUMED per-run speed when packed (1.0 = no slowdown)")
    p.add_argument("--gpus", type=int, default=4, help="A100s used concurrently on Zaratan")
    p.add_argument("--local-gpus", type=int, default=1, help="local GPUs")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--methods", nargs="+", default=["ppo", "dv3", "ours"])
    p.add_argument("--s1-steps", type=float, default=5e5)
    p.add_argument("--s1-prefill", type=float, default=5000)
    p.add_argument("--pretrain", type=int, default=100)
    p.add_argument("--s2-phases", type=int, default=8)
    p.add_argument("--s2-steps", type=float, default=1e5)
    p.add_argument("--s2-prefill", type=float, default=1e4)
    p.add_argument("--s2-wm-updates", type=int, default=5000)
    p.add_argument("--s2-models", nargs="+", default=["ours", "dv3"])
    p.add_argument("--s2-seeds", type=int, default=2)
    p.add_argument("--crossplay-episodes", type=int, default=200)
    p.add_argument("--ppo-sps", type=float, default=1100.0, help="PPO env steps/s incl. updates (fallback)")
    p.add_argument("--ppo-measurement", nargs="*", default=[], help="throughput.json files from ppo_lstm_asym.py")
    p.add_argument("--ppo-gpu-share", type=float, default=0.25, help="fraction of a GPU a PPO run occupies")
    args = ap.parse_args()
    if args.cmd == "measure":
        measure(args)
    else:
        if not args.measurement and args.ups is None:
            ap.error("project needs --measurement or --ups")
        project(args)


if __name__ == "__main__":
    main()
