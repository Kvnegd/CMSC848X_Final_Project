"""Matched belief / prior actors co-trained with one shared, updated world model (docs/CAMGAME_AUDIT.md section 9).

One process per (role, training seed):
- one world model, initialised from the role's tracker checkpoint (``--wm``), shared by a belief actor and a prior
  actor that start from identical weights (same seed) and differ only in the grid they read;
- each cycle, ``--envs`` rounds against fixed opponents: the first half played by the belief actor, the second
  half by the prior actor, on the same seeds (paired starts); each arm's rounds go to its own replay;
- world-model updates (all losses, including the belief cross-entropy on the privileged true cell) on batches
  drawn half from each arm's replay; then each arm's actor-critic on starts from its own replay, the same number
  of updates per arm;
- checkpoints ``<logdir>/{belief,prior}/final.pt`` each contain the final shared world model; ``run_meta.json``
  in each arm directory records the arm, its config and the world model's digest.

    pixi run python scripts/camgame/train_matched.py --role seeker --seed 0 --cycles 40 \
        --wm runs/camgame/tracker_F/seeker_s0/ckpt_12000.pt --opponents scripted_medium \
        --configs camgame recipe_v2 --logdir runs/camgame/matched_F/seeker/s0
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

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.core import CamGameConfig  # noqa: E402
from hideseek.camgame.vecenv import VecCamGame  # noqa: E402

ARMS = ("belief", "prior")


def _maps(spec: str) -> tuple[str, ...]:
    from hideseek.camgame.maps import pools

    return tuple(pools()[spec]) if spec in ("train", "heldout", "web") else (spec,)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()


def build_pair(configs: list[str], seed: int, wm_path: pathlib.Path, device: str | None = None, role: str | None = None):
    """Belief and prior agents with identical initial actor/critic weights sharing one world model loaded from
    ``wm_path`` (its ``_wm.*`` weights)."""
    import torch

    from dreamer.camgame_agent import CamAgent, load_config

    over = {"device": device} if device else {}
    if role:
        over["role"] = role  # the filtered belief's field of view
    agents = {}
    for arm in ARMS:
        torch.manual_seed(seed)  # same seed -> identical initial actor and critic weights in both arms
        agents[arm] = CamAgent(load_config(list(configs) + [f"arm_{arm}"], seed=seed, **over))
    from dreamer.camgame_agent import load_world_model

    owner = agents[ARMS[0]]
    new_heads = load_world_model(owner, wm_path)  # only the exposure head may be new
    for arm in ARMS[1:]:
        agents[arm].share_world_model(owner._wm)
        assert agents[arm]._wm is owner._wm
    agents["_new_heads"] = new_heads
    return agents


def optimizer_states(agent) -> dict:
    """Adam moments of the three optimizers (NM512's Optimizer is not a Module, so state_dict() lacks them)."""
    return {"model": agent._wm._model_opt._opt.state_dict(), "actor": agent._task_behavior._actor_opt._opt.state_dict(),
            "value": agent._task_behavior._value_opt._opt.state_dict()}


def load_optimizer_states(agent, st: dict) -> None:
    agent._wm._model_opt._opt.load_state_dict(st["model"])
    agent._task_behavior._actor_opt._opt.load_state_dict(st["actor"])
    agent._task_behavior._value_opt._opt.load_state_dict(st["value"])


def exposure_check(agent, recs: list, role: int) -> dict:
    """Exposure head on recorded rounds (BE.load_round format): AUC, Brier (and the base-rate Brier), mean prediction
    vs rate, from posterior latents filtered with this role's own observations."""
    import torch

    from hideseek.camgame.belief_eval import rec_layout
    from hideseek.camgame.grid import map_image

    wm = agent._wm
    ps, ys = [], []
    for r in recs:
        T1 = len(r["tag"])
        act = r["action"][:, role].astype(np.int64)
        onehot = np.zeros((1, T1, C.NUM_ACTIONS), np.float32)
        ok = act >= 0
        ok[0] = False
        onehot[0, ok, act[ok]] = 1.0
        lay = rec_layout(r)
        is_first = np.zeros((1, T1), np.float32)
        is_first[0, 0] = 1.0
        batch = {"image": r["image"][None, :, role], "map": np.broadcast_to(map_image(lay), (1, T1) + map_image(lay).shape).copy(),
                 "pose": r["obs_pose"][None, :, role], "clock": r["clock"][None], "action": onehot, "is_first": is_first,
                 "is_terminal": np.zeros((1, T1), np.float32)}
        with torch.no_grad():
            data = wm.preprocess(batch)
            post, _ = wm.dynamics.observe(wm.encoder(data), data["action"], data["is_first"])
            ps.append(torch.sigmoid(wm.heads["exposure"](wm.dynamics.get_feat(post)))[0, 1:].float().cpu().numpy())
        ys.append(np.asarray(r["in_view"])[1:, 1 - role].astype(float))
    return _exposure_stats(np.concatenate(ps), np.concatenate(ys))


def tie_aware_auc(pos: np.ndarray, neg: np.ndarray):
    """P(score of a positive > score of a negative) + 0.5 P(equal); None if a class is empty (review RD-09: the
    earlier rank formula gave ties no half credit, so a constant predictor scored 0.0 instead of 0.5)."""
    if len(pos) == 0 or len(neg) == 0:
        return None
    ns = np.sort(np.asarray(neg, float))
    lo = np.searchsorted(ns, pos, side="left")
    hi = np.searchsorted(ns, pos, side="right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(ns)))


def _exposure_stats(p: np.ndarray, y: np.ndarray) -> dict:
    pos, neg = p[y > 0.5], p[y < 0.5]
    auc = tie_aware_auc(pos, neg)
    return {"n": int(len(p)), "rate": float(y.mean()), "pred_mean": float(p.mean()), "auc": auc,
            "brier": float(np.mean((p - y) ** 2)), "brier_base_rate": float(np.mean((y.mean() - y) ** 2))}


def batch_tag_stats(batch: dict, sign: float) -> dict:
    """Tag content of a training batch: share of sequences containing a tag event and tag events per sequence."""
    r = np.asarray(batch["reward"]) * sign  # [B, L]; role-signed, a tag is +1
    tags = r > 0.5
    return {"seq_with_tag": float(tags.any(1).mean()), "tags_per_seq": float(tags.sum(1).mean()), "n_seq": int(r.shape[0])}


def cycle_check(agent, buf: dict, envs: np.ndarray, role: int, near: float = 1.6) -> dict:
    """On the rounds this arm just played: the reward head's role-signed prediction at real tags, near-misses
    (centres within ``near`` m, no tag within 3 steps, no freeze) and ordinary steps, the belief's probability on
    the true cell and mean-position error while the opponent is visible and after losing sight, and the realised
    tag rate per step. Posterior filtering with the arm's own observations (no gradient)."""
    import torch

    from hideseek.camgame.belief_eval import since_seen
    from hideseek.camgame.grid import cell_centers, map_image, walkable_mask

    sign = 1.0 if role == C.SEEKER else -1.0
    n, T1 = len(envs), buf["tag"].shape[1]
    act = buf["action"][envs, :, role].astype(np.int64)
    onehot = np.zeros((n, T1, C.NUM_ACTIONS), np.float32)
    ok = act >= 0
    ok[:, 0] = False
    onehot[ok, act[ok]] = 1.0
    lays = [str(buf["layout"][e]) for e in envs]
    is_first = np.zeros((n, T1), np.float32)
    is_first[:, 0] = 1.0
    batch = {"image": buf["image"][envs, :, role], "map": np.stack([np.broadcast_to(map_image(l), (T1,) + map_image(l).shape) for l in lays]),
             "pose": buf["pose"][envs, :, role], "clock": buf["clock"][envs], "action": onehot, "is_first": is_first,
             "is_terminal": np.zeros((n, T1), np.float32)}
    wm = agent._wm
    with torch.no_grad():
        data = wm.preprocess(batch)
        post, _ = wm.dynamics.observe(wm.encoder(data), data["action"], data["is_first"])
        feat = wm.dynamics.get_feat(post)
        rhat = (wm.heads["reward"](feat).mode()[..., 0] * sign).cpu().numpy()
        mask = torch.as_tensor(np.stack([walkable_mask(l) for l in lays]).astype(np.float32)[:, None, :], device=feat.device)
        probs = torch.softmax(wm.belief_logits(feat, mask), -1).cpu().numpy()
        pexp = torch.sigmoid(wm.heads["exposure"](feat)).float().cpu().numpy() if "exposure" in wm.heads else None
    tag = buf["tag"][envs].astype(bool)
    near_tag = np.zeros_like(tag)
    for i in range(n):
        for t in np.flatnonzero(tag[i]):
            near_tag[i, max(0, t - 3):t + 4] = True
    nm = (~near_tag) & (buf["dist"][envs] <= near) & (buf["freeze"][envs] == 0)
    ordinary = ~near_tag & ~nm
    ordinary[:, 0] = False
    centers = cell_centers()
    cells = buf["opp_cell"][envs, :, role].astype(np.int64)
    p_true = np.take_along_axis(probs, cells[..., None], -1)[..., 0]
    err = np.linalg.norm(probs @ centers - buf["true_pose"][envs, :, 1 - role, :2], axis=-1)
    since = np.stack([since_seen(buf["in_view"][e, :, role]) for e in envs])
    m = lambda v, sel: float(v[sel].mean()) if sel.any() else None  # noqa: E731
    from hideseek.camgame.replay import visitation

    cover = np.array([visitation(buf["true_pose"][e, :, role, :2])[-1].sum() for e in envs])
    return {"cover_cells_2m_per_round": float(cover.mean()),
            "reward_pred_at_tags": m(rhat, tag), "reward_pred_near_miss": m(rhat, nm), "reward_pred_ordinary": m(rhat, ordinary),
            "n_tags": int(tag.sum()), "n_near_miss": int(nm.sum()), "real_tag_rate_per_step": float(tag[:, 1:].mean()),
            "belief_p_true_visible": m(p_true, since == 0), "belief_err_visible_m": m(err, since == 0),
            "belief_p_true_lost": m(p_true, since > 0), "belief_err_lost_m": m(err, since > 0),
            "share_steps_visible": float((since == 0).mean()),
            "exposure_head_on_own_rounds": (_exposure_stats(pexp[:, 1:].ravel(), buf["in_view"][envs, 1:, 1 - role].astype(float).ravel())
                                            if pexp is not None else None)}


def real_components(buf: dict, envs: np.ndarray, role: int, kappa: float, cb: dict) -> dict:
    """Mean real return per round by component (hideseek/camgame/rewards.py) on the rounds an arm just played."""
    from hideseek.camgame.rewards import round_components

    rows = [round_components(buf["tag"][e], buf["in_view"][e], buf["true_pose"][e, :, role, :2], role, kappa,
                             float(cb.get("scale", 0.0)), int(cb.get("cap_cells", 50))) for e in envs]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=C.ROLE_NAMES, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wm", required=True, help="tracker checkpoint that initialises the shared world model")
    ap.add_argument("--opponents", nargs="+", default=["scripted_medium"], help="fixed scripted opponents (balanced over envs)")
    ap.add_argument("--cycles", type=int, default=40)
    ap.add_argument("--envs", type=int, default=16, help="rounds per cycle (split evenly over the arms, same seeds)")
    ap.add_argument("--arms", nargs="+", choices=("belief", "prior"), default=["belief", "prior"],
                    help="actors trained on the shared world model (one arm = a single-actor run; audit 10.13)")
    ap.add_argument("--updates-per-cycle", type=int, default=0,
                    help="world-model and per-arm actor updates per cycle (0: from --envs and --replay-ratio)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--replay-ratio", type=float, default=16.0, help="replayed frames per collected frame (pooled)")
    ap.add_argument("--capacity", type=int, default=75_000, help="replay steps per arm")
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--configs", nargs="+", default=["camgame", "recipe_v2"])
    ap.add_argument("--round-steps", type=int, default=C.ROUND_STEPS, help="shorter rounds for smoke tests only")
    ap.add_argument("--maps", default="train")
    ap.add_argument("--preload", default="", help="recorded chase directory: a fixed store of its first rounds (train split)")
    ap.add_argument("--preload-rounds", type=int, default=200)
    ap.add_argument("--device", default=None)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--exposure-warmup", type=int, default=1000,
                    help="world-model-only updates on the store when the exposure head is new, before any actor update")
    ap.add_argument("--exposure-min-auc", type=float, default=0.75, help="stop if the fitted exposure head scores below this")
    ap.add_argument("--dev-data", default="runs/camgame/chases/v6", help="recorded chases whose heldout split validates the exposure head")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <logdir>/<arm>/latest.pt; replays from <logdir>/<arm>/replay.npz when saved at the end of a run, else empty")
    ap.add_argument("--keep-every", type=int, default=10, help="also keep <arm>/c<cycle>.pt every this many cycles (learning curves)")
    ap.add_argument("--allow-empty-replay", action="store_true", help="resume without saved replays (not exact)")
    a = ap.parse_args()
    global ARMS
    ARMS = tuple(a.arms)
    assert a.envs % len(ARMS) == 0
    role = C.ROLE_NAMES.index(a.role)
    opp_role = 1 - role
    logdir = ROOT / a.logdir
    for arm in ARMS:
        (logdir / arm).mkdir(parents=True, exist_ok=True)

    import torch

    from dreamer.camgame_provenance import sha256_file
    from dreamer.camgame_selfplay import AgentController, collect_round, episode_rows, rss_mb, summarize_rounds
    from hideseek.camgame.replay import RoundReplay

    frac = float(os.environ.get("DREAMCATCHER_GPU_FRACTION", "0") or 0)
    if frac > 0 and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(frac)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    game = CamGameConfig(round_steps=a.round_steps, layouts=_maps(a.maps))
    agents = build_pair(a.configs, a.seed, ROOT / a.wm, a.device, role=a.role)
    new_heads = agents.pop("_new_heads")
    wm_meta_p = (ROOT / a.wm).parent / "run_meta.json"  # review RD-07: the world model must be this role's and family's
    if wm_meta_p.exists():
        wm_meta = json.loads(wm_meta_p.read_text())
        if wm_meta.get("role") != a.role:
            raise SystemExit(f"{a.wm} was trained for the {wm_meta.get('role')}, not the {a.role}")
        if bool(wm_meta["config"].get("belief_grad", True)) != bool(agents[ARMS[0]]._config.belief_grad):
            raise SystemExit(f"{a.wm}: belief_grad {wm_meta['config'].get('belief_grad')} differs from this run's configs {a.configs}")
    cfg = agents[ARMS[0]]._config
    kappa = float(getattr(cfg, "exposure_penalty", 0.0) or 0.0)
    if kappa > 0 and role != C.HIDER:
        raise SystemExit("the exposure penalty is a Hider-only training reward (docs/CAMGAME_AUDIT.md 10)")
    cb = getattr(cfg, "coverage_bonus", None) or {}
    if float(cb.get("scale", 0.0)) > 0 and role != C.SEEKER:
        raise SystemExit("the coverage bonus is a Seeker-only training reward (docs/CAMGAME_AUDIT.md 9.2)")
    B, L = cfg.batch_size, cfg.batch_length
    T1 = game.round_steps + 1
    half = a.envs // len(ARMS)  # rounds per arm per cycle
    replays = {arm: RoundReplay(a.capacity, T1, seed=a.seed * 10 + i) for i, arm in enumerate(ARMS)}
    store = None
    if a.preload:  # fixed scripted store, never overwritten; streamed in (memory)
        from hideseek.camgame.belief_eval import load_round
        from hideseek.camgame.replay import role_episode

        from hideseek.camgame.inventory import checked_files

        files = checked_files(ROOT / a.preload, "train", a.preload_rounds)  # validated inventory when present (RD-02)
        store = RoundReplay(len(files) * T1, T1, seed=a.seed * 10 + 7)  # capacity is in steps
        for f in files:
            store.add(role_episode(load_round(f), role), {"source": "scripted_preload", "file": f.name})
    n_wm = a.updates_per_cycle or max(1, int(round(a.envs * T1 * a.replay_ratio / (B * L))))  # world model: pooled data
    n_actor = n_wm  # per arm, the same number of actor-critic updates
    coverage = getattr(cfg, "replay_coverage", "chunk")
    start_cycle = 1
    restored: list = []
    rng_restore = None
    if a.resume and not all((logdir / arm / "latest.pt").exists() for arm in ARMS):
        raise SystemExit(f"--resume: {logdir} lacks latest.pt for {ARMS} (review RD-04: never silently start over)")
    if a.resume:
        for arm in ARMS:
            ck = agents[arm].load(logdir / arm / "latest.pt", strict=True)
            if "optimizers" in ck:
                load_optimizer_states(agents[arm], ck["optimizers"])
            start_cycle = int(ck["cycle"]) + 1
        for arm in ARMS[1:]:
            agents[arm].share_world_model(agents[ARMS[0]]._wm)
        new_heads = []
        c0 = start_cycle - 1
        snap = logdir / f"snapshot_c{c0}.json"  # published generation (review round 3, RD-04); older runs: replay.npz
        if snap.exists():
            sj = json.loads(snap.read_text())
            for arm in ARMS:
                rp = logdir / arm / f"replay_c{c0}.npz"
                if sha256_file(rp) != sj["files"][f"{arm}/replay_c{c0}.npz"]:
                    raise SystemExit(f"{rp} does not match its published snapshot")
                replays[arm].load(rp)
                restored.append(arm)
        else:
            for arm in ARMS:
                rp = logdir / arm / "replay.npz"
                if rp.exists() and json.loads((logdir / arm / "replay_cycle.json").read_text())["cycle"] == c0:
                    replays[arm].load(rp)
                    restored.append(arm)
        if len(restored) != len(ARMS) and not a.allow_empty_replay:
            raise SystemExit(f"--resume after cycle {start_cycle - 1}: saved replays found for {restored} only "
                             "(pass --allow-empty-replay to continue with empty replays)")
        rng_p = logdir / f"rng_state_c{c0}.pt"
        if not rng_p.exists():
            rng_p = logdir / "rng_state.pt"  # the fixed store's sampling RNG and torch's RNGs, saved with the replays (RD-04)
        rs = torch.load(rng_p, weights_only=False) if rng_p.exists() else None
        if rs is None or rs.get("cycle") != start_cycle - 1:
            if not a.allow_empty_replay:
                raise SystemExit(f"--resume after cycle {start_cycle - 1}: rng_state.pt missing or of cycle "
                                 f"{None if rs is None else rs.get('cycle')} (pass --allow-empty-replay to continue anyway)")
            rs = None
        rng_restore = rs  # applied after the exposure check below, which samples the RSSM (review round 2, RD-04)
        print(f"[{a.role}/s{a.seed}] resumed after cycle {start_cycle - 1}; replays restored for {restored or 'none (restart empty)'}",
              flush=True)
    exposure_fit = None
    if "exposure" in agents[ARMS[0]]._wm.heads:
        from hideseek.camgame.belief_eval import load_split

        dev = load_split(ROOT / a.dev_data, "heldout", 20)
        if any(k.startswith("heads.exposure.") for k in new_heads):
            if store is None:
                raise SystemExit("a new exposure head needs --preload (it is fit on the store before any actor update)")
            for _ in range(a.exposure_warmup):
                agents[ARMS[0]].train_step(store.sample(B, L, coverage=coverage)[0], world_model=True, actor=False)
        exposure_fit = {"warmup_updates": a.exposure_warmup if new_heads else 0, "dev_heldout_20": exposure_check(agents[ARMS[0]], dev, role)}
        del dev
        print(f"[{a.role}/s{a.seed}] exposure head on dev rounds: {exposure_fit['dev_heldout_20']}", flush=True)
        if (exposure_fit["dev_heldout_20"]["auc"] or 0.0) < a.exposure_min_auc:
            raise SystemExit(f"exposure head AUC {exposure_fit['dev_heldout_20']['auc']} < {a.exposure_min_auc}")
    if rng_restore is not None:
        if store is not None and rng_restore.get("store") is not None:
            store._rng.bit_generator.state = rng_restore["store"]
        torch.set_rng_state(rng_restore["torch_cpu"])
        if torch.cuda.is_available() and rng_restore.get("torch_cuda") is not None:
            torch.cuda.set_rng_state_all(rng_restore["torch_cuda"])
        print(f"[{a.role}/s{a.seed}] restored store and torch RNG states of cycle {start_cycle - 1}", flush=True)
    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    assign = [a.opponents[e % len(a.opponents)] for e in range(half)] * len(ARMS)  # same opponents for every arm
    vec = VecCamGame(a.envs, a.workers, game)
    base = {"kind": "matched", "role": a.role, "argv": sys.argv, "args": vars(a), "commit": commit, "dirty": dirty,
            "game": dict(game.__dict__), "wm_init_checkpoint": a.wm, "wm_init_sha256": sha256_file(ROOT / a.wm),
            "opponents_by_env": assign, "updates_per_cycle": {"world_model": n_wm, "actor_per_arm": n_actor},
            "preload": {"dir": a.preload, "rounds": store.size if store is not None else 0,
                        "batch_mix": "world model 1/2 store + 1/4 per arm; actor 1/2 own + 1/2 store"} if store is not None else None,
            "host": platform.node(), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_memory_fraction": frac or None, "start": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "new_heads": new_heads, "exposure_fit": exposure_fit, "start_cycle": start_cycle,
            "rewards": {"tag": "+1 Seeker / -1 Hider per tag", "coverage_bonus": dict(cb), "exposure_penalty": kappa}}
    for arm in ARMS:
        meta = {**base, "arm": arm, "config": vars(agents[arm]._config)}
        name = "run_meta.json" if start_cycle == 1 else f"run_meta_resume_c{start_cycle}.json"
        (logdir / arm / name).write_text(json.dumps(meta, indent=1, default=str))
    log = open(logdir / "metrics.jsonl", "a")
    t_run = time.time()

    def save(name: str, cycle: int) -> None:
        digest = agents[ARMS[0]].world_model_digest()
        for arm in ARMS:
            agents[arm].save(logdir / arm / name, {
                "cycle": cycle, "commit": commit, "arm": arm, "role": a.role, "seed": a.seed, "configs": list(a.configs),
                "kind": "matched", "wm_checkpoint": str(pathlib.Path(a.logdir) / "shared_world_model"), "wm_sha256": digest,
                "optimizers": optimizer_states(agents[arm])})

    for cycle in range(start_cycle, a.cycles + 1):
        t0 = time.time()
        ctrls = []
        for i, arm in enumerate(ARMS):
            c = AgentController(agents[arm], role, f"matched_{arm}", training=True)
            c.start(np.arange(i * half, (i + 1) * half))
            ctrls.append(c)
        specs = []
        for e in range(a.envs):
            pair = [None, None]
            pair[role], pair[opp_role] = "current", assign[e]
            specs.append(tuple(pair))
        cycle_seeds = [30_000_000 + 1_000_000 * a.seed + cycle * 1000 + (e % half) for e in range(a.envs)]
        buf = collect_round(vec, cycle_seeds, specs, ctrls)
        t_collect = time.time() - t0
        for i, arm in enumerate(ARMS):
            for e in range(i * half, (i + 1) * half):
                replays[arm].add(episode_rows(buf, e, role), {"cycle": cycle, "opponent": assign[e], "seed": cycle_seeds[e]})
        t1 = time.time()
        acc: dict[str, dict[str, list]] = {"world_model": {}, **{arm: {} for arm in ARMS}}
        sign = 1.0 if role == C.SEEKER else -1.0
        tagstats: dict[str, list] = {}  # "<update>/<source>" -> per-batch stats
        # The first cycle of a run only fills the replays; so does the first cycle after a resume without saved replays.
        if cycle > 1 and (cycle > start_cycle or len(restored) == len(ARMS)):
            for _ in range(n_wm):
                if store is None:
                    parts = [replays[arm].sample(B // len(ARMS), L, coverage=coverage)[0] for arm in ARMS]
                else:  # half from the scripted store, the other half split over the arms
                    q = max(1, (B // 2) // len(ARMS))
                    parts = [store.sample(max(1, B - len(ARMS) * q), L, coverage=coverage)[0]] + [replays[arm].sample(q, L, coverage=coverage)[0] for arm in ARMS]
                for src, part in zip(["store"] + list(ARMS) if store is not None else list(ARMS), parts):
                    tagstats.setdefault(f"world_model/{src}", []).append(batch_tag_stats(part, sign))
                batch = {k: np.concatenate([p[k] for p in parts], 0) for k in parts[0]}
                for k, v in agents[ARMS[0]].train_step(batch, world_model=True, actor=False).items():
                    acc["world_model"].setdefault(k, []).append(v)
            for arm in ARMS:
                for _ in range(n_actor):
                    if store is None:
                        batch, _ = replays[arm].sample(B, L, coverage=coverage)
                        tagstats.setdefault(f"actor_{arm}/own", []).append(batch_tag_stats(batch, sign))
                    else:  # half own rounds, half the scripted store
                        h = max(1, B // 2)
                        parts = [replays[arm].sample(h, L, coverage=coverage)[0], store.sample(max(1, B - h), L, coverage=coverage)[0]]
                        for src, part in zip(("own", "store"), parts):
                            tagstats.setdefault(f"actor_{arm}/{src}", []).append(batch_tag_stats(part, sign))
                        batch = {k: np.concatenate([p[k] for p in parts], 0) for k in parts[0]}
                        batch["src"] = np.array([1] * len(parts[0]["is_first"]) + [0] * len(parts[1]["is_first"]))
                    for k, v in agents[arm].train_step(batch, world_model=False, actor=True).items():
                        acc[arm].setdefault(k, []).append(v)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        checks = {arm: cycle_check(agents[arm], buf, np.arange(i * half, (i + 1) * half), role) for i, arm in enumerate(ARMS)}
        tag_mix = {k: {"seq_with_tag": float(np.mean([x["seq_with_tag"] for x in v])), "tags_per_seq": float(np.mean([x["tags_per_seq"] for x in v])),
                       "sequences": int(sum(x["n_seq"] for x in v))} for k, v in tagstats.items()}
        row = {"cycle": cycle, "wall_s": round(time.time() - t_run, 1), "collect_s": round(t_collect, 1),
               "update_s": round(time.time() - t1, 1),
               "matchups": {arm: summarize_rounds({k: (v[i * half:(i + 1) * half] if isinstance(v, np.ndarray) and v.shape[:1] == (a.envs,) else v)
                                                   for k, v in buf.items()}, [specs[e] for e in range(i * half, (i + 1) * half)])
                            for i, arm in enumerate(ARMS)},
               "world_model": {k: float(np.mean(v)) for k, v in acc["world_model"].items()
                               if k in ("belief_ce", "belief_p_true", "image_loss", "reward_loss", "kl", "exposure_loss",
                                        "exposure_pred_mean", "exposure_rate")},
               "learner": {arm: {k: float(np.mean(v)) for k, v in acc[arm].items()
                                 if k in ("actor_entropy", "value_mean", "imag_reward_mean", "imag_bonus_mean", "imag_starts",
                                          "imag_exposure_mean", "imag_tag_reward_store", "imag_tag_reward_own", "imag_tag_freezes")}
                           for arm in ARMS},
               "real_returns_per_round": {arm: real_components(buf, np.arange(i * half, (i + 1) * half), role, kappa, cb)
                                          for i, arm in enumerate(ARMS)},
               "check_on_own_rounds": checks, "batch_tag_content": tag_mix,
               "real_exploration_return_per_round": ({arm: float(cb["scale"]) * min(float(cb["cap_cells"]), checks[arm]["cover_cells_2m_per_round"] - 1)
                                                      for arm in ARMS} if float(cb.get("scale", 0.0)) > 0 else None),
               "imagined_vs_real_reward_per_step": {arm: {"imagined": row_l.get("imag_reward_mean"), "real": checks[arm]["real_tag_rate_per_step"]}
                                                    for arm, row_l in ((arm, {k: float(np.mean(v)) for k, v in acc[arm].items()}) for arm in ARMS)},
               "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
               "host_rss_mb": round(rss_mb([os.getpid()] + [p.pid for p in vec._procs]), 0)}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"[{a.role}/s{a.seed}] cycle {cycle}: " + " ".join(
            f"{arm} tags {next(iter(row['matchups'][arm].values()))['mean_tags']:.2f} ent {row['learner'][arm].get('actor_entropy', float('nan')):.2f}"
            for arm in ARMS), flush=True)
        if cycle % a.save_every == 0 or cycle == a.cycles:
            save("latest.pt", cycle)
        if a.keep_every and cycle % a.keep_every == 0:
            save(f"c{cycle}.pt", cycle)
    save("final.pt", a.cycles)
    # Publish this cycle's generation for an exact continuation (--resume with a larger --cycles): per-cycle files,
    # never overwritten, then a completion record with their digests written last (review round 3, RD-04).
    files = {}
    for arm in ARMS:
        rp = logdir / arm / f"replay_c{a.cycles}.npz"
        replays[arm].save(rp)
        files[f"{arm}/replay_c{a.cycles}.npz"] = sha256_file(rp)
        files[f"{arm}/c{a.cycles}.pt"] = sha256_file(logdir / arm / f"c{a.cycles}.pt") if (logdir / arm / f"c{a.cycles}.pt").exists() else None
        (logdir / arm / "replay_cycle.json").write_text(json.dumps({"cycle": a.cycles}))
    rng_p = logdir / f"rng_state_c{a.cycles}.pt"
    torch.save({"cycle": a.cycles, "store": store._rng.bit_generator.state if store is not None else None,
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, str(rng_p) + ".tmp")
    os.replace(str(rng_p) + ".tmp", rng_p)
    files[rng_p.name] = sha256_file(rng_p)
    (logdir / f"snapshot_c{a.cycles}.json.tmp").write_text(json.dumps({"cycle": a.cycles, "arms": list(ARMS), "files": files}, indent=1))
    os.replace(logdir / f"snapshot_c{a.cycles}.json.tmp", logdir / f"snapshot_c{a.cycles}.json")
    vec.close()
    (logdir / "done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"))


if __name__ == "__main__":
    main()
