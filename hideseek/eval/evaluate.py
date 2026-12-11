"""Batched evaluator over the fixed evaluation episode list (AGENTS.md §8).

Both roles are played by *batched policies* that receive only public data:
  * learned policies (Dreamer, PPO, random) get the flat 28-dim observation and ``is_first``;
  * scripted bots get a ``BotView`` (their own public observation, own pose, static map).
Privileged state is read by the evaluator only to score the episode (tags, occlusion, probe
errors); it is never passed to a policy (AGENTS.md §6.4).

Policy specs (``--seeker`` / ``--hider``):
  scripted_easy | scripted_medium | scripted_hard | random | random_walk |
  ppo:<checkpoint.pt> | dreamer:<checkpoint.pt>   (Dreamer also needs --dreamer-configs)

Example:
  pixi run python -m hideseek.eval.evaluate --seeker dreamer:runs/s1/ours/seeker/s0/latest.pt \
      --dreamer-configs hideseek ours --hider scripted_medium --out runs/s1/ours/seeker/s0/eval/latest.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
import types
from typing import Any, Optional, Protocol, Sequence

import numpy as np

from hideseek.bots.view import BotView, make_bot_view
from hideseek.ckpt_compat import load_agent_state_dict
from hideseek.env import constants as C
from hideseek.env.adapters.single_agent import make_opponent
from hideseek.env.core import CoreConfig, HideSeekCore, flat_to_dict
from hideseek.eval.metrics import (IMAG_HORIZON, IMAG_SAMPLES, EpisodeRecord, ProbeStats, aggregate, aggregate_by_preset,
                                   episode_analysis)
from hideseek.runmeta import find_run_meta

ROOT = pathlib.Path(__file__).resolve().parents[2]
EVAL_SEED0 = 10_000
EPISODES_PER_PRESET = 100


def eval_episodes(n_per_preset: int = EPISODES_PER_PRESET, seed0: int = EVAL_SEED0) -> list[tuple[int, str]]:
    """The fixed list (AGENTS.md §8): for preset index i (A, B, C, D), seeds seed0 + 100 i + j, j < n.

    With the default n = 100 that is 400 episodes: 10_000-10_099 on A, ..., 10_300-10_399 on D.
    """
    return [(seed0 + i * EPISODES_PER_PRESET + j, p) for i, p in enumerate(C.PRESET_NAMES) for j in range(n_per_preset)]


def episode_rngs(seed: int) -> tuple[int, np.random.Generator, np.random.Generator]:
    """Core seed and per-role policy RNGs of one evaluation episode (independent of batching)."""
    core_ss, s_ss, h_ss = np.random.SeedSequence(seed).spawn(3)
    return int(core_ss.generate_state(1)[0]), np.random.default_rng(s_ss), np.random.default_rng(h_ss)


# ----------------------------------------------------------------------------------------------
# Batched policies
# ----------------------------------------------------------------------------------------------
class BatchPolicy(Protocol):
    """A policy for one role over ``n`` env slots. It never receives privileged data."""

    needs_views: bool
    has_probe: bool

    def reset(self, n: int) -> None:
        """Allocate state for ``n`` env slots."""

    def begin_episode(self, i: int, rng: np.random.Generator) -> None:
        """Slot ``i`` starts a new episode; ``rng`` is that episode's own generator."""

    def act(self, obs: np.ndarray, is_first: np.ndarray, views: Optional[list]) -> np.ndarray:
        """Actions (int64[n]) for observations ``obs`` (float32[n, 28])."""
        ...


class ScriptedBatch:
    """One scripted bot (or random / random-walk policy) per slot, acting on BotViews."""

    needs_views = True
    has_probe = False

    def __init__(self, spec: str, role: int) -> None:
        self.spec, self.role = spec, role

    def reset(self, n: int) -> None:
        self._bots = [make_opponent(self.spec, self.role) for _ in range(n)]

    def begin_episode(self, i: int, rng: np.random.Generator) -> None:
        self._bots[i].reset(rng)

    def act(self, obs: np.ndarray, is_first: np.ndarray, views: Optional[list]) -> np.ndarray:
        assert views is not None
        return np.array([b.act(v) for b, v in zip(self._bots, views)], dtype=np.int64)


class DreamerBatch:
    """A trained NM512 agent (inference only) with an optional opponent-head probe.

    The policy path is NM512's own ``Dreamer._policy`` on the 8 public keys + episode flags.
    The probe decodes ``heads['opponent']`` on the posterior feature *after* the action is
    chosen; it never influences actions (AGENTS.md §6.3).
    """

    needs_views = False

    def __init__(self, agent: Any, sample: bool = False, imag_samples: int = IMAG_SAMPLES) -> None:
        self.agent = agent
        self.sample = sample
        self.imag_samples = imag_samples
        self.has_probe = "opponent" in agent._wm.heads

    def reset(self, n: int) -> None:
        self.n = n
        self._state = None
        self._last_latent = None
        self._hist: list[list] = [[] for _ in range(n)]  # per slot: (latent_i, action_i) per step

    def begin_episode(self, i: int, rng: np.random.Generator) -> None:
        self._hist[i] = []

    def act(self, obs: np.ndarray, is_first: np.ndarray, views: Optional[list]) -> np.ndarray:
        import torch

        batch = flat_to_dict(obs)
        assert not any(k.startswith("priv_") for k in batch)
        batch["is_first"] = is_first.astype(bool)
        batch["is_last"] = np.zeros(len(obs), dtype=bool)
        batch["is_terminal"] = np.zeros(len(obs), dtype=bool)
        with torch.no_grad():
            out, self._state = self.agent._policy(batch, self._state, training=self.sample)
        latent, action = self._state
        self._last_latent = latent
        if self.has_probe:
            for i in range(self.n):
                self._hist[i].append(({k: v[i : i + 1] for k, v in latent.items()}, action[i : i + 1]))
        return torch.argmax(action, dim=-1).cpu().numpy().astype(np.int64)

    def _head_input(self, latent: dict) -> Any:
        wm = self.agent._wm
        if getattr(self.agent._config, "aux_input", "feat") == "stoch":
            stoch = latent["stoch"]
            return stoch.reshape(list(stoch.shape[:-2]) + [-1]) if wm.dynamics._discrete else stoch
        return wm.dynamics.get_feat(latent)

    def probe(self) -> np.ndarray:
        """Predicted normalized opponent position for every slot's current observation."""
        import torch

        with torch.no_grad():
            pred = self.agent._wm.heads["opponent"](self._head_input(self._last_latent))
        return pred.cpu().numpy()

    def imagination(self, i: int, true_pos: np.ndarray, visible: np.ndarray, stats: ProbeStats) -> None:
        """RMSE_imag(k): open-loop prior rollouts from each occlusion onset of slot ``i``'s episode.

        An onset is the first occluded pursuit step after at least one visible step. From the
        posterior at the onset t0, the prior is rolled forward with the actions actually taken
        (a_t0, a_t0+1, ...); K samples are decoded by the head at each k and compared with the
        true position at t0 + k.
        """
        import torch

        hist = self._hist[i]
        dyn = self.agent._wm.dynamics
        head = self.agent._wm.heads["opponent"]
        T = len(hist)
        onsets = [t for t in range(max(C.PREP_STEPS, 1), T) if not visible[t] and visible[t - 1]]
        with torch.no_grad():
            for t0 in onsets:
                state = {k: v.repeat_interleave(self.imag_samples, 0) for k, v in hist[t0][0].items()}
                for k in range(1, IMAG_HORIZON + 1):
                    if t0 + k >= len(true_pos) or t0 + k - 1 >= T:
                        break
                    act = hist[t0 + k - 1][1].repeat_interleave(self.imag_samples, 0)
                    state = dyn.img_step(state, act, sample=True)
                    pred = head(self._head_input(state)).cpu().numpy()  # (K, 2)
                    err = ((pred - true_pos[t0 + k]) ** 2).sum(-1)
                    mean_err = float(((pred.mean(0) - true_pos[t0 + k]) ** 2).sum())
                    stats.imag_mean_sse[k - 1] += mean_err
                    stats.imag_best_sse[k - 1] += float(err.min())
                    stats.imag_n[k - 1] += 1


class PPOBatch:
    """A trained asymmetric LSTM-PPO actor (``baselines/ppo_lstm_asym.py``); obs28 only."""

    needs_views = False
    has_probe = False

    def __init__(self, checkpoint: str, sample: bool = False, device: str = "cpu") -> None:
        if str(ROOT) not in sys.path:
            sys.path.append(str(ROOT))
        from baselines.ppo_lstm_asym import load_actor

        self.actor = load_actor(checkpoint, device=device)
        self.sample, self.device = sample, device

    def reset(self, n: int) -> None:
        self.state = self.actor.initial_state(n, self.device)
        self._rng = None

    def begin_episode(self, i: int, rng: np.random.Generator) -> None:
        pass  # LSTM state is reset through is_first

    def act(self, obs: np.ndarray, is_first: np.ndarray, views: Optional[list]) -> np.ndarray:
        import torch

        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            d = torch.as_tensor(is_first, dtype=torch.float32, device=self.device)
            logits, self.state = self.actor.step(o, self.state, d)
            if self.sample:
                a = torch.distributions.Categorical(logits=logits).sample()
            else:
                a = torch.argmax(logits, dim=-1)
        return a.cpu().numpy().astype(np.int64)


# ----------------------------------------------------------------------------------------------
# Loading learned policies
# ----------------------------------------------------------------------------------------------
def load_dreamer_agent(checkpoint: str, configs: Sequence[str], role: str, device: str = "cuda:0", **overrides: Any) -> Any:
    """Rebuild an NM512 agent from its config blocks and load ``agent_state_dict``.

    NM512 checkpoints hold only state dicts, so the same ``--configs`` blocks used for training
    must be given. The observation space is the eval one (no privileged keys). The agent is built
    without ``torch.compile``; checkpoints saved with or without it both load (``_orig_mod.`` keys).
    """
    import importlib.util

    import torch

    for p in (str(ROOT / "dreamer"), str(ROOT / "dreamer" / "nm512")):
        if p not in sys.path:
            sys.path.append(p)
    import hideseek_suite

    if "nm512_dreamer" not in sys.modules:
        spec = importlib.util.spec_from_file_location("nm512_dreamer", ROOT / "dreamer" / "nm512" / "dreamer.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["nm512_dreamer"] = mod
        spec.loader.exec_module(mod)
    dreamer = sys.modules["nm512_dreamer"]
    cfg = hideseek_suite.load_config(list(configs), device=device, compile=False, task=f"hideseek_{role}", **overrides)
    cfg.num_actions = C.NUM_ACTIONS
    env = dreamer.make_env(cfg, "eval", 0)
    agent = dreamer.Dreamer(env.observation_space, env.action_space, cfg, types.SimpleNamespace(step=0), iter(())).to(cfg.device)
    agent.requires_grad_(requires_grad=False)
    ckpt = torch.load(checkpoint, map_location=cfg.device)
    load_agent_state_dict(agent, ckpt["agent_state_dict"])
    agent.eval()
    return agent


def make_policy(spec: str, role: int, sample: bool = False, dreamer_configs: Sequence[str] = (), device: str = "cuda:0",
                dreamer_overrides: Optional[dict] = None, _cache: dict = {}) -> BatchPolicy:  # noqa: B006
    """Build a batched policy from a spec string (see module docstring)."""
    if spec.startswith("dreamer:"):
        path = spec.split(":", 1)[1]
        key = (path, tuple(dreamer_configs), device, role)
        if key not in _cache:
            _cache[key] = load_dreamer_agent(path, dreamer_configs, C.ROLE_NAMES[role], device, **(dreamer_overrides or {}))
        return DreamerBatch(_cache[key], sample=sample)
    if spec.startswith("ppo:"):
        return PPOBatch(spec.split(":", 1)[1], sample=sample, device=device if device.startswith("cuda") else "cpu")
    return ScriptedBatch(spec, role)


# ----------------------------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------------------------
def run_matchup(
    seeker: BatchPolicy,
    hider: BatchPolicy,
    episodes: Sequence[tuple[int, str]],
    n_envs: int = 32,
    config: Optional[CoreConfig] = None,
) -> list[EpisodeRecord]:
    """Play every (seed, preset) episode once, ``n_envs`` at a time. Results are in list order."""
    n = max(1, min(n_envs, len(episodes)))
    cores = [HideSeekCore(config) for _ in range(n)]
    policies = (seeker, hider)
    for p in policies:
        p.reset(n)
    queue = list(range(len(episodes)))[::-1]
    slot_ep: list[Optional[int]] = [None] * n
    rngs: list[tuple] = [None] * n  # type: ignore[list-item]
    logs: list[dict] = [{} for _ in range(n)]
    results: dict[int, EpisodeRecord] = {}
    is_first = np.zeros(n, dtype=bool)

    def start(i: int) -> None:
        idx = queue.pop()
        seed, preset = episodes[idx]
        core_seed, rs, rh = episode_rngs(seed)
        cores[i].reset(seed=core_seed, preset=preset)
        slot_ep[i] = idx
        rngs[i] = (rs, rh)
        seeker.begin_episode(i, rs)
        hider.begin_episode(i, rh)
        logs[i] = {"tag1": None, "tag2": None, "ret": 0.0, "occ": {r: 0 for r in C.ROLE_NAMES}, "pursuit": 0,
                   "contact": {r: 0 for r in C.ROLE_NAMES}, "occ_contact": {r: 0 for r in C.ROLE_NAMES},
                   "onsets": {r: 0 for r in C.ROLE_NAMES}, "onset_t": {r: [] for r in C.ROLE_NAMES},
                   "probes": {C.ROLE_NAMES[r]: ProbeStats() for r in (0, 1) if policies[r].has_probe},
                   "true": {C.ROLE_NAMES[r]: [] for r in (0, 1)}, "vis": {C.ROLE_NAMES[r]: [] for r in (0, 1)},
                   "perr": {C.ROLE_NAMES[r]: {} for r in (0, 1) if policies[r].has_probe}}
        is_first[i] = True

    for i in range(n):
        start(i)
    active = np.ones(n, dtype=bool)
    def score(i: int, t: int, flat: tuple) -> None:
        """Score one observation (evaluator-only use of privileged state)."""
        lg = logs[i]
        for r in (0, 1):
            name = C.ROLE_NAMES[r]
            visible = bool(flat[r][24] > 0.5)
            prev = lg["vis"][name][-1] if lg["vis"][name] else None
            lg["true"][name].append(cores[i].privileged(r)["priv_opp_pos"])
            lg["vis"][name].append(visible)
            if t < C.PREP_STEPS:
                continue
            if not visible:
                lg["occ"][name] += 1
            if visible or lg["contact"][name] > 0:
                lg["contact"][name] += 1
                if not visible:
                    lg["occ_contact"][name] += 1
            if prev and not visible and t > C.PREP_STEPS:
                lg["onsets"][name] += 1
                lg["onset_t"][name].append(t)
        if t >= C.PREP_STEPS:
            lg["pursuit"] += 1

    while active.any():
        obs = np.stack([c.observe_flat(0) for c in cores]), np.stack([c.observe_flat(1) for c in cores])
        for i in np.flatnonzero(active):
            score(i, cores[i].t, (obs[0][i], obs[1][i]))
        actions = []
        for r, pol in enumerate(policies):
            views = [make_bot_view(cores[i], r, rngs[i][r]) for i in range(n)] if pol.needs_views else None
            actions.append(pol.act(obs[r], is_first.copy(), views))
            if pol.has_probe:
                pred = pol.probe()  # type: ignore[attr-defined]
                for i in np.flatnonzero(active):
                    if cores[i].t < C.PREP_STEPS:
                        continue
                    name = C.ROLE_NAMES[r]
                    err = float(((pred[i] - logs[i]["true"][name][-1]) ** 2).sum())
                    logs[i]["perr"][name][cores[i].t] = err
                    st = logs[i]["probes"][name]
                    if logs[i]["vis"][name][-1]:
                        st.vis_sse += err
                        st.vis_n += 1
                    else:
                        st.occ_sse += err
                        st.occ_n += 1
        is_first[:] = False
        for i in np.flatnonzero(active):
            out = cores[i].step(int(actions[0][i]), int(actions[1][i]))
            lg = logs[i]
            lg["ret"] += float(out.reward[0])
            if out.info["tag1"]:
                lg["tag1"] = cores[i].t
            if out.info["tag2"]:
                lg["tag2"] = cores[i].t
            if out.is_last:
                score(i, cores[i].t, (out.obs[0], out.obs[1]))  # the final observation too
                for r in (0, 1):
                    name = C.ROLE_NAMES[r]
                    if policies[r].has_probe:
                        policies[r].imagination(i, np.asarray(lg["true"][name]), np.asarray(lg["vis"][name]),  # type: ignore[attr-defined]
                                                lg["probes"][name])
                seed, preset = episodes[slot_ep[i]]
                analysis = _episode_analysis(lg, cores[i].t)
                results[slot_ep[i]] = EpisodeRecord(
                    seed=seed, preset=preset, length=cores[i].t, tag1_t=lg["tag1"], tag2_t=lg["tag2"],
                    seeker_return=lg["ret"], pursuit_steps=lg["pursuit"], occluded_steps=dict(lg["occ"]),
                    contact_steps=dict(lg["contact"]), occluded_after_contact=dict(lg["occ_contact"]),
                    occlusion_onsets=dict(lg["onsets"]), onset_t={k: list(v) for k, v in lg["onset_t"].items()},
                    probes=lg["probes"], analysis=analysis,
                )
                if queue:
                    start(i)
                else:
                    active[i] = False
    return [results[k] for k in range(len(episodes))]


def _episode_analysis(lg: dict, length: int) -> dict:
    """Per-step traces of one finished episode -> :func:`metrics.episode_analysis` sums."""
    # The Seeker's priv_opp_pos is the Hider's position and vice versa (index = observation step t).
    hider_pos = np.asarray(lg["true"]["seeker"], dtype=np.float64)
    seeker_pos = np.asarray(lg["true"]["hider"], dtype=np.float64)
    probe_err = {}
    for name, errs in lg["perr"].items():
        arr = np.full(length + 1, np.nan)
        for t, e in errs.items():
            arr[t] = e
        probe_err[name] = arr
    return episode_analysis(seeker_pos, hider_pos, np.asarray(lg["vis"]["seeker"]), np.asarray(lg["vis"]["hider"]),
                            probe_err, lg["tag1"], lg["tag2"])


def evaluate(
    seeker_spec: str,
    hider_spec: str,
    n_per_preset: int = EPISODES_PER_PRESET,
    n_envs: int = 32,
    dreamer_configs: Sequence[str] = (),
    device: str = "cuda:0",
    action_modes: Optional[Sequence[str]] = None,
    dreamer_overrides: Optional[dict] = None,
) -> dict:
    """Evaluate one matchup on the fixed list. Learned policies run in both ``mode`` and ``sample``."""
    learned = any(s.split(":")[0] in ("dreamer", "ppo") for s in (seeker_spec, hider_spec))
    modes = list(action_modes) if action_modes else (["mode", "sample"] if learned else ["mode"])
    eps = eval_episodes(n_per_preset)
    out: dict = {"seeker": seeker_spec, "hider": hider_spec, "episodes": len(eps), "eval_seed0": EVAL_SEED0, "results": {}}
    # Traceability: copy the run_meta.json of every learned checkpoint scored here (None if missing).
    out["run_meta"] = {name: find_run_meta(spec.split(":", 1)[1]) for name, spec in
                       (("seeker", seeker_spec), ("hider", hider_spec)) if spec.split(":")[0] in ("dreamer", "ppo")}
    for m in modes:
        t0 = time.perf_counter()
        pols = [make_policy(spec, r, sample=(m == "sample"), dreamer_configs=dreamer_configs, device=device,
                            dreamer_overrides=dreamer_overrides) for r, spec in enumerate((seeker_spec, hider_spec))]
        recs = run_matchup(pols[0], pols[1], eps, n_envs=n_envs)
        out["results"][m] = {
            "overall": aggregate(recs),
            "per_preset": aggregate_by_preset(recs),
            "wall_s": time.perf_counter() - t0,
        }
    return out


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and math.isnan(o):
        return None
    raise TypeError(type(o))


def write_json(result: dict, path: pathlib.Path) -> None:
    """Write a result dict as JSON (NaN -> null)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_nan_to_none(result), indent=2, default=_json_default))


def _nan_to_none(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _nan_to_none(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_nan_to_none(v) for v in o]
    if isinstance(o, float) and math.isnan(o):
        return None
    return o


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeker", required=True)
    ap.add_argument("--hider", required=True)
    ap.add_argument("--dreamer-configs", nargs="*", default=["hideseek", "ours"])
    ap.add_argument("--n-per-preset", type=int, default=EPISODES_PER_PRESET)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--modes", nargs="*", default=None, help="mode and/or sample (default: both for learned policies)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    res = evaluate(args.seeker, args.hider, args.n_per_preset, args.envs, args.dreamer_configs, args.device, args.modes)
    write_json(res, args.out)
    for m, r in res["results"].items():
        o = r["overall"]
        print(f"[{m}] capture {o['capture_rate']:.3f}  tag1 {o['tag1_rate']:.3f}  survival {o['hider_survival_ratio']:.3f}  "
              f"seeker occlusion {o['occlusion_fraction']['seeker']:.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
