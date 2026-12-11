"""Joint collection and paired updates for the camera game (docs/CAMGAME.md step 4).

Protocol (one *cycle*):

1. For every environment, draw the round's matchup: both current learners, or one current learner
   against a frozen past snapshot of the other role or a scripted controller.
2. Play one batch of complete rounds. At every step each role's policy chooses its action from the
   same pre-step state using only its own public observation, and the actions are applied together.
   Policy versions are fixed for the whole batch.
3. Store BOTH perspectives of every round in the per-role replays (uint8 images).
4. Update the Seeker learner, then the Hider learner (one after the other on the single GPU).
5. Periodically save frozen snapshots of both roles into the opponent pool.

This differs from the legacy env-v3 protocol (``scripts/lab/run_stage2_chain.sh``), in which only one
role trains per phase while the other is frozen.

The same machinery runs the matched-arm experiment (step 5) with only one role learning, its world
model frozen, and a fixed set of opponents.
"""

from __future__ import annotations

import json
import os
import pathlib
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch

from dreamer.camgame_agent import CamAgent
from hideseek.camgame import constants as C
from hideseek.camgame import metrics as M
from hideseek.camgame.grid import walkable_mask
from hideseek.camgame.replay import RoundReplay
from hideseek.camgame.vecenv import LEARNED, VecCamGame

CURRENT = "current"


class AgentController:
    """A :class:`CamAgent` acting for one role in a fixed subset of environments for one round."""

    def __init__(self, agent: CamAgent, role: int, name: str, training: bool) -> None:
        self.agent, self.role, self.name, self.training = agent, role, name, training
        self.envs = np.zeros(0, dtype=np.int64)
        self._state: Optional[tuple] = None

    def start(self, envs: np.ndarray) -> None:
        self.envs = np.asarray(envs, dtype=np.int64)
        self._state = None

    @torch.no_grad()
    def act(self, obs: dict[str, np.ndarray], first: bool) -> np.ndarray:
        """Actions for this controller's envs from the batched observation dict of ALL envs."""
        e, r = self.envs, self.role
        o = {"image": obs["image"][e, r], "map": obs["map"][e], "pose": obs["pose"][e, r], "clock": obs["clock"][e],
             "belief_mask": np.stack([walkable_mask(str(l)) for l in obs["layout"][e]]).astype(np.float32),
             "layout": np.asarray([str(l) for l in obs["layout"][e]]),
             "is_first": np.full(len(e), 1.0 if first else 0.0, np.float32), "is_terminal": np.zeros(len(e), np.float32)}
        a, self._state, _ = self.agent.policy(o, self._state, training=self.training)
        return a


@dataclass
class Pool:
    """Frozen snapshots per role: files ``gen{k}_{role}.pt`` in ``root``, loaded lazily onto the GPU."""

    root: pathlib.Path
    config: Any
    gens: dict[int, list[pathlib.Path]] = field(default_factory=lambda: {0: [], 1: []})
    _cache: dict[str, CamAgent] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)  # path -> resolved Provenance of every loaded agent

    def add(self, role: int, agent: CamAgent, meta: dict) -> pathlib.Path:
        k = len(self.gens[role]) + 1
        p = self.root / f"gen{k}_{C.ROLE_NAMES[role]}.pt"
        if p.exists():
            raise FileExistsError(f"{p} exists (snapshots are never overwritten)")
        agent.save(p, {"role": C.ROLE_NAMES[role], **meta})
        (self.root / f"gen{k}_{C.ROLE_NAMES[role]}.json").write_text(json.dumps(meta, indent=1, default=str))
        self.gens[role].append(p)
        return p

    max_cached: int = 24  # frozen agents kept on the GPU (least recently used are dropped)

    def load(self, path: str | pathlib.Path, expect_role: Optional[int] = None) -> CamAgent:
        """The frozen agent in ``path``, built as the checkpoint was trained (role, actor input and config come
        from its own metadata via dreamer/camgame_provenance.py, never from this pool's config); ``self.config``
        only supplies the device."""
        from dreamer.camgame_provenance import load_agent, resolve

        from dreamer.camgame_provenance import ProvenanceError

        key = str(path)
        if key in self._cache:
            prov = self.provenance.get(key)
            if expect_role is not None and prov is not None and prov.role != C.ROLE_NAMES[expect_role]:
                raise ProvenanceError(f"{path}: a {prov.role} checkpoint cannot play the {C.ROLE_NAMES[expect_role]}")
            self._cache[key] = self._cache.pop(key)  # mark as most recently used
        else:
            prov = resolve(path, expect_role=C.ROLE_NAMES[expect_role] if expect_role is not None else None)
            ag = load_agent(prov, device=self.config.device)
            self.provenance[key] = prov
            for p in ag.parameters():
                p.requires_grad_(False)
            self._cache[key] = ag
            while len(self._cache) > self.max_cached:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    def draw(self, role: int, rng: np.random.Generator, p_latest: float = 0.5, p_older: float = 0.3) -> str:
        """Opponent spec for ``role``: the latest snapshot, an older one, or the scripted controller
        (legacy Stage 2 mixture 50/30/20; 80/20 with a single snapshot; scripted with none)."""
        g = self.gens[role]
        if not g:
            return "scripted_medium"
        u = rng.random()
        if u < p_latest or (len(g) == 1 and u < p_latest + p_older):
            return str(g[-1])
        if u < p_latest + p_older:
            return str(g[int(rng.integers(len(g) - 1))])
        return "scripted_medium"


def episode_rows(buf: dict[str, np.ndarray], env: int, role: int) -> dict[str, np.ndarray]:
    """Replay-format episode of ``role`` in env ``env`` from a collected round buffer."""
    a = buf["action"][env, :, role].astype(np.int16).copy()
    a[0] = -1
    return {
        "image": buf["image"][env, :, role], "pose": buf["pose"][env, :, role], "clock": buf["clock"][env],
        "action": a, "reward": buf["reward"][env, :, role],
        "priv_opp_cell": buf["opp_cell"][env, :, role], "priv_in_view": buf["in_view"][env, :, role],
        "priv_exposed": buf["in_view"][env, :, 1 - role],
        "layout": str(buf["layout"][env]),
    }


def round_record(buf: dict[str, np.ndarray], env: int) -> dict[str, np.ndarray]:
    """``hideseek.camgame.metrics`` view of one collected round."""
    return {"tag": buf["tag"][env], "in_view": buf["in_view"][env], "los": buf["los"][env],
            "freeze": buf["freeze"][env], "pose": buf["true_pose"][env]}


def collect_round(vec: VecCamGame, seeds: list[int], specs: list[tuple[str, str]],
                  controllers: list[AgentController]) -> dict[str, np.ndarray]:
    """Play one synchronised batch of rounds and return the full buffer (both roles, all envs)."""
    E, T = vec.n_envs, vec.config.round_steps
    obs = vec.reset(seeds, [tuple(LEARNED if s in (CURRENT,) or s.endswith(".pt") else s for s in sp) for sp in specs])
    size = vec.config.image_size
    buf = {
        "image": np.zeros((E, T + 1, 2, size, size, 3), np.uint8), "pose": np.zeros((E, T + 1, 2, 4), np.float32),
        "clock": np.zeros((E, T + 1, 2), np.float32), "action": np.full((E, T + 1, 2), -1, np.int16),
        "reward": np.zeros((E, T + 1, 2), np.float32), "tag": np.zeros((E, T + 1), bool),
        "opp_cell": np.zeros((E, T + 1, 2), np.int16), "in_view": np.zeros((E, T + 1, 2), bool),
        "los": np.zeros((E, T + 1, 2), bool), "true_pose": np.zeros((E, T + 1, 2, 3), np.float32),
        "freeze": np.zeros((E, T + 1), np.int16), "dist": np.zeros((E, T + 1), np.float32),
        "layout": np.array([str(l) for l in obs["layout"]]),
    }

    def write(t: int, o: dict[str, np.ndarray]) -> None:
        for k in ("image", "pose", "clock", "opp_cell", "in_view", "los", "true_pose", "freeze", "dist"):
            buf[k][:, t] = o[k]

    write(0, obs)
    for t in range(1, T + 1):
        actions = np.zeros((E, 2), np.int64)
        for c in controllers:
            if len(c.envs):
                actions[c.envs, c.role] = c.act(obs, first=(t == 1))
        obs = vec.step(actions)
        write(t, obs)
        buf["action"][:, t] = obs["action"]
        buf["reward"][:, t] = obs["reward"]
        buf["tag"][:, t] = obs["tag"]
    return buf


def rss_mb(pids: list[int]) -> float:
    """Resident memory (MB) of the given processes (Linux /proc)."""
    total = 0.0
    for pid in pids:
        try:
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS:"):
                    total += float(line.split()[1]) / 1024.0
        except OSError:
            pass
    return total


def summarize_rounds(buf: dict[str, np.ndarray], specs: list[tuple[str, str]]) -> dict[str, Any]:
    """Per-matchup-type tag counts and loss-of-sight statistics for one collected batch."""
    out: dict[str, Any] = {}
    kinds = {}
    for e, (s, h) in enumerate(specs):
        kind = f"{'cur' if s == CURRENT else ('pool' if s.endswith('.pt') else s)}_vs_{'cur' if h == CURRENT else ('pool' if h.endswith('.pt') else h)}"
        kinds.setdefault(kind, []).append(e)
    for kind, envs in kinds.items():
        recs = [round_record(buf, e) for e in envs]
        tc = M.tag_count_distribution(recs)
        ss = M.sight_summary(recs, C.SEEKER)
        out[kind] = {"rounds": len(envs), "mean_tags": tc["mean_tags"], "zero_tag_rounds": tc["zero"],
                     "seeker_sight_losses_per_round": ss.get("per_round", 0.0),
                     "seeker_in_view_frac": float(buf["in_view"][envs, :, 0].mean()),
                     "hider_in_view_frac": float(buf["in_view"][envs, :, 1].mean())}
    return out
