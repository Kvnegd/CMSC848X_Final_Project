"""Batched camera-game rounds in worker processes (rendering is the CPU cost; workers parallelise it).

All environments start their rounds together and last the same number of steps, so a batch of rounds
is collected under fixed policy versions. A role in an environment is either driven by actions sent
from the learner process or by a scripted controller that lives inside the worker and sees only its
own :class:`~hideseek.camgame.bots.CamView`.

Per step the workers return, for both roles: the public observation (image, pose, clock), the reward,
and the hidden labels used only for replay targets and scoring (opponent cell, in-view, line of sight,
distance, freeze, armed) plus the poses for observer-only logging.
"""

from __future__ import annotations

import multiprocessing as mp
from typing import Any, Optional, Sequence

import numpy as np

from hideseek.camgame import constants as C
from hideseek.camgame.bots import make_bot, make_cam_view
from hideseek.camgame.core import CamGameConfig, CamGameCore
from hideseek.camgame.rollout import round_rngs

LEARNED = "learned"


def _pack(core: CamGameCore, obs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    out: dict[str, Any] = {
        "image": np.stack([o["image"] for o in obs]),
        "pose": np.stack([o["pose"] for o in obs]),
        "clock": obs[0]["clock"],
        "map": obs[0]["map"],
        "layout": core.layout_name,
        "true_pose": np.array([core.own_pose(0), core.own_pose(1)], np.float32),
    }
    labs = [core.labels(i) for i in (0, 1)]
    out["opp_cell"] = np.array([labs[0]["opp_cell"], labs[1]["opp_cell"]], np.int16)
    out["in_view"] = np.array([labs[0]["in_view"], labs[1]["in_view"]], bool)
    out["los"] = np.array([labs[0]["los"], labs[1]["los"]], bool)
    out["dist"] = np.float32(labs[0]["dist"])
    out["freeze"] = np.int16(labs[0]["freeze"])
    out["armed"] = bool(labs[0]["armed"])
    return out


def _worker(conn, n: int, cfg: CamGameConfig) -> None:
    cores = [CamGameCore(cfg) for _ in range(n)]
    bots: list[list[Optional[Any]]] = [[None, None] for _ in range(n)]
    while True:
        cmd, payload = conn.recv()
        if cmd == "reset":
            res = []
            for k, (seed, specs) in enumerate(payload):
                core_seed, rng_s, rng_h = round_rngs(seed)
                obs = cores[k].reset(seed=core_seed)
                for role, (spec, rng) in enumerate(zip(specs, (rng_s, rng_h))):
                    bots[k][role] = None if spec == LEARNED else make_bot(spec, role, cores[k].layout_name)
                    if bots[k][role] is not None:
                        bots[k][role].reset(rng)
                res.append(_pack(cores[k], obs))
            conn.send(res)
        elif cmd == "step":
            res = []
            for k, acts in enumerate(payload):
                a = list(acts)
                for role in (0, 1):
                    if bots[k][role] is not None:
                        a[role] = bots[k][role].act(make_cam_view(cores[k], role))
                st = cores[k].step(int(a[0]), int(a[1]))
                d = _pack(cores[k], st.obs)
                d.update({"reward": st.reward, "tag": st.info["tag"], "is_last": st.is_last,
                          "action": np.array(a, np.int16)})
                res.append(d)
            conn.send(res)
        elif cmd == "close":
            conn.close()
            return


def _stack(rows: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    return {k: np.stack([np.asarray(r[k]) for r in rows]) for k in rows[0]}


class VecCamGame:
    """``n_envs`` synchronised camera-game environments spread over ``n_workers`` processes."""

    def __init__(self, n_envs: int, n_workers: int, config: Optional[CamGameConfig] = None) -> None:
        self.n_envs = n_envs
        self.config = config or CamGameConfig()
        n_workers = max(1, min(n_workers, n_envs))
        sizes = [n_envs // n_workers + (1 if i < n_envs % n_workers else 0) for i in range(n_workers)]
        self._slices, start = [], 0
        for s in sizes:
            self._slices.append(slice(start, start + s))
            start += s
        ctx = mp.get_context("spawn")  # never fork a process that may already hold a CUDA context
        self._conns, self._procs = [], []
        for s in sizes:
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, s, self.config), daemon=True)
            p.start()
            self._conns.append(a)
            self._procs.append(p)

    def _call(self, cmd: str, per_env: Sequence[Any]) -> dict[str, np.ndarray]:
        for conn, sl in zip(self._conns, self._slices):
            conn.send((cmd, list(per_env[sl])))
        rows: list[dict[str, Any]] = []
        for conn in self._conns:
            rows.extend(conn.recv())
        return _stack(rows)

    def reset(self, seeds: Sequence[int], specs: Sequence[tuple[str, str]]) -> dict[str, np.ndarray]:
        """Start a round in every env. ``specs[k]`` = (seeker spec, hider spec); ``"learned"`` means the
        actions come from :meth:`step`, anything else is a scripted controller spec (``scripted_medium``)."""
        return self._call("reset", list(zip(seeds, specs)))

    def step(self, actions: np.ndarray) -> dict[str, np.ndarray]:
        """``actions`` int[n_envs, 2]; entries for scripted roles are ignored."""
        return self._call("step", [tuple(int(v) for v in a) for a in actions])

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self._procs:
            p.join(timeout=5)
