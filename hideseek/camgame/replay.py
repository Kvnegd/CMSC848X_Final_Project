"""Per-role replay of whole camera-game rounds (CPU, uint8 images; docs/CAMGAME.md "Training").

Each stored round is one role's perspective: the public observation keys the encoder reads
(``image``, ``pose``, ``clock``), the action that led to each observation (NM512 convention: row 0
of a round has no action), the reward, and two hidden keys for the belief loss and diagnostics
(``priv_opp_cell``, ``priv_in_view``, and ``priv_exposed``: the opponent's camera shows this role). ``priv_`` keys are never selected by the encoder (its key regex
and NM512 patch 6 both forbid it). The static floor plan is stored once per layout, not per step.

Chunks are sampled uniformly inside a single round, and the first step of every chunk is marked
``is_first`` (NM512's convention for chunk starts).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from hideseek.camgame import constants as C
from hideseek.camgame.grid import map_image, walkable_mask


def role_episode(rec: dict[str, Any], role: int) -> dict[str, np.ndarray]:
    """One role's perspective of a recorded round (``hideseek.camgame.rollout``) in replay format. The round's
    map name travels as ``layout`` (a string, not a per-step array)."""
    a = rec["action"][:, role].astype(np.int16).copy()
    a[0] = -1  # no action led to the reset observation
    ep = {
        "image": rec["image"][:, role],
        "pose": rec["obs_pose"][:, role],
        "clock": rec["clock"],
        "action": a,
        "reward": rec["reward"][:, role],
        "priv_opp_cell": rec["opp_cell"][:, role].astype(np.int16),
        "priv_in_view": rec["in_view"][:, role].astype(bool),
        # the opponent's camera shows this role at observation t (the simulator's flag; the Hider's exposure)
        "priv_exposed": rec["in_view"][:, 1 - role].astype(bool),
        "layout": str(np.asarray(rec["layout"]).item()) if "layout" in rec else C.LAYOUT,
    }
    return ep


COVER_CELL_M = 2.0  # m, cell size of the Seeker coverage bonus (the same 2 m cells as the coverage metric)
COVER_SIDE = int(round(2 * C.CANVAS_HALF / COVER_CELL_M))  # 12 cells per side on the 24 m canvas
COVER_CELLS = COVER_SIDE * COVER_SIDE


def cover_cell(xy_m: np.ndarray) -> np.ndarray:
    """2 m canvas cell index of positions (m), [..., 2] -> [...]."""
    ij = np.clip(np.floor((np.asarray(xy_m) + C.CANVAS_HALF) / COVER_CELL_M).astype(np.int64), 0, COVER_SIDE - 1)
    return ij[..., 1] * COVER_SIDE + ij[..., 0]


def visitation(xy_m: np.ndarray) -> np.ndarray:
    """Cumulative visited-cell mask over a round: ``[T, 2]`` positions (m) -> ``[T, COVER_CELLS]`` bool."""
    out = np.zeros((len(xy_m), COVER_CELLS), bool)
    out[np.arange(len(xy_m)), cover_cell(xy_m)] = True
    return np.maximum.accumulate(out, axis=0)


class RoundReplay:
    """FIFO replay of fixed-length rounds for one role.

    Args:
        capacity_steps: total observation steps to keep (rounded down to whole rounds).
        round_len: observations per round (round steps + 1).
        image_size: image side (pixels).
        seed: sampling RNG seed.
    """

    KEYS = ("image", "pose", "clock", "action", "reward", "priv_opp_cell", "priv_in_view", "priv_exposed")

    def __init__(self, capacity_steps: int, round_len: int, image_size: int = C.IMAGE_SIZE, seed: int = 0) -> None:
        self.round_len = round_len
        self.capacity = max(1, capacity_steps // round_len)
        n, L = self.capacity, round_len
        self.data = {
            "image": np.zeros((n, L, image_size, image_size, 3), np.uint8),
            "pose": np.zeros((n, L, 4), np.float32),
            "clock": np.zeros((n, L, 2), np.float32),
            "action": np.zeros((n, L), np.int16),
            "reward": np.zeros((n, L), np.float32),
            "priv_opp_cell": np.zeros((n, L), np.int16),
            "priv_in_view": np.zeros((n, L), bool),
            "priv_exposed": np.zeros((n, L), bool),
        }
        # Seeker coverage bonus (dreamer/camgame_agent.py): per step, the 2 m canvas cells the agent has occupied so
        # far in this round (cumulative, reset each round), from its own observed pose.
        self.data["visit"] = np.zeros((n, L, COVER_CELLS), bool)
        self.meta: list[Optional[dict[str, Any]]] = [None] * n
        self.size = 0
        self._ptr = 0
        self.added = 0  # rounds ever added
        self._rng = np.random.default_rng(seed)

    @property
    def steps(self) -> int:
        """Observation steps currently stored."""
        return self.size * self.round_len

    def add(self, ep: dict[str, np.ndarray], meta: Optional[dict[str, Any]] = None) -> None:
        """Store one round (arrays of length ``round_len``), overwriting the oldest when full."""
        for k in self.KEYS:
            assert len(ep[k]) == self.round_len, (k, len(ep[k]), self.round_len)
            self.data[k][self._ptr] = ep[k]
        self.data["visit"][self._ptr] = visitation(np.asarray(ep["pose"])[:, :2] * C.CANVAS_HALF)
        self.meta[self._ptr] = {**(meta or {}), "added": self.added, "layout": ep.get("layout", C.LAYOUT)}
        self._ptr = (self._ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.added += 1

    def sample(self, batch: int, length: int, num_actions: int = C.NUM_ACTIONS,
               coverage: str = "chunk") -> tuple[dict[str, np.ndarray], np.ndarray]:
        """``batch`` chunks of ``length`` steps (NM512 batch format) and the source round slots.

        ``coverage="chunk"`` (NM512's scheme): chunk starts uniform, so steps within ``length`` of either end of a
        round are covered less (step 0 by 1/64 of a mid-round step). ``"uniform_step"``: draw a step uniformly
        from the round, then a chunk containing it, which covers every step of a round almost equally."""
        assert self.size > 0 and length <= self.round_len
        e = self._rng.integers(self.size, size=batch)
        if coverage == "chunk":
            s = self._rng.integers(self.round_len - length + 1, size=batch)
        elif coverage == "uniform_step":
            u = self._rng.integers(self.round_len, size=batch)
            lo = np.maximum(0, u - length + 1)
            hi = np.minimum(u, self.round_len - length)
            s = lo + (self._rng.random(batch) * (hi - lo + 1)).astype(np.int64)
        else:
            raise ValueError(coverage)
        idx = s[:, None] + np.arange(length)[None, :]
        out = {k: self.data[k][e[:, None], idx] for k in self.KEYS}
        out["visit"] = self.data["visit"][e[:, None], idx].astype(np.float32)
        act = out.pop("action").astype(np.int64)
        onehot = np.zeros((batch, length, num_actions), np.float32)
        valid = act >= 0
        onehot[valid, act[valid]] = 1.0
        out["action"] = onehot
        out["is_first"] = np.zeros((batch, length), np.float32)
        out["is_first"][:, 0] = 1.0
        out["is_terminal"] = np.zeros((batch, length), np.float32)
        out["priv_opp_cell"] = out["priv_opp_cell"].astype(np.float32)
        out["priv_in_view"] = out["priv_in_view"].astype(np.float32)
        out["priv_exposed"] = out["priv_exposed"].astype(np.float32)
        # The static floor plan of each round's map (public), stored once per map, broadcast over time here.
        lays = [self.meta[int(k)]["layout"] for k in e]
        out["layout"] = np.array(lays)  # map of each sequence (public; used by the Seeker coverage bonus)
        out["map"] = np.broadcast_to(np.stack([map_image(l) for l in lays])[:, None], (batch, length) + map_image(lays[0]).shape).copy()
        out["belief_mask"] = np.stack([walkable_mask(l) for l in lays]).astype(np.float32)[:, None, :]
        return out, e

    def save(self, path) -> None:
        """Write the stored rounds, their metadata and the sampling state (exact resume of a run)."""
        import json
        import pickle

        import os

        n = self.size
        arrays = {k: v[:n] if self.size < self.capacity else v for k, v in self.data.items()}
        tmp = str(path) + ".tmp.npz"  # written then renamed: a reader never sees a partial file (review RD-04)
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
        state = {"size": self.size, "ptr": self._ptr, "added": self.added, "capacity": self.capacity,
                 "round_len": self.round_len, "meta": self.meta[:n] if self.size < self.capacity else self.meta,
                 "rng": self._rng.bit_generator.state}
        with open(str(path) + ".state.pkl.tmp", "wb") as f:
            pickle.dump(state, f)
        os.replace(str(path) + ".state.pkl.tmp", str(path) + ".state.pkl")

    def load(self, path) -> None:
        """Restore what :meth:`save` wrote (same capacity and round length)."""
        import pickle

        with open(str(path) + ".state.pkl", "rb") as f:
            state = pickle.load(f)
        assert state["capacity"] == self.capacity and state["round_len"] == self.round_len, "replay shape mismatch"
        with np.load(path if str(path).endswith(".npz") else str(path) + ".npz") as z:
            for k in self.data:
                self.data[k][:len(z[k])] = z[k]
        self.size, self._ptr, self.added = state["size"], state["ptr"], state["added"]
        self.meta[:len(state["meta"])] = state["meta"]
        self._rng.bit_generator.state = state["rng"]

    def replay_age(self, slots: np.ndarray) -> np.ndarray:
        """Rounds added since each sampled slot was written (0 = newest)."""
        return np.array([self.added - 1 - self.meta[int(k)]["added"] for k in slots])


def saved_rounds(path):
    """Yield the rounds stored by :meth:`RoundReplay.save` as replay episodes (one role's perspective, with the
    hidden training labels the run recorded), e.g. to train a world model on learned agents' games."""
    import pickle

    with open(str(path) + ".state.pkl", "rb") as f:
        state = pickle.load(f)
    with np.load(path) as z:
        keys = [k for k in RoundReplay.KEYS if k in z.files]
        data = {k: z[k] for k in keys}
    for i in range(state["size"]):
        ep = {k: data[k][i] for k in keys}
        ep["layout"] = state["meta"][i]["layout"]
        yield ep
