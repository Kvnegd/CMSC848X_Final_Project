"""BotView: the ONLY object a scripted bot receives (AGENTS.md §4, §6.6).

A BotView holds the bot's own public observation, its own true pose (it controls its body), the
static map (preset walls and the A* grid) and an RNG. It never holds the opponent's true state and
keeps no reference to the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from hideseek.env import constants as C
from hideseek.env.core import HideSeekCore, flat_to_dict
from hideseek.env.presets import OccupancyGrid, Preset, occupancy_grid


@dataclass(frozen=True)
class BotView:
    """Everything a bot may use for one decision.

    Attributes:
        role: ``constants.SEEKER`` or ``constants.HIDER`` (the bot's own role).
        obs: the bot's own public observation (the 8 §3.7 keys, float32 copies).
        pose: the bot's own (x m, y m, theta rad).
        preset: static wall geometry of the current episode.
        grid: inflated A* occupancy grid of the current preset.
        rng: the bot's own random generator.
    """

    role: int
    obs: dict[str, np.ndarray]
    pose: tuple[float, float, float]
    preset: Preset
    grid: OccupancyGrid
    rng: np.random.Generator

    @property
    def opp_visible(self) -> bool:
        """True when the opponent is visible in the bot's own observation."""
        return bool(self.obs["opp_visible"][0] > 0.5)

    def opp_position_if_visible(self) -> tuple[float, float] | None:
        """Opponent centre (m) reconstructed from the bot's own ``opp_rel``, or None if not visible."""
        if not self.opp_visible:
            return None
        rx, ry = (float(v) * C.REL_NORM for v in self.obs["opp_rel"])
        return (self.pose[0] + rx, self.pose[1] + ry)


def make_bot_view(core: HideSeekCore, role: int, rng: np.random.Generator) -> BotView:
    """Build a BotView for ``role`` from the simulator's PUBLIC outputs only."""
    preset = core.preset
    return BotView(
        role=role,
        obs=flat_to_dict(core.observe_flat(role)),
        pose=core.own_pose(role),
        preset=preset,
        grid=occupancy_grid(preset.name),
        rng=rng,
    )


class Policy(Protocol):
    """Opponent interface used by the adapters: a per-episode stateful policy over BotViews."""

    def reset(self, rng: np.random.Generator) -> None:
        """Start a new episode (re-sample per-episode randomization)."""

    def act(self, view: BotView) -> int:
        """Return an action in ``[0, NUM_ACTIONS)``."""
        ...


class RandomPolicy:
    """Uniform random actions (a baseline opponent)."""

    def __init__(self) -> None:
        self._rng = np.random.default_rng()

    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def act(self, view: BotView) -> int:
        return int(self._rng.integers(C.NUM_ACTIONS))


class RandomWalkPolicy:
    """Persistent random walk: keeps a direction for a few steps, then re-draws it."""

    def __init__(self, hold: tuple[int, int] = (3, 10)) -> None:
        self._hold = hold
        self._rng = np.random.default_rng()
        self._action = 0
        self._left = 0

    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._left = 0

    def act(self, view: BotView) -> int:
        if self._left <= 0:
            self._action = int(self._rng.integers(8))
            self._left = int(self._rng.integers(self._hold[0], self._hold[1] + 1))
        self._left -= 1
        return self._action
