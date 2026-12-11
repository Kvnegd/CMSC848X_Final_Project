"""Shared test helpers for the environment core."""

from __future__ import annotations

import math
from typing import Optional

import pytest

from hideseek.env.core import HideSeekCore


def place(
    env: HideSeekCore,
    seeker: tuple[float, float, float],
    hider: tuple[float, float, float],
    t: Optional[int] = None,
) -> None:
    """Teleport both agents (x m, y m, theta rad) after a reset and refresh visibility/obs.

    Test-only: reaches into private state to build hand-scripted scenarios.
    """
    env._x = [float(seeker[0]), float(hider[0])]
    env._y = [float(seeker[1]), float(hider[1])]
    env._th = [float(seeker[2]), float(hider[2])]
    env._vx = [0.0, 0.0]
    env._vy = [0.0, 0.0]
    if t is not None:
        env._t = int(t)
    env._update_visibility()
    env._build_obs()


@pytest.fixture
def env() -> HideSeekCore:
    e = HideSeekCore()
    e.reset(seed=0, preset="A")
    return e


EAST, NORTH, WEST, SOUTH = 0.0, math.pi / 2, math.pi, -math.pi / 2
