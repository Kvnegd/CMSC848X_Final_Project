"""Preset D, "pillars" (docs/PRELAUNCH_PLAN.md change 4): geometry, spawning, passability, bots."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from hideseek.bots.hider_bot import HiderBot
from hideseek.bots.seeker_bot import SeekerBot
from hideseek.bots.view import make_bot_view
from hideseek.env import constants as C
from hideseek.env.core import HideSeekCore
from hideseek.env.perception import COS_HALF_CONE, in_cone
from hideseek.env.presets import get_preset, occupancy_grid
from tests.conftest import EAST, place

NORTH_ACTION = 2


def rect_gap(a: tuple, b: tuple) -> float:
    """Euclidean distance (m) between two axis-aligned rectangles (0 if they touch or overlap)."""
    dx = max(0.0, b[0] - a[2], a[0] - b[2])
    dy = max(0.0, b[1] - a[3], a[1] - b[3])
    return math.hypot(dx, dy)


def test_preset_d_geometry() -> None:
    assert "D" in C.PRESET_NAMES and C.PRESET_NAMES.index("D") == 3
    walls = C.PRESET_WALLS["D"]
    assert len(walls) == 6
    centres = sorted(((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in walls)
    assert centres == sorted((x, y) for x in (-4.0, 0.0, 4.0) for y in (-2.5, 2.5))
    for x0, y0, x1, y1 in walls:
        assert x1 - x0 == pytest.approx(1.5) and y1 - y0 == pytest.approx(1.5)


def test_preset_d_narrowest_corridor_fits_an_agent_with_margin() -> None:
    p = get_preset("D")
    interior = p.interior
    gaps = [rect_gap(a, b) for a, b in itertools.combinations(interior, 2)]
    gaps += [rect_gap(a, w) for a in interior for w in p.walls if w not in interior]
    narrowest = min(gaps)
    assert narrowest == pytest.approx(2.5)  # between neighbouring pillar columns
    assert narrowest >= 2 * C.AGENT_RADIUS + 2 * 0.5  # an agent disc plus 0.5 m margin each side
    # The inflated A* grid keeps every corridor open: the midpoint of each gap is a free cell.
    g = occupancy_grid("D")
    for x, y in [(-2.0, -2.5), (2.0, 2.5), (-6.125, 2.5), (0.0, 0.0), (0.0, -5.375)]:
        assert not g.occupied[g.world_to_cell(x, y)], (x, y)


def test_preset_d_spawning_succeeds_for_1000_seeds() -> None:
    env = HideSeekCore()
    for seed in range(1000):
        env.reset(seed=seed, preset="D")
        assert env.preset.name == "D"
        sx, sy, sth = env.own_pose(C.SEEKER)
        hx, hy, _ = env.own_pose(C.HIDER)
        assert env.preset.clearance(sx, sy) >= C.SPAWN_WALL_CLEARANCE
        assert env.preset.clearance(hx, hy) >= C.SPAWN_WALL_CLEARANCE
        assert math.hypot(hx - sx, hy - sy) >= C.SPAWN_MIN_SEPARATION
        assert not in_cone(sx, sy, sth, hx, hy, COS_HALF_CONE[C.SEEKER])


def test_preset_d_gap_between_pillars_is_passable() -> None:
    env = HideSeekCore()
    env.reset(seed=0, preset="D")
    place(env, seeker=(6.5, -6.5, EAST), hider=(-2.0, -6.0, math.pi / 2), t=0)
    for _ in range(35):  # 35 x 0.2 m = 7 m north, from y = -6 to y = 1
        env.step(C.ACTION_STAY, NORTH_ACTION)
    x, y, _ = env.own_pose(C.HIDER)
    assert x == pytest.approx(-2.0) and y > 0.5  # through the 2.5 m gap between the south-west and south-centre pillars


def test_both_bots_finish_50_episodes_on_d() -> None:
    core = HideSeekCore()
    seeker, hider = SeekerBot("medium"), HiderBot("medium")
    lengths = []
    for ep in range(50):
        s_core, s_s, s_h = np.random.SeedSequence(500 + ep).spawn(3)
        core.reset(seed=int(s_core.generate_state(1)[0]), preset="D")
        rs, rh = np.random.default_rng(s_s), np.random.default_rng(s_h)
        seeker.reset(rs)
        hider.reset(rh)
        while True:
            a = seeker.act(make_bot_view(core, C.SEEKER, rs))
            b = hider.act(make_bot_view(core, C.HIDER, rh))
            assert 0 <= a < C.NUM_ACTIONS and 0 <= b < C.NUM_ACTIONS
            out = core.step(a, b)
            if out.is_last:
                break
        lengths.append(core.t)
    assert len(lengths) == 50 and all(C.PREP_STEPS < n <= C.T_MAX for n in lengths)
