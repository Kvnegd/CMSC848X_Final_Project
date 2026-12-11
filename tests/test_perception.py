"""Perception: cone + line of sight, proximity ring, and the behaviour flags (AGENTS.md §3.4)."""

from __future__ import annotations

import math

from hideseek.env import constants as C
from hideseek.env.core import CoreConfig, HideSeekCore
from hideseek.env.perception import in_cone, visibility
from tests.conftest import EAST, NORTH, WEST, place

# The env-v2 preset-B divider (two walls, door at y in [-0.8, 0.8]); kept as a fixed fixture.
DOOR_WALLS = ((-0.15, -7.5, 0.15, -0.8), (-0.15, 0.8, 0.15, 7.5))
NO_WALLS: tuple = ()


def test_cone_boundaries_inclusive() -> None:
    half_s = math.cos(math.radians(45.0))
    assert in_cone(0, 0, EAST, 5, 5, half_s)  # exactly on the 45 deg edge
    assert not in_cone(0, 0, EAST, 5, 5.2, half_s)
    assert not in_cone(0, 0, EAST, -5, 0, half_s)


def test_seeker_cone_vs_hider_cone() -> None:
    # Target 60 deg off-axis at 5 m: outside the Seeker's 90 deg cone, inside the Hider's 135 deg cone.
    tx, ty = 5 * math.cos(math.radians(60)), 5 * math.sin(math.radians(60))
    assert visibility(C.SEEKER, 0, 0, EAST, tx, ty, NO_WALLS) == (False, False)
    assert visibility(C.HIDER, 0, 0, EAST, tx, ty, NO_WALLS) == (True, True)


def test_wall_blocks_cone() -> None:
    assert visibility(C.SEEKER, -3, 3, EAST, 3, 3, DOOR_WALLS) == (False, False)
    assert visibility(C.SEEKER, -3, 0, EAST, 3, 0, DOOR_WALLS) == (True, True)  # via the doorway


def test_ring_sees_behind_but_not_through_walls_by_default() -> None:
    assert C.RING_REQUIRES_LOS is True  # PRELAUNCH change 1 (was False)
    # Opponent directly behind, 1.5 m away, no wall: ring only.
    assert visibility(C.SEEKER, 0, 0, EAST, -1.5, 0, NO_WALLS) == (True, False)
    # Just outside the Seeker's 2 m ring.
    assert visibility(C.SEEKER, 0, 0, EAST, -2.01, 0, NO_WALLS) == (False, False)
    # Hider ring radius.
    r_h = C.HIDER_RING_RADIUS
    assert visibility(C.HIDER, 0, 0, EAST, -(r_h - 0.1), 0, NO_WALLS) == (True, False)
    assert visibility(C.HIDER, 0, 0, EAST, -(r_h + 0.1), 0, NO_WALLS) == (False, False)
    # Ring across the divider: (-0.7, 3) vs (0.7, 3) is 1.4 m apart, with the wall in between.
    assert visibility(C.SEEKER, -0.7, 3, NORTH, 0.7, 3, DOOR_WALLS) == (False, False)
    # The legacy flag value still sees through walls (tactile ring).
    assert visibility(C.SEEKER, -0.7, 3, NORTH, 0.7, 3, DOOR_WALLS, ring_requires_los=False) == (True, False)
    assert visibility(C.SEEKER, 0, 0, EAST, -1.5, 0, NO_WALLS, ring_requires_los=False) == (True, False)


def test_cone_and_los_flag_excludes_ring() -> None:
    vis, cone_los = visibility(C.SEEKER, 0, 0, WEST, 1.0, 0, NO_WALLS)  # behind, inside ring
    assert vis and not cone_los


def test_seeker_blind_in_prep_flag() -> None:
    env = HideSeekCore()
    env.reset(seed=0, preset="B")
    place(env, seeker=(-3, 0, EAST), hider=(-1, 0, WEST), t=0)
    assert env.observe_dict(C.SEEKER)["opp_visible"][0] == 0.0
    assert env.observe_dict(C.HIDER)["opp_visible"][0] == 1.0  # Hider sees during prep
    place(env, seeker=(-3, 0, EAST), hider=(-1, 0, WEST), t=C.PREP_STEPS)
    assert env.observe_dict(C.SEEKER)["opp_visible"][0] == 1.0

    env2 = HideSeekCore(CoreConfig(seeker_blind_in_prep=False))
    env2.reset(seed=0, preset="B")
    place(env2, seeker=(-3, 0, EAST), hider=(-1, 0, WEST), t=0)
    assert env2.observe_dict(C.SEEKER)["opp_visible"][0] == 1.0


def test_ring_requires_los_flag_in_core() -> None:
    env_default = HideSeekCore()
    env_default.reset(seed=0, preset="B")
    place(env_default, seeker=(-0.7, 3, NORTH), hider=(0.7, 3, NORTH), t=C.PREP_STEPS)
    assert env_default.observe_dict(C.SEEKER)["opp_visible"][0] == 0.0  # default: wall blocks the ring
    assert env_default.observe_dict(C.HIDER)["opp_visible"][0] == 0.0
    env = HideSeekCore(CoreConfig(ring_requires_los=False))
    env.reset(seed=0, preset="B")
    place(env, seeker=(-0.7, 3, NORTH), hider=(0.7, 3, NORTH), t=C.PREP_STEPS)
    assert env.observe_dict(C.SEEKER)["opp_visible"][0] == 1.0  # legacy flag: ring through the wall
