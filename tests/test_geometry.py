"""Geometry: ray casting, segment tests, circle-vs-AABB collision, presets and occupancy grids."""

from __future__ import annotations

import math
from collections import deque

import numpy as np
import pytest

from hideseek.env import constants as C
from hideseek.env.core import HideSeekCore
from hideseek.env.geometry import (
    RayCaster,
    disc_overlaps_rect,
    perimeter_walls,
    resolve_x,
    resolve_y,
    segment_blocked,
    wrap_angle,
)
from hideseek.env.presets import get_preset, occupancy_grid
from tests.conftest import place

ANGLES = np.radians(np.asarray(C.LIDAR_ANGLES_DEG))


def brute_ray(ox: float, oy: float, ang: float, walls) -> float:
    """Reference ray cast: exact per-wall, per-edge intersection in plain Python."""
    dx, dy = math.cos(ang), math.sin(ang)
    best = math.inf
    for x0, y0, x1, y1 in walls:
        for ex in (x0, x1):
            if abs(dx) > 1e-12:
                t = (ex - ox) / dx
                y = oy + t * dy
                if t > 0 and y0 - 1e-9 <= y <= y1 + 1e-9:
                    best = min(best, t)
        for ey in (y0, y1):
            if abs(dy) > 1e-12:
                t = (ey - oy) / dy
                x = ox + t * dx
                if t > 0 and x0 - 1e-9 <= x <= x1 + 1e-9:
                    best = min(best, t)
    return best


@pytest.mark.parametrize("name", C.PRESET_NAMES)
def test_raycast_matches_brute_force(name: str) -> None:
    p = get_preset(name)
    caster = RayCaster(p.walls_array, ANGLES, n_origins=2)
    rng = np.random.default_rng(1)
    n = 0
    while n < 200:
        pts = rng.uniform(-7.0, 7.0, size=(2, 2))
        if min(p.clearance(*pts[0]), p.clearance(*pts[1])) < 0.5:
            continue
        d = caster.cast(pts[:, 0].reshape(2, 1, 1), pts[:, 1].reshape(2, 1, 1))
        for i in range(2):
            ref = [brute_ray(pts[i, 0], pts[i, 1], a, p.walls) for a in ANGLES]
            np.testing.assert_allclose(d[i], ref, rtol=0, atol=1e-9)
        n += 1


def test_raycast_known_values() -> None:
    p = get_preset("B")
    caster = RayCaster(p.walls_array, ANGLES, n_origins=2)
    ox = np.array([-3.0, -3.0]).reshape(2, 1, 1)
    oy = np.array([0.0, 6.0]).reshape(2, 1, 1)
    d = caster.cast(ox, oy)
    # env-v3 island. From (-3, 0): east hits the island's west face at x = -0.15, west and north
    # hit the perimeter.
    assert d[0, 0] == pytest.approx(2.85)
    assert d[0, 8] == pytest.approx(4.5)
    assert d[0, 4] == pytest.approx(7.5)  # north
    # From (-3, 6): east passes above the island (it ends at y = 4.5) to the east perimeter.
    assert d[1, 0] == pytest.approx(10.5)
    assert d[1, 12] == pytest.approx(13.5)  # south, to the south perimeter
    assert np.all(d <= C.LIDAR_NORM)


def test_segment_blocked() -> None:
    walls = get_preset("B").interior
    assert segment_blocked(-3, 3, 3, 3, walls)  # through the island
    assert segment_blocked(-3, 0, 3, 0, walls)  # through the island's middle (no doorway)
    assert not segment_blocked(-3, 6, 3, 6, walls)  # through the top passage
    assert not segment_blocked(-3, -6, 3, -6, walls)  # through the bottom passage
    assert not segment_blocked(-3, 3, -1, 5, walls)  # same side
    assert segment_blocked(0, -3, 0, 3, walls)  # vertical, inside the island
    assert not segment_blocked(1, -5, 1, 5, walls)  # vertical, beside it


def test_wrap_angle() -> None:
    for a in np.linspace(-10, 10, 101):
        w = wrap_angle(float(a))
        assert -math.pi < w <= math.pi
        assert math.isclose(math.cos(w), math.cos(a), abs_tol=1e-12)
        assert math.isclose(math.sin(w), math.sin(a), abs_tol=1e-12)


def test_resolve_stops_at_wall_face() -> None:
    walls = get_preset("B").walls
    r = C.AGENT_RADIUS
    x = resolve_x(-0.5, 3.0, -0.8, r, walls)  # moved +x into the divider's west face
    assert x == pytest.approx(-0.15 - r, abs=1e-6)
    y = resolve_y(-3.0, 7.3, 6.9, r, walls)  # moved +y into the north perimeter
    assert y == pytest.approx(C.ARENA_HALF - r, abs=1e-6)


def test_corner_resolution_uses_circle_geometry() -> None:
    # Disc just beyond the divider's end (y < -0.8 is wall); moving +x past its corner (-0.15, 0.8)...
    walls = ((-0.15, 0.8, 0.15, 7.5),)
    r = 0.5
    y = 0.5  # 0.3 below the corner; horizontal clearance needed = sqrt(0.25 - 0.09) = 0.4
    x = resolve_x(-0.3, y, -0.7, r, walls)
    assert x == pytest.approx(-0.15 - 0.4, abs=1e-6)
    assert not disc_overlaps_rect(x, y, r, walls[0])


@pytest.mark.parametrize("name", C.PRESET_NAMES)
def test_random_walk_never_penetrates_walls(name: str) -> None:
    env = HideSeekCore()
    rng = np.random.default_rng(7)
    for ep in range(10):
        env.reset(seed=ep, preset=name)
        walls = env.preset.walls
        done = False
        while not done:
            out = env.step(int(rng.integers(9)), int(rng.integers(9)))
            done = out.is_last
            for i in (C.SEEKER, C.HIDER):
                x, y, _ = env.own_pose(i)
                for w in walls:
                    assert not disc_overlaps_rect(x, y, C.AGENT_RADIUS - 1e-6, w)


@pytest.mark.parametrize("y", [6.0, -6.0])
def test_island_passages_are_passable(y: float) -> None:
    env = HideSeekCore()
    env.reset(seed=0, preset="B")
    place(env, seeker=(-5.0, 0.0, 0.0), hider=(-3.0, y, 0.0), t=0)
    for _ in range(40):
        env.step(C.ACTION_STAY, 0)  # Hider drives east through the top or bottom passage
    assert env.own_pose(C.HIDER)[0] > 3.0


def test_island_middle_blocks_crossing() -> None:
    env = HideSeekCore()
    env.reset(seed=0, preset="B")
    place(env, seeker=(-5.0, -6.0, 0.0), hider=(-3.0, 0.0, 0.0), t=0)
    for _ in range(40):
        env.step(C.ACTION_STAY, 0)  # Hider drives east into the island
    assert env.own_pose(C.HIDER)[0] == pytest.approx(-0.15 - C.AGENT_RADIUS, abs=1e-6)


def test_perimeter_walls_enclose_arena() -> None:
    pw = perimeter_walls()
    assert len(pw) == 4
    # Every point just outside the arena is inside some perimeter slab.
    h = C.ARENA_HALF
    for px, py in [(-h - 0.1, 0), (h + 0.1, 0), (0, -h - 0.1), (0, h + 0.1), (h + 0.1, h + 0.1)]:
        assert any(x0 <= px <= x1 and y0 <= py <= y1 for x0, y0, x1, y1 in pw)


@pytest.mark.parametrize("name", C.PRESET_NAMES)
def test_occupancy_grid_connected_and_cached(name: str) -> None:
    g = occupancy_grid(name)
    assert g is occupancy_grid(name)  # cached
    assert g.occupied.shape == (60, 60)
    assert not g.occupied.flags.writeable
    free = ~g.occupied
    start = tuple(np.argwhere(free)[0])
    seen = np.zeros_like(free)
    seen[start] = True
    q = deque([start])
    while q:
        i, j = q.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < g.n and 0 <= b < g.n and free[a, b] and not seen[a, b]:
                seen[a, b] = True
                q.append((a, b))
    assert seen.sum() == free.sum(), "free space must be one connected region"


def test_occupancy_grid_marks_doors_free() -> None:
    g = occupancy_grid("B")
    for y in (6.0, -6.0):  # the island's top and bottom passages
        i, j = g.world_to_cell(0.0, y)
        assert not g.occupied[i, j]
    for y in (0.0, 3.0, -4.9):  # the island itself, inflated by ASTAR_INFLATION
        i, j = g.world_to_cell(0.0, y)
        assert g.occupied[i, j]
    gc = occupancy_grid("C")
    for x, y in [(2.5, 5.0), (5.0, 2.5)]:  # the two doors of the corner room
        i, j = gc.world_to_cell(x, y)
        assert not gc.occupied[i, j]
