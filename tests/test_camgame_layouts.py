"""Hallway map H (hideseek/camgame/layouts.py): connectivity, passable doors, grid sizes, bots on it."""

from __future__ import annotations

import numpy as np
import pytest

from hideseek.camgame import constants as C
from hideseek.camgame.bots import make_bot
from hideseek.camgame.core import CamGameConfig
from hideseek.camgame.grid import grid_size, walkable_index
from hideseek.camgame.gridbots import GridBot, grid_map
from hideseek.camgame.layouts import get_layout
from hideseek.camgame.rollout import play_round
from hideseek.env.geometry import resolve_x, resolve_y


def test_layouts_and_shared_canvas() -> None:
    assert get_layout("H").half == 10.0 and get_layout("D").half == 7.5 and get_layout("G0").half == 12.0
    assert grid_size("H") == grid_size("G3") == 48, "one 48 x 48 belief canvas for every map"
    for name in ("D", "H", "G0"):
        cells = walkable_index(name)[0]
        assert 500 < cells.size < 48 * 48
    assert C.LAYOUT == "H"


def test_generated_maps_are_deterministic_and_connected() -> None:
    from hideseek.camgame.maps import pool

    assert get_layout("G5").interior == get_layout("G5").interior
    # The final redesign uses 48 training and 12 held-out generated arenas; H is legacy only.
    assert len(pool("train")) == 48 and len(pool("heldout")) == 12
    assert "H" not in pool("train") and not set(pool("train")) & set(pool("heldout"))
    assert all(name.endswith("o10") for name in pool("train") + pool("heldout"))
    for name in pool("web")[:3]:
        g = grid_map(name)
        free = np.flatnonzero(g.free)
        dist, _ = g.dijkstra(int(free[0]))
        assert np.isfinite(dist[free]).all()


def test_every_free_cell_is_reachable() -> None:
    g = grid_map("H")
    free = np.flatnonzero(g.free)
    dist, _ = g.dijkstra(int(free[0]))
    assert np.isfinite(dist[free]).all()


@pytest.mark.parametrize("start,vel", [((4.4, 0.0), (0, 1)), ((8.7, 5.0), (-1, 0)), ((-8.7, 3.5), (1, 0)), ((-4.5, 8.7), (0, -1)),
                                       ((0.0, -5.0), (-1, 0)), ((-5.0, -8.7), (0, 1)), ((3.5, 0.0), (0, -1)), ((0.0, -3.5), (1, 0))])
def test_a_body_fits_through_every_door(start: tuple[float, float], vel: tuple[int, int]) -> None:
    """Walking straight at a door from the corridor gets the body at least 2.5 m in (well past the wall)."""
    walls = get_layout("H").walls
    x, y = start
    for _ in range(20):
        nx = resolve_x(x + vel[0] * 0.2, y, x, C.AGENT_RADIUS, walls)
        y = resolve_y(nx, y + vel[1] * 0.2, y, C.AGENT_RADIUS, walls)
        x = nx
    assert np.hypot(x - start[0], y - start[1]) > 2.5


def test_grid_bots_play_the_hallway_map() -> None:
    assert isinstance(make_bot("scripted_medium", C.SEEKER, "H"), GridBot)
    rec = play_round(make_bot("scripted_medium", C.SEEKER, "H"), make_bot("scripted_medium", C.HIDER, "H"), 30001,
                     CamGameConfig(layout="H", round_steps=450, render=False))
    moved = [np.hypot(*(rec["pose"][-1, r, :2] - rec["pose"][0, r, :2])) for r in (0, 1)]
    assert all(m > 1.0 for m in moved)
    assert ((rec["action"][1:] >= 0) & (rec["action"][1:] < C.NUM_ACTIONS)).all()
