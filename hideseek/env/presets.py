"""Wall presets A/B/C/D (AGENTS.md §3.1) and their cached A* occupancy grids (§4).

Pure NumPy + standard library (core import rule, AGENTS.md §11).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from hideseek.env import constants as C
from hideseek.env.geometry import Rect, perimeter_walls, point_rect_distance, rects_to_array


@dataclass(frozen=True)
class Preset:
    """Static geometry of one arena layout.

    Attributes:
        name: preset id, one of ``constants.PRESET_NAMES``.
        interior: interior wall rectangles (m).
        walls: interior + perimeter rectangles (m), as Python tuples (used by collision and LOS).
        walls_array: ``float64[W, 4]`` version of ``walls`` (used by ray casting and spawning).
    """

    name: str
    interior: tuple[Rect, ...]
    walls: tuple[Rect, ...]
    walls_array: np.ndarray

    def clearance(self, x: float, y: float) -> float:
        """Distance (m) from point (x, y) to the nearest wall, perimeter included."""
        return float(point_rect_distance(x, y, self.walls_array).min())


@lru_cache(maxsize=None)
def get_preset(name: str) -> Preset:
    """Return the (cached, immutable) preset with the given name."""
    if name not in C.PRESET_WALLS:
        raise KeyError(f"unknown preset {name!r}; expected one of {C.PRESET_NAMES}")
    interior = tuple(tuple(float(v) for v in r) for r in C.PRESET_WALLS[name])
    walls = interior + perimeter_walls()
    arr = rects_to_array(walls)
    arr.setflags(write=False)
    return Preset(name=name, interior=interior, walls=walls, walls_array=arr)  # type: ignore[arg-type]


@dataclass(frozen=True)
class OccupancyGrid:
    """A* grid: ``occupied[i, j]`` is True when cell (row i = y, col j = x) is blocked.

    Cell centres are at ``origin + (j + 0.5) * cell`` in x and ``origin + (i + 0.5) * cell`` in y.
    A cell is blocked when its centre is closer than ``inflation`` (m) to any wall, perimeter included.
    """

    occupied: np.ndarray  # bool[n, n], read-only
    cell: float  # m
    origin: float  # m, world coordinate of the grid's lower-left corner
    inflation: float  # m

    @property
    def n(self) -> int:
        """Number of cells per side."""
        return int(self.occupied.shape[0])

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Map a world point (m) to its (row, col) cell index, clipped to the grid."""
        j = int(np.clip((x - self.origin) // self.cell, 0, self.n - 1))
        i = int(np.clip((y - self.origin) // self.cell, 0, self.n - 1))
        return i, j

    def cell_to_world(self, i: int, j: int) -> tuple[float, float]:
        """Centre (m) of cell (row i, col j)."""
        return (self.origin + (j + 0.5) * self.cell, self.origin + (i + 0.5) * self.cell)


@lru_cache(maxsize=None)
def occupancy_grid(name: str, cell: float = C.ASTAR_CELL, inflation: float = C.ASTAR_INFLATION) -> OccupancyGrid:
    """Build (once, then cache) the inflated occupancy grid for a preset."""
    preset = get_preset(name)
    n = int(round(C.ARENA_SIZE / cell))
    centres = -C.ARENA_HALF + (np.arange(n) + 0.5) * cell
    xs, ys = np.meshgrid(centres, centres)  # ys varies along rows
    w = preset.walls_array
    dx = np.maximum(np.maximum(w[:, 0][:, None, None] - xs, 0.0), xs - w[:, 2][:, None, None])
    dy = np.maximum(np.maximum(w[:, 1][:, None, None] - ys, 0.0), ys - w[:, 3][:, None, None])
    dist = np.hypot(dx, dy).min(axis=0)
    occ = dist < inflation
    occ.setflags(write=False)
    return OccupancyGrid(occupied=occ, cell=cell, origin=-C.ARENA_HALF, inflation=inflation)
