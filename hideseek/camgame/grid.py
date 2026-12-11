"""The categorical belief grid (docs/CAMGAME.md). One canvas for every map.

Every layout lies inside the canvas [-CANVAS_HALF, CANVAS_HALF]^2 (24 x 24 m), cut into 48 x 48 cells of
``GRID_CELL`` = 0.5 m. A cell is *walkable* on a layout if an agent centre can lie in it (clearance >= the agent
radius from every wall, perimeter included). Belief heads output one logit per canvas cell; the layout's
walkable mask (public: it follows from the floor plan) removes the others. The training label is the canvas
index of the cell that holds the opponent's centre. Pure NumPy.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from hideseek.camgame import constants as C
from hideseek.camgame.layouts import get_layout

N_CELLS = int(round(2 * C.CANVAS_HALF / C.GRID_CELL))  # 48 per side
K_CELLS = N_CELLS * N_CELLS  # 2304


def grid_size(layout: str | None = None) -> int:
    """Cells per side of the canvas grid (the same for every layout)."""
    return N_CELLS


def cell_of(x: float, y: float, layout: str | None = None) -> int:
    """Canvas index (row-major, row = y) of the cell that contains point (x, y) m."""
    i = min(N_CELLS - 1, max(0, int(math.floor((x + C.CANVAS_HALF) / C.GRID_CELL))))
    j = min(N_CELLS - 1, max(0, int(math.floor((y + C.CANVAS_HALF) / C.GRID_CELL))))
    return j * N_CELLS + i


def cell_centers(layout: str | None = None) -> np.ndarray:
    """``float64[K_CELLS, 2]`` canvas cell centres (m), row-major (row = y)."""
    c = -C.CANVAS_HALF + (np.arange(N_CELLS) + 0.5) * C.GRID_CELL
    xs, ys = np.meshgrid(c, c)
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


@lru_cache(maxsize=None)
def walkable_mask(layout: str = C.LAYOUT) -> np.ndarray:
    """``bool[K_CELLS]``: canvas cells that can contain an agent centre on ``layout`` (11 x 11 samples per cell,
    edges included, so the mask is a superset of every reachable label)."""
    lay = get_layout(layout)
    off = np.linspace(0.0, C.GRID_CELL, 11)
    ox, oy = np.meshgrid(off, off)
    ox, oy = ox.ravel(), oy.ravel()
    a = lay.walls_array
    mask = np.zeros(K_CELLS, dtype=bool)
    for j in range(N_CELLS):
        for i in range(N_CELLS):
            px = -C.CANVAS_HALF + i * C.GRID_CELL + ox
            py = -C.CANVAS_HALF + j * C.GRID_CELL + oy
            inside = (np.abs(px) <= lay.half) & (np.abs(py) <= lay.half)
            if not inside.any():
                continue
            px, py = px[inside], py[inside]
            dx = np.maximum(np.maximum(a[None, :, 0] - px[:, None], 0.0), px[:, None] - a[None, :, 2])
            dy = np.maximum(np.maximum(a[None, :, 1] - py[:, None], 0.0), py[:, None] - a[None, :, 3])
            mask[j * N_CELLS + i] = bool((np.hypot(dx, dy).min(axis=1) >= C.AGENT_RADIUS - 1e-9).any())
    mask.setflags(write=False)
    return mask


@lru_cache(maxsize=None)
def walkable_index(layout: str = C.LAYOUT) -> tuple[np.ndarray, np.ndarray]:
    """``(cells int64[K], lookup int64[K_CELLS])``: canvas index of each walkable cell, and the walkable index of
    each canvas cell (-1 where not walkable)."""
    mask = walkable_mask(layout)
    cells = np.flatnonzero(mask)
    lookup = np.full(mask.size, -1, dtype=np.int64)
    lookup[cells] = np.arange(cells.size)
    cells.setflags(write=False)
    lookup.setflags(write=False)
    return cells, lookup


def label_of(x: float, y: float, layout: str = C.LAYOUT) -> int:
    """Canvas index of the cell holding point (x, y) m (the belief head's training label).

    The game's axis-separated wall resolution can leave a body centre slightly closer than its radius to a wall
    corner, in a cell the (sampled) walkable mask excludes. Such a position is labelled with the nearest walkable
    cell (by cell-centre distance) instead of raising: the belief is defined over walkable cells only. Positions in
    walkable cells, i.e. every label of the recorded data, are unchanged."""
    k = cell_of(x, y)
    mask = walkable_mask(layout)
    if mask[k]:
        return k
    cells = np.flatnonzero(mask)
    centers = cell_centers()[cells]
    return int(cells[np.argmin((centers[:, 0] - x) ** 2 + (centers[:, 1] - y) ** 2)])


def uniform_prior(layout: str = C.LAYOUT) -> np.ndarray:
    """``float32[K_CELLS]``: the uninformative map prior (uniform over the layout's walkable cells)."""
    m = walkable_mask(layout).astype(np.float32)
    return m / m.sum()


def to_image(p: np.ndarray, layout: str | None = None) -> np.ndarray:
    """Reshape canvas probabilities ``[..., K_CELLS]`` to ``[..., 48, 48]`` (row = y)."""
    return p.reshape(p.shape[:-1] + (N_CELLS, N_CELLS))


@lru_cache(maxsize=None)
def map_image(layout: str = C.LAYOUT, size: int = C.IMAGE_SIZE) -> np.ndarray:
    """``uint8[size, size, 1]`` floor plan on the canvas (row 0 = top = +y): 255 where a body can stand
    (open floor inside the map), 0 for walls and outside. Public; the agents get it as an image channel."""
    lay = get_layout(layout)
    c = -C.CANVAS_HALF + (np.arange(size) + 0.5) * (2 * C.CANVAS_HALF / size)
    xs, ys = np.meshgrid(c, c[::-1])
    px, py = xs.ravel(), ys.ravel()
    a = lay.walls_array
    dx = np.maximum(np.maximum(a[None, :, 0] - px[:, None], 0.0), px[:, None] - a[None, :, 2])
    dy = np.maximum(np.maximum(a[None, :, 1] - py[:, None], 0.0), py[:, None] - a[None, :, 3])
    open_ = (np.hypot(dx, dy).min(axis=1) > 0.0) & (np.abs(px) < lay.half) & (np.abs(py) < lay.half)
    img = (open_.reshape(size, size, 1) * 255).astype(np.uint8)
    img.setflags(write=False)
    return img
