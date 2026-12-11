"""What an agent's camera can see, on the 0.5 m belief grid (public information: own pose + floor plan).

Used by the filtered belief (``dreamer/camgame_filter.py``) to remove probability from cells the agent is looking
at and does not see the opponent in. Two parts:

* ``los_table(layout)``: line of sight between canvas cells, as packed bits ``uint8[K, K/8]`` (row = the viewer's
  cell). Like the game's ``line_of_sight`` (rays across the opponent's silhouette), a target cell is in sight when
  a segment from the viewer's cell centre to the target centre or to either side of a body standing there
  (centre +/- one body radius, perpendicular to the line of sight) crosses no wall rectangle (perimeter included).
  The viewer's position is quantised to its cell centre (<= 0.35 m off); the field-of-view test below uses the
  exact position and heading. Tables are cached in ``runs/camgame/cache/los_v2/<layout>.npz``.
* ``fov_mask(...)``: cells inside the horizontal field of view, widened by the angle the opponent's body
  subtends (a body whose centre is just outside the view can still appear at the image's edge).

``visible_cells`` combines both. Cells that are not walkable are never visible (no body stands there).
"""

from __future__ import annotations

import math
import pathlib
from functools import lru_cache

import numpy as np

from hideseek.camgame import constants as C
from hideseek.camgame.grid import K_CELLS, N_CELLS, cell_centers, walkable_mask

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / "runs/camgame/cache/los_v2"
_EPS = 1e-9


def _segments_hit(p0: np.ndarray, p1: np.ndarray, rects: np.ndarray) -> np.ndarray:
    """``bool[...]``: does the segment p0 -> p1 (``[..., 2]``) cross any rectangle of ``rects`` ``[W, 4]``
    (x0, y0, x1, y1)? Slab test; segments that only touch a rectangle's boundary count as crossing."""
    d = p1 - p0
    hit = np.zeros(p0.shape[:-1], bool)
    for x0, y0, x1, y1 in rects:
        tmin = np.zeros(p0.shape[:-1])
        tmax = np.ones(p0.shape[:-1])
        ok = np.ones(p0.shape[:-1], bool)
        for k, (lo, hi) in enumerate(((x0, x1), (y0, y1))):
            dk, pk = d[..., k], p0[..., k]
            par = np.abs(dk) < _EPS
            ok &= ~(par & ((pk < lo) | (pk > hi)))
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (lo - pk) / np.where(par, 1.0, dk)
                t2 = (hi - pk) / np.where(par, 1.0, dk)
            ta, tb = np.minimum(t1, t2), np.maximum(t1, t2)
            tmin = np.where(par, tmin, np.maximum(tmin, ta))
            tmax = np.where(par, tmax, np.minimum(tmax, tb))
        hit |= ok & (tmin <= tmax)
    return hit


def compute_los_table(layout: str, chunk: int = 48) -> np.ndarray:
    """Packed ``uint8[K, K // 8]`` line-of-sight bits between canvas cell centres (rows of non-walkable cells and
    columns of non-walkable cells are 0)."""
    from hideseek.camgame.layouts import get_layout

    rects = np.asarray(get_layout(layout).walls, np.float64).reshape(-1, 4)
    cen = cell_centers()
    walk = walkable_mask(layout).ravel().astype(bool)
    out = np.zeros((K_CELLS, K_CELLS), bool)
    own = np.flatnonzero(walk)
    tgt = np.flatnonzero(walk)
    for i in range(0, len(own), chunk):
        rows = own[i:i + chunk]
        p0 = np.broadcast_to(cen[rows][:, None, :], (len(rows), len(tgt), 2))
        c1 = np.broadcast_to(cen[tgt][None, :, :], (len(rows), len(tgt), 2))
        d = c1 - p0
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        perp = np.stack([-d[..., 1], d[..., 0]], -1) / np.maximum(n, 1e-9) * C.AGENT_RADIUS
        seen = np.zeros((len(rows), len(tgt)), bool)
        for off in (0.0, 1.0, -1.0):
            seen |= ~_segments_hit(p0, c1 + off * perp, rects)
        out[np.ix_(rows, tgt)] = seen | (n[..., 0] <= C.AGENT_RADIUS)
    return np.packbits(out, axis=1)


@lru_cache(maxsize=None)
def los_table(layout: str) -> np.ndarray:
    """Cached packed line-of-sight table of ``layout`` (see module docstring)."""
    p = CACHE / f"{layout}.npz"
    if p.exists():
        return np.load(p)["los"]
    t = compute_los_table(layout)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, los=t)
    tmp.replace(p)
    return t


def cell_index(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Canvas cell index of positions (m), clipped to the canvas."""
    i = np.clip(np.floor((np.asarray(x) + C.CANVAS_HALF) / C.GRID_CELL).astype(np.int64), 0, N_CELLS - 1)
    j = np.clip(np.floor((np.asarray(y) + C.CANVAS_HALF) / C.GRID_CELL).astype(np.int64), 0, N_CELLS - 1)
    return j * N_CELLS + i


def los_rows(layouts, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``bool[N, K]``: line of sight from each viewer's cell (``layouts`` [N] map names, positions [N] in m)."""
    cells = cell_index(x, y)
    out = np.empty((len(cells), K_CELLS // 8), np.uint8)
    names = np.asarray([str(l) for l in layouts])
    for name in np.unique(names):
        sel = names == name
        out[sel] = los_table(str(name))[cells[sel]]
    return np.unpackbits(out, axis=1).astype(bool)


def fov_mask(x: np.ndarray, y: np.ndarray, th: np.ndarray, hfov_deg: float) -> np.ndarray:
    """``bool[N, K]``: cells whose centre lies within the horizontal field of view widened by the angle the
    opponent's body subtends at that distance (cells within one body radius count as in view)."""
    cen = cell_centers()
    dx = cen[None, :, 0] - np.asarray(x, np.float64)[:, None]
    dy = cen[None, :, 1] - np.asarray(y, np.float64)[:, None]
    d = np.hypot(dx, dy)
    rel = np.angle(np.exp(1j * (np.arctan2(dy, dx) - np.asarray(th, np.float64)[:, None])))
    widen = np.arcsin(np.clip(C.AGENT_RADIUS / np.maximum(d, 1e-6), 0.0, 1.0))
    return (np.abs(rel) <= math.radians(hfov_deg) / 2 + widen) | (d <= C.AGENT_RADIUS)


def visible_cells(layouts, x: np.ndarray, y: np.ndarray, th: np.ndarray, role: int) -> np.ndarray:
    """``bool[N, K]``: cells that ``role``'s camera at (x, y, th) can see (field of view and line of sight)."""
    return los_rows(layouts, x, y) & fov_mask(x, y, th, C.HFOV_DEG[role])
