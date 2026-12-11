"""Geometry primitives: axis-aligned wall rectangles, circle-vs-AABB collision, analytical ray casting.

All lengths are metres. A wall is ``(x0, y0, x1, y1)`` with ``x0 < x1`` and ``y0 < y1``.
Pure NumPy + standard library (core import rule, AGENTS.md §11).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from hideseek.env import constants as C

Rect = tuple[float, float, float, float]

# Replacement for a zero direction component in the slab test. 1 / _TINY is a huge but finite
# inverse, which avoids inf * 0 = NaN when an origin lies exactly on a slab boundary.
_TINY: float = 1e-12
_EPS: float = 1e-9  # m, separation left after pushing a disc out of a wall


def perimeter_walls() -> tuple[Rect, ...]:
    """Return the four solid perimeter slabs just outside the arena (metres)."""
    h, t = C.ARENA_HALF, C.PERIMETER_THICKNESS
    return (
        (-h - t, -h - t, -h, h + t),  # west
        (h, -h - t, h + t, h + t),  # east
        (-h - t, -h - t, h + t, -h),  # south
        (-h - t, h, h + t, h + t),  # north
    )


def rects_to_array(rects: Sequence[Rect]) -> np.ndarray:
    """Stack rectangles into a ``float64[W, 4]`` array of (x0, y0, x1, y1) in metres."""
    arr = np.asarray(rects, dtype=np.float64).reshape(-1, 4)
    if np.any(arr[:, 2] <= arr[:, 0]) or np.any(arr[:, 3] <= arr[:, 1]):
        raise ValueError("every wall must satisfy x0 < x1 and y0 < y1")
    return arr


def point_rect_distance(x: float, y: float, rects: np.ndarray) -> np.ndarray:
    """Euclidean distance (m) from point (x, y) to each rectangle in ``rects`` (0 if inside)."""
    dx = np.maximum(np.maximum(rects[:, 0] - x, 0.0), x - rects[:, 2])
    dy = np.maximum(np.maximum(rects[:, 1] - y, 0.0), y - rects[:, 3])
    return np.hypot(dx, dy)


def disc_overlaps_rect(x: float, y: float, r: float, rect: Rect) -> bool:
    """True iff the open disc of radius ``r`` (m) centred at (x, y) overlaps ``rect``."""
    x0, y0, x1, y1 = rect
    cx = x0 if x < x0 else (x1 if x > x1 else x)
    cy = y0 if y < y0 else (y1 if y > y1 else y)
    return (x - cx) ** 2 + (y - cy) ** 2 < r * r


def resolve_x(x: float, y: float, x_prev: float, r: float, rects: Sequence[Rect]) -> float:
    """Push a disc out of every overlapping wall along the x axis only.

    Args:
        x: candidate centre x after the x move (m).
        y: centre y (m), unchanged by this resolution.
        x_prev: centre x before the move (m); decides which side of a wall the disc came from.
        r: disc radius (m).
        rects: walls as Python tuples (faster than NumPy for a handful of walls).

    Returns:
        The corrected centre x (m).
    """
    for x0, y0, x1, y1 in rects:
        cx = x0 if x < x0 else (x1 if x > x1 else x)
        cy = y0 if y < y0 else (y1 if y > y1 else y)
        if (x - cx) ** 2 + (y - cy) ** 2 >= r * r:
            continue
        dy = (y0 - y) if y < y0 else ((y - y1) if y > y1 else 0.0)
        need = math.sqrt(max(r * r - dy * dy, 0.0)) + _EPS
        if x_prev <= 0.5 * (x0 + x1):
            x = x0 - need
        else:
            x = x1 + need
    return x


def resolve_y(x: float, y: float, y_prev: float, r: float, rects: Sequence[Rect]) -> float:
    """Push a disc out of every overlapping wall along the y axis only. See :func:`resolve_x`."""
    for x0, y0, x1, y1 in rects:
        cx = x0 if x < x0 else (x1 if x > x1 else x)
        cy = y0 if y < y0 else (y1 if y > y1 else y)
        if (x - cx) ** 2 + (y - cy) ** 2 >= r * r:
            continue
        dx = (x0 - x) if x < x0 else ((x - x1) if x > x1 else 0.0)
        need = math.sqrt(max(r * r - dx * dx, 0.0)) + _EPS
        if y_prev <= 0.5 * (y0 + y1):
            y = y0 - need
        else:
            y = y1 + need
    return y


def segment_blocked(px: float, py: float, qx: float, qy: float, rects: Sequence[Rect]) -> bool:
    """True iff the segment p->q (m) intersects any wall rectangle (closed slab test, t in [0, 1])."""
    dx = qx - px
    dy = qy - py
    for x0, y0, x1, y1 in rects:
        t_near = 0.0
        t_far = 1.0
        if abs(dx) < _TINY:
            if px < x0 or px > x1:
                continue
        else:
            inv = 1.0 / dx
            ta = (x0 - px) * inv
            tb = (x1 - px) * inv
            if ta > tb:
                ta, tb = tb, ta
            if ta > t_near:
                t_near = ta
            if tb < t_far:
                t_far = tb
            if t_near > t_far:
                continue
        if abs(dy) < _TINY:
            if py < y0 or py > y1:
                continue
        else:
            inv = 1.0 / dy
            ta = (y0 - py) * inv
            tb = (y1 - py) * inv
            if ta > tb:
                ta, tb = tb, ta
            if ta > t_near:
                t_near = ta
            if tb < t_far:
                t_far = tb
            if t_near > t_far:
                continue
        return True
    return False


class RayCaster:
    """Vectorized slab-test ray caster for fixed world-frame ray angles against a wall set.

    Rays start at agent centres, which are always outside every wall, so the first hit is the
    entry distance ``t_near`` of the nearest slab interval with ``t_near <= t_far``.
    """

    def __init__(self, rects: np.ndarray, angles_rad: np.ndarray, n_origins: int = 2) -> None:
        """
        Args:
            rects: ``float64[W, 4]`` walls (m). Must enclose the arena so every ray hits something.
            angles_rad: ``float64[R]`` world-frame ray angles (rad).
            n_origins: number of origins cast per call (2 for the joint env).
        """
        d = np.stack([np.cos(angles_rad), np.sin(angles_rad)], axis=-1)
        d[np.abs(d) < _TINY] = _TINY
        inv = 1.0 / d  # (R, 2)
        self.n_rays = int(angles_rad.shape[0])
        self.n_walls = int(rects.shape[0])
        # Shapes broadcast as (origins, rays, walls).
        self._x0 = rects[None, None, :, 0].copy()
        self._x1 = rects[None, None, :, 2].copy()
        self._y0 = rects[None, None, :, 1].copy()
        self._y1 = rects[None, None, :, 3].copy()
        self._ix = inv[None, :, 0:1].copy()
        self._iy = inv[None, :, 1:2].copy()
        shape = (n_origins, self.n_rays, self.n_walls)
        self._a = np.empty(shape)
        self._b = np.empty(shape)
        self._near = np.empty(shape)
        self._far = np.empty(shape)
        self._tmp = np.empty(shape)
        self._mask = np.empty(shape, dtype=bool)
        self._out = np.empty((n_origins, self.n_rays))
        self.n_origins = n_origins

    def cast(self, ox: np.ndarray, oy: np.ndarray) -> np.ndarray:
        """Distance (m) to the nearest wall along every ray from every origin.

        Args:
            ox, oy: ``float64[n_origins, 1, 1]`` origin coordinates (m).

        Returns:
            ``float64[n_origins, R]`` distances (m). The buffer is reused; copy it to keep it.
        """
        a, b, near, far, tmp, mask = self._a, self._b, self._near, self._far, self._tmp, self._mask
        # x slabs
        np.subtract(self._x0, ox, out=tmp)
        np.multiply(tmp, self._ix, out=a)
        np.subtract(self._x1, ox, out=tmp)
        np.multiply(tmp, self._ix, out=b)
        np.minimum(a, b, out=near)
        np.maximum(a, b, out=far)
        # y slabs
        np.subtract(self._y0, oy, out=tmp)
        np.multiply(tmp, self._iy, out=a)
        np.subtract(self._y1, oy, out=tmp)
        np.multiply(tmp, self._iy, out=b)
        np.minimum(a, b, out=tmp)
        np.maximum(near, tmp, out=near)
        np.maximum(a, b, out=tmp)
        np.minimum(far, tmp, out=far)
        # hit iff near <= far and far > 0; origins are outside walls so near > 0 on a hit
        np.greater(near, far, out=mask)
        np.logical_or(mask, far <= 0.0, out=mask)
        near[mask] = np.inf
        return np.min(near, axis=-1, out=self._out)


def wrap_angle(a: float) -> float:
    """Wrap an angle (rad) to (-pi, pi]."""
    a = math.fmod(a + math.pi, 2.0 * math.pi)
    if a <= 0.0:
        a += 2.0 * math.pi
    return a - math.pi
