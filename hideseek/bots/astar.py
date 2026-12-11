"""Grid search on the inflated occupancy grid (AGENTS.md §4): A*, Dijkstra fields, path following.

Cells are flat indices ``k = i * n + j`` (row i = y, column j = x). Moves are 8-connected without
corner cutting; costs are in metres.
"""

from __future__ import annotations

import heapq
import math
from functools import lru_cache
from typing import Optional

import numpy as np

from hideseek.env import constants as C
from hideseek.env.presets import OccupancyGrid, occupancy_grid

_SQRT2 = math.sqrt(2.0)


class GridGraph:
    """Precomputed neighbour lists for one occupancy grid."""

    def __init__(self, grid: OccupancyGrid) -> None:
        self.grid = grid
        n = grid.n
        self.n = n
        free = ~grid.occupied
        self.free_flat = free.reshape(-1).copy()
        self.free_cells = np.flatnonzero(self.free_flat)
        c = grid.cell
        nbrs: list[list[tuple[int, float]]] = [[] for _ in range(n * n)]
        for i in range(n):
            for j in range(n):
                if not free[i, j]:
                    continue
                k = i * n + j
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        a, b = i + di, j + dj
                        if not (0 <= a < n and 0 <= b < n) or not free[a, b]:
                            continue
                        if di != 0 and dj != 0 and not (free[i, b] and free[a, j]):
                            continue  # no corner cutting
                        nbrs[k].append((a * n + b, c * (_SQRT2 if di and dj else 1.0)))
        self.nbrs = nbrs
        centres = grid.origin + (np.arange(n) + 0.5) * c
        self.cx = np.tile(centres, n)  # x of flat cell k
        self.cy = np.repeat(centres, n)  # y of flat cell k

    # ---------------------------------------------------------------- conversions
    def cell_of(self, x: float, y: float) -> int:
        """Flat index of the cell containing (x, y) m, snapped to the nearest free cell."""
        i, j = self.grid.world_to_cell(x, y)
        k = i * self.n + j
        if self.free_flat[k]:
            return k
        d2 = (self.cx[self.free_cells] - x) ** 2 + (self.cy[self.free_cells] - y) ** 2
        return int(self.free_cells[int(np.argmin(d2))])

    def centre(self, k: int) -> tuple[float, float]:
        """Centre (m) of flat cell k."""
        return (float(self.cx[k]), float(self.cy[k]))

    # ---------------------------------------------------------------- search
    def astar(self, start: int, goal: int) -> Optional[list[int]]:
        """Shortest 8-connected path from ``start`` to ``goal`` (flat indices), or None."""
        if start == goal:
            return [start]
        cx, cy = self.cx, self.cy
        gx, gy = float(cx[goal]), float(cy[goal])

        def h(k: int) -> float:  # octile distance, admissible
            dx = abs(float(cx[k]) - gx)
            dy = abs(float(cy[k]) - gy)
            return max(dx, dy) + (_SQRT2 - 1.0) * min(dx, dy)

        g = {start: 0.0}
        parent = {start: -1}
        heap = [(h(start), start)]
        closed: set[int] = set()
        nbrs = self.nbrs
        while heap:
            _, k = heapq.heappop(heap)
            if k == goal:
                path = [k]
                while parent[k] != -1:
                    k = parent[k]
                    path.append(k)
                return path[::-1]
            if k in closed:
                continue
            closed.add(k)
            gk = g[k]
            for m, w in nbrs[k]:
                ng = gk + w
                if ng < g.get(m, math.inf):
                    g[m] = ng
                    parent[m] = k
                    heapq.heappush(heap, (ng + h(m), m))
        return None

    def dijkstra(self, start: int, max_dist: float = math.inf) -> tuple[np.ndarray, np.ndarray]:
        """Single-source path lengths (m) and parents from ``start``; unreachable cells are inf / -1."""
        dist = np.full(self.n * self.n, np.inf)
        parent = np.full(self.n * self.n, -1, dtype=np.int64)
        d = [math.inf] * (self.n * self.n)
        d[start] = 0.0
        heap = [(0.0, start)]
        nbrs = self.nbrs
        par = {}
        while heap:
            dk, k = heapq.heappop(heap)
            if dk > d[k] or dk > max_dist:
                continue
            for m, w in nbrs[k]:
                nd = dk + w
                if nd < d[m]:
                    d[m] = nd
                    par[m] = k
                    heapq.heappush(heap, (nd, m))
        dist[:] = d
        if par:
            keys = np.fromiter(par.keys(), dtype=np.int64)
            parent[keys] = np.fromiter(par.values(), dtype=np.int64)
        return dist, parent

    @staticmethod
    def path_from_parents(parent: np.ndarray, goal: int) -> list[int]:
        """Reconstruct the path ending at ``goal`` from a Dijkstra parent array."""
        path = [int(goal)]
        while parent[path[-1]] != -1:
            path.append(int(parent[path[-1]]))
        return path[::-1]


@lru_cache(maxsize=None)
def get_graph(preset_name: str) -> GridGraph:
    """Cached GridGraph for a preset's default (0.25 m, 0.5 m inflation) occupancy grid."""
    return GridGraph(occupancy_grid(preset_name))


def heading_to_action(dx: float, dy: float) -> int:
    """Compass action (0..7) closest to direction (dx, dy); STAY if the vector is ~zero."""
    if dx * dx + dy * dy < 1e-12:
        return C.ACTION_STAY
    return int(round(math.atan2(dy, dx) / (math.pi / 4.0))) % 8


def follow_path(x: float, y: float, graph: GridGraph, path: list[int], lookahead_cells: int = 3) -> tuple[int, list[int]]:
    """Pick the compass action that follows ``path`` from (x, y) m.

    Drops waypoints that are already reached (within half a cell), then steers toward the
    waypoint ``lookahead_cells`` ahead.

    Returns:
        ``(action, remaining_path)``.
    """
    reach = graph.grid.cell * 0.75
    while path and math.hypot(graph.cx[path[0]] - x, graph.cy[path[0]] - y) < reach:
        path = path[1:]
    if not path:
        return C.ACTION_STAY, path
    tx, ty = graph.centre(path[min(lookahead_cells, len(path)) - 1])
    return heading_to_action(tx - x, ty - y), path
