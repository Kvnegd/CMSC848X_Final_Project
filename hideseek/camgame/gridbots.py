"""Scripted camera-game controllers for any layout (the hallway map H uses these).

Same behaviour as the browser opponent in ``web/arena/index.html``, which was ported from these rules:

* Seeker: keeps a visit map of the 0.5 m cells it has seen through its own camera (field of view and line
  of sight). Opponent in view: chase it (straight within 2 m when the path is clear, else along the grid
  path) and face it. Lost: go to the last sighting; there, turn in place to inspect (5 turns). Otherwise
  search: head for a cell not seen for long, nearby, with some randomness. While frozen: face the last
  sighting or scan.
* Hider: after seeing the Seeker in the last 2 s, or while the Seeker is frozen after a tag, flee: pick a
  reachable cell (<= 8 m path) far from the Seeker's last-seen position and preferably out of its line of
  sight, re-planning every 2 steps, while facing the Seeker's last-seen position. Otherwise hide: walk to a
  cell with high static cover (share of the map with no line of sight to it) and scan from there.

Bots perceive only their own :class:`~hideseek.camgame.bots.CamView` (their camera's in-view label and the
opponent's position while in view, their own pose, the public clock). Levels set the random-action rate
and a duty cycle that turns some moves into stops.
"""

from __future__ import annotations

import heapq
import math
from functools import lru_cache
from typing import Optional

import numpy as np

from hideseek.bots.common import segments_blocked
from hideseek.camgame import constants as C
from hideseek.camgame.core import encode_action
from hideseek.camgame.layouts import Layout, get_layout

CELL = 0.5  # m, planning grid
SEARCH_AGE_M_PER_S = 1.15  # search score: metres of detour worth one second since a cell was last seen (fixed bot
#                            tuning, independent of the game speed; the browser bot uses the same value)
LEVELS = {"easy": (0.15, 0.90), "medium": (0.07, 0.97), "hard": (0.02, 1.00)}  # (random-action rate, duty cycle)


class GridMap:
    """8-connected planning grid of a layout: free cells (clearance >= 0.55 m), Dijkstra, static cover."""

    def __init__(self, layout: Layout) -> None:
        self.layout = layout
        self.n = n = int(round(layout.size / CELL))
        c = -layout.half + (np.arange(n) + 0.5) * CELL
        xs, ys = np.meshgrid(c, c)
        self.cx, self.cy = xs.ravel(), ys.ravel()
        a = layout.walls_array
        dx = np.maximum(np.maximum(a[None, :, 0] - self.cx[:, None], 0.0), self.cx[:, None] - a[None, :, 2])
        dy = np.maximum(np.maximum(a[None, :, 1] - self.cy[:, None], 0.0), self.cy[:, None] - a[None, :, 3])
        self.free = np.hypot(dx, dy).min(axis=1) >= C.AGENT_RADIUS + 0.05
        self.interior = layout.interior
        r = C.AGENT_RADIUS
        self.inflated = tuple((x0 - r, y0 - r, x1 + r, y1 + r) for x0, y0, x1, y1 in layout.interior)
        self.nbr: list[list[tuple[int, float]]] = []
        for k in range(n * n):
            i, j = k % n, k // n
            out = []
            if self.free[k]:
                for dj in (-1, 0, 1):
                    for di in (-1, 0, 1):
                        if not di and not dj:
                            continue
                        a2, b2 = i + di, j + dj
                        if not (0 <= a2 < n and 0 <= b2 < n) or not self.free[b2 * n + a2]:
                            continue
                        if di and dj and (not self.free[j * n + a2] or not self.free[b2 * n + i]):
                            continue
                        out.append((b2 * n + a2, (math.sqrt(2.0) if di and dj else 1.0) * CELL))
            self.nbr.append(out)
        fidx = np.flatnonzero(self.free)
        cover = np.zeros(n * n)
        lattice = fidx[(self.cx[fidx] % 1.0 < CELL) & (self.cy[fidx] % 1.0 < CELL)]  # ~1 m lattice
        # Static cover only on the lattice (candidate hiding spots): share of lattice probes with no line of sight.
        for k in lattice:
            cover[k] = float(segments_blocked(self.cx[k], self.cy[k], self.cx[lattice], self.cy[lattice], self.interior).mean())
        self.cover = cover

    def cell_of(self, x: float, y: float) -> int:
        h, n = self.layout.half, self.n
        i = min(n - 1, max(0, int((x + h) // CELL)))
        j = min(n - 1, max(0, int((y + h) // CELL)))
        k = j * n + i
        if self.free[k]:
            return k
        fidx = np.flatnonzero(self.free)
        return int(fidx[np.argmin((self.cx[fidx] - x) ** 2 + (self.cy[fidx] - y) ** 2)])

    def dijkstra(self, start: int, max_dist: float = math.inf) -> tuple[np.ndarray, np.ndarray]:
        dist = np.full(self.n * self.n, np.inf)
        par = np.full(self.n * self.n, -1, dtype=np.int64)
        dist[start] = 0.0
        heap = [(0.0, start)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u] or d > max_dist:
                continue
            for v, w in self.nbr[u]:
                if d + w < dist[v]:
                    dist[v] = d + w
                    par[v] = u
                    heapq.heappush(heap, (d + w, v))
        return dist, par

    def tree(self, goal: int) -> np.ndarray:
        """Shortest-path tree rooted at ``goal``: ``par[c]`` is the next cell from ``c`` toward ``goal`` (cached)."""
        cache = self.__dict__.setdefault("_trees", {})
        if goal in cache:
            cache[goal] = cache.pop(goal)
            return cache[goal]
        _, par = self.dijkstra(goal)
        cache[goal] = par
        while len(cache) > 256:
            cache.pop(next(iter(cache)))
        return par

    def steer(self, x: float, y: float, here: int, goal: int) -> tuple[float, float]:
        """Farthest point within 6 cells along the shortest path to ``goal`` reachable in a straight clear line."""
        par = self.tree(goal)
        path, c = [here], here
        while c != goal and c >= 0 and len(path) < 8:
            c = int(par[c])
            if c >= 0:
                path.append(c)
        pick = path[min(1, len(path) - 1)]
        for k in range(min(len(path) - 1, 6), 0, -1):
            q = path[k]
            if not segments_blocked(x, y, np.array([self.cx[q]]), np.array([self.cy[q]]), self.inflated)[0]:
                pick = q
                break
        return float(self.cx[pick]), float(self.cy[pick])


@lru_cache(maxsize=None)
def grid_map(layout: str) -> GridMap:
    return GridMap(get_layout(layout))


def _wrap(a: float) -> float:
    a = math.fmod(a + math.pi, 2 * math.pi)
    if a <= 0:
        a += 2 * math.pi
    return a - math.pi


def _yaw_toward(th: float, ang: float) -> int:
    d = _wrap(ang - th)
    return 1 if abs(d) <= C.YAW_STEP / 2 + 1e-9 else (2 if d > 0 else 0)


def _move_to(x: float, y: float, th: float, yaw: int, tx: float, ty: float) -> int:
    if math.hypot(tx - x, ty - y) < 0.12:
        return 0
    ego = _wrap(math.atan2(ty - y, tx - x) - (th + (yaw - 1) * C.YAW_STEP))
    return int(round(ego / (math.pi / 4))) % 8 + 1


class GridBot:
    """A scripted controller for any layout (see module docstring)."""

    def __init__(self, role: int, difficulty: str = "medium", layout: str = C.LAYOUT) -> None:
        self.role, self.difficulty, self.layout = role, difficulty, layout
        self.eps, self.duty = LEVELS[difficulty]
        self.map = grid_map(layout)  # replaced by the round's map at the first act() (CamView.layout)
        self._rng = np.random.default_rng()

    @property
    def name(self) -> str:
        return f"scripted_{self.difficulty}_{C.ROLE_NAMES[self.role]}"

    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self.t = 0
        self.last: Optional[tuple[float, float]] = None
        self.last_t = -10**9
        self.scan = 0
        self.scan_dir = int(rng.integers(2)) * 2
        self.goal: Optional[tuple[float, float, int]] = None
        self.replan = 0
        self.visit = np.full(self.map.n * self.map.n, -1e9)

    def _perceived(self, view) -> Optional[tuple[float, float]]:
        return view.opp

    def act(self, view) -> int:
        if view.layout != self.map.layout.name:
            self.map = grid_map(view.layout)
            self.visit = np.full(self.map.n * self.map.n, -1e9)
            self.goal = None
        x, y, th = view.pose
        t = self.t
        self.t += 1
        opp = self._perceived(view)
        frozen = view.freeze_left > 0
        if opp is not None:
            self.last, self.last_t, self.scan = opp, t, 0
        here = self.map.cell_of(x, y)
        a = self._seeker(x, y, th, opp, frozen, here, t) if self.role == C.SEEKER else self._hider(x, y, th, frozen, here, t)
        if self._rng.random() < self.eps:
            return int(self._rng.integers(C.NUM_ACTIONS))
        if a // C.N_YAW != 0 and self._rng.random() > self.duty:
            a = a % C.N_YAW
        return int(a)

    def _seeker(self, x, y, th, opp, frozen, here, t) -> int:
        m = self.map
        half = math.radians(C.HFOV_DEG[C.SEEKER]) / 2
        idx = np.flatnonzero(m.free)
        ang = np.abs(np.angle(np.exp(1j * (np.arctan2(m.cy[idx] - y, m.cx[idx] - x) - th))))
        cand = idx[ang <= half]
        if cand.size:
            vis = ~segments_blocked(x, y, m.cx[cand], m.cy[cand], m.interior)
            self.visit[cand[vis]] = t
        if frozen:
            return encode_action(0, _yaw_toward(th, math.atan2(self.last[1] - y, self.last[0] - x)) if self.last else self.scan_dir)
        yaw = None
        if opp is not None:
            target = opp
            yaw = _yaw_toward(th, math.atan2(opp[1] - y, opp[0] - x))
        elif self.scan > 0:
            self.scan -= 1
            return encode_action(0, self.scan_dir)
        elif self.last is not None:
            if math.hypot(self.last[0] - x, self.last[1] - y) <= 0.6:
                self.last, self.scan = None, 4
                return encode_action(0, self.scan_dir)
            target = self.last
        else:
            if self.goal is None or self.replan <= 0 or math.hypot(self.goal[0] - x, self.goal[1] - y) < 0.6:
                age = np.minimum(t - self.visit[idx], 400) * C.DT * SEARCH_AGE_M_PER_S
                score = age - np.hypot(m.cx[idx] - x, m.cy[idx] - y) + self._rng.random(idx.size) * 1.5
                k = int(idx[np.argmax(score)])
                self.goal, self.replan = (float(m.cx[k]), float(m.cy[k]), k), 15
            self.replan -= 1
            target = self.goal[:2]
        if math.hypot(target[0] - x, target[1] - y) < 2.0 and not segments_blocked(
                x, y, np.array([target[0]]), np.array([target[1]]), m.inflated)[0]:
            sx, sy = target
        else:
            sx, sy = m.steer(x, y, here, m.cell_of(*target))
        if yaw is None:
            yaw = _yaw_toward(th, math.atan2(sy - y, sx - x))
        return encode_action(_move_to(x, y, th, yaw, sx, sy), yaw)

    def _hider(self, x, y, th, frozen, here, t) -> int:
        m = self.map
        threat = self.last is not None and (t - self.last_t) <= 10
        if threat or frozen:
            s = self.last if self.last is not None else (x, y)
            if self.goal is None or self.replan <= 0:
                dist, _ = m.dijkstra(here, 8.0)
                reach = np.flatnonzero(np.isfinite(dist))
                hidden = segments_blocked(s[0], s[1], m.cx[reach], m.cy[reach], m.interior).astype(float)
                score = np.hypot(m.cx[reach] - s[0], m.cy[reach] - s[1]) - 0.35 * dist[reach] + 4 * hidden \
                    + self._rng.random(reach.size) * 0.8
                k = int(reach[np.argmax(score)])
                self.goal, self.replan = (float(m.cx[k]), float(m.cy[k]), k), 2
            self.replan -= 1
            sx, sy = m.steer(x, y, here, self.goal[2])
            yaw = _yaw_toward(th, math.atan2(s[1] - y, s[0] - x)) if self.last is not None else _yaw_toward(th, math.atan2(sy - y, sx - x))
            return encode_action(_move_to(x, y, th, yaw, sx, sy), yaw)
        if self.goal is None or self.replan <= 0:
            dist, _ = m.dijkstra(here, 10.0)
            reach = np.flatnonzero(np.isfinite(dist))
            score = 6 * m.cover[reach] - 0.25 * dist[reach] + self._rng.random(reach.size) * 0.5
            k = int(reach[np.argmax(score)])
            self.goal, self.replan = (float(m.cx[k]), float(m.cy[k]), k), 25
        self.replan -= 1
        if math.hypot(self.goal[0] - x, self.goal[1] - y) < 0.4:
            return encode_action(0, self.scan_dir if t % 3 == 0 else 1)
        sx, sy = m.steer(x, y, here, self.goal[2])
        yaw = _yaw_toward(th, math.atan2(sy - y, sx - x))
        return encode_action(_move_to(x, y, th, yaw, sx, sy), yaw)


class GridCameraBot(GridBot):
    """Camera-only reference on any layout: the opponent's position comes from colour detection in the bot's
    own image (:mod:`hideseek.camgame.detect`), never from the simulator's label."""

    @property
    def name(self) -> str:
        return f"lastseen_cam_{C.ROLE_NAMES[self.role]}"

    def _perceived(self, view):
        from hideseek.camgame.detect import detect_opponent

        if view.image is None:
            raise ValueError("GridCameraBot needs rendered images")
        return detect_opponent(view.image, self.role, view.pose)
