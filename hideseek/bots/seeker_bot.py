"""SeekerBot: frontier search + intercept (AGENTS.md §4). Uses only its BotView."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from hideseek.bots.astar import follow_path, get_graph, heading_to_action
from hideseek.bots.common import EpisodeParams, apply_noise, sample_params, segments_blocked, softmax_choice
from hideseek.bots.view import BotView
from hideseek.env import constants as C
from hideseek.env.perception import COS_HALF_CONE

VISIT_CELL: float = 0.5  # m, visit-map resolution
_REACHED: float = 0.6  # m, a last-seen point counts as checked within this distance
_DIRECT_CHASE: float = 2.0  # m, chase straight (no A*) when the Hider is this close and visible


class SeekerBot:
    """Scripted Seeker.

    * Keeps a 0.5 m visit map of the cells it has seen through its own cone and ring (both need
      line of sight when ``RING_REQUIRES_LOS``, the default).
    * Hider visible: intercepts toward ``last_seen + v_est * lookahead`` along an A* path.
    * Hider lost: goes to the last-seen position, then to the nearest never-seen (frontier) cell,
      or the least-recently-seen cell when everything has been seen.
    """

    def __init__(self, difficulty: str = "medium") -> None:
        self.difficulty = difficulty
        self._rng = np.random.default_rng()
        self.params: Optional[EpisodeParams] = None
        self._preset_name: Optional[str] = None

    # ------------------------------------------------------------------ episode
    def reset(self, rng: np.random.Generator) -> None:
        """Start a new episode with freshly sampled randomization."""
        self._rng = rng
        self.params = sample_params(self.difficulty, rng)
        self._preset_name = None
        self._t = 0
        self._last_seen: Optional[np.ndarray] = None
        self._last_seen_t = -1
        self._v_est = np.zeros(2)
        self._path: list[int] = []
        self._target: Optional[tuple[float, float]] = None
        self._countdown = 0

    def _setup_map(self, view: BotView) -> None:
        n = int(round(C.ARENA_SIZE / VISIT_CELL))
        c = -C.ARENA_HALF + (np.arange(n) + 0.5) * VISIT_CELL
        xs, ys = np.meshgrid(c, c)
        valid = np.array([view.preset.clearance(x, y) > 0.0 for x, y in zip(xs.ravel(), ys.ravel())])
        self._vx = xs.ravel()[valid]
        self._vy = ys.ravel()[valid]
        self._seen_t = np.full(self._vx.shape, -np.inf)
        self._preset_name = view.preset.name

    # ------------------------------------------------------------------ policy
    def act(self, view: BotView) -> int:
        """Return the next action for the Seeker."""
        assert self.params is not None, "call reset() first"
        if self._preset_name != view.preset.name:
            self._setup_map(view)
        x, y, th = view.pose
        self._update_visit_map(view)
        t = self._t
        self._t += 1
        if view.obs["prep_timer"][0] > 0.0:
            return C.ACTION_STAY  # frozen during prep anyway

        opp = view.opp_position_if_visible()
        if opp is not None:
            p = np.array(opp)
            if self._last_seen is not None and self._last_seen_t == t - 1:
                v = (p - self._last_seen) / C.DT
                self._v_est = 0.5 * self._v_est + 0.5 * v
            else:
                self._v_est = np.zeros(2)
            self._last_seen = p
            self._last_seen_t = t
            aim = p + self._v_est * self.params.lookahead_s
            if math.hypot(p[0] - x, p[1] - y) < _DIRECT_CHASE:
                return apply_noise(heading_to_action(aim[0] - x, aim[1] - y), self.params, self._rng)
            target = (float(aim[0]), float(aim[1]))
        elif self._last_seen is not None and math.hypot(self._last_seen[0] - x, self._last_seen[1] - y) > _REACHED:
            target = (float(self._last_seen[0]), float(self._last_seen[1]))
        else:
            self._last_seen = None
            target = self._explore_target(x, y)
        return apply_noise(self._navigate(view, target), self.params, self._rng)

    # ------------------------------------------------------------------ helpers
    def _update_visit_map(self, view: BotView) -> None:
        x, y, th = view.pose
        dx = self._vx - x
        dy = self._vy - y
        d = np.hypot(dx, dy)
        cone = (dx * math.cos(th) + dy * math.sin(th)) >= COS_HALF_CONE[C.SEEKER] * d
        ring = d <= C.SEEKER_RING_RADIUS
        if C.RING_REQUIRES_LOS:
            # The ring needs line of sight like the cone (AGENTS.md §3.4): one LOS test covers both.
            idx = np.flatnonzero(cone | ring)
            seen = np.zeros(d.shape, dtype=bool)
        else:
            idx = np.flatnonzero(cone & ~ring)
            seen = ring
        if idx.size:
            blocked = segments_blocked(x, y, self._vx[idx], self._vy[idx], view.preset.interior)
            seen[idx[~blocked]] = True
        self._seen_t[seen] = self._t

    def _explore_target(self, x: float, y: float) -> tuple[float, float]:
        """Nearest never-seen cell, else least-recently-seen; softmax over a distance score."""
        if self._target is not None and self._countdown > 0 and self._path:
            return self._target
        d = np.hypot(self._vx - x, self._vy - y)
        never = np.isinf(self._seen_t)
        if never.any():
            idx = np.flatnonzero(never)
            score = -d[idx]
        else:
            idx = np.arange(d.size)
            age = self._t - self._seen_t
            score = age * C.DT * C.SEEKER_SPEED - d  # metres-equivalent: older and nearer is better
        k = idx[softmax_choice(score, self.params.temperature, self._rng)]
        return (float(self._vx[k]), float(self._vy[k]))

    def _navigate(self, view: BotView, target: tuple[float, float]) -> int:
        x, y, _ = view.pose
        g = get_graph(view.preset.name)
        moved = self._target is None or math.hypot(target[0] - self._target[0], target[1] - self._target[1]) > 1.0
        if self._countdown <= 0 or not self._path or moved:
            path = g.astar(g.cell_of(x, y), g.cell_of(*target))
            self._path = path or []
            self._countdown = self.params.replan
            self._target = target
        self._countdown -= 1
        action, self._path = follow_path(x, y, g, self._path)
        if action == C.ACTION_STAY:
            self._target = None  # arrived: pick a new target next step
            return heading_to_action(target[0] - x, target[1] - y)
        return action
