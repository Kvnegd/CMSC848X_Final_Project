"""HiderBot: prep scan + robust line-of-sight cover + A* (AGENTS.md §4). Uses only its BotView.

Version 2 (2026-11-26): the version 1 bot often stayed near its spawn and stayed visible after the
Seeker found it. That gave the OpponentHead little occluded supervision after first contact.
Changes:
  * Prep scan: while the Seeker is frozen and blind (prep), the Hider sweeps its cone through
    all 8 headings (a small octagon) until it spots the Seeker. Once spotted, the Seeker's position
    is exactly known for the rest of prep.
  * Robust cover: candidate cells are scored by the fraction of "probe points" around the
    Seeker (its position plus nearby free points) that have no line of sight to the cell. They
    are also scored by the Seeker's A* path distance (not Euclidean), and penalized when the
    Seeker could get there first.
  * Exposure trigger: whenever the Hider sees the Seeker and its own cell is in the Seeker's
    line of sight, it re-plans for cover at once.
Version 3 (2026-12-04, with the env-v2 tag-1 escape window, kept at env-v3, docs/PRELAUNCH_PLAN.md change 2):
  * Post-tag escape: for the burst window after tag 1 (max(HIDER_BURST_STEPS, TAG_COOLDOWN_STEPS)
    steps from the first observation that shows it injured; both lengths are public rules), the
    Hider runs to maximise the Seeker's A* path distance (horizon
    ESCAPE_HORIZON) instead of trading distance for cover. Version 2 weighted its own path
    length above the Seeker's, so right after tag 1 it barely moved and was re-tagged as soon as
    the cooldown ended (median tag gap 10-11 steps with an 8-step cooldown).
Everything uses only the BotView: the bot's own observation (opp_rel when visible), own pose,
the static map and its RNG.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from hideseek.bots.astar import GridGraph, follow_path, get_graph
from hideseek.bots.common import (
    EpisodeParams,
    apply_noise,
    cover_candidates,
    sample_params,
    segments_blocked,
    softmax_choice,
)
from hideseek.bots.view import BotView
from hideseek.env import constants as C

FLEE_RADIUS: float = 4.0  # m, Seeker visible this close -> short-horizon escape
FLEE_HORIZON: float = 6.0  # m, escape targets lie within this path length of the Hider
PATH_WEIGHT: float = 0.6  # per metre of own path length
SEEKER_PATH_WEIGHT: float = 0.5  # per metre of the Seeker's path length to the cell
HIDDEN_WEIGHT: float = 16.0  # m-equivalent weight of the robust hidden fraction (0..1)
RACE_PENALTY: float = 6.0  # m-equivalent penalty when the Seeker can reach the cell first
UNKNOWN_COVER_WEIGHT: float = 8.0  # weight of the static cover score while the Seeker is unknown
PROBE_RADIUS: float = 1.5  # m, ring of extra probe points around the Seeker
N_PROBES: int = 6  # extra probe points (plus the Seeker's own position)
MOVED: float = 1.5  # m, the Seeker moved this far since the last plan -> new goal
ESCAPE_HORIZON: float = 8.0  # m, post-tag escape targets lie within this path length of the Hider
ESCAPE_SEEKER_WEIGHT: float = 1.0  # per metre of the Seeker's path length to the cell (escape)
ESCAPE_PATH_WEIGHT: float = 0.2  # per metre of own path length (escape)
ESCAPE_HIDDEN_WEIGHT: float = 4.0  # m-equivalent weight of the robust hidden fraction (escape)
ESCAPE_MARGIN: float = 0.5  # m, an escape cell must be this much farther from the Seeker than from us
ESCAPE_TOWARD_PENALTY: float = 30.0  # m-equivalent penalty for cells whose route runs toward the Seeker


class HiderBot:
    """Scripted Hider (see the module docstring for the behaviour)."""

    def __init__(self, difficulty: str = "medium") -> None:
        self.difficulty = difficulty
        self._rng = np.random.default_rng()
        self.params: Optional[EpisodeParams] = None

    def reset(self, rng: np.random.Generator) -> None:
        """Start a new episode with freshly sampled randomization."""
        self._rng = rng
        self.params = sample_params(self.difficulty, rng)
        self._seeker: Optional[tuple[float, float]] = None
        self._planned_vs: Optional[tuple[float, float]] = None  # Seeker position used by the last goal
        self._path: list[int] = []
        self._goal: Optional[int] = None
        self._countdown = 0
        self._fleeing = False
        self._escaping = False
        self._was_injured = False
        self._escape_left = 0  # steps of the post-tag burst window left
        self._need_goal = True
        self._scan_left = 8  # prep sweep steps remaining
        self._scan_dir = int(rng.integers(2)) * 2 - 1  # sweep clockwise or counter-clockwise

    # ------------------------------------------------------------------ policy
    def act(self, view: BotView) -> int:
        """Return the next action for the Hider."""
        assert self.params is not None, "call reset() first"
        x, y, th = view.pose
        g = get_graph(view.preset.name)
        in_prep = view.obs["prep_timer"][0] > 0.0
        opp = view.opp_position_if_visible()
        if opp is not None:
            self._seeker = opp
            self._scan_left = 0
            ref = self._planned_vs
            if ref is None or math.hypot(opp[0] - ref[0], opp[1] - ref[1]) > MOVED:
                self._need_goal = True
            # Exposure: the Seeker is visible and has line of sight to us -> re-hide now.
            if not in_prep and not segments_blocked(opp[0], opp[1], np.array([x]), np.array([y]), view.preset.interior)[0]:
                self._need_goal = True

        # Prep scan: sweep the cone over all headings until the Seeker is found.
        if in_prep and self._seeker is None and self._scan_left > 0:
            self._scan_left -= 1
            k = int(round(th / (math.pi / 4.0))) % 8
            return int((k + self._scan_dir) % 8)

        flee = opp is not None and not in_prep and math.hypot(opp[0] - x, opp[1] - y) < FLEE_RADIUS
        if flee != self._fleeing:
            self._need_goal = True
        self._fleeing = flee
        # Post-tag escape (v3): the burst window starts at the first observation that shows us injured.
        # It lasts the longer of the burst and the cooldown, so the escape does not stop while the
        # burst is still running (the cooldown can be the shorter of the two).
        injured = view.obs["is_injured"][0] > 0.5
        if injured and not self._was_injured:
            self._escape_left = max(C.HIDER_BURST_STEPS, C.TAG_COOLDOWN_STEPS)
        self._was_injured = injured
        escape = not in_prep and self._seeker is not None and self._escape_left > 0
        self._escape_left = max(0, self._escape_left - 1)
        if escape != self._escaping:
            self._need_goal = True
        self._escaping = escape

        if self._need_goal or self._goal is None:
            self._countdown = 0
        if self._countdown <= 0:
            self._plan(view, g, flee or escape, in_prep, escape)
            self._countdown = self.params.replan
        self._countdown -= 1
        action, self._path = follow_path(x, y, g, self._path)
        return apply_noise(action, self.params, self._rng)

    # ------------------------------------------------------------------ planning
    def _probe_points(self, view: BotView) -> np.ndarray:
        """The Seeker's position plus free points on a ring around it (m)."""
        assert self._seeker is not None
        sx, sy = self._seeker
        pts = [(sx, sy)]
        for k in range(N_PROBES):
            a = 2 * math.pi * k / N_PROBES
            px, py = sx + PROBE_RADIUS * math.cos(a), sy + PROBE_RADIUS * math.sin(a)
            if abs(px) < C.ARENA_HALF - C.AGENT_RADIUS and abs(py) < C.ARENA_HALF - C.AGENT_RADIUS \
                    and view.preset.clearance(px, py) >= C.AGENT_RADIUS \
                    and not segments_blocked(sx, sy, np.array([px]), np.array([py]), view.preset.interior)[0]:
                pts.append((px, py))
        return np.asarray(pts)

    def _plan(self, view: BotView, g: GridGraph, flee: bool, in_prep: bool, escape: bool = False) -> None:
        x, y, _ = view.pose
        start = g.cell_of(x, y)
        if not self._need_goal and self._goal is not None:
            path = g.astar(start, self._goal)  # same goal, refreshed route
            if path is not None:
                self._path = path
                return
        self._need_goal = False
        horizon = ESCAPE_HORIZON if escape else (FLEE_HORIZON if flee else math.inf)
        d_self, parent = g.dijkstra(start, max_dist=horizon)
        if self._seeker is None:
            pts, cover = cover_candidates(view.preset.name)
            cells = np.array([g.cell_of(px, py) for px, py in pts])
            ok = np.isfinite(d_self[cells])
            cells, cover = cells[ok], cover[ok]
            score = UNKNOWN_COVER_WEIGHT * cover - PATH_WEIGHT * d_self[cells]
        else:
            if flee:
                cells = np.flatnonzero(np.isfinite(d_self))
                cx, cy = g.cx[cells], g.cy[cells]
            else:
                pts, _ = cover_candidates(view.preset.name)
                cells = np.array([g.cell_of(px, py) for px, py in pts])
                ok = np.isfinite(d_self[cells])
                cells, cx, cy = cells[ok], pts[ok, 0], pts[ok, 1]
            d_seek, _ = g.dijkstra(g.cell_of(*self._seeker))
            probes = self._probe_points(view)
            hidden = np.zeros(cells.size)
            for px, py in probes:
                hidden += segments_blocked(px, py, cx, cy, view.preset.interior)
            hidden /= len(probes)
            ds = np.where(np.isfinite(d_seek[cells]), d_seek[cells], 0.0)
            head_start = (C.PREP_STEPS * C.DT * view.obs["prep_timer"][0]) if in_prep else 0.0  # s the Seeker stays frozen
            t_self = d_self[cells] / C.HIDER_SPEED
            t_seek = ds / C.SEEKER_SPEED + head_start
            if escape:
                # Routes past the Seeker (it is nearer the cell than we are) waste the burst: penalise them.
                toward = ds - d_self[cells] < ESCAPE_MARGIN
                score = (ESCAPE_HIDDEN_WEIGHT * hidden + ESCAPE_SEEKER_WEIGHT * ds - ESCAPE_PATH_WEIGHT * d_self[cells]
                         - ESCAPE_TOWARD_PENALTY * toward)
            else:
                score = (HIDDEN_WEIGHT * hidden + SEEKER_PATH_WEIGHT * ds - PATH_WEIGHT * d_self[cells]
                         - RACE_PENALTY * (t_self > t_seek))
            self._planned_vs = self._seeker
        if cells.size == 0:
            self._path = []
            return
        goal = int(cells[softmax_choice(score, self.params.temperature, self._rng)])
        self._goal = goal
        self._path = g.path_from_parents(parent, goal)
