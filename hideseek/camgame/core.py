"""CamGameCore: the timed 1-v-1 camera hide-and-seek game (docs/CAMGAME.md). Pure NumPy.

Rules (pilot values in ``hideseek/camgame/constants.py``):

* One floor plan per round (``layouts.py``, ``mapgen.py``; drawn from a pool). Agents are cylinders of radius 0.35 m that collide with
  walls (axis-separated resolution, the legacy collision code) and not with each other.
* Each step both roles act at once. An action is an egocentric translation (stay or one of eight
  directions relative to the camera, at the role's full speed) plus a yaw command (turn right, keep,
  turn left, 45 deg). Yaw is applied first and works at zero speed, so both roles can turn in place to
  look behind them. Headings stay on the 45 deg grid.
* A round lasts ``round_steps`` steps; there is no prep phase and no terminal state.
* A *tag* is a fresh physical contact (centre distance <= 0.8 m at any moment of the step, assuming straight
  motion within the step) while the game is *armed*. Each tag
  pays the Seeker +1 and the Hider -1, disarms the game and freezes the Seeker's translation for
  ``freeze_steps`` steps (it may still turn when ``seeker_turn_while_frozen``). The Hider moves
  immediately, at ``hider_burst_speed`` for the first ``hider_burst_steps`` steps after the tag.
  The game re-arms at the end of the first step on which the freeze has expired and the
  bodies are apart (distance > 0.8 m); the next contact after that scores. Positions, the clock, the
  score and the agents' memories persist across tags.

Public observation of each role (the only data a policy may read):
``image`` uint8[64, 64, 3] from its own camera, ``pose`` float32[4] = (x/12, y/12, sin th, cos th)
(approved self-localisation; x and y divided by the canvas half-width), ``map`` uint8[64, 64, 1] (the floor plan), ``clock`` float32[2] = (steps left / round_steps, Seeker freeze left /
freeze_steps). The static floor plan is public and fixed. Hidden labels (opponent position and cell,
in-view and line-of-sight flags, contact state) come only from :meth:`CamGameCore.labels`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from hideseek.camgame import constants as C
from hideseek.camgame.camera import Camera, Opponent, Scene, line_of_sight, make_scene
from hideseek.camgame.grid import label_of, map_image
from hideseek.camgame.layouts import get_layout
from hideseek.env.geometry import resolve_x, resolve_y, wrap_angle

PUBLIC_KEYS: tuple[str, ...] = ("image", "map", "pose", "clock")


@dataclass
class CamGameConfig:
    """Game settings. Defaults are the pilot values from ``constants``."""

    layout: str = C.LAYOUT
    layouts: tuple[str, ...] = ()  # if set, each round draws its map from this pool (seeded by the round seed)
    round_steps: int = C.ROUND_STEPS
    freeze_steps: int = C.FREEZE_STEPS
    seeker_turn_while_frozen: bool = C.SEEKER_TURN_WHILE_FROZEN
    hider_burst_steps: int = C.HIDER_BURST_STEPS  # 0 disables the post-tag speed boost
    hider_burst_speed: float = C.HIDER_BURST_SPEED
    seeker_speed: float = C.SEEKER_SPEED  # m/s
    hider_speed: float = C.HIDER_SPEED  # m/s
    render: bool = True  # False skips the cameras (labels still work); for fast bot-only studies
    image_size: int = C.IMAGE_SIZE


def closest_approach(rel0: tuple[float, float], rel1: tuple[float, float]) -> float:
    """Smallest centre distance (m) during a step in which the relative position moves linearly from ``rel0``
    to ``rel1``. At ~3 m/s the bodies can close 1.2 m in one 0.2 s step, so checking only the end positions
    would let them pass through each other without a tag."""
    ex, ey = rel1[0] - rel0[0], rel1[1] - rel0[1]
    ee = ex * ex + ey * ey
    u = 0.0 if ee < 1e-12 else min(1.0, max(0.0, -(rel0[0] * ex + rel0[1] * ey) / ee))
    return math.hypot(rel0[0] + u * ex, rel0[1] + u * ey)


@dataclass
class CamStep:
    """Output of :meth:`CamGameCore.step`.

    Attributes:
        obs: per role (Seeker, Hider), the public observation dict.
        reward: float32[2] (Seeker, Hider); Hider = -Seeker.
        is_last: the round's clock ran out.
        info: public event flags only: ``tag`` (a tag scored this step), ``t``, ``score``.
    """

    obs: list[dict[str, np.ndarray]]
    reward: np.ndarray
    is_last: bool
    info: dict[str, Any] = field(default_factory=dict)


def decode_action(a: int) -> tuple[int, int]:
    """Split a joint action into (translation 0..8, yaw 0..2)."""
    if not 0 <= int(a) < C.NUM_ACTIONS:
        raise ValueError(f"action must be in [0, {C.NUM_ACTIONS}), got {a}")
    return divmod(int(a), C.N_YAW)


def encode_action(trans: int, yaw: int) -> int:
    """Joint action id of (translation 0..8, yaw 0..2)."""
    return int(trans) * C.N_YAW + int(yaw)


def _snap_heading(th: float) -> float:
    """Snap a heading (rad) to the 45 deg grid, wrapped to (-pi, pi]."""
    k = int(round(th / C.YAW_STEP)) % C.HEADING_GRID
    return wrap_angle(k * C.YAW_STEP)


class CamGameCore:
    """Joint simulator. Role 0 = Seeker, role 1 = Hider."""

    def __init__(self, config: Optional[CamGameConfig] = None) -> None:
        self.config = config or CamGameConfig()
        self._geo: dict[str, tuple] = {}  # layout -> (layout, scene, cameras)
        self._set_layout(self.config.layout)
        self._rng: Optional[np.random.Generator] = None
        self._x = [0.0, 0.0]
        self._y = [0.0, 0.0]
        self._th = [0.0, 0.0]
        self._walk = [0, 0]  # steps walked (drives the walk animation)
        self._moved = [False, False]
        self._t = 0
        self._freeze = 0
        self._burst = 0
        self._armed = True
        self._score = 0
        self._done = True
        self._images = np.zeros((2, self.config.image_size, self.config.image_size, 3), dtype=np.uint8)
        self._in_view = [False, False]
        self._opp_pixels = [0.0, 0.0]

    def _set_layout(self, name: str) -> None:
        if name not in self._geo:
            lay = get_layout(name)
            scene = make_scene(name)
            cams = (Camera(scene, C.SEEKER_HFOV_DEG, size=self.config.image_size),
                    Camera(scene, C.HIDER_HFOV_DEG, size=self.config.image_size))
            self._geo[name] = (lay, scene, cams)
        self.layout_name = name
        self.layout, self.scene, self._cams = self._geo[name]
        self.preset = self.layout  # walls, clearance(): kept under the old name for callers
        self._map = map_image(name, self.config.image_size)

    # ------------------------------------------------------------------ public API
    @property
    def t(self) -> int:
        """Completed steps in the current round."""
        return self._t

    @property
    def done(self) -> bool:
        """True once the round's clock has run out (or before the first reset)."""
        return self._done

    def reset(self, seed: Optional[int] = None, layout: Optional[str] = None) -> list[dict[str, np.ndarray]]:
        """Start a round on ``layout`` (default: drawn from ``config.layouts`` if set, else ``config.layout``).
        The same seed reproduces the same map draw and spawn."""
        if seed is not None or self._rng is None:
            self._rng = np.random.default_rng(seed)
        if layout is None and self.config.layouts:
            layout = self.config.layouts[int(self._rng.integers(len(self.config.layouts)))]
        self._set_layout(layout or self.config.layout)
        self._walk, self._moved = [0, 0], [False, False]
        self._spawn(self._rng)
        self._t = 0
        self._freeze = 0
        self._burst = 0
        self._armed = True
        self._score = 0
        self._done = False
        self._render()
        return self.observe()

    def step(self, seeker_action: int, hider_action: int) -> CamStep:
        """Apply both actions together and advance one ``DT`` step."""
        if self._done:
            raise RuntimeError("round is over; call reset()")
        acts = (decode_action(seeker_action), decode_action(hider_action))
        frozen = self._freeze > 0
        speeds = (self.config.seeker_speed, self.config.hider_burst_speed if self._burst > 0 else self.config.hider_speed)
        if self._burst > 0:
            self._burst -= 1
        walls = self.preset.walls
        rel0 = (self._x[0] - self._x[1], self._y[0] - self._y[1])  # Seeker minus Hider before the move
        for i in (C.SEEKER, C.HIDER):
            trans, yaw = acts[i]
            if i == C.SEEKER and frozen and not self.config.seeker_turn_while_frozen:
                yaw = 1
            self._th[i] = _snap_heading(self._th[i] + (yaw - 1) * C.YAW_STEP)
            self._moved[i] = False
            if trans == 0 or (i == C.SEEKER and frozen):
                continue
            ang = self._th[i] + C.TRANS_ANGLES[trans]
            step = speeds[i] * C.DT
            x0, y0 = self._x[i], self._y[i]
            x = resolve_x(x0 + step * math.cos(ang), y0, x0, C.AGENT_RADIUS, walls)
            y = resolve_y(x, y0 + step * math.sin(ang), y0, C.AGENT_RADIUS, walls)
            if abs(x - x0) + abs(y - y0) > 1e-6:
                self._moved[i] = True
                self._walk[i] += 1
            self._x[i], self._y[i] = x, y
        if self._freeze > 0:
            self._freeze -= 1
        self._t += 1

        d = math.hypot(self._x[0] - self._x[1], self._y[0] - self._y[1])
        d_min = closest_approach(rel0, (self._x[0] - self._x[1], self._y[0] - self._y[1]))
        tag = False
        if self._armed and d_min <= C.TAG_DISTANCE:
            tag = True
            self._armed = False
            self._freeze = self.config.freeze_steps
            self._burst = self.config.hider_burst_steps
            self._score += 1
        elif not self._armed and self._freeze == 0 and d > C.TAG_DISTANCE:
            self._armed = True
        r = C.REWARD_TAG if tag else 0.0
        is_last = self._t >= self.config.round_steps
        self._done = is_last
        self._render()
        return CamStep(
            obs=self.observe(),
            reward=np.array([r, -r], dtype=np.float32),
            is_last=is_last,
            info={"tag": tag, "t": self._t, "score": self._score},
        )

    def observe(self) -> list[dict[str, np.ndarray]]:
        """Both roles' public observations at the current state (copies)."""
        clock = np.array(
            [(self.config.round_steps - self._t) / self.config.round_steps, self._freeze / max(self.config.freeze_steps, 1)],
            dtype=np.float32,
        )
        out = []
        for i in (C.SEEKER, C.HIDER):
            out.append({
                "image": self._images[i].copy(),
                "map": self._map.copy(),
                "pose": np.array([self._x[i] / C.CANVAS_HALF, self._y[i] / C.CANVAS_HALF,
                                  math.sin(self._th[i]), math.cos(self._th[i])], dtype=np.float32),
                "clock": clock.copy(),
            })
        return out

    def own_pose(self, role: int) -> tuple[float, float, float]:
        """True pose (x m, y m, th rad) of ``role`` itself: public to that role."""
        return (self._x[role], self._y[role], self._th[role])

    def labels(self, role: int) -> dict[str, Any]:
        """HIDDEN labels for ``role`` (training targets and analysis only; never a policy input).

        Returns:
            ``opp_pos`` float32[2] (opponent x, y divided by the arena half-width), ``opp_cell`` (walkable-cell index of the
            opponent), ``in_view`` (the opponent appears in this role's current image), ``los`` (some
            part of the opponent is in line of sight, ignoring the field of view), ``opp_pixels``,
            ``dist`` (m), ``armed`` and ``freeze`` (steps).
        """
        o = 1 - role
        return {
            "opp_pos": np.array([self._x[o] / C.CANVAS_HALF, self._y[o] / C.CANVAS_HALF], dtype=np.float32),
            "opp_cell": label_of(self._x[o], self._y[o], self.layout_name),
            "in_view": self._in_view[role],
            "los": line_of_sight(self.scene, self._x[role], self._y[role], self._x[o], self._y[o]),
            "opp_pixels": self._opp_pixels[role],
            "dist": math.hypot(self._x[0] - self._x[1], self._y[0] - self._y[1]),
            "armed": self._armed,
            "freeze": self._freeze,
            "burst": self._burst,
        }

    def state(self) -> dict[str, Any]:
        """Full hidden state (for recording observer-only maps and clips)."""
        return {"x": list(self._x), "y": list(self._y), "th": list(self._th), "t": self._t, "freeze": self._freeze,
                "armed": self._armed, "score": self._score, "layout": self.layout_name,
                "frame": [self.frame(0), self.frame(1)]}

    def frame(self, role: int) -> int:
        """Walk-animation frame of ``role``: 0 standing, 1-4 walking (public: it is what the other camera draws)."""
        return 1 + self._walk[role] % 4 if self._moved[role] else 0

    def opponent_of(self, role: int) -> Opponent:
        """How ``role``'s camera draws the other character."""
        o = 1 - role
        return Opponent(self._x[o], self._y[o], self._th[o], o, self.frame(o))

    # ------------------------------------------------------------------ internals
    def _render(self) -> None:
        for i in (C.SEEKER, C.HIDER):
            img, vis, pix = self._cams[i].render(self._x[i], self._y[i], self._th[i], self.opponent_of(i), draw=self.config.render)
            if img is not None:
                self._images[i] = img
            self._in_view[i] = vis
            self._opp_pixels[i] = pix

    def _view_label(self, i: int) -> bool:
        """``in_view`` without drawing pixels (same rays and sprite test as the camera)."""
        return self._cams[i].sees(self._x[i], self._y[i], self._th[i], self.opponent_of(i))

    def _spawn(self, rng: np.random.Generator) -> None:
        """Rejection-sample spawns: both >= 0.6 m from walls, >= 4 m apart, Hider not in the Seeker's view."""
        p = self.preset
        lo = -self.layout.half + C.SPAWN_WALL_CLEARANCE
        hi = self.layout.half - C.SPAWN_WALL_CLEARANCE

        def free_point() -> tuple[float, float]:
            for _ in range(C.SPAWN_MAX_TRIES):
                x, y = (float(v) for v in rng.uniform(lo, hi, size=2))
                if p.clearance(x, y) >= C.SPAWN_WALL_CLEARANCE:
                    return x, y
            raise RuntimeError("spawn: no free point found")

        sx, sy = free_point()
        sth = _snap_heading(int(rng.integers(C.HEADING_GRID)) * C.YAW_STEP)
        hth = _snap_heading(int(rng.integers(C.HEADING_GRID)) * C.YAW_STEP)
        for _ in range(C.SPAWN_MAX_TRIES):
            hx, hy = free_point()
            if math.hypot(hx - sx, hy - sy) < C.SPAWN_MIN_SEPARATION:
                continue
            self._x, self._y, self._th = [sx, hx], [sy, hy], [sth, hth]
            if self._view_label(C.SEEKER):
                continue
            return
        raise RuntimeError("spawn: no valid Hider position found")
