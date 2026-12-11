"""Scripted camera-game opponents: the legacy SeekerBot / HiderBot driven through camera-game actions.

The legacy bots plan world-frame compass moves from a ``BotView``. :class:`CamBot` feeds them a
BotView built from what the bot's OWN camera shows (the opponent's position only while it is in that
camera's image, no 360 deg ring), its own pose and the static map, and converts the planned move into
an egocentric translation plus a yaw command. Headings stay on the 45 deg grid, so the egocentric
direction equals the planned compass direction exactly.

Yaw rules (the legacy bots tied heading to movement; the camera game lets them look around):

* Seeker: faces the Hider while it is in view; while frozen after a tag it turns toward the last
  sighting; when it reaches a last-seen spot without finding the Hider it turns in place to inspect
  (six 45 deg turns) before searching; otherwise it faces its direction of travel.
* Hider: for 2 s after it last saw the Seeker it keeps facing the Seeker's last-seen position while
  it moves (it may back away at full speed); while standing still it scans; otherwise it faces its
  direction of travel. After each tag it runs the legacy post-tag escape for the whole freeze.

Bots never read the opponent's true state: :class:`CamView` carries only the bot's own camera label
(``in_view`` and the opponent's position while in view), its own pose and the public clock.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from hideseek.bots.common import angle_diff
from hideseek.bots.hider_bot import HiderBot
from hideseek.bots.seeker_bot import SeekerBot
from hideseek.bots.view import BotView
from hideseek.camgame import constants as C
from hideseek.camgame.core import CamGameCore, encode_action
from hideseek.env import constants as LC
from hideseek.env.presets import get_preset, occupancy_grid  # env-v3 maps, used by CamBot on layout D only

_REACHED = 0.6  # m
_SCAN_TURNS = 6  # 45 deg turns when a last-seen spot turns out empty (with a 90 deg view: a full sweep)
_HIDER_WATCH_STEPS = 10  # 2 s: keep facing the Seeker's last sighting this long


@dataclass(frozen=True)
class CamView:
    """Everything a scripted camera-game bot may use for one decision.

    Attributes:
        role: own role.
        pose: own (x m, y m, th rad).
        opp: the opponent's centre (m) if it is in this role's current camera image, else None.
        freeze_left: public Seeker-freeze clock (steps).
        steps_left: public round clock (steps).
        image: the role's own camera image (uint8 [64, 64, 3]).
    """

    role: int
    pose: tuple[float, float, float]
    opp: Optional[tuple[float, float]]
    freeze_left: int
    steps_left: int
    image: Optional[np.ndarray] = None
    layout: str = C.LAYOUT


def make_cam_view(core: CamGameCore, role: int) -> CamView:
    """Build a CamView from the bot's own camera label (``in_view``) and public data only."""
    lab = core.labels(role)
    x, y, th = core.own_pose(role)
    opp = None
    if lab["in_view"]:
        ox, oy = (float(v) * C.CANVAS_HALF for v in lab["opp_pos"])
        opp = (ox, oy)
    return CamView(role=role, pose=(x, y, th), opp=opp, freeze_left=int(lab["freeze"]),
                   steps_left=core.config.round_steps - core.t, image=core._images[role] if core.config.render else None,
                   layout=core.layout_name)


def _yaw_toward(th: float, target: float) -> int:
    """Yaw index (0 right, 1 keep, 2 left) that turns heading ``th`` toward ``target`` (rad)."""
    d = angle_diff(target, th)
    if abs(d) <= C.YAW_STEP / 2 + 1e-9:
        return 1
    return 2 if d > 0 else 0


def compass_to_cam(compass: int, yaw: int, th: float) -> int:
    """Camera-game action for a legacy compass move (0..7 world directions, 8 = stay) and a yaw index."""
    if compass == LC.ACTION_STAY:
        return encode_action(0, yaw)
    th_new = th + (yaw - 1) * C.YAW_STEP
    ego = angle_diff(compass * math.pi / 4.0, th_new)
    k = int(round(ego / (math.pi / 4.0))) % 8
    return encode_action(k + 1, yaw)


class CamBot:
    """A legacy scripted bot acting in the camera game (see module docstring)."""

    def __init__(self, role: int, difficulty: str = "medium", layout: str = "D") -> None:
        if layout != "D":
            raise ValueError("CamBot wraps the env-v3 bots and only supports the pillars layout D; use gridbots.GridBot")
        self.role = role
        self.difficulty = difficulty
        self.bot = SeekerBot(difficulty) if role == C.SEEKER else HiderBot(difficulty)
        self._preset = get_preset(layout)
        self._grid = occupancy_grid(layout)
        self._rng = np.random.default_rng()

    @property
    def name(self) -> str:
        """Controller name for attribution in logs and clips."""
        return f"scripted_{self.difficulty}_{C.ROLE_NAMES[self.role]}"

    def reset(self, rng: np.random.Generator) -> None:
        """Start a round with fresh per-round randomisation."""
        self._rng = rng
        self.bot.reset(rng)
        self._t = 0
        self._last_seen: Optional[tuple[float, float]] = None
        self._last_seen_t = -10**9
        self._scan_left = 0
        self._scan_dir = int(rng.integers(2)) * 2  # 0 = right, 2 = left
        self._prev_frozen = False

    def act(self, view: CamView) -> int:
        """Next camera-game action."""
        x, y, th = view.pose
        t = self._t
        self._t += 1
        frozen = view.freeze_left > 0
        if view.opp is not None:
            self._last_seen = view.opp
            self._last_seen_t = t
            self._scan_left = 0
        legacy_obs = {
            "lidar": np.zeros(16, dtype=np.float32),
            "ego_pose": np.array([x / LC.POS_NORM, y / LC.POS_NORM, math.sin(th), math.cos(th)], dtype=np.float32),
            "ego_vel": np.zeros(2, dtype=np.float32),
            "opp_rel": np.zeros(2, dtype=np.float32),
            "opp_visible": np.zeros(1, dtype=np.float32),
            "prep_timer": np.zeros(1, dtype=np.float32),
            # The Hider's post-tag escape starts at a 0 -> 1 transition of is_injured: show the freeze.
            "is_injured": np.array([1.0 if frozen else 0.0], dtype=np.float32),
            "tag_cooldown": np.array([min(1.0, view.freeze_left / LC.TAG_COOLDOWN_STEPS)], dtype=np.float32),
        }
        if view.opp is not None:
            legacy_obs["opp_rel"] = np.array([(view.opp[0] - x) / LC.REL_NORM, (view.opp[1] - y) / LC.REL_NORM], dtype=np.float32)
            legacy_obs["opp_visible"] = np.ones(1, dtype=np.float32)
        bv = BotView(role=self.role, obs=legacy_obs, pose=(x, y, th), preset=self._preset, grid=self._grid, rng=self._rng)
        compass = self.bot.act(bv)
        if self.role == C.HIDER and frozen and not self._prev_frozen:
            # Legacy escape length is max(burst, cooldown) = 8 steps; here it covers the whole freeze.
            self.bot._escape_left = max(0, view.freeze_left - 1)
        self._prev_frozen = frozen
        yaw = self._yaw(view, compass, frozen)
        if self.role == C.SEEKER and self._scan_left > 0:
            compass = LC.ACTION_STAY
        return compass_to_cam(compass, yaw, th)

    # ------------------------------------------------------------------ yaw
    def _yaw(self, view: CamView, compass: int, frozen: bool) -> int:
        x, y, th = view.pose
        move_dir = None if compass == LC.ACTION_STAY else compass * math.pi / 4.0
        if self.role == C.SEEKER:
            if view.opp is not None:
                return _yaw_toward(th, math.atan2(view.opp[1] - y, view.opp[0] - x))
            if self._scan_left > 0:
                self._scan_left -= 1
                return self._scan_dir
            if self._last_seen is not None and math.hypot(self._last_seen[0] - x, self._last_seen[1] - y) <= _REACHED:
                self._last_seen = None  # arrived at an empty last-seen spot: inspect around
                self._scan_left = _SCAN_TURNS - 1
                return self._scan_dir
            if frozen:
                if self._last_seen is not None:
                    return _yaw_toward(th, math.atan2(self._last_seen[1] - y, self._last_seen[0] - x))
                return self._scan_dir
            return 1 if move_dir is None else _yaw_toward(th, move_dir)
        # Hider
        if view.opp is not None or (self._last_seen is not None and self._t - 1 - self._last_seen_t < _HIDER_WATCH_STEPS):
            tgt = view.opp if view.opp is not None else self._last_seen
            return _yaw_toward(th, math.atan2(tgt[1] - y, tgt[0] - x))
        if move_dir is None:
            return self._scan_dir if self._t % 2 == 0 else 1
        return _yaw_toward(th, move_dir)


class CameraOnlyBot(CamBot):
    """Camera-only reference: the scripted controller, but the opponent's position comes from colour
    detection in its own image (:mod:`hideseek.camgame.detect`) instead of the simulator's in-view label.
    The Seeker variant is the "last-seen pursuit rule": go to the last detected position, inspect, search."""

    @property
    def name(self) -> str:
        return f"lastseen_cam_{C.ROLE_NAMES[self.role]}"

    def act(self, view: CamView) -> int:
        from dataclasses import replace

        from hideseek.camgame.detect import detect_opponent

        if view.image is None:
            raise ValueError("CameraOnlyBot needs rendered images")
        return super().act(replace(view, opp=detect_opponent(view.image, self.role, view.pose)))


class CamRandom:
    """Uniform random camera-game actions (a reference opponent)."""

    def __init__(self, role: int) -> None:
        self.role = role
        self._rng = np.random.default_rng()

    @property
    def name(self) -> str:
        return f"random_{C.ROLE_NAMES[self.role]}"

    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng

    def act(self, view: CamView) -> int:
        return int(self._rng.integers(C.NUM_ACTIONS))


def make_bot(spec: str, role: int, layout: str = C.LAYOUT):
    """``scripted_{easy,medium,hard}``, ``lastseen_cam`` (camera-only, medium) or ``random``. The pillars layout D
    uses the env-v3 bots (CamBot); every other layout uses the grid bots (gridbots.py)."""
    if spec == "random":
        return CamRandom(role)
    if layout == "D":
        if spec == "lastseen_cam":
            return CameraOnlyBot(role, "medium")
        if spec.startswith("scripted_"):
            return CamBot(role, spec.split("_", 1)[1])
    else:
        from hideseek.camgame.gridbots import GridBot, GridCameraBot

        if spec == "lastseen_cam":
            return GridCameraBot(role, "medium", layout)
        if spec.startswith("scripted_"):
            return GridBot(role, spec.split("_", 1)[1], layout)
    raise ValueError(f"unknown bot spec {spec!r}")
