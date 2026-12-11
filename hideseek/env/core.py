"""HideSeekCore: the joint two-agent hide-and-seek simulator (AGENTS.md §3).

Pure NumPy + standard library. This module must never import gym, gymnasium, matplotlib, torch or
any other framework or GUI library (core import rule, AGENTS.md §11; ``tests/test_core_imports.py``).

Leakage design (AGENTS.md §6): :meth:`HideSeekCore.reset` and :meth:`HideSeekCore.step` return
only the public 28-dim observations. Privileged data is available only through the explicit
:meth:`HideSeekCore.privileged` call, and ``info`` never carries positions or other hidden state.

Timing convention. ``t`` counts completed steps (the reset observation has ``t = 0``). The step
that advances ``t -> t + 1`` belongs to the prep phase iff ``t < PREP_STEPS``. So steps
0..29 are prep and steps 30..149 are pursuit. Freezing, rewards and tag eligibility use the
phase of the step; ``prep_timer`` and the Seeker's prep blindness use the ``t`` of the
observation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from hideseek.env import constants as C
from hideseek.env.geometry import RayCaster, resolve_x, resolve_y, wrap_angle
from hideseek.env.perception import COS_HALF_CONE, in_cone, visibility
from hideseek.env.presets import Preset, get_preset

_OBS_SLICES: dict[str, slice] = {k: slice(a, b) for k, a, b in C.OBS_LAYOUT}
_LIDAR_ANGLES = np.radians(np.asarray(C.LIDAR_ANGLES_DEG, dtype=np.float64))
_ACTION_COS = tuple(math.cos(a) for a in C.ACTION_ANGLES)
_ACTION_SIN = tuple(math.sin(a) for a in C.ACTION_ANGLES)
_INV_LIDAR = 1.0 / C.LIDAR_NORM


def flat_to_dict(flat: np.ndarray) -> dict[str, np.ndarray]:
    """Split a flat ``float32[..., 28]`` public observation into the 8 §3.7 keys (copies)."""
    if flat.shape[-1] != C.OBS_DIM:
        raise ValueError(f"expected last dim {C.OBS_DIM}, got {flat.shape}")
    return {k: np.array(flat[..., s], dtype=np.float32) for k, s in _OBS_SLICES.items()}


def dict_to_flat(obs: dict[str, np.ndarray]) -> np.ndarray:
    """Inverse of :func:`flat_to_dict`: concatenate the 8 public keys in §3.7 order."""
    return np.concatenate([np.asarray(obs[k], dtype=np.float32) for k in C.PUBLIC_OBS_KEYS], axis=-1)


@dataclass(frozen=True)
class CoreConfig:
    """Behaviour flags (AGENTS.md §3.3, §3.4, §3.6, §13). Defaults come from ``constants``."""

    seeker_blind_in_prep: bool = C.SEEKER_BLIND_IN_PREP
    ring_requires_los: bool = C.RING_REQUIRES_LOS
    los_reward_uses_ring: bool = C.LOS_REWARD_USES_RING


@dataclass
class StepResult:
    """Output of :meth:`HideSeekCore.step`.

    Attributes:
        obs: ``float32[2, 28]`` public observations, row ``constants.SEEKER`` / ``constants.HIDER``.
        reward: ``float32[2]`` rewards (Seeker, Hider); Hider = -Seeker.
        is_last: episode ended (tag 2 or ``t == T_MAX``).
        is_terminal: episode ended by tag 2 only (time-limit ends are not terminal).
        info: scalar event flags only (``tag1``, ``tag2``, ``t``, ``preset``); never hidden state.
    """

    obs: np.ndarray
    reward: np.ndarray
    is_last: bool
    is_terminal: bool
    info: dict[str, Any] = field(default_factory=dict)


class HideSeekCore:
    """Joint 1v1 asymmetric hide-and-seek simulator (Seeker = role 0, Hider = role 1)."""

    def __init__(self, config: Optional[CoreConfig] = None) -> None:
        """Create an un-reset simulator. Call :meth:`reset` before :meth:`step`."""
        self.config = config or CoreConfig()
        self._rng: Optional[np.random.Generator] = None
        self._casters: dict[str, RayCaster] = {}
        self._ox = np.zeros((2, 1, 1))
        self._oy = np.zeros((2, 1, 1))
        self._obs = np.zeros((2, C.OBS_DIM), dtype=np.float32)
        self._preset: Optional[Preset] = None
        self._caster: Optional[RayCaster] = None
        # State (Python floats/ints for speed in the per-step scalar logic).
        self._x = [0.0, 0.0]  # m
        self._y = [0.0, 0.0]  # m
        self._th = [0.0, 0.0]  # rad
        self._vx = [0.0, 0.0]  # m/s, realised (post-collision) velocity of the last step
        self._vy = [0.0, 0.0]
        self._vis = [False, False]  # opp_visible per role at the current observation
        self._t = 0
        self._injured = False
        self._cooldown = 0  # steps
        self._burst = 0  # Hider burst steps remaining
        self._slow = 0  # Seeker slow steps remaining
        self._done = True
        self._speed = (C.SEEKER_SPEED, C.HIDER_SPEED)

    # ------------------------------------------------------------------ public API
    @property
    def t(self) -> int:
        """Completed steps in the current episode."""
        return self._t

    @property
    def preset(self) -> Preset:
        """Static geometry of the current episode (public information)."""
        if self._preset is None:
            raise RuntimeError("call reset() first")
        return self._preset

    @property
    def done(self) -> bool:
        """True after the episode's last step (or before the first reset)."""
        return self._done

    def reset(self, seed: Optional[int] = None, preset: Optional[str] = None) -> np.ndarray:
        """Start a new episode.

        Args:
            seed: seeds a fresh ``np.random.Generator``; ``None`` continues the current stream.
            preset: force a layout (``"A"``/``"B"``/``"C"``/``"D"``); ``None`` samples one uniformly.
                The preset draw is consumed either way, so forcing it does not shift spawns.

        Returns:
            ``float32[2, 28]`` public observations at ``t = 0`` (a copy).
        """
        if seed is not None or self._rng is None:
            self._rng = np.random.default_rng(seed)
        rng = self._rng
        k = int(rng.integers(len(C.PRESET_NAMES)))
        name = preset if preset is not None else C.PRESET_NAMES[k]
        self._preset = get_preset(name)
        if name not in self._casters:
            self._casters[name] = RayCaster(self._preset.walls_array, _LIDAR_ANGLES, n_origins=2)
        self._caster = self._casters[name]

        self._spawn(rng)
        self._vx = [0.0, 0.0]
        self._vy = [0.0, 0.0]
        self._t = 0
        self._injured = False
        self._cooldown = 0
        self._burst = 0
        self._slow = 0
        self._done = False
        self._update_visibility()
        self._build_obs()
        return self._obs.copy()

    def step(self, seeker_action: int, hider_action: int) -> StepResult:
        """Advance the joint state by one ``DT`` step.

        Args:
            seeker_action, hider_action: ints in ``[0, NUM_ACTIONS)``; 0..7 = E, NE, ..., SE, 8 = STAY.

        Returns:
            A :class:`StepResult` for the post-step state.
        """
        if self._done:
            raise RuntimeError("episode is over; call reset()")
        a_s = int(seeker_action)
        a_h = int(hider_action)
        if not (0 <= a_s < C.NUM_ACTIONS and 0 <= a_h < C.NUM_ACTIONS):
            raise ValueError(f"actions must be in [0, {C.NUM_ACTIONS}), got {seeker_action}, {hider_action}")

        pursuit = self._t >= C.PREP_STEPS
        if self._cooldown > 0:
            self._cooldown -= 1
        hider_speed = C.HIDER_BURST_SPEED if self._burst > 0 else C.HIDER_SPEED
        seeker_speed = C.SEEKER_SPEED * C.SEEKER_SLOW_FACTOR if self._slow > 0 else C.SEEKER_SPEED
        if self._burst > 0:
            self._burst -= 1
        if self._slow > 0:
            self._slow -= 1

        walls = self.preset.walls
        if pursuit:
            self._move(C.SEEKER, a_s, seeker_speed, walls)
        else:  # Seeker frozen during prep: v = 0, heading fixed
            self._vx[C.SEEKER] = 0.0
            self._vy[C.SEEKER] = 0.0
        self._move(C.HIDER, a_h, hider_speed, walls)

        self._t += 1
        seeker_cone_los = self._update_visibility()

        tag1 = tag2 = False
        r = 0.0
        if pursuit:
            dist = math.hypot(self._x[0] - self._x[1], self._y[0] - self._y[1])
            if dist <= C.TAG_DISTANCE and self._cooldown == 0:
                if not self._injured:
                    tag1 = True
                    self._injured = True
                    self._cooldown = C.TAG_COOLDOWN_STEPS
                    self._burst = C.HIDER_BURST_STEPS
                    self._slow = C.SEEKER_SLOW_STEPS
                else:
                    tag2 = True
            seen = self._vis[C.SEEKER] if self.config.los_reward_uses_ring else seeker_cone_los
            r = C.REWARD_VISIBLE if seen else C.REWARD_HIDDEN
            if tag1:
                r += C.REWARD_TAG1
            if tag2:
                r += C.REWARD_TAG2

        is_terminal = tag2
        is_last = tag2 or self._t >= C.T_MAX
        self._done = is_last
        self._build_obs()
        return StepResult(
            obs=self._obs.copy(),
            reward=np.array([r, -r], dtype=np.float32),
            is_last=is_last,
            is_terminal=is_terminal,
            info={"tag1": tag1, "tag2": tag2, "t": self._t, "preset": self.preset.name},
        )

    def observe_flat(self, role: int) -> np.ndarray:
        """Public ``float32[28]`` observation of ``role`` at the current state (a copy)."""
        return self._obs[role].copy()

    def observe_dict(self, role: int) -> dict[str, np.ndarray]:
        """Public observation of ``role`` as the 8-key §3.7 dict (copies)."""
        return flat_to_dict(self._obs[role])

    def own_pose(self, role: int) -> tuple[float, float, float]:
        """True pose (x m, y m, theta rad) of ``role`` itself. Public to that agent (it controls it)."""
        return (self._x[role], self._y[role], self._th[role])

    def privileged(self, role: int) -> dict[str, np.ndarray]:
        """PRIVILEGED data for ``role`` (training / analysis only, AGENTS.md §6).

        Returns:
            ``priv_opp_pos`` float32[2] (opponent x/7.5, y/7.5), ``is_occluded`` float32[1]
            (1 - opp_visible), and ``priv_state`` float32[16]: for Seeker then Hider,
            (x/7.5, y/7.5, vx/VEL_NORM, vy/VEL_NORM, sin th, cos th), then injured, cooldown/TAG_COOLDOWN_STEPS, t/150, prep flag.
        """
        o = 1 - role
        ps: list[float] = []
        for i in (C.SEEKER, C.HIDER):
            ps += [
                self._x[i] / C.POS_NORM,
                self._y[i] / C.POS_NORM,
                self._vx[i] / C.VEL_NORM,
                self._vy[i] / C.VEL_NORM,
                math.sin(self._th[i]),
                math.cos(self._th[i]),
            ]
        ps += [
            float(self._injured),
            self._cooldown / C.TAG_COOLDOWN_STEPS,
            self._t / C.TIME_NORM,
            float(self._t < C.PREP_STEPS),
        ]
        return {
            "priv_opp_pos": np.array([self._x[o] / C.POS_NORM, self._y[o] / C.POS_NORM], dtype=np.float32),
            "is_occluded": np.array([0.0 if self._vis[role] else 1.0], dtype=np.float32),
            "priv_state": np.array(ps, dtype=np.float32),
        }

    # ------------------------------------------------------------------ internals
    def _spawn(self, rng: np.random.Generator) -> None:
        """Rejection-sample spawn poses (AGENTS.md §3.9)."""
        p = self.preset
        lo = -C.ARENA_HALF + C.SPAWN_WALL_CLEARANCE
        hi = C.ARENA_HALF - C.SPAWN_WALL_CLEARANCE

        def free_point() -> tuple[float, float]:
            for _ in range(C.SPAWN_MAX_TRIES):
                x, y = (float(v) for v in rng.uniform(lo, hi, size=2))
                if p.clearance(x, y) >= C.SPAWN_WALL_CLEARANCE:
                    return x, y
            raise RuntimeError("spawn: no free point found")

        sx, sy = free_point()
        sth = float(rng.uniform(-math.pi, math.pi))
        for _ in range(C.SPAWN_MAX_TRIES):
            hx, hy = free_point()
            if math.hypot(hx - sx, hy - sy) < C.SPAWN_MIN_SEPARATION:
                continue
            if in_cone(sx, sy, sth, hx, hy, COS_HALF_CONE[C.SEEKER]):
                continue
            break
        else:
            raise RuntimeError("spawn: no valid Hider position found")
        hth = float(rng.uniform(-math.pi, math.pi))
        self._x = [sx, hx]
        self._y = [sy, hy]
        self._th = [sth, hth]

    def _move(self, i: int, action: int, speed: float, walls: tuple) -> None:
        """Slew heading and move agent ``i`` with axis-separated collision (AGENTS.md §3.1, §3.3)."""
        if action == C.ACTION_STAY:
            self._vx[i] = 0.0
            self._vy[i] = 0.0
            return
        target = C.ACTION_ANGLES[action]
        diff = wrap_angle(target - self._th[i])
        if abs(diff) <= C.MAX_TURN_PER_STEP:
            self._th[i] = wrap_angle(target)
        else:
            self._th[i] = wrap_angle(self._th[i] + math.copysign(C.MAX_TURN_PER_STEP, diff))
        x0 = self._x[i]
        y0 = self._y[i]
        r = C.AGENT_RADIUS
        x = resolve_x(x0 + speed * _ACTION_COS[action] * C.DT, y0, x0, r, walls)
        y = resolve_y(x, y0 + speed * _ACTION_SIN[action] * C.DT, y0, r, walls)
        self._x[i] = x
        self._y[i] = y
        self._vx[i] = (x - x0) / C.DT
        self._vy[i] = (y - y0) / C.DT

    def _update_visibility(self) -> bool:
        """Recompute ``opp_visible`` for both roles; return the Seeker's cone+LOS-only flag."""
        interior = self.preset.interior
        x, y, th = self._x, self._y, self._th
        rl = self.config.ring_requires_los
        vs, cone_los_s = visibility(C.SEEKER, x[0], y[0], th[0], x[1], y[1], interior, rl)
        vh, _ = visibility(C.HIDER, x[1], y[1], th[1], x[0], y[0], interior, rl)
        if self.config.seeker_blind_in_prep and self._t < C.PREP_STEPS:
            vs = False
        self._vis[0] = vs
        self._vis[1] = vh
        return cone_los_s

    def _build_obs(self) -> None:
        """Write both agents' public observations into ``self._obs`` (§3.7 order)."""
        ox, oy = self._ox, self._oy
        ox[0, 0, 0] = self._x[0]
        ox[1, 0, 0] = self._x[1]
        oy[0, 0, 0] = self._y[0]
        oy[1, 0, 0] = self._y[1]
        assert self._caster is not None
        d = self._caster.cast(ox, oy)
        obs = self._obs
        np.multiply(d, _INV_LIDAR, out=obs[:, 0:16], casting="unsafe")
        prep = max(0.0, (C.PREP_STEPS - self._t) / C.PREP_STEPS)
        inj = 1.0 if self._injured else 0.0
        cd = self._cooldown / C.TAG_COOLDOWN_STEPS
        for i in (0, 1):
            o = 1 - i
            th = self._th[i]
            if self._vis[i]:
                rx = (self._x[o] - self._x[i]) / C.REL_NORM
                ry = (self._y[o] - self._y[i]) / C.REL_NORM
                v = 1.0
            else:
                rx = ry = v = 0.0
            obs[i, 16:28] = (
                self._x[i] / C.POS_NORM,
                self._y[i] / C.POS_NORM,
                math.sin(th),
                math.cos(th),
                self._vx[i] / C.VEL_NORM,
                self._vy[i] / C.VEL_NORM,
                rx,
                ry,
                v,
                prep,
                inj,
                cd,
            )
