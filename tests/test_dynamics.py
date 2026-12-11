"""Dynamics: kinematics, heading slew, prep freeze, tag timers, episode flags, spawning, seeding."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hideseek.env import constants as C
from hideseek.env.core import HideSeekCore
from hideseek.env.perception import COS_HALF_CONE, in_cone
from tests.conftest import EAST, NORTH, place

STAY = C.ACTION_STAY


def make(preset: str = "A") -> HideSeekCore:
    env = HideSeekCore()
    env.reset(seed=0, preset=preset)
    return env


def test_speeds_and_diagonals() -> None:
    env = make("B")
    place(env, seeker=(-5, -5, EAST), hider=(-5, 3, EAST), t=C.PREP_STEPS)
    for action in range(8):
        x0, y0, _ = env.own_pose(C.HIDER)
        sx0, sy0, _ = env.own_pose(C.SEEKER)
        env.step(action, action)
        x1, y1, _ = env.own_pose(C.HIDER)
        sx1, sy1, _ = env.own_pose(C.SEEKER)
        assert math.hypot(x1 - x0, y1 - y0) == pytest.approx(C.HIDER_SPEED * C.DT)
        assert math.hypot(sx1 - sx0, sy1 - sy0) == pytest.approx(C.SEEKER_SPEED * C.DT)
        ang = math.atan2(y1 - y0, x1 - x0)
        assert math.cos(ang - C.ACTION_ANGLES[action]) == pytest.approx(1.0)


def test_heading_slew_limited_to_45_deg() -> None:
    env = make("B")
    place(env, seeker=(-5, -5, EAST), hider=(-4, 3, EAST), t=0)
    headings = []
    for _ in range(5):
        env.step(STAY, 4)  # Hider commands W while facing E
        headings.append(env.own_pose(C.HIDER)[2])
    assert [round(math.degrees(h)) % 360 for h in headings] == [45, 90, 135, 180, 180]


def test_stay_holds_heading_and_position() -> None:
    env = make("B")
    place(env, seeker=(-5, -5, 0.3), hider=(-4, 3, 1.1), t=C.PREP_STEPS)
    before = (env.own_pose(C.SEEKER), env.own_pose(C.HIDER))
    out = env.step(STAY, STAY)
    assert (env.own_pose(C.SEEKER), env.own_pose(C.HIDER)) == before
    assert np.all(out.obs[:, 20:22] == 0.0)


def test_seeker_frozen_during_prep() -> None:
    env = HideSeekCore()
    env.reset(seed=3)
    pose0 = env.own_pose(C.SEEKER)
    for _ in range(C.PREP_STEPS):
        env.step(0, 2)
        assert env.own_pose(C.SEEKER) == pose0
    env.step(0, 2)  # first pursuit step: Seeker moves (unless pinned against a wall)
    assert env.t == C.PREP_STEPS + 1


def test_tag_timers_burst_and_slow() -> None:
    env = make("B")
    place(env, seeker=(-4, -3, EAST), hider=(-4, -2.1, NORTH), t=C.PREP_STEPS)
    out = env.step(STAY, STAY)
    assert out.info["tag1"] and not out.is_last
    assert env.observe_dict(C.HIDER)["tag_cooldown"][0] == pytest.approx(1.0)
    # The Hider bursts for HIDER_BURST_STEPS steps and the Seeker is slowed for SEEKER_SLOW_STEPS
    # (7 and 8 at env-v3, 10 and 8 at env-v2); afterwards both move at base speed.
    for k in range(max(C.HIDER_BURST_STEPS, C.SEEKER_SLOW_STEPS) + 1):
        h0, s0 = env.own_pose(C.HIDER), env.own_pose(C.SEEKER)
        out = env.step(4, 2)  # Seeker W, Hider N
        assert not out.info["tag2"]
        h1, s1 = env.own_pose(C.HIDER), env.own_pose(C.SEEKER)
        exp_h = (C.HIDER_BURST_SPEED if k < C.HIDER_BURST_STEPS else C.HIDER_SPEED) * C.DT
        assert h1[1] - h0[1] == pytest.approx(exp_h)
        exp_s = C.SEEKER_SPEED * (C.SEEKER_SLOW_FACTOR if k < C.SEEKER_SLOW_STEPS else 1.0) * C.DT
        assert s0[0] - s1[0] == pytest.approx(exp_s)


def test_cooldown_blocks_second_tag() -> None:
    env = make("B")
    place(env, seeker=(-4, -3, EAST), hider=(-4, -2.2, NORTH), t=C.PREP_STEPS)
    assert env.step(STAY, STAY).info["tag1"]
    for _ in range(C.TAG_COOLDOWN_STEPS - 1):
        out = env.step(STAY, STAY)
        assert not out.info["tag2"] and not out.is_last
    out = env.step(STAY, STAY)
    assert out.info["tag2"] and out.is_last and out.is_terminal


def test_no_tag_during_prep() -> None:
    env = make("B")
    place(env, seeker=(-4, -3, EAST), hider=(-4, -2.2, NORTH), t=0)
    for _ in range(C.PREP_STEPS):
        out = env.step(STAY, STAY)
        assert not out.info["tag1"]
    assert env.step(STAY, STAY).info["tag1"]


def test_time_limit_is_last_not_terminal() -> None:
    env = make("B")
    place(env, seeker=(-6, -6, EAST), hider=(6, 6, EAST), t=0)
    for k in range(C.T_MAX):
        out = env.step(STAY, STAY)
        assert out.is_last == (k == C.T_MAX - 1)
        assert not out.is_terminal
    assert env.t == C.T_MAX and env.done
    with pytest.raises(RuntimeError):
        env.step(STAY, STAY)


def test_invalid_action_raises() -> None:
    env = make()
    with pytest.raises(ValueError):
        env.step(9, 0)
    with pytest.raises(ValueError):
        env.step(0, -1)


def rollout(seed: int, preset=None, n: int = 150) -> tuple[np.ndarray, np.ndarray]:
    env = HideSeekCore()
    obs = [env.reset(seed=seed, preset=preset)]
    rng = np.random.default_rng(seed + 1000)
    rews = []
    for _ in range(n):
        out = env.step(int(rng.integers(9)), int(rng.integers(9)))
        obs.append(out.obs)
        rews.append(out.reward)
        if out.is_last:
            break
    return np.stack(obs), np.stack(rews)


def test_same_seed_same_trajectory() -> None:
    for seed in (0, 1, 2, 12345):
        o1, r1 = rollout(seed)
        o2, r2 = rollout(seed)
        np.testing.assert_array_equal(o1, o2)
        np.testing.assert_array_equal(r1, r2)
    o_a, _ = rollout(0)
    o_b, _ = rollout(1)
    assert not np.array_equal(o_a[0], o_b[0])


def test_reset_without_seed_continues_stream() -> None:
    env = HideSeekCore()
    a = env.reset(seed=5)
    b = env.reset()
    env2 = HideSeekCore()
    a2 = env2.reset(seed=5)
    b2 = env2.reset()
    np.testing.assert_array_equal(a, a2)
    np.testing.assert_array_equal(b, b2)
    assert not np.array_equal(a, b)


def test_forcing_preset_does_not_shift_spawn_stream() -> None:
    env = HideSeekCore()
    env.reset(seed=11)
    natural = env.preset.name
    pose = (env.own_pose(0), env.own_pose(1))
    env.reset(seed=11, preset=natural)
    assert (env.own_pose(0), env.own_pose(1)) == pose


def test_spawn_constraints_and_preset_coverage() -> None:
    env = HideSeekCore()
    seen = set()
    for seed in range(300):
        env.reset(seed=seed)
        seen.add(env.preset.name)
        sx, sy, sth = env.own_pose(C.SEEKER)
        hx, hy, _ = env.own_pose(C.HIDER)
        assert env.preset.clearance(sx, sy) >= C.SPAWN_WALL_CLEARANCE
        assert env.preset.clearance(hx, hy) >= C.SPAWN_WALL_CLEARANCE
        assert math.hypot(hx - sx, hy - sy) >= C.SPAWN_MIN_SEPARATION
        assert not in_cone(sx, sy, sth, hx, hy, COS_HALF_CONE[C.SEEKER])
        assert env.t == 0
    assert seen == set(C.PRESET_NAMES)
