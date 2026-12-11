"""Rewards (AGENTS.md §3.6): prep zero, per-step visibility shaping, tag bonuses, zero-sum."""

from __future__ import annotations

import numpy as np
import pytest

from hideseek.env import constants as C
from hideseek.env.core import CoreConfig, HideSeekCore
from tests.conftest import EAST, WEST, place

STAY = C.ACTION_STAY


def test_prep_rewards_are_zero() -> None:
    env = HideSeekCore()
    env.reset(seed=4)
    rng = np.random.default_rng(0)
    for _ in range(C.PREP_STEPS):
        out = env.step(int(rng.integers(9)), int(rng.integers(9)))
        assert out.reward[0] == 0.0 and out.reward[1] == 0.0


def test_visibility_shaping_sign() -> None:
    env = HideSeekCore()
    env.reset(seed=0, preset="B")
    place(env, seeker=(-6, 3, EAST), hider=(-3, 3, EAST), t=C.PREP_STEPS)  # in cone, clear LOS
    out = env.step(STAY, STAY)
    assert out.reward[0] == pytest.approx(C.REWARD_VISIBLE)
    assert out.reward[1] == pytest.approx(-C.REWARD_VISIBLE)
    place(env, seeker=(-6, 3, WEST), hider=(-3, 3, EAST), t=C.PREP_STEPS)  # behind, outside ring
    out = env.step(STAY, STAY)
    assert out.reward[0] == pytest.approx(C.REWARD_HIDDEN)


def test_ring_contact_does_not_count_for_reward_by_default() -> None:
    for flag, expected in ((False, C.REWARD_HIDDEN), (True, C.REWARD_VISIBLE)):
        env = HideSeekCore(CoreConfig(los_reward_uses_ring=flag))
        env.reset(seed=0, preset="B")
        place(env, seeker=(-4, 3, WEST), hider=(-2.5, 3, EAST), t=C.PREP_STEPS)  # behind, 1.5 m
        out = env.step(STAY, STAY)
        assert env.observe_dict(C.SEEKER)["opp_visible"][0] == 1.0  # ring sees it
        assert out.reward[0] == pytest.approx(expected)


def test_tag1_then_tag2_sequence() -> None:
    """Hand-scripted capture: +3 at tag 1, +10 at tag 2, terminal, shaping +-0.02 on top."""
    env = HideSeekCore()
    env.reset(seed=0, preset="B")
    # Seeker faces the Hider 0.9 m away: in cone, clear LOS, so the shaping term is +0.02.
    place(env, seeker=(-4, -3, EAST), hider=(-3.1, -3, EAST), t=C.PREP_STEPS)
    out = env.step(STAY, STAY)
    assert out.info["tag1"] and not out.is_last and not out.is_terminal
    assert out.reward[0] == pytest.approx(C.REWARD_TAG1 + C.REWARD_VISIBLE)
    assert out.reward[1] == pytest.approx(-(C.REWARD_TAG1 + C.REWARD_VISIBLE))
    assert env.observe_dict(C.HIDER)["is_injured"][0] == 1.0
    assert env.observe_dict(C.SEEKER)["is_injured"][0] == 1.0

    total = out.reward[0]
    for _ in range(C.TAG_COOLDOWN_STEPS - 1):
        out = env.step(STAY, STAY)
        assert out.reward[0] == pytest.approx(C.REWARD_VISIBLE)
        total += out.reward[0]
    out = env.step(STAY, STAY)
    assert out.info["tag2"] and out.is_last and out.is_terminal
    assert out.reward[0] == pytest.approx(C.REWARD_TAG2 + C.REWARD_VISIBLE)
    total += out.reward[0]
    # Tag 1 step + (cooldown - 1) quiet steps + tag 2 step all pay the +0.02 shaping term.
    assert total == pytest.approx(C.REWARD_TAG1 + C.REWARD_TAG2 + (C.TAG_COOLDOWN_STEPS + 1) * C.REWARD_VISIBLE, abs=1e-5)


def test_zero_sum_over_random_episodes() -> None:
    env = HideSeekCore()
    rng = np.random.default_rng(1)
    for seed in range(20):
        env.reset(seed=seed)
        done = False
        while not done:
            out = env.step(int(rng.integers(9)), int(rng.integers(9)))
            assert out.reward[1] == -out.reward[0]
            assert out.reward.dtype == np.float32
            done = out.is_last
