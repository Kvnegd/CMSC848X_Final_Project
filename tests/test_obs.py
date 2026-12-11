"""Observations (AGENTS.md §3.7): layout, ranges, masking of opp_rel, privileged separation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hideseek.env import constants as C
from hideseek.env.core import HideSeekCore, dict_to_flat, flat_to_dict
from tests.conftest import EAST, place


def test_layout_order_and_size() -> None:
    assert C.PUBLIC_OBS_KEYS == (
        "lidar", "ego_pose", "ego_vel", "opp_rel", "opp_visible", "prep_timer", "is_injured", "tag_cooldown",
    )
    stops = [0] + [b for _, _, b in C.OBS_LAYOUT]
    assert [a for _, a, _ in C.OBS_LAYOUT] == stops[:-1]  # contiguous
    assert stops[-1] == C.OBS_DIM == 28
    assert [b - a for _, a, b in C.OBS_LAYOUT] == [16, 4, 2, 2, 1, 1, 1, 1]


def test_reset_obs_values() -> None:
    env = HideSeekCore()
    obs = env.reset(seed=0)
    assert obs.shape == (2, 28) and obs.dtype == np.float32
    for role in (C.SEEKER, C.HIDER):
        d = env.observe_dict(role)
        assert d["prep_timer"][0] == 1.0
        assert d["is_injured"][0] == 0.0 and d["tag_cooldown"][0] == 0.0
        assert np.all(d["ego_vel"] == 0.0)
        x, y, th = env.own_pose(role)
        np.testing.assert_allclose(d["ego_pose"], [x / 7.5, y / 7.5, math.sin(th), math.cos(th)], atol=1e-6)
    assert env.observe_dict(C.SEEKER)["opp_visible"][0] == 0.0  # blind in prep


def test_flat_dict_roundtrip_and_copies() -> None:
    env = HideSeekCore()
    obs = env.reset(seed=1)
    d = flat_to_dict(obs[C.HIDER])
    assert list(d) == list(C.PUBLIC_OBS_KEYS)
    np.testing.assert_array_equal(dict_to_flat(d), obs[C.HIDER])
    assert all(v.dtype == np.float32 for v in d.values())
    obs[:] = 99.0  # returned arrays are copies: mutating them cannot corrupt the env
    assert env.observe_flat(C.HIDER).max() <= 1.0
    with pytest.raises(ValueError):
        flat_to_dict(np.zeros(27, dtype=np.float32))


def test_public_obs_has_no_privileged_keys() -> None:
    env = HideSeekCore()
    env.reset(seed=0)
    for role in (C.SEEKER, C.HIDER):
        assert not any(k.startswith("priv_") or k == "is_occluded" for k in env.observe_dict(role))
    out = env.step(0, 0)
    assert set(out.info) == {"tag1", "tag2", "t", "preset"}


def test_ranges_and_masking_over_random_rollouts() -> None:
    env = HideSeekCore()
    rng = np.random.default_rng(2)
    n_vis = n_hidden = 0
    for seed in range(30):
        obs = env.reset(seed=seed)
        done = False
        while True:
            for role in (C.SEEKER, C.HIDER):
                d = flat_to_dict(obs[role])
                assert np.all(d["lidar"] > 0.0) and np.all(d["lidar"] <= 1.0)
                assert np.all(np.abs(d["ego_pose"]) <= 1.0)
                assert d["ego_pose"][2] ** 2 + d["ego_pose"][3] ** 2 == pytest.approx(1.0, abs=1e-5)
                assert np.all(np.abs(d["ego_vel"]) <= 1.0 + 1e-6)
                assert np.all(np.abs(d["opp_rel"]) < 1.0)
                assert d["opp_visible"][0] in (0.0, 1.0)
                assert 0.0 <= d["prep_timer"][0] <= 1.0
                assert d["is_injured"][0] in (0.0, 1.0)
                assert 0.0 <= d["tag_cooldown"][0] <= 1.0
                if d["opp_visible"][0] == 0.0:
                    assert d["opp_rel"][0] == 0.0 and d["opp_rel"][1] == 0.0
                    n_hidden += 1
                else:
                    n_vis += 1
                priv = env.privileged(role)
                assert priv["is_occluded"][0] == 1.0 - d["opp_visible"][0]
            if done:
                break
            out = env.step(int(rng.integers(9)), int(rng.integers(9)))
            obs, done = out.obs, out.is_last
    assert n_vis > 0 and n_hidden > 0


def test_prep_timer_schedule() -> None:
    env = HideSeekCore()
    env.reset(seed=0)
    for t in range(1, 40):
        out = env.step(8, 8)
        expected = max(0.0, (C.PREP_STEPS - t) / C.PREP_STEPS)
        assert out.obs[0, 25] == pytest.approx(expected)
        assert out.obs[1, 25] == pytest.approx(expected)


def test_opp_rel_and_privileged_values() -> None:
    env = HideSeekCore()
    env.reset(seed=0, preset="B")
    place(env, seeker=(-6, 3, EAST), hider=(-2, 4, EAST), t=C.PREP_STEPS)
    s = env.observe_dict(C.SEEKER)
    assert s["opp_visible"][0] == 1.0
    np.testing.assert_allclose(s["opp_rel"], [4 / 15, 1 / 15], atol=1e-6)
    h = env.observe_dict(C.HIDER)
    assert h["opp_visible"][0] == 0.0  # Seeker is behind the Hider, 4.1 m away (outside its ring)
    priv_s = env.privileged(C.SEEKER)
    np.testing.assert_allclose(priv_s["priv_opp_pos"], [-2 / 7.5, 4 / 7.5], atol=1e-6)
    ps = priv_s["priv_state"]
    assert ps.shape == (C.PRIV_STATE_DIM,) and ps.dtype == np.float32
    np.testing.assert_allclose(ps[[0, 1, 6, 7]], [-6 / 7.5, 3 / 7.5, -2 / 7.5, 4 / 7.5], atol=1e-6)
    np.testing.assert_allclose(ps[12:], [0.0, 0.0, C.PREP_STEPS / 150, 0.0], atol=1e-6)
    # Same joint state for both roles.
    np.testing.assert_array_equal(ps, env.privileged(C.HIDER)["priv_state"])


def test_velocity_and_cooldown_normalizers() -> None:
    """VEL_NORM is the top speed (the Hider's burst) and tag_cooldown is divided by the cooldown length."""
    assert C.VEL_NORM == max(C.SEEKER_SPEED, C.HIDER_SPEED, C.HIDER_BURST_SPEED)
    assert C.VEL_NORM == pytest.approx(1.55)  # env-v3 freeze (env-v2 1.7; change 3 started at 1.6; was 1.4)
    env = HideSeekCore()
    env.reset(seed=0, preset="B")
    place(env, seeker=(-4, -3, EAST), hider=(-4, -2.1, math.pi / 2), t=C.PREP_STEPS)
    assert env.step(C.ACTION_STAY, C.ACTION_STAY).info["tag1"]
    h = env.observe_dict(C.HIDER)
    assert h["tag_cooldown"][0] == pytest.approx(1.0)
    env.step(C.ACTION_STAY, 2)  # first burst step: Hider runs N at the top speed
    h = env.observe_dict(C.HIDER)
    np.testing.assert_allclose(h["ego_vel"], [0.0, 1.0], atol=1e-6)  # burst speed / VEL_NORM
    assert h["tag_cooldown"][0] == pytest.approx((C.TAG_COOLDOWN_STEPS - 1) / C.TAG_COOLDOWN_STEPS)
    assert env.observe_dict(C.SEEKER)["tag_cooldown"][0] == h["tag_cooldown"][0]
    ps = env.privileged(C.HIDER)["priv_state"]
    assert ps[9] == pytest.approx(1.0)  # Hider vy / VEL_NORM in priv_state
    assert ps[13] == pytest.approx((C.TAG_COOLDOWN_STEPS - 1) / C.TAG_COOLDOWN_STEPS)
