"""NM512 (old gym 0.22) adapter: dict obs, 4-tuple step, flags, privileged keys (AGENTS.md §3.8, §6)."""

from __future__ import annotations

import numpy as np
import pytest

from hideseek.env import constants as C
from hideseek.env.adapters.nm512_env import HideSeekNM512, strip_privileged

PRIV = {"priv_opp_pos", "priv_is_occluded"}
FLAGS = {"is_first", "is_last", "is_terminal"}


def episode(env: HideSeekNM512, seed: int):
    rng = np.random.default_rng(seed)
    obs = env.reset_with(seed)
    out = [(obs, 0.0, False, {})]
    while True:
        res = env.step(int(rng.integers(C.NUM_ACTIONS)))
        assert len(res) == 4
        out.append(res)
        if res[2]:
            return out


@pytest.mark.parametrize("role", ["seeker", "hider"])
def test_reset_returns_obs_dict_only(role: str) -> None:
    env = HideSeekNM512(role, seed=0)
    obs = env.reset()
    assert isinstance(obs, dict)
    assert set(obs) == set(C.PUBLIC_OBS_KEYS) | FLAGS | PRIV
    assert obs["is_first"] is True and obs["is_last"] is False and obs["is_terminal"] is False
    for k, a, b in C.OBS_LAYOUT:
        assert obs[k].shape == (b - a,) and obs[k].dtype == np.float32
    assert set(env.observation_space.spaces) == set(obs)
    assert env.action_space.n == C.NUM_ACTIONS


def test_episode_flags_and_discount() -> None:
    env = HideSeekNM512("seeker", "scripted_medium", seed=0)
    seen_terminal = seen_timeout = False
    for seed in range(8):
        steps = episode(env, seed)
        obs_list = [s[0] for s in steps]
        assert obs_list[0]["is_first"] and not any(o["is_first"] for o in obs_list[1:])
        last_obs, _, done, info = steps[-1]
        assert done and last_obs["is_last"]
        assert not any(o["is_last"] for o in obs_list[:-1])
        if last_obs["is_terminal"]:
            seen_terminal = True
            assert info["discount"] == 0.0 and info["tag2"]
        else:
            seen_timeout = True
            assert len(steps) - 1 == C.T_MAX and info["discount"] == 1.0
        assert not any(o["is_terminal"] for o in obs_list[:-1])
    assert seen_terminal or seen_timeout


def test_privileged_keys_and_stripping() -> None:
    train = HideSeekNM512("hider", seed=0, include_privileged=True)
    evalenv = HideSeekNM512("hider", seed=0, include_privileged=False)
    a = train.reset_with(11)
    b = evalenv.reset_with(11)
    assert PRIV <= set(a) and not (PRIV & set(b))
    assert set(strip_privileged(a)) == set(b)
    for k in b:
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))
    assert a["priv_is_occluded"][0] == 1.0 - a["opp_visible"][0]
    assert "priv_opp_pos" not in evalenv.observation_space.spaces


def test_no_log_prefixed_keys() -> None:
    env = HideSeekNM512("seeker", seed=0)
    for obs, *_ in episode(env, 0):
        assert not any(k.startswith("log_") for k in obs)


def test_nm512_style_batching_works() -> None:
    """NM512 stacks per-key arrays across envs; every value must be array-like with a fixed shape."""
    envs = [HideSeekNM512("seeker", seed=i) for i in range(3)]
    obs = [e.reset() for e in envs]
    stacked = {k: np.stack([np.asarray(o[k]) for o in obs]) for k in obs[0]}
    assert stacked["lidar"].shape == (3, 16) and stacked["is_first"].shape == (3,)
