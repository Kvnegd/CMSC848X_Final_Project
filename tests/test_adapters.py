"""Single-agent and Gymnasium adapters."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from hideseek.bots.view import RandomPolicy
from hideseek.env import constants as C
from hideseek.env.adapters.gymnasium_env import HideSeekGymEnv
from hideseek.env.adapters.single_agent import SingleAgentEnv, make_opponent
from hideseek.bots.seeker_bot import SeekerBot
from hideseek.bots.hider_bot import HiderBot


def run_episode(env: SingleAgentEnv, seed: int, policy_seed: int = 0):
    rng = np.random.default_rng(policy_seed)
    steps = [env.reset(seed=seed)]
    while not steps[-1].is_last:
        steps.append(env.step(int(rng.integers(C.NUM_ACTIONS))))
    return steps


@pytest.mark.parametrize("role", ["seeker", "hider"])
def test_single_agent_flags_rewards_and_determinism(role: str) -> None:
    env = SingleAgentEnv(role, "scripted_medium")
    a = run_episode(env, seed=3)
    b = run_episode(env, seed=3)
    assert a[0].is_first and not any(s.is_first for s in a[1:])
    assert a[-1].is_last and not any(s.is_last for s in a[:-1])
    assert a[-1].is_terminal == (env.core.t < C.T_MAX)
    np.testing.assert_array_equal(np.stack([s.obs for s in a]), np.stack([s.obs for s in b]))
    assert [s.reward for s in a] == [s.reward for s in b]
    for s in a:
        assert s.obs.shape == (C.OBS_DIM,) and s.obs.dtype == np.float32
        assert set(s.priv) == {"priv_opp_pos", "is_occluded", "priv_state"}
        assert s.priv["is_occluded"][0] == 1.0 - s.obs[24]


def test_rewards_follow_learner_role() -> None:
    seeker = run_episode(SingleAgentEnv("seeker", "scripted_medium"), seed=5)
    hider = run_episode(SingleAgentEnv("hider", "scripted_medium"), seed=5)
    # Prep steps pay 0; every pursuit step pays at least the +-0.02 shaping term.
    assert all(s.reward == 0.0 for s in seeker[1 : C.PREP_STEPS + 1])
    assert all(abs(s.reward) >= 0.02 - 1e-6 for s in hider[C.PREP_STEPS + 1 :])


def test_opponent_factory_called_every_reset() -> None:
    calls = []

    def factory(rng):
        calls.append(rng)
        return RandomPolicy()

    env = SingleAgentEnv("seeker", factory, seed=0)
    env.reset()
    env.reset()
    assert len(calls) == 2


def test_make_opponent() -> None:
    assert isinstance(make_opponent("scripted_hard", C.SEEKER), SeekerBot)
    assert isinstance(make_opponent("scripted_easy", C.HIDER), HiderBot)
    assert make_opponent("scripted_medium", C.HIDER).difficulty == "medium"
    with pytest.raises(ValueError):
        make_opponent("ckpt:/nope", C.HIDER)


def test_gymnasium_env_passes_checker() -> None:
    check_env(HideSeekGymEnv("seeker", "scripted_medium"), skip_render_check=True)
    check_env(HideSeekGymEnv("hider", "random"), skip_render_check=True)


def test_gymnasium_terminated_vs_truncated_and_privileged_info() -> None:
    env = HideSeekGymEnv("hider", "scripted_hard")
    obs, info = env.reset(seed=0, options={"preset": "B"})
    assert obs.shape == (28,) and info["priv_state"].shape == (C.PRIV_STATE_DIM,)
    assert info["priv_opp_pos"].shape == (2,)
    rng = np.random.default_rng(0)
    ends = set()
    for ep in range(6):
        env.reset(seed=ep)
        while True:
            obs, r, term, trunc, info = env.step(int(rng.integers(9)))
            assert not (term and trunc)
            if term or trunc:
                ends.add("term" if term else "trunc")
                assert info["tag2"] == term
                break
    assert ends  # at least one kind of ending observed

    ev = HideSeekGymEnv("seeker", "scripted_medium", include_privileged=False)
    _, info = ev.reset(seed=0)
    assert not any(k.startswith("priv_") for k in info)
    _, _, _, _, info = ev.step(0)
    assert not any(k.startswith("priv_") for k in info)


def test_gymnasium_seeded_reset_is_reproducible() -> None:
    env = HideSeekGymEnv("seeker", "scripted_medium")
    o1, _ = env.reset(seed=42)
    o2, _ = env.reset(seed=42)
    np.testing.assert_array_equal(o1, o2)
