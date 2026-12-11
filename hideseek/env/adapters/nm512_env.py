"""Old-gym (0.22) dict-observation API expected by NM512/dreamerv3-torch (AGENTS.md §7).

* ``reset()`` returns the obs dict only; ``step(action)`` returns ``(obs, reward, done, info)``.
* The obs dict has the 8 public keys, ``is_first``/``is_last``/``is_terminal`` and, in training
  mode, the privileged keys ``priv_opp_pos`` and ``priv_is_occluded``.
* ``include_privileged=False`` (evaluation / test time) strips every ``priv_*`` key (§6.4).
* No ``log_*`` keys are ever emitted for privileged data: NM512 drops them from replay (§6.8).
"""

from __future__ import annotations

from typing import Any, Optional, Union

import gym
import numpy as np

from hideseek.env import constants as C
from hideseek.env.adapters.single_agent import AgentStep, OpponentSpec, SingleAgentEnv
from hideseek.env.core import CoreConfig, flat_to_dict

PRIVILEGED_PREFIX = "priv_"


def strip_privileged(obs: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``obs`` without any ``priv_*`` key (test-time wrapper, AGENTS.md §6.4)."""
    return {k: v for k, v in obs.items() if not k.startswith(PRIVILEGED_PREFIX)}


class HideSeekNM512:
    """NM512-compatible environment for one learning role (``task = hideseek_<role>``)."""

    metadata: dict = {}

    def __init__(
        self,
        role: Union[int, str] = "seeker",
        opponent: OpponentSpec = "scripted_medium",
        seed: Optional[int] = None,
        config: Optional[CoreConfig] = None,
        include_privileged: bool = True,
    ) -> None:
        self._env = SingleAgentEnv(role, opponent, config, seed=seed)
        self.include_privileged = include_privileged
        self.reward_range = [-np.inf, np.inf]

    @property
    def observation_space(self) -> gym.spaces.Dict:
        spaces: dict[str, gym.Space] = {
            k: gym.spaces.Box(-1.0, 1.0, (b - a,), dtype=np.float32) for k, a, b in C.OBS_LAYOUT
        }
        spaces["is_first"] = gym.spaces.Box(0, 1, (1,), dtype=bool)
        spaces["is_last"] = gym.spaces.Box(0, 1, (1,), dtype=bool)
        spaces["is_terminal"] = gym.spaces.Box(0, 1, (1,), dtype=bool)
        if self.include_privileged:
            spaces["priv_opp_pos"] = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
            spaces["priv_is_occluded"] = gym.spaces.Box(0.0, 1.0, (1,), dtype=np.float32)
        return gym.spaces.Dict(spaces)

    @property
    def action_space(self) -> gym.spaces.Discrete:
        space = gym.spaces.Discrete(C.NUM_ACTIONS)
        space.discrete = True  # NM512 convention
        return space

    def _obs(self, step: AgentStep) -> dict[str, Any]:
        obs: dict[str, Any] = flat_to_dict(step.obs)
        obs["is_first"] = step.is_first
        obs["is_last"] = step.is_last
        obs["is_terminal"] = step.is_terminal
        if self.include_privileged:
            obs["priv_opp_pos"] = step.priv["priv_opp_pos"]
            obs["priv_is_occluded"] = step.priv["is_occluded"]
        return obs

    def reset(self) -> dict[str, Any]:
        """Start an episode; returns the obs dict (``is_first = True``)."""
        return self._obs(self._env.reset())

    def reset_with(self, seed: int, preset: Optional[str] = None) -> dict[str, Any]:
        """Deterministic reset for evaluation (fixed seed list, AGENTS.md §8)."""
        return self._obs(self._env.reset(seed=seed, preset=preset))

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict]:
        """Step with an int action (NM512's OneHotAction wrapper converts one-hot to an index)."""
        step = self._env.step(int(action))
        info: dict[str, Any] = {"tag1": step.info["tag1"], "tag2": step.info["tag2"]}
        if step.is_last and not step.is_terminal:
            info["discount"] = np.array(1.0, dtype=np.float32)
        elif step.is_terminal:
            info["discount"] = np.array(0.0, dtype=np.float32)
        return self._obs(step), np.float32(step.reward), step.is_last, info
