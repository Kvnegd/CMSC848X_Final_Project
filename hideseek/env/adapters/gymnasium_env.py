"""Gymnasium API for PPO (AGENTS.md §2, §5): flat 28-dim public obs; privileged data in ``info``.

The PPO actor must consume ``obs`` only; the omniscient critic reads ``info["priv_state"]``.
Set ``include_privileged=False`` for evaluation (AGENTS.md §6.4): ``info`` then has no ``priv_*``.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from hideseek.env import constants as C
from hideseek.env.adapters.single_agent import OpponentSpec, SingleAgentEnv
from hideseek.env.core import CoreConfig


class HideSeekGymEnv(gym.Env):
    """Single-learner hide-and-seek with the Gymnasium (>= 0.26) API."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        role: Union[int, str] = "seeker",
        opponent: OpponentSpec = "scripted_medium",
        config: Optional[CoreConfig] = None,
        include_privileged: bool = True,
    ) -> None:
        super().__init__()
        self._env = SingleAgentEnv(role, opponent, config)
        self.include_privileged = include_privileged
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(C.OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(C.NUM_ACTIONS)

    def _info(self, step: Any) -> dict[str, Any]:
        info: dict[str, Any] = dict(step.info)
        if self.include_privileged:
            info["priv_state"] = step.priv["priv_state"]
            info["priv_opp_pos"] = step.priv["priv_opp_pos"]
            info["priv_is_occluded"] = step.priv["is_occluded"]
        return info

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> tuple[np.ndarray, dict]:
        """Reset. ``options={"preset": "A"}`` forces a layout."""
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(2**63 - 1))
        step = self._env.reset(seed=seed, preset=(options or {}).get("preset"))
        return step.obs, self._info(step)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Step. ``terminated`` = tag 2; ``truncated`` = time limit without tag 2."""
        step = self._env.step(int(action))
        return step.obs, step.reward, step.is_terminal, step.is_last and not step.is_terminal, self._info(step)
