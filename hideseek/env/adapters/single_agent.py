"""SingleAgentEnv: one learning role vs. an opponent policy around HideSeekCore (framework-free).

The opponent acts on its own BotView (its own public observation, own pose, static map), never on
the learner's or anyone's privileged data (AGENTS.md §6.6, §6.7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

import numpy as np

from hideseek.bots.hider_bot import HiderBot
from hideseek.bots.seeker_bot import SeekerBot
from hideseek.bots.view import Policy, RandomPolicy, RandomWalkPolicy, make_bot_view
from hideseek.env import constants as C
from hideseek.env.core import CoreConfig, HideSeekCore

OpponentSpec = Union[str, Policy, Callable[[np.random.Generator], Policy]]


def role_index(role: Union[int, str]) -> int:
    """Map ``"seeker"``/``"hider"`` (or 0/1) to the role index."""
    if isinstance(role, str):
        return C.ROLE_NAMES.index(role)
    if role not in (C.SEEKER, C.HIDER):
        raise ValueError(f"bad role {role!r}")
    return int(role)


def make_opponent(spec: str, opponent_role: int) -> Policy:
    """Build an opponent from a config string.

    Supported: ``scripted_easy|scripted_medium|scripted_hard``, ``random``, ``random_walk``.
    (``ckpt:<path>`` and ``pool:<dir>`` are provided by the Dreamer/self-play code.)
    """
    if spec.startswith("scripted_"):
        difficulty = spec[len("scripted_"):]
        return SeekerBot(difficulty) if opponent_role == C.SEEKER else HiderBot(difficulty)
    if spec == "random":
        return RandomPolicy()
    if spec == "random_walk":
        return RandomWalkPolicy()
    raise ValueError(f"unsupported opponent spec {spec!r}")


@dataclass
class AgentStep:
    """One transition from the learner's point of view.

    Attributes:
        obs: ``float32[28]`` public observation of the learner.
        reward: learner reward.
        is_first / is_last / is_terminal: NM512 episode flags (§3.8).
        priv: PRIVILEGED dict (``priv_opp_pos``, ``is_occluded``, ``priv_state``); training/analysis only.
        info: scalar event flags from the core.
    """

    obs: np.ndarray
    reward: float
    is_first: bool
    is_last: bool
    is_terminal: bool
    priv: dict[str, np.ndarray]
    info: dict[str, Any] = field(default_factory=dict)


class SingleAgentEnv:
    """The learner controls ``role``; the opponent policy controls the other role."""

    def __init__(
        self,
        role: Union[int, str],
        opponent: OpponentSpec = "scripted_medium",
        config: Optional[CoreConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        """
        Args:
            role: the learner's role (``"seeker"`` / ``"hider"`` or 0 / 1).
            opponent: a spec string, a Policy, or a factory ``rng -> Policy`` called every reset
                (e.g. a self-play mixture sampler).
            config: core behaviour flags.
            seed: seeds the stream used by resets without an explicit seed.
        """
        self.role = role_index(role)
        self.opp_role = 1 - self.role
        self.core = HideSeekCore(config)
        self._stream = np.random.default_rng(seed)
        if isinstance(opponent, str):
            fixed = make_opponent(opponent, self.opp_role)
            self._opp_factory: Callable[[np.random.Generator], Policy] = lambda _rng: fixed
        elif callable(opponent) and not hasattr(opponent, "act"):
            self._opp_factory = opponent  # type: ignore[assignment]
        else:
            self._opp_factory = lambda _rng, _p=opponent: _p  # type: ignore[misc]
        self.opponent: Optional[Policy] = None
        self._opp_rng = np.random.default_rng(0)

    def reset(self, seed: Optional[int] = None, preset: Optional[str] = None) -> AgentStep:
        """Start an episode. A given ``seed`` fixes the layout, spawns and the opponent's randomness."""
        if seed is None:
            seed = int(self._stream.integers(2**63 - 1))
        core_ss, opp_ss = np.random.SeedSequence(seed).spawn(2)
        obs = self.core.reset(seed=int(core_ss.generate_state(1, dtype=np.uint64)[0]), preset=preset)
        self._opp_rng = np.random.default_rng(opp_ss)
        self.opponent = self._opp_factory(self._opp_rng)
        self.opponent.reset(self._opp_rng)
        return AgentStep(obs[self.role], 0.0, True, False, False, self.core.privileged(self.role))

    def step(self, action: int) -> AgentStep:
        """Advance one step with the learner's ``action`` and the opponent's own choice."""
        assert self.opponent is not None, "call reset() first"
        opp_action = self.opponent.act(make_bot_view(self.core, self.opp_role, self._opp_rng))
        acts = [0, 0]
        acts[self.role] = int(action)
        acts[self.opp_role] = int(opp_action)
        out = self.core.step(acts[0], acts[1])
        return AgentStep(
            obs=out.obs[self.role],
            reward=float(out.reward[self.role]),
            is_first=False,
            is_last=out.is_last,
            is_terminal=out.is_terminal,
            priv=self.core.privileged(self.role),
            info=out.info,
        )
