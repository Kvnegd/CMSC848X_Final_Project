"""Stage 2 opponent specs ``ckpt:<path>`` and ``pool:<dir>`` (AGENTS.md §9).

``pool:<dir>`` reads every ``gen{k}_{role}.pt`` of the opponent's role in ``<dir>`` once, when the
env is built, so the mixture is fixed within a phase. Each episode samples one opponent with the
env's per-episode opponent RNG (so a seed reproduces the choice):

* 50%: the latest generation (largest k),
* 30%: uniform over the older generations,
* 20%: the scripted bot (``scripted_medium``).

With a single generation the older share goes to the latest one (80/20, decision D3). Frozen
opponents see only their own public observation (:class:`FrozenDreamerPolicy`); the learner's
privileged keys never reach them, and theirs never reach the learner (AGENTS.md §6.7).
"""

from __future__ import annotations

import collections
import pathlib
import re
from typing import Any, Callable

import numpy as np

from hideseek.bots.view import Policy
from hideseek.env import constants as C
from hideseek.env.adapters.single_agent import make_opponent
from hideseek.selfplay.frozen_opponent import FrozenDreamerPolicy, load_frozen_agent

GEN_RE = re.compile(r"^gen(\d+)_(seeker|hider)\.pt$")
P_LATEST, P_OLDER, P_SCRIPTED = 0.5, 0.3, 0.2
SCRIPTED_SPEC = "scripted_medium"


def find_generations(pool_dir: str | pathlib.Path, role: str) -> dict[int, pathlib.Path]:
    """``{k: path}`` for every ``gen{k}_{role}.pt`` in ``pool_dir``."""
    out = {}
    for p in sorted(pathlib.Path(pool_dir).expanduser().glob(f"gen*_{role}.pt")):
        m = GEN_RE.match(p.name)
        if m and m.group(2) == role:
            out[int(m.group(1))] = p
    return out


def mixture_weights(n_gens: int) -> tuple[float, float, float]:
    """(latest, older, scripted) probabilities for a pool with ``n_gens`` generations."""
    if n_gens < 1:
        raise ValueError("an opponent pool needs at least one generation")
    if n_gens == 1:
        return (P_LATEST + P_OLDER, 0.0, P_SCRIPTED)
    return (P_LATEST, P_OLDER, P_SCRIPTED)


class OpponentPool:
    """Per-episode opponent factory for ``SingleAgentEnv`` (``rng -> Policy``)."""

    def __init__(self, pool_dir: str | pathlib.Path, opp_role: int, config: Any,
                 loader: Callable[[pathlib.Path, Any, str], Any] = load_frozen_agent) -> None:
        """
        Args:
            pool_dir: directory with ``gen{k}_{role}.pt`` files (both roles may be present).
            opp_role: the opponent's role index; only its generations are used.
            config: the learner's NM512 config (architecture for the frozen agents).
            loader: ``(checkpoint, config, role) -> agent``; replaceable in tests.
        """
        self.role_name = C.ROLE_NAMES[opp_role]
        self.opp_role = opp_role
        self.gens = find_generations(pool_dir, self.role_name)
        self.weights = mixture_weights(len(self.gens))
        ks = sorted(self.gens)
        self.latest, self.older = ks[-1], ks[:-1]
        self._config, self._loader = config, loader
        self._agents: dict[int, Any] = {}
        self.counts: collections.Counter = collections.Counter()

    def _frozen(self, k: int) -> Policy:
        if k not in self._agents:
            self._agents[k] = self._loader(self.gens[k], self._config, self.role_name)
        return FrozenDreamerPolicy(self._agents[k], name=f"gen{k}")

    def __call__(self, rng: np.random.Generator) -> Policy:
        u = float(rng.random())
        p_latest, p_older, _ = self.weights
        if u < p_latest:
            choice: Any = self.latest
        elif u < p_latest + p_older:
            choice = self.older[int(rng.integers(len(self.older)))]
        else:
            choice = SCRIPTED_SPEC
        self.counts[choice] += 1
        if choice == SCRIPTED_SPEC:
            return make_opponent(SCRIPTED_SPEC, self.opp_role)
        return self._frozen(choice)


def make_opponent_factory(spec: str, opp_role: int, config: Any) -> Callable[[np.random.Generator], Policy]:
    """Resolve ``ckpt:<path>`` (always that checkpoint) or ``pool:<dir>`` (the 50/30/20 mixture)."""
    kind, _, path = spec.partition(":")
    if kind == "pool":
        return OpponentPool(path, opp_role, config)
    if kind == "ckpt":
        agent = load_frozen_agent(path, config, C.ROLE_NAMES[opp_role])
        return lambda _rng: FrozenDreamerPolicy(agent, name=pathlib.Path(path).stem)
    raise ValueError(f"not a self-play opponent spec: {spec!r}")
