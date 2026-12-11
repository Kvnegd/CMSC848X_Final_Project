"""A frozen NM512 Dreamer checkpoint as a Stage 2 opponent (AGENTS.md §9, §6.7).

``FrozenDreamerPolicy`` implements the bot ``Policy`` protocol, so it plugs into
``SingleAgentEnv`` like a scripted bot. It acts on its **own** public observation only (the 8 keys
in its ``BotView.obs`` plus the episode flags it tracks itself), keeps its own ``(latent, action)``
state per env, resets it at the start of every episode, chooses ``mode`` actions
(``_policy(..., training=False)``), never trains and stores no replay.

The network weights are loaded once per process and checkpoint (:func:`load_frozen_agent`) and are
shared by every env; each env runs batch-1 inference on them (decision D4 of the pre-launch plan).
"""

from __future__ import annotations

import copy
import importlib.util
import pathlib
import sys
import types
from typing import Any, Optional

import numpy as np

from hideseek.bots.view import BotView
from hideseek.ckpt_compat import load_agent_state_dict
from hideseek.env import constants as C

ROOT = pathlib.Path(__file__).resolve().parents[2]
NM512_DIR = ROOT / "dreamer" / "nm512"

_AGENTS: dict[tuple[str, str, str], Any] = {}  # (checkpoint, role, device) -> frozen agent


def _nm512_dreamer_module() -> types.ModuleType:
    """NM512's ``dreamer.py`` as a module (``Dreamer``, ``make_env``), imported once per process."""
    for p in (str(ROOT / "dreamer"), str(NM512_DIR)):
        if p not in sys.path:
            sys.path.append(p)
    main = sys.modules.get("__main__")
    if main is not None and hasattr(main, "Dreamer") and hasattr(main, "make_env"):
        return main  # inside a dreamer.py training run: reuse it instead of executing it twice
    if "nm512_dreamer" not in sys.modules:
        spec = importlib.util.spec_from_file_location("nm512_dreamer", NM512_DIR / "dreamer.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["nm512_dreamer"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["nm512_dreamer"]


def load_frozen_agent(checkpoint: str | pathlib.Path, base_config: Any, role: str) -> Any:
    """Load (or reuse) a frozen agent for ``role`` from an NM512 checkpoint.

    Args:
        checkpoint: an NM512 checkpoint (``gen{k}_{role}.pt``, ``latest.pt``) holding ``agent_state_dict``.
        base_config: the learner's NM512 config namespace. Checkpoints hold only state dicts, so the
            architecture comes from this config (same method family, AGENTS.md §9). It is copied;
            the copy plays ``role`` against a scripted opponent, without ``torch.compile``. Checkpoints
            saved by a compiled learner (``_orig_mod.`` keys) load too.
        role: ``"seeker"`` or ``"hider"``, the role the checkpoint was trained for.
    """
    import torch

    if role not in C.ROLE_NAMES:
        raise ValueError(f"bad role {role!r}")
    path = str(pathlib.Path(checkpoint).expanduser().resolve())
    key = (path, role, str(base_config.device))
    if key in _AGENTS:
        return _AGENTS[key]
    dreamer = _nm512_dreamer_module()
    cfg = copy.copy(base_config)
    cfg.task = f"hideseek_{role}"
    cfg.opponent = "scripted_medium"  # only to build the observation/action spaces; never stepped
    cfg.compile = False
    cfg.num_actions = C.NUM_ACTIONS
    env = dreamer.make_env(cfg, "eval", 0)  # eval spaces: no privileged keys
    agent = dreamer.Dreamer(env.observation_space, env.action_space, cfg, types.SimpleNamespace(step=0), iter(()))
    agent = agent.to(cfg.device)
    state = torch.load(path, map_location=cfg.device)
    load_agent_state_dict(agent, state["agent_state_dict"])
    agent.requires_grad_(requires_grad=False)
    agent.eval()
    _AGENTS[key] = agent
    return agent


class FrozenDreamerPolicy:
    """One env's view of a frozen agent: per-episode ``(latent, action)`` state, ``mode`` actions."""

    def __init__(self, agent: Any, name: str = "frozen") -> None:
        self.agent = agent
        self.name = name
        self._state: Optional[tuple] = None
        self._first = True
        self._seed = 0
        self._t = 0
        self._fork_devices: Optional[list] = None  # CUDA device of the weights, found on the first act()

    def reset(self, rng: np.random.Generator) -> None:
        """Start a new episode: drop the recurrent state (``is_first`` is sent on the next step).

        The posterior latent is sampled even with ``mode`` actions, so each episode also draws a torch
        seed from the opponent's per-episode RNG: the same episode seed reproduces the opponent, and
        the opponent never consumes the learner's global torch RNG stream.
        """
        self._state = None
        self._first = True
        self._seed = int(rng.integers(2**31 - 1))
        self._t = 0

    def act(self, view: BotView) -> int:
        """Choose an action from the agent's own public observation."""
        import torch

        obs = {k: np.asarray(v, dtype=np.float32)[None] for k, v in view.obs.items()}
        assert not any(k.startswith("priv_") for k in obs), "frozen opponent got privileged keys"
        obs["is_first"] = np.array([self._first])
        obs["is_last"] = np.array([False])
        obs["is_terminal"] = np.array([False])
        if self._fork_devices is None:
            dev = next(self.agent.parameters()).device
            self._fork_devices = [dev.index or 0] if dev.type == "cuda" else []
        with torch.no_grad(), torch.random.fork_rng(devices=self._fork_devices):
            torch.manual_seed(self._seed + self._t)
            out, self._state = self.agent._policy(obs, self._state, training=False)
        self._first = False
        self._t += 1
        return int(torch.argmax(out["action"][0]).item())
