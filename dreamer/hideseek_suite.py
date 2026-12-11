"""NM512 glue for task ``hideseek_<role>`` (AGENTS.md §7.2, patch point 3).

``dreamer/nm512/dreamer.py:make_env`` calls :func:`make_env` for suite ``hideseek`` and then
applies NM512's own ``OneHotAction``, ``TimeLimit``, ``SelectAction`` and ``UUID`` wrappers.

Leakage (AGENTS.md §6.4): training envs emit ``priv_opp_pos`` / ``priv_is_occluded`` for the
auxiliary loss. Evaluation envs (any mode without "train") strip every ``priv_*`` key.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any, Iterable

from hideseek.env import constants as C
from hideseek.env.adapters.nm512_env import HideSeekNM512

ROOT = pathlib.Path(__file__).resolve().parents[1]
NM512_DIR = ROOT / "dreamer" / "nm512"
EVAL_SEED_OFFSET = 100_000  # keeps eval env streams disjoint from training env streams


def make_env(task: str, config: Any, mode: str, id: int) -> HideSeekNM512:
    """Build the raw hide-and-seek env for NM512.

    Args:
        task: ``"seeker"`` or ``"hider"`` (the part after ``hideseek_``).
        config: the NM512 config namespace (uses ``seed`` and ``opponent``: a scripted spec,
            ``ckpt:<path>`` or ``pool:<dir>``; frozen opponents take their architecture from it).
        mode: ``"train"`` or ``"eval"``; only training envs carry privileged keys.
        id: env index (added to the seed).
    """
    if task not in C.ROLE_NAMES:
        raise ValueError(f"unknown hideseek task {task!r}; expected hideseek_seeker or hideseek_hider")
    opponent = getattr(config, "opponent", "scripted_medium")
    if opponent.startswith(("ckpt:", "pool:")):
        # Stage 2 (AGENTS.md §9): a frozen Dreamer opponent, or the per-episode 50/30/20 mixture.
        from hideseek.selfplay.opponent_pool import make_opponent_factory

        opponent = make_opponent_factory(opponent, 1 - C.ROLE_NAMES.index(task), config)
    train = "train" in mode
    seed = int(config.seed) + int(id) + (0 if train else EVAL_SEED_OFFSET)
    return HideSeekNM512(role=task, opponent=opponent, seed=seed, include_privileged=train)


def load_config(names: Iterable[str], **overrides: Any):
    """Build an NM512 config namespace the way ``dreamer.py``'s ``__main__`` does.

    It merges NM512 ``defaults``, then each named block from NM512's ``configs.yaml`` or
    ``configs/hideseek.yaml``, then ``overrides``, and coerces values with ``tools.args_type``.
    Used by tests and tooling; training goes through ``dreamer.py``.
    """
    import argparse

    import ruamel.yaml as yaml

    if str(NM512_DIR) not in sys.path:
        sys.path.append(str(NM512_DIR))
    import tools  # NM512's tools.py

    configs = yaml.safe_load((NM512_DIR / "configs.yaml").read_text())
    configs.update(yaml.safe_load((ROOT / "configs" / "hideseek.yaml").read_text()))

    def recursive_update(base: dict, update: dict) -> None:
        for key, value in update.items():
            if isinstance(value, dict) and key in base:
                recursive_update(base[key], value)
            else:
                base[key] = value

    merged: dict = {}
    for name in ["defaults", *names]:
        recursive_update(merged, configs[name])
    recursive_update(merged, overrides)
    return argparse.Namespace(**{k: tools.args_type(v)(v) for k, v in merged.items()})
