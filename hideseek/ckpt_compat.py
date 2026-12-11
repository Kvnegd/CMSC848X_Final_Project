"""Load NM512 agent state dicts whether or not either side used ``torch.compile``.

``torch.compile(module)`` wraps the module in an ``OptimizedModule`` whose state-dict keys gain an
``_orig_mod.`` segment. NM512's ``Dreamer`` compiles ``_wm`` and ``_task_behavior`` when
``config.compile`` is set (the lab default), so a Stage 1 checkpoint holds keys such as
``_wm._orig_mod.encoder...`` and ``_task_behavior._orig_mod._world_model...``. The evaluator and
the Stage 2 frozen opponent build the agent with ``compile=False``, so a plain ``load_state_dict``
fails with missing/unexpected keys. The reverse (an uncompiled checkpoint into a compiled agent)
fails the same way.

:func:`load_agent_state_dict` renames the checkpoint's keys to the target module's own convention and
then loads strictly, so a real architecture mismatch still raises.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

COMPILE_SEGMENT = "_orig_mod."


def canonical_key(key: str) -> str:
    """A state-dict key without any ``_orig_mod.`` segment."""
    return key.replace(COMPILE_SEGMENT, "")


def match_state_dict_keys(state_dict: Mapping[str, Any], target_keys: Iterable[str]) -> dict[str, Any]:
    """``state_dict`` with every key renamed to the matching key of ``target_keys``.

    Keys are matched on their canonical form (no ``_orig_mod.``). A key with no match keeps its
    name, so a strict ``load_state_dict`` still reports it.
    """
    to_target = {canonical_key(k): k for k in target_keys}
    return {to_target.get(canonical_key(k), k): v for k, v in state_dict.items()}


def load_agent_state_dict(module: Any, state_dict: Mapping[str, Any], strict: bool = True) -> Any:
    """``module.load_state_dict`` that accepts compiled and uncompiled checkpoints alike."""
    return module.load_state_dict(match_state_dict_keys(state_dict, module.state_dict().keys()), strict=strict)
