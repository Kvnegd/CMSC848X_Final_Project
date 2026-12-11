"""Checkpoints saved with torch.compile (``_orig_mod.`` keys) load into uncompiled agents and vice versa.

Stage 1 on the lab A6000s runs with ``compile: True``; the evaluator, mind's-eye videos and the Stage 2
frozen opponent build the agent with ``compile=False`` (hideseek/ckpt_compat.py).
"""

from __future__ import annotations

import collections

import pytest
import torch
from torch import nn

from hideseek.ckpt_compat import canonical_key, load_agent_state_dict, match_state_dict_keys
from tests.nm512_utils import load_nm512_dreamer, make_agent, tiny_config, tools


def _compile_or_skip(module: nn.Module) -> nn.Module:
    """``torch.compile`` only wraps here (no forward pass, so nothing is compiled); skip where unsupported."""
    try:
        return torch.compile(module)
    except RuntimeError as e:  # e.g. Windows with torch 2.4
        pytest.skip(f"torch.compile unavailable: {e}")


class _Inner(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 2)


class _Behavior(nn.Module):
    def __init__(self, wm: nn.Module) -> None:
        super().__init__()
        self._world_model = wm  # shared submodule, as NM512's ImagBehavior
        self.head = nn.Linear(2, 1)


class _Agent(nn.Module):
    """The NM512 Dreamer layout: compiled _wm and _task_behavior; _expl_behavior is the same object."""

    def __init__(self, compile: bool) -> None:
        super().__init__()
        self._wm = _Inner()
        self._task_behavior = _Behavior(self._wm)
        if compile:
            self._wm = _compile_or_skip(self._wm)
            self._task_behavior = _compile_or_skip(self._task_behavior)
        self._expl_behavior = self._task_behavior


def test_canonical_key() -> None:
    assert canonical_key("_task_behavior._orig_mod._world_model.lin.weight") == "_task_behavior._world_model.lin.weight"
    assert canonical_key("_wm.lin.bias") == "_wm.lin.bias"


@pytest.mark.parametrize("src_compiled,dst_compiled", [(True, False), (False, True), (True, True), (False, False)])
def test_toy_agent_loads_across_compile(src_compiled: bool, dst_compiled: bool) -> None:
    torch.manual_seed(0)
    src, dst = _Agent(src_compiled), _Agent(dst_compiled)
    sd = src.state_dict()
    if src_compiled != dst_compiled:
        with pytest.raises(RuntimeError, match="Missing key"):  # the bug: a plain strict load fails
            dst.load_state_dict(sd)
    load_agent_state_dict(dst, sd)
    got = {canonical_key(k): v for k, v in dst.state_dict().items()}
    want = {canonical_key(k): v for k, v in sd.items()}
    assert got.keys() == want.keys() and all(torch.equal(got[k], want[k]) for k in want)


def test_real_mismatch_still_raises() -> None:
    dst = _Agent(False)
    sd = dict(dst.state_dict())
    sd["_wm.extra.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        load_agent_state_dict(dst, sd)
    assert match_state_dict_keys({"x._orig_mod.y": 1}, ["a.b"]) == {"x._orig_mod.y": 1}  # unmatched keeps its name


# ------------------------------------------------------------------------------ the real NM512 agent
def _save(agent, path) -> None:
    torch.save({"agent_state_dict": agent.state_dict(),
                "optims_state_dict": tools.recursively_collect_optim_state_dict(agent)}, path)


def _canon_sd(agent) -> dict:
    return {canonical_key(k): v for k, v in agent.state_dict().items()}


def _assert_same_weights(a, b) -> None:
    sa, sb = _canon_sd(a), _canon_sd(b)
    assert sa.keys() == sb.keys()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)


def _compiled_agent_or_skip(tmp):
    cfg = tiny_config("ours", tmp=tmp, compile=True)
    agent, env = make_agent(cfg, tmp)
    if not any("_orig_mod." in k for k in agent.state_dict()):
        pytest.skip("Dreamer does not compile here (Windows)")
    return agent, env


@pytest.fixture
def compiled_ckpt(tmp_path):
    """A tiny NM512 agent built with compile=True, saved the way dreamer.py saves gen0_<role>.pt."""
    agent, _ = _compiled_agent_or_skip(tmp_path)
    with torch.no_grad():
        agent._wm.heads["opponent"].net[-1].weight.normal_(0, 0.1)  # distinguishable from a fresh init
    path = tmp_path / "gen0_seeker.pt"
    _save(agent, path)
    return path, agent


def test_evaluator_loads_a_compiled_checkpoint(compiled_ckpt) -> None:
    """evaluate.py load_dreamer_agent (also used by crossplay.py and minds_eye.py record)."""
    from hideseek.eval.evaluate import load_dreamer_agent
    from tests.test_evaluate import TINY

    path, src = compiled_ckpt
    agent = load_dreamer_agent(str(path), ["hideseek", "ours"], "seeker", "cpu", **TINY)
    assert not any("_orig_mod." in k for k in agent.state_dict())
    _assert_same_weights(agent, src)


def test_frozen_opponent_loads_a_compiled_checkpoint(compiled_ckpt, tmp_path) -> None:
    """Stage 2 pool:/ckpt: opponents (FrozenDreamerPolicy via load_frozen_agent)."""
    from hideseek.selfplay import frozen_opponent as fo

    path, src = compiled_ckpt
    fo._AGENTS.clear()
    try:
        agent = fo.load_frozen_agent(path, tiny_config("ours", tmp=tmp_path / "learner"), "seeker")
        _assert_same_weights(agent, src)
    finally:
        fo._AGENTS.clear()


@pytest.mark.parametrize("src_compile", [True, False])
def test_init_from_across_compile(tmp_path, src_compile: bool) -> None:
    """Stage 2 warm start (patch 8 h): a compiled gen0 into an uncompiled agent, and the reverse."""
    dreamer = load_nm512_dreamer()
    if src_compile:
        src, env = _compiled_agent_or_skip(tmp_path / "src")
    else:
        _compiled_agent_or_skip(tmp_path / "probe")  # the destination must be able to compile
        src, env = make_agent(tiny_config("ours", tmp=tmp_path / "src"), tmp_path / "src")
    ckpt = tmp_path / "gen0_seeker.pt"
    _save(src, ckpt)
    dst_dir = tmp_path / "dst"
    cfg = tiny_config("ours", tmp=dst_dir, compile=not src_compile, init_from=str(ckpt), pretrain=0)
    dst = dreamer._build_agent(cfg, tools.Logger(dst_dir, 0), collections.OrderedDict(), [env], dst_dir)
    assert any("_orig_mod." in k for k in dst.state_dict()) == (not src_compile)
    _assert_same_weights(dst, src)
