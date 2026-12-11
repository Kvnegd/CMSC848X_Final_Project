"""Patch point 8: init_from warm-start loads weights only (fresh optimizer, fresh step counter)."""

from __future__ import annotations

import collections

import torch

from tests.nm512_utils import collect, load_nm512_dreamer, make_envs, tiny_config, tools


def _optim_state_sizes(agent) -> dict:
    return {k: len(v["state"]) for k, v in tools.recursively_collect_optim_state_dict(agent).items()}


def test_init_from_loads_weights_only(tmp_path) -> None:
    dreamer = load_nm512_dreamer()
    src_dir = tmp_path / "src"
    cfg = tiny_config("ours", tmp=src_dir)
    cache, logger = collect(cfg, src_dir, steps=300)
    env = make_envs(cfg, "train", 1)[0]
    logger.step = 300
    src = dreamer._build_agent(cfg, logger, cache, [env], src_dir)
    src._train(next(src._dataset))  # optimizers now have state
    assert all(n > 0 for n in _optim_state_sizes(src).values())
    ckpt = src_dir / "gen0_seeker.pt"
    torch.save({"agent_state_dict": src.state_dict(),
                "optims_state_dict": tools.recursively_collect_optim_state_dict(src)}, ckpt)

    dst_dir = tmp_path / "dst"
    cfg2 = tiny_config("ours", tmp=dst_dir, init_from=str(ckpt), prefill_policy="agent", pretrain=0)
    logger2 = tools.Logger(dst_dir, 0)
    dst = dreamer._build_agent(cfg2, logger2, collections.OrderedDict(), [env], dst_dir)

    src_sd, dst_sd = src.state_dict(), dst.state_dict()
    assert src_sd.keys() == dst_sd.keys()
    assert all(torch.equal(src_sd[k], dst_sd[k]) for k in src_sd)  # identical weights
    assert all(n == 0 for n in _optim_state_sizes(dst).values())  # no optimizer carry-over
    assert dst._step == 0 and dst._update_count == 0  # no step-counter carry-over
    assert dst._should_pretrain._once  # configured pretrain count (here 0) still applies


def test_latest_pt_takes_precedence_over_init_from(tmp_path) -> None:
    dreamer = load_nm512_dreamer()
    cfg = tiny_config("ours", tmp=tmp_path)
    cache, logger = collect(cfg, tmp_path, steps=200)
    env = make_envs(cfg, "train", 1)[0]
    a = dreamer._build_agent(cfg, logger, cache, [env], tmp_path)
    with torch.no_grad():
        next(a._wm.heads["opponent"].parameters()).add_(1.0)
    torch.save({"agent_state_dict": a.state_dict(),
                "optims_state_dict": tools.recursively_collect_optim_state_dict(a)}, tmp_path / "latest.pt")
    cfg.init_from = str(tmp_path / "does_not_exist.pt")  # would raise if it were used
    b = dreamer._build_agent(cfg, logger, cache, [env], tmp_path)
    assert torch.equal(next(b._wm.heads["opponent"].parameters()), next(a._wm.heads["opponent"].parameters()))
    assert not b._should_pretrain._once  # resume skips pretraining, as upstream


def test_main_refuses_to_overwrite_a_gen_checkpoint(tmp_path) -> None:
    """Patch point 8 (f): a logdir that already holds its save_gen file is finished; main refuses before training."""
    import pytest

    dreamer = load_nm512_dreamer()
    logdir = tmp_path / "run"
    logdir.mkdir()
    (logdir / "gen0_seeker.pt").write_bytes(b"keep me")
    cfg = tiny_config("ours", tmp=logdir, save_gen="gen0_seeker")
    cfg.logdir = str(logdir)
    with pytest.raises(FileExistsError):
        dreamer.main(cfg)
    assert (logdir / "gen0_seeker.pt").read_bytes() == b"keep me"
    assert not (logdir / "run_meta.json").exists()
