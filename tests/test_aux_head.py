"""OpponentHead and the auxiliary loss (AGENTS.md §7.3; PATCHES.md points 4, 5, 7)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.nm512_utils import collect, make_agent, models, tiny_config, tools


def test_zero_init_output_is_zero() -> None:
    head = models.OpponentHead(feat_size=40)
    out = head(torch.randn(5, 7, 40))
    assert out.shape == (5, 7, 2)
    assert torch.count_nonzero(out) == 0


def test_burnin_mask() -> None:
    is_first = torch.zeros(2, 64)
    is_first[0, 30] = 1.0  # second episode starts inside the chunk
    is_first[1, 0] = 1.0
    m = models.aux_burnin_mask(is_first, 16)
    row = m[0].tolist()
    assert row[:16] == [0.0] * 16  # chunk start counts as a start even without is_first
    assert row[16:30] == [1.0] * 14
    assert row[30:46] == [0.0] * 16
    assert row[46:] == [1.0] * 18
    assert m[1, :16].sum() == 0 and m[1, 16:].min() == 1


def test_weighted_loss_and_rmse() -> None:
    pred = torch.zeros(1, 20, 2)
    target = torch.zeros(1, 20, 2)
    target[0, :, 0] = 0.1  # 0.75 m error everywhere
    occluded = torch.zeros(1, 20)
    occluded[0, 15:] = 1.0
    is_first = torch.zeros(1, 20)
    loss, mets = models.aux_loss_and_metrics(pred, target, occluded, is_first, burnin=10)
    # masked steps 10..19: 5 visible (w=1), 5 occluded (w=2); same error => loss = 0.01
    assert float(loss) == pytest.approx(0.01)
    assert float(mets["aux_rmse_occ_m"]) == pytest.approx(0.75)
    assert float(mets["aux_rmse_vis_m"]) == pytest.approx(0.75)


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("aux")
    cfg = tiny_config("ours", tmp=tmp)
    cache, _ = collect(cfg, tmp, steps=400)
    import nm512_dreamer

    data = next(nm512_dreamer.make_dataset(cache, cfg))
    return data, cache


def _aux_grads(mode: str, tmp, data):
    cfg = tiny_config(tmp=tmp, aux_mode=mode)
    agent, _ = make_agent(cfg, tmp)
    wm = agent._wm
    head = wm.heads["opponent"]
    with torch.no_grad():  # break the zero init so d(output)/d(feat) != 0
        head.net[-1].weight.normal_(0.0, 0.5)
    wm.requires_grad_(True)
    d = wm.preprocess(data)
    embed = wm.encoder(d)
    post, _ = wm.dynamics.observe(embed, d["action"], d["is_first"])
    x = models.aux_head_input(wm.dynamics, post, "feat", mode)
    loss, _ = models.aux_loss_and_metrics(head(x), d["priv_opp_pos"], d["priv_is_occluded"], d["is_first"], cfg.aux_burnin)
    rssm = [p for p in wm.dynamics.parameters()] + [p for p in wm.encoder.parameters()]
    g_rssm = torch.autograd.grad(loss, rssm, retain_graph=True, allow_unused=True)
    g_head = torch.autograd.grad(loss, list(head.parameters()), allow_unused=True)
    norm = lambda gs: sum(float(g.abs().sum()) for g in gs if g is not None)
    return norm(g_rssm), norm(g_head)


def test_probe_blocks_gradient_grad_mode_passes_it(batch, tmp_path) -> None:
    data, _ = batch
    rssm_probe, head_probe = _aux_grads("probe", tmp_path / "p", data)
    rssm_grad, head_grad = _aux_grads("grad", tmp_path / "g", data)
    assert rssm_probe == 0.0 and head_probe > 0.0
    assert rssm_grad > 0.0 and head_grad > 0.0


@pytest.mark.parametrize("mode", ["off", "probe", "grad"])
def test_world_model_train_step(mode: str, batch, tmp_path) -> None:
    data, _ = batch
    cfg = tiny_config(tmp=tmp_path, aux_mode=mode)
    agent, _ = make_agent(cfg, tmp_path)
    wm = agent._wm
    if mode == "off":
        assert "opponent" not in wm.heads
    else:
        # Registered before the optimizer: its parameters are in the model optimizer.
        opt_ids = {id(p) for g in wm._model_opt._opt.param_groups for p in g["params"]}
        assert all(id(p) in opt_ids for p in wm.heads["opponent"].parameters())
        before = wm.heads["opponent"].net[-1].weight.detach().clone()
    _, _, mets = wm._train(data)
    if mode == "off":
        assert "aux_loss" not in mets
    else:
        for k in ("aux_loss", "aux_rmse_occ_m", "aux_rmse_vis_m"):
            assert k in mets and np.isfinite(float(mets[k]))
        assert not torch.equal(before, wm.heads["opponent"].net[-1].weight)  # the head learns


def test_stoch_input_ablation(batch, tmp_path) -> None:
    data, _ = batch
    cfg = tiny_config(tmp=tmp_path, aux_mode="grad", aux_input="stoch")
    agent, _ = make_agent(cfg, tmp_path)
    assert agent._wm.heads["opponent"].net[0].in_features == cfg.dyn_stoch * cfg.dyn_discrete
    _, _, mets = agent._wm._train(data)
    assert np.isfinite(float(mets["aux_loss"]))


def test_align_episode_starts(batch) -> None:
    _, cache = batch
    for align in (False, True):
        gen = tools.sample_episodes(cache, 40, seed=1, align_episode_starts=align)
        starts = [float(np.asarray(next(gen)["prep_timer"])[0, 0]) for _ in range(20)]
        if align:
            assert all(s == 1.0 for s in starts)  # prep_timer == 1 only at t = 0
        else:
            assert any(s < 1.0 for s in starts)
