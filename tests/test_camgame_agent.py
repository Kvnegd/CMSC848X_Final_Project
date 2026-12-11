"""Camera-game agent: information leakage, encoder inputs, matched actor arms (docs/CAMGAME.md)."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from dreamer.camgame_agent import CamAgent, load_config
from hideseek.camgame import constants as C
from hideseek.camgame.bots import make_bot
from hideseek.camgame.core import CamGameConfig
from hideseek.camgame.grid import walkable_index
from hideseek.camgame.replay import RoundReplay, role_episode
from hideseek.camgame.rollout import play_round


@pytest.fixture(scope="module")
def rec() -> dict:
    return play_round(make_bot("scripted_medium", C.SEEKER), make_bot("scripted_medium", C.HIDER), C.DEV_SEED0,
                      CamGameConfig(round_steps=40), images=True)


def make_agent(mode: str = "belief", seed: int = 0) -> CamAgent:
    torch.manual_seed(seed)
    return CamAgent(load_config(["camgame", "tiny_cpu"], actor_input=mode))


def obs_at(rec: dict, t: int, role: int, extra: dict | None = None) -> dict:
    from hideseek.camgame.grid import map_image, walkable_mask

    o = {
        "image": rec["image"][t:t + 1, role], "pose": rec["obs_pose"][t:t + 1, role], "clock": rec["clock"][t:t + 1],
        "map": map_image(rec["layout"])[None], "belief_mask": walkable_mask(rec["layout"]).astype(np.float32)[None],
        "is_first": np.array([1.0 if t == 0 else 0.0]), "is_terminal": np.zeros(1),
    }
    o.update(extra or {})
    return o


def run_policy(agent: CamAgent, rec: dict, role: int, extra_fn=None, seed: int = 123) -> tuple[list, list]:
    torch.manual_seed(seed)
    state, acts, beliefs = None, [], []
    for t in range(len(rec["tag"])):
        a, state, b = agent.policy(obs_at(rec, t, role, extra_fn(t) if extra_fn else None), state, training=True)
        acts.append(int(a[0]))
        beliefs.append(b[0])
    return acts, beliefs


def test_encoder_reads_only_public_keys() -> None:
    ag = make_agent()
    assert set(ag._wm.encoder.cnn_shapes) == {"image", "map"}
    assert set(ag._wm.encoder.mlp_shapes) == {"pose", "clock"}


@pytest.mark.parametrize("mode", ["belief", "prior"])
def test_hidden_labels_do_not_change_beliefs_or_actions(rec: dict, mode: str) -> None:
    """Fixed public inputs and random seeds: real, altered, NaN or deleted hidden labels at inference
    give identical predicted beliefs and actions."""
    ag = make_agent(mode)
    base_a, base_b = run_policy(ag, rec, C.SEEKER)
    real = lambda t: {"priv_opp_cell": rec["opp_cell"][t:t + 1, 0].astype(np.float32),  # noqa: E731
                      "priv_in_view": rec["in_view"][t:t + 1, 0].astype(np.float32)}
    nan = lambda t: {"priv_opp_cell": np.full(1, np.nan, np.float32), "priv_in_view": np.full(1, np.nan, np.float32),  # noqa: E731
                     "priv_opp_pos": np.full((1, 2), np.nan, np.float32)}
    shuffled = lambda t: {"priv_opp_cell": np.array([float((t * 37) % 700)], np.float32)}  # noqa: E731
    for fn in (real, nan, shuffled):
        a, b = run_policy(ag, rec, C.SEEKER, fn)
        assert a == base_a
        assert all(np.array_equal(x, y) for x, y in zip(b, base_b))


def test_prior_arm_reads_a_constant_grid_and_belief_arm_reads_the_head(rec: dict) -> None:
    import torch as T

    from hideseek.camgame.grid import walkable_mask

    feat = T.randn(5, make_agent()._wm.feat_size)
    mask = T.as_tensor(walkable_mask(rec["layout"]).astype(np.float32))[None].expand(5, -1)
    k = int(mask[0].sum())
    pri = make_agent("prior")._task_behavior.actor
    pri.mask = mask
    g = pri.grid_input(feat)
    assert T.allclose(g.sum(-1), T.ones(5)) and T.allclose(g[mask > 0], T.full_like(g[mask > 0], 1.0 / k))
    assert (g[mask == 0] == 0).all()
    bel_agent = make_agent("belief")
    with T.no_grad():
        for p in bel_agent._wm.heads["belief"].parameters():
            p.normal_(0, 0.1)
    act = bel_agent._task_behavior.actor
    act.mask = mask
    gb = act.grid_input(feat)
    assert T.allclose(gb, T.softmax(bel_agent._wm.belief_logits(feat, mask), -1))
    assert (gb[mask == 0] < 1e-6).all(), "no belief mass on walls or outside the map"
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert n(pri) == n(act)


def test_belief_head_is_not_an_actor_parameter() -> None:
    ag = make_agent("belief")
    head_ids = {id(p) for p in ag._wm.heads["belief"].parameters()}
    assert not head_ids & {id(p) for p in ag._task_behavior.actor.parameters()}


def test_actor_only_update_keeps_world_model_and_belief_frozen(rec: dict) -> None:
    ag = make_agent("belief")
    rb = RoundReplay(4 * 41, 41, seed=0)
    rb.add(role_episode(rec, C.SEEKER))
    batch, _ = rb.sample(2, 16)
    wm_before = copy.deepcopy(ag._wm.state_dict())
    actor_before = copy.deepcopy(ag._task_behavior.actor.state_dict())
    ag.train_step(batch, world_model=False, actor=True)
    for k, v in ag._wm.state_dict().items():
        assert torch.equal(v, wm_before[k]), k
    assert any(not torch.equal(v, actor_before[k]) for k, v in ag._task_behavior.actor.state_dict().items())


def test_world_model_update_trains_the_belief(rec: dict) -> None:
    ag = make_agent("belief")
    rb = RoundReplay(4 * 41, 41, seed=0)
    rb.add(role_episode(rec, C.SEEKER))
    batch, _ = rb.sample(2, 16)
    before = copy.deepcopy(ag._wm.heads["belief"].state_dict())
    m = ag.train_step(batch, world_model=True, actor=False)
    assert "belief_ce" in m and np.isfinite(m["belief_ce"])
    assert any(not torch.equal(v, before[k]) for k, v in ag._wm.heads["belief"].state_dict().items())


def test_arms_start_from_identical_actor_weights() -> None:
    """Same seed -> the belief and prior arms start with identical actor and critic weights (only the
    grid they read differs), as scripts/camgame/train_arms.py relies on."""
    agents = {}
    for arm in ("belief", "prior"):
        torch.manual_seed(0)
        agents[arm] = CamAgent(load_config(["camgame", "tiny_cpu", f"arm_{arm}"]))
    for part in ("actor", "value"):
        a = getattr(agents["belief"]._task_behavior, part).state_dict()
        b = getattr(agents["prior"]._task_behavior, part).state_dict()
        assert a.keys() == b.keys()
        assert all(torch.equal(a[k], b[k]) for k in a), part
    assert agents["belief"]._task_behavior.actor.input_mode == "belief"
    assert agents["prior"]._task_behavior.actor.input_mode == "prior"
