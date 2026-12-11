"""Properties of the filtered opponent belief (dreamer/camgame_filter.py) and the visibility tables."""

import numpy as np
import pytest
import torch

from dreamer.camgame_filter import OFFSETS, FilterBelief, detector_target, geometry_xyth, neighbour_valid
from hideseek.camgame import constants as C
from hideseek.camgame.grid import K_CELLS, N_CELLS, cell_centers, walkable_mask
from hideseek.camgame.maps import pools

LAY = sorted(pools()["train"])[0]


def _setup(n=2, seed=0):
    torch.manual_seed(seed)
    walk = walkable_mask(LAY).ravel().astype(bool)
    idx = np.flatnonzero(walk)
    cen = cell_centers()
    x, y = cen[idx[[100, 900]][:n], 0], cen[idx[[100, 900]][:n], 1]
    geo = geometry_xyth([LAY] * n, x, y, np.zeros(n), C.SEEKER, 9, "cpu")
    fb = FilterBelief(feat_size=8, role=C.SEEKER)
    with torch.no_grad():  # random (not the near-identity init) transition weights
        fb.out.weight.normal_(0, 0.5)
        fb.out.bias.normal_(0, 0.5)
    return fb, geo, walk, idx


def test_transition_conserves_mass_stays_walkable_and_moves_at_most_two_cells():
    fb, geo, walk, idx = _setup()
    b = torch.zeros(2, K_CELLS)
    b[0, idx[100]] = 1.0
    b[1, idx[900]] = 1.0
    with torch.no_grad():
        out = fb.transition(b, torch.randn(2, 8), geo["walk"], geo["valid"])
    assert torch.allclose(out.sum(-1), torch.ones(2), atol=1e-5)
    assert float(out[:, ~torch.as_tensor(walk)].abs().sum()) == 0.0
    for n, src in enumerate((idx[100], idx[900])):
        r0, c0 = divmod(int(src), N_CELLS)
        for k in torch.nonzero(out[n] > 1e-9).flatten().tolist():
            r, c = divmod(k, N_CELLS)
            assert max(abs(r - r0), abs(c - c0)) <= fb.substeps


def test_no_corner_cutting():
    v = neighbour_valid(LAY)
    m = walkable_mask(LAY).reshape(N_CELLS, N_CELLS).astype(bool)
    for k, (dy, dx) in enumerate(OFFSETS):
        if not (dy and dx):
            continue
        r, c = np.nonzero(v[k])
        assert m[r + dy, c].all() and m[r, c + dx].all() and m[r + dy, c + dx].all()


def test_seeing_empty_space_removes_probability():
    fb, geo, walk, idx = _setup()
    prior = geo["walk"] / geo["walk"].sum(-1, keepdim=True)
    det = torch.full((2, fb.n_bins + 1), -30.0)
    det[:, fb.n_bins] = 30.0  # certain: not in view
    post = fb.correct(prior, det, geo["vis"], geo["bins"], geo["walk"])
    vis = geo["vis"] & geo["walk"].bool()
    assert vis.any()
    ratio = (post[vis] / prior[vis]).max()
    assert float(ratio) <= fb.eps + 0.01  # only the floor is left in seen cells
    assert torch.allclose(post.sum(-1), torch.ones(2), atol=1e-5)


def test_detection_moves_mass_into_the_detected_bin():
    fb, geo, walk, idx = _setup()
    prior = geo["walk"] / geo["walk"].sum(-1, keepdim=True)
    vis = geo["vis"][0] & geo["walk"][0].bool()
    cell = int(torch.nonzero(vis).flatten()[len(torch.nonzero(vis)) // 2])
    tgt = detector_target({k: v[:1] for k, v in geo.items()}, torch.tensor([cell]), torch.tensor([1.0]), fb.n_bins)
    det = torch.full((1, fb.n_bins + 1), -30.0)
    det[0, tgt] = 30.0
    post = fb.correct(prior[:1], det, geo["vis"][:1], geo["bins"][:1], geo["walk"][:1])
    in_bin = vis & (geo["bins"][0] == tgt)
    assert float(post[0, in_bin].sum()) > 0.9
    assert float(post[0, cell]) > 20 * float(prior[0, cell])


def test_filter_agent_trains_and_acts_end_to_end():
    """World-model + actor updates and acting with the filtered belief (tiny CPU model, short round)."""
    from dreamer.camgame_agent import CamAgent, load_config
    from hideseek.camgame.bots import make_bot
    from hideseek.camgame.core import CamGameConfig
    from hideseek.camgame.grid import map_image
    from hideseek.camgame.replay import RoundReplay, role_episode
    from hideseek.camgame.rollout import play_round

    rec = play_round(make_bot("scripted_medium", C.SEEKER), make_bot("scripted_medium", C.HIDER), C.DEV_SEED0,
                     CamGameConfig(round_steps=40), images=True)
    for role in (C.SEEKER, C.HIDER):
        torch.manual_seed(0)
        cfg = load_config(["camgame", "tiny_cpu", "filter", "cov_bonus" if role == C.SEEKER else "hider_exposure_r",
                           "recipe_v3"], role=C.ROLE_NAMES[role])
        ag = CamAgent(cfg)
        rb = RoundReplay(2 * 41, 41, seed=0)
        rb.add(role_episode(rec, role))
        rb.add(role_episode(rec, role))
        batch, _ = rb.sample(2, 16)
        m = ag.train_step(batch, world_model=True, actor=True)
        assert np.isfinite(m["belief_ce"]) and np.isfinite(m["detector_ce"]) and np.isfinite(m["actor_entropy"])
        m = ag.train_step(batch, world_model=False, actor=True)
        assert np.isfinite(m["actor_entropy"])
        assert ag._task_behavior.actor.grid_override is None and ag._task_behavior.filter_ctx is None
        state = None
        for t in range(5):
            o = {"image": rec["image"][t:t + 1, role], "pose": rec["obs_pose"][t:t + 1, role], "clock": rec["clock"][t:t + 1],
                 "map": map_image(rec["layout"])[None], "belief_mask": walkable_mask(rec["layout"]).astype(np.float32)[None],
                 "layout": np.array([rec["layout"]]), "is_first": np.array([1.0 if t == 0 else 0.0]), "is_terminal": np.zeros(1)}
            a, state, b = ag.policy(o, state, training=False)
            assert len(state) == 3 and abs(float(b.sum()) - 1.0) < 1e-4
            assert float(b[0, ~walkable_mask(rec["layout"]).ravel().astype(bool)].sum()) < 1e-6
