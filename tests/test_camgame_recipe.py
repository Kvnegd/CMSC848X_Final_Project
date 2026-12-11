"""Actor-critic recipe switches (finite horizon, start burn-in, replay coverage) and information flow in training."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from dreamer.camgame_agent import CamAgent, load_config
from hideseek.camgame import constants as C
from hideseek.camgame.bots import make_bot
from hideseek.camgame.core import CamGameConfig
from hideseek.camgame.replay import RoundReplay, role_episode
from hideseek.camgame.rollout import play_round


@pytest.fixture(scope="module")
def batch() -> dict:
    rec = play_round(make_bot("scripted_medium", C.SEEKER), make_bot("scripted_medium", C.HIDER), C.DEV_SEED0,
                     CamGameConfig(round_steps=40), images=True)
    rb = RoundReplay(4 * 41, 41, seed=0)
    rb.add(role_episode(rec, C.SEEKER))
    return rb.sample(2, 16)[0]


def agent(*blocks: str, seed: int = 0) -> CamAgent:
    torch.manual_seed(seed)
    return CamAgent(load_config(["camgame", "tiny_cpu", *blocks]))


def _imagined(ag: CamAgent, batch: dict):
    with torch.no_grad():
        data = ag._wm.preprocess({k: v for k, v in batch.items() if k != "layout"})
        post, _ = ag._wm.dynamics.observe(ag._wm.encoder(data), data["action"], data["is_first"])
        B, T = batch["is_first"].shape
        ag._task_behavior.actor.mask = torch.as_tensor(batch["belief_mask"]).expand(B, T, -1).reshape(B * T, -1)
        feat, state, _ = ag._task_behavior._imagine(post, ag._task_behavior.actor, 6)
    return feat, state, B * T


def test_finite_horizon_cuts_returns_at_the_end_of_the_round(batch) -> None:
    ag = agent()
    beh = ag._task_behavior
    feat, state, n = _imagined(ag, batch)
    reward = torch.ones(feat.shape[0], n, 1)
    with torch.no_grad():
        beh.steps_left = None
        t_inf, w_inf, _ = beh._compute_target(feat, state, reward)
        beh.steps_left = torch.full((n,), 100.0)  # the end is beyond the horizon: same as no cut
        t_far, w_far, _ = beh._compute_target(feat, state, reward)
        assert torch.allclose(torch.stack(t_far), torch.stack(t_inf)) and torch.allclose(w_far, w_inf)
        beh.steps_left = torch.zeros(n)  # every start is the final state: nothing more to earn
        t0, w0, _ = beh._compute_target(feat, state, reward)
        assert torch.stack(t0).abs().max() == 0 and (w0[1:] == 0).all()
        k = 2
        beh.steps_left = torch.full((n,), float(k))
        tk, wk, _ = beh._compute_target(feat, state, reward)
        tk = torch.stack(tk)  # [starts, time, 1] (weights are [time, starts, 1])
        assert (wk[k + 1:] == 0).all() and (wk[:k + 1] > 0).all()
        assert tk[:, k:].abs().max() == 0, "no return after the final state"
        assert torch.allclose(tk[:, k - 1], torch.ones_like(tk[:, k - 1])), "the reward for arriving at the final state still counts"


def test_actor_burnin_leaves_out_memoryless_starts_and_flags_change_the_update(batch) -> None:
    base, fixed = agent(), agent("recipe_v2")
    m0 = base.train_step(batch, world_model=False, actor=True)
    m1 = fixed.train_step(batch, world_model=False, actor=True)
    B, T = batch["is_first"].shape
    assert m0["imag_starts"] == B * T
    assert m1["imag_starts"] == B * (T - 8)  # the sampled chunks start mid-round: first 8 steps left out
    assert fixed._task_behavior.steps_left is not None and base._task_behavior.steps_left is None


def test_actor_training_never_reads_privileged_keys(batch) -> None:
    """Actor-critic updates (frozen world model, as in the arms) are identical whatever the replay's hidden labels."""
    altered = copy.deepcopy(batch)
    altered["priv_opp_cell"] = np.random.default_rng(0).integers(0, 2000, altered["priv_opp_cell"].shape).astype(np.float32)
    altered["priv_in_view"] = np.full_like(altered["priv_in_view"], np.nan)
    outs = []
    for b in (batch, altered):
        ag = agent("recipe_v2", "arm_belief", seed=3)
        torch.manual_seed(7)
        ag.train_step(b, world_model=False, actor=True)
        outs.append({k: v.clone() for k, v in ag._task_behavior.state_dict().items()})
    assert all(torch.equal(outs[0][k], outs[1][k]) for k in outs[0])


def _synthetic_round(T1: int = 451) -> dict:
    t = np.arange(T1)
    return {"image": np.zeros((T1, 64, 64, 3), np.uint8), "pose": np.zeros((T1, 4), np.float32),
            "clock": np.stack([(T1 - 1 - t) / (T1 - 1), np.zeros(T1)], -1).astype(np.float32),
            "action": np.zeros(T1, np.int16), "reward": np.zeros(T1, np.float32),
            "priv_opp_cell": np.zeros(T1, np.int16), "priv_in_view": np.zeros(T1, bool), "priv_exposed": np.zeros(T1, bool), "layout": "G0"}


def test_uniform_step_coverage_through_the_sampler() -> None:
    rb = RoundReplay(1, 451, seed=0)
    rb.add(_synthetic_round())
    share = {}
    for mode in ("chunk", "uniform_step"):
        steps = []
        for _ in range(200):
            b, _ = rb.sample(16, 64, coverage=mode)
            t = np.rint((1.0 - b["clock"][:, :, 0]) * 450).astype(int)  # step index of every sampled state
            assert (np.diff(t, axis=1) == 1).all() and t.min() >= 0 and t.max() <= 450  # contiguous, inside the round
            steps.append(t.ravel())
        c = np.bincount(np.concatenate(steps), minlength=451)
        share[mode] = c[:63].sum() / c.sum()
    assert share["chunk"] < 0.09 and share["uniform_step"] > 0.12  # first 12.6 s; a uniform share is 0.14
    with pytest.raises(ValueError):
        rb.sample(2, 16, coverage="nope")


def test_matched_pair_shares_one_world_model_and_starts_identical(batch, tmp_path) -> None:
    """train_matched.build_pair: one world model object for both arms, loaded from the tracker; identical initial
    actors; a world-model update changes both arms' beliefs; an actor update changes only that arm's actor."""
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location("train_matched", pathlib.Path(__file__).resolve().parents[1] / "scripts/camgame/train_matched.py")
    tm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tm)
    tracker = agent(seed=5)
    tracker.save(tmp_path / "tracker.pt", {"role": "seeker"})
    pair = tm.build_pair(["camgame", "tiny_cpu", "recipe_v2"], 0, tmp_path / "tracker.pt")
    b, p = pair["belief"], pair["prior"]
    assert p._wm is b._wm and p._task_behavior._world_model is b._wm and p._task_behavior.actor._belief_head[0] is b._wm.heads["belief"]
    assert b.world_model_digest() == tracker.world_model_digest()
    assert b._task_behavior.actor.input_mode == "belief" and p._task_behavior.actor.input_mode == "prior"
    for part in ("actor", "value"):
        sa, sb = getattr(b._task_behavior, part).state_dict(), getattr(p._task_behavior, part).state_dict()
        assert all(torch.equal(sa[k], sb[k]) for k in sa)
    before = b.world_model_digest()
    b.train_step(batch, world_model=True, actor=False)
    assert b.world_model_digest() == p.world_model_digest() != before
    actor_b = copy.deepcopy(b._task_behavior.actor.state_dict())
    p.train_step(batch, world_model=False, actor=True)
    assert all(torch.equal(v, actor_b[k]) for k, v in b._task_behavior.actor.state_dict().items())
    assert b.world_model_digest() == p.world_model_digest()


def test_coverage_bonus_first_visits_cap_and_history() -> None:
    from dreamer.camgame_agent import coverage_bonus
    from hideseek.camgame.replay import COVER_CELLS, cover_cell, visitation

    # positions (m): start in one cell, move through two new cells, back to the start cell, then a third new cell
    path = np.array([[-11.0, -11.0], [-9.0, -11.0], [-9.0, -11.0], [-7.0, -11.0], [-11.0, -11.0], [-5.0, -11.0]])
    xy = torch.as_tensor(path, dtype=torch.float32)[:, None, :]  # [H, 1, 2]
    v0 = torch.zeros(1, COVER_CELLS)
    v0[0, int(cover_cell(path[0]))] = 1.0
    b = coverage_bonus(xy, v0, 0.01, cap_cells=50)[:, 0].tolist()
    assert b == pytest.approx([0.0, 0.01, 0.0, 0.01, 0.0, 0.01])  # first visits only; revisits and the start earn nothing
    assert coverage_bonus(xy, v0, 0.01, cap_cells=2)[:, 0].sum().item() == pytest.approx(0.02)  # capped per round
    v_hist = torch.as_tensor(visitation(np.array([[-11.0, -11.0], [-9.0, -11.0], [-7.0, -11.0]]))[-1:], dtype=torch.float32)
    b2 = coverage_bonus(xy, v_hist, 0.01, cap_cells=3)[:, 0].tolist()  # 2 cells already credited earlier this round
    assert b2 == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 0.01])
    vis = visitation(path)
    assert vis.shape == (6, COVER_CELLS) and vis.sum(1).tolist() == [1, 2, 2, 3, 3, 4]


def test_coverage_bonus_reaches_the_imagined_objective(batch) -> None:
    """With the bonus on, the actor's imagined reward includes it (a positive bonus mean is logged) and the update runs."""
    ag = agent("recipe_v2", "cov_bonus")
    assert "visit" in batch
    m = ag.train_step(batch, world_model=False, actor=True)
    assert "imag_bonus_mean" in m and m["imag_bonus_mean"] >= 0.0
    m0 = agent("recipe_v2").train_step(batch, world_model=False, actor=True)
    assert "imag_bonus_mean" not in m0


@pytest.mark.parametrize("layout", ["H", "G0", "G7"])
def test_own_kinematics_reproduce_the_game(layout: str) -> None:
    """kinematics.rollout gives exactly the Seeker positions CamGameCore.step produces for the same actions,
    including wall collisions and a translation freeze at the start (trials with a tag are skipped)."""
    from hideseek.camgame.core import CamGameCore, encode_action
    from hideseek.camgame.kinematics import rollout

    rng = np.random.default_rng(1)
    checked = 0
    for trial in range(8):
        core = CamGameCore(CamGameConfig(layout=layout, render=False))
        core.reset(seed=100 + trial)
        core._freeze = int(rng.integers(1, 6)) if trial % 2 else 0
        freeze0 = core._freeze
        x0, y0, th0 = core.own_pose(C.SEEKER)
        acts = rng.integers(0, C.NUM_ACTIONS, size=40)
        real, tagged = [(x0, y0)], False
        for a_ in acts:
            tagged |= bool(core.step(int(a_), encode_action(0, 1)).info["tag"])
            real.append(core.own_pose(C.SEEKER)[:2])
        if tagged:
            continue
        sim = rollout(np.array([x0]), np.array([y0]), np.array([th0]), acts[:, None], core.layout.walls, C.SEEKER_SPEED,
                      freeze0=np.array([freeze0]))
        assert np.allclose(sim[:, 0, :], np.array(real), atol=1e-9), (layout, trial)
        checked += 1
    assert checked >= 5


def test_own_kinematics_with_tags_and_mixed_maps() -> None:
    """Recorded rounds with tags: given the round's tag events, kinematics.rollout reproduces the Seeker's whole
    trajectory (freezes started by tags included), for rounds on different maps rolled out together."""
    import pathlib

    from hideseek.camgame.kinematics import pad_walls, rollout
    from hideseek.camgame.layouts import get_layout

    root = pathlib.Path(__file__).resolve().parents[1] / "runs/camgame/chases/v6/train"
    files = sorted(root.glob("round_*.npz"))[:40]
    if not files:
        pytest.skip("recorded chases not available")
    recs = [dict(np.load(f)) for f in files]
    recs = [r for r in recs if r["tag"].sum() > 0][:6]
    assert len({str(r["layout"]) for r in recs}) > 1
    T = len(recs[0]["action"]) - 1
    x0 = np.array([r["pose"][0, C.SEEKER, 0] for r in recs])
    y0 = np.array([r["pose"][0, C.SEEKER, 1] for r in recs])
    th0 = np.array([r["pose"][0, C.SEEKER, 2] for r in recs])
    acts = np.stack([r["action"][1:, C.SEEKER] for r in recs], 1).astype(np.int64)
    tags = np.stack([r["tag"][1:] for r in recs], 1).astype(bool)
    walls = pad_walls([get_layout(str(r["layout"])).walls for r in recs])
    frz = int(max(int(np.max(r["freeze"])) for r in recs))  # the recorded game's freeze (v6: 25 steps), not today's default
    sim = rollout(x0, y0, th0, acts, walls, C.SEEKER_SPEED, tag_events=tags, freeze_steps=frz)
    real = np.stack([r["pose"][:, C.SEEKER, :2] for r in recs], 1)
    assert sim.shape == (T + 1, len(recs), 2)
    assert np.allclose(sim, real, atol=1e-6)
    # without the tag events the frozen steps are wrong: the check above is not vacuous
    assert not np.allclose(rollout(x0, y0, th0, acts, walls, C.SEEKER_SPEED), real, atol=1e-6)


def test_vectorised_wall_resolution_matches_the_game() -> None:
    """kinematics._resolve equals geometry.resolve_x / resolve_y at random positions, many of them touching walls."""
    from hideseek.camgame.kinematics import _resolve, walls_for
    from hideseek.camgame.layouts import get_layout
    from hideseek.env.geometry import resolve_x, resolve_y

    rng = np.random.default_rng(3)
    lays = [f"G{i % 12}" for i in range(600)]
    W = walls_for(lays)
    a = rng.uniform(-11, 11, 600)
    b = rng.uniform(-11, 11, 600)
    prev = a + rng.uniform(-0.7, 0.7, 600)
    gx = _resolve(a, b, prev, C.AGENT_RADIUS, W, 0)
    gy = _resolve(a, b, prev, C.AGENT_RADIUS, W, 1)  # here a is y and b is x
    for i, lay in enumerate(lays):
        walls = get_layout(lay).walls
        assert abs(gx[i] - resolve_x(a[i], b[i], prev[i], C.AGENT_RADIUS, walls)) < 1e-9
        assert abs(gy[i] - resolve_y(b[i], a[i], prev[i], C.AGENT_RADIUS, walls)) < 1e-9


def test_exposure_flag_is_the_opponent_camera_flag_and_does_not_need_rendering() -> None:
    """priv_exposed of the Hider is the Seeker's camera in-view flag at the same observation, and the flag is the
    same whether or not pixels are drawn (bot studies run without rendering)."""
    for seed in range(C.DEV_SEED0, C.DEV_SEED0 + 20):  # a round in which the Seeker sees the Hider
        rec = play_round(make_bot("scripted_medium", C.SEEKER), make_bot("scripted_medium", C.HIDER), seed,
                         CamGameConfig(round_steps=200), images=True)
        if rec["in_view"][:, C.SEEKER].any():
            break
    assert rec["in_view"][:, C.SEEKER].any()
    rec_nr = play_round(make_bot("scripted_medium", C.SEEKER), make_bot("scripted_medium", C.HIDER), seed,
                        CamGameConfig(round_steps=200, render=False), images=False)
    assert np.array_equal(rec["in_view"], rec_nr["in_view"])
    h = role_episode(rec, C.HIDER)
    s = role_episode(rec, C.SEEKER)
    assert np.array_equal(h["priv_exposed"], rec["in_view"][:, C.SEEKER])
    assert np.array_equal(s["priv_exposed"], rec["in_view"][:, C.HIDER])


def test_hider_exposure_penalty_reaches_imagined_rewards(batch) -> None:
    """The exposure head trains on priv_exposed, is not an actor input, and its penalty enters imagined rewards only
    when exposure_penalty > 0."""
    ag = agent("hider_exposure")
    assert "exposure" in ag._wm.heads
    actor_params = {id(p) for p in ag._task_behavior.actor.parameters()}
    assert not any(id(p) in actor_params for p in ag._wm.heads["exposure"].parameters())
    m = ag.train_step(batch, world_model=True, actor=True)
    assert "exposure_loss" in m and "imag_exposure_mean" in m
    m0 = agent("exposure").train_step(batch, world_model=True, actor=True)
    assert "exposure_loss" in m0 and "imag_exposure_mean" not in m0
    m1 = agent().train_step(batch, world_model=True, actor=True)
    assert "exposure_loss" not in m1


def test_imagined_reward_is_tag_minus_kappa_exposure(batch) -> None:
    """Hider imagined reward = reward head (tags only) - kappa x sigmoid(exposure head), state by state."""
    ag = agent("hider_exposure")
    beh = ag._task_behavior
    captured = {}
    orig = beh._train

    def spy(starts, reward):
        feat, state, _ = beh._imagine(starts, beh.actor, 4)
        act = torch.zeros(feat.shape[:2] + (C.NUM_ACTIONS,))
        with torch.no_grad():
            captured["r"] = reward(feat, state, act)
            f = ag._wm.dynamics.get_feat(state)
            captured["want"] = ag._wm.heads["reward"](f).mode() - 0.002 * torch.sigmoid(ag._wm.heads["exposure"](f))[..., None]
        return orig(starts, reward)

    beh._train = spy
    ag.train_step(batch, world_model=False, actor=True)
    assert torch.allclose(captured["r"], captured["want"], atol=1e-6)


def test_real_reward_components_match_replay_relabels() -> None:
    """rewards.round_components on a recorded round: tag return = the game's reward column, exposure = -kappa x
    the Hider's priv_exposed steps, coverage bounded by the cap."""
    from hideseek.camgame.rewards import round_components

    rec = play_round(make_bot("scripted_medium", C.SEEKER), make_bot("scripted_medium", C.HIDER), C.DEV_SEED0 + 1,
                     CamGameConfig(round_steps=300, render=False), images=False)
    for role in (C.SEEKER, C.HIDER):
        comp = round_components(rec["tag"], rec["in_view"], rec["pose"][:, role, :2], role, kappa=0.002, cov_scale=0.01, cov_cap=5)
        assert comp["tag"] == pytest.approx(float(rec["reward"][:, role].sum()))
        assert comp["exposed_steps"] == int(rec["in_view"][1:, 1 - role].sum())
        assert comp["exposure"] == pytest.approx(-0.002 * comp["exposed_steps"])
        assert 0.0 <= comp["coverage"] <= 0.05 + 1e-9


def test_round_replay_save_load_roundtrip(tmp_path) -> None:
    """RoundReplay.save / load restore the rounds, metadata and sampling state exactly (budget extensions)."""
    rec = play_round(make_bot("scripted_medium", C.SEEKER), make_bot("scripted_medium", C.HIDER), C.DEV_SEED0,
                     CamGameConfig(round_steps=40), images=True)
    a = RoundReplay(3 * 41, 41, seed=5)
    for i in range(4):  # wraps around: capacity 3 rounds
        a.add(role_episode(rec, C.HIDER), {"i": i})
    a.sample(2, 8)
    a.save(tmp_path / "r.npz")
    b = RoundReplay(3 * 41, 41, seed=99)
    b.load(tmp_path / "r.npz")
    assert (b.size, b._ptr, b.added) == (a.size, a._ptr, a.added) and b.meta == a.meta
    x, ex = a.sample(3, 16)
    y, ey = b.sample(3, 16)
    assert np.array_equal(ex, ey) and all(np.array_equal(x[k], y[k]) for k in ("image", "priv_exposed", "reward", "action"))


def test_saved_rounds_yield_the_stored_episodes(tmp_path) -> None:
    from hideseek.camgame.replay import saved_rounds

    rec = play_round(make_bot("scripted_medium", C.SEEKER), make_bot("scripted_medium", C.HIDER), C.DEV_SEED0,
                     CamGameConfig(round_steps=40), images=True)
    a = RoundReplay(3 * 41, 41, seed=5)
    eps = [role_episode(rec, C.HIDER) for _ in range(2)]
    for e in eps:
        a.add(e)
    a.save(tmp_path / "r.npz")
    got = list(saved_rounds(tmp_path / "r.npz"))
    assert len(got) == 2 and got[0]["layout"] == eps[0]["layout"]
    for k in ("image", "priv_exposed", "priv_opp_cell", "action"):
        assert np.array_equal(got[0][k], eps[0][k])


def test_tie_aware_auc_matches_the_diagnostic() -> None:
    """One AUC for the exposure gate and the diagnostic (review RD-09): ties count half."""
    import importlib.util
    import pathlib
    import sys

    root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from scripts.camgame.train_matched import tie_aware_auc

    spec = importlib.util.spec_from_file_location("dwm", root / "scripts/camgame/diagnose_world_model.py")
    dwm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dwm)
    rng = np.random.default_rng(0)
    for _ in range(5):
        pos, neg = rng.integers(0, 5, 40).astype(float), rng.integers(0, 5, 60).astype(float)
        assert abs(tie_aware_auc(pos, neg) - dwm.auc(pos, neg)) < 1e-12
    assert tie_aware_auc(np.ones(5), np.ones(7)) == 0.5
    assert tie_aware_auc(np.ones(5), np.zeros(0)) is None


def test_actor_terminal_mask_removes_post_buzzer_actor_updates(batch) -> None:
    """recipe_v3: with no steps left at any start, the actor gets no loss and no entropy bonus (its weights do not
    move), while the critic still trains (review RD-08)."""
    ag = agent("recipe_v3")
    beh = ag._task_behavior
    before = [p.detach().clone() for p in beh.actor.parameters()]
    vbefore = [p.detach().clone() for p in beh.value.parameters()]
    with torch.no_grad():
        data = ag._wm.preprocess({k: v for k, v in batch.items() if k != "layout"})
        post, _ = ag._wm.dynamics.observe(ag._wm.encoder(data), data["action"], data["is_first"])
    B, T = batch["is_first"].shape
    starts = {k: v.reshape((B * T,) + v.shape[2:])[None] for k, v in post.items()}
    beh.actor.mask = torch.as_tensor(batch["belief_mask"]).expand(B, T, -1).reshape(B * T, -1)
    beh.steps_left = torch.zeros(B * T)
    reward = lambda f, s, a: ag._wm.heads["reward"](ag._wm.dynamics.get_feat(s)).mode()  # noqa: E731
    m = beh._train(starts, reward)[-1]
    assert m["actor_legal_share"] == 0.0
    assert all(torch.equal(a, b) for a, b in zip(before, beh.actor.parameters()))
    assert not all(torch.equal(a, b) for a, b in zip(vbefore, beh.value.parameters()))
    beh.steps_left = torch.full((B * T,), 100.0)
    assert beh._train(starts, reward)[-1]["actor_legal_share"] == 1.0
