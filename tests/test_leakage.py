"""Leakage invariants (AGENTS.md §6). A failure here blocks every merge."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hideseek.env import constants as C
from hideseek.env.adapters.nm512_env import HideSeekNM512
from tests.nm512_utils import PUBLIC_KEYS, collect, make_agent, make_envs, networks, tiny_config

ALLOW_LIST = "^(lidar|ego_pose|ego_vel|opp_rel|opp_visible|prep_timer|is_injured|tag_cooldown)$"
EVAL_SEEDS = (10_000, 10_001, 10_002)


# --- §6.1 / §6.2: encoder and decoder keys --------------------------------------------------------
@pytest.mark.parametrize("block", ["hideseek", "ours", "dv3", "dv3_pc"])
def test_config_uses_explicit_allow_list(block: str, tmp_path) -> None:
    cfg = tiny_config(block, tmp=tmp_path)
    assert cfg.encoder["mlp_keys"] == ALLOW_LIST and cfg.decoder["mlp_keys"] == ALLOW_LIST
    assert cfg.encoder["cnn_keys"] == "$^" and cfg.decoder["cnn_keys"] == "$^"


@pytest.mark.parametrize("mode", ["probe", "grad"])
def test_encoder_and_decoder_see_exactly_the_public_keys(mode: str, tmp_path) -> None:
    agent, env = make_agent(tiny_config(tmp=tmp_path, aux_mode=mode), tmp_path)
    assert {"priv_opp_pos", "priv_is_occluded"} <= set(env.observation_space.spaces)  # present in replay
    assert set(agent._wm.encoder.mlp_shapes) == set(PUBLIC_KEYS)
    assert set(agent._wm.heads["decoder"].mlp_shapes) == set(PUBLIC_KEYS)
    assert not agent._wm.encoder.cnn_shapes


def test_encoder_and_decoder_assert_on_priv_keys() -> None:
    shapes = {"lidar": (16,), "priv_opp_pos": (2,)}
    enc_kw = dict(cnn_keys="$^", act="SiLU", norm=True, cnn_depth=8, kernel_size=4, minres=4,
                  mlp_layers=1, mlp_units=8, symlog_inputs=True, device="cpu")
    with pytest.raises(AssertionError, match="privileged"):
        networks.MultiEncoder(shapes, mlp_keys=".*", **enc_kw)
    networks.MultiEncoder(shapes, mlp_keys=ALLOW_LIST, **enc_kw)  # allow-list is fine
    dec_kw = dict(cnn_keys="$^", act="SiLU", norm=True, cnn_depth=8, kernel_size=4, minres=4,
                  mlp_layers=1, mlp_units=8, cnn_sigmoid=False, image_dist="mse",
                  vector_dist="symlog_mse", outscale=1.0, device="cpu")
    with pytest.raises(AssertionError, match="privileged"):
        networks.MultiDecoder(16, shapes, mlp_keys=".*", **dec_kw)


# --- §6.3 / §6.4: actor input, eval wrapper, NaN test, deleted head -------------------------------
def run_eval_episodes(agent, nan_priv: bool, delete_head: bool = False) -> list[list[int]]:
    """Run greedy eval episodes on TRAIN-mode envs (priv keys present) and return the actions."""
    if delete_head:
        del agent._wm.heads["opponent"]
    actions = []
    for seed in EVAL_SEEDS:
        torch.manual_seed(0)
        env = HideSeekNM512("seeker", "scripted_medium", include_privileged=True)
        obs = env.reset_with(seed)
        state, ep = None, []
        done = np.array([True])
        while True:
            if nan_priv:
                obs = {k: (np.full_like(v, np.nan) if k.startswith("priv_") else v) for k, v in obs.items()}
            batch = {k: np.stack([np.asarray(v)]) for k, v in obs.items()}
            out, state = agent(batch, done, state, training=False)
            a = int(torch.argmax(out["action"][0]))
            ep.append(a)
            obs, _, d, _ = env.step(a)
            done = np.array([d])
            if d:
                break
        actions.append(ep)
    return actions


@pytest.fixture
def agent_with_head(tmp_path):
    agent, _ = make_agent(tiny_config("ours", tmp=tmp_path), tmp_path)
    return agent


def test_actor_consumes_feat_only(agent_with_head) -> None:
    cfg = agent_with_head._config
    feat_size = cfg.dyn_stoch * cfg.dyn_discrete + cfg.dyn_deter
    first = next(m for m in agent_with_head._task_behavior.actor.modules() if isinstance(m, torch.nn.Linear))
    assert first.in_features == feat_size


def test_A_nan_privileged_inputs_give_identical_actions(agent_with_head) -> None:
    real = run_eval_episodes(agent_with_head, nan_priv=False)
    nan = run_eval_episodes(agent_with_head, nan_priv=True)
    assert real == nan
    assert len(real) == 3 and all(len(ep) > C.PREP_STEPS for ep in real)


def test_policy_path_never_calls_opponent_head(agent_with_head, monkeypatch) -> None:
    def boom(*_a, **_k):
        raise AssertionError("policy called heads['opponent']")

    monkeypatch.setattr(agent_with_head._wm.heads["opponent"], "forward", boom)
    run_eval_episodes(agent_with_head, nan_priv=False)


def test_B_eval_runs_with_opponent_head_deleted(agent_with_head) -> None:
    with_head = run_eval_episodes(agent_with_head, nan_priv=False)
    without = run_eval_episodes(agent_with_head, nan_priv=False, delete_head=True)
    assert "opponent" not in agent_with_head._wm.heads
    assert with_head == without


def test_eval_envs_strip_privileged_keys(tmp_path) -> None:
    cfg = tiny_config("ours", tmp=tmp_path)
    for mode, has_priv in (("train", True), ("eval", False)):
        env = make_envs(cfg, mode, 1)[0]
        obs = env.reset()
        assert any(k.startswith("priv_") for k in obs) == has_priv
        assert any(k.startswith("priv_") for k in env.observation_space.spaces) == has_priv


# --- §6.5 PPO: actor sees obs28 only; critic sees [obs28, priv_state16] --------------------------
def test_ppo_actor_input_is_28() -> None:
    import baselines.ppo_lstm_asym as ppo

    assert ppo.ACTOR_INPUT_DIM == 28 and ppo.CRITIC_INPUT_DIM == 44
    actor, critic = ppo.Actor(), ppo.Critic()
    first_actor = next(m for m in actor.modules() if isinstance(m, torch.nn.Linear))
    first_critic = next(m for m in critic.modules() if isinstance(m, torch.nn.Linear))
    assert first_actor.in_features == 28 and first_critic.in_features == 44
    with pytest.raises(AssertionError):
        actor.step(torch.zeros(2, 44), actor.initial_state(2), torch.zeros(2))


def test_ppo_actor_never_touches_priv_state() -> None:
    """Hooks see every tensor entering the actor; NaN priv_state leaves actions unchanged."""
    import baselines.ppo_lstm_asym as ppo

    torch.manual_seed(0)
    actor, critic = ppo.Actor(), ppo.Critic()
    seen = []
    for m in actor.modules():
        m.register_forward_pre_hook(lambda mod, inp: seen.extend(x for x in inp if isinstance(x, torch.Tensor)))
    env = ppo.VecEnv(ppo.PPOConfig(num_envs=3, seed=1))
    obs, priv = env.reset()
    logits_runs = []
    for poison in (False, True):
        state = actor.initial_state(3)
        o, pr = torch.as_tensor(obs), torch.as_tensor(priv)
        if poison:
            pr = torch.full_like(pr, float("nan"))
        logits, _ = actor.step(o, state, torch.ones(3))
        logits_runs.append(logits)
        value = critic(o, pr)
        assert torch.isnan(value).all() == poison  # the critic does use priv_state ...
    assert torch.equal(logits_runs[0], logits_runs[1])  # ... the actor does not
    assert not any(torch.isnan(x).any() for x in seen)
    assert all(x.shape[-1] != C.PRIV_STATE_DIM for x in seen)
    # Gradient check: logits do not depend on priv_state at all.
    pr = torch.as_tensor(priv).requires_grad_(True)
    logits, _ = actor.step(torch.as_tensor(obs), actor.initial_state(3), torch.ones(3))
    assert pr.grad is None and torch.autograd.grad(logits.sum(), pr, allow_unused=True)[0] is None


def test_ppo_checkpoint_loads_actor_only(tmp_path) -> None:
    import baselines.ppo_lstm_asym as ppo

    cfg = ppo.PPOConfig(total_steps=256, num_envs=4, num_steps=32, num_minibatches=2, update_epochs=1,
                        device="cpu", logdir=str(tmp_path), save_every=0)
    summary = ppo.train(cfg)
    assert summary["env_steps"] == 256 and (tmp_path / "throughput.json").exists()
    actor = ppo.load_actor(tmp_path / "ppo_final.pt")
    assert isinstance(actor, ppo.Actor) and not any(isinstance(m, ppo.Critic) for m in actor.modules())


# --- §6.6 bots: see tests/test_bots.py::test_bots_never_touch_the_simulator -----------------------
# --- §6.7 Stage 2 frozen opponent: added with hideseek/selfplay ----------------------------------


# --- §6.8 log_ prefix ----------------------------------------------------------------------------
def test_privileged_data_reaches_replay_and_never_uses_log_prefix(tmp_path) -> None:
    cfg = tiny_config("ours", tmp=tmp_path)
    cache, _ = collect(cfg, tmp_path, steps=200)
    for ep in cache.values():
        assert "priv_opp_pos" in ep and "priv_is_occluded" in ep  # kept for the aux loss
        assert not any(k.startswith("log_") for k in ep)
    saved = list(cfg.traindir.glob("*.npz"))
    assert saved
    with np.load(saved[0]) as f:
        assert "priv_opp_pos" in f.files


# --- §6.7: a Stage 2 frozen opponent acts on its own public observation only ----------------------------
def test_frozen_opponent_never_receives_privileged_keys(tmp_path) -> None:
    """The learner's training env carries priv_* keys; the frozen Dreamer opponent inside it must not see any."""
    from hideseek.selfplay import frozen_opponent as fo
    from tests.nm512_utils import hideseek_suite, tools

    cfg = tiny_config("ours", tmp=tmp_path)
    cfg.task = "hideseek_seeker"
    agent, _ = make_agent(cfg, tmp_path)
    (tmp_path / "pool").mkdir()
    torch.save({"agent_state_dict": agent.state_dict(),
                "optims_state_dict": tools.recursively_collect_optim_state_dict(agent)},
               tmp_path / "pool" / "gen0_seeker.pt")
    fo._AGENTS.clear()
    frozen = fo.load_frozen_agent(tmp_path / "pool" / "gen0_seeker.pt", cfg, "seeker")
    seen = []
    orig = frozen._policy
    frozen._policy = lambda obs, state, training: (seen.append(set(obs)), orig(obs, state, training))[1]
    cfg.opponent = f"ckpt:{tmp_path / 'pool' / 'gen0_seeker.pt'}"
    env = hideseek_suite.make_env("hider", cfg, "train", 0)  # learner = Hider, training keys on
    obs = env.reset()
    assert "priv_opp_pos" in obs and "priv_is_occluded" in obs
    for _ in range(45):
        obs, _, done, _ = env.step(8)
        if done:
            obs = env.reset()
    fo._AGENTS.clear()
    assert len(seen) >= 45
    assert all(not any(k.startswith("priv_") for k in keys) for keys in seen)
    assert all(keys == set(PUBLIC_KEYS) | {"is_first", "is_last", "is_terminal"} for keys in seen)
