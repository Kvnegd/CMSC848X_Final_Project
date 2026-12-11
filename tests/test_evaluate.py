"""hideseek/eval/evaluate.py and crossplay.py: fixed episode list, batching, JSON, Dreamer/PPO probes."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from hideseek.env import constants as C
from hideseek.eval.crossplay import crossplay, find_generations
from hideseek.eval.evaluate import (
    DreamerBatch,
    ScriptedBatch,
    eval_episodes,
    evaluate,
    load_dreamer_agent,
    run_matchup,
    write_json,
)
from tests.nm512_utils import make_agent, tiny_config, tools

TINY = dict(dyn_hidden=32, dyn_deter=32, dyn_stoch=4, dyn_discrete=4, units=32,
            encoder={"mlp_layers": 1, "mlp_units": 32}, decoder={"mlp_layers": 1, "mlp_units": 32},
            actor={"layers": 1}, critic={"layers": 1}, reward_head={"layers": 1}, cont_head={"layers": 1})


def test_fixed_episode_list() -> None:
    eps = eval_episodes()
    assert len(eps) == 400 and eps[0] == (10_000, "A") and eps[100] == (10_100, "B") and eps[200] == (10_200, "C")
    assert eps[300] == (10_300, "D") and eps[-1] == (10_399, "D")
    assert eval_episodes(2) == [(10_000, "A"), (10_001, "A"), (10_100, "B"), (10_101, "B"), (10_200, "C"), (10_201, "C"),
                                (10_300, "D"), (10_301, "D")]


def test_results_do_not_depend_on_batching() -> None:
    eps = eval_episodes(2)
    runs = []
    for n_envs in (1, 4):
        recs = run_matchup(ScriptedBatch("scripted_medium", C.SEEKER), ScriptedBatch("random_walk", C.HIDER), eps, n_envs)
        runs.append([(r.seed, r.length, r.tag1_t, r.tag2_t, r.seeker_return, r.occluded_steps["seeker"]) for r in recs])
    assert runs[0] == runs[1]
    assert [r[0] for r in runs[0]] == [s for s, _ in eps]


def test_records_are_consistent() -> None:
    recs = run_matchup(ScriptedBatch("scripted_medium", C.SEEKER), ScriptedBatch("scripted_medium", C.HIDER), eval_episodes(2), 6)
    for r in recs:
        assert r.pursuit_steps == r.length - C.PREP_STEPS + 1
        assert (r.tag2_t is not None) == (r.length < C.T_MAX)
        if r.tag2_t is not None:
            assert r.tag1_t is not None and r.tag1_t < r.tag2_t
        for role in C.ROLE_NAMES:
            assert 0 <= r.occluded_steps[role] <= r.pursuit_steps
            assert r.occluded_after_contact[role] <= r.contact_steps[role] <= r.pursuit_steps
            assert len(r.onset_t[role]) == r.occlusion_onsets[role]
            assert all(C.PREP_STEPS < t <= r.length for t in r.onset_t[role])
        assert not r.probes  # scripted policies have no probe


def test_evaluate_writes_json(tmp_path) -> None:
    res = evaluate("random", "scripted_easy", n_per_preset=1, n_envs=3)
    assert list(res["results"]) == ["mode"]
    o = res["results"]["mode"]["overall"]
    for key in ("capture_rate", "tag1_rate", "steps_to_tag1", "steps_to_tag2", "hider_survival_ratio",
                "occlusion_fraction", "occlusion_after_contact_fraction", "seeker_return"):
        assert key in o
    assert set(res["results"]["mode"]["per_preset"]) == set(C.PRESET_NAMES)
    out = tmp_path / "eval" / "x.json"
    write_json(res, out)
    loaded = json.loads(out.read_text())  # strict JSON: NaN became null
    assert loaded["results"]["mode"]["overall"]["n_episodes"] == len(C.PRESET_NAMES) == 4


def _tiny_dreamer_ckpt(tmp_path, name: str, aux_mode: str = "grad"):
    cfg = tiny_config(tmp=tmp_path, aux_mode=aux_mode)
    agent, _ = make_agent(cfg, tmp_path)
    with torch.no_grad():  # non-zero head so probe errors are informative
        agent._wm.heads["opponent"].net[-1].weight.normal_(0, 0.1)
    path = tmp_path / name
    torch.save({"agent_state_dict": agent.state_dict(),
                "optims_state_dict": tools.recursively_collect_optim_state_dict(agent)}, path)
    return path


def test_dreamer_policy_probe_and_imagination(tmp_path) -> None:
    ckpt = _tiny_dreamer_ckpt(tmp_path, "seeker.pt")
    res = evaluate(f"dreamer:{ckpt}", "scripted_medium", n_per_preset=1, n_envs=3,
                   dreamer_configs=["hideseek", "ours"], device="cpu", dreamer_overrides=TINY)
    assert set(res["results"]) == {"mode", "sample"}
    probe = res["results"]["mode"]["overall"]["probe"]["seeker"]
    assert probe["n_occ"] + probe["n_vis"] > 0
    assert np.isfinite(probe["rmse_occ_m"]) or probe["n_occ"] == 0
    assert len(probe["rmse_imag_mean_m"]) == 15
    assert all(n >= 0 for n in probe["imag_onsets"])
    assert probe["imag_onsets"] == sorted(probe["imag_onsets"], reverse=True)  # fewer onsets reach larger k


def test_dreamer_policy_gets_no_privileged_keys(tmp_path, monkeypatch) -> None:
    ckpt = _tiny_dreamer_ckpt(tmp_path, "s.pt")
    agent = load_dreamer_agent(str(ckpt), ["hideseek", "ours"], "seeker", "cpu", **TINY)
    seen = []
    orig = agent._policy

    def spy(obs, state, training):
        seen.append(set(obs))
        return orig(obs, state, training)

    monkeypatch.setattr(agent, "_policy", spy)
    run_matchup(DreamerBatch(agent), ScriptedBatch("scripted_medium", C.HIDER), eval_episodes(1)[:1], 1)
    assert seen and all(not any(k.startswith("priv_") for k in keys) for keys in seen)


def test_ppo_policy_in_evaluator(tmp_path) -> None:
    import baselines.ppo_lstm_asym as ppo

    cfg = ppo.PPOConfig(role="hider", total_steps=128, num_envs=2, num_steps=64, num_minibatches=1, update_epochs=1,
                        device="cpu", logdir=str(tmp_path), save_every=0)
    ppo.train(cfg)
    res = evaluate("scripted_medium", f"ppo:{tmp_path / 'ppo_final.pt'}", n_per_preset=1, n_envs=3, device="cpu")
    assert set(res["results"]) == {"mode", "sample"}
    assert res["results"]["sample"]["overall"]["n_episodes"] == 4  # one per preset
    # Traceability: the eval result copies the checkpoint's run_meta.json; scripted sides have none.
    assert set(res["run_meta"]) == {"hider"}
    meta = res["run_meta"]["hider"]
    assert meta["kind"] == "ppo" and meta["role"] == "hider" and meta["config"]["total_steps"] == 128
    # PPO never overwrites numbered checkpoints: a finished logdir is refused.
    with pytest.raises(FileExistsError):
        ppo.train(cfg)


def test_ppo_restart_sets_aside_an_unfinished_attempt(tmp_path) -> None:
    import baselines.ppo_lstm_asym as ppo

    (tmp_path / "ppo_4096.pt").write_bytes(b"old")
    (tmp_path / "events.out.tfevents.1").write_bytes(b"old")
    (tmp_path / "run_meta.json").write_text("{}")
    ppo._set_aside_previous_attempt(tmp_path)
    moved = list(tmp_path.glob("prev_attempt_*"))
    assert len(moved) == 1 and (moved[0] / "ppo_4096.pt").read_bytes() == b"old"
    assert not (tmp_path / "ppo_4096.pt").exists() and (tmp_path / "run_meta.json").exists()


def test_crossplay_matrix(tmp_path) -> None:
    gen_dir = tmp_path / "gens"
    gen_dir.mkdir()
    for k in (1, 2):
        for role in ("seeker", "hider"):
            _tiny_dreamer_ckpt(tmp_path / f"{role}{k}", f"x.pt").rename(gen_dir / f"gen{k}_{role}.pt")
    (gen_dir / "latest.pt").write_bytes(b"")  # ignored
    gens = find_generations(gen_dir)
    assert sorted(gens["seeker"]) == [1, 2] and sorted(gens["hider"]) == [1, 2]
    res = crossplay(gen_dir, ["hideseek", "ours"], episodes_per_cell=3, scripted=["scripted_medium"], n_envs=3,
                    device="cpu", dreamer_overrides=TINY)
    assert res["hiders"] == ["gen1", "gen2", "scripted_medium"] and res["seekers"] == ["gen1", "gen2", "scripted_medium"]
    assert len(res["capture_rate"]) == 3 and all(len(r) == 3 for r in res["capture_rate"])
    assert res["capture_rate"][2][2] is None  # scripted vs scripted skipped
    assert "gen1|gen2" in res["cells"] and res["cells"]["gen1|gen2"]["n_episodes"] == 4  # ceil(3 / 4) = 1 per preset
