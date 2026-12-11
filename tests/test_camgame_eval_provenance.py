"""Evaluation builds every learned side as it was trained (dreamer/camgame_provenance.py, scripts/camgame/evaluate.py).

The belief and prior arms have identical weight shapes and ``state_dict`` does not store the actor's input mode,
so a loader that builds every checkpoint from one default config turns a prior-arm checkpoint into a belief
actor. These tests go through the real evaluation path (``evaluate.evaluate``: provenance -> CamAgent ->
AgentController -> VecCamGame rounds) and check the tensor that actually reaches each actor's grid encoder.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib

import numpy as np
import pytest
import torch

from dreamer.camgame_agent import CamAgent, load_config, masked_logits
from dreamer.camgame_provenance import ProvenanceError, parse_override, resolve
from hideseek.camgame import constants as C

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIGS = ["camgame", "tiny_cpu"]


def _evaluate_module():
    spec = importlib.util.spec_from_file_location("camgame_evaluate", ROOT / "scripts/camgame/evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _agent(mode: str, seed: int) -> CamAgent:
    torch.manual_seed(seed)
    ag = CamAgent(load_config(CONFIGS, actor_input=mode))
    with torch.no_grad():  # a non-trivial belief (the head is zero-initialised, i.e. uniform, at construction)
        for p in ag._wm.heads["belief"].parameters():
            p.normal_(0, 0.2)
    return ag


def _raw_save(ag: CamAgent, path: pathlib.Path, meta: dict) -> None:
    """Save like an OLD trainer did: no ``actor_input`` key, only the given metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"agent_state_dict": ag.state_dict(), "updates": 0, **meta}, path)


def _run_meta(d: pathlib.Path, **kw) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "run_meta.json").write_text(json.dumps(kw))


@pytest.fixture()
def ckpts(tmp_path: pathlib.Path) -> dict[str, pathlib.Path]:
    out = {}
    # current trainer format (train_arms.py after this fix): actor_input saved by CamAgent.save
    d = tmp_path / "arms/seeker/belief_s0"
    _run_meta(d, kind="arm", role="seeker", arm="belief", config={"actor_input": "belief"}, args={"configs": CONFIGS, "seed": 0})
    _agent("belief", 1).save(d / "final.pt", {"arm": "belief", "role": "seeker", "seed": 0, "configs": CONFIGS})
    out["belief_seeker_new"] = d / "final.pt"
    # old arm checkpoint: arm/role in the checkpoint, actor_input only in run_meta (the pre-fix train_arms format)
    d = tmp_path / "arms/hider/prior_s0"
    _run_meta(d, kind="arm", role="hider", arm="prior", config={"actor_input": "prior"}, args={"configs": CONFIGS, "seed": 0})
    _raw_save(_agent("prior", 2), d / "final.pt", {"cycle": 3, "commit": "x", "arm": "prior", "role": "hider"})
    out["prior_hider_old"] = d / "final.pt"
    d = tmp_path / "arms/seeker/prior_s0"
    _run_meta(d, kind="arm", role="seeker", arm="prior", config={"actor_input": "prior"}, args={"configs": CONFIGS, "seed": 0})
    _raw_save(_agent("prior", 3), d / "final.pt", {"cycle": 3, "commit": "x", "arm": "prior", "role": "seeker"})
    out["prior_seeker_old"] = d / "final.pt"
    # legacy self-play snapshot: only cycle/updates/commit in the file; role from the name, mode from run_meta
    d = tmp_path / "selfplay/G_s0"
    _run_meta(d, kind="selfplay", config={"actor_input": "belief"}, args={"configs": CONFIGS, "seed": 0})
    _raw_save(_agent("belief", 4), d / "gens/gen1_hider.pt", {"cycle": 20, "updates": 3000, "commit": "x"})
    out["selfplay_gen1_hider"] = d / "gens/gen1_hider.pt"
    # no provenance at all
    _raw_save(_agent("prior", 5), tmp_path / "loose/model.pt", {})
    out["bare"] = tmp_path / "loose/model.pt"
    # contradictory provenance: checkpoint says prior, its run says belief
    d = tmp_path / "arms/seeker/conflict_s0"
    _run_meta(d, kind="arm", role="seeker", arm="belief", config={"actor_input": "belief"}, args={"configs": CONFIGS, "seed": 0})
    _raw_save(_agent("prior", 6), d / "final.pt", {"arm": "prior", "role": "seeker"})
    out["conflict"] = d / "final.pt"
    return out


def test_old_default_loader_would_have_read_a_prior_checkpoint_as_belief(ckpts) -> None:
    """The bug being fixed: one default config builds a belief actor and loads prior-arm weights without error."""
    ag = CamAgent(load_config(CONFIGS))
    ag.load(ckpts["prior_hider_old"])
    assert ag._task_behavior.actor.input_mode == "belief"


def test_resolution_sources(ckpts) -> None:
    assert resolve(ckpts["belief_seeker_new"]).actor_input == "belief"
    p = resolve(ckpts["prior_hider_old"])
    assert (p.role, p.actor_input, p.training_seed) == ("hider", "prior", 0)
    s = resolve(ckpts["selfplay_gen1_hider"])
    assert (s.role, s.actor_input) == ("hider", "belief") and "file name" in s.sources["role"]
    with pytest.raises(ProvenanceError, match="no recorded"):
        resolve(ckpts["bare"])
    with pytest.raises(ProvenanceError, match="conflicting actor_input"):
        resolve(ckpts["conflict"])
    with pytest.raises(ProvenanceError, match="cannot play the seeker"):
        resolve(ckpts["prior_hider_old"], expect_role="seeker")
    o = resolve(ckpts["bare"], override={"actor_input": "prior", "role": "seeker"})
    assert (o.actor_input, o.role, o.sources["actor_input"]) == ("prior", "seeker", ["override"])
    with pytest.raises(ProvenanceError, match="contradicts"):
        resolve(ckpts["prior_hider_old"], override={"actor_input": "belief"})
    assert parse_override("a/b.pt:actor_input=prior,role=hider") == ("a/b.pt", {"actor_input": "prior", "role": "hider"})


def _capture(store: dict):
    def on_load(role: int, agent: CamAgent, prov) -> None:
        actor = agent._task_behavior.actor
        rec = store.setdefault(role, {"grid": [], "feat": [], "mask": [], "agent": agent, "prov": prov})
        actor.register_forward_pre_hook(lambda m, args: rec["feat"].append(args[0].detach().clone()) or rec["mask"].append(m.mask.detach().clone()))
        actor.grid.register_forward_pre_hook(lambda m, args: rec["grid"].append(args[0].detach().clone()))
    return on_load


def _check_grids(rec: dict, mode: str) -> None:
    assert rec["grid"], "the actor never ran"
    head = rec["agent"]._wm.heads["belief"]
    for p, feat, mask in zip(rec["grid"], rec["feat"], rec["mask"]):
        uniform = mask / mask.sum(-1, keepdim=True)
        if mode == "prior":
            assert torch.allclose(p, uniform.expand_as(p), atol=1e-7)
        else:
            with torch.no_grad():
                expected = torch.softmax(masked_logits(head(feat), mask), -1)
            assert torch.allclose(p, expected, atol=1e-6)
            assert (p - uniform).abs().max() > 1e-4, "a belief actor must not be reading the uniform prior"
        assert (p[mask == 0] < 1e-6).all()


@pytest.mark.parametrize("seeker,hider,modes", [
    ("belief_seeker_new", "prior_hider_old", ("belief", "prior")),
    ("prior_seeker_old", "selfplay_gen1_hider", ("prior", "belief")),
])
def test_evaluation_feeds_each_actor_its_own_grid(ckpts, seeker: str, hider: str, modes: tuple[str, str]) -> None:
    ev = _evaluate_module()
    store: dict = {}
    out = ev.evaluate(f"agent:{ckpts[seeker]}", f"agent:{ckpts[hider]}", rounds=2, envs=2, workers=1, round_steps=6,
                      maps="G0", on_load=_capture(store))
    for role, mode in zip((C.SEEKER, C.HIDER), modes):
        _check_grids(store[role], mode)
        rec = out["learned"][C.ROLE_NAMES[role]]
        assert rec["actor_input"] == mode and rec["role"] == C.ROLE_NAMES[role] and len(rec["sha256"]) == 64
    assert [r["seed"] for r in out["per_round"]] == [C.EVAL_SEED0, C.EVAL_SEED0 + 1]
    r0 = out["per_round"][0]
    assert {"seeker_cells_2m", "seeker_first_sighting_step", "seeker_sightings", "seeker_action_entropy",
            "hider_action_entropy"} <= set(r0) and 0.0 <= r0["seeker_action_entropy"] <= np.log(C.NUM_ACTIONS) + 1e-9


def test_evaluation_refuses_missing_provenance_unless_overridden(ckpts) -> None:
    ev = _evaluate_module()
    with pytest.raises(ProvenanceError):
        ev.evaluate(f"agent:{ckpts['bare']}", "scripted_medium", rounds=1, envs=1, workers=1, round_steps=3, maps="G0")
    store: dict = {}
    out = ev.evaluate(f"agent:{ckpts['bare']}", "scripted_medium", rounds=1, envs=1, workers=1, round_steps=3, maps="G0",
                      overrides=[f"{ckpts['bare']}:actor_input=prior,role=seeker,configs=camgame+tiny_cpu"], on_load=_capture(store))
    _check_grids(store[C.SEEKER], "prior")
    assert out["learned"]["seeker"]["override"] == {"actor_input": "prior", "role": "seeker", "configs": "camgame+tiny_cpu"}
    assert out["learned"]["seeker"]["configs"] == CONFIGS
    assert np.isfinite(out["summary"]["tags_per_round"]["mean"])


def test_frozen_opponent_pool_builds_each_checkpoint_as_trained(ckpts, tmp_path) -> None:
    """Self-play and the arms trainer load frozen opponents through Pool.load: same resolution, no default."""
    from dreamer.camgame_selfplay import Pool

    pool = Pool(tmp_path / "pool", load_config(CONFIGS))  # this config (belief) must NOT decide the opponents' mode
    assert pool.load(ckpts["prior_hider_old"], expect_role=C.HIDER)._task_behavior.actor.input_mode == "prior"
    assert pool.load(ckpts["selfplay_gen1_hider"], expect_role=C.HIDER)._task_behavior.actor.input_mode == "belief"
    assert pool.provenance[str(ckpts["prior_hider_old"])].actor_input == "prior"
    with pytest.raises(ProvenanceError):
        pool.load(ckpts["prior_hider_old"], expect_role=C.SEEKER)
