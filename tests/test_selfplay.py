"""Stage 2 self-play (AGENTS.md §9): frozen opponent, opponent pool, chain script, env freeze."""

from __future__ import annotations

import collections
import json
import os
import pathlib
import re
import subprocess

import numpy as np
import pytest
import torch

from hideseek.bots.seeker_bot import SeekerBot
from hideseek.env import constants as C
from hideseek.env.adapters.single_agent import SingleAgentEnv
from hideseek.selfplay import frozen_opponent as fo
from hideseek.selfplay.opponent_pool import OpponentPool, make_opponent_factory, mixture_weights
from tests.nm512_utils import hideseek_suite, make_agent, tiny_config, tools

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHAIN = ROOT / "scripts" / "lab" / "run_stage2_chain.sh"


# ------------------------------------------------------------------------------------------ freeze
def test_env_package_matches_the_env_v2_tag() -> None:
    """Stage 2 work must not change hideseek/env: no diff against the env-v3 tag, committed or not."""
    tag = subprocess.run(["git", "rev-parse", "-q", "--verify", "env-v3^{commit}"], cwd=ROOT, capture_output=True,
                         text=True)
    assert tag.returncode == 0, "tag env-v3 not found: run `git fetch --tags`"
    diff = subprocess.run(["git", "diff", "--name-only", "env-v3", "--", "hideseek/env"], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout
    untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "hideseek/env"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout
    assert diff == "" and untracked == "", f"hideseek/env differs from env-v3:\n{diff}{untracked}"


# -------------------------------------------------------------------------------------------- pool
def _fake_pool(tmp_path: pathlib.Path, names: list[str]) -> pathlib.Path:
    for n in names:
        (tmp_path / n).write_bytes(b"x")
    return tmp_path


def test_mixture_weights() -> None:
    assert mixture_weights(1) == (0.8, 0.0, 0.2)
    assert mixture_weights(3) == (0.5, 0.3, 0.2)
    with pytest.raises(ValueError):
        mixture_weights(0)


def test_pool_samples_50_30_20_from_the_opponent_role_only(tmp_path: pathlib.Path) -> None:
    pool_dir = _fake_pool(tmp_path, ["gen0_seeker.pt", "gen2_seeker.pt", "gen4_seeker.pt", "gen1_hider.pt",
                                     "gen3_hider.pt", "notes.txt"])
    loaded = []

    def loader(path, cfg, role):
        loaded.append((path.name, role))
        return f"agent:{path.name}"

    pool = OpponentPool(pool_dir, C.SEEKER, config=None, loader=loader)
    assert sorted(pool.gens) == [0, 2, 4] and pool.latest == 4 and pool.older == [0, 2]
    rng = np.random.default_rng(0)
    picks = collections.Counter()
    for _ in range(10_000):
        opp = pool(rng)
        picks["scripted" if isinstance(opp, SeekerBot) else opp.agent] += 1
    n = sum(picks.values())
    assert picks["agent:gen4_seeker.pt"] / n == pytest.approx(0.5, abs=0.02)
    assert picks["agent:gen0_seeker.pt"] / n == pytest.approx(0.15, abs=0.02)
    assert picks["agent:gen2_seeker.pt"] / n == pytest.approx(0.15, abs=0.02)
    assert picks["scripted"] / n == pytest.approx(0.2, abs=0.02)
    # Each checkpoint is loaded once and shared; the Hider generations are never used.
    assert sorted(loaded) == [("gen0_seeker.pt", "seeker"), ("gen2_seeker.pt", "seeker"), ("gen4_seeker.pt", "seeker")]
    # The same RNG stream reproduces the same choices.
    a = [str(getattr(pool(np.random.default_rng(s)), "agent", "scripted")) for s in range(20)]
    b = [str(getattr(pool(np.random.default_rng(s)), "agent", "scripted")) for s in range(20)]
    assert a == b


def test_pool_with_one_generation_is_80_20_and_empty_pool_fails(tmp_path: pathlib.Path) -> None:
    pool = OpponentPool(_fake_pool(tmp_path, ["gen0_hider.pt"]), C.HIDER, None, loader=lambda p, c, r: "a")
    rng = np.random.default_rng(1)
    frozen = sum(hasattr(pool(rng), "agent") for _ in range(10_000))
    assert frozen / 10_000 == pytest.approx(0.8, abs=0.02)
    with pytest.raises(ValueError):
        OpponentPool(tmp_path, C.SEEKER, None, loader=lambda p, c, r: "a")  # no gen*_seeker.pt


# ------------------------------------------------------------------------------- frozen Dreamer
@pytest.fixture
def tiny_ckpt(tmp_path: pathlib.Path):
    """A tiny untrained Seeker checkpoint (random but fixed weights) and the config to rebuild it."""
    cfg = tiny_config("ours", tmp=tmp_path)
    cfg.task = "hideseek_seeker"
    torch.manual_seed(0)
    agent, _ = make_agent(cfg, tmp_path)
    path = tmp_path / "gen0_seeker.pt"
    torch.save({"agent_state_dict": agent.state_dict(),
                "optims_state_dict": tools.recursively_collect_optim_state_dict(agent)}, path)
    fo._AGENTS.clear()
    yield path, cfg
    fo._AGENTS.clear()


def _play(env: SingleAgentEnv, seed: int, steps: int = 60) -> list:
    out = [env.reset(seed=seed).obs.copy()]
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        st = env.step(int(rng.integers(C.NUM_ACTIONS)))
        out.append(st.obs.copy())
        if st.is_last:
            break
    return out


def test_frozen_dreamer_opponent_is_frozen_deterministic_and_public_only(tiny_ckpt, monkeypatch) -> None:
    path, cfg = tiny_ckpt
    agent = fo.load_frozen_agent(path, cfg, "seeker")
    assert fo.load_frozen_agent(path, cfg, "seeker") is agent  # weights shared per process
    assert not any(p.requires_grad for p in agent.parameters())
    before = {k: v.clone() for k, v in agent.state_dict().items()}
    seen, firsts = [], []
    orig = agent._policy

    def spy(obs, state, training):
        assert training is False
        seen.append(set(obs))
        firsts.append(bool(obs["is_first"][0]))
        return orig(obs, state, training)

    monkeypatch.setattr(agent, "_policy", spy)
    env = SingleAgentEnv("hider", make_opponent_factory(f"ckpt:{path}", C.SEEKER, cfg))
    run1 = _play(env, seed=3)
    n1 = len(firsts)
    run2 = _play(env, seed=3)
    assert all(np.array_equal(a, b) for a, b in zip(run1, run2)) and len(run1) == len(run2)
    # Own public keys + flags only; is_first exactly on each episode's first step.
    public = {k for k, _, _ in C.OBS_LAYOUT} | {"is_first", "is_last", "is_terminal"}
    assert seen and all(keys == public for keys in seen)
    assert firsts[0] and firsts[n1] and sum(firsts) == 2
    for k, v in agent.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_make_env_resolves_pool_opponents(tiny_ckpt, tmp_path: pathlib.Path) -> None:
    path, cfg = tiny_ckpt
    cfg.opponent = f"pool:{path.parent}"
    env = hideseek_suite.make_env("hider", cfg, "train", 0)
    obs = env.reset()
    assert "priv_opp_pos" in obs  # the learner's own training keys
    for _ in range(40):
        obs, _, done, _ = env.step(8)
        if done:
            break
    assert isinstance(env._env._opp_factory, OpponentPool)
    assert sum(env._env._opp_factory.counts.values()) == 1


# ----------------------------------------------------------------------------------- chain script
def _chain(tmp_path: pathlib.Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    full = {**os.environ, "RUNS": str(tmp_path), "GPU": "cpu", **env}
    return subprocess.run(["bash", str(CHAIN), *args], cwd=ROOT, env=full, capture_output=True, text=True,
                          timeout=1800)


def test_chain_dry_run_plan(tmp_path: pathlib.Path) -> None:
    out = _chain(tmp_path, "ours", "1", DRY_RUN="1")
    assert out.returncode == 0, out.stderr
    phases = re.findall(r"^\s*(\d+)\. (hider|seeker) +(\S+)\s+\[(.*?)\]\n\s+init_from (\S+),", out.stdout, flags=re.M)
    assert [(int(k), r) for k, r, *_ in phases] == [(k, "hider" if k % 2 else "seeker") for k in range(1, 9)]
    inits = {int(k): i for k, _, _, _, i in phases}
    assert inits[1].endswith("gens/gen0_hider.pt") and inits[2].endswith("gens/gen0_seeker.pt")
    assert inits[3].endswith("gens/gen1_hider.pt") and inits[8].endswith("gens/gen3_seeker.pt")
    assert "save gen1_seeker" in out.stdout and "save gen4_seeker" in out.stdout  # per-role generation index
    assert out.stdout.count("MISSING") == 2
    assert _chain(tmp_path, "ppo", "0", DRY_RUN="1").returncode != 0  # only ours / dv3 chains


@pytest.mark.slow
def test_stage2_chain_two_phases_smoke_tiny(tmp_path: pathlib.Path) -> None:
    """End to end on CPU: Stage 1 gen0 for both roles, then a 2-phase chain, then a no-op re-run."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    for role in ("seeker", "hider"):
        subprocess.run(["pixi", "run", "--frozen", "python", "dreamer/nm512/dreamer.py", "--configs", "hideseek", "ours",
                        "smoke_tiny", "--task", f"hideseek_{role}", "--seed", "0", "--logdir",
                        str(tmp_path / "s1" / "ours" / role / "s0"), "--save_gen", f"gen0_{role}"],
                       cwd=ROOT, env=env, check=True, capture_output=True, timeout=900)
    knobs = dict(EXTRA_CONFIGS="smoke_tiny stage2_smoke", CROSSPLAY_EPISODES="4", CROSSPLAY_ENVS="4",
                 CHAIN_FOREGROUND="1")
    out = _chain(tmp_path, "ours", "0", "2", **knobs)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    chain = tmp_path / "s2" / "ours" / "s0"
    gens = sorted(p.name for p in (chain / "gens").glob("gen*.pt"))
    assert gens == ["gen0_hider.pt", "gen0_seeker.pt", "gen1_hider.pt", "gen1_seeker.pt"]
    assert (chain / "gens" / "gen1_hider.run_meta.json").exists()
    log1 = (chain / "phase1_hider" / "train.log").read_text()
    assert "Initialized from" in log1 and "gen0_hider.pt" in log1 and "World-model warm-up: 5 updates." in log1
    meta2 = json.loads((chain / "phase2_seeker" / "run_meta.json").read_text())
    assert meta2["opponent"] == f"pool:{chain / 'gens'}" and meta2["init_from"].endswith("gen0_seeker.pt")
    assert [pathlib.Path(f["file"]).name for f in meta2["opponent_pool"]] == ["gen0_hider.pt", "gen1_hider.pt"]
    assert meta2["git"]["env_matches_freeze_tag"] is True
    inc = json.loads((chain / "eval" / "crossplay_gen1_seeker.json").read_text())
    assert inc["seekers"] == ["gen1"] and inc["hiders"] == ["gen0", "gen1", "scripted_medium"]
    full = json.loads((chain / "eval" / "crossplay_full.json").read_text())
    assert full["hiders"] == ["gen0", "gen1", "scripted_medium"] and full["seekers"] == ["gen0", "gen1", "scripted_medium"]
    # Re-running a finished chain trains nothing and overwrites nothing.
    stamp = {p: p.stat().st_mtime_ns for p in (chain / "gens").iterdir()}
    again = _chain(tmp_path, "ours", "0", "2", **knobs)
    assert again.returncode == 0 and "training in" not in again.stdout
    assert {p: p.stat().st_mtime_ns for p in (chain / "gens").iterdir()} == stamp
