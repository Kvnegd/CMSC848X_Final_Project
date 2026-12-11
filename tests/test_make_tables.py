"""scripts/make_tables.py: grouping by method/role/seed, bootstrap cells, cross-play matrices."""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib

import pytest

from hideseek.eval.evaluate import evaluate, write_json

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_tables", ROOT / "scripts" / "make_tables.py")
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)


@pytest.fixture(scope="module")
def real_eval() -> dict:
    """A real evaluator JSON (scripted vs scripted, 1 episode per preset), round-tripped through JSON."""
    return json.loads(json.dumps(mt_safe(evaluate("scripted_medium", "scripted_medium", n_per_preset=1, n_envs=4))))


def mt_safe(d: dict) -> dict:
    from hideseek.eval.evaluate import _nan_to_none

    return _nan_to_none(d)


def _learned(base: dict, method: str, role: str, seed: int, capture: float, meta: bool) -> dict:
    d = copy.deepcopy(base)
    d[role] = f"dreamer:runs/s1/{method}/{role}/s{seed}/gen0_{role}.pt"
    d["run_meta"] = {role: {"method": method, "role": role, "seed": seed}} if meta else {role: None}
    d["results"]["mode"]["overall"]["capture_rate"] = capture
    return d


def test_tables_group_seeds_and_bootstrap(tmp_path: pathlib.Path, real_eval: dict) -> None:
    runs = tmp_path / "runs"
    caps = {0: 0.2, 1: 0.4, 2: 0.6}
    for s, c in caps.items():  # seed 0 has no run_meta: method/role/seed come from the path
        write_json(_learned(real_eval, "ours", "seeker", s, c, meta=s != 0),
                   runs / f"s1/ours/seeker/s{s}/eval/gen0_seeker.json")
    write_json(_learned(real_eval, "dv3", "seeker", 0, 0.9, meta=True), runs / "s1/dv3/seeker/s0/eval/gen0_seeker.json")
    write_json(real_eval, runs / "baselines/eval/scripted.json")
    (runs / "s1/ours/seeker/s0/metrics.json").write_text("{}")  # not under eval/: ignored
    (runs / "s1/ours/seeker/s0/eval/broken.json").write_text("{")  # unreadable: skipped with a note
    notes: list[str] = []
    evals, cross = mt.load(runs, notes.append)
    key = ("ours", "seeker", "scripted_medium", "gen0_seeker", "mode")
    assert set(evals[key]) == {0, 1, 2} and not cross
    assert ("scripted_medium", "seeker", "scripted_medium", "scripted", "mode") in evals
    assert any("broken.json" in n for n in notes)
    s = mt.summarize([0.2, 0.4, 0.6])
    assert s["mean"] == pytest.approx(0.4) and s["n"] == 3 and s["lo"] < 0.4 < s["hi"]
    assert mt.fmt(s).startswith("0.400 ± ") and mt.fmt(mt.summarize([0.5])) == "0.500"
    assert mt.fmt(mt.summarize([float("nan")])) == "–"
    text, long = mt.build(runs, log=notes.append)
    row = next(line for line in text.splitlines() if line.startswith("| ours | seeker"))
    assert "| 3 | 0.400 ± " in row
    assert "| dv3 | seeker | scripted_medium | gen0_seeker | 1 | 0.900 |" in text
    cap = [r for r in long if r["method"] == "ours" and r["metric"] == "capture"]
    assert len(cap) == 1 and cap[0]["n"] == 3
    assert "## 5. Capture rate per preset" in text and "## 6. Stage 2 cross-play" in text


def test_crossplay_matrix_mean_across_seeds(tmp_path: pathlib.Path) -> None:
    runs = tmp_path / "runs"
    for seed, c in ((0, 0.2), (1, 0.6)):
        d = {"hiders": ["gen0", "gen1"], "seekers": ["gen0", "scripted_medium"], "episodes_per_cell": 8,
             "action_mode": "mode", "capture_rate": [[c, 0.5], [None, 1.0]], "hider_survival_ratio": [], "cells": {},
             "run_meta": {}}
        write_json(d, runs / f"s2/ours/s{seed}/eval/crossplay_full.json")
    text, long = mt.build(runs, log=lambda s: None)
    assert "**ours — crossplay_full** (seeds 0, 1" in text
    assert "| gen0 | 0.40 ± " in text and "| gen1 | – | 1.00 ± 0.00 |" in text
    assert {r["opponent"] for r in long} == {"gen0|gen0", "gen0|scripted_medium", "gen1|gen0", "gen1|scripted_medium"}
