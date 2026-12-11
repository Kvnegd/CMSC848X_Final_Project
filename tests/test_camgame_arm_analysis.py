"""Paired matched-arm analysis (hideseek/camgame/arm_analysis.py) on synthetic evaluation records."""

from __future__ import annotations

import copy
import random

import numpy as np
import pytest

from hideseek.camgame.arm_analysis import AnalysisError, analyse, row_from_eval

GAME = {"round_steps": 450, "freeze_steps": 25, "seeker_turn_while_frozen": True, "hider_burst_steps": 7,
        "hider_burst_speed": 4.4175, "seeker_speed": 3.0, "hider_speed": 2.85, "image_size": 64}


def ev(role: str, arm: str, seed: int, tags: list[float], opp: str = "scripted_medium", maps: str = "train",
       wm: str = "W" * 64, game: dict | None = None, round_seeds: list[int] | None = None) -> dict:
    other = "hider" if role == "seeker" else "seeker"
    rs = round_seeds or list(range(60_000, 60_000 + len(tags)))
    return {
        "schema": 2, role: f"agent:runs/arms/{role}/{arm}_s{seed}/final.pt", other: opp, "maps": maps,
        "map_pool": ["G1000", "G1001"] if maps == "heldout" else ["H", "G0"], "game": dict(game or GAME),
        "learned": {role: {"role": role, "actor_input": arm, "run_kind": "arm", "training_seed": seed,
                           "sha256": f"{role}{arm}{seed}".ljust(64, "0"), "path": "x", "world_model": {"sha256": wm},
                           "sampled_actions": False}},
        "per_round": [{"seed": s, "tags": t} for s, t in zip(rs, tags)],
    }


def run(evals: list[dict], **kw) -> dict:
    return analyse([row_from_eval(e, f"f{i}") for i, e in enumerate(evals)], n_boot=400, **kw)


def only(res: dict) -> dict:
    assert len(res["results"]) == 1
    return next(iter(res["results"].values()))


def matrix(role: str, belief: list[list[float]], prior: list[list[float]], **kw) -> list[dict]:
    return [ev(role, "belief", s, t, **kw) for s, t in enumerate(belief)] + [ev(role, "prior", s, t, **kw) for s, t in enumerate(prior)]


@pytest.mark.parametrize("role,shift,expected", [("seeker", +1.0, "beneficial"), ("seeker", -1.0, "harmful"),
                                                 ("hider", -1.0, "beneficial"), ("hider", +1.0, "harmful")])
def test_verdict_direction_per_role(role: str, shift: float, expected: str) -> None:
    rng = np.random.default_rng(0)
    prior = [list(rng.integers(0, 5, size=40).astype(float)) for _ in range(3)]
    belief = [[t + shift for t in p] for p in prior]
    r = only(run(matrix(role, belief, prior)))
    assert r["verdict"] == expected and r["difference"] == pytest.approx(shift) and r["paired_seeds"] == 3
    assert r["status"] == "complete"


def test_identical_scores_give_zero_and_a_zero_width_interval() -> None:
    p = [[1.0, 3.0, 0.0, 2.0]] * 2
    r = only(run(matrix("seeker", p, p)))
    assert r["difference"] == 0.0 and r["ci95"] == [0.0, 0.0] and r["verdict"] == "inconclusive"


def test_row_order_and_round_order_do_not_matter() -> None:
    rng = np.random.default_rng(1)
    evals = matrix("hider", [list(rng.integers(0, 6, 30).astype(float)) for _ in range(3)],
                   [list(rng.integers(0, 6, 30).astype(float)) for _ in range(3)])
    a = only(run(evals))
    shuffled = copy.deepcopy(evals)
    random.Random(0).shuffle(shuffled)
    for e in shuffled:
        random.Random(1).shuffle(e["per_round"])
    b = only(run(shuffled))
    assert a["difference"] == pytest.approx(b["difference"]) and a["per_seed"] == b["per_seed"]


def test_pairs_by_round_seed_not_position() -> None:
    b = ev("seeker", "belief", 0, [5.0, 0.0], round_seeds=[60_000, 60_001])
    q = ev("seeker", "prior", 0, [0.0, 5.0], round_seeds=[60_001, 60_000])  # same rounds, listed in another order
    r = only(run([b, q]))
    assert r["difference"] == 0.0


def test_missing_partner_is_reported_not_hidden() -> None:
    evals = matrix("seeker", [[1.0, 2.0], [2.0, 2.0], [0.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]])  # prior seed 2 missing
    res = run(evals)
    r = only(res)
    cov = next(iter(res["coverage"].values()))
    assert cov["missing_partner"] == [2] and r["paired_seeds"] == 2 and r["status"] == "partial"


def test_unmatched_round_seeds_are_counted() -> None:
    b = ev("seeker", "belief", 0, [1.0, 1.0, 1.0], round_seeds=[1, 2, 3])
    q = ev("seeker", "prior", 0, [0.0, 0.0], round_seeds=[1, 2])
    res = run([b, q])
    assert next(iter(res["coverage"].values()))["unmatched_round_seeds"] == {"0": 1}
    assert only(res)["per_seed"]["0"]["paired_rounds"] == 2


def test_duplicates_and_mismatches_are_errors() -> None:
    with pytest.raises(AnalysisError, match="duplicate"):
        run([ev("seeker", "belief", 0, [1.0]), ev("seeker", "belief", 0, [2.0]), ev("seeker", "prior", 0, [1.0])])
    with pytest.raises(AnalysisError, match="different world models"):
        run([ev("seeker", "belief", 0, [1.0], wm="A" * 64), ev("seeker", "prior", 0, [1.0], wm="B" * 64)])
    with pytest.raises(AnalysisError, match="provenance"):
        row_from_eval({"per_round": [], "seeker": "agent:x.pt", "hider": "scripted_medium"}, "old.json")
    with pytest.raises(AnalysisError, match="twice"):
        row_from_eval(ev("seeker", "belief", 0, [1.0, 2.0], round_seeds=[5, 5]))


def test_different_game_maps_or_opponent_are_separate_conditions() -> None:
    slow = dict(GAME, round_steps=600, freeze_steps=30)
    evals = [ev("seeker", "belief", 0, [1.0]), ev("seeker", "prior", 0, [1.0], game=slow),  # never paired across games
             ev("seeker", "belief", 0, [2.0], maps="heldout"), ev("seeker", "prior", 0, [1.0], maps="heldout"),
             ev("seeker", "belief", 0, [2.0], opp="lastseen_cam")]
    res = run(evals)
    assert len(res["results"]) == 4
    statuses = sorted(r["status"] for r in res["results"].values())
    assert statuses == ["complete", "no complete pair", "no complete pair", "no complete pair"]
    held = [r for r in res["results"].values() if r["maps"]["split"] == "heldout"][0]
    assert held["difference"] == 1.0


def test_interval_states_its_conditioning() -> None:
    r = only(run(matrix("seeker", [[1.0, 2.0]], [[1.0, 1.0]])))
    assert "1 frozen world model" in r["conditions_on"] and "only evaluation-start variability" in r["conditions_on"]
