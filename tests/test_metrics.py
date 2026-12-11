"""hideseek/eval/metrics.py: aggregation, RMSE units, bootstrap CI."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hideseek.env import constants as C
from hideseek.eval.metrics import (
    EpisodeRecord,
    ProbeStats,
    aggregate,
    aggregate_by_preset,
    SINCE_ONSET_BINS,
    analysis_metrics,
    bootstrap_ci,
    episode_analysis,
    rmse_m,
    tag1_window_has_onset,
)


def rec(seed, preset="A", length=150, tag1=None, tag2=None, ret=-2.4, occ=(60, 30), contact=(100, 120),
        occ_contact=(20, 10), onsets=(2, 1), probes=None, onset_t=None):
    return EpisodeRecord(seed=seed, preset=preset, length=length, tag1_t=tag1, tag2_t=tag2, seeker_return=ret,
                         pursuit_steps=length - C.PREP_STEPS + 1, occluded_steps={"seeker": occ[0], "hider": occ[1]},
                         contact_steps={"seeker": contact[0], "hider": contact[1]},
                         occluded_after_contact={"seeker": occ_contact[0], "hider": occ_contact[1]},
                         occlusion_onsets={"seeker": onsets[0], "hider": onsets[1]}, probes=probes or {},
                         onset_t=onset_t or {})


def test_task_metrics() -> None:
    recs = [
        rec(0, length=150),  # survived
        rec(1, length=100, tag1=80, tag2=100, ret=13.0),  # captured
        rec(2, length=150, tag1=50, ret=1.0, preset="B"),  # tag 1 only
    ]
    m = aggregate(recs)
    assert m["n_episodes"] == 3
    assert m["capture_rate"] == pytest.approx(1 / 3)
    assert m["tag1_rate"] == pytest.approx(2 / 3)
    assert m["steps_to_tag1"] == pytest.approx(((80 - 30) + (50 - 30)) / 2)
    assert m["steps_to_tag2"] == pytest.approx(100 - 30)
    assert m["hider_survival_ratio"] == pytest.approx((1 + 100 / 150 + 1) / 3)
    assert m["seeker_return"] == pytest.approx((-2.4 + 13 + 1) / 3) and m["hider_return"] == -m["seeker_return"]
    pursuit = sum(r.pursuit_steps for r in recs)
    assert m["occlusion_fraction"]["seeker"] == pytest.approx(180 / pursuit)
    assert m["occlusion_after_contact_fraction"]["seeker"] == pytest.approx(60 / 300)
    assert m["occlusion_onsets_per_episode"]["hider"] == pytest.approx(1.0)
    assert "probe" not in m
    by = aggregate_by_preset(recs)
    assert set(by) == {"A", "B"} and by["B"]["n_episodes"] == 1


def test_tag_window_metrics() -> None:
    recs = [
        rec(0, length=150),  # no tag: not in any tag statistic
        rec(1, length=100, tag1=80, tag2=100, onset_t={"seeker": [60, 85]}),  # onset inside the window
        rec(2, length=120, tag1=90, tag2=120, onset_t={"seeker": [90, 120], "hider": [95]}),  # only at the edges
        rec(3, length=150, tag1=110, onset_t={"seeker": [140]}),  # no tag 2: window runs to the end
        rec(4, length=130, tag1=100, tag2=130, onset_t={"hider": [110]}),  # only the Hider lost sight
    ]
    assert [tag1_window_has_onset(r) for r in recs] == [None, True, False, True, False]
    m = aggregate(recs)
    assert m["tag_gap_n"] == 3 and m["tag1_without_tag2"] == 1
    assert m["tag_gap_median"] == pytest.approx(30.0)  # gaps 20, 30, 30
    assert m["tag_gap_mean"] == pytest.approx(80 / 3)
    assert m["tag1_followed_by_onset_fraction"] == pytest.approx(2 / 4)
    empty = aggregate([rec(0)])
    assert math.isnan(empty["tag_gap_median"]) and math.isnan(empty["tag1_followed_by_onset_fraction"])


def test_probe_rmse_in_metres() -> None:
    p = ProbeStats(occ_sse=0.04 * 4, occ_n=4, vis_sse=0.01 * 2, vis_n=2)
    p.imag_mean_sse[0], p.imag_best_sse[0], p.imag_n[0] = 0.09, 0.01, 1
    m = aggregate([rec(0, probes={"seeker": p})])
    pr = m["probe"]["seeker"]
    assert pr["rmse_occ_m"] == pytest.approx(7.5 * 0.2)
    assert pr["rmse_vis_m"] == pytest.approx(7.5 * 0.1)
    assert pr["rmse_imag_mean_m"][0] == pytest.approx(7.5 * 0.3)
    assert pr["rmse_imag_best_m"][0] == pytest.approx(7.5 * 0.1)
    assert math.isnan(pr["rmse_imag_mean_m"][1]) and pr["imag_onsets"][1] == 0
    assert math.isnan(rmse_m(0.0, 0))


def test_bootstrap_ci() -> None:
    rng = np.random.default_rng(0)
    mean, lo, hi = bootstrap_ci([0.5, 0.6, 0.7], rng)
    assert mean == pytest.approx(0.6) and lo <= mean <= hi
    assert bootstrap_ci([1.0, 1.0], rng) == (1.0, 1.0, 1.0)
    assert all(math.isnan(v) for v in bootstrap_ci([], rng))
    assert aggregate([]) == {"n_episodes": 0}


# --- analysis metrics on synthetic episodes (docs/PRELAUNCH_PLAN.md exhibits 2, 4-6) ----------------------
P = C.PREP_STEPS
M = 1 / C.POS_NORM  # one metre in normalized units


def _trace(L: int, seeker_vis: dict, hider_vis: dict | None = None):
    """Static agents 4 m apart; visibility set per step from {t: bool} (default hidden)."""
    sp = np.zeros((L + 1, 2))
    hp = np.tile([4 * M, 0.0], (L + 1, 1))
    ss = np.array([seeker_vis.get(t, False) for t in range(L + 1)])
    hs = np.array([(hider_vis or {}).get(t, False) for t in range(L + 1)])
    return sp, hp, ss, hs


def test_rmse_by_steps_since_onset_and_in_the_tag_window() -> None:
    L = 40
    vis = {t: True for t in (30, 31, 32, 33, 38)}  # onsets at t = 34 (hidden 34-37) and t = 39 (hidden 39-40)
    sp, hp, ss, hs = _trace(L, vis)
    err = np.full(L + 1, np.nan)
    err[P:] = np.arange(P, L + 1) * 1e-3  # squared error = t / 1000
    a = episode_analysis(sp, hp, ss, hs, {"seeker": err}, tag1_t=35, tag2_t=38)
    so = a["since_onset"]["seeker"]
    assert so["n"][:4] == [2, 2, 1, 1] and sum(so["n"]) == 6
    assert so["sse"][0] == pytest.approx((34 + 39) * 1e-3) and so["sse"][3] == pytest.approx(37e-3)
    assert a["tag_window"]["seeker"] == {"sse": pytest.approx((36 + 37 + 38) * 1e-3), "n": 3}
    # An occlusion that never had a sighting before it is not binned; long ones go to the last bin.
    sp, hp, ss, hs = _trace(149, {30: True})
    err = np.full(150, 0.01)
    a = episode_analysis(sp, hp, ss, hs, {"seeker": err})
    n = a["since_onset"]["seeker"]["n"]
    assert len(n) == SINCE_ONSET_BINS and n[0] == 1 and n[-1] == 149 - 31 - (SINCE_ONSET_BINS - 1) + 1
    assert sum(n) == 149 - 30 and a["tag_window"] == {}
    m = analysis_metrics([_with(rec(0, length=149), a)])
    assert m["probe_analysis"]["seeker"]["rmse_since_onset_m"][0] == pytest.approx(C.POS_NORM * 0.1)
    assert math.isnan(m["probe_analysis"]["seeker"]["rmse_tag_window_m"])


def _with(r: EpisodeRecord, analysis: dict) -> EpisodeRecord:
    r.analysis = analysis
    return r


def test_intercept_vs_trail() -> None:
    L = 40
    sp = np.zeros((L + 1, 2))
    hp = np.zeros((L + 1, 2))
    hp[: P + 1] = [0.0, 5 * M]  # seen at (0, 5) at t = 30
    hp[P + 1 :] = [6 * M, 0.0]  # then hidden at (6, 0)
    for t in range(P + 1, L + 1):  # the Seeker heads east 0.2 m per step from t = 31
        sp[t] = [(t - P - 1) * 0.2 * M, 0.0]
    ss = np.zeros(L + 1, bool)
    ss[P] = True
    a = episode_analysis(sp, hp, ss, np.zeros(L + 1, bool))["intercept"]
    assert a["n"] == L - P - 1  # moving steps 31..39 (t = 40 has no next step)
    assert a["cos_true_sum"] / a["n"] == pytest.approx(1.0)
    assert a["cos_last_sum"] / a["n"] < 0.0 and a["true_closer_n"] == a["n"]
    # A Seeker heading for the last-seen spot (north) instead counts as trailing.
    sp2 = np.zeros((L + 1, 2))
    for t in range(P + 1, L + 1):
        sp2[t] = [0.0, (t - P - 1) * 0.2 * M]
    b = episode_analysis(sp2, hp, ss, np.zeros(L + 1, bool))["intercept"]
    assert b["cos_last_sum"] / b["n"] == pytest.approx(1.0) and b["true_closer_n"] == 0
    m = analysis_metrics([_with(rec(0, length=L), a_full) for a_full in
                          (episode_analysis(sp, hp, ss, np.zeros(L + 1, bool)), episode_analysis(sp2, hp, ss, np.zeros(L + 1, bool)))])
    assert m["intercept_vs_trail"]["true_closer_fraction"] == pytest.approx(0.5)


def test_hider_behaviors() -> None:
    L = 44
    vis = {t: True for t in (30, 31, 36, 37)}  # breaks at t = 32 and t = 38
    sp, hp, ss, hs = _trace(L, vis, hider_vis={31: True})  # the Hider watched the Seeker before the first break
    step = 0.2 * M
    x = 4 * M
    for t in range(L + 1):  # Hider zig-zags while hidden at t = 38..44: east, east, west, west, east, east
        hp[t] = [x, 0.0]
        if 38 <= t < L:
            x += step if (t - 38) % 4 < 2 else -step
    a = episode_analysis(sp, hp, ss, hs)["hider"]
    assert a["los_breaks"] == 2 and a["los_breaks_watching"] == 1
    assert a["moving_pairs_hidden"] == 5 and a["reversals_hidden"] == 2  # pairs (38,39)...(42,43)
    assert a["hidden_steps"] == (L - P + 1) - 4 and a["pursuit_steps"] == L - P + 1
    m = analysis_metrics([_with(rec(0, length=L), episode_analysis(sp, hp, ss, hs))])["hider_behavior"]
    assert m["los_breaks_per_episode"] == 2 and m["reversal_rate_hidden"] == pytest.approx(2 / 5)
    assert m["time_hidden_s_per_episode"] == pytest.approx(((L - P + 1) - 4) * C.DT)
    assert analysis_metrics([rec(0)]) == {}  # records without traces add nothing
