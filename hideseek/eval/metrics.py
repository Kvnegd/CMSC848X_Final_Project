"""Episode records and aggregate metrics for the paper (AGENTS.md §8).

All positions inside records are normalized (x / 7.5, y / 7.5) like ``priv_opp_pos``. Reported
RMSEs are in metres (x 7.5). Steps are env steps (dt = 0.2 s). "Pursuit" means observation
times t >= 30 (AGENTS.md §3.11).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np

from hideseek.env import constants as C

IMAG_HORIZON: int = 15  # k = 1..15
IMAG_SAMPLES: int = 16  # K
SINCE_ONSET_BINS: int = 31  # RMSE by steps since occlusion onset: s = 0..29, and the last bin is s >= 30
MIN_DIR_DIST_M: float = 0.5  # m: directions to targets closer than this are undefined (intercept vs trail)
REVERSAL_COS: float = -0.5  # consecutive moves more than 120 degrees apart count as a direction reversal


@dataclass
class ProbeStats:
    """Opponent-position probe errors of one agent over one episode (normalized units^2).

    Attributes:
        occ_sse / occ_n: summed squared error and count over pursuit steps where the agent's
            ``opp_visible = 0``.
        vis_sse / vis_n: the same over pursuit steps where ``opp_visible = 1``.
        imag_mean_sse / imag_best_sse / imag_n: per horizon k = 1..15, the summed squared
            error of the K-sample mean and of the best of K prior-rollout decodes, and the
            number of occlusion onsets that reached horizon k.
    """

    occ_sse: float = 0.0
    occ_n: int = 0
    vis_sse: float = 0.0
    vis_n: int = 0
    imag_mean_sse: list = field(default_factory=lambda: [0.0] * IMAG_HORIZON)
    imag_best_sse: list = field(default_factory=lambda: [0.0] * IMAG_HORIZON)
    imag_n: list = field(default_factory=lambda: [0] * IMAG_HORIZON)


@dataclass
class EpisodeRecord:
    """Outcome of one evaluation episode.

    Attributes:
        seed / preset: the episode's identity in the fixed evaluation list.
        length: steps played (tag-2 step or T_MAX).
        tag1_t / tag2_t: the step t at which tag 1 / tag 2 happened (None if not).
        seeker_return: summed Seeker reward (Hider return = -seeker_return).
        pursuit_steps: number of pursuit observations (t >= 30, t <= length).
        occluded_steps: per role ("seeker", "hider"), pursuit observations with opp_visible = 0.
        contact_steps: per role, pursuit observations at or after the agent's first pursuit
            sighting of the opponent ("after contact").
        occluded_after_contact: per role, those of ``contact_steps`` with opp_visible = 0
            (the opponent broke line of sight after being found).
        occlusion_onsets: per role, visible -> occluded transitions during pursuit.
        onset_t: per role, the observation step t of each of those onsets (first occluded step).
        probes: per role, opponent-head probe statistics (only for agents that have a probe).
        analysis: the per-episode sums of :func:`episode_analysis` (empty for records built without
            per-step traces).
    """

    seed: int
    preset: str
    length: int
    tag1_t: Optional[int]
    tag2_t: Optional[int]
    seeker_return: float
    pursuit_steps: int
    occluded_steps: dict
    contact_steps: dict = field(default_factory=dict)
    occluded_after_contact: dict = field(default_factory=dict)
    occlusion_onsets: dict = field(default_factory=dict)
    onset_t: dict = field(default_factory=dict)
    probes: dict = field(default_factory=dict)
    analysis: dict = field(default_factory=dict)

    @property
    def captured(self) -> bool:
        return self.tag2_t is not None

    def to_dict(self) -> dict:
        return asdict(self)


def mean_or_nan(xs: Sequence[float]) -> float:
    """Mean of ``xs``, or NaN for an empty sequence."""
    return float(np.mean(xs)) if len(xs) else float("nan")


def rmse_m(sse: float, n: int) -> float:
    """RMSE in metres from a sum of squared normalized errors and a count (NaN if n = 0)."""
    return C.POS_NORM * math.sqrt(sse / n) if n else float("nan")


def aggregate(records: Iterable[EpisodeRecord]) -> dict:
    """Aggregate episode records into the §8 task metrics.

    Returns a dict with: n_episodes, capture_rate, tag1_rate, steps_to_tag1 /
    steps_to_tag2 (mean steps from pursuit start, over episodes where the tag happened),
    hider_survival_ratio, seeker_return / hider_return, occlusion_fraction per role (pooled
    over pursuit steps), occlusion_after_contact_fraction (pooled over pursuit steps after the
    first pursuit sighting), occlusion_onsets_per_episode, contact_rate, the tag-window
    statistics of :func:`tag_window_metrics`, the analysis metrics of :func:`analysis_metrics`
    (intercept vs trail, Hider behaviors, probe RMSE by steps since onset and in the tag-1 window),
    and, where probes exist, rmse_occ_m / rmse_vis_m and
    rmse_imag_mean_m / rmse_imag_best_m (lists over k = 1..15) per role.
    """
    recs = list(records)
    n = len(recs)
    out: dict = {"n_episodes": n}
    if n == 0:
        return out
    caps = [r for r in recs if r.captured]
    t1 = [r for r in recs if r.tag1_t is not None]
    out["capture_rate"] = len(caps) / n
    out["tag1_rate"] = len(t1) / n
    out["steps_to_tag1"] = mean_or_nan([r.tag1_t - C.PREP_STEPS for r in t1])
    out["steps_to_tag2"] = mean_or_nan([r.tag2_t - C.PREP_STEPS for r in caps])
    out["hider_survival_ratio"] = float(np.mean([r.length / C.T_MAX for r in recs]))
    out.update(tag_window_metrics(recs))
    out.update(analysis_metrics(recs))
    out["seeker_return"] = float(np.mean([r.seeker_return for r in recs]))
    out["hider_return"] = -out["seeker_return"]
    pursuit = sum(r.pursuit_steps for r in recs)
    out["occlusion_fraction"] = {
        role: (sum(r.occluded_steps[role] for r in recs) / pursuit if pursuit else float("nan"))
        for role in C.ROLE_NAMES
    }
    out["occlusion_after_contact_fraction"] = {}
    out["occlusion_onsets_per_episode"] = {}
    out["contact_rate"] = {}
    for role in C.ROLE_NAMES:
        cs = sum(r.contact_steps.get(role, 0) for r in recs)
        oc = sum(r.occluded_after_contact.get(role, 0) for r in recs)
        out["occlusion_after_contact_fraction"][role] = oc / cs if cs else float("nan")
        out["occlusion_onsets_per_episode"][role] = float(np.mean([r.occlusion_onsets.get(role, 0) for r in recs]))
        out["contact_rate"][role] = float(np.mean([r.contact_steps.get(role, 0) > 0 for r in recs]))
    probe_roles = sorted({role for r in recs for role in r.probes})
    if probe_roles:
        out["probe"] = {}
    for role in probe_roles:
        ps = [r.probes[role] for r in recs if role in r.probes]
        occ_sse = sum(p.occ_sse for p in ps)
        occ_n = sum(p.occ_n for p in ps)
        vis_sse = sum(p.vis_sse for p in ps)
        vis_n = sum(p.vis_n for p in ps)
        im_n = [sum(p.imag_n[k] for p in ps) for k in range(IMAG_HORIZON)]
        out["probe"][role] = {
            "rmse_occ_m": rmse_m(occ_sse, occ_n),
            "rmse_vis_m": rmse_m(vis_sse, vis_n),
            "n_occ": occ_n,
            "n_vis": vis_n,
            "rmse_imag_mean_m": [rmse_m(sum(p.imag_mean_sse[k] for p in ps), im_n[k]) for k in range(IMAG_HORIZON)],
            "rmse_imag_best_m": [rmse_m(sum(p.imag_best_sse[k] for p in ps), im_n[k]) for k in range(IMAG_HORIZON)],
            "imag_onsets": im_n,
        }
    return out


def episode_analysis(
    seeker_pos: np.ndarray,
    hider_pos: np.ndarray,
    seeker_sees: np.ndarray,
    hider_sees: np.ndarray,
    probe_err: Optional[dict] = None,
    tag1_t: Optional[int] = None,
    tag2_t: Optional[int] = None,
) -> dict:
    """Per-episode sums for the analysis metrics (docs/PRELAUNCH_PLAN.md exhibits 2 and 4-6).

    Args:
        seeker_pos / hider_pos: ``(L + 1, 2)`` true positions, normalized (÷ 7.5), at observation steps
            t = 0..L (index = t). Evaluator-only: policies never see them.
        seeker_sees / hider_sees: ``(L + 1,)`` each agent's own ``opp_visible`` at step t.
        probe_err: per role name, ``(L + 1,)`` squared probe errors (normalized units², NaN where the
            probe was not evaluated, e.g. during prep).
        tag1_t / tag2_t: the tag steps, if any.

    Returns a dict of sums (pooled by :func:`aggregate`):
        since_onset[role]: ``sse`` / ``n`` lists over :data:`SINCE_ONSET_BINS` bins of s = t − onset_t, for
            occluded pursuit steps of an occlusion that began after a visible step (the agent's own view).
        tag_window[role]: ``sse`` / ``n`` of the probe over tag1_t < t <= tag2_t (or the episode end).
        intercept: while the Hider is hidden from the Seeker after a first pursuit sighting and the Seeker
            moves (t -> t + 1), the cosines between its motion and the directions to the Hider's true
            position (``cos_true_sum``) and to its last-seen position (``cos_last_sum``), over ``n`` steps
            where both targets are at least :data:`MIN_DIR_DIST_M` away; ``true_closer_n`` counts steps
            where the motion points more toward the true position.
        hider: Hider behaviors on the Seeker's visibility: ``los_breaks`` (visible -> hidden transitions in
            pursuit), ``los_breaks_watching`` (those where the Hider saw the Seeker the step before),
            ``reversals_hidden`` / ``moving_pairs_hidden`` (consecutive Hider moves while hidden whose
            directions differ by more than 120 degrees / all such pairs), ``hidden_steps``, ``pursuit_steps``.
    """
    L = len(seeker_pos) - 1
    pursuit = range(C.PREP_STEPS, L + 1)
    out: dict = {"since_onset": {}, "tag_window": {}}
    # RMSE by steps since onset, and inside the post-tag-1 window.
    vis_by_role = {"seeker": np.asarray(seeker_sees, bool), "hider": np.asarray(hider_sees, bool)}
    for role, err in (probe_err or {}).items():
        err = np.asarray(err, dtype=np.float64)
        vis = vis_by_role[role]
        sse, cnt = [0.0] * SINCE_ONSET_BINS, [0] * SINCE_ONSET_BINS
        onset = None
        for t in pursuit:
            if vis[t]:
                onset = None
                continue
            if onset is None and t > C.PREP_STEPS and vis[t - 1]:
                onset = t
            if onset is not None and not np.isnan(err[t]):
                b = min(t - onset, SINCE_ONSET_BINS - 1)
                sse[b] += float(err[t])
                cnt[b] += 1
        out["since_onset"][role] = {"sse": sse, "n": cnt}
        if tag1_t is not None:
            end = tag2_t if tag2_t is not None else L
            w = [float(err[t]) for t in range(tag1_t + 1, end + 1) if not np.isnan(err[t])]
            out["tag_window"][role] = {"sse": float(sum(w)), "n": len(w)}
    # Intercept vs trail (Seeker).
    sp, hp = np.asarray(seeker_pos, np.float64) * C.POS_NORM, np.asarray(hider_pos, np.float64) * C.POS_NORM
    ss, hs = vis_by_role["seeker"], vis_by_role["hider"]
    cos_true = cos_last = 0.0
    n_int = true_closer = 0
    last_seen = None
    for t in pursuit:
        if ss[t]:
            last_seen = hp[t]
            continue
        if last_seen is None or t >= L:
            continue
        move = sp[t + 1] - sp[t]
        to_true, to_last = hp[t] - sp[t], last_seen - sp[t]
        nm, nt, nl = (float(np.linalg.norm(v)) for v in (move, to_true, to_last))
        if nm < 1e-6 or nt < MIN_DIR_DIST_M or nl < MIN_DIR_DIST_M:
            continue
        ct, cl = float(move @ to_true) / (nm * nt), float(move @ to_last) / (nm * nl)
        cos_true += ct
        cos_last += cl
        true_closer += int(ct > cl)
        n_int += 1
    out["intercept"] = {"cos_true_sum": cos_true, "cos_last_sum": cos_last, "true_closer_n": true_closer, "n": n_int}
    # Hider behaviors (on the Seeker's visibility).
    breaks = [t for t in pursuit if t > C.PREP_STEPS and ss[t - 1] and not ss[t]]
    reversals = pairs = 0
    for t in range(C.PREP_STEPS + 1, L):
        if ss[t - 1] or ss[t]:
            continue
        a, b = hp[t] - hp[t - 1], hp[t + 1] - hp[t]
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-6 or nb < 1e-6:
            continue
        pairs += 1
        reversals += int(float(a @ b) / (na * nb) < REVERSAL_COS)
    out["hider"] = {
        "los_breaks": len(breaks),
        "los_breaks_watching": sum(1 for t in breaks if hs[t - 1]),
        "reversals_hidden": reversals,
        "moving_pairs_hidden": pairs,
        "hidden_steps": int(sum(1 for t in pursuit if not ss[t])),
        "pursuit_steps": len(pursuit),
    }
    return out


def analysis_metrics(records: Sequence[EpisodeRecord]) -> dict:
    """Pool :func:`episode_analysis` sums over episodes (records without ``analysis`` are skipped).

    Returns ``{}`` when no record has an analysis, else:
        intercept_vs_trail: cos_true_mean, cos_last_mean, true_closer_fraction, n_steps;
        hider_behavior: los_breaks_per_episode, los_breaks_watching_per_episode,
            reversals_hidden_per_episode, reversal_rate_hidden (per pair of hidden moves),
            time_hidden_s_per_episode, time_hidden_fraction (of pursuit steps);
        probe_analysis[role]: rmse_since_onset_m (list over bins s = 0..29, 30+), since_onset_n,
            rmse_tag_window_m, tag_window_n, tag_window_episodes.
    """
    recs = [r for r in records if r.analysis]
    if not recs:
        return {}
    a = [r.analysis for r in recs]
    n = sum(x["intercept"]["n"] for x in a)
    out: dict = {
        "intercept_vs_trail": {
            "cos_true_mean": sum(x["intercept"]["cos_true_sum"] for x in a) / n if n else float("nan"),
            "cos_last_mean": sum(x["intercept"]["cos_last_sum"] for x in a) / n if n else float("nan"),
            "true_closer_fraction": sum(x["intercept"]["true_closer_n"] for x in a) / n if n else float("nan"),
            "n_steps": n,
        },
    }
    h = [x["hider"] for x in a]
    pairs = sum(y["moving_pairs_hidden"] for y in h)
    pursuit = sum(y["pursuit_steps"] for y in h)
    out["hider_behavior"] = {
        "los_breaks_per_episode": float(np.mean([y["los_breaks"] for y in h])),
        "los_breaks_watching_per_episode": float(np.mean([y["los_breaks_watching"] for y in h])),
        "reversals_hidden_per_episode": float(np.mean([y["reversals_hidden"] for y in h])),
        "reversal_rate_hidden": sum(y["reversals_hidden"] for y in h) / pairs if pairs else float("nan"),
        "time_hidden_s_per_episode": float(np.mean([y["hidden_steps"] for y in h])) * C.DT,
        "time_hidden_fraction": sum(y["hidden_steps"] for y in h) / pursuit if pursuit else float("nan"),
    }
    roles = sorted({role for x in a for role in x["since_onset"]})
    if roles:
        out["probe_analysis"] = {}
    for role in roles:
        so = [x["since_onset"][role] for x in a if role in x["since_onset"]]
        sse = [sum(y["sse"][b] for y in so) for b in range(SINCE_ONSET_BINS)]
        cnt = [sum(y["n"][b] for y in so) for b in range(SINCE_ONSET_BINS)]
        tw = [x["tag_window"][role] for x in a if role in x["tag_window"]]
        tw_n = sum(y["n"] for y in tw)
        out["probe_analysis"][role] = {
            "rmse_since_onset_m": [rmse_m(sse[b], cnt[b]) for b in range(SINCE_ONSET_BINS)],
            "since_onset_n": cnt,
            "rmse_tag_window_m": rmse_m(sum(y["sse"] for y in tw), tw_n),
            "tag_window_n": tw_n,
            "tag_window_episodes": len(tw),
        }
    return out


def tag1_window_has_onset(r: EpisodeRecord, role: str = "seeker") -> Optional[bool]:
    """Whether ``role`` lost sight of the opponent after tag 1 and before tag 2 (None without tag 1).

    The window is ``tag1_t < t < tag2_t`` (or ``< length + 1`` when there is no tag 2), on the
    observation steps stored in ``onset_t``.
    """
    if r.tag1_t is None:
        return None
    end = r.tag2_t if r.tag2_t is not None else r.length + 1
    return any(r.tag1_t < t < end for t in r.onset_t.get(role, ()))


def tag_window_metrics(records: Sequence[EpisodeRecord]) -> dict:
    """Tag 1 -> tag 2 statistics (docs/PRELAUNCH_PLAN.md calibration gate).

    Returns:
        tag_gap_median / tag_gap_mean: steps from tag 1 to tag 2 over captured episodes (NaN if none);
        tag_gap_n: number of captured episodes; tag1_without_tag2: episodes with tag 1 but no tag 2
        (censored gaps, not in the median); tag1_followed_by_onset_fraction: over every tag-1 event,
        the fraction where the Seeker lost sight of the Hider before tag 2 or the episode end.
    """
    gaps = [r.tag2_t - r.tag1_t for r in records if r.tag1_t is not None and r.tag2_t is not None]
    windows = [tag1_window_has_onset(r) for r in records if r.tag1_t is not None]
    return {
        "tag_gap_median": float(np.median(gaps)) if gaps else float("nan"),
        "tag_gap_mean": mean_or_nan(gaps),
        "tag_gap_n": len(gaps),
        "tag1_without_tag2": sum(1 for r in records if r.tag1_t is not None and r.tag2_t is None),
        "tag1_followed_by_onset_fraction": mean_or_nan([float(w) for w in windows]),
    }


def aggregate_by_preset(records: Iterable[EpisodeRecord]) -> dict:
    """:func:`aggregate` split by preset name."""
    recs = list(records)
    return {p: aggregate([r for r in recs if r.preset == p]) for p in sorted({r.preset for r in recs})}


def bootstrap_ci(values: Sequence[float], rng: np.random.Generator, n_boot: int = 2000, alpha: float = 0.05) -> tuple[float, float, float]:
    """(mean, lower, upper) percentile-bootstrap CI of the mean (AGENTS.md §8: across seeds)."""
    x = np.asarray([v for v in values if not (isinstance(v, float) and math.isnan(v))], dtype=np.float64)
    if x.size == 0:
        return (float("nan"),) * 3
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
