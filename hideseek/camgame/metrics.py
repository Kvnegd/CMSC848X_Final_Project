"""Round metrics for the camera game (docs/CAMGAME.md "Metrics"). Pure NumPy on recorded rounds.

All quantities come from a recorded round (``hideseek.camgame.rollout``): the tag flags, the freeze
clock, and the hidden ``in_view`` / ``los`` labels. ``los`` (line of sight ignoring the field of view)
separates *cover* (no line of sight) from the Seeker *looking away* (line of sight, not in view).
Right-censoring at the end of a round is always reported, never dropped silently.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from hideseek.camgame import constants as C

AVOID_WINDOW = 25  # steps (5 s) after release for the "avoids a new tag" rate
IMMEDIATE_WINDOW = 5  # steps (1 s) after release for "immediate re-tags"


def tags_in(rec: dict[str, Any], horizon: int | None = None) -> int:
    """Distinct tags within the first ``horizon`` steps (default: the whole round)."""
    tag = rec["tag"]
    return int(tag[1:(horizon + 1 if horizon else None)].sum())


def tag_count_distribution(recs: Sequence[dict[str, Any]], horizon: int | None = None) -> dict[str, Any]:
    """Share of rounds with 0, 1, 2 and 3+ tags, and the mean, within ``horizon`` steps."""
    n = np.array([tags_in(r, horizon) for r in recs])
    return {
        "rounds": int(n.size),
        "mean_tags": float(n.mean()) if n.size else float("nan"),
        "zero": float((n == 0).mean()), "one": float((n == 1).mean()),
        "two": float((n == 2).mean()), "three_plus": float((n >= 3).mean()),
        "several": float((n >= 2).mean()),
    }


def escapes(rec: dict[str, Any], freeze_steps: int) -> list[dict[str, Any]]:
    """One entry per tag: what the Hider did during the Seeker's freeze and after release.

    Fields (steps after the tag step ``k``; ``None`` = censored by the end of the round):
        ``break_los``: first step with no Seeker->Hider line of sight (Hider behind cover).
        ``break_view``: first step the Hider is out of the Seeker's image (cover or looking away).
        ``release``: step index of release (``k + freeze_steps``), or None if the round ends first.
        ``covered_at_release``: no line of sight at release.
        ``next_tag_after_release``: steps from release to the next tag (None if none in the round).
        ``avoid_window_complete``: the round lasted ``AVOID_WINDOW`` steps after release.
    """
    tag, los, inv = rec["tag"], rec["los"][:, C.SEEKER], rec["in_view"][:, C.SEEKER]
    T = len(tag) - 1
    ks = np.flatnonzero(tag)
    out = []
    for n, k in enumerate(ks):
        def first(mask: np.ndarray) -> int | None:
            idx = np.flatnonzero(mask[k + 1:])
            return int(idx[0] + 1) if idx.size else None

        rel = k + freeze_steps
        nxt = ks[n + 1] if n + 1 < len(ks) else None
        out.append({
            "t": int(k),
            "break_los": first(~los),
            "break_view": first(~inv),
            "release": int(rel) if rel <= T else None,
            "covered_at_release": (bool(~los[rel]) if rel <= T else None),
            "next_tag_after_release": (int(nxt - rel) if (nxt is not None and rel <= T) else None),
            "avoid_window_complete": bool(rel + AVOID_WINDOW <= T),
        })
    return out


def escape_summary(recs: Sequence[dict[str, Any]], freeze_steps: int) -> dict[str, Any]:
    """Pool :func:`escapes` over rounds (counts and censoring included)."""
    ev = [e for r in recs for e in escapes(r, freeze_steps)]
    released = [e for e in ev if e["release"] is not None]
    complete = [e for e in released if e["avoid_window_complete"]]
    blos = [e["break_los"] for e in ev if e["break_los"] is not None]
    bview = [e["break_view"] for e in ev if e["break_view"] is not None]
    avoided = [e for e in complete if e["next_tag_after_release"] is None or e["next_tag_after_release"] > AVOID_WINDOW]
    immediate = [e for e in released if e["next_tag_after_release"] is not None and e["next_tag_after_release"] <= IMMEDIATE_WINDOW]
    return {
        "tags": len(ev),
        "break_los_median_steps": float(np.median(blos)) if blos else None,
        "break_los_within_freeze": (sum(b <= freeze_steps for b in blos) / len(ev)) if ev else None,
        "break_los_censored": len(ev) - len(blos),
        "break_view_median_steps": float(np.median(bview)) if bview else None,
        "released": len(released),
        "covered_at_release": (sum(bool(e["covered_at_release"]) for e in released) / len(released)) if released else None,
        "avoid_5s_rate": (len(avoided) / len(complete)) if complete else None,
        "avoid_5s_n": len(complete),
        "avoid_5s_censored": len(released) - len(complete),
        "immediate_retag_rate": (len(immediate) / len(released)) if released else None,
    }


def sight_episodes(rec: dict[str, Any], role: int = C.SEEKER) -> list[dict[str, Any]]:
    """Loss-of-sight episodes of ``role``: each starts at a step where the opponent leaves the image
    after being in it. Ends at reacquisition, a tag, or the round end (censored)."""
    inv, tag = rec["in_view"][:, role], rec["tag"]
    T = len(tag) - 1
    out = []
    for t in range(1, T + 1):
        if inv[t - 1] and not inv[t]:
            end, how = None, "timeout"
            for u in range(t + 1, T + 1):
                if tag[u]:
                    end, how = u, "tag"
                    break
                if inv[u]:
                    end, how = u, "reacquired"
                    break
            out.append({"t": t, "steps": (end - t) if end is not None else T - t, "end": how,
                        "cover": bool(not rec["los"][t, role])})
    return out


def sight_summary(recs: Sequence[dict[str, Any]], role: int = C.SEEKER) -> dict[str, Any]:
    """Pool :func:`sight_episodes`: time from losing sight to reacquisition or tag, timeouts counted."""
    ev = [e for r in recs for e in sight_episodes(r, role)]
    if not ev:
        return {"episodes": 0}
    steps = np.array([e["steps"] for e in ev])
    ends = [e["end"] for e in ev]
    return {
        "episodes": len(ev),
        "per_round": len(ev) / max(len(recs), 1),
        "median_steps_all": float(np.median(steps)),
        "reacquired": ends.count("reacquired") / len(ev),
        "tag": ends.count("tag") / len(ev),
        "timeout": ends.count("timeout") / len(ev),
        "behind_cover_at_loss": float(np.mean([e["cover"] for e in ev])),
    }


def tag_free_intervals(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """The Hider's tag-free intervals (steps): start -> first tag, release -> next tag, ...;
    the last interval of a round is censored (``censored=True``)."""
    tag = rec["tag"]
    T = len(tag) - 1
    ks = list(np.flatnonzero(tag))
    out, start = [], 0
    for k in ks:
        out.append({"steps": int(k - start), "censored": False})
        start = k
    out.append({"steps": int(T - start), "censored": True})
    return out
