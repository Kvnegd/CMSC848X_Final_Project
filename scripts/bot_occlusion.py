"""Occlusion and calibration analysis of scripted matchups (AGENTS.md §4, docs/PRELAUNCH_PLAN.md change 6).

Plays the medium SeekerBot against each Hider policy on ``--per-preset`` seeds (0..N-1) for every
preset (A, B, C, D) and reports, per preset and overall: capture rate, median tag 1 -> tag 2 gap,
the fraction of tag-1 events followed by an occlusion onset (the Seeker losing sight) before tag 2,
pooled occlusion, occlusion after contact, onsets per episode and Hider survival
(hideseek/eval/metrics.py). Writes runs/analysis/bot_occlusion.json.

Calibration trials override environment constants for this process only, before any simulator is
built (``--set NAME=VALUE``, repeatable). Derived constants follow: ``RING_RADIUS`` from the ring
radii, and ``VEL_NORM`` stays equal to the top speed. ``--log`` appends one row per trial to a
Markdown table (runs/analysis/calibration.md by default). Nothing in hideseek/env is edited.

  pixi run python scripts/bot_occlusion.py --per-preset 100 --hiders scripted_medium
  pixi run python scripts/bot_occlusion.py --per-preset 100 --hiders scripted_medium \
      --set HIDER_BURST_STEPS=10 --log --label "burst 10"
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import time
from typing import Sequence

import numpy as np

from hideseek.env import constants as C

ROOT = pathlib.Path(__file__).resolve().parents[1]
KNOBS = ("HIDER_BURST_STEPS", "HIDER_BURST_SPEED", "HIDER_RING_RADIUS", "SEEKER_SPEED",
         "SEEKER_SLOW_STEPS", "TAG_COOLDOWN_STEPS")
TARGETS = {
    "capture_overall": (0.40, 0.60),
    "capture_per_preset": (0.25, 0.70),  # env-v3 (was 0.15-0.85 at env-v2)
    "tag_gap_median_min": 12.0,
    "tag1_onset_min": 0.25,
}


def apply_overrides(pairs: Sequence[str]) -> dict:
    """Set ``constants`` attributes from ``NAME=VALUE`` strings (calibration only) and fix up derived ones."""
    applied = {}
    for pair in pairs:
        name, value = pair.split("=", 1)
        if name not in KNOBS:
            raise SystemExit(f"--set {name}: not a calibration knob {KNOBS}")
        old = getattr(C, name)
        new = type(old)(float(value)) if isinstance(old, int) else float(value)
        setattr(C, name, new)
        applied[name] = new
    C.RING_RADIUS = (C.SEEKER_RING_RADIUS, C.HIDER_RING_RADIUS)
    C.VEL_NORM = max(C.SEEKER_SPEED, C.HIDER_SPEED, C.HIDER_BURST_SPEED)
    return applied


def current_setting() -> dict:
    """The knob values in force (after overrides), plus VEL_NORM."""
    return {k: getattr(C, k) for k in KNOBS} | {"VEL_NORM": C.VEL_NORM}


def check_targets(overall: dict, per_preset: dict) -> dict:
    """Pass/fail for each calibration target."""
    lo, hi = TARGETS["capture_overall"]
    plo, phi = TARGETS["capture_per_preset"]
    caps = [per_preset[p]["capture_rate"] for p in per_preset]
    return {
        "capture_overall_40_60": lo <= overall["capture_rate"] <= hi,
        "capture_each_preset_25_70": all(plo <= c <= phi for c in caps),
        "tag_gap_median_ge_12": bool(overall["tag_gap_median"] >= TARGETS["tag_gap_median_min"]),
        "tag1_onset_ge_25pct": bool(overall["tag1_followed_by_onset_fraction"] >= TARGETS["tag1_onset_min"]),
    }


def summary_line(name: str, m: dict) -> str:
    return (f"{name:>7}: capture {m['capture_rate']:.2f}  tag1 {m['tag1_rate']:.2f}  gap med {m['tag_gap_median']:.1f} "
            f"(n {m['tag_gap_n']}, censored {m['tag1_without_tag2']})  tag1->onset {m['tag1_followed_by_onset_fraction']:.2f}  "
            f"occ {m['occlusion_fraction']['seeker']:.2f}  occ after contact {m['occlusion_after_contact_fraction']['seeker']:.2f}  "
            f"onsets/ep {m['occlusion_onsets_per_episode']['seeker']:.2f}  survival {m['hider_survival_ratio']:.3f}")


def markdown_row(label: str, setting: dict, overall: dict, per_preset: dict, checks: dict, n: int) -> str:
    knobs = ", ".join(f"{k}={setting[k]:g}" for k in KNOBS)
    caps = " / ".join(f"{per_preset[p]['capture_rate']:.2f}" for p in C.PRESET_NAMES)
    ok = sum(checks.values())
    return (f"| {label} | {knobs} | {n} | {overall['capture_rate']:.2f} | {caps} | {overall['tag_gap_median']:.1f} | "
            f"{overall['tag1_followed_by_onset_fraction']:.2f} | {overall['occlusion_after_contact_fraction']['seeker']:.2f} | "
            f"{overall['occlusion_onsets_per_episode']['seeker']:.2f} | {ok}/4 |")


MD_HEADER = ("| Trial | Setting | Seeds/preset | Capture | Capture A / B / C / D | Gap median (steps) | "
             "Tag 1 → onset | Occ. after contact | Onsets/ep | Targets met |\n"
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-preset", type=int, default=50, help="seeds per preset (0..N-1)")
    ap.add_argument("--seeker", default="scripted_medium")
    ap.add_argument("--hiders", nargs="+", default=["scripted_medium", "random_walk", "random"])
    ap.add_argument("--envs", type=int, default=25)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--label", default="")
    ap.add_argument("--log", nargs="?", const=ROOT / "runs" / "analysis" / "calibration.md", type=pathlib.Path,
                    default=None, help="append a Markdown row per Hider to this file")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "analysis" / "bot_occlusion.json")
    args = ap.parse_args()
    applied = apply_overrides(args.overrides)

    # Imported after the overrides so that every simulator and bot is built with them.
    from hideseek.eval.evaluate import ScriptedBatch, run_matchup, write_json
    from hideseek.eval.metrics import aggregate, aggregate_by_preset

    setting = current_setting()
    eps = [(s, p) for p in C.PRESET_NAMES for s in range(args.per_preset)]
    result = {"seeker": args.seeker, "per_preset_seeds": args.per_preset, "overrides": applied, "setting": setting,
              "targets": TARGETS, "hiders": {}}
    print(f"setting: {setting}")
    for hider in args.hiders:
        t0 = time.perf_counter()
        recs = run_matchup(ScriptedBatch(args.seeker, C.SEEKER), ScriptedBatch(hider, C.HIDER), eps, args.envs)
        per_ep = np.array([r.occluded_steps["seeker"] / r.pursuit_steps for r in recs])
        agg = aggregate(recs)
        by = aggregate_by_preset(recs)
        checks = check_targets(agg, by)
        result["hiders"][hider] = {
            "overall": agg,
            "per_preset": by,
            "targets_met": checks,
            "per_episode_occlusion": {"median": float(np.median(per_ep)), "q25": float(np.percentile(per_ep, 25)),
                                      "q75": float(np.percentile(per_ep, 75))},
            "wall_s": time.perf_counter() - t0,
        }
        print(f"{args.seeker} vs {hider} ({len(recs)} episodes, {time.perf_counter() - t0:.0f} s):")
        for p in C.PRESET_NAMES:
            print(summary_line(p, by[p]))
        print(summary_line("overall", agg))
        print(f"targets: {checks}")
        if args.log is not None:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            new = not args.log.exists()
            with args.log.open("a") as f:
                if new:
                    f.write("# Calibration trials (scripts/bot_occlusion.py)\n\n" + MD_HEADER)
                label = args.label or ", ".join(args.overrides) or "baseline"
                f.write(markdown_row(f"{label} ({hider}, {dt.datetime.now():%H:%M})", setting, agg, by, checks,
                                     args.per_preset) + "\n")
    write_json(result, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
