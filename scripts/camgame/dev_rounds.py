"""Development-seed study of the camera game with scripted controllers (docs/CAMGAME.md, step 2).

Measures, BEFORE tuning the clock or spawn spacing: how many rounds produce zero, one or several
distinct tags at several horizons; what the Hider does during the Seeker's freeze (time to break
line of sight, behind cover at release, immediate re-tags, 5 s tag avoidance with censoring); and
the Seeker's loss-of-sight episodes. Runs the same seeds with the Seeker allowed / not allowed to
turn while frozen, so the yaw rule can be confirmed before it is locked.

    pixi run python scripts/camgame/dev_rounds.py --rounds 200 --steps 450 --out runs/camgame/dev/dev_rounds.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame import metrics as M  # noqa: E402
from hideseek.camgame.bots import make_bot  # noqa: E402
from hideseek.camgame.core import CamGameConfig  # noqa: E402
from hideseek.camgame.rollout import play_round  # noqa: E402


def _one(job: tuple) -> dict:
    seed, steps, turn, s_spec, h_spec, freeze, maps = job
    cfg = CamGameConfig(round_steps=steps, seeker_turn_while_frozen=turn, render=False, freeze_steps=freeze, layouts=maps)
    rec = play_round(make_bot(s_spec, C.SEEKER, cfg.layout), make_bot(h_spec, C.HIDER, cfg.layout), seed, cfg)
    keep = ("seed", "tag", "los", "in_view", "freeze", "dist")
    return {k: rec[k] for k in keep}


def hidden_after_tag(recs: list[dict], freeze: int, window: int = 50) -> float | None:
    """Share of the ``window`` steps after each tag (inside the round) with the Hider out of the Seeker's
    line of sight (behind cover)."""
    vals = []
    for r in recs:
        T = len(r["tag"]) - 1
        for k in np.flatnonzero(r["tag"]):
            seg = r["los"][k + 1:min(T, k + window) + 1, C.SEEKER]
            if seg.size:
                vals.append(float((~seg).mean()))
    return float(np.mean(vals)) if vals else None


def summarize(recs: list[dict], steps: int, freeze: int) -> dict:
    horizons = sorted({h for h in (150, 300, 450, steps) if h <= steps})
    return {
        "tag_counts": {f"{h * C.DT:.0f}s": M.tag_count_distribution(recs, h) for h in horizons},
        "escapes": M.escape_summary(recs, freeze),
        "hidden_after_tag_frac": hidden_after_tag(recs, freeze),
        "seeker_sight": M.sight_summary(recs, C.SEEKER),
        "hider_sight": M.sight_summary(recs, C.HIDER),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--seeker", default="scripted_medium")
    ap.add_argument("--hider", default="scripted_medium")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--freeze-steps", type=int, default=C.FREEZE_STEPS)
    ap.add_argument("--maps", default="", help="map pool (train / heldout / web); default: the single default layout")
    ap.add_argument("--out", default="runs/camgame/dev/dev_rounds.json")
    a = ap.parse_args()
    out = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
           "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True, cwd=ROOT).strip()),
           "seeds": [C.DEV_SEED0, C.DEV_SEED0 + a.rounds - 1], "steps": a.steps,
           "controllers": {"seeker": a.seeker, "hider": a.hider}, "freeze_steps": a.freeze_steps, "maps": a.maps or C.LAYOUT, "variants": {}}
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        for turn in (True, False):
            from hideseek.camgame.maps import pool as map_pool

            maps = map_pool(a.maps) if a.maps else ()
            jobs = [(C.DEV_SEED0 + i, a.steps, turn, a.seeker, a.hider, a.freeze_steps, maps) for i in range(a.rounds)]
            recs = pool.map(_one, jobs, chunksize=2)
            out["variants"]["seeker_turns_while_frozen" if turn else "seeker_fully_frozen"] = summarize(recs, a.steps, a.freeze_steps)
    out["wall_s"] = round(time.time() - t0, 1)
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
