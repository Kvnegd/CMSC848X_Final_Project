"""Speed calibration for the faster game (docs/CAMGAME.md, decision log 2026-12-07 ~10:15).

Kevin found the game too slow (1.15 / 1.0 m/s) and the chase too easy once the Hider is seen, and chose
"about 3 m/s with a small gap" (Seeker 5-10% faster instead of 15%). This script measures, with scripted
medium vs medium on the development seeds (30,000+) and the training map pool, for each speed variant:

1. **Freeze.** Time for the Hider to reach any cell out of the frozen Seeker's line of sight after each tag
   (path length on the bots' 0.5 m grid / Hider speed), from rounds played with a provisional freeze.
2. **Tags and sight.** With that variant's freeze: tags per round and zero-tag rounds at 30/60/90/120 s;
   time to the Seeker's first sighting; share of time the Hider stays in view after the first sighting;
   losses of sight longer than 2 s per round (escapes).

Selection rules, fixed before any variant was run (the same criteria that set the earlier values):

* **Freeze** = the smallest whole number of steps within which cover is reachable after >= 97% of tags
  (the hallway-map rule that gave 6 s at walking speed).
* **Round length** = the shortest of 60 / 90 / 120 s with <= 10% tag-free rounds (the rule that gave 120 s).
* **Speed gap**: of the two gaps Kevin allowed (5% and 9%), take the smaller one, which gives the Hider the
  most chance to break sight, if it meets the round-length rule at <= 120 s with a mean of >= 3 tags per
  round (the earlier games' level); otherwise the 9% gap. The 15% variant (the old ratio) and the old walking
  speeds are measured for reference only.
* The Hider's post-tag boost keeps its old ratio: 1.55 x the Hider speed for 7 steps.

    pixi run python scripts/camgame/speed_calibration.py --rounds 200 --out runs/camgame/dev_speed/calibration.json
"""

from __future__ import annotations

import argparse
import json
import math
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
from hideseek.camgame.camera import line_of_sight, make_scene  # noqa: E402
from hideseek.camgame.core import CamGameConfig  # noqa: E402
from hideseek.camgame.gridbots import grid_map  # noqa: E402
from hideseek.camgame.maps import pool as map_pool  # noqa: E402
from hideseek.camgame.rollout import play_round  # noqa: E402

BURST_RATIO = 1.55  # env-v3 burst 1.55 m/s over the 1.0 m/s Hider speed
VARIANTS = {  # name: (Seeker m/s, Hider m/s)
    "gap5": (3.0, 2.85),
    "gap9": (3.0, 2.75),
    "gap15_ref": (3.0, 2.6),
    "walking_ref": (1.15, 1.0),
}
PROVISIONAL_FREEZE_S = 6.0 * 1.0 / 2.8  # the 6 s freeze scaled to the new Hider speed (used only to find tag positions)
HORIZONS_S = (30, 60, 90, 120)


def _cfg(seeker: float, hider: float, freeze: int, steps: int, maps: tuple[str, ...]) -> CamGameConfig:
    return CamGameConfig(round_steps=steps, render=False, freeze_steps=freeze, layouts=maps, seeker_speed=seeker,
                         hider_speed=hider, hider_burst_speed=BURST_RATIO * hider)


def _cover_times(job: tuple) -> list[float]:
    seed, seeker, hider, freeze, steps, maps = job
    cfg = _cfg(seeker, hider, freeze, steps, maps)
    rec = play_round(make_bot("scripted_medium", C.SEEKER), make_bot("scripted_medium", C.HIDER), seed, cfg)
    lay = str(np.asarray(rec["layout"]).item())
    g, scene = grid_map(lay), make_scene(lay)
    out = []
    for k in np.flatnonzero(rec["tag"]):
        sx, sy = (float(v) for v in rec["pose"][k, C.SEEKER, :2])
        hx, hy = (float(v) for v in rec["pose"][k, C.HIDER, :2])
        dist, _ = g.dijkstra(g.cell_of(hx, hy), max_dist=12.0)
        cells = np.flatnonzero(np.isfinite(dist))
        hidden = [float(dist[c]) for c in cells if not line_of_sight(scene, sx, sy, float(g.cx[c]), float(g.cy[c]))]
        out.append(min(hidden) / hider if hidden else math.inf)
    return out


def _round(job: tuple) -> dict:
    seed, seeker, hider, freeze, steps, maps = job
    rec = play_round(make_bot("scripted_medium", C.SEEKER), make_bot("scripted_medium", C.HIDER), seed,
                     _cfg(seeker, hider, freeze, steps, maps))
    return {k: rec[k] for k in ("tag", "in_view", "los", "freeze", "dist")}


def sight_stats(recs: list[dict]) -> dict:
    first, never, after, escapes = [], 0, [], []
    for r in recs:
        iv = np.asarray(r["in_view"])[:, C.SEEKER].astype(bool)
        idx = np.flatnonzero(iv)
        if not idx.size:
            never += 1
            escapes.append(0)
            continue
        first.append(idx[0] * C.DT)
        after.append(float(iv[idx[0]:].mean()))
        x = iv[idx[0]:].astype(int)
        d = np.diff(np.r_[0, x, 0])
        s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        gaps = (s[1:] - e[:-1]) * C.DT
        tail = (len(x) - e[-1]) * C.DT if len(e) else 0.0  # final loss of sight, censored at round end
        escapes.append(int((gaps > 2.0).sum() + (tail > 2.0)))
    q = lambda a: [round(float(v), 1) for v in np.percentile(a, [25, 50, 75])] if len(a) else None  # noqa: E731
    return {"first_sighting_s_q25_50_75": q(first), "never_seen_frac": never / len(recs),
            "in_view_after_first_frac": float(np.mean(after)) if after else None,
            "escapes_over_2s_per_round": float(np.mean(escapes))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--maps", default="train")
    ap.add_argument("--out", default="runs/camgame/dev_speed/calibration.json")
    a = ap.parse_args()
    maps = tuple(map_pool(a.maps))
    steps = int(round(max(HORIZONS_S) / C.DT))
    out = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
           "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True, cwd=ROOT).strip()),
           "seeds": [C.DEV_SEED0, C.DEV_SEED0 + a.rounds - 1], "maps": a.maps, "controllers": "scripted_medium vs scripted_medium",
           "burst_ratio": BURST_RATIO, "variants": {}}
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        for name, (vs, vh) in VARIANTS.items():
            prov = int(round(PROVISIONAL_FREEZE_S / C.DT)) if name != "walking_ref" else C.FREEZE_STEPS
            jobs = [(C.DEV_SEED0 + i, vs, vh, prov, steps, maps) for i in range(a.rounds)]
            ct = np.array([t for r in pool.map(_cover_times, jobs, chunksize=2) for t in r])
            reach = {f"{k}_steps": float(np.mean(ct <= k * C.DT)) for k in range(4, 41, 2)}
            freeze = next((k for k in range(1, 61) if np.mean(ct <= k * C.DT) >= 0.97), 60)
            if name == "walking_ref":
                freeze = C.FREEZE_STEPS
            jobs = [(C.DEV_SEED0 + i, vs, vh, freeze, steps, maps) for i in range(a.rounds)]
            recs = pool.map(_round, jobs, chunksize=2)
            tags = {f"{h}s": M.tag_count_distribution(recs, int(round(h / C.DT))) for h in HORIZONS_S}
            length = next((h for h in (60, 90, 120) if tags[f"{h}s"]["zero"] <= 0.10), None)
            out["variants"][name] = {
                "seeker_speed": vs, "hider_speed": vh, "gap": round(vs / vh - 1, 3),
                "cover_time_s_q50_90_97": [round(float(v), 2) for v in np.percentile(ct[np.isfinite(ct)], [50, 90, 97])],
                "cover_reachable_within": reach, "freeze_steps_rule": freeze, "tags": tags,
                "round_s_rule": length, "mean_tags_at_rule_length": tags[f"{length}s"]["mean_tags"] if length else None,
                "sight": sight_stats(recs), "n_tags_for_cover": int(ct.size)}
            print(name, json.dumps({k: v for k, v in out["variants"][name].items() if k not in ("cover_reachable_within", "tags")}), flush=True)
    v5, v9 = out["variants"]["gap5"], out["variants"]["gap9"]
    ok5 = v5["round_s_rule"] is not None and v5["mean_tags_at_rule_length"] >= 3.0
    pick = "gap5" if ok5 else "gap9"
    out["selected"] = {"variant": pick, **{k: out["variants"][pick][k] for k in ("seeker_speed", "hider_speed", "freeze_steps_rule", "round_s_rule")},
                       "hider_burst_speed": round(BURST_RATIO * out["variants"][pick]["hider_speed"], 3)}
    out["wall_s"] = round(time.time() - t0, 1)
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print("selected", json.dumps(out["selected"]))


if __name__ == "__main__":
    main()
