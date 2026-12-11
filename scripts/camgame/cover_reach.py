"""Is cover geometrically reachable during the Seeker's freeze? (docs/CAMGAME.md step 2)

For every tag in the development-seed rounds (scripted medium vs medium, same seeds as
``dev_rounds.py``), take the Hider's position at the tag and the Seeker's (frozen) position, and ask
whether any point the Hider could reach within d seconds (path length <= Hider speed x d on the
legacy A* grid, walls inflated by the agent radius) is out of the Seeker's line of sight. This is a
property of the map and the tag positions, not of any policy.

    pixi run python scripts/camgame/cover_reach.py --rounds 200 --out runs/camgame/dev/cover_reach.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.bots import make_bot  # noqa: E402
from hideseek.camgame.camera import line_of_sight, make_scene  # noqa: E402
from hideseek.camgame.core import CamGameConfig  # noqa: E402
from hideseek.camgame.gridbots import grid_map  # noqa: E402
from hideseek.camgame.rollout import play_round  # noqa: E402

SECONDS = (1.0, 2.0, 3.0, 4.0, 5.0)


def _one(job: tuple[int, int, int]) -> list[dict]:
    seed, steps, freeze = job
    cfg = CamGameConfig(round_steps=steps, render=False, freeze_steps=freeze)
    rec = play_round(make_bot("scripted_medium", C.SEEKER, cfg.layout), make_bot("scripted_medium", C.HIDER, cfg.layout), seed, cfg)
    g = grid_map(cfg.layout)
    scene = make_scene(cfg.layout)
    out = []
    for k in np.flatnonzero(rec["tag"]):
        sx, sy = (float(v) for v in rec["pose"][k, C.SEEKER, :2])
        hx, hy = (float(v) for v in rec["pose"][k, C.HIDER, :2])
        dist, _ = g.dijkstra(g.cell_of(hx, hy), max_dist=C.HIDER_SPEED * max(SECONDS))
        cells = np.flatnonzero(np.isfinite(dist))
        hidden_d = [float(dist[c]) for c in cells if not line_of_sight(scene, sx, sy, float(g.cx[c]), float(g.cy[c]))]
        best = min(hidden_d) if hidden_d else float("inf")
        out.append({"seed": seed, "t": int(k), "min_path_to_cover_m": best})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--freeze-steps", type=int, default=C.FREEZE_STEPS)
    ap.add_argument("--out", default="runs/camgame/dev/cover_reach.json")
    a = ap.parse_args()
    with mp.Pool(a.workers) as pool:
        ev = [e for r in pool.map(_one, [(C.DEV_SEED0 + i, a.steps, a.freeze_steps) for i in range(a.rounds)], chunksize=2) for e in r]
    d = np.array([e["min_path_to_cover_m"] for e in ev])
    res = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
        "tags": int(d.size),
        "reachable_within": {f"{s:.0f}s": float(np.mean(d <= C.HIDER_SPEED * s)) for s in SECONDS},
        "median_path_to_cover_m": float(np.median(d[np.isfinite(d)])) if np.isfinite(d).any() else None,
        "no_cover_within_5s": float(np.mean(~np.isfinite(d))),
        "layout": C.LAYOUT, "note": "Seeker position fixed at the tag (frozen); Hider path length on the 0.5 m planning grid at 1.0 m/s.",
    }
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
