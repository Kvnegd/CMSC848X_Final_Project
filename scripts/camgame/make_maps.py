"""Validate generated maps and write the map pools (configs/camgame_maps.json).

Training pool: ``H`` + the first 48 valid maps from seeds 0..; held-out pool: the first 12 valid maps from seed
1000 (never trained on); website: ``H`` + 7 training maps spread over outline styles. Rejection is only by
validity (connectivity, spawns), never by how bots or agents do on the map.

    pixi run python scripts/camgame/make_maps.py
"""

from __future__ import annotations

import json
import multiprocessing as mp
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import mapgen  # noqa: E402
from hideseek.camgame.gridbots import GridMap  # noqa: E402
from hideseek.camgame.layouts import get_layout  # noqa: E402


OPEN10 = int(sys.argv[sys.argv.index("--openness") + 1]) if "--openness" in sys.argv else 0  # x10 (redesign: 10)


def check(seed: int) -> dict:
    name = f"G{seed}" if OPEN10 == 0 else f"G{seed}o{OPEN10}"
    lay = get_layout(name)
    g = GridMap(lay)
    free = np.flatnonzero(g.free)
    dist, _ = g.dijkstra(int(free[0]))
    connected = bool(np.isfinite(dist[free]).all())
    far = float(np.nanmax(np.where(np.isfinite(dist), dist, np.nan)))
    spec = mapgen.generate(seed, OPEN10 / 10)
    m = mapgen.style_metrics(lay)
    return {"name": name, "valid": connected and far >= 8.0, "shape": spec.shape, "rooms": int(spec.room_of.max() + 1),
            "doors": sorted(set(spec.doors.values())), "walls": len(lay.interior), "max_path_m": round(far, 1),
            "free_area_m2": m["free_area_m2"], "mean_sightline_m": round(m["mean_sightline_m"], 2)}


def main() -> None:
    with mp.Pool(16) as pool:
        train = pool.map(check, range(0, 70))
        held = pool.map(check, range(1000, 1020))
    tr = [r for r in train if r["valid"]][:48]
    he = [r for r in held if r["valid"]][:12]
    base = ["H"] if OPEN10 == 0 else []  # the hand-built hallway map is not part of the open-map redesign
    web, seen = list(base), set()
    for r in tr:
        if r["shape"] not in seen and len(web) < 8:
            web.append(r["name"])
            seen.add(r["shape"])
    for r in tr:
        if len(web) >= 8:
            break
        if r["name"] not in web:
            web.append(r["name"])
    out = {"train": base + [r["name"] for r in tr], "openness": OPEN10 / 10, "heldout": [r["name"] for r in he], "web": web,
           "metrics": {r["name"]: r for r in tr + he}, "rejected": [r["name"] for r in train + held if not r["valid"]],
           "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()}
    (ROOT / "configs" / "camgame_maps.json").write_text(json.dumps(out, indent=1))
    print(f"train {len(out['train'])}, heldout {len(out['heldout'])}, web {out['web']}, rejected {out['rejected']}")


if __name__ == "__main__":
    main()
