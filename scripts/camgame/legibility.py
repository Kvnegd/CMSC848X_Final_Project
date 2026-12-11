"""Opponent legibility in the 64 x 64 cameras: rendered opponent area (output pixels) versus distance.

The Seeker stands at (-6, 0) facing +x down the open central corridor and the Hider stands d metres
ahead, then the roles swap. Writes runs/camgame/dev/legibility.json.

    pixi run python scripts/camgame/legibility.py
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import math  # noqa: E402

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.core import CamGameCore  # noqa: E402

DISTANCES = (1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)


def main() -> None:
    core = CamGameCore()
    core.reset(seed=0)
    rows = []
    for d in DISTANCES:
        core._x, core._y, core._th = [-6.0, -6.0 + d], [0.0, 0.0], [0.0, math.pi]
        core._render()
        rows.append({"distance_m": d,
                     "seeker_view_opponent_px": core.labels(C.SEEKER)["opp_pixels"],
                     "hider_view_opponent_px": core.labels(C.HIDER)["opp_pixels"]})
    out = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
           "image_size": C.IMAGE_SIZE, "supersample": C.SUPERSAMPLE, "hfov_deg": list(C.HFOV_DEG),
           "vfov_deg": C.VFOV_DEG, "rows": rows}
    p = ROOT / "runs/camgame/dev/legibility.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
