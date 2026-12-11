"""Browser engine vs Python engine: identical 64 x 64 policy images and identical dynamics, on several maps.

Renders random views (random opponent headings and walk frames, so every sprite view appears) with
hideseek.camgame.camera.Camera and with the ENGINE section of web/arena/index.html (run in Node), and replays
random action sequences through both cores, comparing poses, tags, freezes, walk frames and in-view labels.
Writes runs/camgame/web/parity_<map>.json.

    pixi run python web/arena/parity_test.py
"""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.camera import Camera, Opponent, make_scene  # noqa: E402
from hideseek.camgame.core import CamGameConfig, CamGameCore  # noqa: E402


def main(layout: str) -> dict:
    rng = np.random.default_rng(7)
    core = CamGameCore(CamGameConfig(render=False, layout=layout))
    scene = make_scene(layout)
    cams = [Camera(scene, C.HFOV_DEG[r]) for r in (0, 1)]
    views, py_imgs, py_vis = [], [], []
    h = core.layout.half - 0.4
    while len(views) < 300:
        x, y = rng.uniform(-h, h, size=2)
        if core.layout.clearance(x, y) < C.AGENT_RADIUS:
            continue
        # half the opponents within a few metres in front, so sprites are large and every view shows up
        if rng.random() < 0.5:
            ang, d = rng.uniform(-1.0, 1.0), rng.uniform(0.8, 5.0)
            th = float(rng.integers(8)) * C.YAW_STEP
            ox, oy = x + d * math.cos(th + ang), y + d * math.sin(th + ang)
        else:
            ox, oy = rng.uniform(-h, h, size=2)
            th = float(rng.integers(8)) * C.YAW_STEP if rng.random() < 0.5 else float(rng.uniform(-math.pi, math.pi))
        if core.layout.clearance(ox, oy) < C.AGENT_RADIUS:
            continue
        role, oth, frame = int(rng.integers(2)), float(rng.integers(8)) * C.YAW_STEP, int(rng.integers(5))
        img, vis, _ = cams[role].render(float(x), float(y), th, Opponent(float(ox), float(oy), oth, 1 - role, frame))
        views.append({"role": role, "x": float(x), "y": float(y), "th": th, "ox": float(ox), "oy": float(oy), "oth": oth, "frame": frame})
        py_imgs.append(img)
        py_vis.append(vis)
    rollouts, py_traj = [], []
    for k in range(30):
        core.reset(seed=1000 + k)
        x, y, th = list(core._x), list(core._y), list(core._th)
        if k % 3 == 0:  # start in contact so tags, freezes, boosts and re-arming are exercised
            x[1], y[1] = x[0] + 0.5, y[0]
            if core.layout.clearance(x[1], y[1]) < C.AGENT_RADIUS:
                x[1] = x[0] - 0.5
        acts = rng.integers(C.NUM_ACTIONS, size=(150, 2)).tolist()
        core._x, core._y, core._th = list(x), list(y), list(th)
        core._t, core._freeze, core._burst, core._armed, core._score, core._done = 0, 0, 0, True, 0, False
        core._walk, core._moved = [0, 0], [False, False]
        traj = []
        for a, b in acts:
            st = core.step(a, b)
            traj.append([*core.own_pose(0), *core.own_pose(1), 1 if st.info["tag"] else 0, core._freeze, core.frame(0), core.frame(1),
                         1 if core.labels(0)["in_view"] else 0, 1 if core.labels(1)["in_view"] else 0])
        rollouts.append({"x": x, "y": y, "th": th, "actions": acts})
        py_traj.append(traj)
    with tempfile.TemporaryDirectory() as d:
        jin, jout = pathlib.Path(d) / "in.json", pathlib.Path(d) / "out.json"
        jin.write_text(json.dumps({"layout": layout, "views": views, "rollouts": rollouts}))
        subprocess.run(["node", str(ROOT / "web/arena/parity_node.js"), str(jin), str(jout)], check=True)
        js = json.loads(jout.read_text())
    diffs = [np.abs(np.array(j["rgb"], dtype=np.int16).reshape(64, 64, 3) - p.astype(np.int16)) for j, p in zip(js["images"], py_imgs)]
    res = {
        "layout": layout, "images": len(diffs), "images_with_opponent": int(sum(py_vis)),
        "max_abs_pixel_diff": int(max(d.max() for d in diffs)), "pixels_differing": int(sum((d > 0).sum() for d in diffs)),
        "in_view_agreement": float(np.mean([j["inView"] == v for j, v in zip(js["images"], py_vis)])),
        "rollouts": len(py_traj), "rollout_steps": 150,
        "max_abs_state_diff": max(float(np.max(np.abs(np.array(j) - np.array(p)))) for j, p in zip(js["rollouts"], py_traj)),
        "tags_python": int(sum(t[6] for tr in py_traj for t in tr)),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
    }
    out = ROOT / f"runs/camgame/web/parity_{layout}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("layout", "images_with_opponent", "max_abs_pixel_diff", "pixels_differing", "in_view_agreement", "max_abs_state_diff", "tags_python")}))
    assert res["max_abs_pixel_diff"] <= 1 and res["in_view_agreement"] == 1.0 and res["max_abs_state_diff"] < 1e-9, res
    return res


if __name__ == "__main__":
    for name in sys.argv[1:] or ("H", "G0", "G3"):
        main(name)
