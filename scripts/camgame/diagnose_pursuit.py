"""Why does a Seeker fail to convert sight into tags? Behaviour diagnosis on recorded rounds.

Reads rounds written by ``scripts/camgame/diag_collect_rounds.py`` (each with its game's speeds in ``meta``) and
reports, for the Seeker, on steps where the Hider is in its image ("pursuit steps"):

* **Requested vs actual closing.** The commanded translation (heading after the yaw command + egocentric
  direction, at full speed) projected on the direction to the Hider, and the realised displacement after
  wall collisions projected on the same direction (both per full step length). Their gap is motion lost to
  walls; ``blocked`` = less than half the commanded step realised.
* **Traversable distance.** Shortest path on the bots' 0.5 m planning grid from Seeker to Hider vs straight
  line: chases across a wall look close but are not.
* **Visible without contact.** Continuous in-view episodes and how they end (tag, loss of sight, round end),
  with their duration and the distance closed.
* Example failures: the longest in-view episodes that did not end in a tag.

    pixi run python scripts/camgame/diagnose_pursuit.py --rounds-file runs/camgame/diagnosis/previous_game/rounds_learnedS_vs_scriptedH.npz \
        --out runs/camgame/diagnosis/previous_game/pursuit_learnedS.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.gridbots import grid_map  # noqa: E402


def q(a, ps=(10, 25, 50, 75, 90)):
    a = np.asarray(a, float)
    return [round(float(v), 3) for v in np.percentile(a, ps)] if a.size else None


def analyse(z: dict, max_dist: float = 10.0) -> dict:
    meta = json.loads(str(z["meta"]))
    speed = float(meta["speeds"][C.SEEKER])
    act, pose, iv, tag, frz = z["action"], z["true_pose"], z["in_view"], z["tag"], z["freeze"]
    N, T1 = tag.shape
    req, actc, blocked, moving, ratio = [], [], [], [], []
    episodes = []
    for n in range(N):
        g = grid_map(str(z["layout"][n]))
        dist_cache: dict[int, np.ndarray] = {}
        for t in range(1, T1):
            if not iv[n, t - 1, C.SEEKER] or frz[n, t - 1] > 0:
                continue
            s0, h0 = pose[n, t - 1, C.SEEKER, :2], pose[n, t - 1, C.HIDER, :2]
            d = h0 - s0
            e = float(np.hypot(*d))
            if e < 1e-6 or e > max_dist:
                continue
            u = d / e
            a = int(act[n, t, C.SEEKER])
            trans = a // C.N_YAW
            moving.append(trans > 0)
            if trans == 0:
                continue
            th1 = float(pose[n, t, C.SEEKER, 2])
            ang = th1 + C.TRANS_ANGLES[trans]
            r = np.array([math.cos(ang), math.sin(ang)])
            disp = pose[n, t, C.SEEKER, :2] - s0
            step = speed * C.DT
            req.append(float(r @ u))
            actc.append(float(disp @ u) / step)
            blocked.append(float(np.hypot(*disp)) < 0.5 * step)
            hc = g.cell_of(float(h0[0]), float(h0[1]))
            if hc not in dist_cache:
                dist_cache[hc] = g.dijkstra(hc)[0]
            pd = float(dist_cache[hc][g.cell_of(float(s0[0]), float(s0[1]))])
            if np.isfinite(pd):
                ratio.append(pd / max(e, 0.5))
        # continuous in-view episodes
        v = iv[n, :, C.SEEKER].astype(int)
        dd = np.diff(np.r_[0, v, 0])
        for s, en in zip(np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)):  # visible on [s, en)
            end_t = en - 1
            tagged = bool(tag[n, s:min(en + 1, T1)].any())
            kind = "tag" if tagged else ("round_end" if en >= T1 else "lost_sight")
            dist0 = float(np.hypot(*(pose[n, s, 0, :2] - pose[n, s, 1, :2])))
            dist1 = float(np.hypot(*(pose[n, end_t, 0, :2] - pose[n, end_t, 1, :2])))
            episodes.append({"round_seed": int(z["seed"][n]), "layout": str(z["layout"][n]), "t": int(s), "steps": int(en - s),
                             "end": kind, "dist_start_m": round(dist0, 2), "dist_end_m": round(dist1, 2),
                             "frozen_steps": int((frz[n, s:en] > 0).sum())})
    req, actc, blocked = np.array(req), np.array(actc), np.array(blocked)
    ep = episodes
    out = {
        "meta": meta, "rounds": int(N), "tags_per_round": float(tag[:, 1:].sum() / N),
        "pursuit_steps": len(moving), "moving_share": float(np.mean(moving)) if moving else None,
        "requested_closing_cos": q(req), "requested_toward_share(cos>0.7)": float((req > 0.7).mean()) if req.size else None,
        "requested_away_share(cos<0)": float((req < 0).mean()) if req.size else None,
        "actual_closing_per_step": q(actc), "blocked_share(<50% of step)": float(blocked.mean()) if blocked.size else None,
        "closing_lost_to_walls_mean": float((np.clip(req, 0, None) - np.clip(actc, 0, None)).mean()) if req.size else None,
        "path_over_straight_ratio": q(ratio), "path_over_straight_gt_1.5_share": float((np.array(ratio) > 1.5).mean()) if ratio else None,
        "visible_episodes": {
            "n": len(ep), "per_round": len(ep) / N,
            "ending": {k: sum(e["end"] == k for e in ep) for k in ("tag", "lost_sight", "round_end")},
            "steps_q_by_end": {k: q([e["steps"] for e in ep if e["end"] == k]) for k in ("tag", "lost_sight", "round_end")},
            "visible_steps_not_ending_in_tag_per_round": sum(e["steps"] for e in ep if e["end"] != "tag") / N,
            "distance_closed_m_by_end": {k: q([e["dist_start_m"] - e["dist_end_m"] for e in ep if e["end"] == k]) for k in ("tag", "lost_sight")},
        },
        "example_failures": sorted([e for e in ep if e["end"] != "tag" and e["frozen_steps"] == 0], key=lambda e: -e["steps"])[:8],
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds-file", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for f in a.rounds_file:
        with np.load(ROOT / f, allow_pickle=False) as z:
            res[pathlib.Path(f).stem] = analyse({k: z[k] for k in z.files})
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, json.dumps({kk: v[kk] for kk in ("tags_per_round", "moving_share", "requested_toward_share(cos>0.7)",
                                                  "blocked_share(<50% of step)", "closing_lost_to_walls_mean")}),
              json.dumps(v["visible_episodes"]["ending"]))


if __name__ == "__main__":
    main()
