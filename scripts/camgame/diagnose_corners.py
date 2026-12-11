"""Where does a world model's opponent belief go wrong: while seeing the opponent, or after losing it at a corner?

Filters fixed recorded rounds with a checkpoint's own observations and actions (as ``belief_eval.model_beliefs``)
and reports, for one role:

1. **Visible steps by distance** (true centre distance, m): error of the belief's expected position and of its most
   probable cell, and the probability on the opponent's true cell.
2. **Corner encounters**: the opponent in view for >= 3 steps, then out of view for >= ``--after`` steps, the Seeker
   not frozen. At the last visible step (k = 0) and k steps later: the two errors; the area (m^2) of the smallest
   cell sets holding 50% and 90% of the probability and whether the true cell is in the 90% set; and the
   probability inside the *reachable set*: walkable cells whose shortest walkable path from the opponent's true
   last-seen cell is at most ``v_max * k * dt + 0.5 m`` (``v_max`` = the opponent's top speed, boost included).
   The reachable set uses the true last-seen position, so it is a diagnostic, never an input.
3. The same encounter numbers for the privileged last-seen reference (``belief_eval.last_seen_beliefs``).

    pixi run python scripts/camgame/diagnose_corners.py --ckpt runs/camgame/matched_GR/hider/s2/belief/c120.pt \\
        --data runs/camgame/chases/r1/heldout --rounds 50 --device cuda --out runs/camgame/diagnosis/corners/GR_hider_s2_c120.json
"""

from __future__ import annotations

import argparse
import heapq
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import belief_eval as BE  # noqa: E402
from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.grid import N_CELLS, cell_centers, walkable_mask  # noqa: E402

OFFSETS = (0, 1, 3, 5, 10, 15)
DIST_BINS = ((0, 3), (3, 6), (6, 10), (10, 99))
CELL_AREA = C.GRID_CELL ** 2


def geodesic(mask: np.ndarray, src: int) -> np.ndarray:
    """Shortest walkable path length (m) from cell ``src`` to every cell (8-connected; no diagonal step past a
    blocked cell; inf where unreachable)."""
    m = mask.reshape(N_CELLS, N_CELLS).astype(bool)
    d = np.full(N_CELLS * N_CELLS, np.inf)
    d[src] = 0.0
    pq = [(0.0, src)]
    g = C.GRID_CELL
    steps = [(-1, 0, g), (1, 0, g), (0, -1, g), (0, 1, g), (-1, -1, g * 2 ** .5), (-1, 1, g * 2 ** .5), (1, -1, g * 2 ** .5), (1, 1, g * 2 ** .5)]
    while pq:
        du, u = heapq.heappop(pq)
        if du > d[u]:
            continue
        r, c = divmod(u, N_CELLS)
        for dr, dc, w in steps:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < N_CELLS and 0 <= cc < N_CELLS) or not m[rr, cc]:
                continue
            if dr and dc and not (m[r + dr, c] and m[r, c + dc]):
                continue
            v = rr * N_CELLS + cc
            if du + w < d[v]:
                d[v] = du + w
                heapq.heappush(pq, (du + w, v))
    return d


def region_stats(p: np.ndarray, true_cell: int) -> tuple[float, float, bool]:
    order = np.argsort(-p)
    cum = np.cumsum(p[order])
    n50 = int(np.searchsorted(cum, 0.5) + 1)
    n90 = int(np.searchsorted(cum, 0.9) + 1)
    return n50 * CELL_AREA, n90 * CELL_AREA, bool(true_cell in set(order[:n90].tolist()))


def encounters(rec: dict, role: int, after: int) -> list[int]:
    """Last visible step of each qualifying encounter (in view >= 3 steps, then out >= ``after``, not frozen)."""
    iv = rec["in_view"][:, role].astype(bool)
    frz = rec["freeze"]
    out, T = [], len(iv)
    t = 3
    while t < T - after:
        if iv[t - 3:t].all() and not iv[t:t + after].any() and (frz[t - 1:t + after] == 0).all():
            out.append(t - 1)
            t += after
        else:
            t += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--after", type=int, default=15, help="steps out of view that an encounter needs")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from dreamer.camgame_provenance import load_agent, resolve

    t0 = time.time()
    prov = resolve(ROOT / a.ckpt, root=ROOT)
    agent = load_agent(prov, device=a.device)
    agent.eval()
    role = C.ROLE_NAMES.index(prov.role)
    vmax = C.HIDER_BURST_SPEED if role == C.SEEKER else C.SEEKER_SPEED
    centers = cell_centers()
    files = sorted(pathlib.Path(ROOT / a.data).glob("round_*.npz"))[: a.rounds]
    vis = {f"{lo}-{hi}": {"mean_err": [], "mode_err": [], "p_true": []} for lo, hi in DIST_BINS}
    keys = ("mean_err", "mode_err", "area50", "area90", "in90", "reach_mass", "reach_area")
    enc = {src: {k: {kk: [] for kk in keys} for k in OFFSETS} for src in ("model", "last_seen")}
    n_enc = 0
    for f in files:
        rec = BE.load_round(f)
        lay = BE.rec_layout(rec)
        mask = walkable_mask(lay).ravel().astype(bool)
        probs = BE.model_beliefs(agent, [rec], role, seed=0)[0]
        ls = BE.last_seen_beliefs(rec, role, speed=vmax)
        tp = BE.true_positions(rec, role)
        own = rec["pose"][:, role, :2]
        iv = rec["in_view"][:, role].astype(bool)
        true_cell = np.array([int(np.argmin(((centers - x) ** 2).sum(1))) for x in tp])
        for t in np.flatnonzero(iv):
            dist = float(np.linalg.norm(tp[t] - own[t]))
            b = next(f"{lo}-{hi}" for lo, hi in DIST_BINS if lo <= dist < hi)
            p = probs[t]
            vis[b]["mean_err"].append(float(np.linalg.norm(p @ centers - tp[t])))
            vis[b]["mode_err"].append(float(np.linalg.norm(centers[int(np.argmax(p))] - tp[t])))
            vis[b]["p_true"].append(float(p[true_cell[t]]))
        for t0e in encounters(rec, role, a.after):
            n_enc += 1
            dgeo = geodesic(mask, int(true_cell[t0e]))
            for k in OFFSETS:
                t = t0e + k
                reach = dgeo <= vmax * k * C.DT + 0.5
                for src, P in (("model", probs), ("last_seen", ls)):
                    p = P[t]
                    a50, a90, in90 = region_stats(p, int(true_cell[t]))
                    e = enc[src][k]
                    e["mean_err"].append(float(np.linalg.norm(p @ centers - tp[t])))
                    e["mode_err"].append(float(np.linalg.norm(centers[int(np.argmax(p))] - tp[t])))
                    e["area50"].append(a50); e["area90"].append(a90); e["in90"].append(in90)
                    e["reach_mass"].append(float(p[reach].sum())); e["reach_area"].append(float(reach.sum() * CELL_AREA))

    def agg(d):
        return {k: (round(float(np.mean(v)), 4) if v else None) for k, v in d.items()} | {"n": len(next(iter(d.values())))}

    out = {
        "checkpoint": prov.to_json(), "data": a.data, "rounds": len(files), "role": prov.role,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
        "opponent_top_speed_mps": vmax, "encounter_rule": f"in view >= 3 steps, then out of view >= {a.after} steps, Seeker not frozen",
        "visible_by_distance_m": {b: agg(v) for b, v in vis.items()},
        "encounters": n_enc,
        "corner": {src: {str(k): agg(v) for k, v in d.items()} for src, d in enc.items()},
        "wall_s": round(time.time() - t0, 1),
    }
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(p)


if __name__ == "__main__":
    main()
