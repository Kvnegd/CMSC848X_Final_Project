"""Redesign calibration (docs/CAMGAME_AUDIT.md 11): scripted players on the training map seeds at several settings of map
openness, round length and Seeker freeze, bot-only (no pixels; the in-view flags use the same camera test).

Per setting: tags per minute, the share of steps the Seeker sees the Hider, sightings (in-view onsets) per minute and
the distance at their onset, losses of sight per minute, releases after a freeze with the Hider out of sight, the
Seeker's reacquisition time after a release, and the maps' mean sightline. Writes one JSON.

    python scripts/camgame/redesign_study.py --out runs/camgame/redesign/study_v1.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import constants as C  # noqa: E402


def _one(job: tuple) -> dict:
    from hideseek.camgame.bots import make_bot
    from hideseek.camgame.core import CamGameConfig
    from hideseek.camgame.rollout import play_round

    seed, lay, steps, freeze, pair = job
    render = any(p.startswith("lastseen_cam") for p in pair)  # camera-only bots read the rendered image
    cfg = CamGameConfig(layout=lay, round_steps=steps, freeze_steps=freeze, render=render)
    rec = play_round(make_bot(pair[0], C.SEEKER, lay), make_bot(pair[1], C.HIDER, lay), seed, cfg, images=render)
    iv = np.asarray(rec["in_view"][:, C.SEEKER], bool)
    dist = np.asarray(rec["dist"], float)
    tag = np.asarray(rec["tag"], bool)
    fr = np.asarray(rec["freeze"], int)
    on = np.flatnonzero(iv[1:] & ~iv[:-1]) + 1
    off = np.flatnonzero(~iv[1:] & iv[:-1]) + 1
    rel_hidden, reacq = [], []
    for k in np.flatnonzero(tag):
        rel = next((t for t in range(k + 1, len(iv)) if fr[t] == 0), None)
        if rel is None:
            continue
        rel_hidden.append(not iv[rel])
        nxt = next((t for t in range(rel, len(iv)) if iv[t]), None)
        reacq.append((nxt - rel) * C.DT if nxt is not None else None)
    return {"tags": int(tag.sum()), "seen_share": float(iv[1:].mean()), "onsets": int(on.size), "losses": int(off.size),
            "onset_dist": dist[on].tolist(), "rel_hidden": rel_hidden, "reacq": reacq, "minutes": steps * C.DT / 60}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=48, help="training map seeds G0.. (one round each per setting)")
    ap.add_argument("--openness", nargs="+", type=int, default=[0, 5, 10], help="x10")
    ap.add_argument("--steps", nargs="+", type=int, default=[450, 750])
    ap.add_argument("--freeze", nargs="+", type=int, default=[25, 40])
    ap.add_argument("--pairs", nargs="+", default=["scripted_medium,scripted_medium", "lastseen_cam,scripted_medium"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from hideseek.camgame import layouts, mapgen

    settings = list(itertools.product(a.openness, a.steps, a.freeze))
    pairs = [tuple(p.split(",")) for p in a.pairs]
    jobs, keys = [], []
    for (o, steps, frz), pair in itertools.product(settings, pairs):
        for m in range(a.maps):
            lay = f"G{m}" if o == 0 else f"G{m}o{o}"
            jobs.append((C.DEV_SEED0 + 7000 + m, lay, steps, frz, pair))
            keys.append((o, steps, frz, pair))
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        res = pool.map(_one, jobs, chunksize=2)
    sl = {o: float(np.mean([mapgen.style_metrics(layouts.get_layout(f"G{m}" if o == 0 else f"G{m}o{o}"))["mean_sightline_m"]
                            for m in range(0, a.maps, 6)])) for o in a.openness}
    out = {"wall_s": round(time.time() - t0, 1), "maps": a.maps, "settings": []}
    for (o, steps, frz), pair in itertools.product(settings, pairs):
        rs = [r for r, k in zip(res, keys) if k == (o, steps, frz, pair)]
        mins = sum(r["minutes"] for r in rs)
        d = np.concatenate([r["onset_dist"] for r in rs]) if any(r["onset_dist"] for r in rs) else np.zeros(0)
        rh = [x for r in rs for x in r["rel_hidden"]]
        rq = [x for r in rs for x in r["reacq"]]
        rq_ok = [x for x in rq if x is not None]
        out["settings"].append({
            "openness": o / 10, "round_s": steps * C.DT, "freeze_s": frz * C.DT, "pair": "/".join(pair),
            "mean_sightline_m": round(sl[o], 2), "tags_per_round": round(float(np.mean([r["tags"] for r in rs])), 2),
            "tags_per_min": round(sum(r["tags"] for r in rs) / mins, 2),
            "seen_share": round(float(np.mean([r["seen_share"] for r in rs])), 3),
            "sightings_per_min": round(sum(r["onsets"] for r in rs) / mins, 2),
            "losses_per_min": round(sum(r["losses"] for r in rs) / mins, 2),
            "sighting_dist_median_m": round(float(np.median(d)), 2) if d.size else None,
            "sightings_beyond_6m": round(float((d > 6).mean()), 3) if d.size else None,
            "releases_hider_hidden": round(float(np.mean(rh)), 3) if rh else None,
            "reacq_median_s": round(float(np.median(rq_ok)), 1) if rq_ok else None,
            "never_reacquired": round(1 - len(rq_ok) / len(rq), 3) if rq else None})
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    for s in out["settings"]:
        print(json.dumps(s))


if __name__ == "__main__":
    main()
