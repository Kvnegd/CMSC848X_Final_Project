"""Chase length vs speed gap and freeze, with scripted bots (docs/CAMGAME.md, decision log 2026-12-07 ~11:30).

Kevin, playing the Seeker at 3.0 / 2.85 m/s, spent a long time running down a Hider he was clearly going to
catch, and asked whether the freeze could be 5 s instead of 2.2 s. This study measures, for scripted medium vs
medium on the development seeds and the training pool, per variant (speed gap x freeze):

* tags per 90 s round and tag-free rounds;
* **chase in view**: for each tag, how long the Hider had been continuously in the Seeker's image before it;
  share of tags after more than 10 s of continuous chase (the "long, certain chase" Kevin found dull);
* **tags after a loss of sight**: share of tags whose pursuit (from the previous release, or the round start)
  included at least one loss of sight longer than 1 s: tags where knowing where the Hider went could matter;
* **after each release** (freeze over): share of releases with the Hider out of sight, and the time until the
  Seeker sees it again (censored at the round end).

    pixi run python scripts/camgame/chase_study.py --rounds 200 --out runs/camgame/dev_chase/chase_study.json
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
from hideseek.camgame.bots import make_bot  # noqa: E402
from hideseek.camgame.core import CamGameConfig  # noqa: E402
from hideseek.camgame.maps import pool as map_pool  # noqa: E402
from hideseek.camgame.rollout import play_round  # noqa: E402

BURST_RATIO = 1.55
GAPS = {"gap5": (3.0, 2.85), "gap9": (3.0, 2.75), "gap15": (3.0, 2.6)}
FREEZES = {"freeze2.2s": 11, "freeze5s": 25}


def _round(job: tuple) -> dict:
    seed, vs, vh, freeze, steps, maps = job
    cfg = CamGameConfig(round_steps=steps, render=False, freeze_steps=freeze, layouts=maps, seeker_speed=vs,
                        hider_speed=vh, hider_burst_speed=BURST_RATIO * vh)
    rec = play_round(make_bot("scripted_medium", C.SEEKER), make_bot("scripted_medium", C.HIDER), seed, cfg)
    return {"tag": np.asarray(rec["tag"]), "iv": np.asarray(rec["in_view"])[:, C.SEEKER].astype(bool),
            "freeze": np.asarray(rec["freeze"])}


def analyse(recs: list[dict]) -> dict:
    tags, chase, lost_before, rel_hidden, reacq, reacq_cens = [], [], [], [], [], []
    for r in recs:
        tag, iv, fr = r["tag"], r["iv"], r["freeze"]
        T = len(tag) - 1
        tags.append(int(tag[1:].sum()))
        start = 0
        for k in np.flatnonzero(tag):
            # continuous in-view run ending at the tag
            j = k
            while j > 0 and iv[j - 1]:
                j -= 1
            chase.append((k - j) * C.DT)
            seg = iv[start:k + 1]
            x = np.r_[1, seg.astype(int), 1]
            d = np.diff(x)
            gaps = np.flatnonzero(d == 1) - np.flatnonzero(d == -1)
            lost_before.append(bool((gaps * C.DT > 1.0).any()) and seg.any())
            # release: first step after the tag with the freeze over
            rel = next((t for t in range(k + 1, T + 1) if fr[t] == 0), None)
            start = rel if rel is not None else T
            if rel is None:
                continue
            rel_hidden.append(not iv[rel])
            if not iv[rel]:
                nxt = next((t for t in range(rel, T + 1) if iv[t]), None)
                if nxt is None:
                    reacq_cens.append((T - rel) * C.DT)
                else:
                    reacq.append((nxt - rel) * C.DT)
    chase = np.array(chase)
    q = lambda a: [round(float(v), 1) for v in np.percentile(a, [25, 50, 75])] if len(a) else None  # noqa: E731
    n = np.array(tags)
    return {"tags_per_round": float(n.mean()), "tag_free_rounds": float((n == 0).mean()),
            "chase_in_view_s_q25_50_75": q(chase), "tags_after_chase_over_10s": float((chase > 10).mean()) if chase.size else None,
            "tags_after_a_loss_of_sight_over_1s": float(np.mean(lost_before)) if lost_before else None,
            "releases_with_hider_out_of_sight": float(np.mean(rel_hidden)) if rel_hidden else None,
            "reacquisition_s_q25_50_75_uncensored": q(reacq), "releases_never_reacquired": len(reacq_cens),
            "n_tags": int(chase.size)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--steps", type=int, default=C.ROUND_STEPS)
    ap.add_argument("--out", default="runs/camgame/dev_chase/chase_study.json")
    a = ap.parse_args()
    maps = tuple(map_pool("train"))
    out = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
           "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True, cwd=ROOT).strip()),
           "seeds": [C.DEV_SEED0, C.DEV_SEED0 + a.rounds - 1], "steps": a.steps, "maps": "train", "variants": {}}
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        for g, (vs, vh) in GAPS.items():
            for f, fs in FREEZES.items():
                recs = pool.map(_round, [(C.DEV_SEED0 + i, vs, vh, fs, a.steps, maps) for i in range(a.rounds)], chunksize=2)
                out["variants"][f"{g}_{f}"] = {"seeker_speed": vs, "hider_speed": vh, "freeze_steps": fs, **analyse(recs)}
                print(f"{g}_{f}", json.dumps(out["variants"][f"{g}_{f}"]), flush=True)
    out["wall_s"] = round(time.time() - t0, 1)
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
