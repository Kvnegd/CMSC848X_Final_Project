"""Record scripted RGB chases for the belief tracker (docs/CAMGAME.md, "Scripted chases").

Every round stores both roles' camera frames, public poses and clock, actions, rewards and the hidden
labels (opponent cell, in-view and line-of-sight flags) that only training targets and scoring use.

* ``train``: seeds TRACKER_TRAIN_SEED0 + i; per-round controller difficulty drawn from the seed
  (easy / medium / hard with probability 0.25 / 0.5 / 0.25 for each role), for coverage.
* ``heldout``: seeds TRACKER_HELDOUT_SEED0 + i; scripted medium vs scripted medium. These histories
  are fixed and shared by every model and baseline that is scored on them.

    pixi run python scripts/camgame/record_chases.py --split train --rounds 800 --out runs/camgame/chases/v1
    pixi run python scripts/camgame/record_chases.py --split heldout --rounds 100 --out runs/camgame/chases/v1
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
from hideseek.camgame.rollout import play_round  # noqa: E402

DIFFS = ("easy", "medium", "hard")
P_DIFF = (0.25, 0.5, 0.25)
ARRAY_KEYS = ("image", "obs_pose", "pose", "clock", "action", "reward", "tag", "freeze", "armed", "in_view", "los",
              "opp_cell", "opp_pixels", "dist")


# Sighting-heavy mix (docs/CAMGAME_AUDIT.md 10.12): camera-only and hard Seekers that search from a distance, and
# camera-only or random Hiders that are seen more often and from farther away, on the same maps and 90 s rounds.
SIGHTING_SEEKERS = ("scripted_medium", "scripted_hard", "lastseen_cam")
SIGHTING_HIDERS = ("scripted_medium", "lastseen_cam", "random")


def controllers_for(split: str, seed: int, mix: str = "default") -> tuple[str, str]:
    if split.startswith("heldout"):
        return "scripted_medium", "scripted_medium"
    rng = np.random.default_rng([seed, 7])
    if mix == "sighting":
        return SIGHTING_SEEKERS[int(rng.integers(3))], SIGHTING_HIDERS[int(rng.integers(3))]
    return tuple(f"scripted_{DIFFS[int(rng.choice(3, p=P_DIFF))]}" for _ in range(2))  # type: ignore[return-value]


SPLIT_MAPS = {"train": "train", "heldout": "train", "heldout_unseen": "heldout"}


def _one(job: tuple) -> dict:
    split, seed, steps, out, mix = job
    s_spec, h_spec = controllers_for(split, seed, mix)
    from hideseek.camgame.maps import pool

    cfg = CamGameConfig(round_steps=steps, layouts=pool(SPLIT_MAPS[split]))
    rec = play_round(make_bot(s_spec, C.SEEKER, cfg.layout), make_bot(h_spec, C.HIDER, cfg.layout), seed, cfg, images=True)
    path = pathlib.Path(out) / split / f"round_{seed}.npz"
    np.savez_compressed(path, layout=np.array(rec["layout"]), **{k: rec[k] for k in ARRAY_KEYS})
    return {"seed": seed, "layout": rec["layout"], "file": str(path.relative_to(pathlib.Path(out))), "controllers": rec["controllers"],
            "tags": int(rec["tag"].sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "heldout", "heldout_unseen"), required=True)
    ap.add_argument("--rounds", type=int, required=True)
    ap.add_argument("--steps", type=int, default=C.ROUND_STEPS)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default="runs/camgame/chases/v1")
    ap.add_argument("--seed-offset", type=int, default=0, help="first round index (extra rounds of a split without reusing seeds)")
    ap.add_argument("--mix", choices=("default", "sighting"), default="default", help="controller mix of the train split")
    a = ap.parse_args()
    out = (ROOT / a.out).resolve()
    (out / a.split).mkdir(parents=True, exist_ok=True)
    seed0 = {"train": C.TRACKER_TRAIN_SEED0, "heldout": C.TRACKER_HELDOUT_SEED0, "heldout_unseen": C.TRACKER_HELDOUT_SEED0 + 5000}[a.split] + a.seed_offset
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()  # at the START
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True, cwd=ROOT).strip())
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        rounds = pool.map(_one, [(a.split, seed0 + i, a.steps, str(out), a.mix) for i in range(a.rounds)], chunksize=1)
    manifest = {
        "split": a.split, "seeds": [seed0, seed0 + a.rounds - 1], "round_steps": a.steps,
        "layout": "pool:" + SPLIT_MAPS[a.split], "freeze_steps": C.FREEZE_STEPS, "seeker_turn_while_frozen": C.SEEKER_TURN_WHILE_FROZEN,
        "commit": commit, "dirty": dirty, "mix": a.mix,
        "wall_s": round(time.time() - t0, 1), "rounds": rounds,
    }
    (out / f"manifest_{a.split}.json").write_text(json.dumps(manifest, indent=1))
    print(f"{a.split}: {a.rounds} rounds in {manifest['wall_s']} s -> {out / a.split}")


if __name__ == "__main__":
    main()
