"""Validate a recorded chase directory before any training reads it (docs/REDESIGN_PLAN.md, review RD-02).

Checks every split against the expected plan: the number of rounds, contiguous seed ranges, the controller mix by seed
range (train: default mix for the first half, sighting mix for the second when --mixed), every round's length
(round_steps + 1 observations), and that every round's map belongs to the right pool (train/heldout: training maps;
heldout_unseen: held-out maps). Training and the fixed store read the first N files sorted by seed, so the store is
seeds TRACKER_TRAIN_SEED0 .. +199 (default mix). Writes <dir>/validation.json and exits non-zero on any failure.

    python scripts/camgame/validate_chases.py runs/camgame/chases/r1 --train 1800 --heldout 100 --heldout-unseen 100 --mixed
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.maps import pool  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--train", type=int, required=True)
    ap.add_argument("--heldout", type=int, required=True)
    ap.add_argument("--heldout-unseen", type=int, required=True)
    ap.add_argument("--mixed", action="store_true", help="train: first half default mix, second half sighting mix")
    a = ap.parse_args()
    d = ROOT / a.dir
    sys.path.insert(0, str(ROOT / "scripts/camgame"))
    from record_chases import controllers_for

    errors, report = [], {}
    spec = {"train": (a.train, C.TRACKER_TRAIN_SEED0, set(pool("train"))),
            "heldout": (a.heldout, C.TRACKER_HELDOUT_SEED0, set(pool("train"))),
            "heldout_unseen": (a.heldout_unseen, C.TRACKER_HELDOUT_SEED0 + 5000, set(pool("heldout")))}
    for split, (n, s0, maps) in spec.items():
        files = sorted((d / split).glob("round_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
        seeds = [int(p.stem.split("_")[1]) for p in files]
        if seeds != list(range(s0, s0 + n)):
            errors.append(f"{split}: {len(seeds)} rounds, seeds {seeds[:1]}..{seeds[-1:]}, expected {n} from {s0}")
        bad_len, bad_map, bad_shape = 0, 0, 0
        T1 = C.ROUND_STEPS + 1
        for p in files:
            with np.load(p) as z:
                if len(z["tag"]) != T1:
                    bad_len += 1
                if str(z["layout"]) not in maps:
                    bad_map += 1
                shapes = {"image": (T1, 2, C.IMAGE_SIZE, C.IMAGE_SIZE, 3), "pose": (T1, 2, 3), "obs_pose": (T1, 2, 4),
                          "action": (T1, 2), "reward": (T1, 2), "in_view": (T1, 2), "opp_cell": (T1, 2), "freeze": (T1,),
                          "clock": (T1, 2), "tag": (T1,), "armed": (T1,), "dist": (T1,)}
                if any(z[k].shape != v for k, v in shapes.items()) or int(z["freeze"].max()) > C.FREEZE_STEPS:
                    bad_shape += 1
        man_s = json.loads((d / f"manifest_{split}.json").read_text())
        if man_s.get("round_steps") != C.ROUND_STEPS or man_s.get("freeze_steps") != C.FREEZE_STEPS:
            errors.append(f"{split}: manifest rules {man_s.get('round_steps')}/{man_s.get('freeze_steps')} != {C.ROUND_STEPS}/{C.FREEZE_STEPS}")
        if {r["file"].split("/")[-1] for r in man_s["rounds"]} != {p.name for p in files}:
            errors.append(f"{split}: manifest and files differ")
        if split.startswith("heldout") and any(r["controllers"] != {"seeker": "scripted_medium_seeker", "hider": "scripted_medium_hider"}
                                               for r in man_s["rounds"]):
            errors.append(f"{split}: controllers other than scripted medium")
        if bad_shape:
            errors.append(f"{split}: {bad_shape} rounds with unexpected array shapes or a freeze above {C.FREEZE_STEPS}")
        if bad_len or bad_map:
            errors.append(f"{split}: {bad_len} rounds not {C.ROUND_STEPS + 1} steps, {bad_map} on maps outside the pool")
        import hashlib

        inventory = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}  # consumers check these (RD-02)
        man_by = {r["file"].split("/")[-1]: r for r in man_s["rounds"]}
        bad_bind = sum(1 for p in files if p.name in man_by and (man_by[p.name]["seed"] != int(p.stem.split("_")[1])))
        if bad_bind:
            errors.append(f"{split}: {bad_bind} manifest rows bound to the wrong seed")
        report.setdefault("inventory", {})[split] = inventory
        report[split] = {"rounds": len(files), "seeds": [seeds[0], seeds[-1]] if seeds else None,
                         "round_len": C.ROUND_STEPS + 1, "bad_len": bad_len, "bad_map": bad_map}
    man = json.loads((d / "manifest_train.json").read_text())
    want = {r["seed"]: r["controllers"] for r in man["rounds"]}
    mism = 0
    for i, s in enumerate(range(C.TRACKER_TRAIN_SEED0, C.TRACKER_TRAIN_SEED0 + a.train)):
        mix = "sighting" if a.mixed and i >= a.train // 2 else "default"
        sk, hd = controllers_for("train", s, mix)
        got = want.get(s)
        if got is None or not (got["seeker"].startswith(sk) and got["hider"].startswith(hd)):
            mism += 1
    if mism:
        errors.append(f"train: {mism} rounds whose controllers differ from the planned mix")
    report.update({"store_seeds": [C.TRACKER_TRAIN_SEED0, C.TRACKER_TRAIN_SEED0 + 199], "controller_mismatches": mism,
                   "errors": errors, "valid": not errors})
    (d / "validation.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
