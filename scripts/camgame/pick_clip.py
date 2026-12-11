"""Pick and render a demo clip of a learned agent (docs/CAMGAME_AUDIT.md 10): play rounds with play_round.py on
development seeds (maps drawn from the training pool by seed) until one meets a rule that looks only at the hidden
in-view labels, never at the belief: the learned role sees its opponent for >= 5 consecutive steps, then loses sight
for >= 10 consecutive steps (a sighting, a loss of sight). The clip runs from 20 steps before that sighting to 60 steps
after the loss, with the acting agent's own belief (the one its world model computed) and the actions it took.

    python scripts/camgame/pick_clip.py --role seeker --agent runs/.../belief/final.pt --opponent scripted_medium \
        --out runs/camgame/clips/final_seeker_belief.mp4
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import constants as C  # noqa: E402


def episode_window(in_view: np.ndarray, see: int = 5, lost: int = 10):
    """First (sighting start, loss start) with >= ``see`` visible steps followed by >= ``lost`` hidden steps."""
    v = np.asarray(in_view, bool)
    t = 1
    while t < len(v):
        if v[t]:
            s = t
            while t < len(v) and v[t]:
                t += 1
            if t - s >= see and t + lost <= len(v) and not v[t:t + lost].any():
                return s, t
        t += 1
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=C.ROLE_NAMES, required=True)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--opponent", default="scripted_medium")
    ap.add_argument("--seed0", type=int, default=C.DEV_SEED0 + 500)
    ap.add_argument("--tries", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from hideseek.camgame.maps import pools

    maps = list(pools()["train"])
    role = C.ROLE_NAMES.index(a.role)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    for i in range(a.tries):
        seed = a.seed0 + i
        lay = maps[seed % len(maps)]
        npz = out.parent / (out.stem + "_rounds") / f"round_{seed}.npz"  # make_clip reads the seed from round_<seed>
        npz.parent.mkdir(parents=True, exist_ok=True)
        sides = ["--seeker", f"agent:{a.agent}", "--hider", a.opponent] if role == C.SEEKER else \
                ["--seeker", a.opponent, "--hider", f"agent:{a.agent}"]
        subprocess.run([sys.executable, "scripts/camgame/play_round.py", *sides, "--seed", str(seed), "--map", lay,
                        "--device", a.device, "--out", str(npz.relative_to(ROOT))], check=True, cwd=ROOT)
        rec = np.load(npz)
        w = episode_window(rec["in_view"][:, role])
        print(json.dumps({"seed": seed, "map": lay, "tags": int(rec["tag"].sum()), "window": w}), flush=True)
        if w is None:
            continue
        start, stop = max(0, w[0] - 20), min(len(rec["tag"]) - 1, w[1] + 60)
        args = ["--chase", str(npz.relative_to(ROOT)), "--beliefs-from-file", "--start", str(start), "--stop", str(stop),
                "--controllers", f"{a.role.capitalize()}: learned {'/'.join(pathlib.Path(a.agent).parts[-4:-1])} | opponent: {a.opponent}",
                "--out", a.out, "--still", str(w[1] + 8), "--still-out", str(pathlib.Path(a.out).with_suffix(".png"))]
        subprocess.run([sys.executable, "scripts/camgame/make_clip.py", *args], check=True, cwd=ROOT)
        meta = {"rule": "first seed with >= 5 visible steps then >= 10 hidden steps (in-view labels only)", "seed": seed,
                "map": lay, "sighting_t": w[0], "loss_t": w[1], "frames": [start, stop], "agent": a.agent, "opponent": a.opponent}
        out.with_name(out.stem + "_pick.json").write_text(json.dumps(meta, indent=1))
        return
    raise SystemExit("no round met the rule")


if __name__ == "__main__":
    main()
