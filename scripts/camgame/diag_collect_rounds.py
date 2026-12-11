"""Record full rounds of one matchup for behaviour diagnosis (scripts/camgame/diagnose_pursuit.py).

Uses only APIs present in every camera-game version since the map pool (CamAgent, load_config,
AgentController, collect_round, VecCamGame), so the same file can be run from a checkout of an earlier game
version to replay that version's policies under their own rules and renderer. Learned sides are built from
``--configs`` with ``--actor-input`` given explicitly per side (the provenance resolver is newer than some of
those checkouts); the values used are written into the output.

    python scripts/camgame/diag_collect_rounds.py --seeker agent:runs/camgame/selfplay/G_s0/latest_seeker.pt \
        --seeker-input belief --hider scripted_medium --rounds 40 --out runs/camgame/diagnosis/previous_game/rounds_learned.npz
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.core import CamGameConfig  # noqa: E402
from hideseek.camgame.maps import pools  # noqa: E402
from hideseek.camgame.vecenv import VecCamGame  # noqa: E402

KEEP = ("action", "true_pose", "in_view", "los", "tag", "dist", "freeze", "reward")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeker", required=True)
    ap.add_argument("--hider", required=True)
    ap.add_argument("--seeker-input", default=None)
    ap.add_argument("--hider-input", default=None)
    ap.add_argument("--configs", nargs="+", default=["camgame"])
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--envs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--maps", default="train")
    ap.add_argument("--seed0", type=int, default=C.EVAL_SEED0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    from dreamer.camgame_agent import CamAgent, load_config
    from dreamer.camgame_selfplay import AgentController, collect_round

    game = CamGameConfig(layouts=tuple(pools()[a.maps]))
    vec = VecCamGame(a.envs, a.workers, game)
    sides = []
    for role, spec, mode in ((C.SEEKER, a.seeker, a.seeker_input), (C.HIDER, a.hider, a.hider_input)):
        if spec.startswith("agent:"):
            if mode not in ("belief", "prior"):
                raise SystemExit(f"give --{C.ROLE_NAMES[role]}-input belief|prior for {spec}")
            ag = CamAgent(load_config(a.configs, actor_input=mode, device=a.device))
            ag.load(ROOT / spec.split(":", 1)[1])
            ag.eval()
            assert ag._task_behavior.actor.input_mode == mode
            sides.append((spec.split(":", 1)[1], ag))
        else:
            sides.append((spec, None))
    torch.manual_seed(0)
    out = {k: [] for k in KEEP}
    out["layout"], out["seed"] = [], []
    seeds = [a.seed0 + i for i in range(a.rounds)]
    for b in range(0, a.rounds, a.envs):
        bs = seeds[b:b + a.envs]
        n = len(bs)
        batch = bs + [bs[-1]] * (a.envs - n)
        ctrls = []
        for role, (key, ag) in enumerate(sides):
            if ag is not None:
                c = AgentController(ag, role, key, training=False)
                c.start(np.arange(a.envs))
                ctrls.append(c)
        buf = collect_round(vec, batch, [(sides[0][0], sides[1][0])] * a.envs, ctrls)
        for k in KEEP:
            out[k].append(buf[k][:n])
        out["layout"] += [str(x) for x in buf["layout"][:n]]
        out["seed"] += bs
    vec.close()
    meta = {"seeker": a.seeker, "hider": a.hider, "seeker_input": a.seeker_input, "hider_input": a.hider_input,
            "configs": a.configs, "game": {k: v for k, v in game.__dict__.items() if k != "layouts"}, "maps": a.maps,
            "speeds": list(C.SPEED), "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()}
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **{k: np.concatenate(v) for k, v in out.items() if k in KEEP},
                        layout=np.array(out["layout"]), seed=np.array(out["seed"]), meta=json.dumps(meta))
    print(json.dumps({"out": str(p), "rounds": len(out["seed"]), "tags_per_round": float(np.concatenate(out["tag"]).sum() / len(out["seed"]))}))


if __name__ == "__main__":
    main()
