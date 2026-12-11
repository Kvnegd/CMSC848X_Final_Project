"""Does an actor exploit the frozen world model? Imagined vs real reward from the same starting states.

Starts: posterior states of recorded held-out rounds (scripted play, where the world model is in distribution),
filtered with the role's own observations. From each start the RSSM prior is rolled forward ``--horizon`` steps
(the training horizon) under three action sources: the trained actor (sampled, as in training), uniformly random
actions, and the recorded actions of the scripted player who was actually there. Reported: mean imagined
role-signed reward per step for each source, the actor's entropy at the starts, and the real tag rate per step
(scripted play on these rounds; the actor's own real rate comes from its evaluation file).

    pixi run python scripts/camgame/diagnose_imagination.py --ckpt runs/camgame/pilot_F/seeker/ent3e-4/belief_s0/final.pt \
        --data runs/camgame/chases/v6/heldout --rounds 8 --out runs/camgame/diagnosis/current/imagination_<name>.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import belief_eval as BE  # noqa: E402
from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.grid import map_image, walkable_mask  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--stride", type=int, default=5, help="use every k-th posterior state as a start")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    from dreamer.camgame_provenance import load_agent, resolve

    torch.set_num_threads(a.threads)
    prov = resolve(ROOT / a.ckpt, root=ROOT)
    ag = load_agent(prov, device=a.device)
    role = C.ROLE_NAMES.index(prov.role)
    sign = 1.0 if role == C.SEEKER else -1.0
    wm, actor = ag._wm, ag._task_behavior.actor
    files = sorted(pathlib.Path(ROOT / a.data).glob("round_*.npz"), key=lambda p: int(p.stem.split("_")[1]))[:a.rounds]
    imag = {"actor": [], "random": [], "recorded": []}
    ent, real = [], []
    gen = torch.Generator().manual_seed(0)
    for f in files:
        r = BE.load_round(f)
        T1 = len(r["tag"])
        act = r["action"][:, role].astype(np.int64)
        onehot = np.zeros((1, T1, C.NUM_ACTIONS), np.float32)
        ok = act >= 0
        ok[0] = False
        onehot[0, ok, act[ok]] = 1.0
        lay = BE.rec_layout(r)
        batch = {"image": r["image"][None, :, role], "map": np.broadcast_to(map_image(lay), (1, T1) + map_image(lay).shape),
                 "pose": r["obs_pose"][None, :, role], "clock": r["clock"][None], "action": onehot,
                 "is_first": np.eye(1, T1, dtype=np.float32), "is_terminal": np.zeros((1, T1), np.float32)}
        real.append(float(np.asarray(r["tag"])[1:].mean()))
        with torch.no_grad():
            data = wm.preprocess(batch)
            post, _ = wm.dynamics.observe(wm.encoder(data), data["action"], data["is_first"])
            idx = np.arange(16, T1 - a.horizon, a.stride)  # starts with memory, whose horizon stays inside the round
            mask = torch.as_tensor(walkable_mask(lay).astype(np.float32))[None].expand(len(idx), -1)
            actor.mask = mask
            start = {k: v[0, idx] for k, v in post.items()}
            ent.append(float(actor(wm.dynamics.get_feat(start)).entropy().mean()))
            for src in imag:
                s, tot = dict(start), []
                for h in range(1, a.horizon + 1):
                    feat = wm.dynamics.get_feat(s)
                    if src == "actor":
                        a_t = actor(feat).sample()
                    elif src == "random":
                        a_t = torch.nn.functional.one_hot(torch.randint(C.NUM_ACTIONS, (len(idx),), generator=gen), C.NUM_ACTIONS).float()
                    else:
                        a_t = data["action"][0, torch.as_tensor(idx + h)]
                    s = wm.dynamics.img_step(s, a_t)
                    tot.append(wm.heads["reward"](wm.dynamics.get_feat(s)).mode()[:, 0] * sign)
                imag[src].append(float(torch.stack(tot).mean()))
    res = {"checkpoint": prov.to_json(), "data": a.data, "rounds": len(files), "horizon": a.horizon,
           "imagined_reward_per_step": {k: float(np.mean(v)) for k, v in imag.items()},
           "actor_entropy_at_starts": float(np.mean(ent)), "real_tag_rate_per_step_scripted_play": float(np.mean(real))}
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("imagined_reward_per_step", "actor_entropy_at_starts", "real_tag_rate_per_step_scripted_play")}))


if __name__ == "__main__":
    main()
