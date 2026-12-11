"""Play and record one round with any controllers, for clips (docs/CAMGAME.md step 6).

Learned roles (``agent:<ckpt>``, greedy; ``agent_sample:<ckpt>``) act on their own public observation; their
predicted beliefs, exactly as the actor read them, are stored as ``belief_seeker`` / ``belief_hider``.
Scripted roles (``scripted_medium``, ``lastseen_cam``, ``random``) act on their own camera view.
The output has the same arrays as a recorded chase, so ``make_clip.py --chase`` can render it
(``--beliefs-from-file`` uses the stored beliefs).

    pixi run python scripts/camgame/play_round.py --seeker agent:runs/.../latest_seeker.pt \
        --hider agent:runs/.../latest_hider.pt --seed 60000 --out runs/camgame/rounds/selfplay_60000.npz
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
from hideseek.camgame.bots import make_bot, make_cam_view  # noqa: E402
from hideseek.camgame.core import CamGameConfig, CamGameCore  # noqa: E402
from hideseek.camgame.rollout import new_record, round_rngs, write_step  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeker", required=True)
    ap.add_argument("--hider", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--override", action="append", default=[], help="as in evaluate.py: PATH:actor_input=...[,role=...]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--map", default="H", help="layout to play on")
    ap.add_argument("--device", default=None, help="e.g. cpu (default: the checkpoint's config)")
    a = ap.parse_args()

    import torch

    from dreamer.camgame_provenance import load_agent, parse_override, resolve
    from hideseek.camgame.grid import map_image, walkable_mask

    cfg = CamGameConfig(layout=a.map)
    core = CamGameCore(cfg)
    core_seed, rng_s, rng_h = round_rngs(a.seed)
    obs = core.reset(seed=core_seed)
    torch.manual_seed(a.seed)
    ctrl: dict[int, dict] = {}
    for role, (spec, rng) in enumerate(((a.seeker, rng_s), (a.hider, rng_h))):
        if spec.startswith(("agent:", "agent_sample:")):
            kind, path = spec.split(":", 1)
            ov = dict(parse_override(o) for o in a.override)
            prov = resolve(ROOT / path, expect_role=C.ROLE_NAMES[role], override=ov.get(path), root=ROOT)
            ag = load_agent(prov, **({"device": a.device} if a.device else {}))  # built as trained: role, actor input (belief / prior) and config from provenance
            ctrl[role] = {"agent": ag, "sample": kind == "agent_sample", "state": None, "name": spec, "prov": prov.to_json()}
        else:
            bot = make_bot(spec, role, cfg.layout)
            bot.reset(rng)
            ctrl[role] = {"bot": bot, "name": spec}
    T = cfg.round_steps
    rec = new_record(T, images=True)
    beliefs = {r: np.zeros((T + 1, 0), np.float32) for r in ctrl if "agent" in ctrl[r]}
    write_step(rec, 0, core, obs)
    for t in range(1, T + 1):
        acts = [0, 0]
        for role in (C.SEEKER, C.HIDER):
            c = ctrl[role]
            if "agent" in c:
                o = {"image": obs[role]["image"][None], "map": map_image(cfg.layout)[None], "pose": obs[role]["pose"][None],
                     "clock": obs[role]["clock"][None], "belief_mask": walkable_mask(cfg.layout).astype(np.float32)[None],
                     "is_first": np.array([1.0 if t == 1 else 0.0]), "is_terminal": np.zeros(1)}
                act, c["state"], b = c["agent"].policy(o, c["state"], training=c["sample"])
                acts[role] = int(act[0])
                if beliefs[role].shape[1] == 0:
                    beliefs[role] = np.zeros((T + 1, b.shape[1]), np.float32)
                beliefs[role][t - 1] = b[0]  # belief after observing obs t-1 (what the actor read for action t)
            else:
                acts[role] = c["bot"].act(make_cam_view(core, role))
        st = core.step(*acts)
        rec["action"][t] = acts
        rec["reward"][t] = st.reward
        rec["tag"][t] = st.info["tag"]
        write_step(rec, t, core, st.obs)
        obs = st.obs
    for r in beliefs:  # no action is chosen after the final observation; repeat the last belief for display
        beliefs[r][T] = beliefs[r][T - 1]
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    extra = {f"belief_{C.ROLE_NAMES[r]}": v for r, v in beliefs.items()}
    np.savez_compressed(out, layout=np.array(a.map), **{k: v for k, v in rec.items()}, **extra)
    meta = {"seed": a.seed, "layout": a.map, "seeker": a.seeker, "hider": a.hider, "tags": int(rec["tag"].sum()),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
            "learned": {C.ROLE_NAMES[r]: c["prov"] for r, c in ctrl.items() if "prov" in c},
            "note": "belief_<role>[t] is the belief after observation t; the last row repeats row T-1."}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
