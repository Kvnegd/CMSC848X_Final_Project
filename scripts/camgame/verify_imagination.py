"""Verify imagination against the simulator: replay imagined ego-action sequences from matching full states.

One process plays rounds between a learned Seeker (built from its provenance, sampled actions) and the fixed
scripted Hider. Every ``--every`` steps the full simulator state (game core and the scripted Hider, including its
memory and random state) is deep-copied. From the Seeker's current posterior latent the world model imagines
``--horizon`` steps under the actor (as in training), giving an ego-action sequence, imagined tag rewards, imagined
own positions (pose decoder) and, with a coverage bonus configured, imagined novelty. The same action sequence is
then executed in the copied simulator against the copied Hider. Reported per start and pooled: imagined vs real
tags within the horizon, own-position error along the horizon, imagined vs real first-visit cells.

    pixi run python scripts/camgame/verify_imagination.py --ckpt runs/camgame/pilot_F/seeker/ent3e-4/belief_s0/final.pt \
        --rounds 4 --out runs/camgame/diagnosis/current/verify_<name>.json --device cpu
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.bots import make_bot, make_cam_view  # noqa: E402
from hideseek.camgame.core import CamGameConfig, CamGameCore  # noqa: E402
from hideseek.camgame.grid import map_image, walkable_mask  # noqa: E402
from hideseek.camgame.maps import pools  # noqa: E402
from hideseek.camgame.replay import COVER_CELLS, cover_cell  # noqa: E402
from hideseek.camgame.rollout import round_rngs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=C.DEV_SEED0)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    from dreamer.camgame_agent import coverage_bonus
    from dreamer.camgame_provenance import load_agent, resolve

    torch.set_num_threads(a.threads)
    prov = resolve(ROOT / a.ckpt, expect_role="seeker", root=ROOT)
    ag = load_agent(prov, device=a.device)
    wm, actor = ag._wm, ag._task_behavior.actor
    cb = getattr(ag._config, "coverage_bonus", None) or {}
    maps = tuple(pools()["train"])
    starts = []
    for i in range(a.rounds):
        seed = a.seed0 + i
        core = CamGameCore(CamGameConfig(layouts=maps))
        core_seed, rng_s, rng_h = round_rngs(seed)
        obs = core.reset(seed=core_seed)
        lay = core.layout_name
        hider = make_bot("scripted_medium", C.HIDER, lay)
        hider.reset(rng_h)
        torch.manual_seed(seed)
        state = None
        visited = np.zeros(COVER_CELLS, bool)
        visited[cover_cell(np.array(core.own_pose(C.SEEKER)[:2]))] = True
        mask = walkable_mask(lay).astype(np.float32)[None]
        for t in range(1, core.config.round_steps + 1):
            o = {"image": obs[C.SEEKER]["image"][None], "map": map_image(lay)[None], "pose": obs[C.SEEKER]["pose"][None],
                 "clock": obs[C.SEEKER]["clock"][None], "belief_mask": mask, "is_first": np.array([1.0 if t == 1 else 0.0]),
                 "is_terminal": np.zeros(1)}
            act, state, _ = ag.policy(o, state, training=True)
            left = core.config.round_steps - (t - 1)
            if t > 16 and (t - 1) % a.every == 0 and left > a.horizon:
                # imagine from the posterior of observation t-1 (the state the action was chosen in)
                with torch.no_grad():
                    lat = {k: v.clone() for k, v in state[0].items()}
                    actor.mask = torch.as_tensor(mask, device=a.device)
                    seq, rew, xy_im = [], [], []
                    s_ = lat
                    for h in range(a.horizon):
                        f = wm.dynamics.get_feat(s_)
                        a_h = actor(f).sample()
                        seq.append(int(a_h.argmax(-1)[0]))
                        s_ = wm.dynamics.img_step(s_, a_h)
                        f2 = wm.dynamics.get_feat(s_)
                        rew.append(float(wm.heads["reward"](f2).mode()[0, 0]))
                        xy_im.append((wm.heads["decoder"]._mlp(f2)["pose"].mode()[0, :2] * C.CANVAS_HALF).cpu().numpy())
                    xy0 = np.array(core.own_pose(C.SEEKER)[:2])
                    xy_seq = torch.as_tensor(np.stack([xy0] + xy_im)[:, None, :], dtype=torch.float32)
                    nov_im = coverage_bonus(xy_seq, torch.as_tensor(visited[None], dtype=torch.float32), 1.0, 10**6)[1:, 0].numpy()
                # replay the same ego actions in a copy of the full simulator state, against a copy of the Hider
                sim = copy.deepcopy(core)
                hid = copy.deepcopy(hider, memo={id(hider.map): hider.map})  # share the read-only planning grid
                real_tags, xy_real = [], []
                v_real = visited.copy()
                nov_real = []
                for h in range(a.horizon):
                    st = sim.step(seq[h], hid.act(make_cam_view(sim, C.HIDER)))
                    real_tags.append(bool(st.info["tag"]))
                    p = np.array(sim.own_pose(C.SEEKER)[:2])
                    xy_real.append(p)
                    c = int(cover_cell(p))
                    nov_real.append(not v_real[c])
                    v_real[c] = True
                err = np.linalg.norm(np.stack(xy_im) - np.stack(xy_real), axis=-1)
                starts.append({"seed": seed, "t": t - 1, "layout": lay, "imag_tag_reward": float(np.sum(rew)),
                               "imag_tag_peak": float(np.max(rew)), "real_tags": int(np.sum(real_tags)),
                               "pos_err_m_h1": float(err[0]), "pos_err_m_h5": float(err[min(4, len(err) - 1)]),
                               "pos_err_m_h15": float(err[-1]), "imag_new_cells": float(np.sum(nov_im)), "real_new_cells": int(np.sum(nov_real))})
            hid_a = hider.act(make_cam_view(core, C.HIDER))
            st = core.step(int(act[0]), hid_a)
            visited[cover_cell(np.array(core.own_pose(C.SEEKER)[:2]))] = True
            obs = st.obs
    v = {k: np.array([s[k] for s in starts], float) for k in starts[0] if k not in ("seed", "t", "layout")}
    res = {"checkpoint": prov.to_json(), "rounds": a.rounds, "starts": len(starts), "horizon": a.horizon,
           "imag_tag_reward_per_start": float(v["imag_tag_reward"].mean()), "real_tags_per_start": float(v["real_tags"].mean()),
           "starts_imagining_a_tag(peak>0.5)": float((v["imag_tag_peak"] > 0.5).mean()),
           "starts_with_a_real_tag": float((v["real_tags"] > 0).mean()),
           "imagined_tag_and_real_tag": float(((v["imag_tag_peak"] > 0.5) & (v["real_tags"] > 0)).mean()),
           "pos_err_m_mean_h1_h5_h15": [float(v["pos_err_m_h1"].mean()), float(v["pos_err_m_h5"].mean()), float(v["pos_err_m_h15"].mean())],
           "new_cells_per_start_imagined_vs_real": [float(v["imag_new_cells"].mean()), float(v["real_new_cells"].mean())],
           "per_start": starts}
    p = ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_start", "checkpoint")}))


if __name__ == "__main__":
    main()
