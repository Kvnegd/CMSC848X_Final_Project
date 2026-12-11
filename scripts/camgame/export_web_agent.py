"""Export a trained camera-tag agent for the browser arena (web/arena): the parts needed to act, in float16.

Per agent: encoder (CNN on image + map, MLP on clock + pose), the RSSM's observation path (img_in, GRU, obs_out,
obs_stat), the belief head, and the actor (grid encoder + MLP), plus the learned initial state. Also writes, once, the
floor-plan image and walkable mask of every map of the pool (exactly hideseek.camgame.grid), and a parity file: the
PyTorch reference run of one recorded round (posterior mode, greedy actions, teacher-forced own actions) that
web/arena/agent_parity_node.js must reproduce.

    python scripts/camgame/export_web_agent.py --ckpt runs/camgame/matched_GR/seeker/s0/belief/c120.pt --name seeker
    python scripts/camgame/export_web_agent.py --ckpt runs/camgame/matched_GR/hider/s0/belief/c120.pt --name hider
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "web/arena/agents"

KEYS = [  # (state_dict key, f16?) in the order the JS loader expects
    "_wm.encoder._cnn.layers.0.weight", "_wm.encoder._cnn.layers.1.norm.weight", "_wm.encoder._cnn.layers.1.norm.bias",
    "_wm.encoder._cnn.layers.3.weight", "_wm.encoder._cnn.layers.4.norm.weight", "_wm.encoder._cnn.layers.4.norm.bias",
    "_wm.encoder._cnn.layers.6.weight", "_wm.encoder._cnn.layers.7.norm.weight", "_wm.encoder._cnn.layers.7.norm.bias",
    "_wm.encoder._cnn.layers.9.weight", "_wm.encoder._cnn.layers.10.norm.weight", "_wm.encoder._cnn.layers.10.norm.bias",
    "_wm.encoder._mlp.layers.Encoder_linear0.weight", "_wm.encoder._mlp.layers.Encoder_norm0.weight", "_wm.encoder._mlp.layers.Encoder_norm0.bias",
    "_wm.encoder._mlp.layers.Encoder_linear1.weight", "_wm.encoder._mlp.layers.Encoder_norm1.weight", "_wm.encoder._mlp.layers.Encoder_norm1.bias",
    "_wm.dynamics._img_in_layers.0.weight", "_wm.dynamics._img_in_layers.1.weight", "_wm.dynamics._img_in_layers.1.bias",
    "_wm.dynamics._cell.layers.GRU_linear.weight", "_wm.dynamics._cell.layers.GRU_norm.weight", "_wm.dynamics._cell.layers.GRU_norm.bias",
    "_wm.dynamics._obs_out_layers.0.weight", "_wm.dynamics._obs_out_layers.1.weight", "_wm.dynamics._obs_out_layers.1.bias",
    "_wm.dynamics._obs_stat_layer.weight", "_wm.dynamics._obs_stat_layer.bias",
    "_wm.heads.belief.net.0.weight", "_wm.heads.belief.net.0.bias", "_wm.heads.belief.net.1.weight", "_wm.heads.belief.net.1.bias",
    "_wm.heads.belief.net.3.weight", "_wm.heads.belief.net.3.bias", "_wm.heads.belief.net.4.weight", "_wm.heads.belief.net.4.bias",
    "_wm.heads.belief.net.6.weight", "_wm.heads.belief.net.6.bias",
    "_task_behavior.actor.grid.conv.0.weight", "_task_behavior.actor.grid.conv.0.bias",
    "_task_behavior.actor.grid.conv.2.weight", "_task_behavior.actor.grid.conv.2.bias",
    "_task_behavior.actor.grid.fc.0.weight", "_task_behavior.actor.grid.fc.0.bias",
    "_task_behavior.actor.grid.fc.1.weight", "_task_behavior.actor.grid.fc.1.bias",
    "_task_behavior.actor.mlp.layers.Actor_linear0.weight", "_task_behavior.actor.mlp.layers.Actor_norm0.weight",
    "_task_behavior.actor.mlp.layers.Actor_norm0.bias",
    "_task_behavior.actor.mlp.layers.Actor_linear1.weight", "_task_behavior.actor.mlp.layers.Actor_norm1.weight",
    "_task_behavior.actor.mlp.layers.Actor_norm1.bias",
    "_task_behavior.actor.mlp.mean_layer.weight", "_task_behavior.actor.mlp.mean_layer.bias",
]


def load_agent(ckpt: pathlib.Path):
    import torch

    from dreamer.camgame_agent import CamAgent, load_config

    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = load_config(list(c["configs"]))
    cfg.device = "cpu"
    ag = CamAgent(cfg)
    ag.load(ckpt)
    ag.eval()
    return ag, c


def export_weights(ag, c, name: str, ckpt: pathlib.Path, dtype: str = "float16") -> dict:
    import torch

    sd = ag.state_dict()
    enc = ag._wm.encoder
    assert list(enc.cnn_shapes) == ["image", "map"], enc.cnn_shapes
    mlp_order = list(enc.mlp_shapes)
    assert sorted(mlp_order) == ["clock", "pose"], mlp_order
    with torch.no_grad():
        init = ag._wm.dynamics.initial(1)
    blobs, manifest, off = [], [], 0
    tensors = [(k, sd[k].float().numpy()) for k in KEYS]
    tensors += [("init.deter", init["deter"][0].numpy()), ("init.stoch", init["stoch"][0].reshape(-1).numpy())]
    for k, v in tensors:
        b = v.astype(np.float16 if dtype == "float16" else np.float32).tobytes()
        manifest.append({"key": k, "shape": list(v.shape), "offset": off, "n": int(v.size)})
        blobs.append(b)
        off += len(b)
    data = b"".join(blobs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.bin").write_bytes(data)
    meta = {"name": name, "role": c["role"], "arm": c["arm"], "actor_input": c["actor_input"], "cycle": c["cycle"],
            "seed": c.get("seed"), "checkpoint": str(ckpt.relative_to(ROOT)), "sha256_bin": hashlib.sha256(data).hexdigest(),
            "mlp_order": mlp_order, "dtype": dtype, "tensors": manifest}
    (OUT / f"{name}.json").write_text(json.dumps(meta))
    print(f"{name}: {len(data) / 1e6:.1f} MB, mlp order {mlp_order}")
    return meta


def export_maps() -> None:
    from hideseek.camgame.grid import map_image, walkable_mask

    pool = json.loads((ROOT / "configs/camgame_maps.json").read_text())
    out = {}
    for n in pool["train"] + pool["heldout"]:
        img = map_image(n)[..., 0]
        out[n] = {"map": base64.b64encode(img.astype(np.uint8).tobytes()).decode(),
                  "mask": base64.b64encode(np.packbits(walkable_mask(n).astype(np.uint8)).tobytes()).decode()}
    (OUT / "maps_obs.json").write_text(json.dumps(out))
    print(f"maps_obs.json: {len(out)} maps")


def parity(ag, name: str, round_path: str, steps: int) -> None:
    """Reference run for the JS port: posterior mode (no sampling), greedy actor, own recorded actions as the previous
    action (teacher forcing), so both runs see identical inputs at every step."""
    import torch

    from hideseek.camgame import belief_eval as BE
    from hideseek.camgame import constants as C
    from hideseek.camgame.grid import map_image, walkable_mask

    rec = BE.load_round(ROOT / round_path)
    role = C.ROLE_NAMES.index(ag_role(ag))
    lay = str(rec["layout"])
    mask = torch.as_tensor(walkable_mask(lay).astype(np.float32))[None]
    ag._task_behavior.actor.mask = mask
    latent, prev = None, None
    beliefs, logits, acts = [], [], []
    for t in range(steps):
        obs = {"image": rec["image"][t:t + 1, role], "map": map_image(lay)[None], "pose": rec["obs_pose"][t:t + 1, role],
               "clock": rec["clock"][t:t + 1], "is_first": np.array([t == 0], np.float32), "is_terminal": np.zeros(1, np.float32)}
        with torch.no_grad():
            data = ag._wm.preprocess(obs)
            embed = ag._wm.encoder(data)
            latent, _ = ag._wm.dynamics.obs_step(latent, prev, embed, data["is_first"], sample=False)
            feat = ag._wm.dynamics.get_feat(latent)
            dist = ag._task_behavior.actor(feat)
            lg = dist.logits if hasattr(dist, "logits") else None
            b = torch.softmax(ag._wm.belief_logits(feat, mask), -1)
        a_rec = int(rec["action"][t + 1, role]) if t + 1 < len(rec["action"]) else 0  # the action taken after obs t
        prev = torch.zeros(1, C.NUM_ACTIONS); prev[0, a_rec] = 1.0
        beliefs.append(b[0].numpy()); acts.append(int(dist.mode().argmax(-1)[0])); logits.append(lg[0].numpy() if lg is not None else None)
    ref = {"round": round_path, "layout": lay, "role": role, "steps": steps,
           "images": base64.b64encode(rec["image"][:steps, role].astype(np.uint8).tobytes()).decode(),
           "pose": rec["obs_pose"][:steps, role].tolist(), "clock": rec["clock"][:steps].tolist(),
           "prev_action": [int(rec["action"][t, role]) if t > 0 else -1 for t in range(steps)],
           "belief": [np.round(b, 6).tolist() for b in beliefs], "greedy": acts}
    (OUT / f"{name}_parity.json").write_text(json.dumps(ref))
    print(f"{name}_parity.json: {steps} steps of {round_path}")


def ag_role(ag) -> str:
    return ag._export_role


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--maps", action="store_true", help="also write maps_obs.json")
    ap.add_argument("--round", default="runs/camgame/chases/r1/heldout/round_50002.npz")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--dtype", default="float16", choices=("float16", "float32"))
    a = ap.parse_args()
    ckpt = ROOT / a.ckpt
    ag, c = load_agent(ckpt)
    ag._export_role = c["role"]
    export_weights(ag, c, a.name, ckpt, a.dtype)
    if a.maps:
        export_maps()
    parity(ag, a.name, a.round, a.steps)


if __name__ == "__main__":
    main()
