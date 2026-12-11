"""Image assets for the architecture figure (scripts/camgame/arch_figure_r1.py), from real data:

* ``camera.png``: the Seeker's 64x64 camera image at the moment shown in Fig. 1 (round 50000, step 350).
* ``map.png``: the floor-plan channel the agent receives for that map (G12o10), 64x64.
* ``belief.png``: our pretrained Hider world model's belief about the Seeker in the belief-sequence round
  (round 50002, 6 s after losing sight: the last frame of Fig. 4), drawn on that map; viridis, log scale.

    python scripts/camgame/arch_figure_assets.py      # writes CMSC848X_Final_Project/figures/arch_assets/*
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "CMSC848X_Final_Project/figures/arch_assets"


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    from hideseek.camgame import belief_eval as BE
    from hideseek.camgame import constants as C
    from hideseek.camgame.grid import map_image, to_image

    OUT.mkdir(parents=True, exist_ok=True)
    arenas = json.loads((ROOT / "CMSC848X_Final_Project/figures/fig_arenas.sources.json").read_text())
    rec = BE.load_round(ROOT / arenas["round"])
    t = int(arenas["step"])
    plt.imsave(OUT / "camera.png", rec["image"][t, C.SEEKER])
    plt.imsave(OUT / "map.png", map_image(arenas["layout"])[..., 0], cmap="gray", vmin=0, vmax=255)

    bs = json.loads((ROOT / "CMSC848X_Final_Project/figures/fig_belief_seq.sources.json").read_text())
    from dreamer.camgame_provenance import load_agent, resolve

    agent = load_agent(resolve(ROOT / bs["ckpt"], root=ROOT), device="cpu")
    rec2 = BE.load_round(ROOT / bs["round"])
    probs = BE.model_beliefs(agent, [rec2], C.HIDER, seed=0)[0]
    step = int(bs["steps"][4])  # 6 s after losing sight (the belief has spread; Fig. 4, last frame)
    img = to_image(probs[step][None])[0]
    fig = plt.figure(figsize=(1, 1), dpi=192)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(map_image(bs["layout"], 192)[..., 0], cmap="gray", vmin=-120, vmax=255, extent=(-12, 12, -12, 12))
    ax.imshow(np.ma.masked_less(img, 1e-3), origin="lower", extent=(-12, 12, -12, 12), cmap="viridis",
              norm=LogNorm(vmin=1e-3, vmax=float(img.max())), alpha=0.95, interpolation="nearest")
    ax.set_axis_off()
    fig.savefig(OUT / "belief.png", dpi=192)
    (OUT / "sources.json").write_text(json.dumps({"camera": {"round": arenas["round"], "step": t, "role": "seeker"},
                                                  "map": arenas["layout"],
                                                  "belief": {"round": bs["round"], "step": step, "ckpt": bs["ckpt"], "role": "hider"}}, indent=1))
    print(OUT)


if __name__ == "__main__":
    main()
