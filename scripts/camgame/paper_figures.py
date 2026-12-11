"""Paper figures and table snippets from camera-game JSONs only (docs/CAMGAME.md; numbers never typed by hand).

    pixi run python scripts/camgame/paper_figures.py localization \
        --seeker runs/camgame/tracker/seeker_s0/eval/belief_u12000.json \
        --hider runs/camgame/tracker/hider_s0/eval/belief_u12000.json \
        --out CMSC848X_Final_Project/figures

Writes ``fig_localization.pdf`` and ``tab_localization.tex`` (a ``tabular`` to ``\\input``) plus a
``*.sources.json`` listing the JSONs each output was built from.
"""

from __future__ import annotations

import argparse

import numpy as np
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BINS = ["visible", "1-5", "6-15", "16-30", "31-60", "61+"]
BIN_LABELS = ["in view", "0.2-1", "1.2-3", "3.2-6", "6.2-12", ">12"]
METHODS = [("model", "world-model belief", "-o"), ("last_seen", "last-seen tracker", "--s"), ("uniform", "uniform prior", ":^")]


def localization(a: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "font.family": "serif"})
    import matplotlib.pyplot as plt

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    data = {"Seeker": json.loads((ROOT / a.seeker).read_text()), "Hider": json.loads((ROOT / a.hider).read_text())}
    fig, axes = plt.subplots(2, 2, figsize=(3.45, 3.3), sharex=True)
    for row, (role, d) in enumerate(data.items()):
        for col, (metric, ylabel) in enumerate((("p_true", "P(true cell)"), ("err_mean_m", "error of mean (m)"))):
            ax = axes[row, col]
            for key, label, style in METHODS:
                ys = [d[key][b][metric]["mean"] if d[key][b][metric] else float("nan") for b in BINS]
                lo = [d[key][b][metric]["ci95"][0] for b in BINS]
                hi = [d[key][b][metric]["ci95"][1] for b in BINS]
                x = range(len(BINS))
                ax.plot(x, ys, style, ms=3, lw=1, label=label)
                ax.fill_between(x, lo, hi, alpha=0.2)
            if metric == "p_true":
                ax.set_yscale("log")
            ax.set_title(f"{role}: {ylabel}", fontsize=8)
            ax.set_xticks(range(len(BINS)))
            ax.set_xticklabels(BIN_LABELS, rotation=45, fontsize=6)
            if row == 1:
                ax.set_xlabel("time since last in view (s)", fontsize=7)
    axes[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_localization.pdf")
    rows = []
    for role, d in data.items():
        for group, gname in (("never_seen", "never seen"), ("seen_then_lost", "seen, then lost")):
            cells = []
            for key, _, _ in METHODS:
                p = d[key][group]["p_true"]
                e = d[key][group]["err_mean_m"]
                cells.append(f"{p['mean']:.3f} & {e['mean']:.2f}")
            rows.append(f"{role} & {gname} & " + " & ".join(cells) + r" \\")
    tab = "\n".join([
        r"\begin{tabular}{llcccccc}", r"\toprule",
        r" & & \multicolumn{2}{c}{belief} & \multicolumn{2}{c}{last seen} & \multicolumn{2}{c}{uniform} \\",
        r"Role & opponent & $p$ & err (m) & $p$ & err (m) & $p$ & err (m) \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
    ])
    (out / "tab_localization.tex").write_text(tab + "\n")
    src = {"seeker": a.seeker, "hider": a.hider,
           "commits": {r: d.get("commit") for r, d in data.items()}, "updates": {r: d.get("update") for r, d in data.items()}}
    (out / "localization.sources.json").write_text(json.dumps(src, indent=1))
    print(out / "fig_localization.pdf", out / "tab_localization.tex")


def filmstrip(a: argparse.Namespace) -> None:
    """Seeker camera (top) and its belief about the Hider (bottom) at chosen steps of one recorded round."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "font.family": "serif"})
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    import numpy as np

    from hideseek.camgame import belief_eval as BE
    from hideseek.camgame import constants as C
    from hideseek.camgame.grid import to_image
    from hideseek.camgame.layouts import get_layout

    rec = BE.load_round(ROOT / a.chase)
    role = C.ROLE_NAMES.index(a.role)
    if a.belief_ckpt:
        from dreamer.camgame_agent import CamAgent, load_config

        ag = CamAgent(load_config(a.configs))
        ag.load(ROOT / a.belief_ckpt)
        ag.eval()
        probs = BE.model_beliefs(ag, [rec], role, seed=0)[0]
    else:
        probs = rec[f"belief_{a.role}"]
    frames = [int(f) for f in a.frames]
    fig, axes = plt.subplots(2, len(frames), figsize=(7.0, 2.9))
    lay = get_layout(a.layout)
    walls, H = lay.interior, lay.half
    since = BE.since_seen(rec["in_view"][:, role])
    for j, t in enumerate(frames):
        axes[0, j].imshow(rec["image"][t, role], interpolation="nearest")
        axes[0, j].set_title(f"t = {t * C.DT:.1f} s" + ("" if since[t] != 0 else " (in view)"), fontsize=7)
        axes[0, j].axis("off")
        ax = axes[1, j]
        img = to_image(probs[t][None], a.layout)[0]
        ax.imshow(img, origin="lower", extent=(-H, H, -H, H), cmap="magma",
                  vmin=0, vmax=float(probs[t].max()))
        for x0, y0, x1, y1 in walls:
            ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, color="#8a7a5a"))
        o = 1 - role
        ax.add_patch(patches.Circle(tuple(rec["pose"][t, o, :2]), C.AGENT_RADIUS, fill=False, ec="#00e5ff", lw=1.2))
        x, y, th = rec["pose"][t, role]
        ax.add_patch(patches.Wedge((x, y), 3.0, np.degrees(th) - C.HFOV_DEG[role] / 2, np.degrees(th) + C.HFOV_DEG[role] / 2,
                                   color="white", alpha=0.25))
        ax.add_patch(patches.Circle((x, y), 0.35, color="#e0301e" if role == 0 else "#1f5af2"))
        p_true = float(probs[t][int(rec["opp_cell"][t, role])])
        ax.set_title(f"P(true cell) {p_true:.3f}", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-H, H)
        ax.set_ylim(-H, H)
    fig.tight_layout(pad=0.2)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    (out.with_suffix(".sources.json")).write_text(json.dumps({"chase": a.chase, "belief_ckpt": a.belief_ckpt,
                                                              "frames": frames, "role": a.role}, indent=1))
    print(out)


def maps_redesign(a: argparse.Namespace) -> None:
    """Redesign (docs/CAMGAME_AUDIT.md 11): the same maze seeds before (openness 0, the iteration-1 maps) and after
    (openness 1.0: more rooms, more openings, open plazas), with each map's mean sightline, and the scripted-bot
    calibration of the redesigned game (runs/camgame/redesign/study_v1.json)."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "font.family": "serif"})
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    from hideseek.camgame import mapgen
    from hideseek.camgame.layouts import get_layout

    seeds = [0, 1, 3, 5, 11]
    study = json.loads((ROOT / "runs/camgame/redesign/study_v1.json").read_text())
    pick = lambda o, r, f: next(s for s in study["settings"] if s["openness"] == o and s["round_s"] == r and s["freeze_s"] == f
                                and s["pair"].startswith("scripted_medium"))  # noqa: E731
    old, new = pick(0.0, 90.0, 5.0), pick(1.0, 150.0, 8.0)
    fig = plt.figure(figsize=(7.1, 3.35))
    gs = fig.add_gridspec(2, 6, wspace=0.06, hspace=0.3, left=0.01, right=0.99, top=0.88, bottom=0.02,
                          width_ratios=[1, 1, 1, 1, 1, 1.35])
    floor, fill = "#f3f1ea", "#6f6b63"

    def draw(ax, name, tag, fc):
        lay = get_layout(name)
        ax.add_patch(patches.Rectangle((-12, -12), 24, 24, color=fill, lw=0))
        h = lay.half
        ax.add_patch(patches.Rectangle((-h, -h), 2 * h, 2 * h, color=floor, lw=0))
        for (x0, y0, x1, y1), c in zip(lay.interior, lay.interior_colors):
            col = fill if tuple(c) == mapgen.FILL_RGB else tuple(v * 0.78 for v in c)
            ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, color=col, lw=0))
        ax.add_patch(patches.Rectangle((-h, -h), 2 * h, 2 * h, fill=False, lw=0.8, ec="#2b2a27"))
        ax.set_xlim(-12, 12); ax.set_ylim(-12, 12); ax.set_aspect("equal"); ax.axis("off")
        sl = mapgen.style_metrics(lay)["mean_sightline_m"]
        ax.set_title(f"{name} · sightline {sl:.1f} m", fontsize=6.3, pad=2)
        ax.text(-11.5, 10.6, tag, fontsize=5.5, color="white", bbox=dict(boxstyle="round,pad=0.25", fc=fc, ec="none"))

    for k, sd in enumerate(seeds):
        draw(fig.add_subplot(gs[0, k]), f"G{sd}", "current", "#6f6b63")
        draw(fig.add_subplot(gs[1, k]), f"G{sd}o10", "open", "#1f7a5a")
    for row, (lab, d, rules) in enumerate((("Current game", old, "90 s rounds, 5 s freeze"),
                                           ("Redesigned game", new, "150 s rounds, 8 s freeze"))):
        ax = fig.add_subplot(gs[row, 5])
        ax.axis("off")
        lines = [lab, rules, "",
                 f"mean sightline   {d['mean_sightline_m']:.1f} m",
                 f"sightings/min     {d['sightings_per_min']:.1f}",
                 f"beyond 6 m        {100 * d['sightings_beyond_6m']:.0f}%",
                 f"losses of sight/min {d['losses_per_min']:.1f}",
                 f"tags per round    {d['tags_per_round']:.1f}",
                 f"Hider hidden at release {100 * d['releases_hider_hidden']:.0f}%"]
        ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=6.2, family="monospace",
                color="#1f7a5a" if row else "#2b2a27")
    fig.suptitle("Redesign: the same maze seeds opened up (more rooms and openings, open plazas); "
                 "bot statistics over 48 maps", fontsize=7.5, y=0.995)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    (out.with_suffix(".sources.json")).write_text(json.dumps({"seeds": seeds, "study": "runs/camgame/redesign/study_v1.json",
                                                             "settings": [old, new]}, indent=1))
    print(out)


def maps(a: argparse.Namespace) -> None:
    """Sample of the floor plans: the hand-built hallway map, generated training mazes of each outline style, held-out
    mazes, and the five door styles at scale. Maps are chosen by outline style only (configs/camgame_maps.json)."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "font.family": "serif"})
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    from hideseek.camgame import mapgen
    from hideseek.camgame.layouts import get_layout
    from hideseek.camgame.maps import pools

    meta = pools()["metrics"]
    train = ["H", "G0", "G1", "G3", "G5", "G11"]
    held = ["G1000", "G1001", "G1002", "G1004"]
    fig = plt.figure(figsize=(7.1, 2.75))
    gs = fig.add_gridspec(2, 6, wspace=0.06, hspace=0.32, left=0.01, right=0.99, top=0.9, bottom=0.02)
    floor, fill = "#f3f1ea", "#6f6b63"

    def draw(ax, name, tag):
        lay = get_layout(name)
        ax.add_patch(patches.Rectangle((-12, -12), 24, 24, color=fill, lw=0))
        h = lay.half
        ax.add_patch(patches.Rectangle((-h, -h), 2 * h, 2 * h, color=floor, lw=0))
        for (x0, y0, x1, y1), c in zip(lay.interior, lay.interior_colors):
            col = fill if tuple(c) == mapgen.FILL_RGB else tuple(v * 0.78 for v in c)
            ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, color=col, lw=0))
        ax.add_patch(patches.Rectangle((-h, -h), 2 * h, 2 * h, fill=False, lw=0.8, ec="#2b2a27"))
        ax.set_xlim(-12, 12); ax.set_ylim(-12, 12); ax.set_aspect("equal"); ax.axis("off")
        if name == "H":
            title = "Hallways (hand-built)"
        else:
            m = meta[name]
            title = f"{name} · {m['shape']} · {m['rooms']} rooms"
        ax.set_title(title, fontsize=6.5, pad=2)
        ax.text(-11.5, 10.6, tag, fontsize=5.5, color="white" if tag == "held-out" else "#2b2a27",
                bbox=dict(boxstyle="round,pad=0.25", fc="#b33a2e" if tag == "held-out" else "#e2dccb", ec="none"))

    for k, name in enumerate(train):
        draw(fig.add_subplot(gs[0, k]), name, "train")
    for k, name in enumerate(held):
        draw(fig.add_subplot(gs[1, k]), name, "held-out")
    ax = fig.add_subplot(gs[1, 4:])
    styles = ["archway", "wide", "narrow", "offset", "split"]
    step = 3.6
    for i, st in enumerate(styles):
        x0 = i * step
        for (rx0, ry0, rx1, ry1) in mapgen._segment_with_door(0.0, x0, x0 + 2.4, False, st, False):
            ax.add_patch(patches.Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0, color="#5d594f", lw=0))
        for px in (x0, x0 + 2.4):  # end posts mark the 2.4 m cell edge
            ax.add_patch(patches.Rectangle((px - 0.15, -0.6), 0.3, 1.2, color="#2b2a27", lw=0))
        ax.text(x0 + 1.2, -0.9, st, ha="center", va="top", fontsize=6)
    xn = 2 * step + 1.2
    ax.add_patch(patches.Circle((xn, 0.0), 0.35, fc="#ec4a35", ec="none", alpha=0.9))
    ax.text(xn, 0.75, "body (0.7 m)", ha="center", fontsize=5.5, color="#ec4a35")
    ax.annotate("", xy=(4 * step + 2.4, 0.75), xytext=(4 * step + 1.7, 0.75),
                arrowprops=dict(arrowstyle="-", color="#b33a2e", lw=0.8))
    ax.text(4 * step + 2.05, 0.95, "slit", ha="center", fontsize=5.5, color="#b33a2e")
    ax.set_xlim(-0.6, 4 * step + 3.0); ax.set_ylim(-2.0, 2.4); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Door styles, to scale", fontsize=6.5, pad=2)
    fig.suptitle("Training maps: the hallway map + 48 generated mazes; 12 held-out mazes test generalisation (24 x 24 m canvas)",
                 fontsize=7.5, y=0.995)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    (out.with_suffix(".sources.json")).write_text(json.dumps({"train": train, "heldout": held, "maps_file": "configs/camgame_maps.json"}, indent=1))
    print(out)


def _model_outputs(ckpt: str, rec: dict, role: int, t: int) -> dict:
    """Posterior belief and image reconstruction of a CamAgent at step t of a recorded round (CPU)."""
    import torch

    from dreamer.camgame_agent import CamAgent, load_config
    from hideseek.camgame import constants as C
    from hideseek.camgame.grid import map_image, walkable_mask

    ag = CamAgent(load_config(["camgame"], device="cpu"))
    ag.load(ROOT / ckpt)
    ag.eval()
    lay = str(np.asarray(rec["layout"]).item())
    T1 = t + 1
    a = rec["action"][:T1, role].astype(np.int64)
    onehot = np.zeros((1, T1, C.NUM_ACTIONS), np.float32)
    for k in range(1, T1):
        if a[k] >= 0:
            onehot[0, k, a[k]] = 1.0
    is_first = np.zeros((1, T1), np.float32)
    is_first[0, 0] = 1.0
    batch = {"image": rec["image"][None, :T1, role], "map": np.broadcast_to(map_image(lay), (1, T1) + map_image(lay).shape),
             "pose": rec["obs_pose"][None, :T1, role], "clock": rec["clock"][None, :T1], "action": onehot,
             "is_first": is_first, "is_terminal": np.zeros((1, T1), np.float32)}
    torch.manual_seed(0)
    with torch.no_grad():
        data = ag._wm.preprocess(batch)
        post, _ = ag._wm.dynamics.observe(ag._wm.encoder(data), data["action"], data["is_first"])
        feat = ag._wm.dynamics.get_feat(post)
        mask = torch.as_tensor(walkable_mask(lay).astype(np.float32))[None, None]
        belief = torch.softmax(ag._wm.belief_logits(feat, mask), -1)[0, -1].numpy()
        recon = ag._wm.heads["decoder"](feat)["image"].mode()[0, -1].numpy()  # NM512's decoder already adds 0.5
    return {"belief": belief, "recon": np.clip(recon, 0, 1), "layout": lay}


def architecture(a: argparse.Namespace) -> None:
    """The agent: what goes into the world model, how it is encoded, what it decodes, and how the actor reads the belief.
    Thumbnails are real: a held-out round's camera frame and floor plan, the model's reconstruction and its belief."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 6.5, "font.family": "serif"})
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    from hideseek.camgame import belief_eval as BE
    from hideseek.camgame.grid import map_image, to_image

    rec = BE.load_round(ROOT / a.chase)
    t, role = a.t, 0
    out_m = _model_outputs(a.ckpt, rec, role, t)
    cam, fp = rec["image"][t, role], map_image(out_m["layout"])[..., 0]
    bel = to_image(out_m["belief"][None])[0]
    true_cell = int(rec["opp_cell"][t, role])

    fig = plt.figure(figsize=(7.1, 2.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 142); ax.set_ylim(0, 60); ax.axis("off")
    C_IN, C_WM, C_BEL, C_POL, C_PRIV, INK = "#efece4", "#dfe8f5", "#f6e7c8", "#dcefe0", "#b33a2e", "#2b2a27"

    def box(x, y, w, h, fc, text=None, fs=5.8, bold=False, ec=INK, ls="-", lw=0.7, ty=None):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.0", fc=fc, ec=ec, lw=lw, ls=ls))
        if text:
            ax.text(x + w / 2, ty if ty is not None else y + h / 2, text, ha="center", va="center", fontsize=fs,
                    fontweight="bold" if bold else "normal", color=INK, linespacing=1.2)

    def arrow(x0, y0, x1, y1, color=INK, ls="-", lw=0.8, rad=0.0):
        ax.add_patch(patches.FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, color=color, lw=lw, ls=ls,
                                             connectionstyle=f"arc3,rad={rad}", zorder=6))

    def thumb(img, x, y, w, cmap=None):
        ax.imshow(img, extent=(x, x + w, y, y + w), cmap=cmap, interpolation="nearest", zorder=3)
        ax.add_patch(patches.Rectangle((x, y), w, w, fill=False, ec=INK, lw=0.5, zorder=4))

    for x, title in ((9.5, "Inputs at step t"), (29, "Encoders"), (53.5, "World model"), (87, "Decoded from s_t"), (125, "Policy")):
        ax.text(x, 57.5, title, ha="center", fontsize=6.8, fontweight="bold")
    # inputs
    thumb(cam, 2.5, 38, 14)
    since = int(BE.since_seen(rec["in_view"][:, role])[t])
    ax.text(9.5, 36.8, "ego camera, 64x64 RGB\n" + (f"(Hider last seen {since * 0.2:.1f} s ago)" if since > 0 else "(Hider in view)"),
            ha="center", va="top", fontsize=5.0)
    thumb(fp, 2.5, 18, 14, cmap="gray")
    ax.text(9.5, 16.8, "floor plan, 64x64 (static)", ha="center", va="top", fontsize=5.3)
    box(1.5, 3, 16, 8, C_IN, "pose (x, y, sin, cos)\nclock (time, freeze)", fs=5.3)
    # encoders
    box(21, 21, 16, 31, C_WM, "CNN\n\n4 conv layers\n4x4, stride 2\n32 to 256\nchannels\n\ncamera and\nfloor plan as\n4 channels", fs=5.5)
    box(21, 3, 16, 8, C_WM, "MLP\n2 x 256", fs=5.5)
    arrow(16.8, 45, 21, 40); arrow(16.8, 25, 21, 31); arrow(17.7, 7, 21, 7)
    ax.text(39, 33.5, "e_t", fontsize=6.5, style="italic", ha="center")
    arrow(37.2, 36, 41, 36); arrow(37.2, 7, 41, 18, rad=0.2)
    # RSSM
    box(41, 10, 25, 42, C_WM, None)
    ax.text(53.5, 49.5, "recurrent state space", ha="center", fontsize=5.8)
    box(43, 35, 21, 10, "white", "h_t: GRU, 512\nfrom h_t-1, z_t-1, a_t-1", fs=5.3)
    box(43, 15, 21, 15, "white", "z_t: 32 x 32\ncategorical\nposterior q(z_t|h_t, e_t)\nprior p(z_t|h_t)", fs=5.2)
    arrow(53.5, 35, 53.5, 30.3)
    ax.text(53.5, 6.5, "s_t = [h_t, z_t]", ha="center", fontsize=6.2, style="italic")
    ax.text(53.5, 2.5, "actions: 9 moves x 3 turns", ha="center", fontsize=5.0, color="#5d594f")
    # decoded outputs
    thumb(out_m["recon"], 70, 40, 12)
    ax.text(76, 38.8, "reconstruction", ha="center", va="top", fontsize=5.3)
    box(86, 42, 18, 9, C_WM, "pose, clock,\nreward, continue", fs=5.3)
    arrow(66.2, 44, 70, 45); arrow(66.2, 47, 86, 47, rad=-0.15)
    box(70, 11, 34, 23, C_BEL, None)
    ax.text(87, 31.5, "belief head (MLP)", ha="center", fontsize=5.8, fontweight="bold")
    ex = (71.5, 88.5, 12.5, 29.5)
    ax.imshow(np.where(fp[::-1] > 0, 0.96, 0.62), extent=ex, cmap="gray", vmin=0, vmax=1, origin="lower", zorder=3, interpolation="nearest")
    ax.imshow(np.ma.masked_less(bel, bel.max() * 0.02), extent=ex, cmap="magma_r", origin="lower", zorder=4, interpolation="nearest")
    ci, cj = true_cell % 48, true_cell // 48
    ax.add_patch(patches.Circle((ex[0] + (ci + 0.5) * 17 / 48, ex[2] + (cj + 0.5) * 17 / 48), 0.9, fill=False, ec="#0091b0", lw=0.9, zorder=5))
    ax.text(90, 28.5, "p(opponent's\ncell) on a\n48 x 48 grid,\nmasked to\nwalkable cells\n\nring: true cell\n(reader only)", fontsize=5.0, va="top", linespacing=1.2)
    arrow(66.2, 22, 70, 22)
    box(70, 2, 34, 6.5, "white", "cross-entropy vs. the true cell\n(privileged label, training only)", fs=5.0, ec=C_PRIV, ls="--")
    arrow(87, 8.7, 87, 11, color=C_PRIV, ls="--")
    # policy
    box(109, 42, 32, 9, C_POL, "actor: MLP([s_t, g]) to a_t", fs=5.8, bold=True)
    box(109, 25, 32, 11, C_POL, "grid encoder g\n2 conv + FC 256", fs=5.5)
    ax.text(125, 22.5, "belief arm reads the predicted grid;\ncontrol arm a uniform map prior", fontsize=4.9, ha="center", va="top")
    box(109, 6, 32, 8, C_POL, "critic v(s_t)", fs=5.6)
    arrow(104.2, 22, 109, 29); arrow(125, 36.2, 125, 42)
    ax.text(125, 3.2, "trained in imagination (15 steps); no gradient\ninto the belief head or the world model", fontsize=4.6, ha="center", va="top")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    (out.with_suffix(".sources.json")).write_text(json.dumps({"chase": a.chase, "t": t, "role": "seeker", "ckpt": a.ckpt}, indent=1))
    print(out)


def _sequence_outputs(ckpt: str, rec: dict, role: int, ts: list[int], imag_from: int, imag_steps: list[int]) -> dict:
    """Posterior reconstructions and beliefs at steps ``ts`` and open-loop (prior) predictions ``imag_steps`` steps
    after ``imag_from`` under the recorded ego actions, from one checkpoint built from its provenance (CPU)."""
    import torch

    from dreamer.camgame_provenance import load_agent, resolve
    from hideseek.camgame import constants as C
    from hideseek.camgame.grid import map_image, walkable_mask

    ag = load_agent(resolve(ROOT / ckpt), device="cpu")
    wm = ag._wm
    lay = str(np.asarray(rec["layout"]).item())
    T1 = len(rec["tag"])
    a = rec["action"][:, role].astype(np.int64)
    onehot = np.zeros((1, T1, C.NUM_ACTIONS), np.float32)
    ok = a >= 0
    ok[0] = False
    onehot[0, ok, a[ok]] = 1.0
    batch = {"image": rec["image"][None, :, role], "map": np.broadcast_to(map_image(lay), (1, T1) + map_image(lay).shape),
             "pose": rec["obs_pose"][None, :, role], "clock": rec["clock"][None], "action": onehot,
             "is_first": np.eye(1, T1, dtype=np.float32), "is_terminal": np.zeros((1, T1), np.float32)}
    mask = torch.as_tensor(walkable_mask(lay).astype(np.float32))[None]
    torch.manual_seed(0)
    out = {"post": {}, "imag": {}, "layout": lay}
    with torch.no_grad():
        data = wm.preprocess(batch)
        post, _ = wm.dynamics.observe(wm.encoder(data), data["action"], data["is_first"])
        feat = wm.dynamics.get_feat(post)
        for t in ts:
            f = feat[:, t]
            out["post"][t] = {"belief": torch.softmax(wm.belief_logits(f, mask), -1)[0].numpy(),
                              "recon": np.clip(wm.heads["decoder"](f[:, None])["image"].mode()[0, 0].numpy(), 0, 1),
                              "reward": float(wm.heads["reward"](f).mode()[0, 0])}
        s = {k: v[:, imag_from] for k, v in post.items()}
        for h in range(1, max(imag_steps) + 1):
            s = wm.dynamics.img_step(s, data["action"][:, imag_from + h])
            if h in imag_steps:
                f = wm.dynamics.get_feat(s)
                out["imag"][h] = {"belief": torch.softmax(wm.belief_logits(f, mask), -1)[0].numpy(),
                                  "recon": np.clip(wm.heads["decoder"](f[:, None])["image"].mode()[0, 0].numpy(), 0, 1)}
    return out


def dreamer_arch(a: argparse.Namespace) -> None:
    """Dreamer-style architecture figure: (a) world-model learning unrolled over real steps, with the opponent belief
    head; (b) actor-critic learning in imagination with the belief / uniform grid; (c) the matched training protocol.
    Thumbnails are real: a held-out round's frames, the model's reconstructions, filtered and imagined beliefs."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "font.family": "sans-serif"})
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

    from hideseek.camgame import constants as C
    from hideseek.camgame.grid import map_image, to_image, walkable_mask

    rec = {k: v for k, v in np.load(ROOT / a.chase).items()}
    role = C.SEEKER
    t0 = a.t
    ts = [t0 - 2, t0 + 5, t0 + 15]
    imag_steps = [4, 8, 12]
    o = _sequence_outputs(a.ckpt, rec, role, ts, ts[-1], imag_steps)
    lay = o["layout"]
    plan = map_image(lay)[..., 0]

    COL = {"enc": "#4C8BF5", "h": "#F5A524", "z": "#34A853", "dec": "#A142F4", "bel": "#E8336D", "rew": "#00A6A6",
           "act": "#EA4335", "crit": "#7E57C2", "grid": "#FF7A00", "wm": "#E8F0FE", "ac": "#FDECEA", "bg2": "#F3E8FD"}

    fig = plt.figure(figsize=(7.2, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    def box(x, y, w, h, fc, ec=None, lw=0.8, r=0.8, alpha=1.0, z=1, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.1,rounding_size={r}", fc=fc, ec=ec or fc,
                                    lw=lw, alpha=alpha, zorder=z, ls=ls))

    def arrow(x0, y0, x1, y1, c="#444444", lw=0.9, ls="-", z=3):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls,
                                                                       shrinkA=0, shrinkB=0, mutation_scale=6), zorder=z)

    def text(x, y, s, size=7, c="#222222", **kw):
        ax.text(x, y, s, fontsize=size, color=c, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), zorder=6, **kw)

    def thumb(img, x, y, w, h, ec="#333333", cmap=None, lw=0.8, **kw):
        ax.imshow(img, extent=(x, x + w, y, y + h), cmap=cmap, zorder=4, interpolation="nearest", **kw)
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=ec, lw=lw, zorder=5))

    def belief_img(p, x, y, w, h, ec):
        img = to_image(p[None])[0]
        walk = to_image(walkable_mask(lay).astype(float)[None])[0]  # walkable cells white, walls and outside grey
        ax.imshow(np.where(walk > 0, 1.0, 0.72), extent=(x, x + w, y, y + h), cmap="gray", vmin=0, vmax=1, origin="lower", zorder=4)
        ax.imshow(np.ma.masked_less(img, img.max() * 0.02), extent=(x, x + w, y, y + h), cmap="magma_r", origin="lower",
                  zorder=4.5, vmin=0, vmax=img.max())
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=ec, lw=1.1, zorder=5))

    def zgrid(x, y, s, c):
        rng = np.random.default_rng(int(x * 10))
        n = 4
        for i in range(n):
            for j in range(n):
                on = rng.random() < 0.3
                ax.add_patch(Rectangle((x + i * s / n, y + j * s / n), s / n, s / n, fc=c if on else "white", ec=c, lw=0.4, zorder=4))

    # ---------------- panel (a): world-model learning
    box(1, 23.5, 57, 39.5, COL["wm"], ec="#B6CCF7", lw=0.8, r=1.2, z=0)
    text(2.2, 61.5, "(a) World-model learning (replayed rounds)", 8.5, ha="left", weight="bold")
    xs = [10, 28, 46]
    labels = ["t: opponent visible", "t + 5: lost 1 s ago", "t + 15: lost 3 s ago"]
    for k, (x, t) in enumerate(zip(xs, ts)):
        thumb(rec["image"][t, role], x - 6.5, 25, 7, 7.4)
        thumb(plan, x + 0.8, 25, 4.6, 4.9, cmap="gray_r", ec="#777777", lw=0.5)
        text(x - 3, 33.3, labels[k], 6.2, c="#333333")
        text(x + 3.1, 30.8, "plan", 5.2, c="#666666")
        ax.add_patch(Polygon([[x - 4.5, 34.6], [x + 4.5, 34.6], [x + 2.5, 37.6], [x - 2.5, 37.6]], closed=True, fc=COL["enc"],
                             ec=COL["enc"], zorder=3))
        text(x, 36.1, "enc", 6.3, c="white", weight="bold")
        zgrid(x - 1.6, 38.6, 3.2, COL["z"])
        text(x + 3.0, 40.2, f"$z_{k + 1}$", 7.5, c=COL["z"])
        box(x - 2.6, 43.2, 5.2, 3.2, COL["h"], r=0.6, z=3)
        text(x, 44.8, f"$h_{k + 1}$", 7.5, c="white", weight="bold")
        arrow(x, 37.7, x, 38.5, COL["enc"])
        arrow(x, 41.9, x, 43.1, COL["z"])
        if k:
            arrow(xs[k - 1] + 2.7, 44.8, x - 2.7, 44.8, COL["h"], lw=1.3)
            text((xs[k - 1] + x) / 2, 46.3, "$a_{t-1}$", 6.2, c="#555555")
        thumb(o["post"][t]["recon"], x - 6.8, 48.5, 6.2, 6.6, ec=COL["dec"], lw=1.1)
        text(x - 3.7, 55.9, r"$\hat x$", 7, c=COL["dec"])
        belief_img(o["post"][t]["belief"], x + 0.6, 48.5, 6.2, 6.6, COL["bel"])
        hx, hy = rec["pose"][t, 1 - role, :2]
        ax.plot(x + 0.6 + 6.2 * (hx + C.CANVAS_HALF) / (2 * C.CANVAS_HALF), 48.5 + 6.6 * (hy + C.CANVAS_HALF) / (2 * C.CANVAS_HALF),
                "o", ms=4.2, mfc="none", mec="#00B8D9", mew=1.1, zorder=6)
        text(x + 3.7, 55.9, r"belief $b$", 6.5, c=COL["bel"])
        arrow(x - 1.5, 46.5, x - 3.6, 48.4, COL["dec"], lw=0.8)
        arrow(x + 1.5, 46.5, x + 3.6, 48.4, COL["bel"], lw=0.8)
        box(x - 2.4, 57.2, 4.8, 2.1, "white", ec=COL["rew"], lw=0.8, r=0.5, z=3)
        text(x, 58.25, r"$\hat r,\ \hat c$", 6.5, c=COL["rew"])
    text(2.2, 24.2, r"enc: CNN over camera image + floor plan, MLP over own pose and clock;  $a_{t-1}$: previous own action", 5.2,
         c="#555555", ha="left")
    text(57.2, 59.9, "belief: cross-entropy vs the true cell (privileged)", 4.8, c=COL["bel"], ha="right")

    # ---------------- panel (b): actor-critic learning in imagination
    box(60, 23.5, 39, 39.5, COL["ac"], ec="#F4B7B2", lw=0.8, r=1.2, z=0)
    text(61.2, 61.5, "(b) Actor-critic learning in imagination", 8.5, ha="left", weight="bold")
    ixs = [69.5, 81, 92.5]
    for k, (x, h) in enumerate(zip(ixs, imag_steps)):
        zgrid(x - 1.6, 38.6, 3.2, COL["z"])
        text(x + 3.0, 40.2, r"$\hat z$", 7.5, c=COL["z"])
        box(x - 2.6, 43.2, 5.2, 3.2, COL["h"], r=0.6, z=3, alpha=0.85)
        text(x, 44.8, r"$\hat h$", 7.5, c="white", weight="bold")
        arrow(x, 41.9, x, 43.1, COL["z"])
        if k:
            arrow(ixs[k - 1] + 2.7, 44.8, x - 2.7, 44.8, COL["h"], lw=1.3)
        else:
            arrow(56.5, 44.8, x - 2.7, 44.8, COL["h"], lw=1.3, ls="--")
            text(60.7, 40.2, "start:\nposterior of\na replay step", 4.8, c="#555555", ha="left")
        belief_img(o["imag"][h]["belief"], x - 3.1, 48.5, 6.2, 6.6, COL["bel"])
        hx, hy = rec["pose"][ts[-1] + h, 1 - role, :2]
        ax.plot(x - 3.1 + 6.2 * (hx + C.CANVAS_HALF) / (2 * C.CANVAS_HALF), 48.5 + 6.6 * (hy + C.CANVAS_HALF) / (2 * C.CANVAS_HALF),
                "o", ms=4.2, mfc="none", mec="#00B8D9", mew=1.1, zorder=6)
        text(x, 55.9, rf"imagined $\hat b$, +{h * 0.2:.1f} s", 5.6, c=COL["bel"])
        arrow(x, 46.5, x, 48.4, COL["bel"], lw=0.8)
        box(x - 4.4, 57.2, 8.8, 2.1, "white", ec=COL["rew"], lw=0.8, r=0.5, z=3)
        text(x, 58.25, r"$\hat r$ [+ $b^{cov}$], $\hat v$", 5.8, c=COL["rew"])
        box(x - 2.6, 32.4, 5.2, 3.0, COL["act"], r=0.6, z=3)
        text(x, 33.9, r"$\pi$", 8, c="white", weight="bold")
        arrow(x + 2.0, 43.1, x + 1.0, 35.5, "#999999", lw=0.6)
        arrow(x + 2.6, 33.9, x + 5.4, 43.6, COL["act"], lw=0.9)
        text(x + 5.7, 38.2, r"$\hat a$", 7, c=COL["act"])
    box(61, 25.3, 37, 5.6, "white", ec=COL["grid"], lw=0.9, r=0.6, z=2)
    text(79.5, 29.6, r"actor input: $[\,s_t,\ \mathrm{GridEncoder}(g_t)\,]$", 6.5, c="#222222")
    text(79.5, 27.9, r"$g_t$ = predicted belief (belief actor) | uniform walkable grid (control)", 5.6, c=COL["grid"])
    text(79.5, 26.3, "returns cut at the round's end from the public clock; critic reads $s_t$ only", 5.2, c="#555555")

    # ---------------- panel (c): matched protocol
    box(1, 1, 98, 21, "#FFF8E1", ec="#F6D58E", lw=0.8, r=1.2, z=0)
    text(2.2, 20.4, "(c) Matched pair per role and training seed: one shared world model, updated during training", 8.5,
         ha="left", weight="bold")
    box(33, 7.5, 34, 9.0, COL["wm"], ec=COL["enc"], lw=1.2, r=0.9, z=2)
    text(50, 14.4, "shared world model", 7.5, weight="bold", c=COL["enc"])
    text(50, 12.1, r"encoder, RSSM $(h, z)$, decoders, reward, continuation,", 5.4)
    text(50, 10.4, "belief head (cross-entropy vs true cell)", 5.6, c=COL["bel"])
    text(50, 8.6, "initialised from the role's tracker (900 scripted rounds)", 5.2, c="#555555")
    for x, name, sub, c in ((12, "belief actor", "reads predicted belief", COL["bel"]), (86, "uniform-grid actor", "reads uniform grid", COL["grid"])):
        box(x - 9, 9.5, 18, 5.2, "white", ec=c, lw=1.3, r=0.7, z=2)
        text(x, 13.2, name, 7, weight="bold", c=c)
        text(x, 11.1, sub, 5.6, c="#444444")
    arrow(21.3, 12.1, 32.8, 12.1, "#666666")
    arrow(76.7, 12.1, 67.2, 12.1, "#666666")
    text(27.0, 14.3, "its rounds: 1/4 of\nworld-model batches", 5.0, c="#555555")
    text(72.0, 14.3, "its rounds: 1/4 of\nworld-model batches", 5.0, c="#555555")
    box(40.5, 2.0, 19, 3.6, "white", ec="#999999", lw=0.7, r=0.5, z=2)
    text(50, 3.8, "fixed store: 200 scripted rounds (1/2)", 5.6)
    arrow(50, 5.7, 50, 7.4, "#666666")
    text(14, 5.0, "same initial weights, same seeds,\nsame budget; fixed scripted opponent", 5.2, c="#555555")
    text(84, 5.0, "evaluation: tags (primary); the same final\nworld model for tracking and gameplay", 5.2, c="#555555")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=220)
    (out.with_suffix(".sources.json")).write_text(json.dumps({"chase": a.chase, "t": t0, "steps": ts, "imag_steps": imag_steps,
                                                              "ckpt": a.ckpt, "layout": lay}, indent=1))
    print(out)


def tracking(a: argparse.Namespace) -> None:
    """Tracking results of the current-game trackers from runs/camgame/diagnosis/current/tracker_F_<role>__v6_<split>.json:
    a LaTeX table (error, log score, 90%-region hit by history type; belief vs camera-only, privileged last sighting and
    uniform) and a figure of error vs time since the opponent was last seen."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "font.family": "serif"})
    import matplotlib.pyplot as plt

    D = ROOT / "runs/camgame/diagnosis/current"
    data = {(r, sp): json.loads((D / f"tracker_F_{r}__v6_{sp}.json").read_text())["localization"]
            for r in ("seeker", "hider") for sp in ("heldout", "heldout_unseen")}
    meth = [("model", "Belief"), ("camera", "Camera-only"), ("last_seen", "Privileged$^\\dagger$"), ("uniform", "Uniform")]
    rows = [("visible", "Visible"), ("never_seen", "Never seen"), ("seen_then_lost", "Seen, then lost")]
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r" & History & " + " & ".join(m[1] for m in meth) + r" \\", r"\midrule"]
    for r in ("seeker", "hider"):
        for sp, sname in (("heldout", "training maps"), ("heldout_unseen", "unseen maps")):
            L = data[(r, sp)]
            for i, (b, bname) in enumerate(rows):
                cells = []
                for m, _ in meth:
                    v = L[m][b]
                    cells.append(f"{v['err_mean_m']['mean']:.2f} / {v['nll']['mean']:.2f}")
                lead = f"{r.capitalize()}, {sname}" if i == 0 else ""
                lines.append(f"{lead} & {bname} & " + " & ".join(cells) + r" \\")
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab_localization.tex").write_text("\n".join(lines) + "\n")
    bins = ["1-5", "6-15", "16-30", "31-60", "61+"]
    xt = ["0.2-1", "1.2-3", "3.2-6", "6.2-12", ">12"]
    cols = {"model": "#E8336D", "camera": "#4C8BF5", "last_seen": "#7E7E7E", "uniform": "#BBBBBB"}
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.75), sharey=True)
    for axx, r in zip(axs, ("seeker", "hider")):
        for m, name in meth:
            for sp, ls in (("heldout", "-"), ("heldout_unseen", ":")):
                L = data[(r, sp)][m]
                y = [L[b]["err_mean_m"]["mean"] for b in bins]
                axx.plot(range(len(bins)), y, ls, color=cols[m], marker="o" if sp == "heldout" else None, ms=2.5, lw=1.1,
                         label={"model": "Belief", "camera": "Camera-only", "last_seen": "Last sighting (privileged)",
                                "uniform": "Uniform"}[m] if sp == "heldout" else None)
        axx.set_xticks(range(len(bins)), xt, fontsize=5.5)
        axx.set_title(f"{r.capitalize()} (locating the {'Hider' if r == 'seeker' else 'Seeker'})", fontsize=6.5)
        axx.set_xlabel("time since last seen (s)", fontsize=6)
        axx.grid(alpha=0.3, lw=0.4)
    axs[0].set_ylabel("error of expected position (m)", fontsize=6)
    axs[0].legend(fontsize=5, frameon=False, loc="lower right")
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "fig_localization.pdf")
    fig.savefig(out / "fig_localization.png", dpi=220)
    (out / "tab_localization.sources.json").write_text(json.dumps({"files": [f"runs/camgame/diagnosis/current/tracker_F_{r}__v6_{sp}.json"
                                                                            for r in ("seeker", "hider") for sp in ("heldout", "heldout_unseen")]}, indent=1))
    print(out / "tab_localization.tex", out / "fig_localization.pdf")


def tab_2x2(a: argparse.Namespace) -> None:
    """LaTeX table of the 2x2 comparison (scripts/camgame/analyze_2x2.py outputs): tags per round per cell and the
    paired contrasts with 95% hierarchical-bootstrap intervals, training and held-out maps, greedy actions."""
    rows = [("ours/belief", "Supervised latent, belief actor (ours)"), ("ours/prior", "Supervised latent, uniform grid"),
            ("vanilla/belief", "Baseline latent, probe-belief actor"), ("vanilla/prior", "Baseline latent, uniform grid (Dreamer baseline)")]
    cons = [("belief_vs_uniform/ours", "Difference: belief minus uniform grid, supervised latent"), ("belief_vs_uniform/vanilla", "Difference: belief minus uniform grid, baseline latent"),
            ("supervision/belief_actor", "Difference: supervised minus baseline latent, belief actor"), ("supervision/uniform_actor", "Difference: supervised minus baseline latent, uniform grid"),
            ("full_method_vs_vanilla_dreamer", "Difference: ours minus Dreamer baseline"), ("interaction", "Interaction")]
    mark = {"beneficial": "$^{+}$", "harmful": "$^{-}$"}
    roles = ("seeker", "hider") if a.hider else ("seeker",)
    head = " & \\multicolumn{2}{c}{Seeker: tags made $\\uparrow$}" + (" & \\multicolumn{2}{c}{Hider: tags conceded $\\downarrow$}" if a.hider else "")
    out = ["\\begin{tabular}{l" + "cc" * len(roles) + "}", "\\toprule", head + " \\\\",
           " & train maps & held-out maps" * 1 + (" & train maps & held-out maps" if a.hider else "") + " \\\\", "\\midrule"]
    data = {r: json.loads(pathlib.Path(p).read_text())["results"] for r, p in (("seeker", a.seeker), ("hider", a.hider)) if p}
    def cell(d, ci, sign=""):
        return f"{sign}{d:.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]" if sign else f"{d:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"
    for key, label in rows:
        vals = [cell(data[r][f"{m}/agent"]["cells"][key]["tags"]["mean"], data[r][f"{m}/agent"]["cells"][key]["tags"]["ci95"])
                for r in roles for m in ("train", "heldout")]
        out.append(f"{label} & " + " & ".join(vals) + " \\\\")
    if a.scripted:  # scripted medium vs scripted medium on the same test starts: the reference for both roles
        ref = {m: json.loads((pathlib.Path(a.scripted) / f"scripted_medium__scripted_medium__{m}.json").read_text())["summary"]["tags_per_round"]
               for m in ("train", "heldout")}
        vals = [cell(ref[m]["mean"], ref[m]["ci95"]) for r in roles for m in ("train", "heldout")]
        out.append("\\textit{Scripted vs scripted (reference)} & " + " & ".join(vals) + " \\\\")
    out.append("\\midrule")
    for key, label in cons:
        vals = []
        for r in roles:
            for m in ("train", "heldout"):
                c = data[r][f"{m}/agent"]["contrasts"][key]
                vals.append(f"{c['difference']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]" + mark.get(c.get("verdict", ""), ""))
        out.append(f"{label} & " + " & ".join(vals) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    pathlib.Path(a.out).write_text("\n".join(out) + "\n")
    print(f"wrote {a.out}")


def tab_r1(a: argparse.Namespace) -> None:
    """LaTeX table of the redesign comparison (ours vs vanilla Dreamer; analyze_2x2.py outputs) at 60 and 120 cycles,
    greedy actions, with the scripted reference on the same test starts. A missing input is shown as pending."""
    mark = {"beneficial": "$^{+}$", "harmful": "$^{-}$"}
    def load(p):
        return json.loads(pathlib.Path(p).read_text())["results"] if p and pathlib.Path(p).exists() else None
    data = {(r, t): load(getattr(a, f"{r}{t}")) for r in ("seeker", "hider") for t in (60, 120)}
    out = ["\\begin{tabular}{llcccc}", "\\toprule",
           " & & \\multicolumn{2}{c}{Seeker: tags made $\\uparrow$} & \\multicolumn{2}{c}{Hider: tags conceded $\\downarrow$} \\\\",
           "Cycles & & train maps & held-out maps & train maps & held-out maps \\\\", "\\midrule"]
    for t in (60, 120):
        for i, (key, label) in enumerate((("ours/belief", "Ours"), ("vanilla/prior", "Dreamer baseline"), ("diff", "Difference: ours minus baseline"))):
            vals = []
            for r in ("seeker", "hider"):
                for m in ("train", "heldout"):
                    d = data[(r, t)]
                    if d is None:
                        vals.append("pending")
                    elif key == "diff":
                        c = d[f"{m}/agent"]["contrasts"]["full_method_vs_vanilla_dreamer"]
                        vals.append(f"{c['difference']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]" + mark.get(c.get("verdict", ""), ""))
                    else:
                        x = d[f"{m}/agent"]["cells"][key]["tags"]
                        vals.append(f"{x['mean']:.2f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]")
            out.append(f"{t if i == 0 else ''} & {label} & " + " & ".join(vals) + " \\\\")
        out.append("\\midrule")
    ref = {m: json.loads((pathlib.Path(a.scripted) / f"scripted_medium__scripted_medium__{m}.json").read_text())["summary"]["tags_per_round"]
           for m in ("train", "heldout")}
    vals = [f"{ref[m]['mean']:.2f} [{ref[m]['ci95'][0]:.2f}, {ref[m]['ci95'][1]:.2f}]" for _ in (0, 1) for m in ("train", "heldout")]
    out += [" & \\textit{Scripted vs scripted (reference)} & " + " & ".join(vals) + " \\\\", "\\bottomrule", "\\end{tabular}"]
    pathlib.Path(a.out).write_text("\n".join(out) + "\n")
    print(f"wrote {a.out}")


def curves_r1(a: argparse.Namespace) -> None:
    """Redesign learning curves on the training maps. Thin line and band: development evaluation every 10 cycles (40
    rounds, greedy), mean and range over the 3 training seeds, drawn only where all 3 seeds have it. Large markers with
    95% intervals: the test evaluation (200 starts, greedy) at 60 and 120 cycles from analyze_2x2.py. Dashed: scripted
    players on the same test starts. Palette slot 1 blue (ours), slot 2 orange (vanilla), distinct markers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    E = pathlib.Path("runs/camgame/eval")
    ref = json.loads((E / "scripted_ref_r1/scripted_medium__scripted_medium__train.json").read_text())["summary"]["tags_per_round"]["mean"]
    fams = (("GR", "belief", "ours/belief", "Ours (opponent-supervised world model)", "#257de0", "o", -2.5),
            ("VR", "prior", "vanilla/prior", "Vanilla Dreamer", "#f47230", "s", 2.5))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    for ax, role, title in zip(axes, ("seeker", "hider"), ("Seeker: tags made per round (higher is better)",
                                                          "Hider: tags conceded per round (lower is better)")):
        top = ref
        for fam, arm, cell, label, col, mk, dx in fams:
            xs, mu, lo, hi = [], [], [], []
            for c in range(10, 130, 10):
                v = [json.loads(f.read_text())["summary"]["tags_per_round"]["mean"] for seed in (0, 1, 2)
                     if (f := E / f"curves_{fam}/{role}_s{seed}_{arm}_c{c}_greedy.json").exists()]
                if len(v) == 3:
                    xs.append(c); mu.append(np.mean(v)); lo.append(min(v)); hi.append(max(v))
            if xs:
                ax.fill_between(xs, lo, hi, color=col, alpha=0.10, linewidth=0)
                ax.plot(xs, mu, color=col, linewidth=1.2, alpha=0.7)
                top = max(top, max(hi))
            for c in (60, 120):
                f = E / f"analysis_r1_{role}_c{c}.json"
                if not f.exists():
                    continue
                t = json.loads(f.read_text())["results"]["train/agent"]["cells"][cell]["tags"]
                ax.errorbar(c + dx, t["mean"], yerr=[[t["mean"] - t["ci95"][0]], [t["ci95"][1] - t["mean"]]], color=col,
                            marker=mk, markersize=8, markeredgecolor="white", markeredgewidth=1.2, capsize=3, linewidth=1.6)
                ax.annotate(f"{t['mean']:.2f}", (c + dx, t["mean"]), xytext=(-8 if dx < 0 else 8, 0), textcoords="offset points",
                            ha="right" if dx < 0 else "left", va="center", fontsize=8, color="#333333")
                top = max(top, t["ci95"][1])
        ax.axhline(ref, color="#777777", linestyle="--", linewidth=1.1)
        ax.annotate(f"scripted players {ref:.2f}", (8, ref), xytext=(0, 4), textcoords="offset points", fontsize=8, color="#555555")
        ax.set_xlim(5, 130); ax.set_ylim(0, top * 1.12)
        ax.set_xticks([10, 30, 60, 90, 120]); ax.set_xlabel("training cycles (8 rounds each)")
        ax.set_title(title, fontsize=10, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#eeeeee"); ax.tick_params(labelsize=8.5)
    handles = [Line2D([], [], color=f[4], marker=f[5], markersize=7, markeredgecolor="white", linewidth=1.6, label=f[3]) for f in fams]
    handles += [Line2D([], [], color="#999999", linewidth=1.2, label="thin line: development check every 10 cycles (40 rounds), band = seed range"),
                Line2D([], [], color="#999999", marker="o", linestyle="none", markersize=7, label="large marker: test, 200 rounds, 95% interval"),
                Line2D([], [], color="#777777", linestyle="--", linewidth=1.1, label="scripted players (same test rounds)")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8, frameon=False)
    out = pathlib.Path(a.out)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=160, bbox_inches="tight")
    print(f"wrote {out} and {out.with_suffix('.png')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("localization")
    p.add_argument("--seeker", required=True)
    p.add_argument("--hider", required=True)
    p.add_argument("--out", default="CMSC848X_Final_Project/figures")
    f = sub.add_parser("filmstrip")
    f.add_argument("--chase", required=True)
    f.add_argument("--role", default="seeker")
    f.add_argument("--layout", default="H")
    f.add_argument("--belief-ckpt", default="")
    f.add_argument("--configs", nargs="+", default=["camgame"])
    f.add_argument("--frames", nargs="+", required=True)
    f.add_argument("--out", default="CMSC848X_Final_Project/figures/fig_filmstrip.pdf")
    t2 = sub.add_parser("tab_2x2")
    t2.add_argument("--seeker", required=True)
    t2.add_argument("--hider", default="", help="omit for a Seeker-only table")
    t2.add_argument("--scripted", default="", help="dir with scripted_medium__scripted_medium__{train,heldout}.json (reference row)")
    t2.add_argument("--out", required=True)
    t2.set_defaults(fn=tab_2x2)
    cr1 = sub.add_parser("curves_r1")
    cr1.add_argument("--out", default="CMSC848X_Final_Project/figures/fig_curves_r1.pdf")
    tr1 = sub.add_parser("tab_r1")
    for r in ("seeker", "hider"):
        for t in (60, 120):
            tr1.add_argument(f"--{r}{t}", default="")
    tr1.add_argument("--scripted", required=True)
    tr1.add_argument("--out", required=True)
    mr = sub.add_parser("maps_redesign")
    mr.add_argument("--out", default="CMSC848X_Final_Project/figures/fig_maps_redesign.pdf")
    mr.set_defaults(fn=maps_redesign)
    mp_ = sub.add_parser("maps")
    mp_.add_argument("--out", default="CMSC848X_Final_Project/figures/fig_maps.pdf")
    tr = sub.add_parser("tracking")
    tr.add_argument("--out-dir", default="CMSC848X_Final_Project/figures")
    da = sub.add_parser("dreamer_arch")
    da.add_argument("--chase", default="runs/camgame/chases/v6/heldout/round_50002.npz")
    da.add_argument("--t", type=int, default=89)
    da.add_argument("--ckpt", default="runs/camgame/tracker_F/seeker_s0/ckpt_12000.pt")
    da.add_argument("--out", default="CMSC848X_Final_Project/figures/fig_dreamer_arch.pdf")
    ar = sub.add_parser("architecture")
    ar.add_argument("--chase", default="runs/camgame/chases/v4/heldout/round_50000.npz")
    ar.add_argument("--t", type=int, default=102)
    ar.add_argument("--ckpt", default="runs/camgame/tracker_G/seeker_s0/latest.pt")
    ar.add_argument("--out", default="CMSC848X_Final_Project/figures/fig_architecture.pdf")
    a = ap.parse_args()
    {"localization": localization, "filmstrip": filmstrip, "maps": maps, "maps_redesign": maps_redesign, "architecture": architecture,
     "dreamer_arch": dreamer_arch, "tracking": tracking, "tab_2x2": tab_2x2, "tab_r1": tab_r1, "curves_r1": curves_r1}[a.cmd](a)


if __name__ == "__main__":
    main()
