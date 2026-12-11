"""Figures of the final paper (camera tag: 150 s rounds, 8 s freeze, open maps). Every figure reads recorded data,
checkpoints or analysis JSONs only, and writes a ``.sources.json`` next to itself naming what it read.

    python scripts/camgame/paper_figures_r1.py arenas        # Fig. 1: final arenas + a first-person view
    python scripts/camgame/paper_figures_r1.py wm_curves     # world-model tracking vs pretraining updates
    python scripts/camgame/paper_figures_r1.py belief_seq    # one belief sequence from a real checkpoint and round
    python scripts/camgame/paper_figures_r1.py policy_curves # policy learning curves through 120 cycles

Palette (validated, dataviz reference slots): ours #257de0 (blue, circles), Dreamer baseline #f47230 (orange,
squares); the orange is below 3:1 on white, so every series is also labelled and marked by shape.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FIG = ROOT / "CMSC848X_Final_Project/figures"
OURS, BASE, GREY = "#257de0", "#f47230", "#777777"
FLOOR, WALL, SEEKER_C, HIDER_C = "#f3f1ea", "#5f5b54", "#d1342b", "#1f5af2"


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "font.family": "serif",
                                "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
    import matplotlib.pyplot as plt

    return plt


def _draw_map(ax, name: str, title: str | None = None) -> None:
    import matplotlib.patches as patches

    from hideseek.camgame import mapgen
    from hideseek.camgame.layouts import get_layout

    lay = get_layout(name)
    ax.add_patch(patches.Rectangle((-12, -12), 24, 24, color=WALL, lw=0))
    h = lay.half
    ax.add_patch(patches.Rectangle((-h, -h), 2 * h, 2 * h, color=FLOOR, lw=0))
    for (x0, y0, x1, y1), c in zip(lay.interior, lay.interior_colors):
        col = WALL if tuple(c) == mapgen.FILL_RGB else tuple(v * 0.8 for v in c)
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, color=col, lw=0))
    ax.set_xlim(-12, 12); ax.set_ylim(-12, 12); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, pad=2)


def _save(fig, name: str, sources: dict) -> None:
    out = FIG / f"{name}.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)
    out.with_suffix(".sources.json").write_text(json.dumps(sources, indent=1))
    print(out)


def arenas(a: argparse.Namespace) -> None:
    """(a) the Seeker's 64x64 camera image at one recorded step, (b) that step on its map with the camera wedge,
    (c-e) three more training arenas, all on the same 24 m canvas. The step: the first one of development round
    ``--round`` after the first 10 s at which the Seeker sees the Hider from 3-6 m while not frozen. The three extra arenas:
    the training maps at the minimum, median and maximum mean sightline (configs/camgame_maps.json)."""
    import matplotlib.patches as patches
    import numpy as np

    from hideseek.camgame import belief_eval as BE
    from hideseek.camgame import constants as C

    plt = _mpl()
    f = ROOT / f"runs/camgame/chases/r1/heldout/round_{a.round}.npz"
    rec = BE.load_round(f)
    lay = str(rec["layout"])
    T = len(rec["tag"])
    t = next(t for t in range(50, T) if rec["in_view"][t, 0] and 3.0 <= rec["dist"][t] <= 6.0 and rec["freeze"][t] == 0)
    maps = json.loads((ROOT / "configs/camgame_maps.json").read_text())
    sl = sorted((maps["metrics"][n]["mean_sightline_m"], n) for n in maps["train"] if n != lay)
    picks = [sl[0], sl[len(sl) // 2], sl[-1]]
    fig = plt.figure(figsize=(7.1, 1.72))
    gs = fig.add_gridspec(1, 5, wspace=0.08, left=0.0, right=1.0, top=0.86, bottom=0.0)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(rec["image"][t, 0], interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(a) Seeker camera\n64×64 pixels", pad=2)
    ax = fig.add_subplot(gs[0, 1])
    from hideseek.camgame.maps import display_name

    _draw_map(ax, lay, f"(b) {display_name(lay)}\nthe moment in (a)")
    x, y, th = rec["pose"][t, 0]
    ax.add_patch(patches.Wedge((x, y), 7.0, np.degrees(th) - C.HFOV_DEG[0] / 2, np.degrees(th) + C.HFOV_DEG[0] / 2,
                               color=SEEKER_C, alpha=0.18, lw=0))
    ax.add_patch(patches.Circle((x, y), 0.55, color=SEEKER_C))
    hx, hy, _ = rec["pose"][t, 1]
    ax.add_patch(patches.Circle((hx, hy), 0.55, color=HIDER_C))
    ax.plot([-11, -6], [-11.3, -11.3], color="black", lw=1.2)
    ax.text(-8.5, -10.8, "5 m", ha="center", fontsize=6)
    for k, (s, n) in enumerate(picks):
        ax = fig.add_subplot(gs[0, 2 + k])
        _draw_map(ax, n, f"({'cde'[k]}) {display_name(n)}\nmean sightline {s:.1f} m")
    _save(fig, "fig_arenas", {"round": str(f.relative_to(ROOT)), "step": int(t), "layout": lay,
                              "arenas": [n for _, n in picks], "display_names": {n: display_name(n) for n in [lay] + [n for _, n in picks]}, "rule": "min / median / max mean sightline of the other training maps"})


def wm_curves(a: argparse.Namespace) -> None:
    """Tracking on the same 50 development rounds (runs/camgame/chases/r1/heldout, scripted players), filtered with each
    role's own observations, through both training phases on one axis of world-model updates: pretraining (6k, 12k,
    18k; one world model per role and family) and policy training, during which each seed's world model keeps
    training (188 updates per cycle after the first, so cycle c is at 18,000 + (c - 1) x 188; cycles 30, 60, 120).
    Same script, rounds and inference settings at every point (scripts/camgame/diagnose_world_model.py). Rows: error of
    the belief's expected position while the opponent is visible; the same after losing sight; how often the 90%
    highest-probability region contains the opponent after losing sight. Policy-training points: mean of the 3 seeds,
    band = range; the line joins them to the shared pretrained model."""
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt = _mpl()
    D1 = ROOT / "runs/camgame/diagnosis/stage_r1"
    D2 = ROOT / "runs/camgame/diagnosis/stage_r1_phase2"
    ups, cycles, PRE = (6000, 12000, 18000), (30, 60, 120), 18000
    upc = 188
    at = {c: PRE + (c - 1) * upc for c in cycles}
    rows = (("visible", "err_mean_m", 1.0, "error while visible (m)"),
            ("seen_then_lost", "err_mean_m", 1.0, "error after losing sight (m)"),
            ("seen_then_lost", "hdr90_hit", 100.0, "90% region contains\nthe opponent (%)"))
    fams = (("GR", OURS, "o", "ours"), ("VR", BASE, "s", "Dreamer baseline"))
    get = lambda pth, hist, key: json.loads(pth.read_text())["localization"]["model"][hist][key]["mean"]

    fig, axes = plt.subplots(3, 2, figsize=(7.1, 5.6), sharex=True, sharey="row", constrained_layout=True)
    srcs, table = [], {}
    for ci, role in enumerate(("seeker", "hider")):
        for ri, (hist, key, sc, ylab) in enumerate(rows):
            ax = axes[ri, ci]
            ax.axvspan(0, PRE, color="#f1f3f5", lw=0, zorder=0)
            ax.axvspan(PRE, 43000, color="#fff4e0", lw=0, zorder=0)
            for fam, col, mk, lab in fams:
                xs, mu, lo, hi = [], [], [], []
                for u in ups:
                    pth = D1 / f"{fam}_{role}_ckpt_{u}.json"
                    srcs.append(str(pth.relative_to(ROOT)))
                    v = get(pth, hist, key) * sc
                    xs.append(u); mu.append(v); lo.append(v); hi.append(v)
                for c in cycles:
                    vals = []
                    for seed in (0, 1, 2):
                        pth = D2 / f"{fam}_{role}_s{seed}_c{c}.json"
                        if pth.exists():
                            srcs.append(str(pth.relative_to(ROOT)))
                            vals.append(get(pth, hist, key) * sc)
                    if len(vals) == 3:
                        xs.append(at[c]); mu.append(float(np.mean(vals))); lo.append(min(vals)); hi.append(max(vals))
                ax.fill_between(xs, lo, hi, color=col, alpha=0.18, lw=0, zorder=1)
                ax.plot(xs, mu, color=col, marker=mk, ms=4, lw=1.5, mec="white", mew=0.6, zorder=2)
                table[f"{role}/{fam}/{hist}/{key}"] = {"x_updates": xs, "mean": mu, "min": lo, "max": hi}
            if ri == 0:
                top = 1.0
                ax.text(PRE / 2, top, "pretraining", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color="#555555")
                ax.text((PRE + 43000) / 2, top, "during policy training", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color="#8a5a00")
            if ri == 2:
                for c in cycles:
                    ax.text(at[c], 0.02, f"cycle {c}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6, color="#8a5a00")
            if ci == 0:
                ax.set_ylabel(ylab)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=6.5)
        axes[0, ci].set_title(f"{role.capitalize()} world model (locating the {'Hider' if role == 'seeker' else 'Seeker'})",
                              fontsize=8, pad=12)
        axes[2, ci].set_xlabel("world-model updates", fontsize=7)
        axes[2, ci].set_xticks([6000, 12000, 18000, 24000, 30000, 36000, 42000])
        axes[2, ci].set_xticklabels(["6k", "12k", "18k", "24k", "30k", "36k", "42k"])
    axes[0, 0].set_xlim(4000, 43000)
    axes[0, 0].set_ylim(bottom=0)
    axes[1, 0].set_ylim(bottom=0)
    axes[2, 0].set_ylim(0, 100)
    h = [Line2D([], [], color=OURS, marker="o", ms=4, mec="white", lw=1.5, label="ours"),
         Line2D([], [], color=BASE, marker="s", ms=4, mec="white", lw=1.5, label="Dreamer baseline"),
         Patch(color="#999999", alpha=0.3, label="range of the 3 policy-training seeds")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.045), ncol=3, fontsize=7, frameon=False)
    _save(fig, "fig_wm_curves", {"inputs": sorted(set(srcs)), "rounds": 50, "split": "runs/camgame/chases/r1/heldout",
                                 "x": "world-model updates; cycle c at 18000 + (c - 1) * 188", "values": table})


def belief_seq(a: argparse.Namespace) -> None:
    """Hider's belief about the Seeker in one development round, from the pretrained (ours) Hider world model.
    The encounter is chosen by the visibility flags alone: the first one, in seed order, in which the Hider sees the
    Seeker for >= 3 steps, then loses sight for >= 30 steps (6 s) with the Seeker not frozen. Frames: last visible
    step, then 0.2, 1, 3 and 6 s after the loss. One colour scale for all heatmaps."""
    import matplotlib.patches as patches
    import numpy as np

    from dreamer.camgame_agent import CamAgent, load_config
    from hideseek.camgame import belief_eval as BE
    from hideseek.camgame import constants as C
    from hideseek.camgame.grid import cell_centers, to_image

    plt = _mpl()
    role, o = C.HIDER, C.SEEKER
    pick = None
    for f in sorted((ROOT / "runs/camgame/chases/r1/heldout").glob("round_*.npz")):
        rec = BE.load_round(f)
        iv = rec["in_view"][:, role]
        T = len(iv)
        for t in range(3, T - 31):
            if iv[t - 3:t].all() and not iv[t:t + 30].any() and (rec["freeze"][t:t + 30] == 0).all():
                pick = (f, rec, t - 1)
                break
        if pick:
            break
    f, rec, t0 = pick
    ckpt = ROOT / a.ckpt
    ag = CamAgent(load_config(["camgame", "exposure"]))
    ag.load(ckpt)
    ag.eval()
    probs = BE.model_beliefs(ag, [rec], role, seed=0)[0]
    centers = cell_centers()
    offsets = (0, 1, 5, 15, 30)
    ts = [t0 + k for k in offsets]
    vmax = float(max(probs[t].max() for t in ts))
    lay = str(rec["layout"])
    fig, axes = plt.subplots(2, len(ts), figsize=(7.1, 3.1), gridspec_kw={"height_ratios": [1, 1], "hspace": 0.12, "wspace": 0.05})
    errs = []
    for j, t in enumerate(ts):
        ax = axes[0, j]
        ax.imshow(rec["image"][t, role], interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        k = offsets[j]
        lab = "in view" if k == 0 else f"+{k * C.DT:.1f} s"
        ax.set_title(f"t = {t * C.DT:.1f} s ({lab})", pad=2)
        ax = axes[1, j]
        _draw_map(ax, lay)
        img = to_image(probs[t][None])[0]
        from matplotlib.colors import LogNorm

        im = ax.imshow(np.ma.masked_less(img, 1e-3), origin="lower", extent=(-12, 12, -12, 12), cmap="viridis",
                       norm=LogNorm(vmin=1e-3, vmax=vmax), alpha=0.9, zorder=2)
        x, y, th = rec["pose"][t, role]
        ax.add_patch(patches.Wedge((x, y), 4.0, np.degrees(th) - C.HFOV_DEG[role] / 2, np.degrees(th) + C.HFOV_DEG[role] / 2,
                                   color=HIDER_C, alpha=0.18, lw=0, zorder=3))
        ax.add_patch(patches.Circle((x, y), 0.5, color=HIDER_C, zorder=4))
        sx, sy, _ = rec["pose"][t, o]
        ax.add_patch(patches.Circle((sx, sy), 0.75, fill=False, ec="#ff2bd6", lw=1.4, zorder=5))
        e = float(np.linalg.norm(probs[t] @ centers - np.array([sx, sy])))
        errs.append(e)
        ax.set_title(f"error {e:.1f} m", pad=2)
    cax = fig.add_axes([0.25, 0.035, 0.5, 0.022])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("probability per 0.5 m cell (log scale, one scale for all panels; cells below 0.001 not drawn)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.95, bottom=0.12)
    _save(fig, "fig_belief_seq", {"round": str(f.relative_to(ROOT)), "round_seed": int(f.stem.split("_")[1]), "layout": lay,
                                  "role": "hider", "ckpt": a.ckpt, "steps": [int(t) for t in ts], "errors_m": errs,
                                  "vmax": vmax, "rule": "first encounter in seed order: >=3 steps in view, then >=30 out of view, Seeker not frozen"})


def policy_curves(a: argparse.Namespace) -> None:
    """Policy learning curves (training maps). Thin line + band: development evaluation every 10 cycles (the same 40
    starts each time, greedy), mean and range over the 3 training seeds. Large markers with bars: test at 60 and 120
    cycles (200 other starts per seed, greedy), mean of the 3 seeds with a 95% hierarchical-bootstrap interval (seeds,
    then starts); drawn 2.5 cycles left (ours) and right (baseline) of the cycle so they do not overlap. Dashed:
    scripted players on the same 200 test starts."""
    import numpy as np
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D

    plt = _mpl()
    E = ROOT / "runs/camgame/eval"
    ref = json.loads((E / "scripted_ref_r1/scripted_medium__scripted_medium__train.json").read_text())["summary"]["tags_per_round"]["mean"]
    fams = (("GR", "belief", "ours/belief", "Ours", OURS, "o", -2.5), ("VR", "prior", "vanilla/prior", "Dreamer baseline", BASE, "s", 2.5))
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55), constrained_layout=True)
    for ax, role, title in zip(axes, ("seeker", "hider"), ("Learned Seeker vs scripted Hider: tags made (higher is better)",
                                                          "Learned Hider vs scripted Seeker: tags conceded (lower is better)")):
        top = ref
        for fam, arm, cell, label, col, mk, dx in fams:
            xs, mu, lo, hi = [], [], [], []
            for c in range(10, 130, 10):
                v = [json.loads(p.read_text())["summary"]["tags_per_round"]["mean"] for seed in (0, 1, 2)
                     if (p := E / f"curves_{fam}/{role}_s{seed}_{arm}_c{c}_greedy.json").exists()]
                if len(v) == 3:
                    xs.append(c); mu.append(np.mean(v)); lo.append(min(v)); hi.append(max(v))
            ax.fill_between(xs, lo, hi, color=col, alpha=0.12, linewidth=0)
            ax.plot(xs, mu, color=col, linewidth=1.1, alpha=0.75)
            top = max(top, max(hi))
            for c in (60, 120):
                t = json.loads((E / f"analysis_r1_{role}_c{c}.json").read_text())["results"]["train/agent"]["cells"][cell]["tags"]
                ax.errorbar(c + dx, t["mean"], yerr=[[t["mean"] - t["ci95"][0]], [t["ci95"][1] - t["mean"]]], color=col,
                            marker=mk, markersize=6, markeredgecolor="white", markeredgewidth=0.9, capsize=2.5, linewidth=1.4)
                ax.annotate(f"{t['mean']:.2f}", (c + dx, t["mean"]), xytext=(-6 if dx < 0 else 6, 0), textcoords="offset points",
                            ha="right" if dx < 0 else "left", va="center", fontsize=6.3)
                top = max(top, t["ci95"][1])
        ax.axhline(ref, color=GREY, linestyle="--", linewidth=1)
        ax.annotate(f"scripted vs scripted {ref:.2f}", (8, ref), xytext=(0, 3), textcoords="offset points", fontsize=6.3, color="#555555")
        ax.set_xlim(5, 131); ax.set_ylim(0, top * 1.12)
        ax.set_xticks([10, 30, 60, 90, 120]); ax.set_xlabel("training cycle (8 rounds and 188 updates each)")
        ax.set_ylabel("tags per 150 s round")
        ax.set_title(title, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#eeeeee")
    handles = [Line2D([], [], color=f[4], linewidth=1.1, label=f"{f[3]}: development every 10 cycles (mean and range of 3 seeds)") for f in fams]
    test = tuple(Line2D([], [], color=f[4], marker=f[5], markersize=6, markeredgecolor="white", linestyle="none") for f in fams)
    labels = [h.get_label() for h in handles] + ["test at 60 and 120 cycles (ours drawn left, baseline right): 200 starts per seed, 95% interval"]
    fig.legend(handles=handles + [test], labels=labels, loc="lower center",
               bbox_to_anchor=(0.5, -0.24), ncol=1, fontsize=6.3,
               frameon=False, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)})
    _save(fig, "fig_policy_curves", {"curves": "runs/camgame/eval/curves_{GR,VR}/", "tests": "runs/camgame/eval/analysis_r1_*_c{60,120}.json",
                                     "scripted": "runs/camgame/eval/scripted_ref_r1/"})


def tab_behaviour(a: argparse.Namespace) -> None:
    """Behaviour at 120 cycles on the held-out maps (200 test starts, greedy): means over the 3 training seeds of each
    seed's 200-round mean (descriptive; no intervals). Seeker columns: the learned Seeker vs the scripted Hider. Hider
    columns: the scripted Seeker's search of the learned Hider."""
    import statistics as st

    E = ROOT / "runs/camgame/eval"
    rows = [("Finding", "first sighting, median (s)", "seeker_first_sighting_s_median_seen", 1.0, "{:.1f}"),
            ("", "rounds without a sighting (\\%)", "rounds_seeker_never_saw_hider", 100.0, "{:.1f}"),
            ("Keeping in view", "sightings per round", "seeker_sightings", 1.0, "{:.1f}"),
            ("", "time to see again after a loss (s)", "sight_steps_mean", 0.2, "{:.1f}"),
            ("", "steps with the Hider in view (\\%)", "seeker_in_view_frac", 100.0, "{:.1f}"),
            ("Closing in", "closing steps, 3 s after a sighting (\\%)", "seeker_closing_share_after_sighting", 100.0, "{:.0f}"),
            ("", "sightings followed by a tag within 10 s (\\%)", "seeker_sightings_converted_10s", 100.0, "{:.0f}"),
            ("Score", "tags per round", "tags_per_round", 1.0, "{:.2f}")]
    def val(role, fam, arm, key):
        v = []
        for seed in (0, 1, 2):
            sm = json.loads((E / f"matched_{fam}_c120/{role}_s{seed}_{arm}_agent__scripted_medium__heldout.json").read_text())["summary"][key]
            v.append(sm["mean"] if isinstance(sm, dict) else sm)
        return st.mean(v)
    out = ["\\begin{tabular}{llcccc}", "\\toprule",
           " & Seeker behaviour & \\multicolumn{2}{c}{learned Seeker} & \\multicolumn{2}{c}{scripted Seeker, learned Hider} \\\\",
           " & & ours & baseline & ours & baseline \\\\", "\\midrule"]
    for grp, lab, key, sc, fmt in rows:
        vals = [fmt.format(val(r, f, arm, key) * sc) for r in ("seeker", "hider") for f, arm in (("GR", "belief"), ("VR", "prior"))]
        out.append(f"{grp} & {lab} & " + " & ".join(vals) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    (FIG / "tab_behaviour.tex").write_text("\n".join(out) + "\n")
    print(FIG / "tab_behaviour.tex")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("arenas"); s.add_argument("--round", default="50000")
    sub.add_parser("wm_curves")
    s = sub.add_parser("belief_seq"); s.add_argument("--ckpt", default="runs/camgame/tracker_R/hider_s0/ckpt_18000.pt")
    sub.add_parser("policy_curves")
    sub.add_parser("tab_behaviour")
    a = ap.parse_args()
    {"arenas": arenas, "wm_curves": wm_curves, "belief_seq": belief_seq, "policy_curves": policy_curves, "tab_behaviour": tab_behaviour}[a.cmd](a)


if __name__ == "__main__":
    main()
