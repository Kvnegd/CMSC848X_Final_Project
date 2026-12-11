"""Synchronised clips of the camera game (docs/CAMGAME.md step 6).

Each frame shows the two ACTUAL 64 x 64 policy images (upscaled for display), an observer-only overhead
map (never a policy input), and the predicted belief of each role about its hidden opponent, with the
opponent's true position marked for the viewer. Every frame names the controllers that played the round
and the model that produced the belief.

Recorded scripted chase + belief trackers:

    pixi run python scripts/camgame/make_clip.py --chase runs/camgame/chases/v1/heldout/round_50012.npz \
        --seeker-belief runs/camgame/tracker/seeker_s0/ckpt_12000.pt --hider-belief runs/camgame/tracker/hider_s0/ckpt_12000.pt \
        --out runs/camgame/clips/heldout_50012.mp4 [--start 40 --stop 160] [--still 75 --still-out fig.png]

Demo selection without looking at any belief (``--select-demo``): in seed order, the first held-out round
in which the Hider leaves the Seeker's image while behind cover (no line of sight) after having been in
view, and the Seeker later makes at least three consecutive in-place turns while the Hider has stayed out
of view the whole time since. The rule uses only the recorded actions and hidden geometry labels.
(Amended 2026-12-06 before any belief was computed: the first draft also required the turns to start
within 25 steps of the onset; no held-out round met it, because the scripted Seeker reaches an empty
last-seen spot a median of 98 steps after a cover onset; 3 of 50 in-place scans follow a cover onset
with the Hider hidden throughout.)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Any, Optional

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame import belief_eval as BE  # noqa: E402
from hideseek.camgame.core import decode_action  # noqa: E402
from hideseek.camgame.grid import cell_centers, to_image  # noqa: E402
from hideseek.camgame.layouts import get_layout  # noqa: E402

ROLE_COLORS = ("#e0301e", "#1f5af2")


def select_demo(recs: list[dict[str, np.ndarray]], seeds: list[int]) -> Optional[dict[str, Any]]:
    """First (seed, onset) matching the pre-registered demo rule (see module docstring)."""
    for rec, seed in zip(recs, seeds):
        inv, los, act = rec["in_view"][:, 0], rec["los"][:, 0], rec["action"][:, 0]
        T = len(inv) - 1
        for t in range(1, T + 1):
            if not (inv[t - 1] and not inv[t] and not los[t]):
                continue
            run = 0
            for u in range(t + 1, T + 1):
                if inv[u]:
                    break
                tr, yaw = decode_action(int(act[u]))
                run = run + 1 if (tr == 0 and yaw != 1) else 0
                if run >= 3:
                    return {"seed": seed, "onset_t": t, "turn_run_end_t": u}
    return None


def beliefs_for(ckpt: str, rec: dict[str, np.ndarray], role: int, configs: list[str]) -> tuple[np.ndarray, str]:
    from dreamer.camgame_agent import CamAgent, load_config

    ag = CamAgent(load_config(configs))
    ck = ag.load(ROOT / ckpt)
    ag.eval()
    probs = BE.model_beliefs(ag, [rec], role, seed=0)[0]
    return probs, f"{pathlib.Path(ckpt).parent.name}/{pathlib.Path(ckpt).name} @ {str(ck.get('commit', '?'))[:7]}"


TRANS_WORDS = ("stay", "forward", "forward-left", "left", "back-left", "back", "back-right", "right", "forward-right")
YAW_WORDS = ("turn right", "keep heading", "turn left")


def action_words(a: int) -> str:
    """Joint action id -> words (egocentric translation, then the 45 deg yaw command)."""
    if a < 0:
        return "-"
    tr, yaw = decode_action(int(a))
    return f"{TRANS_WORDS[tr]}, {YAW_WORDS[yaw]}"


def draw_eye(ax, is_open: bool) -> None:
    """Observer HUD eye: open when the Seeker's camera shows the Hider (the simulator's in-view flag), closed
    otherwise. Display only: never drawn on a policy image."""
    from matplotlib.patches import Circle, PathPatch
    from matplotlib.path import Path

    ax.clear()
    ax.set_xlim(0, 32)
    ax.set_ylim(-2, 20)
    ax.axis("off")
    if is_open:
        verts = [(2, 9), (16, 21), (30, 9), (16, -3), (2, 9)]
        lid = Path([verts[0], verts[1], verts[2], verts[3], verts[4]],
                   [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CURVE3])
        ax.add_patch(PathPatch(lid, fc="white", ec="#222", lw=1.5))
        ax.add_patch(Circle((16, 9), 4.4, color="#c0392b"))
        ax.add_patch(Circle((16, 9), 1.9, color="#111"))
    else:
        shut = Path([(2, 9), (16, 1), (30, 9)], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
        ax.add_patch(PathPatch(shut, fc="none", ec="#222", lw=2.5))
        for x in (7, 12, 16, 20, 25):
            ax.plot([x, x - 0.5], [4.6 if x in (12, 16, 20) else 6, 2.5 if x in (12, 16, 20) else 4], color="#222", lw=1.5)
    ax.set_title("Seeker sees the Hider" if is_open else "Seeker can't see the Hider", fontsize=8,
                 color="#c0392b" if is_open else "#555")


def draw_walls(ax, layout: str = C.LAYOUT) -> None:
    import matplotlib.patches as patches

    lay = get_layout(layout)
    h = lay.half
    for (x0, y0, x1, y1), c in zip(lay.interior, lay.interior_colors):
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, color=tuple(v * 0.85 for v in c), zorder=3))
    ax.add_patch(patches.Rectangle((-h, -h), 2 * h, 2 * h, fill=False, lw=2, ec="#444", zorder=3))
    ax.set_xlim(-h - 0.2, h + 0.2)
    ax.set_ylim(-h - 0.2, h + 0.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chase", help="recorded round (.npz)")
    ap.add_argument("--select-demo", default="", help="held-out directory: pick the demo round by the rule")
    ap.add_argument("--seeker-belief", default="")
    ap.add_argument("--hider-belief", default="")
    ap.add_argument("--beliefs-from-file", action="store_true",
                    help="use belief_seeker / belief_hider stored by play_round.py (what the actors read)")
    ap.add_argument("--configs", nargs="+", default=["camgame"])
    ap.add_argument("--layout", default=C.LAYOUT, help="layout of the recorded round (D for the chases/v1, v2 data)")
    ap.add_argument("--controllers", default="Seeker: scripted_medium | Hider: scripted_medium (scripted chase)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--fps", type=int, default=5, help="5 fps = real time (dt = 0.2 s)")
    ap.add_argument("--out", default="")
    ap.add_argument("--still", type=int, default=None)
    ap.add_argument("--still-out", default="")
    a = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.patches import Circle, Wedge

    info: dict[str, Any] = {}
    if a.select_demo:
        files = sorted(pathlib.Path(ROOT / a.select_demo).glob("round_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
        recs = [BE.load_round(p) for p in files]
        pick = select_demo(recs, [int(p.stem.split("_")[1]) for p in files])
        print(json.dumps(pick))
        if pick is None:
            raise SystemExit("no round matches the demo rule")
        info["demo_rule"] = pick
        a.chase = str(files[[int(p.stem.split("_")[1]) for p in files].index(pick["seed"])])
        if a.stop is None:
            a.start, a.stop = max(0, pick["onset_t"] - 20), pick["onset_t"] + 60
    rec = BE.load_round(ROOT / a.chase if not pathlib.Path(a.chase).is_absolute() else a.chase)
    seed = int(pathlib.Path(a.chase).stem.split("_")[1])
    T = len(rec["tag"]) - 1
    stop = T if a.stop is None else min(a.stop, T)
    # What each learned actor actually read (from play_round.py's record): belief or uniform grid ("prior").
    actor_inputs: dict[int, str] = {}
    side = pathlib.Path(ROOT / a.chase if not pathlib.Path(a.chase).is_absolute() else a.chase).with_suffix(".json")
    if side.exists():
        learned = json.loads(side.read_text()).get("learned", {})
        for r in (0, 1):
            p_ = learned.get(C.ROLE_NAMES[r])
            if p_:
                actor_inputs[r] = {"belief": "belief map (its world model's opponent belief)",
                                   "prior": "uniform grid (no belief; matched control)"}.get(p_["actor_input"], p_["actor_input"])
    beliefs: dict[int, tuple[np.ndarray, str]] = {}
    for role, ck in ((0, a.seeker_belief), (1, a.hider_belief)):
        key = f"belief_{C.ROLE_NAMES[role]}"
        if a.beliefs_from_file and key in rec:
            beliefs[role] = (rec[key], "the acting agent's own belief (read by its actor)")
            if actor_inputs.get(role, "").startswith("uniform"):
                beliefs[role] = (rec[key], "its world model's belief, computed every step but NOT read by this actor\n  (it reads a uniform grid)")
        elif ck:
            beliefs[role] = beliefs_for(ck, rec, role, a.configs)
    centers = cell_centers()  # beliefs are over the shared 48 x 48 canvas (grid.py), whatever the map
    if "layout" in rec:  # the recorded round's own map (older recordings lack it: --layout)
        a.layout = BE.rec_layout(rec)
    H = get_layout(a.layout).half
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, cwd=ROOT).strip()

    fig = plt.figure(figsize=(12.8, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.25, wspace=0.12, left=0.02, right=0.98, top=0.9, bottom=0.03)
    ax_cam = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    ax_map = fig.add_subplot(gs[0, 2])
    ax_bel = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    ax_txt = fig.add_subplot(gs[1, 2])
    ax_eye = fig.add_axes([0.628, 0.66, 0.085, 0.09])  # observer HUD eye (display only), between the Hider camera and the map

    def draw(t: int) -> None:
        for ax in ax_cam + [ax_map] + ax_bel + [ax_txt]:
            ax.clear()
        for r in (0, 1):
            ax_cam[r].imshow(rec["image"][t, r], interpolation="nearest")
            ax_cam[r].set_title(f"{C.ROLE_NAMES[r].capitalize()} camera (actual 64x64 policy input)", fontsize=10,
                                color=ROLE_COLORS[r])
            ax_cam[r].axis("off")
        draw_walls(ax_map, a.layout)
        for r in (0, 1):
            x, y, th = rec["pose"][t, r]
            lo = max(0, t - 25)
            ax_map.plot(rec["pose"][lo:t + 1, r, 0], rec["pose"][lo:t + 1, r, 1], color=ROLE_COLORS[r], lw=1, alpha=0.5)
            half = C.HFOV_DEG[r] / 2
            ax_map.add_patch(Wedge((x, y), 4.0, np.degrees(th) - half, np.degrees(th) + half, color=ROLE_COLORS[r], alpha=0.12))  # display radius only
            ax_map.add_patch(Circle((x, y), C.AGENT_RADIUS, color=ROLE_COLORS[r], zorder=4))
            ax_map.plot([x, x + 0.8 * np.cos(th)], [y, y + 0.8 * np.sin(th)], color="k", lw=1.5, zorder=5)
        ax_map.set_title("Observer-only map (not a policy input)", fontsize=10)
        for r in (0, 1):
            ax = ax_bel[r]
            draw_walls(ax, a.layout)
            o = 1 - r
            if r in beliefs:
                p = beliefs[r][0][t]
                img = to_image(p[None])[0]
                ax.imshow(img, origin="lower", extent=(-C.CANVAS_HALF, C.CANVAS_HALF, -C.CANVAS_HALF, C.CANVAS_HALF),
                          cmap="magma", vmin=0, vmax=max(float(p.max()), 1e-6), zorder=1)
                tp = rec["pose"][t, o, :2]
                err = float(np.linalg.norm(p @ centers - tp))
                ax.set_title(f"{C.ROLE_NAMES[r].capitalize()}'s belief about the {C.ROLE_NAMES[o]}\n"
                             f"P(true cell) = {p[int(rec['opp_cell'][t, r])]:.3f}, mean-position error {err:.1f} m",
                             fontsize=9, color=ROLE_COLORS[r])
            else:
                ax.set_title(f"{C.ROLE_NAMES[r].capitalize()}: no belief model given", fontsize=9)
            ox, oy = rec["pose"][t, o, :2]
            ax.add_patch(Circle((ox, oy), C.AGENT_RADIUS, fill=False, ec="#00e5ff", lw=2, zorder=5))
            sx, sy = rec["pose"][t, r, :2]
            ax.add_patch(Circle((sx, sy), 0.3, color=ROLE_COLORS[r], zorder=5))
        draw_eye(ax_eye, bool(rec["in_view"][t, C.SEEKER]))
        since = [BE.since_seen(rec["in_view"][:, r])[t] for r in (0, 1)]
        nxt = min(t + 1, T)  # the action chosen at observation t (stored with the next observation)
        lines = [
            f"Round seed {seed}   t = {t * C.DT:5.1f} s   tags so far: {int(rec['tag'][:t + 1].sum())}",
            *[c.strip() for c in a.controllers.split("|")],
            *(f"{C.ROLE_NAMES[r].capitalize()} actor input: {actor_inputs[r]}" for r in actor_inputs),
            *(f"{C.ROLE_NAMES[r].capitalize()} belief model:\n  {beliefs[r][1]}" for r in beliefs),
            "",
            *(f"{C.ROLE_NAMES[r].capitalize():6s} does: {action_words(int(rec['action'][nxt, r])) if t < T else '-'}" for r in (0, 1)),
            "",
            "Observer labels (never policy inputs):",
            *(f"  {C.ROLE_NAMES[r].capitalize():6s} sees opp: {'yes' if rec['in_view'][t, r] else 'no '}  "
              f"LOS: {'yes' if rec['los'][t, r] else 'no '}  "
              f"last seen: {'never' if since[r] < 0 else f'{since[r] * C.DT:.1f} s ago'}" for r in (0, 1)),
            f"  Seeker freeze left: {int(rec['freeze'][t])} steps",
            "",
            "Cyan ring = opponent's true position (viewer only).",
            f"Rendered at commit {commit}.",
        ]
        ax_txt.axis("off")
        ax_txt.text(-0.05, 1.0, "\n".join(lines), va="top", ha="left", fontsize=7, family="monospace")
        fig.suptitle("DreamCatcher camera tag: synchronised policy cameras, observer map and predicted beliefs", fontsize=12)

    if a.still is not None:
        draw(a.still)
        out = ROOT / (a.still_out or f"runs/camgame/clips/still_{seed}_{a.still}.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=100)
        print(out)
    if a.out:
        import imageio_ffmpeg

        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        out = ROOT / a.out
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = animation.FFMpegWriter(fps=a.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
        with writer.saving(fig, str(out), dpi=100):
            for t in range(a.start, stop + 1):
                draw(t)
                writer.grab_frame()
        meta = {"clip": str(out.relative_to(ROOT)), "chase": str(a.chase), "seed": seed, "frames": [a.start, stop],
                "actor_inputs": {C.ROLE_NAMES[r]: v for r, v in actor_inputs.items()},
                "controllers": a.controllers, "beliefs": {C.ROLE_NAMES[r]: beliefs[r][1] for r in beliefs},
                "commit": commit, **info}
        out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
        print(out)


if __name__ == "__main__":
    main()
