"""Visual sanity check of the hide-and-seek environment (offline, headless).

Renders scratch/out/preview_env.png (scratch/ is untracked):
  row 1  presets A/B/C/D at a seeded spawn: walls, occlusion-aware vision cones, rings, lidar rays
  row 2  a Medium Seeker vs Medium Hider rollout per preset: trajectories, occluded stretches,
         tag-1 / tag-2 events, final poses
  row 3  per-step timelines for those rollouts: who sees whom, centre distance, tags

Run:  pixi run python scripts/viz/preview_env.py [--seed 0] [--out DIR]
Uses true state for drawing; this is analysis code, not test-time code.
"""

from __future__ import annotations

import argparse
import math
import pathlib

import matplotlib

matplotlib.use("Agg")  # headless; must precede pyplot
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

from hideseek.bots.hider_bot import HiderBot  # noqa: E402
from hideseek.bots.seeker_bot import SeekerBot  # noqa: E402
from hideseek.bots.view import make_bot_view  # noqa: E402
from hideseek.env import constants as C  # noqa: E402
from hideseek.env.core import HideSeekCore  # noqa: E402
from hideseek.env.geometry import RayCaster  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[2] / "scratch" / "out"
COL = {C.SEEKER: "#d62728", C.HIDER: "#1f77b4"}
H = C.ARENA_HALF


def draw_arena(ax, preset) -> None:
    ax.add_patch(Rectangle((-H, -H), 2 * H, 2 * H, fill=False, lw=2, ec="black"))
    for x0, y0, x1, y1 in preset.interior:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="0.25", ec="0.25"))
    ax.set_xlim(-H - 0.3, H + 0.3)
    ax.set_ylim(-H - 0.3, H + 0.3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def cone_polygon(preset, x: float, y: float, th: float, cone_deg: float, n: int = 91) -> np.ndarray:
    """Visible region of a cone (m): ray-cast fan clipped by walls (unlimited range)."""
    half = math.radians(cone_deg) / 2
    angles = np.linspace(th - half, th + half, n)
    caster = RayCaster(preset.walls_array, angles, n_origins=1)
    d = caster.cast(np.array(x).reshape(1, 1, 1), np.array(y).reshape(1, 1, 1))[0].copy()
    pts = np.stack([x + d * np.cos(angles), y + d * np.sin(angles)], axis=1)
    return np.vstack([[x, y], pts])


def draw_agent(ax, env: HideSeekCore, role: int, lidar: bool = True) -> None:
    x, y, th = env.own_pose(role)
    c = COL[role]
    ax.add_patch(Polygon(cone_polygon(env.preset, x, y, th, C.CONE_DEG[role]), fc=c, alpha=0.12, ec="none"))
    ax.add_patch(Circle((x, y), C.RING_RADIUS[role], fill=False, ls="--", lw=1, ec=c, alpha=0.7))
    if lidar:
        dist = env.observe_dict(role)["lidar"] * C.LIDAR_NORM
        for ang, d in zip(np.radians(C.LIDAR_ANGLES_DEG), dist):
            ax.plot([x, x + d * math.cos(ang)], [y, y + d * math.sin(ang)], color=c, lw=0.5, alpha=0.5)
            ax.plot(x + d * math.cos(ang), y + d * math.sin(ang), "o", ms=1.5, color=c)
    ax.add_patch(Circle((x, y), C.AGENT_RADIUS, fc=c, ec="black", lw=0.8, zorder=5))
    ax.arrow(x, y, 0.8 * math.cos(th), 0.8 * math.sin(th), width=0.06, color="black", zorder=6)


def rollout(preset: str, seed: int) -> dict:
    env = HideSeekCore()
    ss = np.random.SeedSequence(seed).spawn(3)
    env.reset(seed=int(ss[0].generate_state(1)[0]), preset=preset)
    rs, rh = np.random.default_rng(ss[1]), np.random.default_rng(ss[2])
    seeker, hider = SeekerBot("medium"), HiderBot("medium")
    seeker.reset(rs)
    hider.reset(rh)
    log = {k: [] for k in ("sx", "sy", "hx", "hy", "s_sees", "h_sees", "tag1", "tag2")}

    def record(tag1=False, tag2=False):
        sx, sy, _ = env.own_pose(C.SEEKER)
        hx, hy, _ = env.own_pose(C.HIDER)
        log["sx"].append(sx); log["sy"].append(sy); log["hx"].append(hx); log["hy"].append(hy)
        log["s_sees"].append(env.observe_dict(C.SEEKER)["opp_visible"][0])
        log["h_sees"].append(env.observe_dict(C.HIDER)["opp_visible"][0])
        log["tag1"].append(tag1); log["tag2"].append(tag2)

    record()
    ret = 0.0
    while True:
        a = seeker.act(make_bot_view(env, C.SEEKER, rs))
        b = hider.act(make_bot_view(env, C.HIDER, rh))
        out = env.step(a, b)
        ret += float(out.reward[0])
        record(out.info["tag1"], out.info["tag2"])
        if out.is_last:
            break
    log = {k: np.asarray(v) for k, v in log.items()}
    log.update(env=env, seed=seed, ret=ret, terminal=out.is_terminal)
    return log


def pick_rollout(preset: str, seed0: int) -> dict:
    """Prefer an episode showing both tags, then one with tag 1, then the first one."""
    best = None
    for s in range(seed0, seed0 + 25):
        r = rollout(preset, s)
        score = 2 * r["tag2"].any() + r["tag1"].any()
        if best is None or score > best[0]:
            best = (score, r)
        if score == 3:
            break
    return best[1]


def draw_rollout(ax, r: dict) -> None:
    env = r["env"]
    draw_arena(ax, env.preset)
    t = np.arange(len(r["sx"]))
    for role, xs, ys, cmap in ((C.HIDER, r["hx"], r["hy"], "Blues"), (C.SEEKER, r["sx"], r["sy"], "Reds")):
        seg = np.stack([np.stack([xs[:-1], ys[:-1]], 1), np.stack([xs[1:], ys[1:]], 1)], 1)
        lc = LineCollection(seg, cmap=cmap, norm=plt.Normalize(-40, len(t)), lw=2)
        lc.set_array(t[1:])
        ax.add_collection(lc)
    # Seeker's occluded pursuit steps: hollow markers on the Hider's path
    occl = (t >= C.PREP_STEPS) & (r["s_sees"] == 0)
    ax.plot(r["hx"][occl], r["hy"][occl], "o", ms=2.5, mfc="none", mec="0.4", lw=0, label="hidden from Seeker")
    ax.plot(r["sx"][0], r["sy"][0], "s", color=COL[C.SEEKER], ms=6, label="Seeker start")
    ax.plot(r["hx"][0], r["hy"][0], "s", color=COL[C.HIDER], ms=6, label="Hider start")
    for key, mk, lab in (("tag1", "*", "tag 1"), ("tag2", "X", "tag 2")):
        idx = np.flatnonzero(r[key])
        if idx.size:
            ax.plot(r["hx"][idx], r["hy"][idx], mk, color="gold", mec="black", ms=14, zorder=7, label=lab)
    for role in (C.SEEKER, C.HIDER):
        x, y, th = env.own_pose(role)
        ax.add_patch(Circle((x, y), C.AGENT_RADIUS, fc=COL[role], ec="black", lw=0.8, zorder=6, alpha=0.8))
    end = "captured" if r["terminal"] else "time limit"
    ax.set_title(f"{env.preset.name}: rollout seed {r['seed']}, {end} at t={len(t) - 1}\nSeeker return {r['ret']:+.2f}", fontsize=9)
    ax.legend(fontsize=6, loc="lower left", framealpha=0.8)


def draw_timeline(ax, r: dict) -> None:
    t = np.arange(len(r["sx"]))
    dist = np.hypot(r["sx"] - r["hx"], r["sy"] - r["hy"])
    ax.axvspan(0, C.PREP_STEPS, color="0.9", label="prep")
    ax.plot(t, dist, color="black", lw=1, label="distance (m)")
    ax.axhline(C.TAG_DISTANCE, color="black", ls=":", lw=0.8)
    ax.fill_between(t, 0, 1.0 * r["s_sees"], step="post", color=COL[C.SEEKER], alpha=0.35, label="Seeker sees Hider")
    ax.fill_between(t, 1.0 * r["h_sees"] + 1.1, 1.1, step="post", color=COL[C.HIDER], alpha=0.35, label="Hider sees Seeker")
    for key, c in (("tag1", "orange"), ("tag2", "red")):
        for i in np.flatnonzero(r[key]):
            ax.axvline(i, color=c, lw=1.5)
    ax.set_xlim(0, C.T_MAX)
    ax.set_ylim(0, max(4.0, dist.max() + 0.5))
    ax.set_xlabel("step t")
    ax.legend(fontsize=6, loc="upper right", ncol=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    args = ap.parse_args()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(C.PRESET_NAMES)
    fig, axes = plt.subplots(3, n, figsize=(5 * n, 15.5), gridspec_kw={"height_ratios": [1, 1, 0.45]})
    for col, name in enumerate(C.PRESET_NAMES):
        env = HideSeekCore()
        env.reset(seed=args.seed + col, preset=name)
        ax = axes[0, col]
        draw_arena(ax, env.preset)
        draw_agent(ax, env, C.HIDER)
        draw_agent(ax, env, C.SEEKER)
        s_vis = env.observe_dict(C.SEEKER)["opp_visible"][0]
        h_vis = env.observe_dict(C.HIDER)["opp_visible"][0]
        ax.set_title(f"Preset {name}: spawn (t=0)\nSeeker sees Hider: {int(s_vis)} (blind in prep) | Hider sees Seeker: {int(h_vis)}", fontsize=9)
        r = pick_rollout(name, seed0=1000 * (col + 1) + args.seed)
        draw_rollout(axes[1, col], r)
        draw_timeline(axes[2, col], r)
        print(f"preset {name}: rollout seed {r['seed']}, steps {len(r['sx']) - 1}, "
              f"tag1 at {np.flatnonzero(r['tag1']).tolist()}, tag2 at {np.flatnonzero(r['tag2']).tolist()}, "
              f"Seeker visible {r['s_sees'][C.PREP_STEPS:].mean():.0%} of pursuit")
    fig.suptitle(f"Hide-and-seek preview: red = Seeker ({C.SEEKER_CONE_DEG:g}° cone, {C.SEEKER_RING_RADIUS:g} m ring), "
                 f"blue = Hider ({C.HIDER_CONE_DEG:g}° cone, {C.HIDER_RING_RADIUS:g} m ring); rings need line of sight; "
                 "shaded cones are wall-clipped; thin rays = 16 lidar beams", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = out_dir / "preview_env.png"
    fig.savefig(path, dpi=110)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
