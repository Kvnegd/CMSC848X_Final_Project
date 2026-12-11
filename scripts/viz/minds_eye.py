"""Mind's-eye videos: what a Dreamer agent believes about its hidden opponent (AGENTS.md §8).

Two steps, so the (slow) model work and the (slow) drawing can be redone separately:

  record   play one evaluation episode with a Dreamer checkpoint against a policy spec, and save a
           trajectory .npz: true poses, visibility, tags, and for every observation step t
             * ``post``: the OpponentHead decoded on 64 samples z ~ q(z | h_t, x_t) of the posterior;
             * ``imag``: a 15-step open-loop prior rollout from the posterior at t (16 samples), driven by
               the actions actually taken, decoded by the head at every step.
  render   draw the trajectory offline at 10 fps (mp4 through the ffmpeg binary that ships with
           imageio-ffmpeg; .gif otherwise), or one frame as a PNG (``--still T``). 3 panels:
             (a) ground truth: both agents, cones, rings, recent trails, tags;
             (b) the agent's own view: its cone and ring, the opponent only while visible, its last-seen spot;
             (c) the imagined opponent: a KDE heatmap of the 64 posterior decodes, the 15-step prior rollout
                 cloud (coloured by step), the head's mean prediction, and the true position for reference.

The agent acts only on its public observation (the evaluator's ``DreamerBatch``); the head and the
privileged positions are read only here, offline, to draw (AGENTS.md §6). The head is an MSE regressor,
so its decodes estimate a conditional mean: a multimodal belief shows up as samples spread between modes,
not as separate modes.

  pixi run python scripts/viz/minds_eye.py record --agent runs/smoke_gpu/ours/seeker/latest.pt \\
      --dreamer-configs hideseek ours smoke_gpu --role seeker --opponent scripted_medium --seed 10000 \\
      --out runs/smoke_gpu/ours/seeker/minds_eye/ep10000.npz --render
  pixi run python scripts/viz/minds_eye.py render --traj runs/.../ep10000.npz --still 60

Outputs belong under runs/ (untracked).
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless; must precede pyplot
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from preview_env import COL, cone_polygon, draw_arena  # noqa: E402

from hideseek.env import constants as C  # noqa: E402
from hideseek.env.presets import get_preset  # noqa: E402

POST_SAMPLES = 64  # posterior decodes per frame (panel c heatmap)
IMAG_STEPS = 15  # prior rollout horizon (panel c cloud)
IMAG_CLOUD = 16  # prior rollout samples
KDE_BW_M = 0.6  # m: Gaussian kernel bandwidth of the heatmap
KDE_CELL_M = 0.1  # m: heatmap grid cell
TRAIL_STEPS = 20  # steps of trajectory drawn behind each agent
FPS = 10
H = C.ARENA_HALF


# ----------------------------------------------------------------------------------------------
# record
# ----------------------------------------------------------------------------------------------
def preset_of_seed(seed: int) -> str:
    """Preset of an evaluation seed (AGENTS.md §8: 100 seeds per preset from 10_000); A for others."""
    k = (seed - 10_000) // 100
    return C.PRESET_NAMES[k] if 0 <= k < len(C.PRESET_NAMES) else C.PRESET_NAMES[0]


def _clouds(agent: Any, batch: Any, hist: list, n_obs: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Head decodes (normalized) for every acted step: posterior samples, prior rollouts, mean."""
    import torch

    wm = agent._wm
    dyn, head = wm.dynamics, wm.heads["opponent"]
    T = len(hist)
    post = np.full((n_obs, POST_SAMPLES, 2), np.nan, np.float32)
    imag = np.full((n_obs, IMAG_STEPS, IMAG_CLOUD, 2), np.nan, np.float32)
    mean = np.full((n_obs, 2), np.nan, np.float32)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(torch.randint(2**31 - 1, (1,), generator=gen)))
        for t in range(T):
            latent, _ = hist[t]
            mean[t] = head(batch._head_input(latent)).cpu().numpy()[0]
            z = dyn.get_dist(latent).sample((POST_SAMPLES,))[:, 0]  # (S, ...) samples of q(z | h_t, x_t)
            s = {k: v.repeat_interleave(POST_SAMPLES, 0) for k, v in latent.items()}
            s["stoch"] = z.to(latent["stoch"].dtype)
            post[t] = head(batch._head_input(s)).cpu().numpy()
            state = {k: v.repeat_interleave(IMAG_CLOUD, 0) for k, v in latent.items()}
            for k in range(1, IMAG_STEPS + 1):
                if t + k - 1 >= T:
                    break
                act = hist[t + k - 1][1].repeat_interleave(IMAG_CLOUD, 0)
                state = dyn.img_step(state, act, sample=True)
                imag[t, k - 1] = head(batch._head_input(state)).cpu().numpy()
    return post, imag, mean


def record(agent_ckpt: str, role: str, opponent: str, seed: int, dreamer_configs: Sequence[str], out: pathlib.Path,
           preset: Optional[str] = None, device: str = "cuda:0", dreamer_overrides: Optional[dict] = None) -> pathlib.Path:
    """Play one episode (mode actions) and save its trajectory and head decodes to ``out`` (.npz)."""
    import torch

    from hideseek.bots.view import make_bot_view
    from hideseek.env.core import HideSeekCore
    from hideseek.eval.evaluate import episode_rngs, make_policy

    r = C.ROLE_NAMES.index(role)
    preset = preset or preset_of_seed(seed)
    pols = [None, None]
    pols[r] = make_policy(f"dreamer:{agent_ckpt}", r, dreamer_configs=dreamer_configs, device=device,
                          dreamer_overrides=dreamer_overrides)
    pols[1 - r] = make_policy(opponent, 1 - r, device=device)
    if not getattr(pols[r], "has_probe", False):
        raise SystemExit(f"{agent_ckpt} has no opponent head (aux_mode off?)")
    core_seed, rs, rh = episode_rngs(seed)
    rngs = (rs, rh)
    core = HideSeekCore()
    core.reset(seed=core_seed, preset=preset)
    torch.manual_seed(seed)
    for i, p in enumerate(pols):
        p.reset(1)
        p.begin_episode(0, rngs[i])
    poses, vis, opp_true = [], [], []
    tag1 = tag2 = None
    first = True
    while True:
        poses.append([core.own_pose(0), core.own_pose(1)])
        flat = [core.observe_flat(k) for k in (0, 1)]
        vis.append([flat[0][24] > 0.5, flat[1][24] > 0.5])
        opp_true.append(core.privileged(r)["priv_opp_pos"])  # drawing only
        acts = []
        for k, p in enumerate(pols):
            views = [make_bot_view(core, k, rngs[k])] if p.needs_views else None
            acts.append(int(p.act(flat[k][None], np.array([first]), views)[0]))
        first = False
        res = core.step(acts[0], acts[1])
        if res.info["tag1"]:
            tag1 = core.t
        if res.info["tag2"]:
            tag2 = core.t
        if res.is_last:
            poses.append([core.own_pose(0), core.own_pose(1)])
            vis.append([res.obs[0][24] > 0.5, res.obs[1][24] > 0.5])
            opp_true.append(core.privileged(r)["priv_opp_pos"])
            break
    post, imag, mean = _clouds(pols[r].agent, pols[r], pols[r]._hist[0], len(poses), seed)
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, preset=preset, seed=seed, role=role, agent=str(agent_ckpt), opponent=opponent,
        poses=np.asarray(poses, np.float32), vis=np.asarray(vis, bool),
        opp_true=np.asarray(opp_true, np.float32) * C.POS_NORM,
        tag1=-1 if tag1 is None else tag1, tag2=-1 if tag2 is None else tag2,
        post=post * C.POS_NORM, imag=imag * C.POS_NORM, mean=mean * C.POS_NORM,
    )
    return out


# ----------------------------------------------------------------------------------------------
# render
# ----------------------------------------------------------------------------------------------
def load_traj(path: pathlib.Path) -> dict:
    """A recorded trajectory as plain Python / NumPy values (positions in m)."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    for k in ("preset", "role", "agent", "opponent"):
        d[k] = str(d[k])
    for k in ("seed", "tag1", "tag2"):
        d[k] = int(d[k])
    return d


_GX = np.arange(-H, H + 1e-9, KDE_CELL_M)
_GXX, _GYY = np.meshgrid(_GX, _GX)


def kde(points: np.ndarray, bw: float = KDE_BW_M) -> np.ndarray:
    """Gaussian KDE (density per m², grid of ``KDE_CELL_M`` over the arena) of (N, 2) points in m."""
    pts = points[np.isfinite(points).all(-1)]
    if len(pts) == 0:
        return np.zeros_like(_GXX)
    d2 = (_GXX[..., None] - pts[:, 0]) ** 2 + (_GYY[..., None] - pts[:, 1]) ** 2
    return np.exp(-0.5 * d2 / bw**2).sum(-1) / (2 * math.pi * bw**2 * len(pts))


def _agent(ax, preset, pose, role: int, cone: bool = True, alpha: float = 1.0) -> None:
    x, y, th = (float(v) for v in pose)
    c = COL[role]
    if cone:
        ax.add_patch(Polygon(cone_polygon(preset, x, y, th, C.CONE_DEG[role]), fc=c, alpha=0.12 * alpha, ec="none"))
        ax.add_patch(Circle((x, y), C.RING_RADIUS[role], fill=False, ls="--", lw=1, ec=c, alpha=0.7 * alpha))
    ax.add_patch(Circle((x, y), C.AGENT_RADIUS, fc=c, ec="black", lw=0.8, alpha=alpha, zorder=5))
    ax.arrow(x, y, 0.8 * math.cos(th), 0.8 * math.sin(th), width=0.06, color="black", alpha=alpha, zorder=6)


def _trail(ax, poses: np.ndarray, t: int, role: int) -> None:
    seg = poses[max(0, t - TRAIL_STEPS) : t + 1, role, :2]
    ax.plot(seg[:, 0], seg[:, 1], color=COL[role], lw=1.2, alpha=0.6)


def draw_frame(fig, axes, d: dict, t: int) -> None:
    """Draw observation step ``t`` of trajectory ``d`` into the three axes."""
    preset = get_preset(d["preset"])
    r = C.ROLE_NAMES.index(d["role"])
    o = 1 - r
    poses, vis = d["poses"], d["vis"]
    for ax in axes:
        ax.clear()
        draw_arena(ax, preset)
    phase = "prep" if t < C.PREP_STEPS else "pursuit"
    tags = [f"tag {i}" for i, tt in ((1, d["tag1"]), (2, d["tag2"])) if 0 <= tt <= t]
    fig.suptitle(f"{d['role']} agent vs {d['opponent']} | preset {d['preset']} seed {d['seed']} | "
                 f"t = {t} ({phase}) | opponent {'VISIBLE' if vis[t, r] else 'hidden'}"
                 + (" | " + ", ".join(tags) if tags else ""), fontsize=11)
    # (a) ground truth
    ax = axes[0]
    for k in (0, 1):
        _trail(ax, poses, t, k)
        _agent(ax, preset, poses[t, k], k)
    ax.set_title("(a) ground truth")
    # (b) the agent's own view
    ax = axes[1]
    _trail(ax, poses, t, r)
    _agent(ax, preset, poses[t, r], r)
    seen = np.flatnonzero(vis[: t + 1, r])
    if vis[t, r]:
        _agent(ax, preset, poses[t, o], o, cone=False)
    elif len(seen):
        lx, ly = poses[seen[-1], o, :2]
        ax.add_patch(Circle((lx, ly), C.AGENT_RADIUS, fill=False, ls=":", lw=1.5, ec=COL[o], zorder=5))
        ax.text(lx, ly + 0.7, f"last seen t={seen[-1]}", ha="center", fontsize=7, color=COL[o])
    ax.set_title(f"(b) {d['role']}'s view")
    # (c) the imagined opponent
    ax = axes[2]
    dens = kde(d["post"][t])
    if dens.max() > 0:  # transparent below 3% of the peak, under the walls
        shown = np.ma.masked_less(dens, 0.03 * dens.max())
        ax.imshow(shown, origin="lower", extent=(-H, H, -H, H), cmap="magma_r", alpha=0.8,
                  vmin=0, vmax=dens.max(), zorder=0.5, interpolation="bilinear")
        ax.set_xlim(-H - 0.3, H + 0.3)
        ax.set_ylim(-H - 0.3, H + 0.3)
    cloud = d["imag"][t]  # (k, sample, 2)
    ok = np.isfinite(cloud).all(-1)
    if ok.any():
        ks = np.broadcast_to(np.arange(1, IMAG_STEPS + 1)[:, None], ok.shape)[ok]
        ax.scatter(cloud[ok][:, 0], cloud[ok][:, 1], c=ks, cmap="viridis", vmin=1, vmax=IMAG_STEPS, s=6,
                   alpha=0.6, lw=0, zorder=3)
    _agent(ax, preset, poses[t, r], r, alpha=0.6)
    if np.isfinite(d["mean"][t]).all():
        ax.plot(*d["mean"][t], "P", ms=9, mfc="white", mec="black", zorder=7, label="head mean")
    ax.plot(*d["opp_true"][t], "x", ms=9, mew=2, color=COL[o], zorder=8, label="true (reference)")
    ax.legend(loc="lower right", fontsize=7, framealpha=0.8)
    ax.set_title(f"(c) imagined opponent: {POST_SAMPLES} posterior decodes + {IMAG_STEPS}-step prior cloud", fontsize=9)


def render(traj: pathlib.Path, out: Optional[pathlib.Path] = None, fps: int = FPS, still: Optional[int] = None,
           frames: Optional[tuple[int, int]] = None) -> pathlib.Path:
    """Render a recorded trajectory to a video (mp4, or gif if ffmpeg is unavailable) or one PNG frame."""
    from matplotlib import animation

    d = load_traj(traj)
    n = len(d["poses"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), dpi=80)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.86, wspace=0.04)
    if still is not None:
        out = pathlib.Path(out or traj.with_name(f"{traj.stem}_t{still:03d}.png"))
        draw_frame(fig, axes, d, min(max(still, 0), n - 1))
        fig.savefig(out, dpi=120)
        plt.close(fig)
        return out
    lo, hi = frames or (0, n)
    out = pathlib.Path(out or traj.with_suffix(".mp4"))
    writer: Any
    if out.suffix == ".mp4":
        try:
            import imageio_ffmpeg

            matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
            writer = animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
        except Exception:  # noqa: BLE001 - no ffmpeg: fall back to a gif
            out = out.with_suffix(".gif")
    if out.suffix == ".gif":
        writer = animation.PillowWriter(fps=fps)
    with writer.saving(fig, str(out), dpi=80):
        for t in range(lo, min(hi, n)):
            draw_frame(fig, axes, d, t)
            writer.grab_frame()
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record", help="play one episode and save trajectory + head decodes (.npz)")
    rec.add_argument("--agent", required=True, help="NM512 checkpoint with an opponent head")
    rec.add_argument("--dreamer-configs", nargs="+", default=["hideseek", "ours"])
    rec.add_argument("--role", choices=C.ROLE_NAMES, default="seeker")
    rec.add_argument("--opponent", default="scripted_medium", help="policy spec for the other role")
    rec.add_argument("--seed", type=int, default=10_000, help="evaluation seed (decides the preset)")
    rec.add_argument("--preset", choices=C.PRESET_NAMES, default=None)
    rec.add_argument("--device", default="cuda:0")
    rec.add_argument("--out", type=pathlib.Path, required=True)
    rec.add_argument("--render", action="store_true", help="also render the video next to the .npz")
    ren = sub.add_parser("render", help="draw a recorded trajectory")
    ren.add_argument("--traj", type=pathlib.Path, required=True)
    ren.add_argument("--out", type=pathlib.Path, default=None)
    ren.add_argument("--fps", type=int, default=FPS)
    ren.add_argument("--still", type=int, default=None, help="write only this step as a PNG")
    ren.add_argument("--frames", type=int, nargs=2, default=None, metavar=("FROM", "TO"))
    a = ap.parse_args(argv)
    if a.cmd == "record":
        path = record(a.agent, a.role, a.opponent, a.seed, a.dreamer_configs, a.out, a.preset, a.device)
        print(f"wrote {path}")
        if a.render:
            print(f"wrote {render(path)}")
    else:
        print(f"wrote {render(a.traj, a.out, a.fps, a.still, tuple(a.frames) if a.frames else None)}")


if __name__ == "__main__":
    main()
