"""Presentation video: the Seeker's first-person view next to a mini-map with its belief about the hidden Hider.

Input: rounds recorded by ``scripts/camgame/play_round.py`` with a learned agent in ``--role`` (its belief, exactly as
its actor read it, is stored as ``belief_<role>``). Encounters: the Hider in the Seeker's camera for at least ``--min-view``
steps, then out of it for at least ``--min-hidden`` steps, with no tag in the clip and the opponent walking at least
``--min-move`` m after the loss within the clip. Every encounter is scored by the
mean distance from the belief's expected position to the Hider's true position over the hidden steps; ``--pick best``
renders the lowest score (an illustrative example, labelled as selected in the video), ``--pick median`` a typical
one. All candidates and their scores go to ``<out>.json``.

Frame (1280 x 720): left, the Seeker's view rendered at high resolution from its recorded pose, with the actual
64 x 64 network input as an inset; right, the map with the belief as its 50% and 90% highest-probability regions (as
on the project page and in the browser game), the Seeker and its field of view, and the Hider's true position (shown
to the viewer only). Poses are interpolated between the 0.2 s game steps for smooth motion; the belief changes once
per step. Real time.

    python scripts/camgame/demo_video.py --rounds runs/camgame/demo_video --out runs/camgame/demo_video/seeker_belief.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from hideseek.camgame import constants as C  # noqa: E402
from hideseek.camgame.grid import cell_centers  # noqa: E402

W, H = 1280, 720
FP = 530  # first-person panel side (px)
MP = 530  # map panel side (px)
FPX, FPY, MX, MY = 60, 130, 690, 130
BEL = (192, 38, 211)
COLS = ((230, 46, 31), (31, 89, 242))  # Seeker red, Hider blue
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def encounters(rec: dict, min_view: int, min_hidden: int, me: int = C.SEEKER) -> list[tuple[int, int, int]]:
    """(start of the in-view run, first hidden step, end of the hidden run) of each qualifying encounter of ``me``."""
    iv = rec["in_view"][:, me].astype(bool)
    tag = rec["tag"].astype(bool)
    T = len(iv)
    out, t = [], 1
    while t < T:
        if iv[t - 1] and not iv[t]:
            s = t - 1
            while s > 0 and iv[s - 1]:
                s -= 1
            e = t
            while e < T and not iv[e]:
                e += 1
            if t - s >= min_view and e - t >= min_hidden and not tag[s:t + min_hidden].any():
                out.append((s, t, e))
            t = e
        t += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-view", type=int, default=10, help="steps in view before the loss (10 = 2 s)")
    ap.add_argument("--min-hidden", type=int, default=25, help="steps hidden after the loss (25 = 5 s)")
    ap.add_argument("--role", choices=C.ROLE_NAMES, default="seeker", help="whose view and belief to show")
    ap.add_argument("--before", type=int, default=30, help="steps shown before the loss of sight (30 = 6 s)")
    ap.add_argument("--length", type=int, default=75, help="steps in the clip (75 = 15 s)")
    ap.add_argument("--min-move", type=float, default=5.0, help="m the opponent must walk after the loss, within the clip")
    ap.add_argument("--pick", choices=("best", "median"), default="best")
    ap.add_argument("--sub", type=int, default=6, help="frames per 0.2 s step (6 -> 30 fps)")
    a = ap.parse_args()

    from PIL import Image, ImageDraw, ImageFont

    from hideseek.camgame.camera import Camera, Opponent, make_scene, ray_walls
    from hideseek.camgame.layouts import get_layout
    from hideseek.camgame.maps import display_name

    cen = cell_centers()
    ME = C.ROLE_NAMES.index(a.role)
    OP = 1 - ME
    me_name, op_name = ("Seeker", "Hider") if ME == C.SEEKER else ("Hider", "Seeker")
    bkey = f"belief_{a.role}"
    cands = []
    for f in sorted(pathlib.Path(ROOT / a.rounds).glob("round_*.npz")):
        d = np.load(f)
        rec = {k: d[k] for k in d.files}
        hp = rec["pose"][:, OP, :2]
        for s, t, e in encounters(rec, a.min_view, a.min_hidden, ME):
            if t - a.before < 0 or t - a.before + a.length > len(rec["tag"]):
                continue
            after = a.length - a.before
            if rec["tag"][t - a.before:t + after].any():
                continue
            path = float(np.linalg.norm(np.diff(hp[t:t + after], axis=0), axis=1).sum())
            if path < a.min_move:  # an opponent that stays put (e.g. a Seeker frozen after a tag) makes tracking trivial
                continue
            hid = range(t, t + a.min_hidden)
            err = [float(np.linalg.norm(rec[bkey][k] @ cen - hp[k])) for k in hid]
            vis = [float(np.linalg.norm(rec[bkey][k] @ cen - hp[k])) for k in range(s, t)]
            cands.append({"round": str(f.relative_to(ROOT)), "seen_from": s, "lost_at": t, "hidden_until": e,
                          "visible_err_m": round(float(np.mean(vis)), 2), "hidden_err_m": round(float(np.mean(err)), 2)})
    assert cands, "no qualifying encounter"
    order = sorted(cands, key=lambda c: c["hidden_err_m"])
    pick = order[0] if a.pick == "best" else order[len(order) // 2]
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(str(out) + ".json").write_text(json.dumps({"pick": a.pick, "chosen": pick, "candidates": cands,
                                                            "rule": __doc__.split("\n\n")[1].replace("\n", " ")}, indent=1))
    print(f"{len(cands)} encounters; chosen {pick}")

    d = np.load(ROOT / pick["round"])
    rec = {k: d[k] for k in d.files}
    lay = str(rec["layout"])
    layout = get_layout(lay)
    scene = make_scene(lay)
    cam = Camera(scene, C.HFOV_DEG[ME], size=FP // 2, supersample=2)
    t0 = pick["lost_at"] - a.before
    t1 = t0 + a.length

    fnt = lambda sz, b=False: ImageFont.truetype(FONTB if b else FONT, sz)
    S = MP / (2 * C.CANVAS_HALF)
    X = lambda v: MX + (v + C.CANVAS_HALF) * S
    Y = lambda v: MY + (C.CANVAS_HALF - v) * S

    # Static map layer.
    base = Image.new("RGB", (W, H), (246, 244, 239))
    dr = ImageDraw.Draw(base)
    dr.rectangle([MX, MY, MX + MP, MY + MP], fill=(241, 238, 230), outline=(180, 180, 180))
    for k, (x0, y0, x1, y1) in enumerate(layout.interior):
        c = tuple(int(235 * v) for v in layout.interior_colors[k])
        dr.rectangle([X(x0), Y(y1), X(x1), Y(y0)], fill=c)
    dr.text((22, 18), f"DreamCatcher: our {me_name}'s belief about where the hidden {op_name} is", font=fnt(26, True), fill=(20, 20, 20))
    dr.text((22, 54), f"Our method (world model with an opponent-belief head), trained {me_name} vs scripted {op_name} · map {display_name(lay)}",
            font=fnt(17), fill=(80, 80, 80))
    dr.text((FPX, FPY + FP + 8), f"The {me_name}'s camera (rendered sharper for viewing)", font=fnt(16), fill=(60, 60, 60))
    lx = MX
    ly = MY + FP + 8
    dr.rectangle([lx, ly + 3, lx + 16, ly + 17], fill=tuple(int(0.38 * c + 0.62 * 241) for c in BEL))
    dr.text((lx + 22, ly), "90% of the belief", font=fnt(14), fill=(60, 60, 60))
    dr.rectangle([lx + 175, ly + 3, lx + 191, ly + 17], fill=tuple(int(0.75 * c + 0.25 * 241) for c in BEL))
    dr.text((lx + 197, ly), "50%", font=fnt(14), fill=(60, 60, 60))
    dr.ellipse([lx + 236, ly + 3, lx + 250, ly + 17], fill=COLS[OP], outline="white", width=2)
    dr.text((lx + 255, ly), f"{op_name}'s true position (not given to the agent)", font=fnt(14), fill=(60, 60, 60))
    if a.pick == "best":
        dr.text((60, H - 28), f"Illustrative example, selected as the clearest of {len(cands)} encounters in "
                f"{len({c['round'] for c in cands})} rounds (rule in {pathlib.Path(a.out).name}.json); on average the belief is less precise.",
                font=fnt(14), fill=(110, 110, 110))

    def lerp_pose(t: int, u: float, role: int) -> tuple[float, float, float]:
        p0, p1 = rec["pose"][t, role], rec["pose"][min(t + 1, len(rec["tag"]) - 1), role]
        dth = math.atan2(math.sin(p1[2] - p0[2]), math.cos(p1[2] - p0[2]))
        return p0[0] + u * (p1[0] - p0[0]), p0[1] + u * (p1[1] - p0[1]), p0[2] + u * dth

    tmp = out.with_suffix(".frames")
    tmp.mkdir(exist_ok=True)
    for old in tmp.glob("*.png"):
        old.unlink()
    n = 0
    half = math.radians(C.HFOV_DEG[ME]) / 2
    for t in range(t0, t1):
        b = rec[bkey][t]
        order_c = np.argsort(-b)
        cum = np.cumsum(b[order_c])
        n50, n90 = int(np.searchsorted(cum, 0.5)) + 1, int(np.searchsorted(cum, 0.9)) + 1
        seen = bool(rec["in_view"][t, ME])
        hidden_for = 0
        if not seen:
            k = t
            while k > 0 and not rec["in_view"][k - 1, ME]:
                k -= 1
            hidden_for = t - k + 1
        for j in range(a.sub):
            u = j / a.sub
            sx, sy, sth = lerp_pose(t, u, ME)
            hx, hy, hth = lerp_pose(t, u, OP)
            img, _, _ = cam.render(sx, sy, sth, Opponent(hx, hy, hth, OP))
            fr = base.copy()
            fr.paste(Image.fromarray(img).resize((FP, FP), Image.BILINEAR), (FPX, FPY))
            net = Image.fromarray(rec["image"][t, ME]).resize((128, 128), Image.NEAREST)
            fr.paste(net, (FPX + FP - 140, FPY + 12))
            dr = ImageDraw.Draw(fr, "RGBA")
            dr.rectangle([FPX + FP - 141, FPY + 11, FPX + FP - 12, FPY + 140], outline=(255, 255, 255, 255), width=2)
            dr.text((FPX + FP - 140, FPY + 144), "network input 64×64", font=fnt(13), fill=(255, 255, 255, 255),
                    stroke_width=2, stroke_fill=(0, 0, 0, 255))
            # belief regions
            for rank, c in enumerate(order_c[:n90]):
                cx, cy = cen[c]
                col = BEL + ((200,) if rank < n50 else (95,))
                dr.rectangle([X(cx - 0.25), Y(cy + 0.25), X(cx + 0.25), Y(cy - 0.25)], fill=col)
            # Seeker field of view (to the nearest wall) and body
            angs = sth + np.linspace(-half, half, 61)
            tw, _, _ = ray_walls(sx, sy, np.cos(angs), np.sin(angs), scene.rects)
            poly = [(X(sx), Y(sy))] + [(X(sx + dd * math.cos(q)), Y(sy + dd * math.sin(q))) for dd, q in zip(np.minimum(tw, 40), angs)]
            dr.polygon(poly, fill=COLS[ME] + (45,))
            r = C.AGENT_RADIUS * S * 1.3
            dr.ellipse([X(sx) - r, Y(sy) - r, X(sx) + r, Y(sy) + r], fill=COLS[ME] + (255,), outline="white", width=2)
            dr.line([X(sx), Y(sy), X(sx + 1.2 * math.cos(sth)), Y(sy + 1.2 * math.sin(sth))], fill=(20, 20, 20, 255), width=3)
            dr.ellipse([X(hx) - r, Y(hy) - r, X(hx) + r, Y(hy) + r], fill=COLS[OP] + (255,), outline="white", width=2)
            # status banner
            if seen:
                txt, col = f"{op_name} IN VIEW: the belief sits on it", (22, 130, 60, 255)
            else:
                txt, col = f"{op_name} HIDDEN for {hidden_for * C.DT:.1f} s: the belief spreads", (196, 110, 0, 255)
            dr.rounded_rectangle([MX, MY - 42, MX + MP, MY - 8], radius=6, fill=col)
            dr.text((MX + 12, MY - 35), txt, font=fnt(17, True), fill=(255, 255, 255, 255))
            dr.text((FPX + 10, FPY + 8), f"t = {t * C.DT + u * C.DT:5.1f} s", font=fnt(18, True), fill=(255, 255, 255, 255),
                    stroke_width=2, stroke_fill=(0, 0, 0, 255))
            fr.save(tmp / f"f{n:05d}.png")
            n += 1
    ff = __import__("imageio_ffmpeg").get_ffmpeg_exe()
    fps = a.sub * 5
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "f%05d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(out)], check=True)
    Image.open(tmp / f"f{(pick['lost_at'] - t0) * a.sub + 3 * a.sub:05d}.png").save(out.with_suffix(".still.png"))
    print(out, f"{n} frames, {n / fps:.1f} s")


if __name__ == "__main__":
    main()
