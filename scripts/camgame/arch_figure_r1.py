"""Architecture figure of the final paper as an editable SVG (Figma was not available to this session), exported to a
vector PDF with headless Chrome. Three panels: (A) the forward computation of one real step, (B) world-model training:
which loss updates which part, with the baseline's stop-gradient, (C) actor and critic training in imagination with
the world model fixed. Arrow kinds (legend): forward computation (solid), training labels (dashed magenta, never an
input), gradients (dotted orange). No path runs from a training label to the actor.

    python scripts/camgame/arch_figure_r1.py      # writes figures/fig_architecture.svg and .pdf (+ .png preview)
"""

from __future__ import annotations

import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "CMSC848X_Final_Project/figures/fig_architecture"
W, H = 1400, 736
FS = 19  # box text (units); 1400 units = 7 in, so 19 units = 6.8 pt
COL = {"in": ("#eef0f2", "#6c757d"), "wm": ("#dfeafb", "#2b5797"), "head": ("#efe6fb", "#6f42c1"),
       "pol": ("#e1f3e6", "#1e7b3e"), "lab": ("#ffffff", "#c2185b"), "note": ("#fff8e6", "#b07d1a"),
       "loss": ("#fff1e6", "#e8590c"), "calc": ("#f1f1f1", "#555555")}
parts: list[str] = []
DY = 0  # vertical offset of the lane being drawn


ASSETS = ROOT / "CMSC848X_Final_Project/figures/arch_assets"  # real images (scripts/camgame/arch_figure_assets.py)


def img(x, y, w, h, name, border=True):
    import base64

    b64 = base64.b64encode((ASSETS / name).read_bytes()).decode()
    parts.append(f'<image x="{x}" y="{y + DY}" width="{w}" height="{h}" href="data:image/png;base64,{b64}" '
                 f'preserveAspectRatio="none" style="image-rendering:pixelated"/>')
    if border:
        parts.append(f'<rect x="{x}" y="{y + DY}" width="{w}" height="{h}" fill="none" stroke="#555" stroke-width="1"/>')


def icon(kind, cx, cy, s=1.0):
    """Small drawn icons (about 30 x 30 units at s = 1) centred at (cx, cy)."""
    Y = cy + DY
    g = []
    if kind == "pose":
        g += [f'<circle cx="{cx}" cy="{Y}" r="{8 * s}" fill="#2f6fd6"/>',
              f'<path d="M{cx},{Y} L{cx + 15 * s},{Y - 9 * s}" stroke="#1f1f1f" stroke-width="2.4" marker-end="url(#ah)"/>']
    elif kind == "clock":
        g += [f'<circle cx="{cx}" cy="{Y}" r="{12 * s}" fill="white" stroke="#1f1f1f" stroke-width="2"/>',
              f'<path d="M{cx},{Y} L{cx},{Y - 8 * s} M{cx},{Y} L{cx + 6 * s},{Y + 3 * s}" stroke="#1f1f1f" stroke-width="2"/>']
    elif kind == "tag":
        g += [f'<circle cx="{cx - 6 * s}" cy="{Y + 2 * s}" r="{8 * s}" fill="#d9372b"/>',
              f'<circle cx="{cx + 7 * s}" cy="{Y + 2 * s}" r="{8 * s}" fill="#2f6fd6"/>',
              f'<path d="M{cx},{Y - 15 * s} l2.5,5 5.5,0.8 -4,3.9 1,5.5 -5,-2.6 -5,2.6 1,-5.5 -4,-3.9 5.5,-0.8z" fill="#f2b705" stroke="#8a6400" stroke-width="0.8"/>']
    elif kind == "eye":
        g += [f'<path d="M{cx - 14 * s},{Y} Q{cx},{Y - 12 * s} {cx + 14 * s},{Y} Q{cx},{Y + 12 * s} {cx - 14 * s},{Y}z" fill="white" stroke="#1f1f1f" stroke-width="1.8"/>',
              f'<circle cx="{cx}" cy="{Y}" r="{4.5 * s}" fill="#d9372b"/>']
    elif kind == "path":
        for i in range(3):
            for j in range(3):
                on = (i, j) in ((0, 0), (1, 0), (1, 1), (2, 1))
                g.append(f'<rect x="{cx - 13 * s + 9 * i * s}" y="{Y - 13 * s + 9 * j * s}" width="{8 * s}" height="{8 * s}" '
                         f'fill="{"#9bd19b" if on else "white"}" stroke="#777" stroke-width="0.8"/>')
        g.append(f'<path d="M{cx - 9 * s},{Y - 9 * s} L{cx},{Y - 9 * s} L{cx},{Y} L{cx + 9 * s},{Y}" fill="none" stroke="#1f1f1f" stroke-width="1.8"/>')
    elif kind == "value":
        g += [f'<path d="M{cx - 13 * s},{Y + 11 * s} L{cx - 13 * s},{Y - 12 * s} M{cx - 13 * s},{Y + 11 * s} L{cx + 13 * s},{Y + 11 * s}" stroke="#1f1f1f" stroke-width="1.5"/>',
              f'<path d="M{cx - 11 * s},{Y + 6 * s} L{cx - 4 * s},{Y + 2 * s} L{cx + 2 * s},{Y - 4 * s} L{cx + 11 * s},{Y - 9 * s}" fill="none" stroke="#1e7b3e" stroke-width="2.2"/>']
    elif kind == "pin":
        g += [f'<path d="M{cx},{Y + 13 * s} C{cx - 12 * s},{Y - 2 * s} {cx - 8 * s},{Y - 13 * s} {cx},{Y - 13 * s} C{cx + 8 * s},{Y - 13 * s} {cx + 12 * s},{Y - 2 * s} {cx},{Y + 13 * s}z" fill="#c2185b"/>',
              f'<circle cx="{cx}" cy="{Y - 5 * s}" r="{3.5 * s}" fill="white"/>']
    parts.extend(g)


def box(x, y, w, h, lines, kind, bold=False, dashed=False, fs=FS, left=0):
    """A box with centred text; ``left`` > 0 reserves that many units on the left for an image or icon."""
    fill, stroke = COL[kind]
    dash = ' stroke-dasharray="7 5"' if dashed else ""
    sw = 2.4 if bold else 1.6
    parts.append(f'<rect x="{x}" y="{y + DY}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
    n = len(lines)
    for i, ln in enumerate(lines):
        ty = y + h / 2 + (i - (n - 1) / 2) * (fs * 1.18) + fs * 0.35
        weight = ' font-weight="bold"' if (bold and i == 0) else ""
        parts.append(f'<text x="{x + left + (w - left) / 2}" y="{ty + DY:.1f}" font-size="{fs}" text-anchor="middle"{weight}>{ln}</text>')


ARROW = {"fwd": ("#3b3b3b", "", "ah", 1.8), "lab": ("#c2185b", ' stroke-dasharray="7 5"', "ah_lab", 1.8),
         "grad": ("#e8590c", ' stroke-dasharray="2.5 4" stroke-linecap="round"', "ah_grad", 2.4)}


def arrow(pts, kind="fwd", text=None, tx=None, ty=None, anchor="middle", label=False, head=True):
    kind = "lab" if label else kind
    col, dash, mk, sw = ARROW[kind]
    d = "M" + " L".join(f"{x},{y + DY}" for x, y in pts)
    end = f' marker-end="url(#{mk})"' if head else ""
    parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}"{dash}{end}/>')
    if text:
        parts.append(f'<text x="{tx}" y="{ty + DY}" font-size="{FS - 2}" text-anchor="{anchor}" fill="{col}" font-style="italic">{text}</text>')


def stop(x, y, vertical=True):
    """Stop-gradient marker: two short bars across a path at (x, y)."""
    for o in (-4, 4):
        if vertical:
            parts.append(f'<line x1="{x + o}" y1="{y - 10 + DY}" x2="{x + o}" y2="{y + 10 + DY}" stroke="#1f1f1f" stroke-width="2.6"/>')
        else:
            parts.append(f'<line x1="{x - 10}" y1="{y + o + DY}" x2="{x + 10}" y2="{y + o + DY}" stroke="#1f1f1f" stroke-width="2.6"/>')


def text(x, y, t, size=None, anchor="start", col="#3b3b3b", italic=False):
    st = ' font-style="italic"' if italic else ""
    parts.append(f'<text x="{x}" y="{y + DY}" font-size="{size or FS - 1}" text-anchor="{anchor}" fill="{col}"{st}>{t}</text>')


def heat(x, y, n=4, c=13):
    vals = [[0.1, 0.2, 0.15, 0.05], [0.2, 0.9, 0.5, 0.1], [0.1, 0.5, 0.3, 0.05], [0.05, 0.1, 0.05, 0.02]]
    for j in range(n):
        for i in range(n):
            v = vals[j][i]
            r, g, b = int(68 + v * (253 - 68)), int(1 + v * (231 - 1)), int(84 + v * (37 - 84))
            parts.append(f'<rect x="{x + i * c}" y="{y + j * c + DY}" width="{c - 1}" height="{c - 1}" fill="rgb({r},{g},{b})"/>')


def lane(x, y, w, h, title):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="none" stroke="#c8c8c8" stroke-width="1.2"/>')
    parts.append(f'<text x="{x + 16}" y="{y + 28}" font-size="{FS + 2}" font-weight="bold">{title}</text>')


# ---------------- A: one real step (forward computation) ----------------
DY = 0
lane(6, 6, W - 12, 318, "A  One real step: what the agent sees, what the world model computes, what the actor reads")
DY = 10
ins = [("Camera image", "(xₜ), 64×64"), ("Floor plan", "(static map)"), ("Own pose", "x, y, heading"), ("Clock", "time, freeze")]
for k, (a, b) in enumerate(ins):
    yk = 52 + k * 56
    box(22, yk, 168, 48, [a, b], "in", fs=FS - 2, left=46)
    arrow([(190, 76 + k * 56), (212, 76 + k * 56)])
img(27, 56, 40, 40, "camera.png")
img(27, 112, 40, 40, "map.png")
icon("pose", 44, 188)
icon("clock", 47, 244)
box(214, 52, 120, 216, ["Encoder", "CNN on", "image + map,", "MLP on", "pose + clock"], "wm", bold=True)
box(372, 52, 180, 80, ["Posterior (zₜ)", "32×32 categorical"], "wm", bold=True)
box(372, 160, 180, 66, ["Sequence model", "(hₜ), GRU 512"], "wm", bold=True)
box(372, 250, 180, 44, ["previous action, state"], "in", fs=FS - 2)
arrow([(462, 250), (462, 228)])
arrow([(334, 92), (370, 92)])
arrow([(462, 160), (462, 134)])
box(600, 110, 140, 72, ["Latent state", "(sₜ = [hₜ, zₜ])"], "wm", bold=True)
arrow([(552, 92), (572, 92), (572, 130), (598, 130)])
arrow([(552, 193), (572, 193), (572, 162), (598, 162)])
hx = 790
box(hx, 52, 232, 44, ["Decoder: reconstructs", "image, pose, clock"], "head", fs=FS - 3, left=40)
img(hx + 6, 56, 34, 34, "camera.png")
box(hx, 104, 232, 44, ["Predicted reward (r̂ₜ):", "tags; and continuation"], "head", fs=FS - 3, left=40)
icon("tag", hx + 22, 128, 0.85)
box(hx, 156, 232, 44, ["Exposure: P(this agent is", "in the opponent's view)"], "head", fs=FS - 3, left=40)
icon("eye", hx + 22, 178, 0.9)
box(hx, 208, 232, 56, ["Opponent belief (bₜ)", "over 0.5 m map cells"], "head", bold=True, fs=FS - 1)
for yy in (74, 126, 178, 236):
    arrow([(740, 146), (764, 146), (764, yy), (788, yy)])
img(1036, 206, 60, 60, "belief.png")
arrow([(1022, 236), (1034, 236)])
box(1112, 198, 130, 76, ["Grid encoder", "(CNN over bₜ)"], "pol")
arrow([(1096, 236), (1110, 236)])
box(1270, 198, 114, 76, ["Actor", "π(aₜ | sₜ, bₜ)"], "pol", bold=True)
arrow([(1242, 236), (1268, 236)])
arrow([(670, 110), (670, 38), (1327, 38), (1327, 196)], text="latent state sₜ", tx=1000, ty=32)
arrow([(1327, 274), (1327, 296)])
text(1384, 312, "action aₜ to the game", anchor="end", italic=True)
text(600, 304, "Baseline: the actor reads a uniform grid over walkable cells instead of bₜ.", size=FS - 3)

# ---------------- B: world-model training ----------------
DY = 0
y0 = 334
lane(6, y0, 640, 356, "B  World-model training on replayed rounds")
DY = y0
parts.append(f'<rect x="16" y="{DY + 42}" width="514" height="176" rx="10" fill="none" stroke="#2b5797" stroke-width="1.2" stroke-dasharray="3 3"/>')
text(26, 60, "World model", size=FS - 3, col="#2b5797")
box(26, 70, 150, 84, ["Encoder,", "sequence model,", "posterior"], "wm", fs=FS - 1)
box(200, 82, 100, 60, ["Latent", "state (sₜ)"], "wm", bold=True, fs=FS - 1)
arrow([(176, 112), (198, 112)])
box(340, 62, 180, 68, ["Prediction heads:", "decoder, reward,", "continue, exposure"], "head", fs=FS - 2)
box(340, 150, 180, 56, ["Opponent belief", "head (bₜ)"], "head", bold=True, fs=FS - 1)
arrow([(300, 96), (338, 96)])
arrow([(282, 142), (282, 162), (338, 162)])
arrow([(340, 194), (262, 194), (262, 144)], kind="grad")
stop(306, 194)
text(306, 214, "ours only", size=FS - 4, anchor="middle", col="#e8590c", italic=True)
box(26, 238, 300, 52, ["World-model losses: reconstruction,", "reward, continue, exposure, KL"], "loss", fs=FS - 3)
box(340, 238, 180, 52, ["Opponent-position", "loss (cross-entropy)"], "loss", fs=FS - 2)
arrow([(176, 238), (176, 220)], kind="grad")
arrow([(430, 238), (430, 208)], kind="grad")
box(150, 306, 212, 36, ["visibility flag (label)"], "lab", dashed=True, fs=FS - 3, left=34)
icon("eye", 172, 324, 0.7)
arrow([(264, 306), (264, 292)], label=True)
box(376, 306, 230, 36, ["true opponent cell (label)"], "lab", dashed=True, fs=FS - 3, left=30)
icon("pin", 396, 324, 0.7)
arrow([(450, 306), (450, 292)], label=True)
box(540, 62, 96, 144, ["Baseline:", "the belief", "head is a", "probe; its", "loss stops", "at ‖"], "note", fs=FS - 4)

# ---------------- C: imagination (actor and critic training) ----------------
DY = 0
lane(658, y0, 736, 356, "C  Actor and critic training in imagination")
DY = y0
box(672, 80, 106, 64, ["Start: sₜ, bₜ", "from replay"], "wm", fs=FS - 3)
box(796, 80, 50, 64, ["ŝ₀"], "wm", bold=True)
box(864, 80, 64, 64, ["Actor"], "pol", fs=FS - 2)
box(946, 80, 100, 64, ["World model", "(fixed, no", "gradient)"], "wm", fs=FS - 4)
box(1064, 80, 50, 64, ["ŝ₁"], "wm", bold=True)
text(1128, 118, "…", size=FS + 4, anchor="middle")
box(1144, 80, 56, 64, ["ŝ₁₅"], "wm", bold=True)
arrow([(778, 112), (794, 112)])
arrow([(846, 112), (862, 112)])
arrow([(928, 112), (944, 112)], text="â", tx=936, ty=104)
arrow([(1046, 112), (1062, 112)])
box(796, 170, 404, 38, ["Predicted reward (r̂, learned): tags;", "Hider: − exposure penalty"], "head", fs=FS - 5, left=36)
icon("tag", 816, 191, 0.75)
box(796, 218, 404, 38, ["Seeker exploration bonus, computed", "from its imagined own motion"], "calc", fs=FS - 5, left=36)
icon("path", 816, 237, 0.75)
box(796, 266, 404, 38, ["Critic value V(ŝ):", "expected future return"], "pol", fs=FS - 5, left=36)
icon("value", 816, 285, 0.75)
for xx in (821, 1089, 1172):
    arrow([(xx, 144), (xx, 168)])
box(1222, 70, 160, 56, ["Actor update"], "pol", bold=True, fs=FS - 1)
box(1222, 160, 160, 56, ["Return targets", "(λ-returns)"], "pol", fs=FS - 2)
box(1222, 250, 160, 56, ["Critic update"], "pol", bold=True, fs=FS - 1)
arrow([(1200, 189), (1220, 189)])
arrow([(1200, 237), (1211, 237), (1211, 196)], head=False)
arrow([(1200, 285), (1211, 285), (1211, 237)], head=False)
arrow([(1302, 160), (1302, 128)])
arrow([(1302, 216), (1302, 248)])
arrow([(1222, 80), (1212, 80), (1212, 62), (896, 62), (896, 78)], kind="grad")
arrow([(1302, 306), (1302, 326), (998, 326), (998, 306)], kind="grad")

# ---------------- legend ----------------
DY = 0
ly = 712
def leg(x, kind, label):
    arrow([(x, ly), (x + 46, ly)], kind=kind)
    text(x + 56, ly + 6, label, size=FS - 2)
leg(22, "fwd", "forward computation")
leg(262, "lab", "training label from the simulator (never an input)")
leg(722, "grad", "gradient: this loss updates that part")
stop(1098, ly, vertical=True)
text(1112, ly + 6, "stop-gradient", size=FS - 2)
parts.append(f'<rect x="1250" y="{ly - 12}" width="30" height="24" rx="5" fill="{COL["calc"][0]}" stroke="{COL["calc"][1]}" stroke-width="1.6"/>')
text(1288, ly + 6, "computed", size=FS - 2)

defs = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#3b3b3b"/></marker>'
        '<marker id="ah_lab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#c2185b"/></marker>'
        '<marker id="ah_grad" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" fill="#e8590c"/></marker></defs>')
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="Helvetica, Arial, sans-serif" fill="#1f1f1f">{defs}<rect width="{W}" height="{H}" fill="white"/>'
       + "".join(parts) + "</svg>")


def main() -> None:
    OUT.with_suffix(".svg").write_text(svg)
    html = (f'<html><head><style>@page {{ size: {W / 200}in {H / 200}in; margin: 0 }} body {{ margin: 0 }}'
            f'svg {{ width: {W / 200}in; height: {H / 200}in; display: block }}</style></head><body>{svg}</body></html>')
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "a.html"
        p.write_text(html, encoding="utf-8")
        subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={OUT.with_suffix('.pdf')}", p.as_uri()], check=True, capture_output=True)
        subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", f"--window-size={W},{H}",
                        f"--screenshot={OUT.with_suffix('.png')}", p.with_name("b.html").as_uri()
                        if False else OUT.with_suffix(".svg").as_uri()], check=True, capture_output=True)
    print(OUT.with_suffix(".svg"), OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
