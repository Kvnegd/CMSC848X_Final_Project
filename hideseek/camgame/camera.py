"""First-person RGB cameras for the camera game: an exact ray caster for this arena (pure NumPy).

Every wall and pillar is an axis-aligned box from the floor to ``WALL_HEIGHT``, every agent is a
vertical cylinder, and the cameras are level (no pitch or roll). For such a scene one ray per image
column, cast against the same 2-D rectangles that the movement code collides with, gives an exact
pinhole perspective render: a column's nearest wall and the opponent's cylinder fix which rows they
cover. Movement, occlusion, the hidden visibility labels and both camera poses therefore all come
from one geometry.

The images are rendered at ``SUPERSAMPLE`` x resolution and box-filtered (anti-aliasing), so an
opponent narrower than one output pixel still tints that pixel.

The renderer sits behind :class:`Camera`, so a MuJoCo scene could replace it later without touching
the game (MuJoCo's headless EGL needs a working NVIDIA driver; see docs/CAMGAME.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hideseek.camgame import constants as C
from hideseek.camgame.layouts import get_layout

# Colours (RGB in [0, 1]). The opponent colours are used nowhere else in the scene; wall colours live in layouts.py.
AGENT_COLORS: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (0.90, 0.18, 0.12),  # Seeker: red
    (0.12, 0.35, 0.95),  # Hider: blue
)
_SKY_TOP = np.array([0.66, 0.68, 0.70])  # grey: saturated blue and red belong to the agents only
_SKY_HORIZON = np.array([0.86, 0.86, 0.85])
_FLOOR_NEAR = np.array([0.50, 0.50, 0.47])
_FLOOR_FAR = np.array([0.66, 0.66, 0.64])
_FOG = np.array([0.84, 0.84, 0.83])
_FOG_RANGE = 30.0  # m, e-folding distance of the distance fog
_X_FACE_SHADE = 0.78  # faces whose normal is +-x are darker than +-y faces
_STRIPE = 0.5  # m, width of the alternating brightness stripes along wall faces


@dataclass(frozen=True)
class Scene:
    """Static geometry and colours of one layout.

    Attributes:
        layout: preset name of the floor plan.
        rects: ``float64[R, 4]`` wall rectangles (x0, y0, x1, y1) in metres, interior then perimeter
            (the same list the collision code uses).
        colors: ``float64[R, 3]`` base colour of each wall.
    """

    layout: str
    rects: np.ndarray
    colors: np.ndarray


def make_scene(layout: str = C.LAYOUT) -> Scene:
    """Build the static scene of ``layout`` (layouts.py): every wall rectangle, perimeter included, with its colour."""
    lay = get_layout(layout)
    return Scene(layout=layout, rects=np.array(lay.walls, dtype=np.float64), colors=np.array(lay.colors, dtype=np.float64))


def ray_walls(ox: float, oy: float, dx: np.ndarray, dy: np.ndarray, rects: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest wall hit along each ray from (ox, oy) m with unit directions (dx, dy).

    Returns:
        ``(t, k, x_face)``: distance (m) to the first wall, index of that wall, and whether the hit
        face has a +-x normal. The origin must be outside every rectangle (always true for agents).
    """
    sdx = np.where(np.abs(dx) < 1e-12, 1e-12, dx)
    sdy = np.where(np.abs(dy) < 1e-12, 1e-12, dy)
    tx0 = (rects[None, :, 0] - ox) / sdx[:, None]
    tx1 = (rects[None, :, 2] - ox) / sdx[:, None]
    ty0 = (rects[None, :, 1] - oy) / sdy[:, None]
    ty1 = (rects[None, :, 3] - oy) / sdy[:, None]
    txmin = np.minimum(tx0, tx1)
    tymin = np.minimum(ty0, ty1)
    tenter = np.maximum(txmin, tymin)
    texit = np.minimum(np.maximum(tx0, tx1), np.maximum(ty0, ty1))
    t = np.where((tenter <= texit) & (tenter > 0.0), tenter, np.inf)
    k = np.argmin(t, axis=1)
    rows = np.arange(len(dx))
    return t[rows, k], k, (txmin >= tymin)[rows, k]


def ray_disc(ox: float, oy: float, dx: np.ndarray, dy: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    """Distance (m) along each ray to the front surface of a disc (inf if missed or behind / inside)."""
    px, py = cx - ox, cy - oy
    b = px * dx + py * dy
    c = px * px + py * py - r * r
    disc = b * b - c
    t = b - np.sqrt(np.maximum(disc, 0.0))
    return np.where((disc >= 0.0) & (t > 0.0) & (c > 0.0), t, np.inf)


class Camera:
    """A level pinhole camera rendering ``size`` x ``size`` RGB images of one role's view.

    Args:
        scene: the static scene.
        hfov_deg: horizontal field of view (deg).
        size: output image side (pixels).
        supersample: render at this multiple of ``size`` and box-filter down.
        vfov_deg: vertical field of view (deg). With ``hfov_deg != vfov_deg`` the pixels are not
            square (the image is a wide view squeezed into a square tensor).
    """

    def __init__(self, scene: Scene, hfov_deg: float, size: int = C.IMAGE_SIZE, supersample: int = C.SUPERSAMPLE,
                 vfov_deg: float = C.VFOV_DEG) -> None:
        self.scene = scene
        self.hfov = math.radians(hfov_deg)
        self.size = size
        self.ss = supersample
        w = h = size * supersample
        self._w, self._h = w, h
        f_h = (w / 2.0) / math.tan(self.hfov / 2.0)
        u = np.arange(w) + 0.5
        self._tan_alpha = (w / 2.0 - u) / f_h  # lateral offset (left +) per metre of depth, per column
        self.alpha = np.arctan(self._tan_alpha)  # rad relative to forward, + = left
        self._cos_alpha = np.cos(self.alpha)
        f_v = (h / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
        self._s = (h / 2.0 - (np.arange(h) + 0.5)) / f_v  # height offset per metre of depth, per row
        # Background (sky above the horizon, floor below), which depends only on the row.
        bg = np.empty((h, 3))
        sky = self._s > 0
        frac = np.clip(self._s[sky] / max(self._s.max(), 1e-9), 0.0, 1.0)[:, None]
        bg[sky] = _SKY_HORIZON * (1 - frac) + _SKY_TOP * frac
        zf = C.EYE_HEIGHT / np.maximum(-self._s[~sky], 1e-9)  # floor depth (m) seen by that row
        g = np.clip(1.0 - np.exp(-zf / 8.0), 0.0, 1.0)[:, None]
        bg[~sky] = _FLOOR_NEAR * (1 - g) + _FLOOR_FAR * g
        self._bg = np.broadcast_to(bg[:, None, :], (h, w, 3)).copy()

    def render(self, x: float, y: float, th: float, opp: "Opponent | None", draw: bool = True
               ) -> tuple[np.ndarray | None, bool, float]:
        """Render the view from pose (x, y, th) with the opponent's cylinder at ``opp``.

        The camera's own body is never drawn (the camera sits on its axis). The opponent is a vertical
        cylinder (radius ``AGENT_RADIUS``, height ``AGENT_HEIGHT``) in its role colour, shaded by the angle
        between the ray and the surface; walls in front hide it.

        Returns:
            ``(image uint8[size, size, 3] or None, in_view, opp_pixels)``: ``in_view`` is True iff at least one
            opponent pixel is drawn (a hidden label, never a policy input); ``opp_pixels`` is the drawn area in
            output pixels. With ``draw=False`` only the label and area are computed.
        """
        beta = th + self.alpha
        dx, dy = np.cos(beta), np.sin(beta)
        t_w, k, xf = ray_walls(x, y, dx, dy, self.scene.rects)
        z_w = t_w * self._cos_alpha  # depth along the optical axis (m)
        body = None
        if opp is not None:
            body, texc = self._body_mask(x, y, dx, dy, opp, t_w)
        in_view = body is not None and bool(body.any())
        opp_pixels = float(body.sum()) / (self.ss * self.ss) if in_view else 0.0
        if not draw:
            return None, in_view, opp_pixels
        # Wall colour per column: base colour, face shading, stripes along the face, distance fog.
        col = self.scene.colors[k].copy()
        hx, hy = x + t_w * dx, y + t_w * dy
        along = np.where(xf, hy, hx)
        shade = np.where(xf, _X_FACE_SHADE, 1.0) * np.where(np.floor(along / _STRIPE) % 2 == 0, 1.0, 0.9)
        col *= shade[:, None]
        fog = (1.0 - np.exp(-t_w / _FOG_RANGE))[:, None]
        col = col * (1 - fog) + _FOG * fog
        q_w = self._s[:, None] * z_w[None, :]
        wall = (q_w >= -C.EYE_HEIGHT) & (q_w <= C.WALL_HEIGHT - C.EYE_HEIGHT)
        img = np.where(wall[:, :, None], col[None, :, :], self._bg)
        if in_view:
            img = np.where(body[:, :, None], texc, img)
        n = self.size
        img = img.reshape(n, self.ss, n, self.ss, 3).mean(axis=(1, 3))
        return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), in_view, opp_pixels

    def _body_mask(self, x: float, y: float, dx: np.ndarray, dy: np.ndarray, opp: "Opponent", t_w: np.ndarray):
        """``(mask bool[H, W], colours float[H, W, 3])`` of the opponent cylinder's visible pixels, or ``(None, None)``."""
        t_o = ray_disc(x, y, dx, dy, opp.x, opp.y, C.AGENT_RADIUS)
        seen = t_o < t_w
        if not seen.any():
            return None, None
        z_o = np.where(seen, t_o * self._cos_alpha, np.inf)
        nx = (x + t_o * dx - opp.x) / C.AGENT_RADIUS
        ny = (y + t_o * dy - opp.y) / C.AGENT_RADIUS
        lam = np.clip(-(nx * dx + ny * dy), 0.0, 1.0)
        ocol = np.array(AGENT_COLORS[opp.role])[None, :] * (0.45 + 0.55 * lam)[:, None]
        ocol = np.where(np.isfinite(ocol), ocol, 0.0)
        q_o = self._s[:, None] * z_o[None, :]
        mask = seen[None, :] & (q_o >= -C.EYE_HEIGHT) & (q_o <= C.AGENT_HEIGHT - C.EYE_HEIGHT)
        if not mask.any():
            return None, None
        return mask, np.broadcast_to(ocol[None, :, :], mask.shape + (3,))

    def sees(self, x: float, y: float, th: float, opp: "Opponent") -> bool:
        """The ``in_view`` label without drawing the image."""
        return self.render(x, y, th, opp, draw=False)[1]


@dataclass(frozen=True)
class Opponent:
    """What a camera needs to draw the opponent: position (m), heading (rad), role (colour), walk counter (unused by the cylinder)."""

    x: float
    y: float
    th: float
    role: int
    frame: int = 0


def line_of_sight(scene: Scene, x: float, y: float, opp_x: float, opp_y: float, n_rays: int = C.LOS_RAYS) -> bool:
    """Hidden label: could a camera at (x, y) see any part of the opponent if it faced it?

    Casts ``n_rays`` rays across the opponent's silhouette and reports whether any of them reaches
    the opponent before a wall. It ignores the field of view, so ``line_of_sight and not in_view``
    means "looking away" and ``not line_of_sight`` means "behind cover". Touching or overlapping
    bodies count as in sight.
    """
    ddx, ddy = opp_x - x, opp_y - y
    d = math.hypot(ddx, ddy)
    if d <= C.AGENT_RADIUS:
        return True
    phi = math.atan2(ddy, ddx)
    half = math.asin(min(1.0, C.AGENT_RADIUS / d))
    ang = phi + half * np.linspace(-0.95, 0.95, n_rays)
    dx, dy = np.cos(ang), np.sin(ang)
    t_w, _, _ = ray_walls(x, y, dx, dy, scene.rects)
    t_o = ray_disc(x, y, dx, dy, opp_x, opp_y, C.AGENT_RADIUS)
    return bool((t_o < t_w).any())
