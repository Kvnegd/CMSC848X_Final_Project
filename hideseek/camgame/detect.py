"""Camera-only opponent detection for the reference controllers (docs/CAMGAME.md step 5).

The opponent is the only saturated red (Seeker) or blue (Hider) object in the scene. A role finds those
pixels in its OWN image, takes the bearing from the blob's mean column and the range from the row of the
body's bottom edge (or its top edge when the bottom leaves the image), using the camera's own intrinsics,
and converts that to a map position with its approved self-pose. Nothing here reads a hidden label.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from hideseek.camgame import constants as C


def opponent_mask(image: np.ndarray, role: int) -> np.ndarray:
    """Pixels of the opponent's colour in ``role``'s image (uint8 [H, W, 3])."""
    f = image.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    if role == C.SEEKER:  # looking for the blue Hider
        return (b > 2.0 * r) & (b > 1.6 * g) & (b > 60)
    return (r > 2.0 * g) & (r > 2.0 * b) & (r > 60)  # looking for the red Seeker


def detect_opponent(image: np.ndarray, role: int, pose: tuple[float, float, float], min_pixels: int = 2
                    ) -> Optional[tuple[float, float]]:
    """Estimated opponent centre (m) from ``role``'s own image and pose, or None if not detected."""
    mask = opponent_mask(image, role)
    if int(mask.sum()) < min_pixels:
        return None
    h, w = mask.shape
    cols = np.flatnonzero(mask.any(axis=0))
    rows = np.flatnonzero(mask.any(axis=1))
    f_h = (w / 2.0) / math.tan(math.radians(C.HFOV_DEG[role]) / 2.0)
    f_v = (h / 2.0) / math.tan(math.radians(C.VFOV_DEG) / 2.0)
    u = float(cols.mean()) + 0.5
    alpha = math.atan((w / 2.0 - u) / f_h)
    bottom_edge = float(rows.max()) + 1.0
    top_edge = float(rows.min())
    s_bottom = (h / 2.0 - bottom_edge) / f_v
    s_top = (h / 2.0 - top_edge) / f_v
    if rows.max() < h - 1 and s_bottom < -1e-6:
        z = C.EYE_HEIGHT / -s_bottom  # the cylinder's base touches the floor
    elif s_top > 1e-6 and rows.min() > 0:
        z = (C.AGENT_HEIGHT - C.EYE_HEIGHT) / s_top
    else:
        z = 1.0
    rng = z / max(math.cos(alpha), 1e-3) + C.AGENT_RADIUS  # the visible surface is one radius in front of the axis
    x, y, th = pose
    return (x + rng * math.cos(th + alpha), y + rng * math.sin(th + alpha))
