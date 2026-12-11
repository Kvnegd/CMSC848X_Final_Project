"""Per-agent visibility: forward cone + line of sight, or proximity ring (AGENTS.md §3.4).

Pure NumPy + standard library (core import rule, AGENTS.md §11).
"""

from __future__ import annotations

import math
from typing import Sequence

from hideseek.env import constants as C
from hideseek.env.geometry import Rect, segment_blocked

COS_HALF_CONE: tuple[float, float] = tuple(  # type: ignore[assignment]
    math.cos(math.radians(c) / 2.0) for c in C.CONE_DEG
)
_COS_TOL: float = 1e-12  # cone boundary is inclusive


def in_cone(ex: float, ey: float, theta: float, ox: float, oy: float, cos_half: float) -> bool:
    """True iff point (ox, oy) lies within the forward cone of an agent at (ex, ey) facing ``theta``.

    Args:
        ex, ey: observer centre (m).
        theta: observer heading (rad, world frame).
        ox, oy: target centre (m).
        cos_half: cosine of the cone's half-angle.
    """
    dx = ox - ex
    dy = oy - ey
    d = math.hypot(dx, dy)
    if d < 1e-12:
        return True
    return (dx * math.cos(theta) + dy * math.sin(theta)) >= (cos_half - _COS_TOL) * d


def visibility(
    role: int,
    ex: float,
    ey: float,
    theta: float,
    ox: float,
    oy: float,
    interior: Sequence[Rect],
    ring_requires_los: bool = C.RING_REQUIRES_LOS,
) -> tuple[bool, bool]:
    """Visibility of the opponent for the agent with the given role.

    Line of sight is the centre-to-centre segment against the interior walls (the perimeter can
    never block a segment between two points inside the arena).

    Args:
        role: ``constants.SEEKER`` or ``constants.HIDER`` (selects cone angle and ring radius).
        ex, ey, theta: observer centre (m) and heading (rad).
        ox, oy: opponent centre (m).
        interior: interior wall rectangles (m).
        ring_requires_los: if True, the proximity ring also needs line of sight.

    Returns:
        ``(visible, cone_and_los)`` where ``visible`` is the §3.4 rule and ``cone_and_los`` is the
        cone-plus-line-of-sight part alone (used by the §3.6 reward).
    """
    cone = in_cone(ex, ey, theta, ox, oy, COS_HALF_CONE[role])
    near = math.hypot(ox - ex, oy - ey) <= C.RING_RADIUS[role]
    los: bool | None = None
    cone_los = False
    if cone:
        los = not segment_blocked(ex, ey, ox, oy, interior)
        cone_los = los
    if cone_los:
        return True, True
    if near:
        if not ring_requires_los:
            return True, False
        if los is None:
            los = not segment_blocked(ex, ey, ox, oy, interior)
        return los, False
    return False, False
