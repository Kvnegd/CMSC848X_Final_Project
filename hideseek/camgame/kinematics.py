"""Exact own-body kinematics for imagined action sequences (pure NumPy).

An agent's own motion in the camera game does not depend on the opponent (bodies do not collide with each other),
only on its start pose, its actions, the static walls of the (public) floor plan and the public freeze timer. This
module reproduces ``CamGameCore.step`` for one body, vectorised over many trajectories on the same map, with the
same yaw rule, egocentric translation, speed and axis-separated wall resolution (same wall order), so imagined own
positions can be computed exactly instead of decoded from the world model. A tag inside the imagined sequence
starts a new Seeker freeze when the caller passes the predicted tag events (``tag_events``).
"""

from __future__ import annotations

import math

import numpy as np

from hideseek.camgame import constants as C
from hideseek.camgame.core import _snap_heading
from hideseek.env.geometry import _EPS


def _resolve(a: np.ndarray, b: np.ndarray, a_prev: np.ndarray, r: float, rects: np.ndarray, axis: int) -> np.ndarray:
    """Vectorised ``geometry.resolve_x`` (axis 0) / ``resolve_y`` (axis 1): ``a`` is the coordinate being resolved,
    ``b`` the other one. ``rects`` [N, W, 4]: each trajectory's walls in the map's order (padded with far-away dummy
    walls). Walls are applied in that order exactly as the game does; trajectories that touch no wall at their
    candidate position are left unchanged without the sequential pass (no wall can move them)."""
    lo_a, lo_b, hi_a, hi_b = (0, 1, 2, 3) if axis == 0 else (1, 0, 3, 2)
    A0, B0, A1, B1 = rects[..., lo_a], rects[..., lo_b], rects[..., hi_a], rects[..., hi_b]
    d2 = (a[:, None] - np.clip(a[:, None], A0, A1)) ** 2 + (b[:, None] - np.clip(b[:, None], B0, B1)) ** 2
    any_hit = (d2 < r * r).any(1)
    if not any_hit.any():
        return a
    a = a.copy()
    idx = np.flatnonzero(any_hit)
    aa, bb, pp = a[idx], b[idx], a_prev[idx]
    # Each push moves the disc to the near side of a wall, between its previous position and the candidate (when the
    # previous position overlaps no wall), so only walls within r + |a - a_prev| (+ margin) of the candidate can be
    # hit during the sequential pass; the others are skipped (same result, same order). Rows whose previous position
    # overlaps a wall (never in play) keep every wall.
    p2 = (pp[:, None] - np.clip(pp[:, None], A0[idx], A1[idx])) ** 2 + (bb[:, None] - np.clip(bb[:, None], B0[idx], B1[idx])) ** 2
    reach = 2.0 * r + np.abs(aa - pp) + 1e-3
    candm = (d2[idx] < (reach * reach)[:, None]) | (p2 < r * r).any(1, keepdims=True)
    K = int(candm.sum(1).max())
    order = np.argsort(~candm, axis=1, kind="stable")[:, :K]  # each row's candidate walls, in the map's wall order
    valid = np.take_along_axis(candm, order, 1)
    rows = np.arange(len(idx))[:, None]
    WA0, WB0, WA1, WB1 = (M[idx][rows, order] for M in (A0, B0, A1, B1))  # [n, K]
    for k in range(K):
        a0, b0, a1, b1 = WA0[:, k], WB0[:, k], WA1[:, k], WB1[:, k]
        hit = valid[:, k] & ((aa - np.clip(aa, a0, a1)) ** 2 + (bb - np.clip(bb, b0, b1)) ** 2 < r * r)
        if not hit.any():
            continue
        db = np.where(bb < b0, b0 - bb, np.where(bb > b1, bb - b1, 0.0))
        need = np.sqrt(np.maximum(r * r - db * db, 0.0)) + _EPS
        aa = np.where(hit, np.where(pp <= 0.5 * (a0 + a1), a0 - need, a1 + need), aa)
    a[idx] = aa
    return a


_FAR = 1e6  # dummy wall far outside every canvas: never hit
# Heading after snapping, by 45 deg grid index (the game's _snap_heading on each of the 8 grid values).
_SNAP = np.array([_snap_heading(k * C.YAW_STEP) for k in range(C.HEADING_GRID)])


def pad_walls(walls_per_traj: list) -> np.ndarray:
    """[N, W, 4] wall array from each trajectory's wall list (padded with dummy walls that are never hit)."""
    W = max(len(w) for w in walls_per_traj)
    out = np.full((len(walls_per_traj), W, 4), _FAR)
    for i, w in enumerate(walls_per_traj):
        if len(w):
            out[i, :len(w)] = np.asarray(w, np.float64)
    return out


_WALLS: dict = {}


def walls_for(layouts) -> np.ndarray:
    """[N, W, 4] padded walls for a sequence of map names (cached per map)."""
    from hideseek.camgame.layouts import get_layout

    names = [str(l) for l in layouts]
    for n in set(names) - set(_WALLS):
        _WALLS[n] = np.asarray(get_layout(n).walls, np.float64).reshape(-1, 4)
    W = max(len(_WALLS[n]) for n in set(names))
    for n in set(names):
        if (n, W) not in _WALLS:
            p = np.full((W, 4), _FAR)
            p[:len(_WALLS[n])] = _WALLS[n]
            _WALLS[(n, W)] = p
    return np.stack([_WALLS[(n, W)] for n in names])


def step_pose(x: np.ndarray, y: np.ndarray, th: np.ndarray, frz: np.ndarray, action: np.ndarray, rects: np.ndarray,
              speed: float, turn_while_frozen: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One game step of N bodies: turn (heading snapped to the 45 degree grid), then move ``speed * DT`` in the
    egocentric direction of ``action`` unless frozen, resolving wall collisions axis by axis as the game does.
    ``rects`` [N, W, 4] padded walls; ``frz`` [N] freeze steps left (decremented). Returns (x, y, th, frz)."""
    trans, yaw = action // C.N_YAW, action % C.N_YAW
    frozen = frz > 0
    if not turn_while_frozen:
        yaw = np.where(frozen, 1, yaw)
    th = _SNAP[np.mod(np.round((th + (yaw - 1) * C.YAW_STEP) / C.YAW_STEP).astype(np.int64), C.HEADING_GRID)]
    move = (trans > 0) & ~frozen
    ang = th + np.asarray(C.TRANS_ANGLES)[trans]
    step = speed * C.DT
    if move.any():
        idx = np.flatnonzero(move)
        r_i = rects[idx]
        xm = _resolve(x[idx] + step * np.cos(ang[idx]), y[idx], x[idx], C.AGENT_RADIUS, r_i, 0)
        ym = _resolve(y[idx] + step * np.sin(ang[idx]), xm, y[idx], C.AGENT_RADIUS, r_i, 1)
        x, y = x.copy(), y.copy()
        x[idx], y[idx] = xm, ym
    return x, y, th, np.maximum(frz - 1, 0)


def rollout(x0: np.ndarray, y0: np.ndarray, th0: np.ndarray, actions: np.ndarray, walls, speed: float,
            freeze0: np.ndarray | None = None, turn_while_frozen: bool = True,
            tag_events: np.ndarray | None = None, freeze_steps: int = C.FREEZE_STEPS) -> np.ndarray:
    """Positions ``[H + 1, N, 2]`` (m) of N bodies starting at (x0, y0, th0) under ``actions`` ``[H, N]`` (joint
    action indices). ``walls``: one map's wall list (``Layout.walls``) shared by all bodies, or a padded [N, W, 4]
    array (``pad_walls``) with each body's own map. ``freeze0`` [N]: steps of translation freeze left at the start
    (the Seeker after a tag); turning still works while frozen when ``turn_while_frozen``. ``tag_events`` [H, N]
    bool: a tag happens on step h (h -> h + 1), which, as in ``CamGameCore.step``, starts a new freeze of
    ``freeze_steps`` steps from step h + 1 (in imagination: the world model's predicted tags)."""
    H, N = actions.shape
    rects = np.asarray(walls, np.float64)
    if rects.ndim == 2:
        rects = np.broadcast_to(rects[None], (N,) + rects.shape)
    x, y, th = (np.asarray(v, np.float64).copy() for v in (x0, y0, th0))
    frz = np.zeros(N, np.int64) if freeze0 is None else np.asarray(freeze0, np.int64).copy()
    out = np.zeros((H + 1, N, 2))
    out[0, :, 0], out[0, :, 1] = x, y
    for h in range(H):
        x, y, th, frz = step_pose(x, y, th, frz, actions[h], rects, speed, turn_while_frozen)
        if tag_events is not None:
            frz = np.where(np.asarray(tag_events[h], bool), freeze_steps, frz)
        out[h + 1, :, 0], out[h + 1, :, 1] = x, y
    return out
