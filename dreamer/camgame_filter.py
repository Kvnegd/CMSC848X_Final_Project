"""Filtered opponent belief: a learnable histogram filter over the 0.5 m map cells.

Instead of decoding a fresh belief from the latent at every step (``BeliefHead``), the belief ``b_t`` (a
probability over the walkable cells of the current map) is carried from step to step:

1. **Motion.** ``b_{t-1}`` is moved by a learned, map-aware transition: every cell sends its probability to itself
   and its 8 neighbours with learned per-cell weights (a small CNN over the belief and the floor plan, modulated by
   the latent), applied ``substeps`` times per 0.2 s step. Probability can only move to walkable neighbours and
   never cuts a blocked corner, so it travels along walkable paths at most ``substeps`` cells (``2 x 0.5 m``) per
   step, enough for the fastest body (Hider boost 4.42 m/s = 0.88 m per step).
2. **Observation.** A detector reads the latent and predicts where the opponent is in this agent's own camera
   frame: one of ``n_bearing x n_range`` polar bins inside the field of view, or "not in view". The polar bins and
   the set of cells the agent can see are computed exactly from its own pose and the floor plan
   (``hideseek/camgame/visibility.py``; public information). The update keeps the motion step's distribution
   within each bin and sets each bin's total to the detector's probability (Jeffrey's rule); "not in view" covers
   every walkable cell the agent cannot see, so looking at empty space removes probability from it.
3. A floor: ``(1 - eps) * update + eps * motion step``, then ``eta`` of the map's uniform distribution, so no
   walkable cell reaches zero (the visibility tables are approximate at the edges of the view).

Training: cross-entropy of ``b_t`` at the opponent's true cell (as for ``BeliefHead``), plus cross-entropy of the
detector against the true polar bin (or "not in view"), both from replay labels that never reach the policy.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from hideseek.camgame import constants as C
from hideseek.camgame.grid import K_CELLS, N_CELLS, cell_centers, walkable_mask

OFFSETS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))  # 9 moves, (0, 0) = stay (index 4)
RANGE_EDGES = (0.0, 2.0, 4.0, 6.0, 8.0, 11.0, 15.0, 20.0)  # m; the last bin is open


@lru_cache(maxsize=None)
def neighbour_valid(layout: str) -> np.ndarray:
    """``bool[9, N, N]``: may probability move from cell (r, c) by offset ``OFFSETS[k]``? The target must be walkable
    and a diagonal move needs both orthogonal cells walkable (no corner cutting). Non-walkable sources: none."""
    m = walkable_mask(layout).reshape(N_CELLS, N_CELLS).astype(bool)
    pad = np.pad(m, 1)
    out = np.zeros((9, N_CELLS, N_CELLS), bool)
    for k, (dy, dx) in enumerate(OFFSETS):
        tgt = pad[1 + dy:1 + dy + N_CELLS, 1 + dx:1 + dx + N_CELLS]
        ok = m & tgt
        if dy and dx:
            ok &= pad[1 + dy:1 + dy + N_CELLS, 1:1 + N_CELLS] & pad[1:1 + N_CELLS, 1 + dx:1 + dx + N_CELLS]
        out[k] = ok
    return out


def polar_bins(x: torch.Tensor, y: torch.Tensor, th: torch.Tensor, role: int, n_bearing: int) -> torch.Tensor:
    """``long[N, K]``: polar bin of every cell in the viewer's frame, ``bearing * n_range + range`` (bearing clipped
    to the field of view). Only meaningful for visible cells."""
    cen = _centers(x.device)
    dx = cen[None, :, 0] - x[:, None]
    dy = cen[None, :, 1] - y[:, None]
    rel = torch.atan2(dy, dx) - th[:, None]
    rel = torch.atan2(torch.sin(rel), torch.cos(rel))
    half = math.radians(C.HFOV_DEG[role]) / 2
    b = torch.clamp(((rel + half) / (2 * half) * n_bearing).floor().long(), 0, n_bearing - 1)
    d = torch.hypot(dx, dy)
    edges = torch.as_tensor(RANGE_EDGES[1:], dtype=torch.float32, device=x.device)
    r = torch.bucketize(d, edges, right=True)
    return b * len(RANGE_EDGES) + r


class FilterBelief(nn.Module):
    """Transition network + detector (see the module docstring). Holds no state between calls."""

    def __init__(self, feat_size: int, role: int, channels: int = 32, n_bearing: int = 9, substeps: int = 2,
                 eps: float = 0.05, eta: float = 1e-4, hidden: int = 512) -> None:
        super().__init__()
        self.role, self.n_bearing, self.substeps, self.eps, self.eta = role, n_bearing, substeps, eps, eta
        self.n_bins = n_bearing * len(RANGE_EDGES)  # + 1 "not in view" (index n_bins)
        self.conv1 = nn.Conv2d(2, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.film = nn.Linear(feat_size, 4 * channels)
        self.out = nn.Conv2d(channels, 9, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.out.bias[4] = 2.0  # start mostly "stay", spreading slowly
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.detector = nn.Sequential(nn.Linear(feat_size, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                      nn.Linear(hidden, self.n_bins + 1))
        # Fixed kernel that moves channel k (probability sent by offset OFFSETS[k]) to its target cell in one conv.
        shift = torch.zeros(1, 9, 3, 3)
        for k, (dy, dx) in enumerate(OFFSETS):
            shift[0, k, 1 - dy, 1 - dx] = 1.0
        self.register_buffer("shift", shift, persistent=False)

    # ------------------------------------------------------------------ pieces
    def transition(self, b: torch.Tensor, feat: torch.Tensor, walk: torch.Tensor, valid: torch.Tensor,
                   g: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Move probability ``b`` [N, K] along walkable neighbours (``valid`` bool [N, 9, K]). ``g``: precomputed
        ``self.film(feat)`` (optional)."""
        N = b.shape[0]
        img = torch.stack([b * walk.sum(-1, keepdim=True), walk], 1).reshape(N, 2, N_CELLS, N_CELLS)
        g = (self.film(feat) if g is None else g).reshape(N, 4, -1, 1, 1)
        h = F.silu(self.conv1(img) * (1 + g[:, 0]) + g[:, 1])
        h = F.silu(self.conv2(h) * (1 + g[:, 2]) + g[:, 3])
        logits = self.out(h).reshape(N, 9, K_CELLS).float()
        logits = logits.masked_fill(~valid, -1e9)
        w = torch.softmax(logits, 1) * valid.any(1, keepdim=True)  # rows of non-walkable cells send nothing
        for _ in range(self.substeps):
            src = (b[:, None, :] * w).reshape(N, 9, N_CELLS, N_CELLS)
            b = F.conv2d(src, self.shift.to(src.dtype), padding=1).reshape(N, K_CELLS)
        return b

    def detect(self, feat: torch.Tensor) -> torch.Tensor:
        """Detector logits [..., n_bins + 1] (last = not in view)."""
        return self.detector(feat).float()

    def correct(self, prior: torch.Tensor, det_logits: torch.Tensor, vis: torch.Tensor, bins: torch.Tensor,
                walk: torch.Tensor) -> torch.Tensor:
        """Jeffrey update of ``prior`` [N, K]: bin totals set to the detector's probabilities."""
        q = torch.softmax(det_logits, -1)
        cell_bin = torch.where(vis, bins, torch.full_like(bins, self.n_bins))
        mass = torch.zeros(prior.shape[0], self.n_bins + 1, device=prior.device, dtype=prior.dtype)
        mass.scatter_add_(1, cell_bin, prior)
        ratio = q / mass.clamp(min=1e-12)
        post = prior * ratio.gather(1, cell_bin)
        post = post / post.sum(-1, keepdim=True).clamp(min=1e-12)
        post = (1 - self.eps) * post + self.eps * prior
        uni = walk / walk.sum(-1, keepdim=True)
        return (1 - self.eta) * post + self.eta * uni

    def step(self, b_prev: torch.Tensor, feat: torch.Tensor, walk: torch.Tensor, valid: torch.Tensor,
             vis: torch.Tensor, bins: torch.Tensor, is_first: Optional[torch.Tensor] = None,
             g: Optional[torch.Tensor] = None, det: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """One filter step; returns (belief [N, K], detector logits [N, n_bins + 1]). ``g`` / ``det``: precomputed
        FiLM parameters and detector logits for ``feat`` (sequence callers compute them for all steps at once)."""
        uni = walk / walk.sum(-1, keepdim=True)
        if is_first is not None:
            f = is_first.reshape(-1, 1).to(b_prev.dtype)
            b_prev = f * uni + (1 - f) * b_prev
        prior = self.transition(b_prev, feat, walk, valid, g)
        det = self.detect(feat) if det is None else det
        return self.correct(prior, det, vis, bins, walk), det

    def uniform(self, walk: torch.Tensor) -> torch.Tensor:
        return walk / walk.sum(-1, keepdim=True)


# ---------------------------------------------------------------------- geometry of a batch
def geometry(layouts, pose_obs: np.ndarray, role: int, n_bearing: int, device) -> dict[str, torch.Tensor]:
    """Per-step tensors the filter needs from PUBLIC data: ``layouts`` [N] map names and ``pose_obs`` [N, 4] own
    pose observations (x/CANVAS_HALF, y/CANVAS_HALF, sin th, cos th). Returns walk [N, K], valid [N, 9, K],
    vis [N, K] (bool), bins [N, K] (long)."""
    from hideseek.camgame.visibility import visible_cells

    names = [str(l) for l in layouts]
    pose_obs = np.asarray(pose_obs, np.float64)
    x, y = pose_obs[:, 0] * C.CANVAS_HALF, pose_obs[:, 1] * C.CANVAS_HALF
    th = np.arctan2(pose_obs[:, 2], pose_obs[:, 3])
    return geometry_xyth(names, x, y, th, role, n_bearing, device)


def fov_mask_t(x: torch.Tensor, y: torch.Tensor, th: torch.Tensor, role: int) -> torch.Tensor:
    """Torch version of ``visibility.fov_mask`` (same rule), on the device of ``x``."""
    cen = _centers(x.device)
    dx = cen[None, :, 0] - x[:, None]
    dy = cen[None, :, 1] - y[:, None]
    d = torch.hypot(dx, dy)
    rel = torch.atan2(dy, dx) - th[:, None]
    rel = torch.atan2(torch.sin(rel), torch.cos(rel))
    widen = torch.asin(torch.clamp(C.AGENT_RADIUS / d.clamp(min=1e-6), 0.0, 1.0))
    return (rel.abs() <= math.radians(C.HFOV_DEG[role]) / 2 + widen) | (d <= C.AGENT_RADIUS)


@lru_cache(maxsize=None)
def _centers_cpu() -> torch.Tensor:
    return torch.as_tensor(cell_centers(), dtype=torch.float32)


_CEN: dict = {}


def _centers(device) -> torch.Tensor:
    key = str(device)
    if key not in _CEN:
        _CEN[key] = _centers_cpu().to(device)
    return _CEN[key]


@lru_cache(maxsize=None)
def _static(name: str) -> tuple[np.ndarray, np.ndarray]:
    return walkable_mask(name).ravel().astype(np.float32), neighbour_valid(name).reshape(9, K_CELLS)


def geometry_xyth(names, x, y, th, role: int, n_bearing: int, device) -> dict[str, torch.Tensor]:
    from hideseek.camgame.visibility import los_rows

    names = [str(n) for n in names]
    walk = np.stack([_static(n)[0] for n in names])
    valid = np.stack([_static(n)[1] for n in names])
    t = lambda a, dt=None: torch.as_tensor(a, device=device, dtype=dt)
    xt, yt, tht = t(np.asarray(x, np.float64), torch.float32), t(np.asarray(y, np.float64), torch.float32), t(np.asarray(th, np.float64), torch.float32)
    vis = t(los_rows(names, np.asarray(x), np.asarray(y))) & fov_mask_t(xt, yt, tht, role)
    bins = polar_bins(xt, yt, tht, role, n_bearing)
    return {"walk": t(walk), "valid": t(valid), "vis": vis, "bins": bins}


def detector_target(geo: dict[str, torch.Tensor], opp_cell: torch.Tensor, in_view: torch.Tensor, n_bins: int) -> torch.Tensor:
    """Label for the detector: the polar bin of the opponent's true cell when it is in view, else ``n_bins``."""
    b = geo["bins"].gather(1, opp_cell.long().reshape(-1, 1)).squeeze(1)
    return torch.where(in_view.reshape(-1) > 0.5, b, torch.full_like(b, n_bins))
