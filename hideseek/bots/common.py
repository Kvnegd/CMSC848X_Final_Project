"""Shared bot utilities: difficulty presets, per-episode randomization, vectorized line of sight."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import numpy as np

from hideseek.env import constants as C
from hideseek.env.geometry import Rect
from hideseek.env.presets import get_preset

DIFFICULTIES: tuple[str, ...] = ("easy", "medium", "hard")


@dataclass(frozen=True)
class DifficultyRanges:
    """Per-episode randomization ranges (AGENTS.md §4). Each episode samples one value per field.

    Attributes:
        epsilon: range of the epsilon-random action probability.
        speed_scale: range of the speed scale. Actions have a fixed speed, so a scale s < 1 is
            realised as a duty cycle: a moving action becomes STAY with probability 1 - s. A
            scale can never exceed 1 (the role's maximum speed).
        replan: inclusive range of the re-plan period (steps).
        temperature: softmax temperature (m) for target choices; lower means greedier.
        lookahead_s: range of the Seeker's intercept lookahead (s).
    """

    epsilon: tuple[float, float]
    speed_scale: tuple[float, float]
    replan: tuple[int, int]
    temperature: tuple[float, float]
    lookahead_s: tuple[float, float]


DIFFICULTY_RANGES: dict[str, DifficultyRanges] = {
    "easy": DifficultyRanges((0.15, 0.20), (0.90, 0.95), (3, 4), (1.5, 2.5), (0.4, 0.6)),
    "medium": DifficultyRanges((0.08, 0.14), (0.93, 1.00), (2, 3), (0.6, 1.2), (0.4, 1.2)),
    "hard": DifficultyRanges((0.05, 0.07), (0.98, 1.00), (1, 2), (0.2, 0.4), (0.6, 1.2)),
}


@dataclass(frozen=True)
class EpisodeParams:
    """One episode's sampled randomization."""

    epsilon: float
    speed_scale: float
    replan: int
    temperature: float
    lookahead_s: float


def sample_params(difficulty: str, rng: np.random.Generator) -> EpisodeParams:
    """Sample per-episode parameters for ``difficulty`` (``easy`` / ``medium`` / ``hard``)."""
    if difficulty not in DIFFICULTY_RANGES:
        raise KeyError(f"unknown difficulty {difficulty!r}; expected one of {DIFFICULTIES}")
    r = DIFFICULTY_RANGES[difficulty]
    return EpisodeParams(
        epsilon=float(rng.uniform(*r.epsilon)),
        speed_scale=min(1.0, float(rng.uniform(*r.speed_scale))),
        replan=int(rng.integers(r.replan[0], r.replan[1] + 1)),
        temperature=float(rng.uniform(*r.temperature)),
        lookahead_s=float(rng.uniform(*r.lookahead_s)),
    )


def apply_noise(action: int, params: EpisodeParams, rng: np.random.Generator) -> int:
    """Apply the epsilon-random action and the speed-scale duty cycle to a planned action."""
    if rng.random() < params.epsilon:
        return int(rng.integers(C.NUM_ACTIONS))
    if action != C.ACTION_STAY and rng.random() > params.speed_scale:
        return C.ACTION_STAY
    return int(action)


def softmax_choice(scores: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """Index sampled with probability proportional to exp(score / temperature)."""
    z = (scores - scores.max()) / max(temperature, 1e-6)
    p = np.exp(z)
    p /= p.sum()
    return int(rng.choice(len(scores), p=p))


def segments_blocked(px: float, py: float, qx: np.ndarray, qy: np.ndarray, rects: Sequence[Rect]) -> np.ndarray:
    """Vectorized: does the segment (px, py) -> (qx[k], qy[k]) (m) intersect any rectangle?"""
    blocked = np.zeros(qx.shape, dtype=bool)
    dx = qx - px
    dy = qy - py
    with np.errstate(divide="ignore", invalid="ignore"):
        ix = np.where(np.abs(dx) < 1e-12, np.inf, 1.0 / np.where(dx == 0, 1.0, dx))
        iy = np.where(np.abs(dy) < 1e-12, np.inf, 1.0 / np.where(dy == 0, 1.0, dy))
        for x0, y0, x1, y1 in rects:
            ax, bx = (x0 - px) * ix, (x1 - px) * ix
            ay, by = (y0 - py) * iy, (y1 - py) * iy
            # Zero direction component: inside slab -> (-inf, inf); outside -> empty.
            inx = (px >= x0) & (px <= x1)
            iny = (py >= y0) & (py <= y1)
            zx = np.abs(dx) < 1e-12
            zy = np.abs(dy) < 1e-12
            nx = np.where(zx, np.where(inx, -np.inf, np.inf), np.minimum(ax, bx))
            fx = np.where(zx, np.where(inx, np.inf, -np.inf), np.maximum(ax, bx))
            ny = np.where(zy, np.where(iny, -np.inf, np.inf), np.minimum(ay, by))
            fy = np.where(zy, np.where(iny, np.inf, -np.inf), np.maximum(ay, by))
            t0 = np.maximum(np.maximum(nx, ny), 0.0)
            t1 = np.minimum(np.minimum(fx, fy), 1.0)
            blocked |= t0 <= t1
    return blocked


@lru_cache(maxsize=None)
def cover_candidates(preset_name: str, spacing: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Candidate hiding points (m) on a coarse lattice, plus a static cover score per point.

    The cover score is the fraction of the other candidates that have NO line of sight to the
    point; it ranks hiding spots before the Hider knows where the Seeker is.

    Returns:
        ``(points float64[K, 2], cover float64[K])``; points are >= 0.6 m from every wall.
    """
    p = get_preset(preset_name)
    xs = np.arange(-C.ARENA_HALF + spacing / 2, C.ARENA_HALF, spacing)
    pts = np.array([(x, y) for y in xs for x in xs if p.clearance(x, y) >= C.SPAWN_WALL_CLEARANCE])
    k = len(pts)
    cover = np.zeros(k)
    for i in range(k):
        b = segments_blocked(pts[i, 0], pts[i, 1], pts[:, 0], pts[:, 1], p.interior)
        cover[i] = b.sum() / max(k - 1, 1)
    pts.setflags(write=False)
    cover.setflags(write=False)
    return pts, cover


def angle_diff(a: float, b: float) -> float:
    """Signed smallest difference a - b (rad), in (-pi, pi]."""
    d = math.fmod(a - b + math.pi, 2 * math.pi)
    if d <= 0:
        d += 2 * math.pi
    return d - math.pi
