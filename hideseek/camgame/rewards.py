"""Training rewards of the camera game, computed from the simulator's own records (docs/CAMGAME_AUDIT.md 10).

The game score is the tag count (``CamGameCore.step`` reward: Seeker +1, Hider -1 per tag) and stays the primary
evaluation metric. Training may add bounded auxiliary terms; each is computed here from real rounds (for logs and
evaluation) with the same definitions the learners use in imagination:

* Seeker coverage bonus: ``scale`` per newly entered 2 m canvas cell this round, at most ``cap_cells`` credited cells
  (``hideseek.camgame.replay.visitation``; imagination: ``dreamer.camgame_agent.coverage_bonus`` on exact own
  kinematics).
* Hider exposure penalty: ``-kappa`` per step on which the Seeker's camera shows the Hider (the simulator's in-view
  flag of the Seeker at that observation; imagination: ``kappa`` x the exposure head's probability).

Reward ``t`` belongs to the step that produced observation ``t`` (row 0, the reset, has none).
"""

from __future__ import annotations

import numpy as np

from hideseek.camgame import constants as C
from hideseek.camgame.replay import visitation


def tag_rewards(tag: np.ndarray, role: int) -> np.ndarray:
    """[T + 1] role-signed tag rewards from the per-observation tag flags."""
    r = np.asarray(tag, np.float32) * C.REWARD_TAG
    return r if role == C.SEEKER else -r


def exposure_rewards(in_view_opp: np.ndarray, kappa: float) -> np.ndarray:
    """[T + 1] exposure penalty: ``-kappa`` where the opponent's camera shows this role (row 0: no reward)."""
    r = -float(kappa) * np.asarray(in_view_opp, np.float32)
    r[0] = 0.0
    return r


def coverage_rewards(xy_m: np.ndarray, scale: float, cap_cells: int) -> np.ndarray:
    """[T + 1] first-visit coverage bonus along a real trajectory of own positions (m) ``[T + 1, 2]``."""
    v = visitation(np.asarray(xy_m)).sum(1)  # cells visited so far, including the start cell
    new = np.diff(v, prepend=v[0]) > 0
    credited = np.cumsum(new)
    return float(scale) * (new & (credited <= cap_cells)).astype(np.float32)


def round_components(tag: np.ndarray, in_view: np.ndarray, own_xy: np.ndarray, role: int, kappa: float = 0.0,
                     cov_scale: float = 0.0, cov_cap: int = 50) -> dict[str, float]:
    """Per-round returns by component for ``role``: ``tag``, ``exposure`` (``in_view`` [T + 1, 2] of both roles) and
    ``coverage``; ``exposed_steps`` counts the steps the opponent's camera showed this role."""
    ex = np.asarray(in_view)[:, 1 - role]
    return {"tag": float(tag_rewards(tag, role).sum()),
            "exposure": float(exposure_rewards(ex, kappa).sum()) if kappa > 0 else 0.0,
            "coverage": float(coverage_rewards(own_xy, cov_scale, cov_cap).sum()) if cov_scale > 0 else 0.0,
            "exposed_steps": int(np.asarray(ex)[1:].sum())}
