"""Performance target (AGENTS.md §3.10): > 10,000 joint steps/s on one core, no rendering."""

from __future__ import annotations

import time

import numpy as np
import pytest

from hideseek.env import constants as C
from hideseek.env.core import HideSeekCore


@pytest.mark.slow
def test_joint_steps_per_second() -> None:
    env = HideSeekCore()
    actions = np.random.default_rng(0).integers(0, C.NUM_ACTIONS, size=(100_000, 2)).tolist()
    env.reset(seed=0)
    for a, b in actions[:2000]:  # warm-up
        if env.step(a, b).is_last:
            env.reset()
    best = 0.0
    for _ in range(3):
        env.reset(seed=1)
        t0 = time.perf_counter()
        for a, b in actions:
            if env.step(a, b).is_last:
                env.reset()
        best = max(best, len(actions) / (time.perf_counter() - t0))
    print(f"\njoint steps/s (incl. resets and both observations): {best:,.0f}")
    assert best > C.TARGET_STEPS_PER_SEC
