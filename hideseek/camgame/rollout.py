"""Play and record camera-game rounds between any two controllers (scripted bots or wrapped agents).

A recorded round is a dict of arrays indexed by observation step ``t = 0..T`` (``T`` = round steps):
public data both roles saw (images optional), the actions taken, rewards, and the hidden labels used
for scoring and belief targets. Controllers only ever receive their own :class:`CamView` (scripted)
or their own public observation (learned agents, through a batch interface elsewhere).
"""

from __future__ import annotations

from typing import Any, Optional, Protocol

import numpy as np

from hideseek.camgame import constants as C
from hideseek.camgame.bots import CamView, make_cam_view
from hideseek.camgame.core import CamGameConfig, CamGameCore


class Controller(Protocol):
    """A per-round stateful policy over CamViews (the scripted-bot interface)."""

    name: str

    def reset(self, rng: np.random.Generator) -> None: ...

    def act(self, view: CamView) -> int: ...


def round_rngs(seed: int) -> tuple[int, np.random.Generator, np.random.Generator]:
    """Core seed and per-role controller RNGs of one round (independent of batching)."""
    core_ss, s_ss, h_ss = np.random.SeedSequence(seed).spawn(3)
    return int(core_ss.generate_state(1)[0]), np.random.default_rng(s_ss), np.random.default_rng(h_ss)


def new_record(T: int, images: bool, size: int = C.IMAGE_SIZE) -> dict[str, np.ndarray]:
    """Empty arrays for a round of ``T`` steps (observation index 0..T)."""
    n = T + 1
    rec = {
        "pose": np.zeros((n, 2, 3), np.float32),  # x m, y m, th rad per role
        "obs_pose": np.zeros((n, 2, 4), np.float32),  # the public pose observation, exactly as served
        "clock": np.zeros((n, 2), np.float32),
        "action": np.full((n, 2), -1, np.int16),  # action that LED to observation t (row 0 unused)
        "reward": np.zeros((n, 2), np.float32),
        "tag": np.zeros(n, bool),
        "freeze": np.zeros(n, np.int16),
        "armed": np.zeros(n, bool),
        "in_view": np.zeros((n, 2), bool),
        "los": np.zeros((n, 2), bool),
        "opp_cell": np.zeros((n, 2), np.int16),
        "opp_pixels": np.zeros((n, 2), np.float32),
        "dist": np.zeros(n, np.float32),
    }
    if images:
        rec["image"] = np.zeros((n, 2, size, size, 3), np.uint8)
    return rec


def write_step(rec: dict[str, np.ndarray], t: int, core: CamGameCore, obs: list[dict[str, np.ndarray]]) -> None:
    """Store observation ``t`` (public data and hidden labels) of both roles."""
    for i in (C.SEEKER, C.HIDER):
        rec["pose"][t, i] = core.own_pose(i)
        rec["obs_pose"][t, i] = obs[i]["pose"]
        lab = core.labels(i)
        rec["in_view"][t, i] = lab["in_view"]
        rec["los"][t, i] = lab["los"]
        rec["opp_cell"][t, i] = lab["opp_cell"]
        rec["opp_pixels"][t, i] = lab["opp_pixels"]
        if "image" in rec:
            rec["image"][t, i] = obs[i]["image"]
    rec["clock"][t] = obs[0]["clock"]
    lab = core.labels(C.SEEKER)
    rec["freeze"][t] = lab["freeze"]
    rec["armed"][t] = lab["armed"]
    rec["dist"][t] = lab["dist"]


def play_round(seeker: Controller, hider: Controller, seed: int, config: Optional[CamGameConfig] = None,
               images: bool = False) -> dict[str, Any]:
    """Play one round between two scripted controllers and record it."""
    config = config or CamGameConfig()
    if not images and config.render:
        config = CamGameConfig(**{**config.__dict__, "render": False})
    core = CamGameCore(config)
    core_seed, rng_s, rng_h = round_rngs(seed)
    obs = core.reset(seed=core_seed)
    seeker.reset(rng_s)
    hider.reset(rng_h)
    rec = new_record(config.round_steps, images, config.image_size)
    write_step(rec, 0, core, obs)
    for t in range(1, config.round_steps + 1):
        a_s = seeker.act(make_cam_view(core, C.SEEKER))
        a_h = hider.act(make_cam_view(core, C.HIDER))
        st = core.step(a_s, a_h)
        rec["action"][t] = (a_s, a_h)
        rec["reward"][t] = st.reward
        rec["tag"][t] = st.info["tag"]
        write_step(rec, t, core, st.obs)
    return {"seed": seed, "controllers": {"seeker": seeker.name, "hider": hider.name}, "layout": core.layout_name,
            "config": dict(config.__dict__), **rec}
