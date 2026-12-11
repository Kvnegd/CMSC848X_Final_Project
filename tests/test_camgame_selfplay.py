"""Joint self-play mechanics: simultaneous actions, both perspectives stored, paired updates (docs/CAMGAME.md)."""

from __future__ import annotations

import numpy as np
import pytest

from hideseek.camgame import constants as C
from hideseek.camgame.core import CamGameConfig
from hideseek.camgame.replay import RoundReplay
from hideseek.camgame.vecenv import VecCamGame


class RecordingController:
    """Stub learned controller: records the clock it saw at each decision and returns a fixed action."""

    def __init__(self, role: int, action: int) -> None:
        self.role, self.action, self.seen, self.name = role, action, [], f"stub{role}"
        self.envs = np.zeros(0, dtype=np.int64)

    def start(self, envs: np.ndarray) -> None:
        self.envs = np.asarray(envs)

    def act(self, obs: dict, first: bool) -> np.ndarray:
        self.seen.append((obs["clock"][self.envs, 0].copy(), obs["pose"][self.envs, self.role].copy()))
        return np.full(len(self.envs), self.action)


@pytest.fixture(scope="module")
def vec():
    v = VecCamGame(2, 1, CamGameConfig(round_steps=12))
    yield v
    v.close()


def test_both_roles_act_on_the_same_pre_step_state(vec) -> None:
    from dreamer.camgame_selfplay import CURRENT, collect_round

    s, h = RecordingController(C.SEEKER, 1 * 3 + 1), RecordingController(C.HIDER, 5 * 3 + 2)
    for c in (s, h):
        c.start(np.arange(2))
    buf = collect_round(vec, [11, 12], [(CURRENT, CURRENT)] * 2, [s, h])
    assert len(s.seen) == len(h.seen) == 12
    for (cs, _), (ch, _) in zip(s.seen, h.seen):
        assert np.array_equal(cs, ch), "both roles decide from the same pre-step clock"
    assert (buf["action"][:, 1:, 0] == 4).all() and (buf["action"][:, 1:, 1] == 17).all()
    # The Hider's recorded pose at step t is the result of its action at t (applied together with the Seeker's).
    assert not np.allclose(buf["true_pose"][:, 0, 1], buf["true_pose"][:, -1, 1])


def test_scripted_opponent_runs_inside_the_worker(vec) -> None:
    from dreamer.camgame_selfplay import CURRENT, collect_round

    s = RecordingController(C.SEEKER, 1)
    s.start(np.arange(2))
    buf = collect_round(vec, [21, 22], [(CURRENT, "scripted_medium")] * 2, [s])
    assert ((buf["action"][:, 1:, 1] >= 0) & (buf["action"][:, 1:, 1] < C.NUM_ACTIONS)).all()


def test_paired_cycle_stores_both_perspectives_and_updates_both_learners(vec) -> None:
    from dreamer.camgame_agent import CamAgent, load_config
    from dreamer.camgame_selfplay import CURRENT, AgentController, collect_round, episode_rows

    cfg = load_config(["camgame", "tiny_cpu"])
    learners = {r: CamAgent(cfg) for r in (C.SEEKER, C.HIDER)}
    ctrls = [AgentController(learners[r], r, CURRENT, training=True) for r in (C.SEEKER, C.HIDER)]
    for c in ctrls:
        c.start(np.arange(2))
    buf = collect_round(vec, [31, 32], [(CURRENT, CURRENT)] * 2, ctrls)
    replays = {r: RoundReplay(2 * 13, 13, seed=r) for r in (C.SEEKER, C.HIDER)}
    for e in range(2):
        for r in (C.SEEKER, C.HIDER):
            replays[r].add(episode_rows(buf, e, r), {"cycle": 1})
    assert replays[0].size == replays[1].size == 2
    assert not np.array_equal(replays[0].data["image"][0], replays[1].data["image"][0])
    assert np.array_equal(replays[0].data["priv_opp_cell"][0], buf["opp_cell"][0, :, 0])
    for r in (C.SEEKER, C.HIDER):
        batch, _ = replays[r].sample(2, 8)
        learners[r].train_step(batch)
    assert learners[0].updates == 1 and learners[1].updates == 1
