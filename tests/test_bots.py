"""Scripted bots (AGENTS.md §4): BotView isolation, A*, randomization, and relative strength."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from hideseek.bots.astar import get_graph, heading_to_action
from hideseek.bots.common import DIFFICULTIES, DIFFICULTY_RANGES, sample_params, segments_blocked
from hideseek.bots.hider_bot import HiderBot
from hideseek.bots.seeker_bot import SeekerBot
from hideseek.bots.view import BotView, RandomPolicy, RandomWalkPolicy, make_bot_view
from hideseek.env import constants as C
from hideseek.env.core import HideSeekCore
from hideseek.env.geometry import segment_blocked
from hideseek.env.presets import get_preset
from tests.conftest import EAST, WEST, place


class _Poison:
    """Stands in for simulator state: any access raises."""

    def __getitem__(self, _k):
        raise AssertionError("bot accessed the simulator's true state")

    def __iter__(self):
        raise AssertionError("bot accessed the simulator's true state")

    def __len__(self):
        raise AssertionError("bot accessed the simulator's true state")


def _poison_core(core: HideSeekCore, monkeypatch: pytest.MonkeyPatch) -> None:
    for attr in ("_x", "_y", "_th", "_vx", "_vy", "_vis"):
        monkeypatch.setattr(core, attr, _Poison())
    for meth in ("privileged", "own_pose", "observe_flat", "observe_dict"):
        monkeypatch.setattr(core, meth, lambda *a, **k: (_ for _ in ()).throw(AssertionError("bot touched the core")))


@pytest.mark.parametrize("bot_cls,role", [(SeekerBot, C.SEEKER), (HiderBot, C.HIDER)])
def test_bots_never_touch_the_simulator(bot_cls, role, monkeypatch: pytest.MonkeyPatch) -> None:
    """Views are built first; then every route to true state raises while the bot decides."""
    core = HideSeekCore()
    rng = np.random.default_rng(0)
    bot = bot_cls("medium")
    for ep in range(3):
        core.reset(seed=ep)
        bot.reset(rng)
        for _ in range(C.T_MAX):
            view = make_bot_view(core, role, rng)
            with monkeypatch.context() as m:
                _poison_core(core, m)
                action = bot.act(view)
            assert 0 <= action < C.NUM_ACTIONS
            other = int(rng.integers(C.NUM_ACTIONS))
            out = core.step(action, other) if role == C.SEEKER else core.step(other, action)
            if out.is_last:
                break


def test_bot_view_contents_are_public_only() -> None:
    core = HideSeekCore()
    core.reset(seed=1)
    view = make_bot_view(core, C.HIDER, np.random.default_rng(0))
    assert set(view.obs) == set(C.PUBLIC_OBS_KEYS)
    fields = {f.name for f in dataclasses.fields(BotView)}
    assert fields == {"role", "obs", "pose", "preset", "grid", "rng"}
    assert not any(isinstance(getattr(view, f), HideSeekCore) for f in fields)
    assert view.pose == core.own_pose(C.HIDER)
    with pytest.raises(dataclasses.FrozenInstanceError):
        view.pose = (0.0, 0.0, 0.0)  # type: ignore[misc]


def test_view_reconstructs_visible_opponent_only() -> None:
    core = HideSeekCore()
    core.reset(seed=0, preset="B")
    place(core, seeker=(-6, 3, EAST), hider=(-3, 4, EAST), t=C.PREP_STEPS)
    vs = make_bot_view(core, C.SEEKER, np.random.default_rng(0))
    assert vs.opp_position_if_visible() == pytest.approx((-3.0, 4.0), abs=1e-5)
    place(core, seeker=(-6, 3, WEST), hider=(-1.5, 4, EAST), t=C.PREP_STEPS)
    assert make_bot_view(core, C.SEEKER, np.random.default_rng(0)).opp_position_if_visible() is None


def test_seeker_visit_map_ring_needs_line_of_sight() -> None:
    """Cells inside the Seeker's ring count as seen only with line of sight (PRELAUNCH change 1)."""
    core = HideSeekCore()
    core.reset(seed=0, preset="B")
    place(core, seeker=(-0.75, 3.25, WEST), hider=(-6, -6, EAST), t=C.PREP_STEPS)
    bot = SeekerBot("medium")
    bot.reset(np.random.default_rng(0))
    view = make_bot_view(core, C.SEEKER, np.random.default_rng(0))
    bot._setup_map(view)
    bot._update_visit_map(view)

    def seen(x: float, y: float) -> bool:
        k = int(np.argmin(np.hypot(bot._vx - x, bot._vy - y)))
        assert math.hypot(bot._vx[k] - x, bot._vy[k] - y) < 1e-9
        return bool(np.isfinite(bot._seen_t[k]))

    assert seen(-0.25, 3.25)  # behind the Seeker, inside the ring, same side of the divider
    assert seen(-0.75, 2.25)  # beside it, inside the ring
    assert not seen(0.75, 3.25)  # inside the 2 m ring but across the divider
    assert not seen(0.75, 2.75)
    assert seen(-3.25, 3.25)  # in the cone, clear line of sight


@pytest.mark.parametrize("name", C.PRESET_NAMES)
def test_astar_paths_are_free_connected_and_shortest(name: str) -> None:
    g = get_graph(name)
    rng = np.random.default_rng(3)
    for _ in range(10):
        a, b = (int(v) for v in rng.choice(g.free_cells, size=2, replace=False))
        path = g.astar(a, b)
        assert path is not None and path[0] == a and path[-1] == b
        assert all(g.free_flat[k] for k in path)
        length = 0.0
        for u, v in zip(path, path[1:]):
            iu, ju = divmod(u, g.n)
            iv, jv = divmod(v, g.n)
            assert max(abs(iu - iv), abs(ju - jv)) == 1
            length += math.hypot(iu - iv, ju - jv) * g.grid.cell
        dist, parent = g.dijkstra(a)
        assert length == pytest.approx(dist[b], abs=1e-9)
        assert g.path_from_parents(parent, b)[0] == a


def test_heading_to_action() -> None:
    assert heading_to_action(1, 0) == 0
    assert heading_to_action(1, 1) == 1
    assert heading_to_action(0, 1) == 2
    assert heading_to_action(-1, 0) == 4
    assert heading_to_action(0, -1) == 6
    assert heading_to_action(1, -1) == 7
    assert heading_to_action(0, 0) == C.ACTION_STAY


def test_vectorized_los_matches_scalar() -> None:
    walls = get_preset("A").interior
    rng = np.random.default_rng(0)
    q = rng.uniform(-7, 7, size=(500, 2))
    for p in rng.uniform(-7, 7, size=(5, 2)):
        vec = segments_blocked(p[0], p[1], q[:, 0], q[:, 1], walls)
        ref = [segment_blocked(p[0], p[1], x, y, walls) for x, y in q]
        assert vec.tolist() == ref


def test_difficulty_sampling() -> None:
    rng = np.random.default_rng(0)
    for d in DIFFICULTIES:
        r = DIFFICULTY_RANGES[d]
        for _ in range(50):
            p = sample_params(d, rng)
            assert 0.05 <= p.epsilon <= 0.20 and r.epsilon[0] <= p.epsilon <= r.epsilon[1]
            assert 0.9 <= p.speed_scale <= 1.0  # +-10% band, capped at the role's maximum
            assert 1 <= p.replan <= 4
            assert 0.4 <= p.lookahead_s <= 1.2
    assert DIFFICULTY_RANGES["easy"].epsilon[0] > DIFFICULTY_RANGES["hard"].epsilon[1]
    with pytest.raises(KeyError):
        sample_params("impossible", rng)


def play(seeker, hider, n: int, seed0: int = 0) -> tuple[float, float]:
    """Capture rate and mean Hider survival ratio over ``n`` seeded episodes."""
    core = HideSeekCore()
    captures, survival = 0, []
    for ep in range(n):
        s_core, s_s, s_h = np.random.SeedSequence(seed0 + ep).spawn(3)
        core.reset(seed=int(s_core.generate_state(1)[0]))
        rs, rh = np.random.default_rng(s_s), np.random.default_rng(s_h)
        seeker.reset(rs)
        hider.reset(rh)
        while True:
            a = seeker.act(make_bot_view(core, C.SEEKER, rs))
            b = hider.act(make_bot_view(core, C.HIDER, rh))
            out = core.step(a, b)
            if out.is_last:
                break
        captures += int(out.is_terminal)
        survival.append(core.t / C.T_MAX)
    return captures / n, float(np.mean(survival))


@pytest.mark.parametrize("difficulty", DIFFICULTIES)
def test_bots_run_all_difficulties(difficulty: str) -> None:
    cap, surv = play(SeekerBot(difficulty), HiderBot(difficulty), n=3, seed0=100)
    assert 0.0 <= cap <= 1.0 and 0.0 < surv <= 1.0


def test_bots_are_deterministic_given_seeds() -> None:
    assert play(SeekerBot(), HiderBot(), n=3, seed0=7) == play(SeekerBot(), HiderBot(), n=3, seed0=7)


@pytest.mark.slow
def test_medium_seeker_beats_random_seeker_vs_random_walk_hider() -> None:
    bot_cap, _ = play(SeekerBot("medium"), RandomWalkPolicy(), n=200)
    rnd_cap, _ = play(RandomPolicy(), RandomWalkPolicy(), n=200)
    print(f"\ncapture rate vs random-walk Hider: medium Seeker {bot_cap:.3f}, random Seeker {rnd_cap:.3f}")
    assert bot_cap > rnd_cap


@pytest.mark.slow
def test_medium_hider_outlives_random_hider_vs_medium_seeker() -> None:
    _, bot_surv = play(SeekerBot("medium"), HiderBot("medium"), n=200)
    _, rnd_surv = play(SeekerBot("medium"), RandomPolicy(), n=200)
    print(f"\nsurvival vs medium Seeker: medium Hider {bot_surv:.3f}, random Hider {rnd_surv:.3f}")
    assert bot_surv > rnd_surv


@pytest.mark.parametrize("preset,seeker,hider", [("A", (-3.0, 1.0), (-3.0, 0.2)), ("C", (4.0, 4.0), (4.6, 4.6))])
def test_hider_bot_escapes_during_the_burst_window(preset, seeker, hider) -> None:
    """HiderBot v3: right after tag 1 it runs from the Seeker instead of trading distance for cover.

    The Seeker chases straight at it for the whole escape window, max(burst, cooldown) steps, so
    the last step is the first one on which tag 2 is possible again. With the env-v3 values
    (7-step burst at 1.55 m/s, 8-step cooldown) the bot with its escape disabled ends at a median
    1.11 m (A) and 1.16 m (C) and is re-tagged in 2 and 3 of the 8 seeds; v3 reaches 2.08 m and
    1.84 m and is never re-tagged. (At env-v2, a 10-step burst at 1.7 m/s, this test ran over the
    burst only with a 1.8 m bar: v2 1.06 / 1.41 m, v3 2.62 / 1.93 m.)
    """
    from hideseek.bots.astar import heading_to_action

    seps = []
    for seed in range(8):
        core = HideSeekCore()
        core.reset(seed=0, preset=preset)
        place(core, seeker=(*seeker, 0.0), hider=(*hider, 0.0), t=C.PREP_STEPS)
        bot = HiderBot("hard")
        rh = np.random.default_rng(seed)
        bot.reset(rh)
        bot.act(make_bot_view(core, C.HIDER, rh))  # sees the Seeker beside it
        assert core.step(C.ACTION_STAY, C.ACTION_STAY).info["tag1"]
        for _ in range(max(C.HIDER_BURST_STEPS, C.TAG_COOLDOWN_STEPS)):
            sx, sy, _ = core.own_pose(C.SEEKER)
            hx, hy, _ = core.own_pose(C.HIDER)
            chase = heading_to_action(hx - sx, hy - sy)  # a Seeker that always runs straight at the Hider
            out = core.step(chase, bot.act(make_bot_view(core, C.HIDER, rh)))
            assert not out.info["tag2"]
        sx, sy, _ = core.own_pose(C.SEEKER)
        hx, hy, _ = core.own_pose(C.HIDER)
        seps.append(math.hypot(hx - sx, hy - sy))
    assert np.median(seps) >= 1.6, seps
