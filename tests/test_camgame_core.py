"""Camera game: camera orientation and occlusion, turn-in-place, contact re-arming, timeouts (docs/CAMGAME.md).

Geometry-specific tests pin the pillars layout D (their poses are chosen around its pillars); the rule tests
run on both layouts. Hallway-map structure is tested in tests/test_camgame_layouts.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hideseek.camgame import constants as C
from hideseek.camgame.camera import AGENT_COLORS
from hideseek.camgame.core import CamGameConfig, CamGameCore, decode_action, encode_action
from hideseek.camgame.grid import label_of, walkable_index

NOOP = encode_action(0, 1)
LEFT = encode_action(0, 2)
RIGHT = encode_action(0, 0)
FWD = encode_action(1, 1)


def place(core: CamGameCore, seeker: tuple[float, float, float], hider: tuple[float, float, float]) -> None:
    """Test helper: put both agents at given poses (headings on the 45 deg grid) and refresh the cameras."""
    core._x = [seeker[0], hider[0]]
    core._y = [seeker[1], hider[1]]
    core._th = [seeker[2], hider[2]]
    core._render()


def blue_columns(img: np.ndarray) -> np.ndarray:
    """Image columns containing clearly Hider-coloured (blue) pixels."""
    f = img.astype(float)
    mask = (f[..., 2] > 2.0 * f[..., 0]) & (f[..., 2] > 1.6 * f[..., 1]) & (f[..., 2] > 60)
    return np.flatnonzero(mask.any(axis=0))


PILLARS = CamGameConfig(layout="D")


@pytest.fixture()
def core() -> CamGameCore:
    c = CamGameCore(PILLARS)
    c.reset(seed=0)
    return c


@pytest.mark.parametrize("layout", ["D", "H"])
def test_reset_is_reproducible_and_spawn_rules_hold(layout: str) -> None:
    a, b = CamGameCore(CamGameConfig(layout=layout)), CamGameCore(CamGameConfig(layout=layout))
    for seed in range(20):
        oa, ob = a.reset(seed=seed), b.reset(seed=seed)
        assert np.array_equal(oa[0]["image"], ob[0]["image"]) and np.array_equal(oa[1]["pose"], ob[1]["pose"])
        (sx, sy, sth), (hx, hy, hth) = a.own_pose(0), a.own_pose(1)
        assert math.hypot(sx - hx, sy - hy) >= C.SPAWN_MIN_SEPARATION
        assert a.preset.clearance(sx, sy) >= C.SPAWN_WALL_CLEARANCE and a.preset.clearance(hx, hy) >= C.SPAWN_WALL_CLEARANCE
        assert not a.labels(C.SEEKER)["in_view"], "the Hider must spawn outside the Seeker's view"
        for th in (sth, hth):
            assert abs(th / C.YAW_STEP - round(th / C.YAW_STEP)) < 1e-9


def test_observation_keys_are_public_only(core: CamGameCore) -> None:
    obs = core.observe()
    for o in obs:
        assert set(o) == {"image", "map", "pose", "clock"}
        assert o["image"].shape == (C.IMAGE_SIZE, C.IMAGE_SIZE, 3) and o["image"].dtype == np.uint8


def test_camera_orientation_left_right_and_centre(core: CamGameCore) -> None:
    # Seeker at (-6, 5.5) facing +x in the open north band; Hider 3 m ahead, then 25 deg left and right.
    for bearing, side in ((0.0, "centre"), (math.radians(25), "left"), (math.radians(-25), "right")):
        place(core, (-6.0, 5.5, 0.0), (-6.0 + 3 * math.cos(bearing), 5.5 + 3 * math.sin(bearing), math.pi))
        assert core.labels(C.SEEKER)["in_view"]
        cols = blue_columns(core.observe()[C.SEEKER]["image"])
        assert cols.size > 0
        mid = cols.mean()
        if side == "centre":
            assert abs(mid - (C.IMAGE_SIZE - 1) / 2) < 3
        elif side == "left":
            assert mid < C.IMAGE_SIZE / 2 - 5
        else:
            assert mid > C.IMAGE_SIZE / 2 + 5
    # 60 deg to the right: outside the Seeker's 90 deg view (in line of sight).
    place(core, (-6.0, 5.5, 0.0), (-5.0, 5.5 - 2 * math.sin(math.radians(60)), 0.0))
    assert not core.labels(C.SEEKER)["in_view"] and core.labels(C.SEEKER)["los"]
    assert blue_columns(core.observe()[C.SEEKER]["image"]).size == 0


def test_hider_camera_is_wider(core: CamGameCore) -> None:
    # The Seeker stands 60 deg to the Hider's right: inside the Hider's 135 deg view.
    place(core, (-5.0, 5.5 - 2 * math.sin(math.radians(60)), 0.0), (-6.0, 5.5, 0.0))
    assert core.labels(C.HIDER)["in_view"]


def test_pillar_occludes_and_los_separates_cover_from_looking_away(core: CamGameCore) -> None:
    # Pillar at x in [-4.75, -3.25], y in [-3.25, -1.75]. Seeker west of it, Hider east of it.
    place(core, (-6.5, -2.5, 0.0), (-2.0, -2.5, math.pi))
    lab = core.labels(C.SEEKER)
    assert not lab["in_view"] and not lab["los"], "behind the pillar: no image, no line of sight"
    assert blue_columns(core.observe()[C.SEEKER]["image"]).size == 0
    # Same Hider, Seeker steps north of the pillar's shadow and faces away: line of sight, not in view.
    place(core, (-6.5, 0.0, math.pi), (-2.0, -0.5, 0.0))
    lab = core.labels(C.SEEKER)
    assert lab["los"] and not lab["in_view"]


def test_turn_in_place_and_egocentric_translation(core: CamGameCore) -> None:
    place(core, (-6.0, 0.0, 0.0), (5.0, 5.0, 0.0))
    x0, y0, _ = core.own_pose(C.SEEKER)
    core.step(LEFT, NOOP)
    x, y, th = core.own_pose(C.SEEKER)
    assert (x, y) == (x0, y0) and abs(th - math.pi / 4) < 1e-9
    core.step(RIGHT, NOOP)
    core.step(RIGHT, NOOP)
    assert abs(core.own_pose(C.SEEKER)[2] + math.pi / 4) < 1e-9
    # Facing -45 deg, "left" (ego 90 deg) moves toward world +45 deg.
    core.step(encode_action(3, 1), NOOP)
    x2, y2, _ = core.own_pose(C.SEEKER)
    d = C.SEEKER_SPEED * C.DT
    assert np.allclose((x2 - x0, y2 - y0), (d * math.cos(math.pi / 4), d * math.sin(math.pi / 4)), atol=1e-9)


def test_walls_block_movement(core: CamGameCore) -> None:
    place(core, (-7.0 + 0.05, 0.0, math.pi), (5.0, 5.0, 0.0))  # at the west wall, facing it
    for _ in range(5):
        core.step(FWD, NOOP)
    x, _, _ = core.own_pose(C.SEEKER)
    assert x >= -core.layout.half + C.AGENT_RADIUS - 1e-6


def _tag_setup(freeze: int = 15, steps: int = 300, turn: bool = True, layout: str = "D") -> CamGameCore:
    c = CamGameCore(CamGameConfig(freeze_steps=freeze, round_steps=steps, seeker_turn_while_frozen=turn, render=False,
                                  layout=layout))
    c.reset(seed=1)
    place(c, (-6.0, 0.0, 0.0), (-5.2, 0.0, 0.0))  # 0.8 m apart: in contact
    return c


def test_sustained_contact_scores_once() -> None:
    c = _tag_setup()
    tags = [c.step(NOOP, NOOP).info["tag"] for _ in range(60)]
    assert sum(tags) == 1 and tags[0]


def test_tag_reward_and_freeze() -> None:
    c = _tag_setup()
    st = c.step(NOOP, NOOP)
    assert st.info["tag"] and st.reward.tolist() == [1.0, -1.0]
    assert st.obs[0]["clock"][1] == pytest.approx(1.0) and st.obs[1]["clock"][1] == pytest.approx(1.0)
    # Frozen Seeker: forward does not translate; it may still turn.
    x0 = c.own_pose(C.SEEKER)[0]
    c.step(encode_action(1, 2), NOOP)
    x, _, th = c.own_pose(C.SEEKER)
    assert x == x0 and abs(th - math.pi / 4) < 1e-9


def test_frozen_seeker_cannot_turn_when_disabled() -> None:
    c = _tag_setup(turn=False)
    c.step(NOOP, NOOP)
    c.step(LEFT, NOOP)
    assert c.own_pose(C.SEEKER)[2] == 0.0


def test_separation_and_recontact_during_pause_do_not_score() -> None:
    c = _tag_setup(freeze=15)
    assert c.step(NOOP, NOOP).info["tag"]
    c._x[1] = -3.0  # separate (2 m)
    for _ in range(3):
        assert not c.step(NOOP, NOOP).info["tag"]
    c._x[1] = -5.3  # back in contact while the Seeker is still frozen
    tags = [c.step(NOOP, NOOP).info["tag"] for _ in range(20)]  # pause expires while touching
    assert sum(tags) == 0, "contact that starts during the pause, or persists past it, never scores"
    c._x[1] = -3.0  # separate after the pause: re-arms
    assert not c.step(NOOP, NOOP).info["tag"]
    c._x[1] = -5.3  # fresh contact
    assert c.step(NOOP, NOOP).info["tag"]
    assert c.state()["score"] == 2


def test_post_release_recontact_scores() -> None:
    c = _tag_setup(freeze=15)
    assert c.step(NOOP, NOOP).info["tag"]
    c._x[1] = -3.0
    tags = []
    for k in range(15):
        tags.append(c.step(NOOP, NOOP).info["tag"])
    assert c.labels(0)["armed"], "re-armed at the end of the first step with the freeze over and bodies apart"
    c._x[1] = -5.5
    assert c.step(NOOP, NOOP).info["tag"] and sum(tags) == 0


def test_timeout_during_pause_ends_round() -> None:
    c = _tag_setup(freeze=15, steps=6)
    out = [c.step(NOOP, NOOP) for _ in range(6)]
    assert out[0].info["tag"] and out[-1].is_last and not any(o.is_last for o in out[:-1])
    assert c.labels(0)["freeze"] > 0
    with pytest.raises(RuntimeError):
        c.step(NOOP, NOOP)


def test_action_codec_round_trip() -> None:
    for a in range(C.NUM_ACTIONS):
        assert encode_action(*decode_action(a)) == a
    with pytest.raises(ValueError):
        decode_action(C.NUM_ACTIONS)


@pytest.mark.parametrize("layout,k_range", [("D", (800, 1000)), ("H", (1100, 1700)), ("G0", (900, 2304))])
def test_belief_labels_are_walkable(layout: str, k_range: tuple[int, int]) -> None:
    c = CamGameCore(CamGameConfig(layout=layout, render=False))
    rng = np.random.default_rng(0)
    cells, lookup = walkable_index(layout)
    h = c.layout.half
    for _ in range(400):
        x, y = rng.uniform(-h + 0.5, h - 0.5, size=2)
        if c.layout.clearance(x, y) >= C.AGENT_RADIUS:
            assert walkable_index(layout)[1][label_of(x, y, layout)] >= 0
    assert k_range[0] < cells.size < k_range[1]


@pytest.mark.parametrize("layout,min_checked", [("D", 5), ("H", 2)])  # H is enclosed: random states rarely see the opponent
def test_hidden_opponent_never_reaches_pixels(layout: str, min_checked: int) -> None:
    """Whenever the label says not in view, no Hider-coloured pixel is in the Seeker's image, and a
    clearly visible Hider always is (random states)."""
    c = CamGameCore(CamGameConfig(layout=layout))
    rng = np.random.default_rng(3)
    checked = 0
    for seed in range(300):
        c.reset(seed=seed)
        for _ in range(int(rng.integers(0, 20))):
            c.step(int(rng.integers(C.NUM_ACTIONS)), int(rng.integers(C.NUM_ACTIONS)))
        lab = c.labels(C.SEEKER)
        cols = blue_columns(c.observe()[C.SEEKER]["image"])
        if not lab["in_view"]:
            assert cols.size == 0
        elif lab["opp_pixels"] >= 8:  # thinner slivers can blend with a wall edge in the 2x box filter
            assert cols.size > 0
            checked += 1
    assert checked > min_checked
    assert AGENT_COLORS[C.HIDER][2] > 0.9


@pytest.mark.parametrize("layout,min_samples", [("D", 12), ("H", 6)])
def test_camera_detection_matches_geometry(layout: str, min_samples: int) -> None:
    """The camera-only detector finds a visible opponent near its true position and never reports one
    that is out of view (it reads pixels only)."""
    from hideseek.camgame.detect import detect_opponent

    c = CamGameCore(CamGameConfig(layout=layout))
    rng = np.random.default_rng(5)
    errs, false_pos = [], 0
    for seed in range(200):
        c.reset(seed=seed)
        for _ in range(int(rng.integers(0, 30))):
            c.step(int(rng.integers(C.NUM_ACTIONS)), int(rng.integers(C.NUM_ACTIONS)))
        for role in (C.SEEKER, C.HIDER):
            lab = c.labels(role)
            est = detect_opponent(c.observe()[role]["image"], role, c.own_pose(role))
            if not lab["in_view"]:
                false_pos += est is not None
            elif est is not None and lab["opp_pixels"] >= 8:
                tx, ty = (float(v) * C.CANVAS_HALF for v in lab["opp_pos"])
                d = math.hypot(*(np.array(c.own_pose(role)[:2]) - (tx, ty)))
                errs.append(math.hypot(est[0] - tx, est[1] - ty) / max(d, 1.0))
    assert false_pos == 0
    assert len(errs) > min_samples and np.median(errs) < 0.15, np.median(errs)


def test_hider_speed_boost_after_a_tag() -> None:
    """After each tag the Hider moves at the boost speed for HIDER_BURST_STEPS steps, then at its base speed."""
    c = _tag_setup(freeze=30)
    assert c.step(NOOP, NOOP).info["tag"]
    fwd = encode_action(1, 1)
    steps = []
    for _ in range(C.HIDER_BURST_STEPS + 2):
        x0, y0, _ = c.own_pose(C.HIDER)
        c.step(NOOP, fwd)
        x1, y1, _ = c.own_pose(C.HIDER)
        steps.append(math.hypot(x1 - x0, y1 - y0))
    assert np.allclose(steps[:C.HIDER_BURST_STEPS], C.HIDER_BURST_SPEED * C.DT)
    assert np.allclose(steps[C.HIDER_BURST_STEPS:], C.HIDER_SPEED * C.DT)


def test_bodies_passing_through_each_other_within_a_step_still_tag() -> None:
    """At high speed two bodies can cross within one step; the tag uses the closest approach during the step."""
    from hideseek.camgame.core import closest_approach

    assert closest_approach((1.0, 0.3), (-1.0, 0.3)) == pytest.approx(0.3)
    assert closest_approach((2.0, 0.0), (1.5, 0.0)) == pytest.approx(1.5)
    c = CamGameCore(CamGameConfig(round_steps=50, render=False, layout="D", seeker_speed=5.0, hider_speed=5.0,
                                  hider_burst_speed=5.0))
    c.reset(seed=1)
    place(c, (-6.5, 0.15, 0.0), (-5.5, -0.15, math.pi))  # facing each other, 1.04 m apart, both moving 1 m forward
    st = c.step(FWD, FWD)
    assert c.labels(C.SEEKER)["dist"] > C.TAG_DISTANCE, "they end the step apart"
    assert st.info["tag"], "crossed within the step: must score"


def test_label_of_a_corner_position_falls_back_to_the_nearest_walkable_cell() -> None:
    """The position that crashed the Hider pilot (G22): outside the sampled walkable mask, labelled with the nearest
    walkable cell; walkable positions keep their own cell."""
    from hideseek.camgame.grid import cell_centers, cell_of, label_of, walkable_mask

    x, y = -4.950, 4.300
    k = label_of(x, y, "G22")
    m = walkable_mask("G22")
    assert m[k] and not m[cell_of(x, y)]
    assert np.hypot(*(cell_centers()[k] - (x, y))) < 1.0
    xs, ys = cell_centers()[np.flatnonzero(m)[:50]].T
    assert all(label_of(a, b, "G22") == cell_of(a, b) for a, b in zip(xs, ys))
