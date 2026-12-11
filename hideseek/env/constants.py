"""Every numeric constant of the environment (AGENTS.md §3). Nothing else may hard-code these.

Units are SI (metres, seconds, radians unless a name says ``_DEG``). The world frame is centred at
(0, 0) with x, y in [-ARENA_HALF, ARENA_HALF].

This module imports only the standard library (core import rule, AGENTS.md §11).
"""

from __future__ import annotations

import math

# --- Roles -------------------------------------------------------------------------------------
SEEKER: int = 0
HIDER: int = 1
ROLE_NAMES: tuple[str, str] = ("seeker", "hider")

# --- Arena and presets (§3.1) --------------------------------------------------------------------
ARENA_SIZE: float = 15.0  # m, side length of the square arena
ARENA_HALF: float = ARENA_SIZE / 2.0  # m, 7.5
WALL_THICKNESS: float = 0.3  # m, interior walls
PERIMETER_THICKNESS: float = 1.0  # m, solid perimeter slabs placed just outside the arena
AGENT_RADIUS: float = 0.5  # m, both agents are discs
PILLAR_HALF: float = 0.75  # m, half side of the 1.5 m preset-D pillars

# Interior walls, axis-aligned rectangles (x0, y0, x1, y1) in metres.
PRESET_WALLS: dict[str, tuple[tuple[float, float, float, float], ...]] = {
    # A: two L-corners
    "A": (
        (-4.5, 1.5, -1.5, 1.8),
        (-1.8, 1.8, -1.5, 4.5),
        (1.5, -1.8, 4.5, -1.5),
        (1.5, -4.5, 1.8, -1.8),
    ),
    # B: centre island (env-v3). One vertical wall at x = 0, y in [-4.5, 4.5], leaving 3.0 m
    # passages at the top (y in [4.5, 7.5]) and bottom (y in [-7.5, -4.5]): a loop around the
    # island instead of two dead-end halves joined by one doorway (env-v2 and earlier).
    "B": ((-0.15, -4.5, 0.15, 4.5),),
    # C: corner room with doors at y in [4.2, 5.8] (west wall) and x in [4.2, 5.8] (south wall)
    "C": (
        (2.35, 2.5, 2.65, 4.2),
        (2.35, 5.8, 2.65, 7.5),
        (2.35, 2.35, 4.2, 2.65),
        (5.8, 2.35, 7.5, 2.65),
    ),
    # D: "pillars" (PRELAUNCH change 4), six 1.5 x 1.5 m blocks centred at x in {-4, 0, 4},
    # y in {-2.5, 2.5}: loops and left/right branch points. Narrowest gap 2.5 m (between columns).
    "D": tuple(
        (cx - PILLAR_HALF, cy - PILLAR_HALF, cx + PILLAR_HALF, cy + PILLAR_HALF)
        for cy in (-2.5, 2.5)
        for cx in (-4.0, 0.0, 4.0)
    ),
}
PRESET_NAMES: tuple[str, ...] = ("A", "B", "C", "D")

# --- Time (§3.2) ---------------------------------------------------------------------------------
DT: float = 0.2  # s per step
T_MAX: int = 150  # steps per episode
PREP_STEPS: int = 30  # prep phase is t < PREP_STEPS

# --- Actions and kinematics (§3.3) ---------------------------------------------------------------
NUM_ACTIONS: int = 9  # 0..7 = E, NE, N, NW, W, SW, S, SE; 8 = STAY
ACTION_STAY: int = 8
ACTION_ANGLES: tuple[float, ...] = tuple(k * math.pi / 4.0 for k in range(8))  # rad, world frame
SEEKER_SPEED: float = 1.15  # m/s
HIDER_SPEED: float = 1.0  # m/s
MAX_TURN_PER_STEP: float = math.pi / 4.0  # rad, 45 deg heading slew limit

# --- Perception (§3.4) ---------------------------------------------------------------------------
SEEKER_CONE_DEG: float = 90.0  # full cone angle
HIDER_CONE_DEG: float = 135.0
SEEKER_RING_RADIUS: float = 2.0  # m
HIDER_RING_RADIUS: float = 3.0  # m, env-v2 calibration, kept at env-v3 (was 3.5; docs/CALIBRATION.md)
CONE_DEG: tuple[float, float] = (SEEKER_CONE_DEG, HIDER_CONE_DEG)  # indexed by role
RING_RADIUS: tuple[float, float] = (SEEKER_RING_RADIUS, HIDER_RING_RADIUS)  # indexed by role

# Default values of the behaviour flags (§3.3, §3.4, §3.6, §13).
SEEKER_BLIND_IN_PREP: bool = True
RING_REQUIRES_LOS: bool = True  # PRELAUNCH change 1: rings need line of sight (no wallhack)
LOS_REWARD_USES_RING: bool = False

# --- Tagging (§3.5) ------------------------------------------------------------------------------
TAG_DISTANCE: float = 1.0  # m, centre distance
TAG_COOLDOWN_STEPS: int = 8  # PRELAUNCH change 2 (was 5)
HIDER_BURST_SPEED: float = 1.55  # m/s, env-v3 calibration (env-v2 1.7; change 2 started at 1.6; was 1.4)
HIDER_BURST_STEPS: int = 7  # env-v3 calibration (env-v2 10; change 2 started at 8; was 3)
SEEKER_SLOW_FACTOR: float = 0.5  # -> 0.575 m/s
SEEKER_SLOW_STEPS: int = 8  # PRELAUNCH change 2 (was 2)

# --- Rewards (§3.6), Seeker perspective; Hider reward = -Seeker reward ----------------------------
REWARD_VISIBLE: float = 0.02
REWARD_HIDDEN: float = -0.02
REWARD_TAG1: float = 3.0
REWARD_TAG2: float = 10.0

# --- Observation (§3.7) --------------------------------------------------------------------------
NUM_LIDAR_RAYS: int = 16
LIDAR_ANGLES_DEG: tuple[float, ...] = tuple(22.5 * k for k in range(NUM_LIDAR_RAYS))
LIDAR_NORM: float = 21.2132  # m, ~ ARENA_SIZE * sqrt(2)
POS_NORM: float = ARENA_HALF  # 7.5 m
# m/s, max speed of any agent (the Hider's burst). Derived so it always equals the top speed and
# ego_vel stays in [-1, 1] (PRELAUNCH change 3; 1.55 at env-v3, 1.7 at env-v2; was 1.4). tests/test_obs.py pins it.
VEL_NORM: float = max(SEEKER_SPEED, HIDER_SPEED, HIDER_BURST_SPEED)
REL_NORM: float = ARENA_SIZE  # 15 m
TIME_NORM: float = float(T_MAX)  # 150 steps

OBS_DIM: int = 28
# (key, start, stop) in the exact flat order of §3.7.
OBS_LAYOUT: tuple[tuple[str, int, int], ...] = (
    ("lidar", 0, 16),
    ("ego_pose", 16, 20),
    ("ego_vel", 20, 22),
    ("opp_rel", 22, 24),
    ("opp_visible", 24, 25),
    ("prep_timer", 25, 26),
    ("is_injured", 26, 27),
    ("tag_cooldown", 27, 28),
)
PUBLIC_OBS_KEYS: tuple[str, ...] = tuple(k for k, _, _ in OBS_LAYOUT)
PRIV_STATE_DIM: int = 16

# --- Spawning (§3.9) -----------------------------------------------------------------------------
SPAWN_WALL_CLEARANCE: float = 0.6  # m, min distance from an agent centre to any wall
SPAWN_MIN_SEPARATION: float = 4.0  # m, min centre distance between the agents
SPAWN_MAX_TRIES: int = 10_000

# --- A* occupancy grid (§4) ----------------------------------------------------------------------
ASTAR_CELL: float = 0.25  # m
ASTAR_INFLATION: float = 0.5  # m, walls inflated by this much

# --- Performance target (§3.10) ------------------------------------------------------------------
TARGET_STEPS_PER_SEC: float = 10_000.0
