"""Every number of the camera game (docs/CAMGAME.md). Nothing else in ``hideseek/camgame`` hard-codes these.

The camera game is a separate experiment from the frozen ``env-v3`` vector game (``hideseek/env``). It
re-uses that package's wall geometry, collision code, spawn clearances and agent radius, so the
floor plan, movement and occlusion all come from one set of rectangles.

Units are SI (metres, seconds, radians unless a name says ``_DEG``). Standard library only.
"""

from __future__ import annotations

import math

from hideseek.env import constants as LC

# --- Roles (same indices as the legacy game) ------------------------------------------------------
SEEKER: int = LC.SEEKER
HIDER: int = LC.HIDER
ROLE_NAMES: tuple[str, str] = LC.ROLE_NAMES

# --- Arena -------------------------------------------------------------------------------------------
LAYOUT: str = "H"  # 20 x 20 m hallway map (decided 2026-12-06 ~23:10; was "D", the env-v3 pillars). See layouts.py
AGENT_RADIUS: float = 0.35  # m, collision radius (was 0.5 until 2026-12-07: players kept catching wall corners)
SPRITE_HALF_WIDTH: float = 0.35  # m, half-width of the character sprite (billboard) and of the line-of-sight silhouette
WALL_HEIGHT: float = 2.5  # m, every wall and pillar (taller than the agents, so walls occlude fully)
AGENT_HEIGHT: float = 1.5  # m, agents are vertical cylinders
EYE_HEIGHT: float = 1.2  # m, both cameras

# --- Time ---------------------------------------------------------------------------------------------
DT: float = 0.2  # s per step (legacy value)
ROUND_STEPS: int = 750  # 150 s (redesign, Kevin 2026-12-08 ~13:30, from runs/camgame/redesign/study_v1.json; was 450 = 90 s: at the ~3 m/s speeds: 3% of scripted rounds tag-free at 90 s, 14.5% at 60 s (runs/camgame/dev_speed/calibration.json; was 600 at walking speed)

# --- Actions ------------------------------------------------------------------------------------------
# A joint discrete action = translation * N_YAW + yaw.
# Translation: 0 = stay, k = 1..8 moves at full speed in the EGOCENTRIC direction (k - 1) * 45 deg,
# counter-clockwise from the camera's forward axis (1 forward, 3 left, 5 back, 7 right).
# Yaw: 0 = turn right (-YAW_STEP), 1 = keep heading, 2 = turn left (+YAW_STEP). Yaw works at zero speed.
N_TRANS: int = 9
N_YAW: int = 3
NUM_ACTIONS: int = N_TRANS * N_YAW  # 27
TRANS_ANGLES: tuple[float, ...] = (0.0,) + tuple(k * math.pi / 4.0 for k in range(8))  # index 0 unused
YAW_STEP: float = math.pi / 4.0  # rad per step (45 deg, the legacy heading slew limit)
HEADING_GRID: int = 8  # headings stay on multiples of YAW_STEP (spawn headings are drawn from this grid)
ACTION_NOOP: int = 0 * N_YAW + 1  # stay, keep heading
SEEKER_SPEED: float = 3.0  # m/s (decided 2026-12-07 ~10:15, Kevin: faster game; was the legacy 1.15)
HIDER_SPEED: float = 2.85  # m/s: Seeker 5% faster (Kevin allowed 5-10%; calibration rule picked 5%; was 1.0, a 15% gap)
SPEED: tuple[float, float] = (SEEKER_SPEED, HIDER_SPEED)

# --- Cameras ------------------------------------------------------------------------------------------
SEEKER_HFOV_DEG: float = LC.SEEKER_CONE_DEG  # 90, horizontal field of view
HIDER_HFOV_DEG: float = LC.HIDER_CONE_DEG  # 135
HFOV_DEG: tuple[float, float] = (SEEKER_HFOV_DEG, HIDER_HFOV_DEG)
VFOV_DEG: float = 90.0  # vertical field of view of both cameras (pixels are not square for the Hider)
IMAGE_SIZE: int = 64  # policy images are IMAGE_SIZE x IMAGE_SIZE RGB uint8
SUPERSAMPLE: int = 2  # rendered at SUPERSAMPLE x resolution, then box-filtered (anti-aliasing)
LOS_RAYS: int = 9  # rays across the opponent's silhouette for the hidden line-of-sight label

# --- Tagging and scoring ------------------------------------------------------------------------------
TAG_DISTANCE: float = 0.8  # m, centre distance for a tag: bodies touching (2 x 0.35 m) plus 0.1 m of reach
FREEZE_STEPS: int = 40  # 8 s (redesign, Kevin 2026-12-08 ~13:30: Hider out of sight at 95% of releases on open maps; was 25 = 5 s: (Kevin, 2026-12-07 ~11:45): Hider out of sight at 82% of releases vs 53% with the fair minimum
#                        of 2.2 s (runs/camgame/dev_chase/chase_study.json; minimum rule: runs/camgame/dev_speed/calibration.json)
SEEKER_TURN_WHILE_FROZEN: bool = True  # decided 2026-12-06 (docs/CAMGAME.md)
HIDER_BURST_SPEED: float = 1.55 * HIDER_SPEED  # 4.4175 m/s: the env-v3 boost ratio (1.55 / 1.0) at the new Hider speed
HIDER_BURST_STEPS: int = LC.HIDER_BURST_STEPS  # 7 steps (1.4 s) of boost after each tag (env-v3 value); decided 2026-12-07
REWARD_TAG: float = 1.0  # Seeker +1, Hider -1 per distinct physical tag

# --- Spawning (legacy rules) ----------------------------------------------------------------------------
SPAWN_WALL_CLEARANCE: float = LC.SPAWN_WALL_CLEARANCE  # 0.6 m
SPAWN_MIN_SEPARATION: float = LC.SPAWN_MIN_SEPARATION  # 4.0 m
SPAWN_MAX_TRIES: int = LC.SPAWN_MAX_TRIES

# --- Belief grid ----------------------------------------------------------------------------------------
GRID_CELL: float = 0.5  # m
CANVAS_HALF: float = 12.0  # m: every map lies inside [-12, 12]^2; poses are divided by this and the belief grid
#                            covers this canvas (48 x 48 cells) on every map, so one model can play many maps

# --- Seeds ------------------------------------------------------------------------------------------------
# Development seeds (tuning, scripted chases, demo clips) and evaluation seeds never overlap.
DEV_SEED0: int = 30_000
TRACKER_TRAIN_SEED0: int = 40_000
TRACKER_HELDOUT_SEED0: int = 50_000
EVAL_SEED0: int = 60_000
