# AGENTS.md — CMSC 848X Hide-and-Seek (DreamerV3 + privileged opponent supervision)

> This file is the single source of truth for coding agents (Claude Code, Codex, etc.) and humans.
> The same content is saved as `CLAUDE.md`. If code and this file disagree, stop and ask; do not guess.
> Repo: `gcrisolo/cmsc848x-hide-and-seek` · Deadline: Dec 8–10, 2026 · Team of 4.

---

## 0. TL;DR for agents

1. **Python 3.10, managed by [pixi](https://pixi.sh).** `pixi.toml` + `pixi.lock` are the only environment definition. Do not use conda, venv or bare `pip install`. Run everything through `pixi run …` (or inside `pixi shell`). The environment core is **pure NumPy**: `hideseek/env/{core,constants,geometry,presets,perception}.py` import only the standard library and NumPy. No torch, gym, gymnasium, matplotlib or any other framework/GUI library. `tests/test_core_imports.py` enforces this (see §11).
2. **The privileged information must never reach anything that runs at test time.** Section 6 lists the invariants, and tests enforce them. A failing leakage test blocks every merge.
3. Changes to vendored NM512 code go **only** through the patch points in §7.2, and each one is recorded in `dreamer/nm512/PATCHES.md`.
4. Run `pixi run test` (= `pytest -q`) before every commit, and `pixi run test-slow` (= `pytest -q -m slow`) before touching the env core.
5. Do not add dependencies, change reward constants, or change the observation layout without a human saying so in the PR.

---

## 1. Project in one paragraph

We study 1v1 **asymmetric** hide-and-seek in a 2D continuous arena. A DreamerV3 agent (NM512/dreamerv3-torch) gets one addition: an auxiliary **OpponentHead** on the RSSM model state `m_t = [h_t, z_t]`. During training, an occlusion-weighted MSE loss supervises the head with the opponent's true position, read from replay. At test time, the head and all privileged data are gone. The actor consumes only the latent state built from the agent's own local observation history.

We compare 4 methods:
- Recurrent PPO with an omniscient critic (Baker et al.)
- Vanilla DreamerV3
- DreamerV3 + privileged critic
- Ours

Training is two-staged: Stage 1 runs against randomized scripted opponents, and Stage 2 runs alternating, frozen-opponent self-play.

**Claim discipline** (from our literature audit): the head *encourages* an informative latent state. We **measure** posterior collapse; we never claim to prevent it. Alternating self-play is a practical protocol, not a proven-stable one.

---

## 2. Repository layout (target)

```
pixi.toml            # environment definition (Python 3.10 + pinned deps, tasks)
pixi.lock            # committed lockfile for linux-64, win-64, osx-arm64
hideseek/
  env/
    core.py          # HideSeekCore: joint 2-agent sim, pure NumPy, no gym
    geometry.py      # AABB walls, circle-vs-AABB collision, analytical ray casting
    presets.py       # Preset A/B/C/D wall lists + A* occupancy grids (cached)
    perception.py    # cone + ring + line-of-sight visibility
    constants.py     # every number in §3 lives here, nowhere else
    render.py        # matplotlib/numpy frame renderer for videos (not used in training)
    adapters/
      single_agent.py   # SingleAgentEnv(role, opponent): wraps core with a scripted/frozen opponent
      gymnasium_env.py  # Gymnasium API for PPO (flat 28-dim obs + priv_state in info)
      nm512_env.py      # old-gym (0.22) dict-obs API expected by NM512
  bots/
    astar.py         # grid A* on an inflated occupancy grid
    seeker_bot.py    # frontier search + intercept
    hider_bot.py     # A* + shadow-seeking cover
    view.py          # BotView: the ONLY object bots receive (own obs + static map)
  eval/
    evaluate.py      # batched evaluator (many envs, fixed seed list)
    metrics.py       # EpisodeRecord + aggregate(): capture/tag rates, steps to tags, survival, occlusion, RMSE_occ/vis, RMSE_imag(k)
    crossplay.py     # Stage 2 generation x generation matrix
  selfplay/
    opponent_pool.py # ckpt:/pool: opponent specs + per-episode 50/30/20 mixture
    frozen_opponent.py  # wraps a frozen Dreamer agent as an opponent policy
  runmeta.py         # run_meta.json traceability (not part of the env)
baselines/
  ppo_lstm_asym.py   # CleanRL-style recurrent PPO, actor=public obs, critic=public+priv_state
dreamer/
  nm512/             # vendored NM512/dreamerv3-torch @ 6ef8646 (MIT, keep LICENSE) + PATCHES.md
  hideseek_suite.py  # make_env glue for task 'hideseek_<role>'
configs/
  hideseek.yaml      # NM512 config blocks (see §7.4)
scripts/
  smoke_test.sh  budget.py  bot_occlusion.py  slurm/ (legacy Zaratan templates)
  make_tables.py     # report tables (mean ± 95% bootstrap CI across seeds) from runs/**/eval/*.json only
  lab/               # lab-workstation launchers (§10.1): launch_stage1.sh launch_ppo.sh status.sh stop_run.sh run_stage2_chain.sh (Stage 2 phase loop)
  viz/               # paper-figure scripts (headless Agg); outputs go to untracked scratch/out/ or runs/
    preview_env.py   # presets, cones/rings, lidar, a bot-vs-bot rollout -> scratch/out/preview_env.png
    minds_eye.py     # 3-panel mind's-eye videos (§8): record an episode to .npz, render offline
tests/
  test_geometry.py test_perception.py test_dynamics.py test_rewards.py test_obs.py
  test_core_imports.py test_bots.py test_adapters.py test_leakage.py test_nm512_adapter.py test_aux_head.py
  test_warm_start.py test_metrics.py test_evaluate.py test_preset_d.py test_runmeta.py test_selfplay.py test_minds_eye.py test_make_tables.py test_speed.py (slow)
```

---

## 3. Environment specification (authoritative)

All constants live in `hideseek/env/constants.py`. Units are SI. The world frame is centred at (0, 0), with x and y in [-7.5, 7.5].

### 3.1 Arena and presets
- The arena is 15 × 15 m, with solid perimeter walls. There is no out-of-bounds penalty.
- Interior walls are axis-aligned rectangles `(x0, y0, x1, y1)`, 0.3 m thick. Each `reset` samples a preset uniformly. The initial geometry is below; it may be tuned, but tests must keep passing.
  - **A, two L-corners:** `(-4.5,1.5,-1.5,1.8)`, `(-1.8,1.8,-1.5,4.5)`, `(1.5,-1.8,4.5,-1.5)`, `(1.5,-4.5,1.8,-1.8)`
  - **B, centre island** (env-v3, 2026-12-05): one vertical wall `(-0.15,-4.5,0.15,4.5)`, leaving 3.0 m passages at the top (y ∈ [4.5, 7.5]) and bottom (y ∈ [-7.5, -4.5]), so the Hider can loop around it. Up to env-v2, B was a full divider with one doorway at y ∈ [-0.8, 0.8] (`(-0.15,-7.5,0.15,-0.8)`, `(-0.15,0.8,0.15,7.5)`): two dead-end rooms, captured in 99–100% of medium-vs-medium episodes.
  - **C, corner room with two doors** (doors at y ∈ [4.2, 5.8] and x ∈ [4.2, 5.8]): `(2.35,2.5,2.65,4.2)`, `(2.35,5.8,2.65,7.5)`, `(2.35,2.35,4.2,2.65)`, `(5.8,2.35,7.5,2.65)`
  - **D, pillars** (added 2026-12-04, `docs/PRELAUNCH_PLAN.md` change 4): six 1.5 × 1.5 m blocks centred at x ∈ {−4, 0, 4}, y ∈ {−2.5, 2.5} (`PILLAR_HALF = 0.75`). The narrowest corridor is 2.5 m (between pillar columns). Loops and left/right splits; `tests/test_preset_d.py` pins geometry, spawning and passability.
- Agents are discs of radius 0.5 m. Agents collide with walls, not with each other; contact is what triggers a tag. Resolve collisions axis-separated: move along x, resolve, then move along y, resolve.

### 3.2 Time
- `dt = 0.2 s`, and `T = 150` steps.
- The prep phase is `t < 30`. The pursuit phase is `30 ≤ t < 150`.
- `t` counts completed steps; the reset observation has `t = 0`.

### 3.3 Actions and kinematics
- `Discrete(9)`: actions 0–7 are the compass directions E, NE, N, NW, W, SW, S, SE at full speed. Diagonals are normalized, so they also move at full speed. Action 8 is STAY (v = 0).
- Base speeds: Seeker 1.15 m/s, Hider 1.0 m/s.
- Heading θ slews toward the commanded direction by at most 45° per step. θ is held during STAY.
- **During prep, the Seeker is frozen**: v = 0, θ fixed, and its `opp_visible` is forced to 0 (flag `seeker_blind_in_prep=True`). The Hider moves freely.

### 3.4 Perception (per agent)
- The opponent is visible iff one of these holds:
  - (in the forward cone AND line of sight is unobstructed), OR
  - (centre distance ≤ ring radius AND line of sight is unobstructed).
- Seeker: 90° cone, 2.0 m ring. Hider: 135° cone, 3.0 m ring (env-v2 calibration, kept at env-v3; was 3.5 m).
- Line of sight means the segment between the two centres does not intersect any wall rectangle.
- Flag `ring_requires_los` defaults to `True` (changed 2026-12-04, `docs/PRELAUNCH_PLAN.md` change 1): the ring is 360° short-range awareness, not a wallhack. It stays a flag; `False` restores the old see-through-walls ring. The `SeekerBot` visit map follows the same rule.
- Cone range is unlimited inside the arena.

### 3.5 Tagging
- A tag is possible only when `t ≥ 30`, the centre distance is ≤ 1.0 m, and `tag_cooldown == 0`.
- **Tag 1:**
  - The Hider becomes injured.
  - `tag_cooldown = 8` steps.
  - The Hider bursts at 1.55 m/s for 7 steps.
  - The Seeker slows to 0.5× (0.575 m/s) for 8 steps.
  - These are the frozen `env-v3` values (2026-12-05). `docs/PRELAUNCH_PLAN.md` change 2 started at burst 1.6 m/s for 8 steps; the env-v2 calibration gate (`docs/CALIBRATION.md`) raised the burst to 10 steps at 1.7 m/s and cut the Hider ring to 3.0 m; the env-v3 re-calibration (after the preset-B island) cut the burst to 7 steps at 1.55 m/s. Before env-v2: cooldown 5, burst 1.4 m/s for 3 steps, slow for 2 steps.
- **Tag 2** (the Hider is injured and the cooldown is 0): the episode terminates.

### 3.6 Rewards (Seeker; Hider reward = −Seeker reward)
- Prep phase: 0.
- Pursuit phase, each step: +0.02 if the Hider is visible to the Seeker, otherwise −0.02. The visibility test uses the cone + LOS only (`los_reward_uses_ring=False`). **Open decision:** keep it a flag.
- Tag 1: +3.0. Tag 2: +10.0 (terminal).

### 3.7 Observation: 28 public dims, exact order
Each agent gets its own observation. Both formats exist:
- A **dict**, for NM512.
- A **flat** `float32[28]` in this order, for PPO.

| idx | key | dim | definition |
|---|---|---|---|
| 0–15 | `lidar` | 16 | ray distance to the nearest wall at fixed world angles 0°, 22.5°, …, 337.5°, ÷ 21.2132 m |
| 16–19 | `ego_pose` | 4 | x/7.5, y/7.5, sin θ, cos θ |
| 20–21 | `ego_vel` | 2 | vx/1.55, vy/1.55 (`VEL_NORM` = 1.55 = max speed of any agent, the Hider's burst; derived in `constants.py`; 1.7 at env-v2) |
| 22–23 | `opp_rel` | 2 | (x_opp − x)/15, (y_opp − y)/15 if visible; **exactly (0, 0)** otherwise |
| 24 | `opp_visible` | 1 | 1.0 or 0.0 |
| 25 | `prep_timer` | 1 | max(0, (30 − t)/30) |
| 26 | `is_injured` | 1 | Hider: own state. Seeker: the opponent's state. 1.0 after tag 1 |
| 27 | `tag_cooldown` | 1 | remaining cooldown steps ÷ `TAG_COOLDOWN_STEPS` (8) |

**Privileged keys** (training and analysis only; see §6):
- `priv_opp_pos` (2): the opponent's absolute x/7.5, y/7.5.
- `is_occluded` (1): 1 − `opp_visible`. This key is renamed `priv_is_occluded` inside NM512 dicts.
- `priv_state` (16): the full joint state for the PPO critic. Layout:
  - both agents' x/7.5, y/7.5, vx/1.55, vy/1.55, sin θ, cos θ (12 dims)
  - injured, cooldown/8, t/150, prep flag (4 dims)

### 3.8 Episode flags (NM512 convention)
- `is_first`: true on the reset observation.
- `is_last`: true at tag 2 or at t = 150.
- `is_terminal`: true **only** at tag 2. Time-limit ends are not terminal, so they have discount 1.

### 3.9 Spawning
Spawning uses rejection sampling in free space, with these conditions:
- each agent is at least 0.6 m from any wall
- the centre distance is ≥ 4.0 m
- the Hider is outside the Seeker's initial 90° cone

θ starts uniform. Use `np.random.Generator` seeded from `reset(seed=...)`. The same seed must reproduce the exact episode.

### 3.10 Performance target
The core must exceed **10,000 joint steps/s** on one CPU core, without rendering.
- Implement raycasting analytically, with a slab test vectorized over walls × rays.
- Do no per-step Python allocation in hot loops.
- `tests/test_speed.py` (marked `slow`) asserts this target.

### 3.11 Implementation conventions (approved 2026-11-26; tests pin them)
These resolve points the text above leaves open. Change them only by team decision.
1. **Phase of a step.** The step that advances `t → t+1` is prep iff `t < 30` before the step. Steps 0–29 are prep and steps 30–149 are pursuit. This phase decides the Seeker freeze, the reward and tag eligibility. `prep_timer` and the Seeker's prep blindness use the `t` of the observation.
2. **Motion vs heading.** An agent moves in the commanded compass direction at once. θ slews toward it by at most 45° per step and only orients the vision cone.
3. **`ego_vel`** is the realised, post-collision velocity: displacement / dt.
4. **Tag timers.** The cooldown, burst and slow counters update at the start of each step, before movement and the tag check. Right after tag 1 the observation shows `tag_cooldown = 1.0`. Tag 2 can happen at the earliest on the `TAG_COOLDOWN_STEPS`-th (8th) step after tag 1. The burst and slow apply to the `HIDER_BURST_STEPS` (7) and `SEEKER_SLOW_STEPS` (8) steps after the tag, so at env-v3 the burst ends 1 step before the cooldown (at env-v2 the 10-step burst outlasted it by 2).
5. **Shaping on tag steps.** The ±0.02 visibility term is added on every pursuit step, including tag steps. A tag-1 step pays 3.0 ± 0.02 and a tag-2 step pays 10.0 ± 0.02.
6. **Spawn clearance** is the distance from an agent's centre to the nearest wall, perimeter included, and must be ≥ 0.6 m.
7. **`priv_state` order** is always Seeker then Hider, for both roles.
8. **Privileged access.** `HideSeekCore.reset/step` return only the public 28-dim observations, and `info` carries only event flags. Privileged data comes only from the explicit `HideSeekCore.privileged(role)` call.

---

## 4. Scripted opponents (Stage 1)

Bots receive a `BotView`, and only a `BotView`. It holds:
- their own public observation dict
- their own true pose (they control it)
- the static preset geometry and A* grid
- an RNG

They **never** receive the opponent's true state. A test monkeypatches the core so that any access raises an error.

### `SeekerBot`: frontier search + intercept
- It keeps a coarse visit map on a 0.5 m grid of cells it has seen through its own cone. Unseen cells form the frontier.
- If the Hider is visible: it intercepts by moving toward `last_seen + v_est · lookahead`, with `lookahead ∈ [0.4, 1.2] s`. The path comes from A*.
- If the Hider is lost: it goes to the last-seen position, then to the nearest frontier or least-recently-seen cell.

### `HiderBot`: A* + shadow-seeking
- It scores candidate cover cells as not visible from the Seeker's last-known position (by raycast). The score combines distance from the Seeker and path length.
- It moves there by A*.
- If the Seeker is visible within 4 m, it flees to maximize the A* distance.

**Version 2 (2026-11-26).** The occlusion study (`scripts/bot_occlusion.py`, 50 seeds, medium vs medium) showed that version 1 stayed visible 85% of the time after the Seeker first found it. That starves the OpponentHead of occluded supervision, and it lets memoryless policies match `ours` by chasing line of sight. Version 2 changes the HiderBot as follows. It still uses only its BotView.
- **Prep scan.** While the Seeker is frozen and blind, the Hider walks a small octagon (8 steps) to sweep its cone over all headings until it sees the Seeker. Once seen, the Seeker's position is known exactly until pursuit starts.
- **Robust cover.** Cells on a 1 m lattice are scored by:
  - 16 × the fraction of probe points that have no line of sight to the cell (the Seeker's position plus up to 6 free points 1.5 m around it)
  - plus 0.5 × the Seeker's A* path length to the cell
  - minus 0.6 × the Hider's own path length
  - minus 6 if the Seeker could reach the cell first (counting its remaining prep freeze).
- **Exposure trigger.** Whenever the Hider sees the Seeker and its own cell is in the Seeker's line of sight, it re-plans at once. The flee horizon is 6 m of path.
- **Effect (same 50 seeds):**

  | | v1 | v2 |
  |---|---|---|
  | pooled pursuit occlusion | 0.47 | 0.51 |
  | per-episode median occlusion | 0.31 | 0.47 |
  | occlusion after first contact | 0.15 | 0.27 |
  | occlusion onsets per episode | 3.1 | 3.5 |
  | medium Seeker capture rate | 0.76 | 0.60 |

  Preset A is mostly search time (0.68 pooled occlusion, 0.27 after contact). B and C are the hardest for the Hider: the Seeker is 15% faster, so cover is often lost once the chase starts.
- **Metric to report.** The pooled occlusion fraction mixes initial search with active hiding. For the OpponentHead story, report `occlusion_after_contact_fraction` and `occlusion_onsets_per_episode` (§8) alongside it.

**Version 3 (2026-12-04, with the env-v2 tag-1 escape window; kept at env-v3).** The calibration gate (`docs/CALIBRATION.md`) showed that version 2 did not use the new escape window: its flee score weighted its own path length (0.6/m) above the Seeker's (0.5/m), so right after tag 1 it barely moved and was re-tagged as soon as the cooldown ended. The median tag 1 → tag 2 gap stayed at 10–11 steps for every environment knob. Version 3 adds one rule, still BotView-only:
- **Post-tag escape.** For the burst window after tag 1, the Hider re-plans with an 8 m horizon and scores reachable cells by 1.0 × the Seeker's A* path length − 0.2 × its own path length + 4 × the robust hidden fraction. Cells that the Seeker is nearer to than the Hider by less than 0.5 m (routes that run past the Seeker) get −30. The window is max(`HIDER_BURST_STEPS`, `TAG_COOLDOWN_STEPS`) steps (8 at env-v3, 10 at env-v2), counted from the first observation that shows `is_injured = 1`; both lengths are public game rules. (The first v3 draft ended the escape when `tag_cooldown` reached 0, which with the env-v2 values is 2 steps before the burst ends; the Hider then turned back for cover and was re-tagged.)
- **Effect.** Medium vs medium with the task-1 values (8-step burst at 1.6 m/s): the median tag gap went from 11 to 12 steps at 100 seeds per preset (capture 0.39 both), and stayed at 11 at 200 seeds per preset, so the population effect is small. The direct effect is pinned by `tests/test_bots.py::test_hider_bot_escapes_during_the_burst_window`: after the env-v2 10-step burst against a straight chaser, the v2 bot ends a median 1.06 m (preset A spot) and 1.41 m (preset C spot) from the Seeker and is re-tagged in one of 8 seeds of each; v3 ends 2.62 m and 1.93 m. v2 fails the test and v3 passes. At env-v3 (7-step burst at 1.55 m/s) the test runs the chase over the whole escape window (8 steps, ending at the first step where tag 2 is possible) with a 1.6 m bar: with the escape disabled the bot ends a median 1.11 m and 1.16 m away and is re-tagged in 2 and 3 of 8 seeds; v3 ends 2.08 m and 1.84 m with no re-tag. Population numbers for env-v2 and env-v3 are in `docs/CALIBRATION.md`.

### Per-episode randomization (both bots)
- ε-random action: 0.05–0.20
- speed scale: ±10% (still capped at the role's max)
- re-plan period: 1–4 steps
- choice temperature

Expose a `difficulty` preset: `easy`, `medium`, `hard`.

A* runs on a 0.25 m grid with walls inflated by 0.5 m, cached per preset.

Implementation notes (step 3):
- **Speed scale (approved 2026-11-26).** Actions have a fixed speed, so a per-episode scale s ∈ [0.9, 1.0] is applied as a duty cycle: a moving action becomes STAY with probability 1 − s. The scale never exceeds 1.
- **Difficulty ranges** live in `hideseek/bots/common.py` (`DIFFICULTY_RANGES`):

  | | ε | speed | re-plan (steps) | temperature (m) |
  |---|---|---|---|---|
  | easy | 0.15–0.20 | 0.90–0.95 | 3–4 | 1.5–2.5 |
  | medium | 0.08–0.14 | 0.93–1.0 | 2–3 | 0.6–1.2 |
  | hard | 0.05–0.07 | 0.98–1.0 | 1–2 | 0.2–0.4 |

- **Before its first sighting** the HiderBot picks cells with high static cover: the fraction of the map that has no line of sight to the cell.
- **Opponent spec strings:** `scripted_{easy,medium,hard}`, `random` and `random_walk` (`adapters/single_agent.make_opponent`).
- **Bot cost.** Bots are pure Python. The HiderBot's Dijkstra planning limits a bot-vs-bot game to about 1k steps/s, versus about 34k for the core alone.

---

## 5. Methods

| id | name | world model | critic | notes |
|---|---|---|---|---|
| `ppo` | Recurrent PPO + omniscient critic | none | `[obs28, priv_state16]` | CleanRL-style LSTM PPO (`baselines/ppo_lstm_asym.py`). Actor: obs28 → MLP → LSTM(128) → 9 logits. Critic: MLP on the 44-dim input (the joint state is Markov, so it needs no memory). γ = 0.998, λ = 0.95, clip 0.2, lr 3e-4, 16 envs × 128 steps, 4 epochs × 4 env-minibatches. Time-limit ends are bootstrapped with γ·V(final). Writes `ppo_final.pt` and `throughput.json` |
| `dv3` | Vanilla DreamerV3 | NM512 | standard | OpponentHead in **probe** mode (detached), so RMSE can be reported |
| ~~`dv3_pc`~~ | DreamerV3 + privileged critic | NM512 | `[feat, priv_opp_pos, flag]` | **Dropped 2026-12-04** (`docs/PRELAUNCH_PLAN.md` change 7): it missed its Nov 30 gate and is future work. The `dv3_pc` config block and its leakage-test parameter stay so that the leakage guard keeps covering `critic_priv`, but no run uses it |
| `ours` | Occlusion-aware DreamerV3 | NM512 | standard | OpponentHead in **grad** mode, β_aux = 5 |

Training defaults (NM512 runs):
- 500k env steps, `train_ratio 256`, batch 16 × 64, 8 envs, `action_repeat 1`
- 3 seeds (0, 1, 2); 2 if the A6000 measurement (§10) says 3 do not fit
- both roles in Stage 1
- Stage 1 trains three methods: `ppo`, `dv3`, `ours`

---

## 6. Leakage invariants (hard rules, enforced by `tests/test_leakage.py`)

1. **Encoder inputs** are exactly the 8 public keys. `MultiEncoder` asserts that no selected key starts with `priv_`. The `mlp_keys` regex is an explicit allow-list, never `.*`:
   `^(lidar|ego_pose|ego_vel|opp_rel|opp_visible|prep_timer|is_injured|tag_cooldown)$`
2. **The decoder** reconstructs only those same 8 keys.
3. **The actor** consumes only `feat = [h_t, z_t]`. The policy path (`Dreamer._policy`) never calls `heads['opponent']`.
4. **The eval / test-time env wrapper strips every `priv_*` key** before the agent sees the observation.
   - Test A: run 3 eval episodes with fixed seeds, once with real privileged values and once with them overwritten by NaN. The actions must be **identical**.
   - Test B: delete `heads['opponent']` before eval; the code must still run.
5. **PPO:** the actor's input dimension is 28. Only the critic receives `priv_state`. A test checks the parameter shapes.
6. **Bots** receive only a `BotView` (§4).
7. **Stage 2:** the frozen opponent is a full agent running on its **own** public observation. It never sees the learner's privileged keys, and vice versa.
8. **NM512 drops `log_*` keys.** These keys are removed from agent input *and* from replay. Never use the `log_` prefix for privileged data; use `priv_`.

---

## 7. DreamerV3 integration (NM512/dreamerv3-torch @ `6ef8646`, Mar 8 2026)

### 7.1 Vendoring
Copy the repo into `dreamer/nm512/` at that commit and keep its LICENSE. Record the upstream commit in `PATCHES.md`.

Its pinned stack is `gym==0.22.0`, `numpy==1.23.5` and `torch==2.4.1`, so the project uses Python 3.10. Install only what we use from its requirements: torch, numpy, gym, ruamel.yaml, tensorboard, moviepy, einops. Skip dm_control, crafter and memory_maze.

These are declared in `pixi.toml`. Python comes from conda-forge; the rest come from PyPI at the exact NM512 pins: `torch==2.4.1` (CUDA 12.1 wheels on linux-64 and win-64, CPU/MPS wheel on osx-arm64), `numpy==1.23.5`, `gym==0.22.0`, `ruamel.yaml==0.17.4`, `tensorboard==2.17.1`, `moviepy==1.0.3`, `einops==0.3.0`. Extras beyond NM512 (approved 2026-11-26): `pytest` (test runner), `gymnasium==1.4.0` (only for `adapters/gymnasium_env.py`, the PPO API), `matplotlib==3.10.9` (only for `render.py` and `scripts/viz/` figure scripts such as `minds_eye.py`, always with the headless `Agg` backend). NM512's `protobuf==3.20.0` pin is intentionally dropped; tensorboard 2.17.1 pulls a compatible protobuf. Setup:
```bash
pixi install            # creates .pixi/envs/default from pixi.lock
pixi run check-torch    # prints torch / CUDA / numpy / gym versions
```
`pixi.toml` puts the repo root on `PYTHONPATH` (so `hideseek`, `dreamer` and `baselines` import without installation). `pytest.ini` deselects `slow` tests by default; `-m slow` runs only them.

Adding or changing a dependency means editing `pixi.toml` and committing the regenerated `pixi.lock` in the same PR, with human approval (§11).

### 7.2 Allowed patch points (document each in `PATCHES.md`)
1. **`models.WorldModel.preprocess`:** guard `obs["image"]` with `if "image" in obs`.
2. **`tools.simulate`:** use `cache[...].get("image")` and skip video logging when it is missing.
3. **`dreamer.make_env`:** add suite `hideseek` → `dreamer/hideseek_suite.py`. Task names are `hideseek_seeker` and `hideseek_hider`. The opponent comes from config (`opponent: scripted_medium | ckpt:<path> | pool:<dir>`).
4. **`models.WorldModel.__init__`:** register `heads['opponent'] = OpponentHead(feat_size)` **before** `self._model_opt` is constructed. The optimizer collects its parameters at init.
5. **`models.WorldModel._train`:**
   - Skip `opponent` in the generic `-log_prob` loop.
   - Compute the weighted auxiliary loss (§7.3).
   - Add it to `model_loss`.
   - Log `aux_loss`, `aux_rmse_occ_m` and `aux_rmse_vis_m`.
6. **`networks.MultiEncoder` / `MultiDecoder`:** add the `priv_` assertion (§6.1).
7. **`tools.sample_episodes`:** add an optional `align_episode_starts` flag (default False). When set, chunks start at index 0 of an episode.
8. **`dreamer.main`:**
   - Snapshot the checkpoint to `ckpt_{step}.pt` every 50k steps, and to `gen{k}_{role}.pt` on request.
   - Add `pretrain=0` support when loading.
   - Add prefill with a loaded policy instead of random actions (Stage 2).
   - Write `<logdir>/run_meta.json` (`hideseek/runmeta.py`; a resume appends to `run_meta_resumes.jsonl`) and never overwrite a numbered checkpoint (`ckpt_{step}.pt` is kept; an existing `save_gen` file makes `main` refuse to start). Added 2026-12-04.
   - Stage 2 world-model-only warm-up: `wm_warmup_updates` calls of `agent._wm._train` after the prefill on a fresh run (not on resume). Added 2026-12-04.
9. **`models.ImagBehavior` (`dv3_pc` only):** add a privileged critic input and a replay value loss with scale 0.3. *(Dropped 2026-12-04 with `dv3_pc`; `critic_priv` is never read.)*
10. **`networks.MultiEncoder` / `MultiDecoder` + `models.WorldModel.__init__` (added 2026-11-26):** pass `config.device` to the inner `MLP`s. Upstream defaulted them to `"cuda"`, which broke CPU-only machines.

### 7.3 OpponentHead and auxiliary loss
```python
class OpponentHead(nn.Module):           # in models.py
    def __init__(self, feat_size, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feat_size, hidden), nn.LayerNorm(hidden),
                                 nn.SiLU(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, feat): return self.net(feat)   # predicts priv_opp_pos in [-1,1]^2
```
- **Input:** `feat = dynamics.get_feat(post)`. In `aux_mode=probe`, use `feat.detach()`. Optional ablation: `aux_input=stoch`, which uses z_t only and tests for the h_t bypass.
- **Burn-in mask:** NM512 starts every chunk at a random offset with a reset latent. Let `s_t` be the number of steps since the last `is_first` in the chunk. Then `mask_t = 1[s_t ≥ aux_burnin]`, with `aux_burnin = 16`.
- **Weights:** `w_t = mask_t · (1 + priv_is_occluded_t)`.
- **Loss:** `L_aux = Σ w_t ||ŷ_t − y_t||² / max(Σ w_t, 1)`.
- **Total:** `L_WM = L_pred + β_dyn L_dyn + β_rep L_rep + β_aux L_aux`.
  - `β_aux = 5` in grad mode. In probe mode the term is still optimized, but no gradient reaches the RSSM.
  - **`dyn_scale` is fixed at 0.5** (the NM512 default) for every variant, with `rep_scale 0.1` and `kl_free 1.0`. **Open decision:** the plan text says β_dyn = 1.0. Whichever value is chosen must be the same for every variant.
- The MSE head estimates a **conditional mean**. When the belief is multimodal (the Hider went left vs. right around a pillar), the mean can sit inside a wall. The report must say so. Evaluation therefore also reports best-of-K (§8).

### 7.4 `configs/hideseek.yaml` (merged on top of NM512 `defaults`)
```yaml
hideseek:
  task: hideseek_seeker
  steps: 5e5
  action_repeat: 1
  time_limit: 150
  envs: 8
  parallel: False
  train_ratio: 256
  batch_size: 16
  batch_length: 64
  prefill: 5000
  eval_every: 1e4
  eval_episode_num: 10      # quick TB signal only; real eval = hideseek/eval/evaluate.py
  log_every: 1e4
  video_pred_log: False
  compile: True             # set False locally / on Windows
  encoder: {mlp_keys: '^(lidar|ego_pose|ego_vel|opp_rel|opp_visible|prep_timer|is_injured|tag_cooldown)$', cnn_keys: '$^', mlp_layers: 3, mlp_units: 512}
  decoder: {mlp_keys: '^(lidar|ego_pose|ego_vel|opp_rel|opp_visible|prep_timer|is_injured|tag_cooldown)$', cnn_keys: '$^', mlp_layers: 3, mlp_units: 512}
  actor: {dist: 'onehot', std: 'none'}
  imag_gradient: 'reinforce'
  dyn_scale: 0.5
  rep_scale: 0.1
  kl_free: 1.0
  aux_mode: probe           # off | probe | grad
  aux_input: feat           # feat | stoch
  beta_aux: 5.0
  aux_burnin: 16
  align_episode_starts: False
  critic_priv: False
  opponent: scripted_medium
  ckpt_every: 5e4           # patch 8: env steps between ckpt_{step}.pt snapshots
  save_gen: ''              # patch 8: e.g. gen1_seeker -> <logdir>/gen1_seeker.pt at the end
  init_from: ''             # patch 8: weights-only init when logdir has no latest.pt
  prefill_policy: random    # patch 8: random | agent (Stage 2 prefill with the loaded policy)
  wm_warmup_updates: 0      # patch 8: world-model-only updates after prefill on a fresh run (Stage 2: 5000)
ours:    {aux_mode: grad}
dv3:     {aux_mode: probe}
dv3_pc:  {aux_mode: probe, critic_priv: True}   # dropped method; kept for the leakage test
stage2: {steps: 1e5, dataset_size: 150000, prefill: 10000, prefill_policy: agent, pretrain: 0, wm_warmup_updates: 5000}
stage2_smoke: {prefill_policy: agent, pretrain: 0, wm_warmup_updates: 5}   # after smoke_tiny, in chain tests
debug_cpu: {device: 'cpu', compile: False, steps: 2000, prefill: 300, batch_size: 4, batch_length: 32, envs: 2, eval_every: 1000, log_every: 500}
smoke_tiny: {device: 'cpu', ...}   # tiny model for scripts/smoke_test.sh (see configs/hideseek.yaml)
smoke_gpu: {device: 'cuda:0', compile: False, steps: 6000, prefill: 1000, eval_every: 2500, eval_episode_num: 2, log_every: 500, ckpt_every: 2500, save_gen: gen0_seeker}
```
`configs/hideseek.yaml` is the source of truth; `dreamer.py` merges it on top of NM512's `configs.yaml` (patch 3, `PATCHES.md`). This gives about 10.3M parameters (the NM512 default 5 × 1024 encoder and decoder would give about 18.7M).

### 7.5 Commands
```bash
# local smoke (CPU; ~0.9 env steps/s, so prefer the GPU block below)
pixi run python dreamer/nm512/dreamer.py --configs hideseek ours debug_cpu --logdir runs/smoke/ours
# local GPU smoke (RTX 4070, full-size model, ~11 min): training, eval, ckpt_every, save_gen
pixi run python dreamer/nm512/dreamer.py --configs hideseek ours smoke_gpu --task hideseek_seeker --logdir runs/smoke_gpu/ours/seeker
# warm start (weights only; fresh optimizer and step counter) + prefill with the loaded policy
pixi run python dreamer/nm512/dreamer.py --configs hideseek ours smoke_gpu --task hideseek_seeker --init_from runs/smoke_gpu/ours/seeker/gen0_seeker.pt --prefill_policy agent --pretrain 0 --save_gen '' --logdir runs/smoke_gpu/ours/seeker_warm
# one full Stage 1 run by hand (the lab launcher, §10.1, runs all 12 detached)
pixi run python dreamer/nm512/dreamer.py --configs hideseek ours --task hideseek_seeker --seed 0 --logdir runs/s1/ours/seeker/s0
```

---

## 8. Evaluation (`hideseek/eval/`)

- **Episodes:** a fixed list of 400 episodes per checkpoint: seeds 10_000–10_099 use preset A, 10_100–10_199 preset B, 10_200–10_299 preset C, and 10_300–10_399 preset D (since env-v2; it was 300 episodes over A–C). Run batched over at least 32 envs. Each episode derives its core seed and both policies' RNGs from its own seed, so results do not depend on batching.
- **Tooling:**
  - `pixi run python -m hideseek.eval.evaluate --seeker <spec> --hider <spec> [--dreamer-configs hideseek ours] --out runs/<...>/eval/<ckpt>.json`
  - Specs are `scripted_{easy,medium,hard}`, `random`, `random_walk`, `ppo:<ckpt>` and `dreamer:<ckpt>`.
  - Policies receive only public data: obs28 + `is_first`, or a BotView. The evaluator reads privileged state only to score.
  - `hideseek.eval.crossplay --gen-dir <dir>` builds the Stage 2 matrix from `gen{k}_{role}.pt`.
- **Occlusion metrics**, per role, over pursuit observations (t ≥ 30):
  - `occlusion_fraction`
  - `occlusion_after_contact_fraction`: steps after the agent's first pursuit sighting
  - `occlusion_onsets_per_episode`
  - `contact_rate`
- **Tag-window metrics** (Seeker perspective, since env-v2): `tag_gap_median` / `tag_gap_mean` (tag 1 → tag 2 steps, over captured episodes), `tag_gap_n`, `tag1_without_tag2`, and `tag1_followed_by_onset_fraction` (tag-1 events after which the Seeker loses sight before tag 2 or the episode end).
- **Analysis metrics** (added 2026-12-04; `metrics.episode_analysis` per episode, pooled by `analysis_metrics` into the eval JSON; `tests/test_metrics.py` pins each on synthetic episodes):
  - `probe_analysis[role].rmse_since_onset_m`: RMSE (m) binned by steps since the last occlusion onset (bins 0–29, last bin ≥ 30), with `since_onset_n`. Only occlusions that follow a sighting are binned.
  - `probe_analysis[role].rmse_tag_window_m`: RMSE over the tag-1 → tag-2 window (or tag 1 → episode end), with `tag_window_n` and `tag_window_episodes`.
  - `intercept_vs_trail` (Seeker, while the Hider is hidden after a sighting, moving steps only): mean cosine between the Seeker's motion and the direction to the Hider's true position (`cos_true_mean`) and to its last-seen position (`cos_last_mean`), and `true_closer_fraction`. Directions to targets closer than 0.5 m are skipped.
  - `hider_behavior`: `los_breaks_per_episode` (Seeker loses sight after seeing), `los_breaks_watching_per_episode` (the Hider saw the Seeker the step before), `reversal_rate_hidden` (consecutive hidden moves turning by more than 120°, cos < −0.5), `reversals_hidden_per_episode`, `time_hidden_s_per_episode`, `time_hidden_fraction`.
- **Actions:** report both `mode` (greedy) and sampled actions.
- **Task metrics:**
  - capture rate (tag 2 within 150 steps)
  - mean steps from pursuit start to tag 2, over captures only
  - Hider survival ratio = (steps until tag 2, or 150) / 150
  - tag-1 rate
- **RMSE_occ (m):** `7.5 · sqrt(mean ||ŷ_t − y_t||²)` over pursuit steps where the agent's `opp_visible = 0`. It uses the head on the posterior feature and is reported for every Dreamer variant through the probe.
- **RMSE_imag(k), k = 1…15:** at each occlusion onset (the first occluded step after at least one visible step), take the posterior state.
  1. Roll the **prior** forward open-loop with the actions actually taken.
  2. Decode the head and compare with the true position.
  3. Draw K = 16 samples. Report the RMSE of the sample mean and the best-of-K error.
- **Collapse diagnostics** (from training logs, split by occluded vs. visible steps): KL(post‖prior), posterior entropy and prior entropy.
- **Cross-play (Stage 2):** a matrix of Hider gen i × Seeker gen j, with 200 episodes per cell. Also score each generation against the scripted bots.
- **Statistics:** mean ± 95% bootstrap CI across seeds (3, or 2 if compute forces it). Write a JSON per checkpoint to `runs/<...>/eval/<ckpt>.json`. `scripts/make_tables.py` builds the report tables.

### Mind's-eye videos (`scripts/viz/minds_eye.py`)
Each frame has 3 panels:
- (a) ground truth
- (b) the Seeker's view: cone, ring, and the opponent only if visible (plus its last-seen spot)
- (c) the imagined opponent: a KDE heatmap of 64 head decodes from samples z ~ q(z|h, x), plus the 15-step prior rollout cloud (16 samples, driven by the actions actually taken), the head's mean and the true position for reference

Two steps (implemented 2026-12-04):
- `record --agent <ckpt> --dreamer-configs ... --role seeker --opponent scripted_medium --seed 10000 --out runs/<...>/minds_eye/ep10000.npz` plays one evaluation episode (mode actions, the evaluator's `DreamerBatch`) and saves poses, visibility, tags and the head decodes. The preset follows the seed (§8 list).
- `render --traj <npz>` draws it offline at 10 fps to mp4 (the ffmpeg binary bundled with `imageio-ffmpeg`, a moviepy dependency; gif otherwise); `--still T` writes one PNG frame for the report.

---

## 9. Stage 2: alternating frozen-opponent self-play (`hideseek/selfplay/`)

- **Initialization:** Stage 1 checkpoints (`gen0_{role}.pt`) of the same method family, run for `ours` and `dv3`.
- **Phases:** 8 phases of 100k env steps, alternating Hider (odd k), Seeker (even k), and so on. Only the adapting role trains; the other is frozen and runs inference only. Phase k produces generation g = ⌈k/2⌉ of its role: phase 1 → `gen1_hider`, 2 → `gen1_seeker`, 3 → `gen2_hider`, …, 8 → `gen4_seeker`.
- **Each phase** (config block `stage2`):
  - A **new logdir** `runs/s2/<method>/s<seed>/phase<k>_<role>`. NM512 reloads every `.npz` in `traindir`.
  - A FIFO buffer capped at `dataset_size = 150000`.
  - Weights from the role's previous generation `gen{g-1}_{role}.pt` (`init_from`), fresh optimizer.
  - Prefill 10k steps with the loaded policy (`prefill_policy: agent`).
  - 5k world-model-only updates (`wm_warmup_updates`, patch 8; skipped when resuming from `latest.pt`).
  - Then normal training with `pretrain = 0`. Env seed `seed · 100 + k`, so phases do not replay the same episode stream.
- **Opponent mixture, fixed within a phase and sampled per episode** (`opponent: pool:<gens dir>`, `hideseek/selfplay/opponent_pool.py`): 50% the latest frozen generation of the other role, 30% uniform over its older generations, 20% the scripted bot (`scripted_medium`). With only one generation of the other role it is 80/20. The pool lists its files once, when the env is built. `ckpt:<path>` plays one fixed checkpoint.
- **Frozen opponent** (`hideseek/selfplay/frozen_opponent.py`): a `FrozenDreamerPolicy` with its own `(latent, action)` state per env. It acts only on its own `BotView.obs` (the 8 public keys) plus the episode flags it tracks, resets at every episode start, uses `_policy(..., training=False)` (mode actions), and runs on the learner's device. Weights are loaded once per process and checkpoint and shared by every env, each running batch-1 inference. It never trains and its replay is not stored. The posterior latent is still sampled, so each episode draws a torch seed from the opponent's per-episode RNG inside `torch.random.fork_rng`: an episode seed reproduces the opponent, and the opponent does not consume the learner's torch RNG stream.
- **Checkpoints:** at each phase end, `gen{g}_{role}.pt` is copied to `runs/s2/<method>/s<seed>/gens/` (never overwritten; its `run_meta.json` goes next to it as `gen{g}_{role}.run_meta.json`), then the new generation plays every generation of the other role (`eval/crossplay_gen{g}_{role}.json`, `crossplay --only`). The next phase starts only after both exist. After the last phase the full matrix goes to `eval/crossplay_full.json`.
- **Runner:** `scripts/lab/run_stage2_chain.sh METHOD SEED [PHASES]` (§10.1). Phases run strictly in order in one detached process; a failed phase stops the chain, and re-running the command resumes at the first missing generation. It refuses to start, and re-checks before every phase, if `hideseek/env` differs from `env-v3`; `tests/test_selfplay.py` fails on any such diff.
- **Wording for the report:** "limits within-phase opponent drift". Never write "eliminates non-stationarity" or "beats simultaneous self-play".

---

## 10. Compute

**Since 2026-12-04 training runs on the lab workstation** (2× RTX A6000, 48 GB each, no scheduler; `docs/PRELAUNCH_PLAN.md` change 8). The Zaratan SLURM path below is kept as a legacy fallback and is not maintained for Stage 2.

### 10.1 Lab workstation (`scripts/lab/`, runbook: `docs/LAB_RUNBOOK.md`)
- **Detached runs.** Every run starts with `setsid nohup … > <logdir>/train.log 2>&1 < /dev/null &`, so SSH disconnects and closed terminals cannot stop it. `<logdir>/run.pid` holds the process group; `<logdir>/exit_code` is written at the end. Check `loginctl show-user $USER -p Linger` and the logind `KillUserProcesses` setting once (runbook §1): with `KillUserProcesses=yes` and no linger, logging out kills even detached runs.
- **Packing.** 2 runs per GPU, pinned with `CUDA_VISIBLE_DEVICES`. Peak memory was 3.6 GB per run on the RTX 4070, far below 48 GB.
- **Launchers.**
  - `launch_stage1.sh`: the 12 Dreamer runs (`ours`, `dv3` × seeker, hider × seeds 0, 1, 2) into `runs/s1/<method>/<role>/s<seed>`, as a detached queue with 4 slots (2 per GPU). Seed 0 of both methods and roles goes first. Re-run safe: finished runs (`gen0_<role>.pt` present) and live runs are skipped; a dead unfinished run restarts and NM512 resumes from `latest.pt`.
  - `launch_ppo.sh`: the 6 PPO runs (1M steps each, CPU, 4 threads), at most 3 at a time, into `runs/s1/ppo/<role>/s<seed>`.
  - `status.sh`: one line per run (state, step, log age, GPU memory, slot). `stop_run.sh <run>`: stops one run after you type its name.
  - `run_stage2_chain.sh METHOD SEED [PHASES]`: Stage 2 (§9), strictly in order, resuming at a failed phase.
  - `DRY_RUN=1` prints the plan without starting anything.
- **Freeze guard.** `launch_stage1.sh` refuses unless `HEAD` is the `env-v3` tag and the tracked tree is clean, and repeats the check before each queued launch. The Stage 2 launcher refuses if `hideseek/env` differs from `env-v3`. `FORCE=1` overrides either check and is recorded in `run_meta.json`.
- **Traceability.** Each run writes `<logdir>/run_meta.json`: commit, tag, dirty flag, whether `hideseek/env` matches `env-v3`, method, role, seed, config, host, GPU, `CUDA_VISIBLE_DEVICES`, start time, `init_from` and the opponent pool contents. A resume appends to `run_meta_resumes.jsonl`. Evaluation JSONs copy the `run_meta.json` of the checkpoint they score. Numbered checkpoints (`ckpt_{step}.pt`, `gen{k}_{role}.pt`) are never overwritten.
- **Budget.** `pixi run python scripts/budget.py measure --tag a6000` on the workstation first; `project --measurement runs/budget/measure_a6000.json` then decides 3 seeds or 2. The plan assumes the A6000 is about 2× the RTX 4070 (3.25 learner updates/s), so about 7.6 h per 500k-step run with 2 runs per GPU, and about 23 h of wall-clock for the 12 Stage 1 runs. These are projections until measured.
- **Storage.** Checkpoints are about 150 MB each; replay `.npz` files are small. Keep `runs/` out of git.

### 10.2 Zaratan SLURM (legacy)
- **Budget:** about 80 A100-hours (range 58–123). `scripts/budget.py` is the estimator:
  - `pixi run python scripts/budget.py measure --tag <gpu>` times the real agent: learner updates/s, WM-only updates/s, env steps/s with random and policy actions, and peak GPU memory. It writes `runs/budget/measure_<tag>.json`.
  - `pixi run python scripts/budget.py project --measurement runs/budget/measure_<tag>.json` projects Stage 1 and Stage 2 hours for the local GPU and an A100.
  - PPO throughput is measured: pass `--ppo-measurement runs/<...>/throughput.json ...`. On the RTX 4070, PPO is env-bound at about 1,140 env steps/s.
  - The remaining assumptions are printed and are CLI flags: `--a100-speedup` (default 2.0) and `--pack-efficiency` (default 0.7).
  - Cost model: updates = pretrain + (steps − prefill) · train_ratio / (B · T). The learner, not the env, dominates: NM512 is partly kernel-launch bound, at about 61% GPU utilization on the RTX 4070.
- **Packing:** pack 2 runs per GPU (`train_pair.sbatch` launches both with `&` and then `wait`).
- **Resilience:** use `--requeue`. NM512 resumes from `latest.pt` + `traindir`. Never point two runs at the same logdir.
- **Keep account, partition and QoS in `scripts/slurm/cluster.env`.** Never hard-code them. Copy `cluster.env.example` and fill in `ACCOUNT` (from `sbalance`), `SCRATCH` (the course scratch dir) and the time limits.
  - The A100s are on **Zaratan** (`--partition=gpu --gpus=a100:1`; see the Zaratan GPU quickstart). The UMIACS class partition has RTX A4000/A5000 GPUs and a cap of 4 GPUs per class account.
- **SLURM templates** (`scripts/slurm/`). Submit scripts take `--account`, `--time` and `--chdir=$RUNS` from `cluster.env`, and `DRY_RUN=1` prints the `sbatch` commands without submitting.
  - `submit_stage1.sh` submits `stage1_array.sbatch` (6 array tasks; each packs the seeker and hider runs of one (method ∈ {dv3, ours}, seed ∈ {0, 1, 2}) on one A100) and `ppo_all.sbatch` (the six PPO runs, one after another in one job).
  - `submit_stage2_chain.sh METHOD SEED` submits 8 `stage2_phase.sbatch` jobs chained with `--dependency=afterok`.
  - `train_one.sbatch` and `train_pair.sbatch` run one run, or two packed runs, by hand.
- **Pixi on the cluster (Zaratan):** clone the repo into course scratch (`~/scratch.<project>/`), not home, because `.pixi/envs/default` holds about 5 GB (mostly CUDA wheels). Also point the package cache at scratch with `export PIXI_CACHE_DIR=~/scratch.<project>/.cache/pixi` before `pixi install`. Run `pixi install` once on the login node; sbatch scripts call `pixi run python …` (or `pixi run --frozen`), never `conda activate`. The A100 nodes use the same `linux-64` lock as local machines.

---

## 11. Coding rules

- Type hints and docstrings with units on every public function. Constants come only from `constants.py`.
- Seed everything through `np.random.Generator` / `torch.Generator`. No global `np.random.*`.
- No dependency changes without approval. Dependencies live only in `pixi.toml` / `pixi.lock`; never `pip install` into the env by hand. The env core imports only NumPy (plus `numba` only if a human approves it for speed).
- **Core import rule.** `hideseek/env/{core,constants,geometry,presets,perception}.py` import only the standard library and NumPy. Never gymnasium, gym, matplotlib, torch, or any framework or GUI library, even lazily. Reasons:
  - Raw simulation throughput (§3.10).
  - One framework-agnostic, deterministic physics engine that every adapter (Gymnasium, NM512, single-agent, self-play) wraps without changing.
  - Privileged state cannot leak into test-time code through framework hooks (wrappers, info dicts, render callbacks).
  - Identical behaviour on headless Zaratan compute nodes, with no X11/OpenGL display or GUI-backend conflicts.

  Gymnasium appears only in `adapters/gymnasium_env.py`. Matplotlib appears only in `render.py` and the `scripts/viz/` figure scripts, which call `matplotlib.use("Agg")` before importing `pyplot`. `tests/test_core_imports.py` imports the core in a fresh interpreter and fails if any of these modules ends up in `sys.modules`.
- Keep each PR small and focused on one workstream. Tests ship with the code they cover.
- Do not edit vendored NM512 code outside §7.2; log every change in `PATCHES.md` with file, function and reason.
- Do not commit `runs/`, checkpoints, videos, `.npz` files, or `cluster.env` secrets.
- Report numbers only from `eval/*.json` files, never from memory or TensorBoard screenshots.

## 12. Definition of done (Phase 1 scaffold)

- `pytest -q` is green, and `pytest -m slow` shows ≥ 10k steps/s.
- The leakage tests (§6) pass.
- `debug_cpu` smoke runs finish for `dv3` and `ours` in both roles.
- `bash scripts/smoke_test.sh` passes. It is a one-command CPU-only check: pytest (fast and slow), the NM512 CLI for {dv3, ours} × {seeker, hider} with `smoke_tiny`, a warm start, PPO, evaluator and cross-play JSON, the report tables and a mind's-eye video. `QUICK=1` skips the slow pytest tier.
- `ppo_lstm_asym.py` trains for 20k steps without errors.
- The evaluator writes a JSON with every metric in §8 for a random policy.

## 13. Open decisions (defaults chosen; change only by team decision)

| Decision | Default |
|---|---|
| Seeker frozen and blind during prep | yes |
| Rings ignore line of sight | no (since 2026-12-04; `ring_requires_los=True`) |
| Per-step reward uses the cone only | yes |
| `dyn_scale` | 0.5 for all variants (the plan text says 1.0) |
| `dv3_pc` | dropped 2026-12-04 (missed the Nov 30 gate); future work |
| Stage 2 | `ours` + `dv3`; seed 0 first (8 phases, 4-phase fallback), seed 1 if time allows |
| Tag-1 escape values | burst 1.55 m/s for 7 steps, slow 0.5× for 8, cooldown 8, Hider ring 3.0 m (frozen at `env-v3`; `docs/CALIBRATION.md`) |
| Stage 1 seeds | 3, or 2 if the A6000 measurement says 3 do not fit |
| Compute | lab workstation, 2× RTX A6000, 2 runs per GPU (§10.1) |
