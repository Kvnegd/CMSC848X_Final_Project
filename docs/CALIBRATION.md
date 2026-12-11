# Calibration gate for env-v3 (2026-12-05)

env-v3 replaces preset B's divider-with-doorway by a centre island (`(-0.15,-4.5,0.15,4.5)`, 3.0 m passages at the top and bottom) and re-calibrates the tag-1 escape. HiderBot v3 and `TAG_COOLDOWN_STEPS = 8` are unchanged. Every number below was printed by `scripts/bot_occlusion.py` (medium SeekerBot vs medium HiderBot, seeds 0..N-1 for each of presets A, B, C, D). The env-v2 gate is kept below for reference.

## Targets

| Target | Bound |
| --- | --- |
| Overall capture rate | 40–60% |
| Capture rate per preset | every preset in 25–70% (was 15–85% at env-v2) |
| Median tag 1 → tag 2 gap (captured episodes) | ≥ 12 steps |
| Tag-1 events followed by an occlusion onset (the Seeker loses sight) before tag 2 | ≥ 25% |

Knobs allowed for this gate: `HIDER_BURST_STEPS` 7–8 (10 at env-v2), `HIDER_BURST_SPEED` 1.55–1.6 m/s (1.7 at env-v2), `HIDER_RING_RADIUS` 3.0–3.2 m. `VEL_NORM` always equals the top speed.

## Result

**Frozen at `env-v3`: `HIDER_BURST_STEPS = 7`, `HIDER_BURST_SPEED = 1.55` m/s, `HIDER_RING_RADIUS = 3.0` m** (trial X4). Unchanged: `SEEKER_SPEED = 1.15`, `SEEKER_SLOW_STEPS = 8`, `TAG_COOLDOWN_STEPS = 8`. `VEL_NORM` = 1.55.

200 seeds per preset, 800 episodes:

| Preset | Capture | Tag-1 rate | Gap median (steps) | Tag 1 → onset | Occlusion after contact | Onsets/ep | Hider survival |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.22 | 0.42 | 11.0 (n 44) | 0.38 | 0.30 | 4.08 | 0.963 |
| B | 0.42 | 0.65 | 11.0 (n 84) | 0.28 | 0.29 | 4.20 | 0.917 |
| C | 0.33 | 0.48 | 11.0 (n 66) | 0.30 | 0.38 | 7.67 | 0.907 |
| D | 0.23 | 0.37 | 9.0 (n 47) | 0.32 | 0.32 | 3.47 | 0.959 |
| **overall** | **0.30** | 0.48 | **11.0** (n 241) | **0.31** | 0.33 | 4.85 | 0.936 |

**One of four targets is met (tag 1 → onset). No setting inside the allowed knob ranges meets the capture targets.** The targets were not loosened; this is the closest setting.

1. **The island fixes B.** With the env-v2 escape values (X0), B drops from 1.00 to 0.36 capture, and A, C and D are exactly the env-v2 numbers (0.17 / 0.31 / 0.21), as they should be, since only B changed.
2. **Capture is search-limited, and the burst cannot change that.** The tag-1 rate is 0.48 overall (A 0.42, B 0.65, C 0.48, D 0.37) in every trial: the burst knobs act only after tag 1, so overall capture can never exceed 0.48 with these bots, and 0.40 would need 83% of tag-1 episodes to convert. Dialling the burst down from 10 / 1.7 to 7 / 1.55 raises conversion from 55% to 63% (capture 0.26 → 0.30, A 0.17 → 0.22, D 0.21 → 0.23) and costs one step of median gap (12 → 11). A and D stay below 0.25 because the Seeker finds the Hider in only 37–42% of episodes.
3. **Why X4 over X0.** X0 (keep the env-v2 burst) meets 2/4 (gap 12.0, onset 0.41) but is furthest from the capture targets (overall 0.26, A 0.17). X4 is closest on both capture targets (overall short by 0.10, worst preset short by 0.03) and misses the gap target by one step. Burst 8 instead of 7 or 1.6 instead of 1.55 m/s does not recover the gap (11.0 in X1–X3) and gives slightly lower capture. A larger Hider ring (X5, 3.2 m) only lowers capture.
4. **Outside the allowed ranges (information only, not adopted).** Seeker 1.20 m/s (I2) gives 0.33; Hider ring 2.5 m (I1) gives 0.30; both together with the env-v2 burst (I3) give 0.34 (A 0.24, D 0.23, gap 14). Even these do not reach 0.40: lifting A and D needs a stronger search (Seeker bot or map), not a weaker escape.

Reproduce the final row:

```bash
pixi run python scripts/bot_occlusion.py --per-preset 200 --hiders scripted_medium
```

## All env-v3 trials

X* = inside the allowed knob ranges, I* = outside them (information only). Preset B is the island in every row.

| Trial | Setting | Seeds/preset | Capture | Capture A / B / C / D | Gap median (steps) | Tag 1 → onset | Occ. after contact | Onsets/ep | Targets met |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| X1_b8_s16_r30 (scripted_medium, 00:42) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.29 | 0.19 / 0.41 / 0.33 / 0.24 | 11.0 | 0.34 | 0.32 | 4.91 | 1/4 |
| X3_b7_s16_r30 (scripted_medium, 00:42) | HIDER_BURST_STEPS=7, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.29 | 0.19 / 0.42 / 0.32 / 0.23 | 11.0 | 0.33 | 0.33 | 4.84 | 1/4 |
| X5_b8_s16_r32 (scripted_medium, 00:42) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.2, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.28 | 0.21 / 0.43 / 0.29 / 0.20 | 11.0 | 0.35 | 0.33 | 5.02 | 1/4 |
| X2_b8_s155_r30 (scripted_medium, 00:42) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.55, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.29 | 0.19 / 0.41 / 0.32 / 0.23 | 11.0 | 0.33 | 0.32 | 4.91 | 1/4 |
| I2_b8_s16_r30_seek120 (scripted_medium, 00:42) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.2, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.33 | 0.21 / 0.54 / 0.33 / 0.23 | 11.0 | 0.33 | 0.31 | 5.10 | 1/4 |
| I1_b8_s16_r25 (scripted_medium, 00:43) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=2.5, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.30 | 0.19 / 0.44 / 0.36 / 0.23 | 12.0 | 0.37 | 0.30 | 4.81 | 2/4 |
| X4_b7_s155_r30 (scripted_medium, 00:43) | HIDER_BURST_STEPS=7, HIDER_BURST_SPEED=1.55, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.30 | 0.22 / 0.42 / 0.33 / 0.23 | 11.0 | 0.31 | 0.33 | 4.85 | 1/4 |
| X0_b10_s17_r30 (scripted_medium, 00:43) | HIDER_BURST_STEPS=10, HIDER_BURST_SPEED=1.7, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.26 | 0.17 / 0.36 / 0.31 / 0.21 | 12.0 | 0.41 | 0.32 | 4.99 | 2/4 |
| I3_b10_s17_r25_seek120 (scripted_medium, 00:43) | HIDER_BURST_STEPS=10, HIDER_BURST_SPEED=1.7, HIDER_RING_RADIUS=2.5, SEEKER_SPEED=1.2, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.34 | 0.24 / 0.46 / 0.41 / 0.23 | 14.0 | 0.41 | 0.28 | 4.86 | 2/4 |
| b7_155_30 (50/preset, 00:37) | HIDER_BURST_STEPS=7, HIDER_BURST_SPEED=1.55, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 50 | 0.35 | 0.22 / 0.44 / 0.44 / 0.32 | 11.0 | 0.34 | 0.31 | 4.49 | 1/4 |
| b8_155_30 (50/preset, 00:37) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.55, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 50 | 0.33 | 0.22 / 0.38 / 0.40 / 0.32 | 11.5 | 0.35 | 0.31 | 4.58 | 1/4 |
| b8_16_30 (50/preset, 00:37) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 50 | 0.33 | 0.18 / 0.40 / 0.42 / 0.32 | 11.0 | 0.38 | 0.31 | 4.58 | 1/4 |
| base10_17_30 (50/preset, 00:37) | HIDER_BURST_STEPS=10, HIDER_BURST_SPEED=1.7, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 50 | 0.34 | 0.22 / 0.36 / 0.44 / 0.32 | 13.0 | 0.44 | 0.31 | 4.67 | 2/4 |
| b7_16_31 (50/preset, 00:37) | HIDER_BURST_STEPS=7, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.1, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 50 | 0.31 | 0.16 / 0.38 / 0.42 / 0.28 | 9.0 | 0.35 | 0.33 | 4.47 | 1/4 |
| b8_16_32 (50/preset, 00:37) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.2, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 50 | 0.30 | 0.18 / 0.40 / 0.36 / 0.26 | 10.5 | 0.43 | 0.33 | 4.67 | 1/4 |


## Calibration gate for env-v2 (2026-12-04)

*Superseded by env-v3 above. Preset B here is the env-v2 divider with a doorway.*

`docs/PRELAUNCH_PLAN.md` change 6. Every number below was printed by `scripts/bot_occlusion.py` (medium SeekerBot vs medium HiderBot, seeds 0..N-1 for each of presets A, B, C, D). The working log is `runs/analysis/calibration.md` (untracked); this file is its committed copy.

### Targets

| Target | Bound |
| --- | --- |
| Overall capture rate | 40–60% |
| Capture rate per preset | none above 85% or below 15% |
| Median tag 1 → tag 2 gap (captured episodes) | ≥ 12 steps |
| Tag-1 events followed by an occlusion onset (the Seeker loses sight) before tag 2 | ≥ 25% |

Knobs, one at a time and in this order, within bounds: Hider burst steps 6–10, burst speed 1.5–1.7 m/s, Hider ring 3.0–3.5 m, Seeker speed 1.10–1.20 m/s. `VEL_NORM` always equals the top speed.

### Result

**Frozen at `env-v2`: `HIDER_BURST_STEPS = 10`, `HIDER_BURST_SPEED = 1.7` m/s, `HIDER_RING_RADIUS = 3.0` m.** Unchanged: `SEEKER_SPEED = 1.15`, `SEEKER_SLOW_STEPS = 8`, `TAG_COOLDOWN_STEPS = 8`. `VEL_NORM` = 1.7.

Final check with the committed code (HiderBot v3 escape lasting the whole burst), 200 seeds per preset, 800 episodes:

| Preset | Capture | Tag-1 rate | Gap median (steps) | Tag 1 → onset | Occlusion after contact | Onsets/ep | Hider survival |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.17 | 0.42 | 8.0 (n 35) | 0.53 | 0.29 | 4.24 | 0.969 |
| B | 1.00 | 1.00 | 14.0 (n 200) | 0.14 | 0.13 | 2.31 | 0.722 |
| C | 0.31 | 0.48 | 13.0 (n 62) | 0.36 | 0.38 | 7.87 | 0.917 |
| D | 0.21 | 0.37 | 10.0 (n 42) | 0.38 | 0.32 | 3.49 | 0.960 |
| **overall** | **0.42** | 0.57 | **13.0** (n 339) | **0.30** | 0.29 | 4.48 | 0.892 |

Three of four targets are met. **The miss: preset B is captured in 100% of episodes** (99–100% in all 23 runs). No setting inside the bounds changes this: B is two rooms joined by one 1.6 m doorway, and the medium HiderBot gets cornered in its room by a Seeker that is 15% faster. A and D are search-limited (tag-1 rate 0.37–0.42). We launch with this setting and report B as a limitation; B was always meant as the simple control map. Note also that B contributes few occluded chases (tag 1 → onset 0.14), so the OpponentHead's occluded supervision comes mostly from A, C and D.

### Reasoning

1. With HiderBot v2 (trials T0–T7) no knob moved the median tag gap above 11. The bot did not use the burst: its flee score weighted its own path length (0.6/m) above the Seeker's (0.5/m), so right after tag 1 it barely moved and was re-tagged as soon as the cooldown ended. HiderBot v3 adds a post-tag escape rule (AGENTS.md §4). V* and W* trials use v3.
2. With v3, the burst length (10) and the Hider ring (3.0 m) each helped capture balance and the gap; burst speed 1.7 m/s raised the tag 1 → onset fraction. W3 combines the first three knobs in the stated order and leaves Seeker speed (the last knob) alone. W4 and W5 also meet 3 of 4 but need Seeker 1.20 and have lower tag 1 → onset fractions (0.25, 0.28).
3. Fix found while freezing: the first v3 draft ended the escape when `tag_cooldown` reached 0. With the frozen values the burst (10 steps) outlasts the cooldown (8), so the Hider turned back for cover for the last 2 burst steps and was often re-tagged. The escape now lasts max(burst, cooldown) steps from the first observation that shows the Hider injured (both lengths are public rules). Re-checked above: gap median 12 → 13, tag 1 → onset 0.29 → 0.30, capture unchanged at 0.42.

Wall time: 23 trials between 17:08 and 17:37 local, well inside the 90-minute timebox.

### All trials

T* = HiderBot v2, V*/W* = HiderBot v3 (escape ending at cooldown 0), FREEZE = committed v3. W* and FREEZE use 200 seeds per preset; the rest use 100.

| Trial | Setting | Seeds/preset | Capture | Capture A / B / C / D | Gap median (steps) | Tag 1 → onset | Occ. after contact | Onsets/ep | Targets met |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T0 baseline (task 1 values) (scripted_medium, 17:09) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.39 | 0.15 / 1.00 / 0.25 / 0.14 | 11.0 | 0.27 | 0.31 | 4.85 | 1/4 |
| T5 hider ring 3.0 (scripted_medium, 17:12) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.43 | 0.21 / 1.00 / 0.26 / 0.25 | 10.0 | 0.27 | 0.29 | 4.42 | 2/4 |
| T3 burst speed 1.5 (scripted_medium, 17:12) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.5, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.40 | 0.16 / 1.00 / 0.28 / 0.14 | 10.0 | 0.25 | 0.31 | 4.72 | 1/4 |
| T4 burst speed 1.7 (scripted_medium, 17:12) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.7, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.38 | 0.15 / 1.00 / 0.23 / 0.15 | 11.0 | 0.27 | 0.31 | 4.81 | 1/4 |
| T6 seeker 1.10 (scripted_medium, 17:12) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.1, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.38 | 0.14 / 0.99 / 0.22 / 0.15 | 10.0 | 0.24 | 0.31 | 4.75 | 0/4 |
| T2 burst steps 10 (scripted_medium, 17:12) | HIDER_BURST_STEPS=10, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.40 | 0.16 / 1.00 / 0.26 / 0.16 | 11.0 | 0.29 | 0.30 | 4.74 | 1/4 |
| T1 burst steps 6 (scripted_medium, 17:12) | HIDER_BURST_STEPS=6, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.40 | 0.16 / 1.00 / 0.24 / 0.18 | 10.0 | 0.23 | 0.31 | 4.70 | 0/4 |
| T7 seeker 1.20 (scripted_medium, 17:12) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.2, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.43 | 0.25 / 1.00 / 0.28 / 0.21 | 10.0 | 0.24 | 0.30 | 4.73 | 1/4 |
| V4 v3 + hider ring 3.0 (scripted_medium, 17:19) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.44 | 0.17 / 1.00 / 0.33 / 0.27 | 11.0 | 0.25 | 0.29 | 4.33 | 2/4 |
| V7 v3 + burst 10 + ring 3.0 (scripted_medium, 17:19) | HIDER_BURST_STEPS=10, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.45 | 0.20 / 1.00 / 0.31 / 0.27 | 12.0 | 0.26 | 0.29 | 4.34 | 3/4 |
| V2 v3 + burst steps 6 (scripted_medium, 17:19) | HIDER_BURST_STEPS=6, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.41 | 0.18 / 1.00 / 0.27 / 0.17 | 11.0 | 0.20 | 0.30 | 4.60 | 1/4 |
| V0 HiderBot v3 escape, task-1 values (scripted_medium, 17:19) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.39 | 0.14 / 1.00 / 0.27 / 0.13 | 12.0 | 0.27 | 0.30 | 4.79 | 2/4 |
| V6 v3 + burst 10 + seeker 1.20 (scripted_medium, 17:19) | HIDER_BURST_STEPS=10, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.2, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.43 | 0.20 / 1.00 / 0.30 / 0.23 | 12.0 | 0.26 | 0.29 | 4.67 | 3/4 |
| V1 v3 + burst steps 10 (scripted_medium, 17:20) | HIDER_BURST_STEPS=10, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.39 | 0.14 / 1.00 / 0.25 / 0.16 | 12.0 | 0.29 | 0.30 | 4.72 | 2/4 |
| V3 v3 + burst speed 1.7 (scripted_medium, 17:20) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.7, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.39 | 0.15 / 1.00 / 0.25 / 0.16 | 12.5 | 0.27 | 0.30 | 4.75 | 2/4 |
| V5 v3 + seeker 1.20 (scripted_medium, 17:20) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.2, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 100 | 0.43 | 0.23 / 1.00 / 0.29 / 0.21 | 12.0 | 0.22 | 0.29 | 4.72 | 2/4 |
| W1 v3 + burst 10 + ring 3.0 (200/preset) (scripted_medium, 17:26) | HIDER_BURST_STEPS=10, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.44 | 0.20 / 1.00 / 0.31 / 0.23 | 12.0 | 0.25 | 0.30 | 4.42 | 2/4 |
| W3 v3 + burst 10 + burst speed 1.7 + ring 3.0 (200/preset) (scripted_medium, 17:26) | HIDER_BURST_STEPS=10, HIDER_BURST_SPEED=1.7, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.42 | 0.17 / 0.99 / 0.30 / 0.22 | 12.0 | 0.29 | 0.29 | 4.48 | 3/4 |
| W5 v3 + burst 10 + ring 3.0 + seeker 1.20 (200/preset) (scripted_medium, 17:26) | HIDER_BURST_STEPS=10, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.2, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.43 | 0.20 / 0.99 / 0.34 / 0.20 | 12.0 | 0.28 | 0.29 | 4.70 | 3/4 |
| W4 v3 + burst 10 + burst speed 1.7 + seeker 1.20 (200/preset) (scripted_medium, 17:26) | HIDER_BURST_STEPS=10, HIDER_BURST_SPEED=1.7, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.2, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.43 | 0.22 / 1.00 / 0.29 / 0.21 | 12.0 | 0.25 | 0.30 | 4.85 | 3/4 |
| W0 v3, task-1 values (200/preset) (scripted_medium, 17:26) | HIDER_BURST_STEPS=8, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.39 | 0.15 / 1.00 / 0.26 / 0.13 | 11.0 | 0.27 | 0.31 | 4.76 | 1/4 |
| W2 v3 + burst 10 + seeker 1.20 (200/preset) (scripted_medium, 17:26) | HIDER_BURST_STEPS=10, HIDER_BURST_SPEED=1.6, HIDER_RING_RADIUS=3.5, SEEKER_SPEED=1.2, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.43 | 0.22 / 1.00 / 0.29 / 0.23 | 12.0 | 0.24 | 0.30 | 4.84 | 2/4 |
| FREEZE env-v2 values, v3 escape lasts the whole burst (scripted_medium, 17:36) | HIDER_BURST_STEPS=10, HIDER_BURST_SPEED=1.7, HIDER_RING_RADIUS=3, SEEKER_SPEED=1.15, SEEKER_SLOW_STEPS=8, TAG_COOLDOWN_STEPS=8 | 200 | 0.42 | 0.17 / 1.00 / 0.31 / 0.21 | 13.0 | 0.30 | 0.29 | 4.48 | 3/4 |

Reproduce the final row:

```bash
pixi run python scripts/bot_occlusion.py --per-preset 200 --hiders scripted_medium
```

A trial with other values: add `--set HIDER_BURST_STEPS=8 --set HIDER_RING_RADIUS=3.5 ...` (constants are overridden for that process only).
