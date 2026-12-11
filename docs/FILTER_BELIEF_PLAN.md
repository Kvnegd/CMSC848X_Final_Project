# Filtered opponent belief (family FR): plan and frozen protocol

Written 2026-12-09 ~18:20 ET, before any FR model was trained. Asked for by Kevin on 2026-12-09 ("do all of these",
A6000s available for retraining) after the browser game showed the belief jumping across the map as soon as the player
hid behind a corner.

## Problem

The current belief (`BeliefHead`, families GR and VR) is decoded afresh from the latent at every 0.2 s step. Nothing
ties it to the previous step's belief, to how far the opponent can move, or to what the agent can currently see. Two
symptoms:

1. While the opponent is visible, the expected position is still 1.2–2.1 m off (pretrained Hider model, 0.4 m at best
   from the image geometry alone): the network must learn camera-to-map geometry implicitly
   (`runs/camgame/diagnosis/stage_r1/GR_hider_ckpt_18000.json`, `visible_err_by_distance_m`).
2. After losing sight, probability can appear anywhere walkable; in the first second a privileged last-seen rule is
   better (Seeker world model 2.58 m vs 1.28 m; paper, Section VI-A).

`scripts/camgame/diagnose_corners.py` (results in `runs/camgame/diagnosis/corners/`) measures both on the game's
checkpoints and the pretrained models.

## Design (`dreamer/camgame_filter.py`, `hideseek/camgame/visibility.py`)

The belief becomes recurrent state, updated each step:

1. **Motion**: a learned per-cell transition to the cell and its 8 neighbours (CNN over the belief and floor plan,
   FiLM-modulated by the latent), applied twice per step; only walkable targets, no corner cutting, so probability
   moves along walkable paths at most 2 cells (1.0–1.4 m) per step (fastest body: 0.88 m per step).
2. **Observation**: a detector on the latent predicts the opponent's polar bin in the agent's own view (9 bearings ×
   8 ranges) or "not in view". The visible cells and their bins come exactly from the agent's own pose and the floor
   plan (public). Jeffrey's rule sets each bin's total to the detector's probability; "not in view" covers every
   walkable cell the agent cannot see, so looking at empty space removes probability there.
3. Floor: 5% of the motion step's distribution and 0.01% uniform, so no walkable cell reaches zero.

Training: belief cross-entropy at the true cell (as GR, gradient into the latent) + detector cross-entropy against
the true polar bin or "not in view" (`priv_in_view`), weight 1. Labels never reach the policy. In imagination the
belief is carried with the agent's own pose stepped by the game's movement rules (`kinematics.step_pose`), the
detector on the imagined latent, and the visible cells from the imagined pose. The actor reads `[s_t, g(b_t)]` as in GR.

Choices that may look arbitrary (logged in `docs/CAMGAME_DECISIONS.md`): 2 substeps; eps 0.05; eta 1e-4; 9 × 8 bins with
range edges 2, 4, 6, 8, 11, 15, 20 m; line-of-sight tables with the viewer at its cell centre and the target counted
visible if a line reaches its centre or either side of a body there (validated on 12 recorded rounds: in view but
cell not visible 2.5–2.8% of in-view steps, cell visible but not in view 3.6–4.4% of out-of-view steps); detector
weight 1.

## Protocol (frozen before any FR result)

**Stage 1, pretraining pilot.** One world model per role, seed 0, exactly the GR recipe plus the filter:
`train_tracker.py --role <role> --data runs/camgame/chases/r1 --updates 18000 --eval-every 6000 --eval-rounds 100
--no-unseen-eval --seed 0 --configs camgame exposure filter --logdir runs/camgame/tracker_FR/<role>_s0`.
Scored with `diagnose_world_model.py` on the same 50 development rounds and settings as
`runs/camgame/diagnosis/stage_r1` (opponent speeds 2.85 / 3.0), and with `diagnose_corners.py` on the same 100 rounds.

**Gate for policy training** (A6000 time): proceed if, for both roles, FR's after-loss log score (nats, `seen_then_lost`
`nll`) is no worse than GR's at 18k updates (Seeker 5.78, Hider 5.98). Report every tracking number either way.

**Stage 2, policy training** (if the gate passes): the GR matched recipe plus `filter`, 3 seeds × 2 roles, 120 cycles,
188 updates per cycle, same world-model initialisation rule (the role's FR pretrained model), same scripted opponents,
same test starts (200 on training maps, 200 on held-out maps, greedy and sampled) at 60 and 120 cycles. Primary
comparison: FR vs GR, paired by seed and start, hierarchical bootstrap (`analyze_2x2.py` machinery); secondary: FR vs
VR. No tuning on test results; the protocol above is not changed after seeing pilot or test numbers (amendments, if
any, are dated here with their reason).

**Cost** (measured 2026-12-09 ~18:45 on the shared A5000, median of 4 updates, batch 16 x 64): world-model update
0.51 -> 0.65 s (Hider) and 0.45 -> 0.82 s (Seeker); actor update 0.62 -> 1.17 s and 0.65 -> 1.51 s. Policy training
should take about 1.6-2x the GR time.

**Browser game**: the JavaScript agent (`web/arena/agent.js`) would need the filter and the line-of-sight tables
before an FR agent can play in the page; done only if FR agents are trained.

## Decisions

- 2026-12-09 ~19:20 ET (Kevin): the two pretraining pilots run on the local workstation (systemd unit `dc-fr-pilot`,
  Hider then Seeker, ~6 h each; outputs `runs/camgame/tracker_FR/`, scores `runs/camgame/diagnosis/stage_r1/FR_*` and
  `runs/camgame/diagnosis/corners/FR_pre18k_*`). Policy training and the browser port are left for future work; the
  paper mentions the filter only as implemented, not trained.

## Submission status (2026-12-11)

Both seed-0 pretraining pilots reached 18,000 updates: `tracker_FR/{hider,seeker}_s0/ckpt_18000.pt`,
with `eval/belief_u18000.json` and run configuration records. They are distributed as follow-up world models,
separate from the final GR/VR policy results. No FR policy-training result or browser port is claimed.
The final paper now describes geometry-consistent opponent localization as the first next experiment. A walkable
cell mask does not by itself constrain paths between cells; the motion kernel, visibility correction and probability
floor require separate validation. The two-substep transition bound is not the exact physical speed bound.
