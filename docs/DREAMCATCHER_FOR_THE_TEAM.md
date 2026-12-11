# DreamCatcher: what changed, why, and where it stands (for the team)

Kevin's camera-based extension of our hide-and-seek project, compiled 2026-12-07 evening. It lives on branch
`dreamcatcher` of the team repository (a copy of `Kvnegd/DreamCatcher`, branches `rgb-belief-pilot` and
`fix/trustworthy-comparison`). Nothing on `main` or in Gavin's vector-game study was changed; that study's
environment, code and results stay as they are and are reported separately.

Detailed records, if you want more than this page:
- `docs/CAMGAME_METHOD.md`: formulation, information flow, architecture, losses, evaluations, comparison with the vector game.
- `docs/CAMGAME.md`: game rules, calibration, training stages, commands, and the dated decision log.
- `docs/CAMGAME_AUDIT.md`: the review of the comparison (evaluator and analysis fixes), all diagnostics, and every
  protocol amendment with its date.
- `docs/CAMGAME_DECISIONS.md`: choices that could look arbitrary, with their evidence and ablation cost.
- `docs/PAPER_WORDING.md` and `CMSC848X_Final_Project/main.tex`: the paper draft (completed vs planned evidence).

## 1. The question

Can a world model infer and track an opponent's location from first-person observations and memory, and does giving
its predicted location distribution to the policy improve tagging (Seeker) and evasion (Hider)? Both parts use one
method and, within each matched pair, one world model.

**Formulation.** A two-player, finite-horizon partially observable stochastic game. State: map, both poses, the
Hider's post-tag boost, the Seeker's freeze timer, tag arming, score, time left. Each agent observes its own 64 x 64
camera image, own pose, the public clock and the floor plan, and keeps a recurrent memory. Tags are zero-sum (+1
Seeker, -1 Hider); a Seeker exploration bonus, if adopted, makes training rewards general-sum, while evaluation counts
tags only. The learned opponent grid estimates one component of the hidden state; it is not claimed to be a
sufficient belief, and training against scripted opponents makes no equilibrium claim.

## 2. How it differs from the vector-game study

| | Vector game (Gavin, `env-v3`) | DreamCatcher (camera game) |
|---|---|---|
| Observation | 28-d vector incl. lidar and the opponent's relative position when visible | 64 x 64 first-person RGB image, floor plan, own pose, clock |
| World | 15 x 15 m, presets A-D | 49 training maps (hallway map + 48 generated mazes), 12 held out |
| Opponent head | 2-D position regression (MSE) | categorical distribution over 2,304 map cells (cross-entropy) |
| Policy input | latent only | latent + explicit grid (belief, or a uniform control) |
| Reward | +3 / +10 tags, visibility shaping | +-1 per distinct tag |
| Training | scripted stage, then alternating self-play | tracker on scripted rounds, then matched actors with a shared, updated world model vs scripted opponents |

Shared: the NM512 DreamerV3 backbone (512-unit GRU, 32 x 32 categorical latent, imagination actor-critic) and
opponent supervision from replay. **Scores are never pooled across the two.**

## 3. Decisions about the game (chronological; all dated in `docs/CAMGAME.md`)

1. **Renderer:** a NumPy ray caster (exact for vertical walls and a level camera), because MuJoCo's GPU rendering was
   broken on our workstation by a driver mismatch. A browser version reproduces every frame pixel for pixel.
2. **Floor plans:** pillars (15 m) -> a 20 x 20 m hallway map -> a pool of generated mazes (Kevin found outer-hallway
   chases trivial): irregular outlines, rooms with >= 2 doors, braided corridors, five door styles including a
   see-through slit. Training pool 49 maps, 12 held out.
3. **Bodies:** radius 0.35 m (players caught wall corners at 0.5 m), drawn as plain cylinders (a pixel-art walking
   figure was tried and dropped as unattractive).
4. **Speeds:** 3.0 / 2.85 m/s (Kevin: the walking pace of 1.15 / 1.0 m/s was too slow and chases too easy once seen);
   the 5% gap was chosen by a rule fixed before calibration.
5. **Tag:** centres within 0.8 m at the closest approach during a step (fast bodies could otherwise pass through each
   other).
6. **Freeze after a tag:** 5 s (Seeker cannot move, may turn); the fair minimum was 2.2 s, but 5 s puts the Hider out of
   sight at 82% of releases (53% at 2.2 s). Hider boost 1.55 x its speed for 7 steps.
7. **Round:** 90 s (3% tag-free rounds with scripted players).
8. **Not adopted:** power-ups (a Hider freeze after two quick tags, a Seeker boost after long sight): they would cap or
   reward the visible chase rather than tracking.

## 4. Decisions about the agent and training

1. **Inputs:** camera image and floor plan as one 4-channel CNN input; own pose and clock through an MLP; previous
   action into the recurrent model. Verified on the built encoder; hidden labels never reach the encoder, actor or
   critic (tests).
2. **Belief head:** MLP from `[h, z]` to 2,304 logits (48 x 48 cells of 0.5 m), non-walkable cells masked, trained
   with cross-entropy against the true cell (privileged training label only), gradient into the latent.
3. **Actor:** reads `[s_t, GridEncoder(g_t)]`, `g_t` = predicted belief or a uniform grid over walkable cells (the
   control, same shape and size); critic reads `s_t` only.
4. **Correctness fixes (`recipe_v2`):** imagined returns end at the round's end (from the public clock); imagination
   starts with a memoryless latent left out; replay covers every step of a round about equally.
5. **Evaluation fix:** checkpoints now record whether the actor reads the belief or the uniform grid; before, the
   evaluator would have scored a uniform-grid actor as a belief actor (no result was affected; none existed yet).
6. **Paired analysis:** belief vs uniform joined by training seed and evaluation start; hierarchical bootstrap;
   verdict beneficial / harmful / inconclusive per role.
7. **Self-play (previous game version):** produced no Seeker that found the Hider and no Hider better than the scripted
   one; deferred.
8. **Frozen world model (first matched design):** actors exploited its reward errors and collapsed; verified by
   replaying imagined action sequences in the simulator (56% imagined a tag, 0% happened).
9. **Current matched design:** per role and training seed, one world model initialised from the tracker and updated
   on half scripted rounds and a quarter each actor's rounds, shared by the belief actor and the uniform-grid actor;
   the same final model is used for the pair's tracking and gameplay evaluations.
10. **Seeker coverage bonus (under development comparison):** +0.01 per newly visited 2 m cell, at most 0.5 per round
    (a tag is +1); computed in imagination from the replayed visitation record and exact own kinematics (the world
    model's decoded positions were too coarse). Seeker only.

## 5. Results so far

- **Tracking (completed).** After losing sight, the Hider's belief beats the camera-only tracker and even a privileged
  last-sighting tracker (4.66 vs 5.85 / 5.47 m); the Seeker's beats the camera-only tracker 1-12 s after the loss.
  Both are overconfident and less precise than the camera while the opponent is visible.
- **Gameplay (in development).** Shared-model pilots: no collapse; the uniform-grid Seeker reached 0.10-0.13 tags per
  round and real pursuit after sightings, still far below the scripted Seeker (3.15); the coverage-bonus pilot raises
  coverage; decision on the final recipe pending. Final matched runs: about 13 h on our GPU once launched.

## 6. Where things are

Code: `dreamer/camgame_agent.py`, `dreamer/camgame_provenance.py`, `scripts/camgame/train_matched.py`,
`scripts/camgame/evaluate.py`, `hideseek/camgame/arm_analysis.py`, `hideseek/camgame/kinematics.py`,
`scripts/camgame/diagnose_*.py`, `scripts/camgame/verify_imagination.py`. Tests: `tests/test_camgame_*.py` (run the
legacy and camera-game suites as two `pytest` calls). Runs and checkpoints live on Kevin's workstation (`runs/`, not
in git). The browser game is `web/arena/index.html`.
