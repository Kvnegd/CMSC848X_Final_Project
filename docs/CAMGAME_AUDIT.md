# Making the belief-vs-prior comparison trustworthy: audit of 2026-12-07

Branch `fix/trustworthy-comparison` (from `rgb-belief-pilot` at `caae894`), worked in a separate worktree. Running
jobs, checkpoints, logs and the lab checkout were preserved; the paper, its figures and their source files were
not touched. Numbers below come from the JSON files named; `runs/` is not in git.

**Question.** Does giving an actor its predicted opponent-location grid help it play? Both arms share a recurrent
latent trained with opponent-cell supervision; the only difference is the explicit grid the actor reads (the
predicted belief, or a uniform prior over the map's walkable cells). Seeker: more distinct tags is better;
Hider: fewer tags conceded is better.

## 1. State of the experiment

**No matched-arm run has been trained in any game version.** The only arm run is a 3-cycle throughput benchmark
(`benchmark_G/arms_r16`, previous game, belief arm only). No learned agent has ever been evaluated by
`evaluate.py`; the five evaluation files are scripted-bot references from the pillars game.

| Game version | Rules | Chase data | World models (trackers) | Self-play | Arms | Evaluations |
|---|---|---|---|---|---|---|
| **current** (since 2026-12-07 11:45) | 90 s rounds, 5 s freeze, Seeker 3.0 / Hider 2.85 m/s, cylinders, 49 training maps + 12 held out | `chases/v6` (900 / 100 / 100 rounds, `7174ca1` / `caae894`) | `tracker_F/{seeker,hider}_s0` running (restarted 13:40, see section 6) | none | none | none |
| 2.2 s freeze (2026-12-07 10:45-11:45) | as current, freeze 2.2 s | `chases/v5_freeze2.2s` | `tracker_F_freeze2.2s_stopped` (~6,500 updates, stopped by decision) | none | none | none |
| **previous** (until 2026-12-07 10:15) | 120 s rounds, 6 s freeze, 1.15 / 1.0 m/s, pixel-art figures, same maps | `chases/v4` (700 / 100 / 100) | `tracker_G/{seeker,hider}_s0` (12,000 updates, `33cccca`) | `selfplay/G_s0` stopped at cycle 94 of 360 (`febfb69`); snapshots gen1-gen4 (cycles 20-80), latest (cycle 90) | 3-cycle benchmark only | none |
| hallway / pillars (2026-12-06) | single maps, 0.5 m bodies | `chases/v1`-`v3` | `tracker`, `tracker_H` | benchmarks only | none | 5 scripted references (`eval/reference/`) |

Matched-cell coverage (role x arm x training seed x opponent x map split), current game: **0 of 24 cells**
(2 roles x 2 arms x 3 seeds x 2 opponents, each evaluated on the training pool and the held-out maps). Every
self-play snapshot and tracker checkpoint is a belief actor (resolved from its own metadata, section 2); no
frozen world model is shared by any arm pair yet.

## 2. Evaluator fix (`0d5abc0`)

**Bug.** `evaluate.py` built every learned side as `CamAgent(load_config(["camgame"]))`, i.e. with
`actor_input: belief`, and then loaded the weights. The belief and prior arms have identical parameter shapes
and `state_dict` does not store the actor's input mode, so a prior-arm checkpoint loaded without any error as a
belief actor. Frozen opponents (`Pool.load`, used by self-play and by the arm trainer) had the same defect.

**Fix.** `dreamer/camgame_provenance.py` resolves each checkpoint independently before building it:
- claims about the actor input and role from the checkpoint (`actor_input`, `arm`, `role`), from the run that
  wrote it (`run_meta.json` beside it, or beside a self-play `gens/` directory) and from self-play file names;
- conflicting claims raise; missing claims raise unless a per-checkpoint override is given
  (`--override PATH:actor_input=prior[,role=seeker][,configs=camgame+small]`), and an override that contradicts
  recorded metadata also raises; nothing defaults to belief;
- the model is rebuilt from the recorded config blocks with the resolved input mode, loaded strictly, and the
  built actor's input mode is asserted;
- the evaluation JSON (schema 2) records, per learned side: checkpoint path and sha256, role, actor input and
  the source of each, run kind, training seed, the frozen world model (path, sha256), and any override.
- `Pool.load` uses the same resolution and checks the seat (role), also on cache hits.
- Trainers now save `actor_input` (in `CamAgent.save`), role, seed, config blocks and, for arms, the frozen
  world model's path and sha256. `evaluate.py --maps` is now required (primary: `train`).

**Regression tests** (`tests/test_camgame_eval_provenance.py`, through the real path `evaluate.evaluate`:
provenance, `CamAgent`, `AgentController`, `VecCamGame` rounds): a belief Seeker and a prior Hider play the same
rounds, and so do a prior Seeker and a legacy self-play Hider snapshot; forward hooks capture the tensor entering
each actor's grid encoder and check it equals the predicted masked softmax of the belief head (belief) or
mask / sum(mask) (prior). Also: an old arm checkpoint (mode only in `run_meta.json`), a legacy snapshot (mode
only in the run, role only in the file name), missing provenance (refused, then accepted with a recorded
override), conflicting provenance, a wrong seat, and frozen-opponent loading. Re-introducing the default-belief
build makes 3 of these tests fail.

**Exposure audit.** Every `*.pt` under `runs/camgame` (52 files) resolves cleanly, all as belief actors (no prior
arm exists). The five existing evaluation files have no learned side. **No evaluation was affected, so none was
replaced or re-run.**

## 3. Paired analysis (`6b9d8ed`)

`analyze_arms.py` matched files by name only, bootstrapped the two arms independently (losing the pairing),
skipped missing partners silently and could only say "helps" or "no detectable effect". Now
(`hideseek/camgame/arm_analysis.py`):
- conditions (role, opponent identity, map split and pool, game settings, greedy or sampled) come from each
  evaluation's recorded provenance; files without it are refused;
- belief and prior are joined by training seed, rounds by evaluation-round seed; duplicates and differing world
  models within a pair are errors; missing partners and unmatched rounds are listed (`status: partial`);
- per seed, the mean paired difference; estimate = mean over seeds; 95% interval by hierarchical bootstrap over
  training seeds, then paired rounds within seed;
- verdict per role direction: beneficial / harmful / inconclusive; the interval's conditioning is stated
  (shared frozen world model(s), opponent, map pool; no world-model training variability);
- held-out maps are separate rows from the primary training-pool rows.

Tests (`tests/test_camgame_arm_analysis.py`, 12): favourable and unfavourable effects for both roles, identical
scores (difference 0, zero-width interval, inconclusive), shuffled files and rounds, pairing by round seed not
position, missing partners, unmatched rounds, duplicates, world-model mismatch, missing provenance, separate
conditions.

## 4. Diagnosis

### 4.1 Previous game (walking speed, pixel-art figures): world models on fixed held-out rounds

`scripts/camgame/diagnose_world_model.py` on the 100 rounds of `chases/v4/heldout` (scripted medium vs medium),
each filtered with the role's own observations and actions; baselines widen at the recorded game's opponent
speed. Files: `runs/camgame/diagnosis/previous_game/*__v4_heldout.json`.

Localization, mean distance (m) from the belief's expected position to the opponent, by history type:

| Model | Never seen | Visible | Seen then lost | 1-5 steps | 6-15 | 16-30 | 31-60 | 61+ |
|---|---|---|---|---|---|---|---|---|
| Seeker tracker (`tracker_G`) | 9.03 | 1.58 | 3.88 | 2.17 | 2.70 | 3.78 | 5.35 | 9.24 |
| Seeker after self-play (`G_s0` latest) | 10.26 | 3.27 | 5.13 | 4.31 | 4.78 | 5.12 | 5.82 | 7.21 |
| Exact last sighting (optimistic) | 9.57 | 0.05 | 2.64 | 0.47 | 1.60 | 2.85 | 4.78 | 7.74 |
| Uniform | 9.57 | 8.12 | 8.88 | 8.93 | 9.12 | 8.99 | 8.40 | 8.42 |
| Hider tracker (`tracker_G`) | 8.07 | 1.22 | 3.69 | 1.50 | 1.63 | 2.45 | 5.34 | 8.29 |
| Hider after self-play (`G_s0` latest) | 8.96 | 2.83 | 6.10 | 3.53 | 4.06 | 5.03 | 7.65 | 10.92 |
| Exact last sighting (optimistic) | 7.64 | 0.05 | 3.60 | 0.38 | 1.46 | 3.56 | 6.06 | 7.96 |

The Seeker's belief never beats the exact last sighting; the Hider's does 3-12 s after losing sight. Self-play
made both beliefs worse on these scripted histories (Seeker 3.88 -> 5.13 m, Hider 3.69 -> 6.10 m), visible error
included: the self-play data drifted the belief away from what the trackers had learned.

Reward head (role-signed prediction; tags +1 for the Seeker, -1 for the Hider):

| Model | at true tags (n 298) | at near-misses (armed, <= 1.6 m, no tag within 3 steps; n 2,222) | ordinary steps | AUC tag vs near-miss | Imagined tag from 1 step before a real tag | Imagined tag from a near-miss with no tag in 10 steps (n 542) |
|---|---|---|---|---|---|---|
| Seeker tracker | 0.72 | 0.002 | 0.000 | 0.998 | 48% | 33% |
| Seeker after self-play | 0.62 | 0.001 | 0.000 | 0.995 | 24% | 8% |
| Hider tracker | 0.59 | 0.002 | 0.000 | 0.993 | 34% | 6% |
| Hider after self-play | 0.44 | 0.004 | 0.002 | 0.965 | 20% | 8% |

("Imagined tag" = the open-loop prior, rolled forward with the recorded ego actions, predicts a reward above 0.5
at some step within 10. From one step before a real tag, the imagined reward peaks, whatever its height, at the
right step +-1 in 74-99% of cases, so timing is right and the magnitude is what is missing.)
Filtering on real observations, the reward head discriminates tags almost perfectly. In imagination, the signal
the actor learns from is weak: from one step before a real tag it fires in 20-48% of cases, and decays with
distance to the tag (Seeker tracker: 25% from 8 steps before); for the Seeker tracker it also fires on 33% of
clean near-misses.

### 4.2 Previous game: behaviour against a common scripted opponent

`scripts/camgame/diag_collect_rounds.py` run from a checkout of `febfb69` (that game's rules and renderer), 40
rounds on identical starts (evaluation seeds 60,000-60,039, training pool), greedy actions; analysed by
`scripts/camgame/diagnose_pursuit.py` (`runs/camgame/diagnosis/previous_game/pursuit.json`, `rounds_*.npz`).

| Matchup | Tags per round | Seeker sees Hider (share of steps) | Rounds with any sighting | 2 m cells visited per round (Seeker / Hider) |
|---|---|---|---|---|
| Scripted vs scripted | 2.75 | 33% | 80% | 45 / 21 |
| Learned Seeker (latest) vs scripted Hider | 0.03 | 0.8% | 15% | 17 / 4 |
| Scripted Seeker vs learned Hider (latest) | 4.90 | 36% | 90% | 34 / 6 |

Progress by generation against the same scripted opponent (paired difference vs scripted-vs-scripted on the same
starts, round bootstrap 95% interval):

| Snapshot (cycle) | Seeker: tags made | vs scripted | Hider: tags conceded | vs scripted |
|---|---|---|---|---|
| gen1 (20) | 0.00 | -2.75 [-3.38, -2.10] | 3.25 | +0.50 [-0.35, +1.32] |
| gen2 (40) | 0.10 | -2.65 [-3.30, -1.97] | 3.20 | +0.45 [-0.25, +1.15] |
| gen3 (60) | 0.03 | -2.73 [-3.35, -2.07] | 3.12 | +0.38 [-0.38, +1.15] |
| gen4 (80) | 0.10 | -2.65 [-3.25, -2.02] | 2.48 | -0.28 [-1.07, +0.53] |
| latest (90) | 0.03 | -2.73 [-3.35, -2.10] | 4.90 | +2.15 [+1.30, +3.02] |

The rising current-vs-current tag count during self-play (0.05 to 1.85 per round) therefore did not reflect
improvement of both roles: no Seeker generation learned to find the Hider, and no Hider generation is measurably
better than the scripted Hider.

**Why the Seeker fails.** Not pursuit mechanics: on its pursuit steps it commands motion toward the Hider (93%
with cosine > 0.7, median 0.98), realises 0.95 of a step of closing per step, is blocked by walls on 13% of
moving steps, and the traversable path is close to the straight line (median ratio 1.12). It fails to *search*:
it covers 17 two-metre cells per round (scripted Seeker 45), mostly moving forward (38%) or forward while turning
left (28%), and sees the Hider in 6 of 40 rounds. Its actor entropy collapsed from 1.16 to 0.17 nats (maximum
3.30) between the first and second self-play cycles (150-300 updates), reproducibly in `G_s0` and in the
self-play benchmark, while the Hider stayed near 2.4 nats and a fresh arm actor on a frozen world model stayed
near 3.1. Searching pays off far beyond the 15-step imagination horizon, and the imagined reward signal near
contact is weak (table above), so the collapse is not corrected. This is a training failure; rescoring cannot
repair it.

### 4.3 Finite horizon

- The clock ends the scored game, but replay supplies `is_terminal = 0` on every step, so the continuation head
  learns "never ends" (predicted 1.000 at every step, the last included, for every model above).
- Imagination (15 steps) discounts by `gamma * cont = 0.99` and bootstraps with the critic, so values are
  infinite-horizon. Replay chunks never cross a round's end, so post-buzzer dynamics are pure extrapolation.
- How often imagination crosses the buzzer: chunks of 64 steps start uniformly within a round, so starts in the
  last 15 steps are 0.5% of all imagination starts (3.3% if uniform). The actor objective is barely affected.
- Measured consequence on the critics (`G_s0` latest, value role-signed, vs the realised discounted return of the
  same held-out rounds): Seeker value 0.61 / 0.63 / 0.60 / 0.42 at 0-10 / 11-50 / 51-150 / 151+ steps left,
  realised 0.05 / 0.21 / 0.42 / 0.50; Hider (tags conceded) 0.14 / 0.14 / 0.12 / 0.07 vs 0.05 / 0.21 / 0.42 / 0.50.
  The critic ignores the clock: it does not fall toward the buzzer.
- The same sampler under-trains the start of a round: the first 12.6 s (the initial search) get 8% of samples
  instead of 14%, and step 0 gets 1.6% of a mid-round step's coverage.
- Possible fix (a training-objective change, **not made**): mark the last step of a round terminal
  (`cont = 0`; the scored game does end there) and sample chunk starts so every step is covered equally. Both
  arms share the code, so this bias is not a confound for the belief-vs-prior difference.

### 4.4 Current game: final trackers (`tracker_F`, 12,000 updates) on held-out rounds

`scripts/camgame/diagnose_world_model.py`, 100 rounds per split (`chases/v6/heldout`: new rounds on the training maps;
`heldout_unseen`: the 12 unseen maps), scripted medium vs medium, each round filtered with the role's own observations
and actions. Error: mean distance (m) from the belief's expected position to the opponent. Log score: negative log
probability of the true 0.5 m cell (nats; uniform about 7.4). 90% region: share of steps whose true cell lies in the
smallest set of cells holding 90% of the probability (calibrated: 0.90), and that set's mean area. Camera = last
colour detection in the agent's own image (non-privileged); **privileged** = Gaussian at the opponent's true position
at the last sighting (optimistic: no agent has it). Files: `runs/camgame/diagnosis/current/tracker_F_<role>__v6_<split>.json`.

**Seeker, training maps**

| History (steps since sighting) | n | Belief: error / log score / 90% hit / area | Camera-only | Privileged last sighting | Uniform |
|---|---|---|---|---|---|
| visible | 11906 | 2.59 / 5.33 / 0.90 / 52 m² | 0.41 / 2.31 / 0.97 / 10 m² | 0.05 / 1.84 / 1.00 / 3 m² | 9.00 / 7.44 / 0.90 / 386 m² |
| never seen | 14168 | 9.05 / 7.72 / 0.53 / 68 m² | 9.24 / 7.45 / 0.90 / 387 m² | 9.24 / 7.45 / 0.90 / 387 m² | 9.24 / 7.45 / 0.90 / 387 m² |
| seen then lost | 19026 | 6.27 / 7.01 / 0.63 / 68 m² | 6.61 / 6.68 / 1.00 / 279 m² | 6.42 / 6.59 / 1.00 / 274 m² | 8.98 / 7.43 / 0.90 / 382 m² |
| 1-5 (0.2-1 s) | 3579 | 3.10 / 5.72 / 0.85 / 56 m² | 1.92 / 4.63 / 1.00 / 58 m² | 1.26 / 4.25 / 1.00 / 36 m² | 9.44 / 7.44 / 0.90 / 384 m² |
| 6-15 (1.2-3 s) | 3180 | 3.99 / 6.28 / 0.78 / 68 m² | 4.67 / 6.39 / 1.00 / 197 m² | 4.38 / 6.31 / 1.00 / 189 m² | 8.99 / 7.44 / 0.90 / 383 m² |
| 16-30 (3-6 s) | 2956 | 5.58 / 6.88 / 0.68 / 92 m² | 7.20 / 7.18 / 1.00 / 334 m² | 7.14 / 7.16 / 1.00 / 333 m² | 8.34 / 7.43 / 0.90 / 383 m² |
| 31-60 (6-12 s) | 3114 | 7.99 / 7.50 / 0.55 / 76 m² | 8.48 / 7.37 / 0.99 / 368 m² | 8.46 / 7.37 / 0.98 / 368 m² | 8.73 / 7.42 / 0.90 / 379 m² |
| 61+ (> 12 s) | 6197 | 8.75 / 7.95 / 0.44 / 61 m² | 9.08 / 7.42 / 1.00 / 379 m² | 9.08 / 7.42 / 1.00 / 379 m² | 9.13 / 7.43 / 0.90 / 380 m² |

**Seeker, unseen maps**

| History (steps since sighting) | n | Belief: error / log score / 90% hit / area | Camera-only | Privileged last sighting | Uniform |
|---|---|---|---|---|---|
| visible | 11563 | 2.51 / 5.39 / 0.90 / 52 m² | 0.36 / 2.28 / 0.97 / 8 m² | 0.05 / 1.84 / 1.00 / 3 m² | 8.84 / 7.45 / 0.90 / 390 m² |
| never seen | 13497 | 9.71 / 7.68 / 0.54 / 73 m² | 9.68 / 7.47 / 0.90 / 396 m² | 9.68 / 7.47 / 0.90 / 396 m² | 9.68 / 7.47 / 0.90 / 396 m² |
| seen then lost | 20040 | 7.12 / 7.23 / 0.62 / 69 m² | 7.19 / 6.80 / 0.99 / 303 m² | 7.01 / 6.72 / 0.99 / 297 m² | 9.26 / 7.46 / 0.90 / 391 m² |
| 1-5 (0.2-1 s) | 3188 | 3.01 / 5.68 / 0.86 / 58 m² | 1.93 / 4.63 / 0.99 / 61 m² | 1.25 / 4.25 / 1.00 / 37 m² | 9.29 / 7.45 / 0.90 / 388 m² |
| 6-15 (1.2-3 s) | 2977 | 4.26 / 6.37 / 0.75 / 72 m² | 4.96 / 6.42 / 1.00 / 209 m² | 4.57 / 6.32 / 1.00 / 196 m² | 9.23 / 7.45 / 0.90 / 389 m² |
| 16-30 (3-6 s) | 2833 | 5.92 / 7.11 / 0.64 / 90 m² | 7.48 / 7.17 / 1.00 / 341 m² | 7.41 / 7.16 / 1.00 / 340 m² | 8.77 / 7.45 / 0.90 / 390 m² |
| 31-60 (6-12 s) | 3456 | 8.40 / 7.63 / 0.56 / 77 m² | 8.74 / 7.39 / 0.98 / 379 m² | 8.73 / 7.38 / 0.98 / 379 m² | 9.08 / 7.46 / 0.90 / 391 m² |
| 61+ (> 12 s) | 7586 | 9.84 / 8.09 / 0.48 / 61 m² | 9.47 / 7.45 / 0.99 / 392 m² | 9.47 / 7.45 / 0.98 / 392 m² | 9.53 / 7.46 / 0.90 / 394 m² |

**Hider, training maps**

| History (steps since sighting) | n | Belief: error / log score / 90% hit / area | Camera-only | Privileged last sighting | Uniform |
|---|---|---|---|---|---|
| visible | 12539 | 2.01 / 5.20 / 0.88 / 43 m² | 0.54 / 2.70 / 0.93 / 17 m² | 0.04 / 1.86 / 1.00 / 3 m² | 8.73 / 7.44 / 0.90 / 385 m² |
| never seen | 13459 | 8.25 / 7.87 / 0.61 / 190 m² | 7.99 / 7.44 / 0.90 / 387 m² | 7.99 / 7.44 / 0.90 / 387 m² | 7.99 / 7.44 / 0.90 / 387 m² |
| seen then lost | 19102 | 4.66 / 6.48 / 0.76 / 103 m² | 5.85 / 6.70 / 0.98 / 293 m² | 5.47 / 6.51 / 0.98 / 276 m² | 8.22 / 7.43 / 0.90 / 383 m² |
| 1-5 (0.2-1 s) | 3906 | 2.32 / 5.41 / 0.84 / 44 m² | 1.95 / 4.92 / 1.00 / 91 m² | 0.91 / 4.23 / 1.00 / 42 m² | 8.84 / 7.44 / 0.90 / 384 m² |
| 6-15 (1.2-3 s) | 3137 | 2.67 / 5.66 / 0.82 / 44 m² | 4.70 / 6.47 / 1.00 / 244 m² | 3.93 / 6.24 / 1.00 / 209 m² | 8.77 / 7.43 / 0.90 / 382 m² |
| 16-30 (3-6 s) | 3110 | 3.77 / 6.17 / 0.80 / 67 m² | 7.17 / 7.14 / 1.00 / 349 m² | 6.95 / 7.09 / 1.00 / 342 m² | 8.54 / 7.43 / 0.90 / 382 m² |
| 31-60 (6-12 s) | 3291 | 5.10 / 6.88 / 0.74 / 121 m² | 6.98 / 7.35 / 0.99 / 373 m² | 6.95 / 7.34 / 1.00 / 372 m² | 7.35 / 7.43 / 0.90 / 381 m² |
| 61+ (> 12 s) | 5658 | 7.62 / 7.60 / 0.66 / 185 m² | 7.81 / 7.43 / 0.94 / 382 m² | 7.81 / 7.43 / 0.94 / 382 m² | 7.83 / 7.44 / 0.90 / 383 m² |

**Hider, unseen maps**

| History (steps since sighting) | n | Belief: error / log score / 90% hit / area | Camera-only | Privileged last sighting | Uniform |
|---|---|---|---|---|---|
| visible | 12074 | 2.01 / 5.25 / 0.88 / 46 m² | 0.56 / 2.73 / 0.92 / 18 m² | 0.04 / 1.86 / 1.00 / 3 m² | 8.71 / 7.45 / 0.90 / 390 m² |
| never seen | 12283 | 8.33 / 7.96 / 0.59 / 196 m² | 8.07 / 7.47 / 0.90 / 395 m² | 8.07 / 7.47 / 0.90 / 395 m² | 8.07 / 7.47 / 0.90 / 395 m² |
| seen then lost | 20743 | 5.38 / 6.76 / 0.73 / 115 m² | 6.57 / 6.82 / 0.97 / 313 m² | 6.26 / 6.67 / 0.98 / 299 m² | 8.64 / 7.46 / 0.90 / 392 m² |
| 1-5 (0.2-1 s) | 3513 | 2.30 / 5.61 / 0.82 / 47 m² | 1.91 / 4.92 / 0.99 / 90 m² | 0.89 / 4.25 / 1.00 / 43 m² | 8.73 / 7.45 / 0.90 / 390 m² |
| 6-15 (1.2-3 s) | 3068 | 2.63 / 5.76 / 0.80 / 49 m² | 4.56 / 6.47 / 1.00 / 246 m² | 3.88 / 6.26 / 1.00 / 214 m² | 8.69 / 7.45 / 0.90 / 389 m² |
| 16-30 (3-6 s) | 3288 | 3.86 / 6.27 / 0.78 / 73 m² | 7.12 / 7.16 / 1.00 / 357 m² | 6.92 / 7.11 / 1.00 / 351 m² | 8.47 / 7.46 / 0.90 / 391 m² |
| 31-60 (6-12 s) | 3908 | 5.88 / 7.20 / 0.70 / 130 m² | 7.86 / 7.38 / 0.99 / 384 m² | 7.81 / 7.37 / 1.00 / 382 m² | 8.25 / 7.46 / 0.90 / 392 m² |
| 61+ (> 12 s) | 6966 | 8.57 / 7.78 / 0.63 / 191 m² | 8.83 / 7.46 / 0.93 / 393 m² | 8.82 / 7.46 / 0.93 / 393 m² | 8.86 / 7.47 / 0.90 / 395 m² |

Reward head and imagination (role-signed predicted reward; near-miss: armed, <= 1.6 m, no tag within 3 steps;
imagined tag: open-loop prior with the recorded ego actions predicts > 0.5 within 10 steps):

| Model, split | at tags | at near-misses | AUC tag vs near-miss | imagined tag from 1 / 4 steps before a tag | from clean near-misses | continuation at the last step |
|---|---|---|---|---|---|---|
| seeker, heldout | 0.88 (n 318) | 0.020 | 0.991 | 0.42 / 0.24 | 0.35 (n 209) | 1.000 |
| seeker, heldout_unseen | 0.91 (n 312) | 0.013 | 0.994 | 0.42 / 0.25 | 0.28 (n 224) | 1.000 |
| hider, heldout | 0.71 (n 318) | 0.003 | 0.985 | 0.36 / 0.19 | 0.08 (n 209) | 1.000 |
| hider, heldout_unseen | 0.64 (n 312) | 0.012 | 0.966 | 0.32 / 0.18 | 0.06 (n 224) | 1.000 |

**What this shows (measured).**
- *Hider:* after losing sight of the Seeker, the belief's expected position is closer than both last-sighting
  baselines, including the privileged one (4.66 vs 5.47 m on training maps, 5.38 vs 6.26 m on unseen maps), with
  a better log score than the camera-only baseline; the advantage is largest 1-12 s after the loss (for example
  3.77 vs 7.17 m at 3-6 s).
- *Seeker:* the belief beats the camera-only baseline 1-12 s after losing sight (5.58 vs 7.20 m at 3-6 s) but not
  in the first second (3.10 vs 1.92 m), and overall it ties the privileged baseline (6.27 vs 6.42 m; 7.12 vs
  7.01 m on unseen maps).
- *Calibration:* both beliefs are overconfident once the opponent is out of view: their 90% regions hold the true
  cell 44-86% of the time (88-90% while it is visible); before
  the first sighting and more than 12 s after losing sight the Seeker's log score is worse than uniform.
- *Visible opponent:* the belief is 2.0-2.6 m off while a colour detector on the same image is 0.4-0.6 m off: the
  world model does not extract all the position information the camera already gives.
- *Generalisation:* unseen maps cost the Seeker about 0.9 m and the Hider about 0.7 m after losing sight.
- *Reward head:* tags are recognised from the latent (AUC 0.97-0.99), but open-loop imagination predicts the tag
  from one step before it in only 32-42% of cases, and the Seeker's imagination also predicts tags after 28-35%
  of clean near-misses.
- *Continuation:* 1.000 at the last step for every model (rounds treated as never ending).

## 5. Run instructions corrected (`ba55196`)

README and `docs/CAMGAME.md` pointed at the previous game (v4, `tracker_G`, `G_s0`, 120 s rounds, "~22 h"), the
command block used `evaluate.py` without `--maps` (now required) and `analyze_arms.py` without `--dir`, the
status table said self-play was running, and the code map listed the removed sprite module. The corrected
command block is in `docs/CAMGAME.md` ("Commands (current pipeline)"); the analysis plan has a dated amendment
for the paired statistic and 90 s rounds (before any arm was trained).

## 6. Incident

At 13:34:52 `systemd-oomd` killed the editor's process group under memory pressure: four diagnostics (each then
loading 100 image rounds) and three rollout collectors ran beside the two trackers on the 31 GB machine. The
trackers lived in that group and died at about 5,800 updates (kept as `tracker_F_oomkilled_1334`); they were
restarted from scratch in their own systemd scopes, and diagnostics now stream rounds and run one at a time in
6 GB-capped scopes.

## 8. Recipe changes and development pilot (fixed 2026-12-07 15:50, before any arm or pilot run)

**Confirmed correctness issues, fixed behind config switches (`recipe_v2`, commit `279d47e`; defaults reproduce
every earlier run).**
1. *Finite horizon.* The scored round ends at the clock's end, but the targets were infinite-horizon
   (measured: critic values do not fall toward the buzzer, section 4.3). With `finite_horizon`, each imagination
   start's steps left come from its public clock; the reward for arriving at the final state counts, nothing
   after it does, and nothing bootstraps past it. The frozen world model's continuation head still predicts
   "never ends"; the cut is applied from the clock instead, so the world-model checkpoints are unchanged.
2. *Memoryless imagination starts.* Every replay chunk starts with an empty latent; its first steps are states
   the policy never meets in play (the belief loss already skips 8 of them). With `actor_burnin: 8` these
   starts are left out of the actor-critic update.
3. *Coverage of early-round states.* Uniform chunk starts give the first 12.6 s of a round 8.2% of training
   starts instead of 14%. `replay_coverage: uniform_step` raises it to 12.7% (step 0: 7% of a mid-round step;
   fixed-length chunks cannot tile a 451-step round exactly).

These apply to both arms and both roles; the world models are not retrained.

**Development pilot** (selection of the entropy bonus; no final test data used):
- Role: Seeker (the role whose previous policy collapsed). Frozen world model: `tracker_F/seeker_s0/ckpt_12000.pt`.
  Opponent: `scripted_medium`. Maps: training pool. Recipe: `recipe_v2`. Training seed 0.
- Conditions: entropy bonus 3e-4 (current) and 1e-3 (`ent_1e3`), each with the belief arm and the prior arm:
  4 runs, 20 cycles each (2,260 actor-critic updates), identical budgets.
- Evaluation: development seeds 30,000-30,039 (not the evaluation seeds 60,000+), training-pool maps (not the
  held-out test maps), against `scripted_medium`, greedy and sampled actions; references: scripted Seeker and
  random Seeker on the same rounds. Recorded: tags, Seeker coverage (2 m cells), first sighting, sightings,
  action entropy (training and empirical), and two representative videos.
- **Selection rule.** Take 1e-3 if, averaged over both arms and both action modes, it gives higher Seeker coverage
  and more sightings than 3e-4 without fewer tags; otherwise keep 3e-4. The same value is then used for every
  run of both roles.
- **"Still failing" rule.** If under the selected value both arms make fewer than 0.3 tags per round (scripted:
  about 3) and cover less than half the scripted Seeker's cells, the pilot has failed: a capped first-visit
  coverage bonus is then proposed (not implemented without approval), and the final matched experiment is
  reported as a limitation if it remains degenerate.

### 8.1 Pilot, first observations (2026-12-07 16:05; measured)

- The second run of the first pilot pair (prior arm, 3e-4) crashed in its first update: one arm run holds ~17 GB
  of the 24 GB GPU through PyTorch's caching allocator (9.1 GB peak allocated). It is kept as
  `pilot_F/seeker/ent3e-4/prior_s0_crashed_gpu_oom` and rerun with the same seed under a per-process memory cap
  (`DREAMCATCHER_GPU_FRACTION`, `8b15d19`; memory handling only).
- **The belief-arm Seeker at entropy 3e-4 collapsed again**: action entropy 3.12 -> 0.50 nats between cycles 3 and 5
  (~230-450 updates), while its *imagined* reward rose from 0.000 to ~0.06 per step (about 27 tags per 90 s round)
  and its value estimate kept rising; in real play it made 0-0.06 tags per round and saw the Hider on 0.2-0.5% of
  steps.
- **Measured cause: the actor exploits the frozen world model.** `scripts/camgame/diagnose_imagination.py`, 304 starts
  from 8 held-out scripted rounds, 15-step imagination (`diagnosis/current/imagination_pilot_ent3e-4_belief_cycle10.json`):
  imagined Seeker reward per step 0.0745 under the trained actor, 0.0040 under the scripted Seeker's recorded actions,
  0.0003 under random actions; the real tag rate of that scripted play is 0.0078 per step. Under realistic behaviour
  the model's imagination is roughly calibrated; the actor has found action sequences for which the frozen model
  predicts ten times the scripted tag rate. Because the world model is frozen, it never sees the actor's own
  behaviour and nothing corrects these predictions.
- *Proposed explanation, not yet tested:* this is the same mechanism as the previous game's self-play collapse
  (there the world model did train on the actor's data, but the collapse came within the first ~300 updates).

## 9. Amendment: shared, updated world model (decided by Kevin 2026-12-07 16:35, before any run of it)

**Why.** The frozen-tracker pilot failed (section 8.1): with the world model frozen, fresh actors in both arms
learn action sequences for which the model imagines tags that do not happen, and collapse within ~300-450 updates
at entropy 3e-4 and 1e-3 alike (measured). A coverage bonus would not remove the incentive to exploit false tag
predictions, so none is added.

**Design** (`scripts/camgame/train_matched.py`), one process per (role, training seed):
- one world model, initialised from that role's tracker (`tracker_F/<role>_s0/ckpt_12000.pt`), **shared** by a
  belief actor and a prior actor; both actors start from identical weights (same seed), and differ only in the
  grid they read;
- each cycle, 16 rounds against the fixed scripted opponent: 8 played by the belief actor and 8 by the prior actor,
  on the same 8 seeds (paired starts); each arm's rounds go to its own replay;
- world-model updates (all losses, including the belief cross-entropy on the privileged true cell) on batches drawn
  half from each arm's replay, so the shared model learns from both actors' behaviour equally; then each actor and
  critic is updated on starts from its own arm's replay (same number of updates per arm); `recipe_v2`, entropy as
  selected by the pilot rule;
- both arms always read the same world model; at the end, each arm's checkpoint contains that final shared world
  model (identical weights; its sha256 is recorded), and **the same final world model is used for the tracking
  evaluation (A) and the policy evaluation (B)**.

**Changes to the plan this implies.** The policy comparison is now between two actors co-trained with one
continually updated, opponent-supervised world model, rather than on a frozen tracker. The common opponent is
`scripted_medium` only (self-play is deferred, so there is no self-play snapshot opponent); the Seeker is evaluated
against the scripted Hider and the Hider against the scripted Seeker. Primary map split: training pool; secondary:
the 12 held-out maps. Evaluation seeds 60,000-60,199, greedy actions primary, sampled secondary. Intervals
resample actor training seeds and paired starts; within a seed the two arms share a world model, and the three
seeds give three world models per role, so seed-to-seed variation now includes world-model training variation.
Before the full runs: a development pilot (Seeker, seed 0, development seeds, training maps) checks that the actors
no longer collapse and that real tags rise.

### 9.1 Matched pilot 1 and an amendment (2026-12-07 17:25, before pilot 2)

**Measured (pilot 1, Seeker seed 0, entropy 3e-4, `pilot_matched_F/seeker/s0`).** With the shared world model
updated on both arms' data, the exploitation was corrected: the prior arm began to collapse (entropy 3.21 -> 0.11 by
cycle 4) and recovered to 3.23 by cycle 6 as the world model learned from that behaviour and the imagined reward fell
back to 0. But neither actor learned: imagined reward 0.000, entropy near the maximum (3.2 of 3.3), 0 real tags,
the Hider in view on 0.1-0.8% of steps through cycle 12. Random Seekers never tag the scripted Hider (0.00 per round on
the 40 development rounds), so the shared world model trains on tag-free rounds only and its reward head learns that
tags do not happen: no signal reaches either actor.

**Amendment.** As in the earlier self-play protocol (which preloaded 200 recorded scripted rounds), a fixed store of
the first 200 rounds of `chases/v6/train` (the trackers' own training data) is kept beside the arms' replays and never
overwritten. World-model batches: half from that store, a quarter from each arm; actor-critic batches: half from that
store, half from the arm's own rounds. Identical for both arms. Entropy bonus: 1e-3, as selected by the pilot rule
(section 8). Pilot 2 (Seeker, seed 0, 15 cycles, development rounds) checks whether real tags and coverage rise.

### 9.2 Amendment: Seeker coverage bonus, development comparison (authorised by Kevin; recorded 2026-12-07 ~17:50, before any run of it)

**Reward (Seeker training objective only; the Hider's reward and all evaluation scores are unchanged).**
`r_t = r_tag,t + b_t`, with `b_t = beta * 1[c(p_t) not in V_{t-1}] * 1[|V_{t-1}| - 1 < K]`, where `p_t` is the
Seeker's own position (permitted information), `c(.)` its 2 m cell on the 24 m canvas (12 x 12 cells; only
traversable cells can be occupied), `V_t` the set of cells occupied so far in the round (reset every round,
`V_0 = {c(p_0)}`), `beta = 0.01` per newly visited cell and `K = 50` credited cells, so the exploration return is at
most `0.5` per round. Scale: a tag is worth +1; the scripted Seeker makes ~3.2 tags and covers ~60 cells per 90 s
round on the development rounds, so a scripted-like search earns at most half a tag, about 1/6 of its tag return.
Crossing a 2 m cell takes about 3-4 steps at 3 m/s, so while exploring the bonus is ~0.003 per step, the same order
as the scripted tag rate (~0.007 per step): a usable early signal that cannot outweigh one tag. No annealing in this
pilot (the question is whether the signal works); if the pilot shows coverage farming or abandoned chases, the
final recipe anneals `beta` linearly to 0.

**How it reaches the imagined actor-critic objective (`dreamer/camgame_agent.py: coverage_bonus`).** The bonus is
*computed* in imagination, not predicted by the reward head (the reward head stays tag-only; the world model is not
changed): for each imagination start, `V` is the exact visitation record of that replayed round up to the start step
(stored per step in the replay from the Seeker's own observed positions); for each imagined state, the own position
is read from the world model's pose decoder (vector branch only), and the same first-visit rule and cap are applied
along the imagined trajectory; the result is added to the predicted tag reward in the lambda-returns. The actor and
critic inputs are unchanged (no explicit visitation map): the visitation history is available to them only through
the recurrent latent, a limitation of this smallest implementation. Risk checked in the pilot: exploitation of
pose-decoder errors (imagined novelty that does not happen), by comparing imagined bonus with the real exploration
return.

**Matching.** Identical bonus, scale, cap and schedule for the belief and prior actors. Comparison: pilot 2 (no bonus)
vs pilot 3 (bonus), same tracker initialisation, seed, scripted store, entropy (1e-3), `recipe_v2`, budget (15 cycles)
and development evaluation rounds; the two run side by side on the GPU. Cost: the bonus adds a pose decode per
imagined state (vector branch) and a 15-step loop per update: negligible against the update.

### 9.3 Measured before pilot 3: imagination vs the simulator, and the bonus's position source (2026-12-07 ~18:15)

**Exploitation verified in the simulator** (`scripts/camgame/verify_imagination.py`,
`diagnosis/current/verify_frozen_pilot_ent3e-4_belief.json`). The collapsed frozen-pilot Seeker (belief arm, 3e-4)
played 3 development rounds against the scripted Hider. Every 10 steps the full simulator state (game core and the
scripted Hider, with its memory and random state) was deep-copied, the world model imagined 15 steps under the
actor from the Seeker's posterior, and the same ego-action sequence was executed in the copy. Of 126 starts, the
imagination predicted a tag (reward > 0.5) in 56% (1.09 imagined tags per start); the simulator produced 0 tags in
all 126. This verifies the model-exploitation diagnosis for that actor (8.1).

**Imagined own positions from the world model are too coarse for a cell bonus.** The pose decoder is 1.8 m off
(median) on posterior states of real held-out rounds and 2.0 m after one imagined step (tracker and pilot model
alike; the decoder is trained mostly on images), and 4.6 / 5.5 / 7.7 m off after 1 / 5 / 15 steps along the
collapsed actor's imagined sequences, where it claimed 4.9 newly visited cells per sequence against 0.4 in the
simulator. Pilot 3 as first launched (decoder positions) had crashed in its first update (GPU memory: two matched
trainers do not fit on the 24 GB GPU); it is kept as `s0_store_ent1e-3_cov_decoderpose_stopped` and not rerun.

**Amendment.** Imagined own positions for the coverage bonus are computed exactly with the game's own movement
rules (`hideseek/camgame/kinematics.py`): yaw, egocentric translation, Seeker speed, axis-separated wall resolution
on the public floor plan, and the public freeze timer, applied to the start pose and the imagined ego actions. The
agent's own motion does not depend on the opponent (no body collisions), so this uses only permitted information
and is exact (test: identical to `CamGameCore.step` on three maps, with walls and a start freeze); a tag inside the
imagined sequence, which would start a new freeze, is not modelled. The bonus therefore cannot be gained from
position errors. Everything else in 9.2 is unchanged. Matched runs are run one at a time from here (memory).

### 9.4 Matched development pilots: results (2026-12-07 ~19:55; `eval/pilot_matched_F/matched_pilot_summary.json`)

Seeker, training seed 0, 15 cycles, 40 development rounds (seeds 30,000-30,039, training maps) against the scripted
Hider. References on the same rounds: scripted Seeker 3.15 tags per round, 60 cells, 12.7 sightings; random Seeker
0.00 tags, 15 cells, 1.1 sightings.

| Pilot | Uniform-grid actor, greedy / sampled tags | Belief actor, greedy / sampled tags | Notes |
|---|---|---|---|
| 1: shared model, no store, entropy 3e-4 | 0.00 / 0.00 | 0.03 / 0.05 | about random coverage (15-17 cells); no tags in the data, no learning signal |
| 2: + scripted store, entropy 1e-3 (combined change) | 0.10 [0.00, 0.23] / 0.13 [0.03, 0.23] | 0.05 / 0.03 | uniform actor: 35 / 24 cells, closes after 65 / 51% of sightings, 22 / 14% of sightings tagged within 10 s |
| 3: pilot 2 + coverage bonus (only change) | 0.25 [0.10, 0.43] / 0.28 [0.13, 0.48] | 0.05 / 0.00 | uniform actor: 25 / 38 cells, closes after 72 / 59%, 48 / 21% tagged within 10 s; no abandoned chases |

- Batch tag content (pilot 2, measured): about 38-41% of the scripted-store sequences contain a tag, 0.2-1.3% of the
  actors' own sequences, so about 20% of world-model and actor sequences carry a tag. The reward head predicts 1.0 at
  the actors' real tags and 0.0 at their near-misses.
- No exploitation in the shared-model pilots: replaying imagined 15-step sequences in copies of the simulator, 0 of
  126 starts imagined a tag for each actor of pilots 2 and 3 (0 real tags in those windows either, so the check shows
  the model no longer invents tags, not that it predicts real ones here).
- Coverage bonus: imagined bonus about 0.001 per step, consistent with the real exploration return of 0.2-0.4 per
  round (exact kinematics); coverage up and pursuit not abandoned.
- Within each pilot the belief actor stayed near random while the uniform-grid actor learned. This is one training seed
  on development rounds and is not evidence about the matched comparison.
- All learned Seekers remain far below the scripted Seeker (about 1/12 of its tag rate at best).

### 9.5 Correctness fix found by the Hider pilot (2026-12-07 ~20:00)

The first Hider pilot crashed at cycle 4: computing the hidden training label, `grid.label_of` rejected the Seeker's
position (-4.95, 4.30) on map G22 because its cell is outside the sampled walkable mask. The game's axis-separated
wall resolution can leave a body centre slightly closer than its radius to a wall corner. Such positions are now
labelled with the nearest walkable cell (test `test_label_of_a_corner_position_falls_back_to_the_nearest_walkable_cell`);
every label in the recorded data is unchanged (none hit this case), and the walkable mask, hence every trained belief
head, is unchanged. The crashed run is kept as `pilot_matched_F/hider/s0_store_ent1e-3_crashed_label` and the pilot is
rerun. The queue's "exit 0" lines for that run's evaluations were wrong (the exit status through the systemd scope is
not reliable); queues now check that each output file exists.

### 9.6 Hider pilot: results (2026-12-07 ~20:55)

Hider, training seed 0, 15 cycles, recipe `camgame recipe_v2 ent_1e3` (no bonus: the Hider guard refuses it),
scripted store of 200 rounds, world model initialised from `tracker_F/hider_s0/ckpt_12000.pt`. 40 development
rounds (seeds 30,000-30,039, training maps) against the scripted Seeker; tags conceded per round (lower is better
for the Hider). References on the same rounds: scripted Hider 3.15, random Hider 10.3.

| Actor | Greedy tags [95% CI] | Sampled tags [95% CI] | Hider cells (greedy / sampled) |
|---|---|---|---|
| Uniform grid | 2.98 [2.53, 3.48] | 6.70 [5.73, 7.63] | 8.2 / 17.9 |
| Belief | 4.08 [3.20, 5.10] | 6.25 [5.48, 7.00] | 7.6 / 18.8 |

- Both Hider actors learned the task: greedy play concedes 60-70% fewer tags than a random Hider, and the uniform-grid
  actor matches the scripted Hider. Sampled play (entropy about 2.75 nats of a possible 3.30) is much worse than greedy,
  so the policy is still broad.
- The Seeker pilots learned too, but weakly (9.4: uniform-grid actor 0.25-0.28 tags per round vs 0 random and 3.15
  scripted; belief actor 0.00-0.05).
- The replay-check column "new cells imagined vs real" in `matched_pilot_summary.json` uses the pose decoder (1.8 m
  error, 9.3) and not the training bonus, which uses exact kinematics; it is not evidence about the bonus.

### 9.7 Launch decision and locked recipe (2026-12-07 ~21:00, before any final run)

Criterion (Kevin, 2026-12-07): launch only with evidence of real task learning. Met for both roles against the
fixed scripted opponents (9.4, 9.6), though the Seeker is weak. Launched without further changes:

- Runs: Seeker and Hider x training seeds 0, 1, 2, 40 cycles each, one run at a time (`runs/camgame/matched_F/`).
- Each run: `train_matched.py`, shared world model initialised from `tracker_F/<role>_s0/ckpt_12000.pt` (common
  tracker initialisation for all seeds: the reported seed variation is conditional on it), scripted store of 200
  `chases/v6` rounds, opponents `scripted_medium`, `DREAMCATCHER_GPU_FRACTION=0.6`.
- Blocks: Seeker `camgame recipe_v2 ent_1e3 cov_bonus` (beta 0.01, K 50, 2 m cells, **constant**: the annealing
  fallback of 9.2 is not triggered, since pilot 3 showed no abandoned chases); Hider `camgame recipe_v2 ent_1e3`.
- Evaluation of each pair: 200 rounds against the scripted opponent on training and held-out maps, greedy and
  sampled; tracking diagnosis of the belief arm's final world model on `v6/heldout` and `v6/heldout_unseen`;
  `analyze_arms.py` at the end (hierarchical bootstrap, verdict per role).
- Expected: about 2 h per run, about 13 h in total.

## 10. Final plan, approved by Kevin 2026-12-07 ~21:05 (recorded before any run under it)

Cutoff: **Wednesday 2026-12-09 22:00 ET** (Kevin). Hardware: one RTX A5000 (24 GB), 31 GB RAM; the A100 is not
assumed.

**Decisions (Kevin):** let the old-recipe matched Seeker seed 0 (`matched_F/seeker/s0`, 9.7) finish and keep its
results; stop the rest of that queue (done 21:11). Approve the HUD-only observer eye, the Hider exposure penalty of
0.002 per visible step and the existing Seeker coverage bonus. Protect, in order: the three-seed matched comparison,
the final evaluation, recovery time. Benchmark the optimized matched trainer and both self-play conditions; if the
measured budget fits, run belief and uniform-grid self-play at equal budgets (every video names the input the actor
used); if tight, a bounded belief-actor self-play demo. The matched fixed-opponent experiment carries the paper's
main claim. Each self-play actor keeps its compatible world model; the exposure head is fit and validated on the
latent it is used with; each role's progress is judged against the same frozen opponents on paired starts; keep the
best development checkpoints; stop extending self-play when the time reserved for the paper experiment begins.

### 10.1 Rewards (`hideseek/camgame/rewards.py`; imagination: `dreamer/camgame_agent.py: train_step`)

| Role | Real reward per step | Bound of the auxiliary part per 90 s round | In imagination |
|---|---|---|---|
| Seeker | +1 per tag (distinct: re-arming rule) + 0.01 per newly entered 2 m cell, at most 50 cells | +0.5 (half a tag) | reward head (tags only) + bonus computed on exact own kinematics, which now freeze after a predicted tag (`tag_events`) |
| Hider | -1 per tag - 0.002 per step on which the Seeker's camera shows the Hider (the simulator's in-view flag of the Seeker at that observation, post-tag escape included) | -0.9 (< one tag) | reward head (tags only) - 0.002 x P(exposed) from the exposure head |

The game score (tags) is unchanged and stays the primary metric. The exposure head (`ExposureHead`, BCE on
`priv_exposed` = the opponent camera's in-view flag, burn-in mask, gradient into the latent like the reward head)
is a training target only: no actor or critic reads it, and `test_hider_exposure_penalty_reaches_imagined_rewards`
checks that its parameters are not actor parameters. All current-game data (v6, v7, pilot and new runs) records both
roles' in-view flags, so `priv_exposed` is added at load time; previous-game data is not used. Annealing: none in
the comparison (pilot 3 showed no farming or abandoned chases; tags are evaluated without bonuses). The exposure
penalty is not annealed (it cannot be farmed and cannot outweigh a tag).

Expected under current policies (development rounds vs scripted medium): the learned greedy Hiders are seen on
23-31% of steps (-0.21 to -0.28 per round; random Hider 44%, -0.39) against -3 to -4 from tags; the learned Seeker
earns about 0.28 per round from coverage and 0.27 from tags (scripted Seeker: 0.5, capped, and 3.15).

### 10.2 Fixes made for this plan (commits `69dc88b`, `3b5b8a7`, `c6746ba`)

- Exact own-motion rollout 10x faster (0.08-0.1 s instead of 1.06 s per actor update; the old Seeker cycle was 360 s
  against 185 s for the Hider) and now freezes the Seeker after a predicted imagined tag. Tests: recorded rounds with
  tags on mixed maps reproduce the Seeker's whole trajectory; vectorised wall resolution equals the game's at random
  positions (this test caught a wrong candidate-wall bound during development).
- Exposure head and penalty; reward components logged real and imagined per cycle, imagined tag reward split by start
  source (store vs own); exposure-head AUC on each cycle's own rounds.
- Resume for the matched and self-play trainers (optimizer states saved).
- Self-play protocol 2 (`scripts/camgame/train_selfplay.py`): per-role rewards, initial world model + actor from one
  matched-pilot checkpoint, fixed scripted store, asymmetric opponent mixture (Seeker meets scripted easy/medium
  Hiders; Hider meets scripted medium/hard/camera-only Seekers; half of drawn opponents are frozen snapshots),
  snapshots every 5 cycles.
- Observer eye (HUD only) in the arena and clips; clips name each learned actor's input and its actions. Engine
  parity after the change: identical pixels, dynamics and 100% in-view agreement on H, G0, G3.

### 10.3 Stage A: world-model continuation (`runs/camgame/tracker_A/<role>_s0`)

From `tracker_F/<role>_s0/ckpt_12000.pt` plus a fresh exposure head, on v6 train (900 rounds) + **v7 train (900 new
scripted rounds, seeds 40900-41799, same controller mix)**, configs `camgame exposure`, fresh optimizer, to at most
24k updates; checkpoints and the trainer's belief evaluation (100 rounds) every 3k on the **development split
v6/heldout only** (`heldout_unseen` is not scored: it is the tracking test split). Each checkpoint is also diagnosed on
50 v6/heldout rounds (`runs/camgame/diagnosis/stageA/`): tracking while visible and after losing sight, log score and
90% region, reward-head tag vs near-miss AUC, exposure-head AUC and Brier, open-loop belief error 1-15 steps ahead.
Motivation measured during the smoke test: the 12k Seeker/Hider models score belief cross-entropy ~5.0 on their 900
training rounds but ~6.0 on new rounds of the same distribution. Selection: the checkpoint with the best development
seen-then-lost log score whose tag-vs-near-miss AUC is within 0.02 of the best; stop early when two consecutive
checkpoints improve that log score by < 2% and the error by < 0.1 m. The selected checkpoint initialises both arms
of every comparison run of that role. One run at a time (each holds ~10 GB of replay in host RAM).

### 10.4 Stage C: matched comparison (the paper's claim)

3 training seeds x 2 roles; shared, updated world model from the Stage A checkpoint; belief and uniform-grid arms
with identical data, rewards, budgets and seeds; opponents scripted medium. Seeker blocks `camgame recipe_v2 ent_1e3
cov_bonus exposure` (exposure head trained, no penalty), Hider `camgame recipe_v2 ent_1e3 hider_exposure`. Cycles per
run from the benchmark (planned 30). Final evaluation on test seeds (60,000+) on training and held-out maps, greedy
and sampled, 200 rounds; tracking of each pair's final world model on `v6/heldout_unseen`.

### 10.5 Stage B: self-play

Initialisation (compatible pairs): Seeker from `pilot_matched_F/seeker/s0_store_ent1e-3_covkin/<arm>/final.pt`, Hider
from `pilot_matched_F/hider/s0_store_ent1e-3/<arm>/final.pt` (`<arm>` = belief or prior, one per condition). Progress
per role every 10 cycles, greedy, on the same 40 development rounds (seeds 30,000-30,039): against the scripted
medium opponent and against the frozen initial opponent (gen1). A role improves if, at two consecutive evaluations,
its tags rise by >= 0.15 per round (Seeker) or tags conceded fall by >= 0.3 (Hider) relative to its gen1, and it also
does better than gen1 against the frozen initial opponent. If only one role improves, the other is frozen at its best
snapshot; if neither improves by ~2 h, the run stops and the attempt is reported.

### 10.6 Amendment: vanilla Dreamer baseline, 2x2 design (Kevin, 2026-12-07 ~23:00, before any vanilla run)

Kevin asked for a vanilla Dreamer comparison and chose the full 2x2 with 3 seeds; self-play shrinks to a bounded
belief-actor demo. Design (same matched-pair code, data, rewards, opponents, seeds and cycles):

| World model | Actor reads the belief | Actor reads a uniform grid |
|---|---|---|
| opponent-supervised (ours: belief head with gradient into the latent; Seeker also an exposure head) | belief actor | uniform-grid actor |
| vanilla (`probe_belief`: belief head trained detached, never shapes the latent; Hider keeps the exposure head because it predicts its reward) | probe-belief actor | **vanilla Dreamer** |

Vanilla world models (`runs/camgame/tracker_V`, then `tracker_VA`): 12k updates on v6 from scratch with `camgame
probe_belief` (the recipe of `tracker_F`), then continuation on v6 + v7 to the update count of the selected Stage A
checkpoint of the same role (equal budget; fresh optimizer at 12k in both). Vanilla pairs: `runs/camgame/matched_V`,
blocks Seeker `camgame recipe_v2 ent_1e3 cov_bonus probe_belief`, Hider `camgame recipe_v2 ent_1e3 hider_exposure
probe_belief`. Comparisons: columns = reading the belief (paired within a world model); rows = opponent supervision
(not paired within a seed: different world models, so less precise); top-left vs bottom-right = our method vs vanilla
Dreamer. Comparison length fixed at 30 cycles per run for both families (pilot timings: ~185-200 s per cycle).
Orchestration scripts: `scripts/camgame/queues/` (copies of the running versions). The old-recipe Seeker's evaluation
(9.7) is postponed until the vanilla world models are done (host memory).

### 10.7 Amendment: process targeting, matched supervision across families, budget audit, learning curves, extension path (Kevin's review, 2026-12-07 ~23:35; before any comparison or vanilla run)

State when applied (23:35): Stage A Seeker finished (24k updates, all checkpoints diagnosed); Stage A Hider started
23:31; old-recipe Seeker seed 0 at cycle 24 of 40; **no vanilla tracker and no comparison run had started**. The three
waiting orchestrators were stopped by exact PID and restarted from the versions below (`scripts/camgame/queues/`).

1. **Early stop targets the exact run.** v1 used `pkill -f "train_tracker.py --role <role>"`, which a vanilla tracker of
   the same role could also match (no harm occurred: the stop never fired and no vanilla tracker existed). v2 signals
   only the python process in the process group recorded in `<logdir>/run.pid` whose command line carries
   `--logdir <logdir>`, never within 60 updates of a checkpoint, marks `<logdir>/stopped_early`, and checks that the last
   checkpoint loads. Dependent queues now verify their inputs (selection file, selected checkpoint, each world-model
   checkpoint) and write `FAILED` (log line and `runs/camgame/tracker_VA/FAILED`) instead of waiting forever; the
   comparison queue retries a failed run once from its last checkpoint and then moves on, logging `NOT-DONE`.
2. **Seeker supervision matched across families.** The ours Seeker world model has had an exposure head (gradient into
   the latent) since 12k updates; the vanilla Seeker would have had none, so the family comparison would have changed two
   sources of opponent-derived supervision. Since nothing vanilla had run, the vanilla continuation (12k -> selected count)
   and the vanilla comparison runs now include the exposure head for the Seeker too (no penalty: the head is trained,
   not used in its reward), exactly as ours. Both families: no exposure head for updates 0-12k, exposure head with gradient
   from 12k on. **The families now differ only in whether the belief head's cross-entropy reaches the latent.** The
   exposure head is opponent-derived supervision present in both families; the paper states the exact configurations:
   ours Seeker `camgame recipe_v2 ent_1e3 cov_bonus exposure`, vanilla Seeker the same `+ probe_belief`; ours Hider
   `camgame recipe_v2 ent_1e3 hider_exposure`, vanilla Hider the same `+ probe_belief`.
3. **Budget audit** (`scripts/camgame/budget_audit.py`, from run metadata). Per actor, per seed, at 30 cycles:
   8 rounds x 450 steps per cycle = **108,000 fresh environment transitions** (cycle 1 included; it only fills the
   replays). Per run (pair): 113 world-model updates per cycle on the shared model and 113 actor + 113 critic updates
   per arm per cycle, from cycle 2: **3,277 world-model updates per run and 3,277 actor and critic updates per arm**.
   Batches of 16 x 64 = 1,024 replayed steps: world model 8 store + 4 per arm sequences, actor 8 own + 8 store. Pooled
   replay ratio 16; own data: 8 for the world model per arm, 16 for each actor. Imagination: horizon 15 from ~897 starts
   per update (burn-in 8 excludes the rest of the 1,024). Pretraining: v6 train 900 rounds (405,000 unique scripted
   transitions) for 12k updates, then v6 + v7 (1,800 rounds, 810,000) to the selected count; the 200-round store is a
   subset of v6. Measured: old-recipe Seeker 360 s per cycle alone (old kinematics), 430 s while sharing the GPU.
4. **Learning curves decide whether 30 cycles suffice.** Each comparison run now keeps `<arm>/c10.pt`, `c20.pt`, `c30.pt`
   (`--keep-every 10`). `curve_eval.sh` evaluates each on the 40 development rounds against the fixed scripted opponent
   (paired starts), greedy, plus sampled at c30, and the shared world model's tracking on 50 v6/heldout rounds; training
   logs give entropy, imagined vs real reward by component and source, and tracking on own rounds every cycle. Each curve
   is classified as improving, stable at useful performance, stalled with little reward-bearing experience, or
   deteriorating/exploiting; a flat curve is not called convergence.
5. **Extension path.** Each run now saves both arms' replays and sampling state at its end, so `--resume --cycles N`
   continues exactly (the update schedule, replay content and RNG state carry over). A common final budget (30, 60 or 90
   cycles for every compared condition and seed) is chosen from the development curves and the measured throughput, and
   recorded as an amendment before any extension and before any final test evaluation is read.
6. **Self-play demo** initialises from the comparison's belief-arm checkpoints (actor with its own shared world model),
   picked by development performance, with the approved role rewards, the scripted store and the fixed-opponent progress
   protocol; clips label the input each actor reads.

### 10.8 Incident: Hider Stage A killed by systemd-oomd (2026-12-07 23:36)

`systemd-oomd` killed the Hider's Stage A run (`dc-trkA-hider.scope`) at 23:36:25 after 100 updates: memory pressure on
the user service exceeded 50% for 20 s. Cause: a CPU smoke test of the 10.7 trainer changes (12 GB cap) ran beside the
tracker (11.5 GB of replay), the old-recipe run and a diagnosis. The kill took the launch wrapper too, so no `exit_code`
was written and the waiting queues would have waited forever. Actions: logs kept (`train_oomkilled_2336.log`,
`metrics_oomkilled_2336.jsonl`); the run was relaunched unchanged at 00:25 from the same 12k checkpoint (nothing of the
killed attempt is reused); a watchdog (`scripts/camgame/queues/watchdog.sh`) now marks any run whose process group is gone
without an `exit_code` as `killed`, so dependants fail or retry instead of hanging; every queue waits for enough available
host memory before starting a job (evaluations and diagnoses 8 GB, comparison runs 9 GB, vanilla trackers 10 GB and
16 GB for the 1,800-round continuation); no smoke tests run beside training any more. Schedule cost: about 50 minutes.

### 10.9 Amendment: Seeker budget 60 cycles, Hider 30 (2026-12-08 08:35, from development curves only)

Rule (set 07:40, before seed 1's cycle-30 evaluation): extend every Seeker run if, in both seeds 0 and 1 of our
family, at least one arm gains >= 0.15 development tags per round from cycle 20 to cycle 30 (40 development rounds,
greedy, scripted Hider). Observed gains: seed 0 belief +0.88 (0.10 / 0.38 / 1.25 at c10/c20/c30), prior +0.08 (0.08 /
0.58 / 0.65); seed 1 belief +0.53 (0.18 / 0.68 / 1.20), prior +0.15 (0.08 / 0.78 / 0.93). Rule met: the Seeker is still
improving at 30 cycles. The Hider is not (seed 0: belief 6.15 / 6.12 / 6.97, prior 4.38 / 4.55 / 5.20 tags conceded),
so it stays at 30 cycles. No test result was read for this decision (the 30-cycle test evaluations exist but are unread).

Decision: **all six Seeker runs (ours and vanilla, seeds 0-2) continue to 60 cycles** after the vanilla comparison queue,
with `--resume` from their 30-cycle state (saved replays, optimizer states and RNG: exact continuation); the 30-cycle
finals are kept as `final_c30.pt`. Each extended run gets the same test evaluation (200 rounds, training and held-out
maps, greedy and sampled) and unseen-map tracking at 60 cycles, plus development curves at c40/c50/c60
(`scripts/camgame/queues/ext_queue.sh`). The paper reports the Seeker at 60 cycles (108,000 more fresh transitions per
actor: 216,000 in all; corrected 2026-12-08, the first version said 120,000) and at 30, and the Hider at 30. Measured cycle time with the GPU to itself: 183-235 s, so the
extension takes about 10 h (Tuesday ~23:30 to Wednesday ~09:30), leaving the self-play demo, final evaluation, clips and
writing before the 22:00 cutoff.

### 10.10 Second workstation (2x RTX A6000): scheduling only, same recipe (Kevin, 2026-12-08 ~09:20)

Kevin made Gavin's workstation available. It changes scheduling, not the experiment: same 2x2, three seeds, rewards,
data, maps, opponents, batch sizes, replay ratios and model sizes; Seekers 60 cycles, Hiders 30; each belief/uniform
pair stays in one process with its shared world model; independent pairs run in parallel across family, role and seed.

* **Authoritative job manifest** `runs/camgame/jobs/manifest.json` (`scripts/camgame/jobs.py`): one entry per family,
  role, seed and target cycle (Seekers: a 30-cycle job, then a 30->60 job that depends only on its own verified
  30-cycle state), with machine, GPU, input world model and sha256, output and evaluation directories, status.
  Completion is verified from files: metrics reach the target cycle; both arms hold a loadable `c<target>.pt` of that
  cycle with one shared world-model hash; 30-cycle Seekers also hold both replays at cycle 30.
* **Runner** `scripts/camgame/run_jobs.py --machine M --gpus ...`: launches only M's jobs, one per GPU with
  `CUDA_VISIBLE_DEVICES` pinned; 30-cycle jobs before 60-cycle ones; retries a failed run once with `--resume`, then
  marks it failed; evaluates each done job (one evaluation at a time, memory-gated) from its `c<target>.pt` into
  directories named by budget: test `runs/camgame/eval/matched_<fam>_c<target>/`, unseen-map tracking
  `runs/camgame/diagnosis/matched_<fam>_c<target>/`, development curves `runs/camgame/eval/curves_<fam>/`. The earlier
  cycle-30 evaluations (made from the 30-cycle `final.pt`) were moved from `eval/matched_G` and `diagnosis/matched_G` to
  the `_c30` directories; they are recognised as complete, not re-run. The old orchestrators (master, comparison queue,
  extension queue, curve evaluators) were stopped by PID at 09:28 with no training interrupted (Hider seed 1 continued).
* **Allocation** (by machine; GPUs dynamic within a machine): A5000 = all ours (G) jobs (Hider s1 running, then Hider s2,
  Seeker s2 to 30, then the three Seeker 30->60 extensions); A6000 = all vanilla (V) jobs (3 Seekers to 30 then 60, 3
  Hiders to 30), two at a time. The vanilla world models (`tracker_VA/seeker_s0/ckpt_15000.pt` sha `331e0fcc...`,
  `tracker_VA/hider_s0/ckpt_21000.pt` sha `89c1af68...`) were verified: they load with the comparison configs with no
  missing head, `belief_grad False`, exposure head present, clean commits.
* **What `--resume` restores** (checked on the two finished 30-cycle Seeker pairs: both arms at cycle 30, the same
  world-model hash in each pair, optimizer states present, both replays at cycle 30 with 240 rounds added and 166
  kept): model, actor and critic weights; the three Adam optimizer states; each arm's replay contents, metadata and
  sampling RNG; the cycle counter (collection seeds are a function of the cycle). **Not restored:** the PyTorch CPU and
  CUDA RNG states (action and latent sampling, imagination), and the fixed scripted store's sampling RNG, which restarts
  from its seed. Mixed precision is off (`precision: 32`), so there is no AMP scaler state. The continuation is
  therefore exact in data and optimiser state but not bitwise; it is the same procedure for every Seeker condition
  (each runs 30 cycles in one process, then resumes to 60), and GPU kernels are not deterministic across machines.
  Nothing is claimed beyond this.
* **Transfer** (`scripts/camgame/transfer/make_bundle.sh`, `setup_remote.sh`): a git bundle of the reviewed commit,
  v6 data, the vanilla world models with their provenance (and the `tracker_V` metadata of their 12k phase), and the
  A6000 part of the manifest, with SHA256SUMS; the setup creates a new separate checkout and its own pixi environment
  from `pixi.lock`, keeps repository-relative paths (absolute paths recorded in provenance differ by the checkout root),
  verifies hashes and loading, and prints the runner command. v7 is not needed (no matched job reads it).

### 10.11 Diagnosis: the Hider does not improve and degrades late (development data and training logs; no recipe change)

Development curves (40 rounds, greedy, tags conceded, scripted Seeker): seed 0 belief 6.15 / 6.12 / 6.97, uniform 4.38 /
4.55 / 5.20; seed 1 belief 3.70 / 4.22 / 6.20, uniform 5.17 / 5.10 / 6.33 at cycles 10 / 20 / 30 (scripted Hider 3.15,
random 10.3). Training logs, both seeds, cycles 2-10 / 11-20 / 21-30:

- Real tags conceded per training round stay at -6.3 to -7.9 throughout (sampled actions): no learning on the training
  rounds either; actor entropy stays at 2.1-2.5 nats of a possible 3.3.
- The reward head predicts only 0.44-0.56 (role-signed; a tag is 1) at the Hider's real tag steps on its own rounds,
  against 0.80-0.89 for the Seeker. Most tags come from a Seeker the Hider cannot see (approach from behind), so the
  Hider's model cannot anticipate them and spreads the tag reward. In imagination the tag reward from own starts is
  about -0.0045 per step against a real -0.016 (a 3.5x underestimate; the Seeker's is about 3x low as well, 0.0005 vs
  0.0016, but its head is sharp at the tags it causes).
- The critic's value drifts from about -0.07 to -0.20 as the model learns that tags happen, without a policy change
  that reduces them. The exposure penalty is calibrated (imagined P(seen) 0.26-0.31, real 0.30-0.39) and small
  (-0.30 to -0.39 per round against about -7 from tags), so it does not explain the trend.

Reading: the Hider's learning signal in imagination is weak and blurred (tags it cannot foresee from its own view), so
the policy stays near-random and drifts; the late degradation coincides with the policy roaming more (cells covered
13-19 at cycle 10, about 25 at cycle 30) and being tagged more. This is reported as a finding (with the paired
comparison at 30 cycles as approved), not treated as convergence, and the Hider reward is not changed during the
comparison. Candidate follow-ups (future work): reward-head training that weights tag steps, a longer imagination
horizon, or exposure shaped on the Seeker's distance.

### 10.12 Decision: iteration 2, the comparison restarted on retrained world models (Kevin, 2026-12-08 ~11:30; recorded before any iteration-2 run)

Kevin asked why the world model is not trained on more and more relevant data, and chose, over a separate tracking
study, to restart the whole 2x2 comparison on retrained world models. Everything run so far is **iteration 1**: kept
on disk unchanged and reported as such (ours: Seeker s0/s1 and Hider s0/s1 at 30 cycles, fully evaluated; Seeker s2
stopped at cycle 29 of 30 at 11:35, superseded; no vanilla pair had started).

What changes (world models only; same for both families):
- **Data** (same maps, same 90 s rounds; the game is unchanged): v6 train, first 600 rounds (contains the 200-round
  scripted store); **v8**, 1,200 new scripted rounds (seeds 41,800-42,999) with a sighting-heavy controller mix
  (Seekers: scripted medium / scripted hard / camera-only, Hiders: scripted medium / camera-only / random, uniform per
  round); and the role's **learned-agent games** saved by iteration 1 (both arms of ours Seeker s0/s1 or Hider s0/s1,
  664 rounds per role: the far, rare sightings the old models handled badly). v7 is left out (host memory: ~14 GB of
  replay per run already).
- **Budget:** every world model continues from its iteration-1 checkpoint (ours `tracker_A` Seeker 15k / Hider 21k;
  vanilla `tracker_VA` Seeker 15k / Hider 21k) for a **fixed +6,000 updates**, the same configs as before (ours
  `camgame exposure`, vanilla `camgame probe_belief exposure`), fresh optimizer. No checkpoint selection (fixed budget
  for every family and role); dev diagnostics on v6/heldout at +3k and +6k are reported, not used to choose.
  Outputs `runs/camgame/tracker_B/<role>_s0` (ours), `runs/camgame/tracker_VB/<role>_s0` (vanilla).

What stays: the 2x2, three seeds, rewards, maps, opponents, batch sizes, replay ratios, model sizes, the scripted
store (v6, first 200 rounds), Seeker 60 cycles (30 + resume to 60) and Hider 30, the evaluation protocol. Iteration-2
runs go to `runs/camgame/matched_G2` and `matched_V2` with their own manifest; evaluations to `_c30`/`_c60` directories
of those names.

Schedule and feasibility: v8 recording (CPU) 11:40-12:00; the four world models one at a time on the A5000 (~1 h each)
until ~16:30; then 12 pair runs (540 cycles at ~200 s), which fit before Wednesday only with the A6000s (~10 h on three
GPUs, ending ~03:00 Wednesday, evaluations to ~05:00). Without the A6000s the iteration-2 Seekers would stop at 30
cycles (decision to be recorded before launch). Note: learned-agent rounds come from iteration-1 ours actors; both
families' world models see the same rounds.

### 10.13 Amendment: iteration 2 compares two conditions, not four (Kevin, 2026-12-08 ~12:05; before any iteration-2 run)

Kevin cut the iteration-2 comparison to **ours vs vanilla Dreamer**: ours = opponent-supervised world model (belief head
with gradient into the latent) with an actor that **reads its predicted belief**; vanilla = world model whose belief
head is a detached probe, with an actor that reads the uniform grid (no belief). The belief-vs-uniform question stays
answered by iteration 1 only. Each run now trains one actor on its own world model (`train_matched.py --arms belief`
or `--arms prior`), with per-actor settings identical to one arm of an iteration-1 pair: 8 rounds per cycle against
the scripted opponent (`--envs 8`), 113 world-model and 113 actor (and critic) updates per cycle
(`--updates-per-cycle 113`), world-model batches half scripted store and half the actor's own rounds (the pair used a
quarter per arm), actor batches half own and half store; Seekers 60 cycles (30, then `--resume` to 60), Hiders 30;
seeds 0-2. Measured on iteration-1 pairs a cycle took ~200 s; a single-actor cycle should take ~115 s, so the 12 runs
need ~17 GPU-hours instead of ~40. Tested on the tiny CPU model (collection, both batch mixes, checkpoints, saved
replay). Analysis: `analyze_2x2.py` contrast `full_method_vs_vanilla_dreamer`, paired by training seed and round seed.

### 10.14 Decision: finish iteration 1, stop iteration 2 (Kevin, 2026-12-08 ~12:50)

Gavin's A6000 workstation is running the vanilla half of iteration 1 (the runbook's 9 jobs: vanilla pairs on the
`tracker_VA` world models, Seekers 30 -> 60, Hiders 30, seeds 0-2; expected done ~17:00). With a full redesign of the
game coming next, iteration 2 (retrained world models on the current game) would be superseded, so Kevin chose to
finish iteration 1 and stop iteration 2. Stopped: the iteration-2 world-model queue and `tracker_B/seeker_s0` at 17,100
updates (files kept; v8 data kept). Iteration 1 on the A5000: ours Seeker seed 2 is rerun from scratch (the stopped run,
kept as `matched_G/seeker/s2_stopped_c29`, had weights saved at cycle 25 and no replays, so a resume would not match
seeds 0 and 1), then Hider seed 2, then the three Seeker 30 -> 60 extensions: ~8 h, done ~21:00. Together with
Gavin's vanilla results: the full 3-seed 2x2 at 30 cycles (Seekers also at 60), analysed with `analyze_2x2.py`. The
iteration-2 code (single-actor runs, `--extra-replays`, v8) stays available for the redesign.
