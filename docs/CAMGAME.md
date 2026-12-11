# DreamCatcher: camera hide-and-seek with a learned opponent belief

This document records the whole camera-game experiment: what was built, how the agents are trained, how they
are tested, what has been measured so far, and every dated decision. It lives on branch `rgb-belief-pilot` of
`Kvnegd/DreamCatcher`. The team repository is not modified. The original vector game (`env-v3`), its code,
tests and freeze guard are untouched; see [`AGENTS.md`](../AGENTS.md).

- Choices that could be ablated: [`CAMGAME_DECISIONS.md`](CAMGAME_DECISIONS.md)
- Report draft: [`CMSC848X_Final_Project/main.tex`](../CMSC848X_Final_Project/main.tex)
- Playable browser version: [`web/arena/index.html`](../web/arena/index.html) (open it in a browser, no server needed)

**Research question.** Does a learned belief about where a hidden opponent is *right now* help an agent tag
it (Seeker) or evade it (Hider), compared with the same agent and world model without that belief?

**Status (2026-12-07, 14:30).**

| Step | State |
|---|---|
| Game, cameras, maps, scripted opponents, browser version | done, tested (current game: 90 s rounds, 5 s freeze, 3.0 / 2.85 m/s, cylinders) |
| Scripted chase recording (v6, current game) | done |
| Belief trackers on the current game (`tracker_F`) | running (restarted 13:40 after an out-of-memory kill; ends about 15:50) |
| Joint self-play of both roles | not started on the current game; the previous-game run `G_s0` was stopped at cycle 94 |
| Matched comparison: belief actor vs uniform-grid actor | development pilots (frozen world model: collapsed; shared updated world model: in progress); final runs after the pilot decision (docs/CAMGAME_AUDIT.md 8-9) |
| Paired evaluation, analysis, clips, web export of trained agents | after the comparison |

---|---|
| Game, cameras, maps, scripted opponents, browser version | done, tested |
| Scripted chase recording (v4, maze maps) | done |
| Belief trackers on the maze maps (world model only) | done, results below |
| Joint self-play of both roles | running (`runs/camgame/selfplay/G_s0`, 360 cycles, ends about 03:15 on 2026-12-08) |
| Matched comparison: belief actor vs uniform-prior actor | planned and pre-registered; starts after self-play |
| Paired evaluation, analysis, clips, web export of trained agents | after the comparison |

---

## 1. Where the code is

| Path | What it does |
|---|---|
| `hideseek/camgame/constants.py` | every game number (speeds, fields of view, timings, seeds) |
| `hideseek/camgame/core.py` | the game: movement, collisions, tags, freeze, rewards, observations, hidden labels |
| `hideseek/camgame/camera.py` | the first-person RGB renderer (NumPy ray casting; the opponent is a shaded cylinder) |
| `hideseek/camgame/layouts.py`, `mapgen.py`, `maps.py` | hand-made maps, the maze generator, the map pools (`configs/camgame_maps.json`) |
| `hideseek/camgame/gridbots.py`, `bots.py`, `detect.py` | scripted opponents; the camera-only colour detector |
| `hideseek/camgame/grid.py` | the 48 x 48 belief grid (0.5 m cells) and per-map walkable masks |
| `hideseek/camgame/vecenv.py`, `rollout.py`, `replay.py` | parallel game workers, single rounds, round-based replay |
| `hideseek/camgame/belief_eval.py`, `metrics.py` | belief scoring and game metrics |
| `dreamer/camgame_agent.py` | the agent: DreamerV3 world model + belief head + actor that reads a grid |
| `dreamer/camgame_provenance.py` | resolves each checkpoint's role, actor input (belief / prior) and config before it is built |
| `hideseek/camgame/arm_analysis.py` | paired belief-minus-prior analysis (pairing, coverage, bootstrap, verdicts) |
| `dreamer/camgame_selfplay.py` | joint collection, opponent pool, per-matchup summaries |
| `configs/camgame.yaml` | model and training settings (merged on top of the NM512 DreamerV3 defaults) |
| `scripts/camgame/` | every runnable step (calibration, recording, training, evaluation, figures, clips) |
| `web/arena/` | browser game, its data builder and the Python/JavaScript parity test |
| `tests/test_camgame_*.py` | 33 test functions (46 test cases) for the game, maps, agent and self-play |

---

## 2. The game

One Seeker (red) and one Hider (blue) play a timed tag game on a floor plan. Each sees only its own camera.

| Rule | Value |
|---|---|
| Time step / round length | 0.2 s / 450 steps (90 s); no prep phase, no early end |
| Bodies | cylinders of radius 0.35 m, 1.5 m tall, red (Seeker) and blue (Hider), shaded by surface angle; they collide with walls, not with each other |
| Speeds | Seeker 3.0 m/s, Hider 2.85 m/s (Seeker 5% faster); 0.6 m and 0.57 m per step |
| Actions | 27 = 9 egocentric moves (stay, 8 directions at full speed) x 3 turns (left 45 deg, none, right 45 deg). Headings stay on a 45 deg grid; turning works while standing |
| Cameras | 64 x 64 RGB, level, eye height 1.2 m; horizontal field of view 90 deg (Seeker) and 135 deg (Hider), vertical 90 deg. Walls are exact; rendered at 2x and averaged down |
| Tag | fresh contact while the game is armed: the closest approach of the two centres during the step (straight motion within the step) is within 0.8 m. Seeker +1, Hider -1 |
| After a tag | Seeker cannot move for 25 steps (5 s) but may turn; Hider runs at 4.42 m/s (1.55 x its speed) for 7 steps (1.4 s); the game re-arms once the freeze is over and the bodies are apart. Score and clock carry on |
| Policy inputs | own camera image; the map's floor plan (64 x 64, one channel); own pose (x/12, y/12, sin, cos of heading); clock (time left, Seeker freeze left). The previous action enters through the world model |
| Hidden labels (training targets and scoring only) | opponent position and belief-grid cell; `in_view` (any opponent pixel in the own image); line of sight (9 rays to the opponent's silhouette, ignoring field of view); distance; freeze; boost |

These values come from the speed calibration of 2026-12-07 (section 6, Stage 0). Until about 10:15 that day the game
was slower (Seeker 1.15 m/s, Hider 1.0 m/s, 6 s freeze, 120 s rounds) and drew the opponent as a pixel-art
walking figure; Kevin found that version too slow, the chase too easy once the Hider was seen, and the figures
unattractive (decision log).

The renderer is a NumPy ray caster rather than MuJoCo: MuJoCo's GPU rendering is broken on this machine by an
NVIDIA driver/library mismatch, and its software fallback ran at 26 frames/s with wrong output (decision log).

## 3. Maps

- **`H`, hallway map (hand-made, 20 x 20 m):** a 2.5 m ring corridor, a central cross of corridors, four rooms
  with two doors each and two free-standing blocks.
- **`G<seed>`, generated mazes (`mapgen.py`):** a 10 x 10 grid of 2.4 m cells inside a 24 x 24 m canvas.
  - Irregular outlines (L, T, U, plus, notched), so the map is rarely a square with one long outer loop.
  - Two to four rooms, each with at least two doors.
  - Corridors from a random spanning tree, then "braided": most dead ends are opened, so there are loops a
    Hider can circle; openings that would make an open plaza are skipped.
  - Five door styles: archway (2.4 m), wide (1.6 m), narrow (1.4 m), offset (1.4 m at one end) and split
    (1.4 m passage plus a 0.7 m slit you can see through but not pass).
  - Cover blocks inside the larger rooms.
  - Each map is deterministic in its seed and checked for connectivity and for a body fitting every door.
- **Pools (`configs/camgame_maps.json`, written by `scripts/camgame/make_maps.py`):**
  - `train`: `H` + 48 mazes (`G0`-`G47`); every training stage samples a map per round from this pool.
  - `heldout`: 12 mazes (`G1000`-`G1011`) that no agent ever trains on; used to test generalisation.
  - `web`: 8 showcase maps (the browser game itself offers the whole `train` pool since 2026-12-07).
- One shared 48 x 48 belief grid (0.5 m cells, 24 m) covers every map; on each map, cells inside walls or
  outside the outline are masked out.

Figure: `CMSC848X_Final_Project/figures/fig_maps.pdf` (`scripts/camgame/paper_figures.py maps`).

## 4. Scripted opponents

`gridbots.py` (the same rules run in the browser game). Bots get only what their own camera shows (the in-view
label and the opponent's position while it is in view), their own pose and the public clock.

- **Seeker bot:** remembers which 0.5 m cells it has seen. Opponent visible: chase and face it. Lost: go to the
  last sighting and look around; otherwise search cells not seen for a long time. While frozen: face the last
  sighting or scan.
- **Hider bot:** after seeing the Seeker in the last 2 s, or while the Seeker is frozen: flee to a reachable cell
  far from the Seeker and preferably out of its sight. Otherwise: walk to a well-covered cell and scan.
- **Levels:** `easy` / `medium` / `hard` set the random-action rate (0.15 / 0.07 / 0.02) and how often a move
  becomes a stop (10% / 3% / 0%).
- **`lastseen_cam`:** a reference Seeker that finds the opponent by colour in its own image (`detect.py`; range
  error about 4-5% median) and goes to the last place it saw it. A camera-only version of "chase the last sighting".

Medium vs medium on the training pool: 3.2 tags per 90 s round in the current game (`dev_chase/chase_study.json`,
5% gap, 5 s freeze); about 3 per 120 s round in the previous game.

## 5. The agent

Each role has its own agent (`dreamer/camgame_agent.py`), built on the NM512 PyTorch DreamerV3
(`dreamer/nm512`, used unmodified through subclassing). Diagram: `CMSC848X_Final_Project/figures/fig_architecture.pdf`.

1. **Encoder.** A CNN (4 conv layers, 4x4 kernels, stride 2, 32 to 256 channels) reads the camera image and
   floor plan stacked as 4 channels; an MLP (2 x 256) reads pose and clock. Only these public keys are allowed
   in (`test_encoder_reads_only_public_keys`).
2. **World model (RSSM).** A GRU memory `h_t` (512) and a categorical latent `z_t` (32 variables x 32 classes);
   the model state is `s_t = [h_t, z_t]`. Trained as in DreamerV3: reconstruct the image, pose and clock,
   predict reward and continuation, KL balancing (dynamics 0.5, representation 0.1, free nats 1.0).
3. **Belief head.** An MLP from `s_t` to 2,304 logits, one per cell of the 48 x 48 grid; cells that are not
   walkable on the current map get -1e9, so all probability sits on reachable floor. Trained with cross-entropy
   against the opponent's true cell read from replay (weight 1.0). The loss also shapes the latent.
   The first 8 steps after a chunk starts mid-round are not scored (the memory is still empty).
4. **Actor.** A 2-layer MLP over `[s_t, g_t]`, where `g_t` is a 256-dim encoding of a 48 x 48 grid by a small
   CNN (2 conv layers + linear). Two variants differ only in that grid:
   - `belief` arm: the predicted belief;
   - `prior` arm (matched control): a uniform distribution over the map's walkable cells. Same shape, same
     network, same parameter count, no information about the opponent.
5. **Critic.** Reads `s_t` only. Actor and critic train in imagination (15 steps); no gradient flows from them
   into the world model or the belief head.

**Hidden information never reaches anything that acts.** The opponent's true cell is a training target only.
Tests feed real, NaN, shuffled or deleted hidden labels at inference and check that beliefs and actions are
identical (`test_hidden_labels_do_not_change_beliefs_or_actions`). Bots and frozen opponents see only their own
camera.

Settings: `configs/camgame.yaml` (`camgame` block; `arm_belief` / `arm_prior` for the comparison; `probe_belief`
is the ablation with the belief as a detached probe). About 16.4M world-model, 1.1M actor and 1.2M critic parameters.

---

## 6. Training regime

The stages run in order. Each stage's output is the next stage's input, and each run writes `run_meta.json` with
its command line, commit, config, GPU and start time.

### Stage 0: calibrate the game with scripted bots (CPU)

Scripted medium vs medium on development seeds (30,000+, never used for training or evaluation) sets the game's
numbers before any learning. The current values come from `scripts/camgame/speed_calibration.py`
(`runs/camgame/dev_speed/calibration.json`, commit `f352976`, 200 rounds per variant on the training pool). Its
selection rules were written into the script before it ran:

- **Speeds:** Kevin chose about 3 m/s with the Seeker 5-10% faster. Rule: take the 5% gap (most chance for the
  Hider to break sight) if it still gives <= 10% tag-free rounds at some round length <= 120 s and >= 3 tags per
  round; otherwise 9%. The 5% gap passed, so **Seeker 3.0 m/s, Hider 2.85 m/s**.
- **Freeze (minimum):** the shortest freeze after which the Hider can reach cover (a cell out of the frozen
  Seeker's line of sight) after >= 97% of tags. At 2.85 m/s, cover was reachable within 1.23 / 1.65 / 2.05 s for
  50 / 90 / 97% of tags, so 11 steps (2.2 s). (The same rule gave 6 s at walking speed.) This is only a fairness
  floor; the freeze actually used is 5 s (below).
- **Round length:** the shortest of 60 / 90 / 120 s with <= 10% tag-free rounds: 14.5% at 60 s, 3% at 90 s, so
  **90 s**, with 4.3 tags per round.
- **Boost:** the env-v3 ratio kept, 1.55 x the Hider speed (4.42 m/s) for 7 steps.

Same seeds and bots, old speeds vs new (5% gap); the 9% and 15% gaps were measured for reference:

| | Walking (1.15 / 1.0 m/s) | 3.0 / 2.85 (chosen) | 3.0 / 2.75 | 3.0 / 2.6 |
|---|---|---|---|---|
| Median time to the Seeker's first sighting | 38.7 s | 26.0 s | 26.2 s | 26.8 s |
| Rounds where the Seeker never sees the Hider (120 s) | 9% | 0.5% | 0.5% | 0.5% |
| Share of time the Hider is in view after the first sighting | 74% | 48% | 52% | 51% |
| Losses of sight longer than 2 s, per round | 2.6 | 3.9 | 3.5 | 3.7 |
| Tags per 90 s round | 2.0 | 4.3 | 4.5 | 4.8 |

**Freeze length, second study** (`scripts/camgame/chase_study.py`, `runs/camgame/dev_chase/chase_study.json`,
commit `bdfe87b`). Kevin asked why not 5 s. Same bots and seeds, 90 s rounds, 200 rounds per variant:

| Variant | Tags per round | Median continuous chase before a tag | Releases with the Hider out of sight | Tags whose pursuit included a loss of sight > 1 s | Median time to re-find after release |
|---|---|---|---|---|---|
| 5% gap, 2.2 s freeze | 4.3 | 1.8 s | 53% | 67% | 1.0 s |
| **5% gap, 5 s freeze (chosen)** | **3.2** | **1.8 s** | **82%** | **82%** | **1.8 s** |
| 9% gap, 2.2 s / 5 s | 4.5 / 3.5 | 1.8 s / 1.8 s | 52% / 81% | 64% / 82% | 1.0 s / 1.8 s |
| 15% gap, 2.2 s / 5 s | 4.8 / 3.6 | 2.0 s / 2.0 s | 55% / 79% | 62% / 78% | 1.0 s / 1.8 s |

The 5 s freeze puts more tags behind a search for a hidden Hider, the situation the belief is for, at the cost of
27% fewer tags; tag-free rounds stay at 3%. The speed gap barely changes chase length for the bots (chases over
10 s are 1-2% of tags at every gap), so it stays at 5%. **Current game: 5 s freeze, 5% gap, 90 s rounds.**

Earlier calibrations at walking speed (`dev_rounds.py`, `cover_reach.py`, `runs/camgame/dev*/`) set the
previous game's 6 s freeze and 120 s rounds; they are kept in the decision log.

### Stage 1: record scripted chases (CPU, `record_chases.py`)

Chase data v6 (`runs/camgame/chases/v6`, commit `7174ca1`), every round 90 s with the 5 s freeze, on a map drawn
from the pool. (v5, recorded with the 2.2 s freeze, is kept as `chases/v5_freeze2.2s`.)

| Split | Seeds | Rounds | Maps | Bots | Use |
|---|---|---|---|---|---|
| `train` | 40,000-40,899 | 900 | training pool | each role's level drawn per round (easy / medium / hard = 25 / 50 / 25%) | tracker training; first 200 rounds also seed the self-play replays |
| `heldout` | 50,000-50,099 | 100 | training pool (new rounds) | medium vs medium | belief scoring on seen maps |
| `heldout_unseen` | 55,000-55,099 | 100 | the 12 held-out maps | medium vs medium | belief scoring on unseen maps |

900 rounds of 90 s give about the same number of steps (405k) as the previous game's 700 rounds of 120 s.
Each round stores both cameras, public poses, clock, actions, rewards and the hidden labels. (v4, the previous
game, is kept in `runs/camgame/chases/v4`.)

### Stage 2: belief trackers (GPU, `train_tracker.py`)

World-model-only training (no actor) for each role on the `train` split: 12,000 updates, batch 16 sequences x
64 steps, seed 0. The belief is scored on both held-out splits every 3,000 updates.
Runs: `runs/camgame/tracker_F/{seeker,hider}_s0` on chases v6, about 2 h each, side by side. (Stopped at about
6,500 updates when the freeze changed: `tracker_F_freeze2.2s_stopped`. Previous game: `runs/camgame/tracker_G`.)

### Stage 3: joint self-play (GPU, `train_selfplay.py`)

Both roles learn at the same time, each from its own camera, starting from the Stage 2 checkpoints.
One *cycle*:
1. Draw each of 16 parallel rounds' matchup: half are current Seeker vs current Hider; the rest put one current
   learner against an opponent from the other role's pool (50% its latest frozen snapshot, 30% an older one,
   20% the medium scripted bot; scripted only until the first snapshot exists).
2. Play all 16 rounds (90 s each in the current game; 120 s in the previous one) on maps drawn from the training pool. Every policy acts from the same pre-step
   state using only its own observation; policy versions are fixed for the whole batch.
3. Store both perspectives of every round in two per-role replays (150,000 steps each, uint8 images).
4. Update the Seeker, then the Hider: 16 x 451 x 16 / (16 x 64) = 113 updates each in the current game (150 with
   120 s rounds; replay ratio 16 = replayed frames per collected frame),
   batch 16 x 64. Each update trains the world model, belief head, actor and critic. The actor reads the belief.
5. Every 20 cycles, freeze a snapshot of both roles into the pool (`gens/gen{k}_{role}.pt`); every 5 cycles,
   save the latest weights.

Current game: not started (benchmark, then a decision on its length; docs/CAMGAME_AUDIT.md). Previous game:
`runs/camgame/selfplay/G_s0`, seed 0, stopped at cycle 94 of 360, both replays first filled with 200 recorded
scripted rounds. The `dirty` flag in its `run_meta.json` is true because a paper figure PDF was being
regenerated when the run started; the code was at `febfb69` unchanged.

### Stage 4: matched comparison, belief vs uniform grid (GPU, `train_matched.py`)

Current protocol (amendments of 2026-12-07, `docs/CAMGAME_AUDIT.md` sections 8-9; the frozen-world-model design
was abandoned after its pilot showed model exploitation, verified in the simulator):
- per (role, training seed), one world model initialised from the role's tracker and **updated during training**,
  shared by a belief actor and a uniform-grid actor that start from identical weights and differ only in the grid
  they read;
- each cycle, 16 rounds against the fixed scripted opponent (8 per actor, same seeds); world-model batches half from
  a fixed store of 200 scripted rounds and a quarter from each actor's rounds; actor batches half own rounds, half the
  store; 113 world-model and 113 actor-critic updates per actor per cycle; `recipe_v2`, entropy 1e-3; the Seeker
  coverage bonus is under development comparison (audit 9.2-9.3);
- every checkpoint records its arm, role, training seed and the shared world model's digest; evaluation builds it
  from that record; the same final world model is used for the pair's tracking and gameplay evaluations;
- matched runs go one at a time on the 24 GB GPU (two do not fit).

`train_arms.py` (frozen world model) remains for reference and reproduces the development pilot of audit section 8.

---

## 7. Testing and evaluation

### 7.1 Automated tests (`pixi run pytest -q tests/test_camgame_*.py`; 46 passed on 2026-12-07)

| Area | What is checked |
|---|---|
| Game rules | reproducible resets and spawn rules; walls block movement; turning and egocentric moves; a sustained contact scores once; tag reward and freeze; no score during the pause; re-contact after release scores; the Hider boost; timeout during a pause |
| Cameras | left/right/centre orientation; the Hider's wider view; walls occlude, and line of sight separates "behind cover" from "looking away"; **a hidden opponent never reaches any pixel**; colour detection agrees with the geometry |
| Maps | generated maps are deterministic and connected; every free cell is reachable; a body fits through every door; bots play the hallway map |
| Agent and leakage | the encoder reads only public keys; hidden labels (real, NaN, shuffled, deleted) do not change beliefs or actions; the prior arm reads a constant uniform grid and the belief arm reads the head; the belief head is not an actor parameter; actor-only updates leave the world model and belief unchanged; world-model updates train the belief; both arms start from identical weights |
| Self-play | both roles act on the same pre-step state; scripted opponents run inside the workers; one cycle stores both perspectives and updates both learners |

### 7.2 Browser engine parity (`pixi run python web/arena/parity_test.py`)

The browser game is a JavaScript port of the Python engine. The test plays identical action sequences in both
on `H`, `G0` and `G3` and compares every frame: 0 differing pixels, in-view labels 100% equal, positions within
2e-16 (2026-12-07).

### 7.3 Belief scoring (`hideseek/camgame/belief_eval.py`)

The belief is scored on fixed recorded rounds that no model trains on (the `heldout` and `heldout_unseen`
splits), filtering each round with the role's own observations and actions only.
- **Metrics per step:** probability on the opponent's true cell (`p_true`); distance from the belief's
  expected position to the true position (`err_mean_m`); distance from the most likely cell (`err_map_m`).
- **Grouped by time since the opponent was last in the role's own image:** visible; 1-5, 6-15, 16-30, 31-60,
  61+ steps since sighting; never seen yet this round. "Seen then lost" pools all steps after a sighting.
- **Baselines on the same steps:** `uniform` (map prior) and `last_seen`, a Gaussian centred on the opponent's
  *true* position at the last sighting, widening at the opponent's top speed. `last_seen` is optimistic: a
  camera-only agent never knows the exact last position.
- **Uncertainty:** 95% intervals by bootstrapping whole rounds.

### 7.4 Game evaluation (`scripts/camgame/evaluate.py`)

- **Paired starts:** every matchup plays the same rounds (evaluation seeds 60,000+, identical spawns and maps),
  so two agents of one role can be compared round by round against the same opponent.
- **Map sets:** the training pool (primary) and the 12 held-out maps (generalisation).
- **Actions:** greedy for learned agents (`agent:<ckpt>`; `agent_sample:<ckpt>` samples).
- **Metrics per round:** distinct tags; the Hider's tag-free intervals (the last one censored at round end); the
  Seeker's losses of sight and whether each ends in reacquisition, a tag or the round's end; escape statistics
  after each tag. Means with round-bootstrap 95% intervals.
- **Opponents and references:** the other role's final self-play snapshot, the medium scripted bot,
  `lastseen_cam` and `random`.

### 7.5 Pre-registered analysis of the matched comparison (`scripts/camgame/analyze_arms.py`, paired since 2026-12-07)

Fixed on 2026-12-06, before any arm was trained (full text in section 10): per role and opponent, the belief-minus-prior
difference in mean tags per round (Seekers: tags made; Hiders: tags conceded), averaged over seeds, with a
hierarchical bootstrap (resample seeds, then rounds). We claim "reading the belief helps" only where the
interval excludes zero in the favourable direction; every cell is reported whatever its sign.

### 7.6 Qualitative checks

- `make_clip.py`: video with both policy cameras, an observer-only map and each role's belief.
- `paper_figures.py filmstrip`: camera frames with the belief over the map.
- `play_round.py`: records one round with any two controllers on any map (`--map`).

---

## 8. Results so far

All numbers come from the JSON files named; nothing is quoted from logs or memory. Results for the current
(fast) game will be added as its runs finish (tracker_F, then self-play, then the comparison). The results below
are from the **previous game** (walking speed, pixel-art figures, 6 s freeze, 120 s rounds) and are kept as
secondary results; the calibration of the current game is in section 6, Stage 0.

### 8.1 Previous game: belief trackers (Stage 2), after 12,000 updates

Error in metres from the belief's expected position to the opponent's true position, over steps after a sighting
was lost ("seen then lost"), 100 held-out rounds per row
(`runs/camgame/tracker_G/{role}_s0/eval/belief_u12000.json` and `belief_unseen_u12000.json`):

| Role | Maps | Belief | Last seen (optimistic) | Uniform |
|---|---|---|---|---|
| Seeker | training maps, new rounds | 3.84 | 2.64 | 8.88 |
| Seeker | 12 unseen maps | 4.45 | 3.07 | 8.81 |
| Hider | training maps, new rounds | 3.69 | 3.60 | 8.48 |
| Hider | 12 unseen maps | 4.21 | 3.93 | 8.40 |

- The belief is far better than the map prior and still improving at every checkpoint (Seeker, seen maps:
  4.95, 4.06, 4.00, 3.84 m at 3k, 6k, 9k, 12k updates); while the opponent is visible the error is 1.58 m
  (Seeker) and 1.22 m (Hider).
- On the maze maps it does **not yet** beat the optimistic last-seen baseline (it ties for the Hider).
- On simpler maps it did, with the earlier game version (0.5 m bodies):

| Map | Role | Belief | Last seen | Uniform | File |
|---|---|---|---|---|---|
| Pillars (15 m) | Seeker | 2.04 | 2.34 | 5.09 | `runs/camgame/tracker/seeker_s0/eval/belief_u12000.json` |
| Pillars (15 m) | Hider | 2.09 | 2.45 | 4.44 | `runs/camgame/tracker/hider_s0/eval/belief_u12000.json` |
| Hallway `H` (20 m) | Seeker | 1.47 | 1.68 | 7.77 | `runs/camgame/tracker_H/seeker_s0/eval/belief_u12000.json` |
| Hallway `H` (20 m) | Hider | 2.34 | 3.11 | 7.61 | `runs/camgame/tracker_H/hider_s0/eval/belief_u12000.json` |

### 8.2 Previous game: self-play (Stage 3), stopped at cycle 94 of 360

Mean tags per 120 s round by matchup, averaged over 10-cycle windows (`runs/camgame/selfplay/G_s0/metrics.jsonl`).
For reference, medium scripted bots against each other make about 3 tags per round.

| Cycles | Learned vs learned | Learned Seeker vs scripted Hider | Scripted Seeker vs learned Hider |
|---|---|---|---|
| 1-10 | 0.05 | 0.00 | 6.89 |
| 21-30 | 0.96 | 0.00 | 5.57 |
| 41-50 | 1.27 | 0.11 | 5.54 |
| 61-70 | 1.50 | 0.00 | 2.60 |
| 71-77 | 1.85 | 0.00 | 4.33 |

The scripted matchups are only 4-13 rounds per window, so they are noisy. Tags between the learners are rising,
but at cycle 77 of 360 both learned roles are still weaker than the scripted bots: the learned Seeker almost
never tags the scripted Hider, and the learned Hider concedes more tags than a scripted Hider would. The
Seeker's actor entropy is low (0.2-0.9 nats out of a maximum of 3.3), and the belief's training cross-entropy
has risen since the trackers (3.7 to 4.5 for the Seeker) as the data shifted from scripted chases to self-play.
The run was stopped at cycle 94 (2026-12-07 11:07) when the game changed (decision log); its four snapshot
generations stay in `runs/camgame/selfplay/G_s0/gens`.

---

## 9. Reproducibility

- **One command per run, detached:** `scripts/camgame/launch.sh <logdir> <command>` starts a run that survives
  the terminal and refuses to start if tracked files are modified, so every run maps to a commit. It writes
  `train.log`, `run.pid` and `exit_code`.
- **Provenance:** every run writes `run_meta.json` (command line, commit, dirty flag, full config, game settings,
  GPU, start time); recordings write manifests with seeds, maps and controllers; evaluation and figure JSONs
  record their inputs (`*.sources.json` next to each paper figure).
- **Seeds:** development 30,000+; tracker training 40,000+; held-out recordings 50,000+ (seen maps) and 55,000+
  (unseen maps); evaluation 60,000+; self-play rounds 10,000,000 x (seed + 1) + 1,000 x cycle + env; arm rounds
  20,000,000 + 1,000,000 x seed + 1,000 x cycle + env.
- **Not in git** (too large; `.gitignore`): `runs/` (recordings, checkpoints, logs, evaluations). Everything in
  it is regenerated by the commands below.
- **Environment:** `pixi install` from the committed `pixi.lock` (Python 3.10, torch 2.4.1 + CUDA 12.1). Developed
  on one RTX A5000 (24 GB) with 31 GB RAM.

### Measured compute (RTX A5000)

| Job | Measured |
|---|---|
| Tracker (one role) | about 1.9 updates/s per learner; 12,000 updates in about 2 h; two run side by side |
| Self-play cycle (16 rounds x 120 s, 150 updates per role) | about 222 s (40 s playing, 180 s updating); GPU peak 10.9 GiB; host RAM 6.5 GB; 360 cycles about 22 h (`runs/camgame/benchmark_G/selfplay_r16/benchmark.json`) |
| Arm cycle (16 rounds, 150 actor updates) | about 100 s (40 s playing, 65 s updating); GPU peak 10.4 GiB (`runs/camgame/benchmark_G/arms_r16/metrics.jsonl`) |
| Recording 100 rounds (CPU) | about 2 min |

DreamerV3 updates here are limited by per-step overhead, not model size: a half-width model is not faster per
update. Do not stack large CPU jobs on top of two GPU learners: loading 800 recorded rounds at once in two
processes exhausted the 31 GB RAM once; loaders now stream rounds (`9bb6c33`).

### Commands (current pipeline: 90 s rounds, 5 s freeze, 3.0 / 2.85 m/s)

Long runs go through `launch.sh` (refuses a modified tree) inside their own systemd scope, so a memory kill
aimed at the editor cannot take them down (this happened on 2026-12-07 at 13:34). Run large CPU jobs one at a
time beside two GPU learners (31 GB RAM).

```bash
pixi install && pixi run pytest -q tests/test_camgame_*.py
pixi run python web/arena/parity_test.py                       # browser engine == Python engine
RUN="systemd-run --user --scope --collect --unit"              # e.g. $RUN=dc-tracker-seeker -- scripts/camgame/launch.sh ...

# Stage 0: calibration with scripted bots (CPU)
pixi run python scripts/camgame/make_maps.py                   # map pools -> configs/camgame_maps.json
pixi run python scripts/camgame/speed_calibration.py --rounds 200 --out runs/camgame/dev_speed/calibration.json
pixi run python scripts/camgame/chase_study.py --rounds 200 --out runs/camgame/dev_chase/chase_study.json

# Stage 1: scripted chases (CPU, ~15 min)
for s in heldout heldout_unseen train; do n=100; [ $s = train ] && n=900
  pixi run python scripts/camgame/record_chases.py --split $s --rounds $n --out runs/camgame/chases/v6; done

# Stage 2: belief trackers (GPU, ~2 h each; start the second once the first is training)
for r in seeker hider; do $RUN=dc-tracker-F-$r -- scripts/camgame/launch.sh runs/camgame/tracker_F/${r}_s0 python scripts/camgame/train_tracker.py \
  --role $r --data runs/camgame/chases/v6 --updates 12000 --eval-every 3000 --logdir runs/camgame/tracker_F/${r}_s0 --seed 0; done

# Stage 3: self-play (benchmark first with --benchmark-cycles 2; length from the measured cycle time)
$RUN=dc-selfplay-F -- scripts/camgame/launch.sh runs/camgame/selfplay/F_s0 python scripts/camgame/train_selfplay.py \
  --logdir runs/camgame/selfplay/F_s0 --seed 0 --cycles <from benchmark> --replay-ratio 16 --snapshot-every 20 --save-every 5 --maps train \
  --init-seeker runs/camgame/tracker_F/seeker_s0/ckpt_12000.pt --init-hider runs/camgame/tracker_F/hider_s0/ckpt_12000.pt \
  --preload runs/camgame/chases/v6 --preload-rounds 200

# Stage 4: matched pairs (role x training seed 0 1 2), one at a time; a shared, updated world model per pair
DREAMCATCHER_GPU_FRACTION=0.6 $RUN=dc-matched-seeker-s0 -- scripts/camgame/launch.sh runs/camgame/matched_F/seeker/s0 \
  python scripts/camgame/train_matched.py --role seeker --seed 0 --cycles <locked> --wm runs/camgame/tracker_F/seeker_s0/ckpt_12000.pt \
  --opponents scripted_medium --configs camgame recipe_v2 ent_1e3 [cov_bonus] --preload runs/camgame/chases/v6 --preload-rounds 200 \
  --logdir runs/camgame/matched_F/seeker/s0
OPP=scripted_medium
# Evaluation: each actor checkpoint vs the fixed opponent, on the training pool (primary) and held-out maps.
# Role, arm and config come from each checkpoint's provenance; --maps is required.
for m in train heldout; do for opp in $OPP; do
  pixi run python scripts/camgame/evaluate.py --seeker agent:runs/camgame/matched_F/seeker/s0/belief/final.pt --hider $opp \
    --rounds 200 --maps $m --out runs/camgame/eval/matched_F/seeker_belief_s0__${opp}__$m.json; done; done
pixi run python scripts/camgame/analyze_arms.py --dir runs/camgame/eval/matched_F   # coverage + paired results

# Diagnostics on fixed recorded rounds (no training)
pixi run python scripts/camgame/diagnose_world_model.py --ckpt runs/camgame/tracker_F/seeker_s0/ckpt_12000.pt \
  --data runs/camgame/chases/v6/heldout --opp-speed 2.85 --camera-baseline --out runs/camgame/diagnosis/current/tracker_F_seeker__v6_heldout.json
pixi run python scripts/camgame/diagnose_pursuit.py --rounds-file <rounds from diag_collect_rounds.py> --out <json>
```

---

## 10. History

### Earlier stages, kept as secondary results

The game moved through three floor plans, each by a dated decision below: pillars (15 m, 0.5 m bodies,
60 s rounds, 4 s freeze), then the hallway map `H` (20 m, 90 s, 6 s freeze plus the Hider boost), then the maze
pool (0.35 m bodies, sprites, floor plan as input, 120 s). Their data and trackers stay in `runs/camgame/chases/v2`,
`v3`, `tracker/` and `tracker_H/` and are reported in section 8.1.

### Decisions and amendments (dated)

| Date (local) | Decision | By / evidence |
|---|---|---|
| 2026-12-06 | Pillars floor plan (preset D) | Kevin |
| 2026-12-06 | Demo/feature cutoff Wednesday 2026-12-09 18:00; report + code due Thursday 2026-12-10 | Kevin |
| 2026-12-06 | Renderer: NumPy ray caster instead of MuJoCo. MuJoCo 3.3.7 EGL failed (NVIDIA kernel module 580.178 vs userspace 580.196, reboot pending; Mesa fallback 26-38 frames/s, wrong output); OSMesa absent from conda-forge Mesa 26. The renderer is isolated in `camera.py`. | measured, this session |
| 2026-12-06 | Round length 60 s kept after the tag-count measurement (`runs/camgame/dev/dev_rounds.json`) | measured before tuning |
| 2026-12-06 ~22:50 | Freeze 4 s (20 steps), Seeker may turn while frozen. Pilot was 3 s. Evidence: cover reachable within 3/4/5 s after 50/94/99% of tags (`runs/camgame/dev/cover_reach.json`); yaw-while-frozen made no scripted difference. Chase data and trackers recorded with 3 s were discarded (kept as `*_freeze3s_stopped`) and re-recorded. | Kevin, from the dev-seed evidence |
| 2026-12-06 ~22:15 | Chase data v2 (`runs/camgame/chases/v2`, freeze 4 s) recorded by code at `30e3586`. The v2 train manifest says `5343ac7` because the script stamped the commit at the END of the run; the two commits in between only added the camera-only controller (`detect.py`), which the recording does not use. `record_chases.py` now stamps the commit at the start. | provenance note |
| 2026-12-06 ~23:10 | Switch the main experiment to a 20 x 20 m hallway map `H` (corridors, T/L junctions, loops, rooms). Evidence: on the pillars map the scripted Seeker reacquired the Hider a median 1.8 s after losing sight (95% of cases), and the 3k-update belief beat a last-seen guess only after > 6 s hidden; longer occlusions and real forks are where the question lives. Pillars data, trackers and calibration are kept as a secondary result. Legacy env-v3 bots stay for `D`; `H` uses the grid bots (`gridbots.py`, the same rules as the browser opponent). | Kevin (asked for a bigger corridor map) |
| 2026-12-07 ~00:10 | Hallway map: round 90 s (450 steps): 4% zero-tag and 81% multi-tag rounds with scripted bots, like 60 s on pillars (`runs/camgame/dev_H/freeze_20.json`). Freeze 6 s (30 steps): cover reachable within 4/5/6/7 s after 57/79/97/99.6% of tags (`runs/camgame/dev_H/occlusion_compare.json`), so 6 s is the shortest freeze with cover almost always reachable (the criterion behind the pillars 4 s choice). Plus a Hider speed boost after each tag, 1.55 m/s for 7 steps (the env-v3 burst values; Kevin asked for "6s scripted and speed boost for hider", the boost parameters are our reading). Same bots on both maps: losses of sight longer than 5 s are 8x more common on H (3.8% vs 0.5%) and hold 27% vs 3% of out-of-sight time. | Kevin (freeze 6 s, boost), ours (boost values) |
| 2026-12-07 ~00:50 | Many maps: Kevin found outer-hallway chases trivial (the faster Seeker just catches up) and asked for maze-like maps with L/T walls, non-square outlines and varied doors, keeping H. `mapgen.py` builds maps `G<seed>` (rules in its docstring); training pool H + 48 maps, 12 held-out maps never trained on, 8 on the website (`configs/camgame_maps.json`, rejection only by validity). One 48 x 48 belief canvas for all maps (24 m), masked per map; the floor plan is a 4th image channel. Also: agent radius 0.35 m (was 0.5; players caught wall corners), tags at 0.8 m centre distance; characters are Mii-like sprites with a walk cycle in both engines (in-view label = any opaque sprite pixel). Earlier trackers (pillars `tracker/`, hallway `tracker_H/`) used 0.5 m cylinders and stay as fallback results. | Kevin (maps, hitbox, sprites), ours (generator rules, 0.35 m, 0.8 m) |
| 2026-12-07 ~02:35 | Round length 120 s (600 steps) for the map pool: scripted bots on the training pool leave 23% of rounds tag-free at 90 s and 10% at 120 s (79% with several tags), the same criterion that chose 60 s on pillars and 90 s on H (`runs/camgame/dev_G/train_pool.json`). Freeze stays 6 s (Hider behind cover at release 39%). | ours, from measurement |
| 2026-12-07 ~05:00 | Self-play run: replay ratio 16 (not the script default 32) and 360 cycles, so that self-play (about 22 h measured) plus the 12 matched-arm runs (about 7 h) finish before the Wednesday cutoff with time for evaluation. Snapshots every 20 cycles (18 generations). | ours, from the measured benchmark |
| 2026-12-07 ~10:15 | Kevin played the browser game and found the pixel-art figures unattractive (back to cylinders), the maps huge, the agents too slow, and the chase too easy once the Hider was seen. Measured before deciding: in the v4 recorded rounds the Seeker first saw the Hider after a median 38.6 s, never saw it in 16% of rounds, and then kept it in view 75% of the time; one policy step of the full agent takes 16.7 ms on one CPU thread (the game step is 200 ms), so learned agents in the browser will not lag. Kevin chose about 3 m/s with the Seeker only 5-10% faster, kept the maze maps, and asked to restart training on the new game. The self-play run `G_s0` (previous game) was stopped. | Kevin |
| 2026-12-07 ~10:45 | Speed calibration (`speed_calibration.py`, rules fixed before running): Seeker 3.0 m/s, Hider 2.85 m/s, freeze 11 steps (2.2 s), 90 s rounds, boost 4.42 m/s for 7 steps. Tags now count when the closest approach during a step is within 0.8 m (bodies can cross in one step at these speeds). The bots' search weight is fixed at 1.15 m per second of age (it had followed the Seeker speed in Python and was hard-coded in the browser). Chase data v5, 900 training rounds. | ours, from measurement |
| 2026-12-07 ~11:45 | Freeze 5 s instead of the 2.2 s minimum. Kevin asked why not 5 s, and found long chases dull as the Seeker; he also proposed power-ups (a Hider freeze power-up after two quick tags, a Seeker speed boost after long sight). Measured (`chase_study.py`): with 5 s the Hider is out of sight at 82% of releases (53%) and 82% of tags follow a loss of sight (67%), for 27% fewer tags; the gap barely changes chase length for the bots, so it stays at 5%. Power-ups not adopted for the paper: a catch-up mechanic caps the Seeker's score and compresses the primary outcome, and a speed boost for keeping sight rewards the visible chase rather than tracking a hidden opponent; both add tuned parameters and state the agent must observe. Kept as future work. The 2.2 s trackers were stopped at ~6,500 updates; chases re-recorded (v6). | Kevin (5 s, gap), ours (power-up assessment) |
| 2026-12-06 | Demo-clip selection rule (`scripts/camgame/make_clip.py`) amended before any belief was computed (25-step window removed; see docstring) | event statistics only |

### Analysis plan for the matched comparison (fixed 2026-12-06, before any arm was trained; verbatim)

- **Arms.** Per role, `belief` vs `prior` actors on the same frozen self-play world model, same seeds
  (0, 1, 2), same budget, same fixed training opponents (the other role's final self-play snapshot and
  `scripted_medium`, balanced over environments).
- **Evaluation.** Every trained arm plays 200 rounds on evaluation seeds 60_000-60_199 (identical starts for every
  arm) against each opponent separately: the other role's final self-play snapshot and `scripted_medium`. Greedy
  actions for every learned controller.
- **Primary outcome.** Seekers: mean distinct tags per 60 s round. Hiders: mean tags conceded per round (lower
  is better). One value per (arm, seed, opponent).
- **Statistic.** Belief minus prior difference of the primary outcome, per role and opponent, averaged over
  seeds. 95% CI by hierarchical bootstrap (resample seeds, then rounds within each seed); per-seed values are
  reported next to it.
- **Claim rule.** "Reading the belief helps" for a role and opponent only if the CI excludes 0 in the
  favourable direction; otherwise "no detectable effect at this budget". All four (role, opponent) cells are
  reported whatever their sign; no cell is dropped.
- **Secondary (descriptive).** Hider tag-free interval; time from the Seeker losing sight to reacquisition or
  tag with timeouts counted; share of sight losses ending in timeout; Hider behind cover at release.
- **References** (same rounds): `scripted_medium`, the camera-only `lastseen_cam` controller, `random`.
- **Failures.** A crashed run is rerun with the same seed and the rerun is noted; no run is excluded.
- **Amendment (2026-12-07 ~03:00, before any arm was trained; the game moved to many maps).** Arms train on the
  training map pool. Every evaluation above is run twice on the same seeds: on the training pool (primary) and
  on the 12 held-out maps (secondary, generalisation). Rounds are 120 s.
- **Amendment (2026-12-07 ~14:30, before any arm was trained; review of the comparison).** Rounds are 90 s in
  the current game (outcome: tags per 90 s round). The statistic is computed on *paired* differences: belief
  and prior evaluations are joined by training seed and by evaluation-round seed within (role, opponent, map
  split, game settings), each per-seed mean paired difference is formed first, and the hierarchical bootstrap
  resamples training seeds and then paired rounds, keeping both arms of a pair together (the original script
  resampled the two arms independently). Conditions are read from each evaluation's recorded provenance, not
  from file names; duplicates and world-model mismatches stop the analysis; missing partners are shown as
  coverage. Each role gets a three-way verdict: beneficial, harmful or inconclusive (the claim rule above is the
  "beneficial" case). The interval is stated as conditional on the frozen world model(s) shared by the actor
  seeds. Implementation: `hideseek/camgame/arm_analysis.py`, tests `tests/test_camgame_arm_analysis.py`.
- **Amendment (2026-12-07 ~16:35-18:15, before any final run; `docs/CAMGAME_AUDIT.md` 9-9.3).** The arms no longer
  use a frozen world model: within each role and training seed, both actors share one world model initialised from
  the role's tracker and updated on a fixed balanced mixture of scripted and both actors' rounds; the opponent is the
  fixed scripted controller (no self-play snapshot); the same final world model serves the pair's tracking and
  gameplay evaluations. The interval resamples training seeds and paired starts, conditional on the common tracker
  initialisation.
