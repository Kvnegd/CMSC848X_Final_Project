# Camera game: decision register (ablation candidates)

Every choice below could look arbitrary to a reader. Each row says where the value came from, what
evidence supports it, which alternatives are plausible, and what an ablation would cost. Evidence paths are
JSONs under `runs/camgame/` (written by `scripts/camgame/*`, each with its commit).

**Source:** `Kevin` = decided by Kevin in this project; `prompt` = given as a pilot value in the project
prompt; `legacy` = inherited from the env-v3 vector game; `ours` = chosen while implementing (not yet
reviewed by the team); `forced` = imposed by the machine or the toolchain.

**Ablation cost:** `eval` = re-score existing runs; `scripted` = CPU minutes with scripted controllers;
`tracker` = retrain a world model on recorded chases (about 2.5 h GPU per role); `self-play` = retrain the
learners (about 20 h GPU); `arms` = retrain the matched actors (hours).

## Game rules

| ID | Decision | Value (alternatives) | Source | Why / evidence | Ablation cost |
|---|---|---|---|---|---|
| G0 | Floor plan | **H: 20 x 20 m hallway map** (D: 15 x 15 m pillars; 15 m or 25 m hallways) | Kevin, 2026-12-06 23:10 | Short occlusions on D (median 1.8 s to reacquire); corridors give longer absences and forks; 20 m keeps tags frequent enough (docs/CAMGAME.md) | everything (tracker + self-play + arms) |
| G0c | Map pool | **train: H + 48 generated mazes; held-out: 12 unseen mazes; one map drawn per round** (single map) | Kevin asked for many maze maps 2026-12-07; generator ours | Long straight hallways make chases trivial; held-out maps test generalisation | everything |
| G0d | Maze generator rules | **2.4 m macro cells, irregular outlines (L/T/U/plus/notched), 2-4 rooms with >= 2 doors, spanning tree braided (dead ends opened with p 0.6-0.85, extra loops p 0.08-0.18, no open 2x2 plazas), door styles archway / wide 1.6 m / narrow 1.4 m / offset 1.4 m / split (1.4 m + 0.7 m see-through slit), cover in larger rooms** | ours | Loops let a Hider circle; narrow doors are choke points; slits give sightlines without passage; >= 1.4 m gaps keep the bots' 0.5 m planner working | tracker + self-play |
| G0e | Body and tag geometry | **radius 0.35 m, tag when the closest approach during a step is <= 0.8 m centre distance** (0.5 m / 1.0 m; end-of-step distance only) | Kevin asked for a smaller hitbox; values ours | Players caught wall corners; 0.8 m = bodies touching + 0.1 m reach; at ~3 m/s bodies close up to 1.2 m per step, so an end-of-step check could miss crossings (`tests/test_camgame_core.py::test_bodies_passing_through_each_other_within_a_step_still_tag`) | scripted; self-play |
| G0f | Opponent appearance | **plain shaded cylinder in the role colour** (pixel-art walking figure, used 2026-12-07 02:30-10:15) | Kevin: the figures "did not look good", back to cylinders (2026-12-07 ~10:15) | Same renderer in both engines (exact parity) | tracker |
| A0 | Map input | **floor plan as a 4th 64 x 64 image channel; belief over a shared 48 x 48 canvas masked by the map's walkable cells** (map id embedding) | ours | One model plays every map; the mask is public (it follows from the floor plan) | tracker |
| G0b | Hallway geometry | **2.5 m corridors, 2 m doors, 6 m rooms with two doors on different sides, two blocks** | ours | Corridor > 2 agent diameters; every room has two exits so hiding in a room is not a dead end; doors on different sides make T-junctions | tracker + self-play |
| G1 | Seeker translation freeze after a tag | **5 s = 25 steps** (fair minimum 2.2 s; walking speed: 6 s on H, 4 s on D) | Kevin, 2026-12-07 ~11:45, from measurement | 5 s: Hider out of sight at 82% of releases (2.2 s: 53%), 82% of tags follow a loss of sight (67%), 3.2 vs 4.3 tags per round (`dev_chase/chase_study.json`); minimum rule (cover reachable after >= 97% of tags) gives 2.2 s (`dev_speed/calibration.json`) | scripted (game-level effect); self-play (learned effect) |
| G1b | Hider speed boost after a tag | **1.55 x Hider speed (4.42 m/s) for 7 steps (1.4 s)** (none; longer) | Kevin asked for a boost 2026-12-07; ratio and length from env-v3 (ours) | env-v3's calibrated tag-1 burst, scaled with the Hider speed | scripted; self-play |
| G2 | Seeker may turn while frozen | **yes** (no) | Kevin, 2026-12-06 (proposed in prompt) | No scripted difference: 2.44 vs 2.46 tags per 60 s round (`dev/dev_rounds.json`, both variants) | scripted; self-play |
| G3 | Round length | **90 s = 450 steps** at the fast speeds (walking speed: 120 s on the pool, 90 s on H, 60 s on D) | rule ours (shortest of 60/90/120 s with <= 10% tag-free scripted rounds) | Fast speeds: 14.5% tag-free at 60 s, 3% at 90 s, 4.3 tags per round (`dev_speed/calibration.json`) | eval (truncate recorded rounds); self-play |
| G4 | Re-arming | **freeze over AND bodies apart (> 0.8 m)** (re-arm at freeze end; hysteresis margin) | prompt ("pause expired and bodies separated") | Sustained contact scores once (`tests/test_camgame_core.py`) | scripted |
| G5 | Prep phase | **none** (legacy: 6 s, Seeker frozen and blind) | ours | Prompt describes a fixed-time round with continuous chases; spawns already keep the Hider out of view | scripted; self-play |
| G6 | Spawn rules | **>= 4 m apart, >= 0.6 m from walls, Hider outside the Seeker's initial view** | legacy (cone replaced by the camera view) | Same distribution as env-v3 | scripted |
| G7 | Yaw step and heading grid | **45 deg per step; headings on the 45 deg grid; spawn headings from 8 compass directions** (22.5 deg; continuous) | ours | Legacy slew limit; makes egocentric moves equal compass moves exactly, so the scripted bots need no quantisation | self-play |
| G8 | Translation speed by direction | **full speed in all 8 egocentric directions** (slower backward/strafe) | ours | Matches the legacy omnidirectional movement | self-play |
| G9 | Speeds | **Seeker 3.0 m/s, Hider 2.85 m/s (Seeker 5% faster)** (walking 1.15 / 1.0 = 15% gap; 9% gap) | Kevin chose "about 3 m/s with a small gap (5-10%)" 2026-12-07 ~10:15; the 5% came from a rule fixed before calibrating | At walking speed the Seeker needed a median 39 s to first see the Hider and then kept it in view 74% of the time; at 3.0 / 2.85: 26 s and 48%, with 3.9 losses of sight > 2 s per round (`dev_speed/calibration.json`, 200 rounds per variant). The 9% and 15% gaps gave 52% and 51% in view | scripted; everything for a learned effect |
| G9b | Horizontal FOV | **90 / 135 deg** | prompt (legacy values) | Pilot settings of the prompt | self-play |
| G10 | Vertical FOV | **90 deg for both roles** (Hider square pixels = 135 deg vertical) | ours | A 135 deg vertical view wastes most rows on floor and sky; the Hider's image is a wide view squeezed into 64 columns | tracker |
| G11 | Image size and anti-aliasing | **64 x 64, rendered 2x and box-filtered** (96, 128 px; no supersampling) | prompt ("64 x 64 if legible") + ours | Opponent area at 8 m: 25.5 px (Seeker view), 12.5 px (Hider view); 4.5 px at 12 m for the Hider (`dev/legibility.json`) | tracker; self-play |
| G12 | Agent-agent collision | **none (bodies may overlap)** | legacy | Contact is the tag event | self-play |
| G13 | Heights | **walls 2.5 m, agents 1.5 m, eyes 1.2 m** | ours | Walls taller than agents so geometry occlusion equals image occlusion | none needed (geometric) |
| G14 | Scene colours | **opponents saturated red / blue, used nowhere else; grey sky** | ours | The first sky colour was blue and was mistaken for the Hider by a colour test; changed so colour detection is unambiguous | eval |
| G15 | Renderer | **NumPy ray caster** (MuJoCo) | forced | EGL failed on the mismatched NVIDIA driver; software GL ran at 26-38 frames/s (docs/CAMGAME.md) | n/a until the driver is fixed |
| G16 | Tag distance | **0.8 m centre distance at the closest approach within a step** (1.0 m legacy) | ours (see G0e) | Bodies touching (2 x 0.35 m) + 0.1 m reach | scripted |
| G17 | Reward | **+-1 per distinct tag, no shaping** | prompt | Pure tag counts; a cover bonus would be a separately labelled run | self-play |

## Belief and agent

| ID | Decision | Value (alternatives) | Source | Why / evidence | Ablation cost |
|---|---|---|---|---|---|
| A1 | Belief grid resolution | **0.5 m cells, 804 walkable of 900** (1.0 m; 0.25 m) | ours | Agent diameter is 1 m; 0.5 m resolves which side of a 1.5 m pillar | tracker (or a new head on a frozen world model) |
| A2 | Belief loss weight | **1.0** (0.1, 5) | ours | Cross-entropy starts near ln 804 = 6.7, same order as the non-image world-model terms | tracker |
| A3 | Belief gradient into the latent | **yes, common to both actor arms** (detached probe) | ours | The main experiment varies only what the actor reads; whether supervision shapes the latent is the separate legacy `dv3` vs `ours` question | tracker + arms |
| A4 | Burn-in mask | **8 steps after a mid-round chunk start; none after a true round start** (0; 16) | ours (legacy used 16 with an MSE head) | A chunk that starts mid-round has an empty latent | tracker |
| A5 | Belief head | **3 layers, 512 hidden, LayerNorm + SiLU** | ours | Same style as the legacy OpponentHead, wider for 804 outputs | tracker |
| A6 | Grid encoder | **2 conv layers (16, 32 ch) on the 48 x 48 grid + FC 256** (MLP on the 2,304-vector) | ours | Keeps spatial structure; identical in both arms | arms |
| A7 | Control input | **uniform prior over walkable cells** (no grid at all; a last-seen grid) | prompt ("uninformative map prior of the same shape") | Matches shape and capacity exactly | arms |
| A8 | Critic input | **latent only** (latent + grid) | ours | Keeps the critic identical across arms, so only the actor input differs | arms |
| A9 | Discount | **0.99** (NM512 default 0.997) | ours | Horizon of about 100 steps (20 s) against tags every 20-30 s in scripted play | self-play |
| A10 | World-model size | **NM512 default (17.8M)** (half-width 4.6M) | ours | Half-width is not faster: 1.85 vs 1.89 updates/s (docs/CAMGAME.md, Compute) | tracker |
| A11 | Batch and replay ratio | **16 x 64; ratio 16 replayed frames per collected frame in self-play and arms** (batch 32; ratio 32, 64) | ours, from the throughput measurement | The A5000 does about 1.9 updates/s per learner; ratio 16 fits self-play plus the 12 arm runs before the cutoff | self-play |
| A12 | TF32 matmuls | **on** | ours | About 5% faster (2.53 to 2.67 updates/s), same precision class as cuDNN's default | none needed |
| F1 | Filtered belief: motion substeps per 0.2 s step | 2 cells (1, 3) | ours, 2026-12-09 | Covers the fastest body (0.88 m/step) along walkable paths; 1 would cap at 0.5–0.7 m | FR tracker, ~1 h A6000 each |
| F2 | Filtered belief: floor mixing | eps 0.05 of the motion step + eta 1e-4 uniform (0.01, 0.1) | ours, 2026-12-09 | Line-of-sight tables mark the opponent's cell visible on 3.6–4.4% of out-of-view steps; the floor bounds the loss there | FR tracker |
| F3 | Filtered belief: detector bins | 9 bearings x 8 ranges (edges 2, 4, 6, 8, 11, 15, 20 m) + not in view | ours, 2026-12-09 | Bearing ~10-15 deg per bin; range bins widen with distance like the image's depth resolution | FR tracker |
| F4 | Filtered belief: visibility test | viewer at its 0.5 m cell centre; target visible if a line reaches its centre or either side of a body (r 0.35 m) | ours, 2026-12-09 | Matches the game's silhouette rule; centre-only test missed 11% of in-view steps, this one 2.5–2.8% | recompute tables (~25 min) + FR tracker |
| F5 | Filtered belief: detector reads the latent, not the raw image | latent (image features) | ours, 2026-12-09 | The same detector must run in imagination, where there is no image | FR tracker |

## Training protocol

| ID | Decision | Value (alternatives) | Source | Why / evidence | Ablation cost |
|---|---|---|---|---|---|
| T1 | Scripted training chases | **800 rounds, difficulty mix 25/50/25 per role; held-out 100 medium vs medium** | ours | Coverage for the tracker; a fixed held-out set shared by every model and baseline | tracker |
| T2b | Scripted controllers on H | **grid bots (gridbots.py): visit-map search, last-seen pursuit with an in-place scan, flee-to-cover with a 8 m horizon, static-cover hiding** | ours | The env-v3 bots are tied to the 15 m presets; the grid bots work on any layout and are exactly the browser opponent's rules | tracker |
| T2 | Scripted yaw rules | **Seeker scans 6 turns at an empty last-seen spot; Hider watches the Seeker for 2 s; Hider escape lasts the whole freeze** | ours | The legacy bots tied heading to motion; the camera game needs look-around | scripted |
| T3 | Tracker length | **12k world-model updates per role** | ours | About 2.5 h per role on the shared GPU | tracker |
| T4 | Self-play warm start | **world model from the tracker; 300 scripted rounds pre-loaded into each replay** (from scratch) | ours | Saves GPU time; the scripted rounds are evicted first-in-first-out | self-play |
| T5 | Self-play matchups | **50% current vs current; else one current learner vs the pool (latest 50%, older 30%, scripted 20%)** | legacy mixture + ours (p_self) | Limits forgetting; mirrors the env-v3 Stage 2 mixture | self-play |
| T6 | Update order | **Seeker then Hider each cycle** | prompt (sequential on one GPU) | One GPU | self-play |
| T7 | Frozen opponents act greedily | **mode actions** (sampled) | legacy | Same as the env-v3 frozen opponents | eval |
| T8 | Self-play learners' actor input | **predicted belief** (prior) | ours | Self-play produces the common world model and the frozen opponents; the matched arms then train FRESH actors from identical initial weights, so neither arm inherits the self-play actor | self-play |
| T9 | Matched-arm opponents and budget | **fixed set: final self-play snapshot of the other role + scripted medium, balanced over envs; same cycles, replay ratio and seeds in both arms** | ours (prompt: "same fixed training opponents") | Isolates the actor input | arms |

## Evaluation

| ID | Decision | Value (alternatives) | Source | Why / evidence | Ablation cost |
|---|---|---|---|---|---|
| E1 | Last-seen baseline | **Gaussian at the true last-sighting position, sigma = 0.5 m + opponent top speed x time** | ours | An optimistic tracker (it reads the true position at sightings) | eval |
| E2 | Time-since-sighting bins | **visible, 1-5, 6-15, 16-30, 31-60, 61+ steps; never-seen separate** | ours | Equal-ish log spacing over a 300-step round | eval |
| E3 | Escape windows | **5 s tag-avoidance window, 1 s "immediate re-tag"** | prompt (5 s) + ours (1 s) | Censoring reported | eval |
| E4 | Demo-clip rule | **first held-out round with a cover onset followed by >= 3 in-place Seeker turns while the Hider stays hidden** | ours, amended before any belief was computed | Event-based, never belief-based (scripts/camgame/make_clip.py) | eval |
| E5 | Seed ranges | dev 30k+, tracker train 40k+, held-out 50k+, eval 60k+, self-play 10M x (seed + 1) + ... | ours | Disjoint streams | none needed |

## Proposed and not adopted

| ID | Proposal | Why not now | Would need |
|---|---|---|---|
| P1 | Hider power-up: freeze the Seeker after two tags within a short interval (Kevin, 2026-12-07) | A catch-up rule caps the Seeker's score, compressing the primary outcome (tags per round) and penalising a better Seeker; not tied to the belief question | a public power-up indicator in the observation, interval and duration calibration, retraining |
| P2 | Seeker power-up: speed boost after seeing the Hider for long enough (Kevin, 2026-12-07) | Rewards keeping sight, so the visible chase decides more and the hidden phase (where the belief matters) less; positive feedback | same as P1 |

## Cheap ablations worth running before the cutoff

1. G1 freeze 3 / 4 / 5 s and G2 turning, game-level: scripted tag counts, time hidden after tags (`scripted`).
2. E1 last-seen sigma sensitivity (`eval`).
3. A3 belief gradient vs detached probe (`tracker`, about 2.5 h GPU), if the GPU is free.
4. T7 greedy vs sampled actions at evaluation (`eval`).
