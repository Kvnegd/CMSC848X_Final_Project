# Hide-and-Seek: Pre-Launch Design and Plan of Record

Dec 4, 2026 · @Gavin

## Summary

We make four environment changes tonight, calibrate them with the scripted bots, freeze the commit, and launch Stage 1 on the lab's two RTX A6000s. Stage 2 self-play follows as soon as the first Stage 1 checkpoints exist.

- **The research question is unchanged.** Does training-only supervision of the opponent's true position on DreamerV3's latent state help an agent act under asymmetric occlusion?
- **The changes tonight:**
  - Proximity rings stop seeing through walls.
  - Tag 1 gives the Hider a real escape window, so the second chase actually happens.
  - A fourth preset, D, adds pillars that create loops and left/right splits.
  - A calibration gate checks game balance before any training.
- **The method set shrinks from four to three** (PPO, vanilla DreamerV3 with a probe, ours). The privileged-critic baseline missed its Nov 30 gate.
- **Kept on purpose:** two tags with termination, asymmetric roles, separate networks per role, fixed maps, and the 28-dim observation layout.
- **Target:** Stage 1 results by about Dec 6, Stage 2 by about Dec 8, and the presentation on Thu Dec 10.

## Research question and formal framing

The game is a two-player, zero-sum, partially observable stochastic game (POSG). The Hider's reward is exactly the negative of the Seeker's, and each player sees only its own 28-dim egocentric observation.

- **Why this framing matters.** With a fixed opponent, the opponent is just part of the environment, so each learner faces an ordinary single-agent POMDP. This is true in Stage 1 against scripted bots, and within each Stage 2 phase against a frozen opponent. Across Stage 2 phases, alternating training approximately works toward the full two-player game.
- **What makes it hard.** Each player has to act on a belief about where the other player is. A pure line-of-sight chaser fails whenever the opponent breaks sight.
- **Our hypothesis.** An auxiliary OpponentHead on the latent state m\_t = \[h\_t, z\_t\], trained on the opponent's true position from replay, pushes the world model to carry a usable belief about the opponent while it is hidden. That belief should improve capture or evasion, and tracking error behind walls. The head and all privileged data are removed at test time.
- **What we claim, and what we do not.** The head *encourages* an informative latent state. We *measure* posterior collapse; we do not claim the head prevents it. Alternating self-play *limits within-phase opponent drift*; it does not eliminate non-stationarity.

## Inspiration and prior work

Each source contributes one specific idea. Where we depart from a source, the departure is deliberate and stated.

| Source | What we take | What we deliberately leave out |
| --- | --- | --- |
| Baker et al. 2020, emergent tool use | Hide-and-seek as a test bed; a prep phase; an omniscient critic for PPO (our PPO baseline); co-evolution through self-play | Tools (boxes, ramps, locks); procedurally generated walls; simultaneous self-play; one network shared by both teams |
| [Hafner et al. 2025, DreamerV3](https://doi.org/10.1038/s41586-025-08744-2) | The world model and RSSM state m\_t = \[h\_t, z\_t\]; separate dynamics and representation KL losses with stop-gradients and 1-nat free bits; learning in imagination | Image observations; we use a 28-dim vector |
| [Holeček & Lisý 2026, NashDreamer](https://doi.org/10.48550/arxiv.2609.01549) | Why opponents are hard for egocentric world models (policy-physics entanglement); posterior collapse as a risk under small observations | Its centralized multi-agent world model and infoset models; we keep one egocentric world model per agent |
| [He et al. 2016, DRON](https://doi.org/10.48550/arxiv.1609.05559) | Supervising an opponent representation with information that is only available during training | Its Q-learning setting; we attach the head to a world model instead |
| Dead by Daylight | Asymmetric roles (faster pursuer, better-informed evader); a 2-hit capture with a burst after the first hit | Pallets, vaulting, perks, noise mechanics |

[Orsula 2024](https://doi.org/10.48550/arxiv.2406.00518) and [Foerster et al. 2017](https://doi.org/10.48550/arxiv.1702.08887) shape the Stage 2 protocol. From Orsula we take per-episode opponent pools; from Foerster, the warning that stale replay mixes data from old opponents.

## Where the repo is today

The Phase 1 scaffold on `scaffold/phase1` is complete and tested. The missing pieces are Stage 2 self-play code and a launcher for the lab machine. These figures come from `docs/PHASE1_HANDOFF.md`.

**Built and tested** (121 fast + 3 slow tests passing):

- A pure-NumPy environment at about 34,000 joint steps/s, with three presets (A, B, C).
- Scripted bots (HiderBot v2) that see only a `BotView`.
- NM512 DreamerV3, vendored with 10 documented patches, in `dv3` (detached probe) and `ours` (head trained into the world model) modes.
- Asymmetric LSTM-PPO.
- Leakage tests, a batched evaluator with a fixed 300-episode list, and cross-play.
- Warm-start support (`init_from`, `prefill_policy: agent`, `save_gen`).

**Measured:**

| Quantity | Value | Where |
| --- | --- | --- |
| Dreamer learner updates | 3.25/s (3.7 with `torch.compile`) | RTX 4070 laptop |
| Peak GPU memory per run | 3.6 GB | RTX 4070 laptop |
| PPO throughput | about 1,140 env steps/s | RTX 4070 laptop |
| Medium Seeker vs. medium Hider: capture rate | 0.60 | 50 seeds, presets A–C |
| Occlusion after first contact | 0.27 | same |
| Tag 1 → tag 2 gap | 5–7 steps (the minimum is 5) | 3 preview rollouts only |

**Not built yet:**

- `hideseek/selfplay/`: frozen opponent, opponent pool, world-model-only warm-up, phase runner. Stage 2 is blocked until this exists.
- A launcher for the lab workstation. The existing `scripts/slurm/` templates target Zaratan, which we are not using.
- `scripts/viz/render.py`, `minds_eye.py` and `scripts/make_tables.py`.
- The `dv3_pc` privileged critic (patch 9). It is now dropped (see Changes).

## Changes before launch

Every environment change must land before Stage 1 launches, because any later change means rerunning Stage 1. The tag numbers below are starting values; the calibration gate (row 6) sets the final ones.

| # | Change | From (repo today) | To | Why |
| --- | --- | --- | --- | --- |
| 1 | Proximity ring | `ring_requires_los = False`: the ring gives exact positions through walls | `True` for both roles, including the SeekerBot's ring-based visit map | Seeing through walls is a wallhack, not hearing. It also hands out perfect information in close chases around walls, exactly where belief should matter. The ring becomes 360° short-range awareness, standing in for DbD's third-person camera |
| 2 | Tag-1 escape | Hider burst 1.4 m/s for 3 steps; Seeker 0.5× for 2 steps; cooldown 5 | Burst 1.6 m/s for 8 steps; Seeker 0.5× for 8 steps; cooldown 8 | Tag 2 currently lands 5–7 steps after tag 1, so the second chase never happens. DbD's post-hit boost is 1.65× for 1.8 s, about 9 steps at dt = 0.2 s. With a real escape window, every episode contains a "where did it flee?" test |
| 3 | Velocity normalization | `VEL_NORM = 1.4` | `1.6` (the new top speed) | Keeps `ego_vel` within \[−1, 1\]. The 28-dim layout is unchanged |
| 4 | Preset D, "pillars" | Presets A–C only | Add D: six 1.5 × 1.5 m blocks centred at x ∈ {−4, 0, 4}, y ∈ {−2.5, 2.5} | Loops and left/right branch points are where imagination should pay off. B stays as the simple control, so the maps form a spectrum from simple to rich |
| 5 | Evaluation list | 300 episodes (presets A–C) | 400 episodes, seeds 10\_300–10\_399 for D | Per-preset results include D |
| 6 | Calibration gate | None for these changes | `scripts/bot_occlusion.py` on all 4 presets must meet the targets below before freezing | A balanced game keeps both roles' reward signal informative |
| 7 | `dv3_pc` privileged critic | Gated stretch baseline | Dropped; becomes future work | Missed its Nov 30 gate. About a day of code, and with zero-padded inputs during imagination it may behave like vanilla |
| 8 | Compute target | Zaratan A100s via SLURM | Lab workstation, 2× RTX A6000, a `tmux` launcher, 2 runs per GPU | This is the compute we actually have |
| 9 | Seeds | 3 | 3 if the measured A6000 throughput allows, otherwise 2 | Decided by `budget.py measure` on the A6000 |

**Calibration targets** (medium Seeker bot vs. medium Hider bot, at least 50 seeds per preset):

- Overall capture rate between 40% and 60%; no single preset above 85% or below 15%.
- Median tag 1 → tag 2 gap of at least 12 steps.
- At least 25% of tag-1 events followed by an occlusion onset before tag 2.
- If a target misses, adjust one knob at a time: Hider burst length first, then Hider ring radius, then Seeker speed.
- Timebox: if the targets are not met by about midnight Friday, launch with the closest setting and report the gap as a limitation.

## Decisions kept as they are, and why

These were questioned and kept. Each has a reason that holds up without "Dead by Daylight does it."

| Decision | Alternative considered | Why we keep it |
| --- | --- | --- |
| 2 tags, tag 2 ends the episode | 1 tag; more than 2 tags with no termination | Termination gives end-game stakes and a clean win/loss metric. More than 2 tags invites tag farming and needs respawn rules. With change 2, tag 1 opens a second chase that tests belief directly. Compute is counted in env steps, so the choice does not change the budget |
| Asymmetric roles | Equal speed and vision | The Seeker's speed means the Hider cannot just outrun it; its only defense is information. The Hider's wider vision means hiding is feasible at all. Together they make the game about who knows more, not who is faster. Fast pursuer vs. informed evader is also the classic pursuit-evasion setup |
| Separate networks per role | One shared network with a role flag (Baker et al.) | Alternating training needs independent weights to freeze one side. Our roles differ in speed, perception and reward, which limits the transfer that motivated sharing. Baker's own ablation found separate networks reach every behavior stage, just less sample-efficiently. Honest cost: a shared network could roughly halve Stage 1 training |
| Agents learn the asymmetry from experience | Feeding the opponent's constants as inputs | Each network plays only one role, so its opponent's speed and vision are part of the environment dynamics the world model learns |
| Fixed maps, no rotations or mirrors in training | Map symmetries or procedural walls | We do not claim generalization to new layouts. More layouts would thin out data per layout on a tight budget. An evaluation-only rotation test can measure memorization later at no training cost |
| 28-dim observation layout | Adding a noisy audio channel, or decoupling look from move | Either would ripple through tests, configs and every adapter the day before launch. The ring with line of sight is the cheap stand-in |
| No dynamic buffs or debuffs | Rebalancing whichever side dominates | It changes the game during training, the same non-stationarity the protocol avoids |
| `dyn_scale = 0.5` for every variant | 1.0, as the original plan text says | The NM512 default, already used in every smoke test. What matters is that every variant uses the same value |

## Methodology

We train three methods in two stages: Stage 1 against scripted bots for a fair comparison, then Stage 2 alternating self-play for co-evolution. Every compute figure below is a projection until `budget.py measure` runs on an A6000.

### Environment (after the changes)

- **Arena and time:** 15 × 15 m, presets A–D sampled uniformly. dt = 0.2 s and 150 steps: 30 prep steps, with the Seeker frozen and blind, then 120 pursuit steps.
- **Seeker:** 1.15 m/s, a 90° cone and a 2 m ring.
- **Hider:** 1.0 m/s, a 135° cone and a 3.5 m ring.
- **Perception:** the cones and rings all require line of sight.
- **Tags:** tag 1 at contact (≤ 1 m) gives +3 to the Seeker and a Hider escape window. Tag 2 gives +10 and ends the episode. The per-step reward is ±0.02 for visible or hidden.
- **Observation:** 28 dims (16 lidar rays, pose, velocity, opponent-relative position if visible, flags). Privileged keys are `priv_*`, for training and scoring only.

### Methods

| id | Method | Opponent information used in training | At test time |
| --- | --- | --- | --- |
| `ppo` | LSTM-PPO with an omniscient critic | The critic sees the full 16-dim joint state | Actor sees obs28 only |
| `dv3` | Vanilla DreamerV3 + detached probe | The probe learns opponent position without affecting the model | Probe used only for scoring |
| `ours` | DreamerV3 + OpponentHead (β\_aux = 5, occlusion-weighted, 16-step burn-in) | Gradients flow into the world model | Head removed |

### Stage 1: scripted opponents

- **Runs:** `dv3` and `ours` × {Seeker, Hider} × 3 seeds (2 if compute forces it), each 500k env steps at train ratio 256.
- **PPO:** × {Seeker, Hider} × 3 seeds, 1M steps each, on the lab CPU.
- **Opponents:** randomized medium scripted bots.
- **Order:** seed 0 of `ours` and `dv3` first, both roles, so Stage 2 can start early.

### Stage 2: alternating frozen-opponent self-play

- **Chains:** one chain per (method, seed) for `ours` and `dv3`, seed 0 first, seed 1 if time allows.
- **Phases:** 8 phases of 100k env steps (Hider, Seeker, Hider, …). Only the adapting role trains. Fallback: 4 phases.
- **Each phase:** a new logdir and FIFO replay (150k), 10k prefill with the loaded policy, then 5k world-model-only updates.
- **Opponent mix per episode:** 50% latest frozen generation, 30% older generations, 20% scripted bot.
- **After each phase:** save `gen{k}_{role}.pt` and run cross-play against all earlier generations.

### Compute plan (2× RTX A6000)

- **Per-run cost:** learner updates = env steps × train ratio / (16 × 64), so a 500k-step run needs 125k updates.
  - On the 4070 laptop (3.25 updates/s) that is about 10.7 h.
  - **Assumption:** the A6000 is about 2× faster, so about 5.3 h solo, or about 7.6 h per run with 2 runs packed per GPU.
- **Stage 1 (12 Dreamer runs):** about 64 GPU-hours, or about 23 h of wall-clock in 3 waves of 4.
- **Stage 2 (2 chains × 8 phases):** about 21 GPU-hours more. A second seed adds about 21 more.
- **Total for Stage 1 + Stage 2 seed 0:** about 30 h of wall-clock on 2 GPUs, so a Friday-midnight launch finishes around Sunday morning, if nothing fails.

## Timeline

&#91;embedded content: schedule · Dec 4 to Dec 10\]

The Stage 2 code is built while Stage 1 seed 0 trains, so self-play can start the moment those four checkpoints exist.

## Evaluation and analysis plan

Baker's story was emergent tool use; ours is **emergent inference**: do agents act on where the opponent *probably* is? Every number comes from the fixed evaluation list (400 episodes, 100 per preset), reported as mean ± 95% bootstrap CI across seeds, from `eval/*.json` only.

### Planned figures and tables

| # | Exhibit | What it shows | New? |
| --- | --- | --- | --- |
| 1 | Main table: capture rate, steps to tag 2, Hider survival, per role, method and preset | Task performance in Stage 1 | Existing metrics, plus preset D |
| 2 | RMSE vs. steps since occlusion onset, `ours` vs. `dv3` probe | Whether the latent state carries a belief, and how fast it decays | Re-cut of the existing RMSE |
| 3 | RMSE\_imag(k), k = 1…15, sample mean and best-of-16 | Open-loop imagination quality; best-of-K exposes multimodal beliefs that the mean hides | Existing |
| 4 | Intercept vs. trail | Whether the Seeker, while the Hider is hidden, moves toward the Hider's true position or its last-seen position (cosine of the motion direction with each) | **New**, the key behavioral test |
| 5 | Post-tag-1 window | Capture time and belief RMSE between tag 1 and tag 2, the planned "where did it flee?" test | **New** |
| 6 | Hider behaviors | Line-of-sight breaks after a sighting, reversals while hidden, loops around pillars, time hidden | **New** |
| 7 | Collapse diagnostics | KL(post‖prior) and posterior entropy, occluded vs. visible steps | Existing logs |
| 8 | Stage 2 cross-play matrix | Hider gen i vs. Seeker gen j; whether later generations beat earlier ones or cycle | Existing tooling |
| 9 | Behaviors per generation | Exhibit 6 metrics tracked across Stage 2 generations, our analogue of Baker's emergence phases | **New** |
| 10 | Cross-method tournament | `ours` Seeker vs. `dv3` Hider and the reverse; earlier vs. later checkpoints | **New**, evaluation only |
| 11 | Mind's-eye videos | Ground truth, the Seeker's view, and the imagined opponent heatmap from 64 latent samples | Planned, not built |

Per-preset results matter. If `ours` helps most on D (pillars) and least on B (two rooms), that supports the claim that belief pays off where routes branch.

## Honest limitations

- **Few seeds and one training budget.** With 2–3 seeds at 500k steps, small differences between methods may not be significant. We report confidence intervals rather than claiming wins.
- **A null result is possible.** `ours` may not beat `dv3`. The probe, the collapse diagnostics and the intercept-vs-trail test would still say *why*.
- **The head predicts a mean.** With a split belief (the Hider went left or right), the MSE prediction can land between the options, even inside a wall. Best-of-K and sampled heatmaps show this, but the head itself stays unimodal.
- **The head can bypass z\_t.** It reads \[h\_t, z\_t\], so it may rely on h\_t alone. It therefore says nothing definite about collapse of z\_t. `aux_input: stoch` is the ablation if time allows.
- **Fixed maps.** Four layouts with randomized spawns and opponents. We make no claim about unseen layouts.
- **A simplified game.** No tools, noise or audio, and no separate look direction. The ring with line of sight stands in for third-person awareness.
- **Stage 1 depends on the bots.** Results against scripted bots reflect those bots' quirks. Stage 2 and the cross-method tournament partly address this.
- **Alternation is a protocol, not a guarantee.** Generations can cycle. The cross-play matrix measures this rather than ruling it out.
- **Only three methods.** The privileged-critic baseline was dropped. We cannot separate "privileged information through the critic" from "through the representation."
- **Compute figures are projections** until measured on the A6000.

## Future work

- **Memorization test**, evaluation only: rotate and mirror the maps for finished checkpoints, with no retraining.
- **Privileged critic (`dv3_pc`)** to separate the critic and representation routes for privileged information.
- **A multimodal head:** a grid-cell or mixture-density head instead of MSE, so the belief can be split.
- **Richer senses:** a noisy audio channel; look direction decoupled from movement.
- **Game-theoretic evaluation:** exploitability, by training a fresh best response against each final frozen policy. Comparison with methods built for these games, such as NashDreamer.
- **Procedural layouts** and generalization to unseen maps.
- **Shorter Stage 2 phases**, or simultaneous self-play, to study the drift-vs-stability tradeoff.
- **A playable web demo** against the trained agents in either role.

## Open decisions for the team

- [ ] Approve changes 1–4 (ring line of sight, tag-1 escape, `VEL_NORM`, preset D) before Claude Code implements them.
- [ ] Final tag-1 numbers, set by the calibration gate.
- [ ] 3 seeds or 2, from the A6000 measurement.
- [ ] Stage 2 scope: 8 phases or the 4-phase fallback; seed 1 or not.
- [ ] Whether to run the `aux_input: stoch` ablation (1 seed, Seeker only) if a GPU frees up.
- [ ] Who builds the mind's-eye videos and the new analysis metrics (exhibits 4–6, 9, 10) while training runs.
- [ ] Confirm with Ruoshi that the A6000s are free through the weekend.
