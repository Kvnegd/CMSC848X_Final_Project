# DreamCatcher redesign: plan for review (2026-12-08)

## Why

In iteration 1 (current game: 90 s rounds, 5 s Seeker freeze, maze maps with short sightlines) the learned Seeker sees
the Hider on ~1-3% of steps and mostly from far away; its world model's belief is then no better than uniform on its own
games (9-13 m error after losing sight), and far sightings (> 10 m) are localised 3x worse than near ones. The Hider's
learning stalls (tags it cannot foresee from its own view). Kevin chose to redesign the game for more and longer-range
sightings and to re-run data, world models and the comparison on it.

## Locked game changes (Kevin approved, from the scripted-player sweep `runs/camgame/redesign/study_v1.json`)

| | current | redesign |
|---|---|---|
| maps | 48 mazes + hallway map (openness 0) | the same 48 maze seeds at openness 1.0 (`G<seed>o10`: up to 2 more rooms, +0.4 loop probability, open plazas allowed); held out `G1000o10`-`G1011o10` |
| round | 90 s (450 steps) | 150 s (750 steps) |
| Seeker freeze after a tag | 5 s (25 steps) | 8 s (40 steps) |
| everything else | speeds 3.0 / 2.85 m/s, tag 0.8 m, 27 actions, 64x64 cameras, Hider boost | unchanged |

Scripted medium vs medium, 48 maps: sightings/min 8.2 -> 10.7, share of steps seen 24% -> 31%, sightings beyond 6 m
33% -> 51%, losses of sight/min 7.9 -> 10.5, tags/round 3.0 -> 5.5, Hider out of sight at 84% -> 94% of releases.
Openness 0 reproduces the old maps exactly (tested). The browser arena matches Python pixel for pixel and step for step
on three open maps for the camera and transition cases the parity test covers (150 transitions from set positions; not
browser spawning or the full 750-step clock) (RD-13); the arena's observer eye is hidden from a human playing the Hider.

## Isolation from iteration 1 (review RD-01)

The redesign lives only on branch `redesign` in its own checkout (`/home/kevin/ws/DreamCatcher-redesign`); its
constants (750 steps, 40-step freeze) and map pools (open maps) never reach iteration 1, whose jobs and evaluations run
only from the `fix/trustworthy-comparison` checkout with the old rules. Redesign jobs read only `runs/camgame/chases/r1`
and the redesign world models; `train_matched.py` refuses a world model whose role or supervision family differs from
the run (`run_meta.json`), the replay refuses rounds of another length, and the analysis refuses to pair evaluations whose
rules, map pool, opponent or checkpoint differ (RD-05).

## Data (`runs/camgame/chases/r1`, recorded on CPU)

- train: 1,800 rounds; seeds 40000-40899 with the default scripted mix (easy/medium/hard per role), seeds 40900-41799
  with the sighting-heavy mix (Seekers scripted medium / hard / camera-only; Hiders scripted medium / camera-only /
  random); the first 200 default rounds are the fixed scripted store mixed into every policy-training batch.
- heldout: 100 rounds (medium vs medium, training maps; development checks only).
- heldout_unseen: 100 rounds (medium vs medium, held-out maps; final tracking test only).
- Before any training reads it: `scripts/camgame/validate_chases.py runs/camgame/chases/r1 --train 1800 --heldout 100
  --heldout-unseen 100 --mixed` must pass (exact seed ranges, the planned controller mix per seed, 751 observations per
  round, maps in the right pool); the combined `manifest_train.json` lists both shards (RD-02). Training and the store
  read the first N files sorted by seed, so the store is seeds 40000-40199 (default mix).

## World models (from scratch; same recipe for both families)

- ours: belief head with gradient into the latent + exposure head; vanilla: belief head as a detached probe
  (`probe_belief`) + exposure head; for each role (Seeker, Hider): 4 world models.
- 18,000 updates, batch 16 x 64, on all 1,800 train rounds (~17 GB host RAM per run at 750 steps), fixed budget (no
  checkpoint selection, so the families stay equal), each in a fresh, empty directory (`tracker_R/<role>_s0` ours,
  `tracker_VR/<role>_s0` vanilla); `train_tracker.py --eval-every 6000 --no-unseen-eval` (RD-06); development
  diagnostics with `diagnose_world_model.py` (tracking by time since the last sighting, log score and 90% region,
  reward-head tag vs near-miss AUC, exposure AUC, open-loop belief error) at 6k / 12k / 18k on `r1/heldout` only;
  `heldout_unseen` only for the final checkpoints.

## Comparison (two conditions, as in audit 10.13)

- ours = opponent-supervised world model + actor that reads its belief; vanilla Dreamer = probe world model + actor
  that reads the uniform grid. One actor per run (`train_matched.py --arms belief` / `--arms prior`), seeds 0-2, both
  roles: 12 runs.
- Per cycle: 8 rounds against the scripted medium opponent, world-model and actor updates at the iteration-1 ratio:
  `--updates-per-cycle 188` (8 x 751 x 32 / 1024; iteration 1 used 113 at 451 steps); the first cycle only collects,
  so a run makes 29 x 188 = 5,452 world-model and actor updates by cycle 30 and 59 x 188 = 11,092 by cycle 60
  (RD-12); world-model batches half store, half own rounds; actor batches half own, half store; **recipe_v3** = recipe_v2
  (finite horizon, burn-in 8, uniform-step replay) plus no actor loss or entropy bonus for actions at or after the
  buzzer (RD-08, Kevin approved; the terminal reward and the critic targets are unchanged); actor entropy 1e-3.
- Rewards: Seeker +1 per tag and the coverage bonus (0.01 per new 2 m cell, cap 50 = 0.5 per round); Hider -1 per tag
  and the exposure penalty **0.0012 per visible step** (`hider_exposure_r`; Kevin decided, RD-10): at most 0.9 per
  150 s round, below one tag, as in iteration 1; the same block for both Hider conditions.
- Jobs: the redesign manifest (`scripts/camgame/jobs.py init-redesign`): families GR (ours) and VR (vanilla), one entry
  per role, seed and target cycle with its world-model checkpoint and sha256, configs, `--envs 8 --updates-per-cycle
  188`, data `runs/camgame/chases/r1` (store, exposure check and diagnostics), output `runs/camgame/matched_GR|VR` and
  evaluation directories named by budget (RD-03); the runner launches only a machine's own jobs.
- Resume (cycle 30 -> 60): `--resume` refuses without the checkpoints, refuses without both saved replays (unless
  explicitly allowed), restores model, optimizer, replay contents and sampling RNG, the fixed store's RNG and torch's
  CPU/CUDA RNG states; replay snapshots are written atomically (RD-04). GPU kernels are not bitwise reproducible
  across machines; the same procedure is used for every condition.
- Budget: Seekers 60 cycles (30, then resume to 60), Hiders 30 cycles; kept checkpoints every 10 cycles; development
  curves on 40 fixed development rounds; final test on 200 evaluation rounds on training and held-out maps, greedy and
  sampled; unseen-map tracking from the same checkpoints; paired analysis by training seed and round seed.

## Compute and schedule

- Measured: A5000 single-actor cycle ~115 s at 450 steps -> ~190 s at 750 steps (estimate); Gavin's 2x A6000 finished
  the iteration-1 vanilla jobs faster than the A5000 (to be measured per cycle).
- World models: 4 x 18k updates at ~2 updates/s = ~2.5 h each; on the A6000 machine if its RAM allows two at ~17 GB,
  else one at a time; the A5000 is busy with iteration 1 until ~21:00.
- Comparison: 6 Seekers x 60 x ~190 s + 6 Hiders x 30 x ~190 s = ~29 GPU-hours; ~10 h on three GPUs.
- Iteration 1 (current game) is completed and reported separately; nothing from it enters the redesign runs.
- Order (Kevin, 2026-12-08, 14:45; revised 15:05): all four world models train at once on the A6000 machine, ours
  first (two at a time, one per GPU); then the ours Seekers there and the ours Hiders on the A5000. The vanilla (VR)
  policy jobs are `held` until Kevin releases them after a first round of analysis of ours (`redesign.sh release VR`);
  their world models are then ready, so phase 2 is policy training only. The vanilla recipe, budget, data and seeds
  are the ones fixed in this plan before any ours result exists; if the first analysis leads to a recipe change, ours
  is retrained under it too, so the two families stay comparable.
- Go-ahead (Kevin, 2026-12-08 ~17:30, before any redesign result): run everything without waiting; the vanilla jobs
  are released on both machines right after setup (`redesign.sh release VR`), recipe and budget unchanged.
- Hiders to 60 cycles (Kevin, 2026-12-08 22:40, before any redesign test result): every Hider resumes from its
  cycle-30 snapshot to 60 cycles like the Seekers, and its final tests move to 60 cycles (30-cycle jobs keep their
  learning curves). GR Hider seed 2 and VR Hider seeds 0-2 run on the A6000 machine, GR seeds 0-1 on the A5000
  (`scripts/camgame/extend_hiders_r1.py`, run once on each machine). Our Hider seed 0 had already started its 30-cycle
  test evaluation; that file is not used.
- Ablations and scripted reference (Kevin, 2026-12-08 23:10, before any redesign test result): one training seed
  (10) per family, 60 cycles, on the A6000 machine after its main jobs: the Seeker without the coverage bonus (nocov)
  and the Hider without the exposure penalty (nopen; the exposure head still trains). Tests on the same 200 starts, in
  `runs/camgame/eval/matched_<fam>_c60_abl<kind>/` (`scripts/camgame/add_ablations_r1.py`, run once per machine).
  Deferred by Kevin (23:15, "no ablations yet"): the jobs exist in this machine's manifest as `held` and are not
  sent to the A6000 machine; to run them later, apply the script there and release them.
  Scripted medium vs scripted medium on the same test starts as a reference row, for both games
  (`runs/camgame/eval/scripted_ref_{iter1,r1}/`).
- Everything to 120 cycles (Kevin, 2026-12-08 23:20, before any redesign test result): every main run (both roles,
  both families, seeds 0-2) resumes from its cycle-60 snapshot to 120 cycles on the machine that holds it
  (`scripts/camgame/extend_120_r1.py`, run once per machine after `extend_hiders_r1.py`). Tests at both 60 cycles
  (interim analysis, run as results arrive) and 120 cycles (final). Runners start 120-cycle jobs only after every 30-
  and 60-cycle job they can run.
- Results relay (Kevin, 15:05): the A6000 machine publishes every finished job, every new evaluation and its status as
  assets of a draft release of Kevin's private repository (`scripts/camgame/transfer/gh_relay.py publish`); Kevin's
  machine fetches, verifies (sha256 in the asset label) and unpacks them (`gh_relay.py fetch`), so its runner starts
  the Hider jobs as soon as their world model arrives.

## Not adopted

- RD-11 (authenticate the transfer bundle; restricted unpickling): the bundle moves between two team members'
  workstations and its SHA-256 is published separately on the runbook page; recorded as a limitation.

## Risks

- The Hider still may not learn (unforeseeable tags); the redesign raises tags per round but not the Hider's view.
- Open maps make tags easier for the Seeker; the scripted Hider may be too weak an opponent for interesting play.
- 750-step rounds raise host memory (replay) by 1.67x per round: own-replay capacity 75k steps = 100 rounds.
