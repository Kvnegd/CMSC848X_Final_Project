# Phase 1 Handoff: Hide-and-Seek Scaffold

CMSC 848X · `gcrisolo/cmsc848x-hide-and-seek` · branch `scaffold/phase1` · 26 Nov 2026

---

## 1. TL;DR (Phase 1 Scaffold Complete)

The Phase 1 scaffold is built, tested and pushed on `scaffold/phase1`. Everything below runs on Windows, macOS or Linux, and on CPU only; an NVIDIA GPU is needed only for full training runs.

- **Tests:** `pixi run pytest -q` passes 121 of 121 tests, with 0 skipped. Three slower tests (speed and bot benchmarks) run with `-m slow` and also pass.
- **Environment:** a pure-NumPy 2D arena (`hideseek/env/`) with three wall presets, cone + ring + line-of-sight perception and two-stage tagging. It runs at about **34,000 joint steps/s** on one CPU core, against a 10,000 target.
- **Scripted opponents:** a Seeker bot and a Hider bot that see only a `BotView` (their own observation, own pose and the static map). A test replaces the simulator's state with objects that raise on access while the bots decide.
- **DreamerV3:** NM512/dreamerv3-torch is vendored at `6ef8646` and patched at 9 documented points (`dreamer/nm512/PATCHES.md`). It supports `dv3` (vanilla, with a detached opponent probe) and `ours` (the occlusion-aware OpponentHead trained into the world model).
- **PPO baseline:** asymmetric LSTM-PPO (`baselines/ppo_lstm_asym.py`). The actor sees only the 28-dim public observation; the critic also sees the 16-dim privileged state.
- **Leakage guard:** privileged `priv_*` data never reaches the encoder, decoder, actor, PPO actor or bots. Tests prove it with NaN-invariance, gradient checks, forward hooks and evaluation with the opponent head deleted.
- **Evaluation:** a batched evaluator over a fixed 300-episode list, the paper metrics, and a Stage 2 cross-play matrix (`hideseek/eval/`).
- **CPU-only support:** the `debug_cpu` and `smoke_tiny` configs and the whole test suite run with no GPU visible (`CUDA_VISIBLE_DEVICES=""`).

**Quickstart**

```bash
git checkout scaffold/phase1
pixi install
pixi run pytest -q
pixi run python scripts/viz/preview_env.py
```

The last command writes `scratch/out/preview_env.png`, shown in section 5. For a full end-to-end check, run `bash scripts/smoke_test.sh` (about 7 minutes on a laptop; `QUICK=1` skips the slow tests and takes about 6).

---

## 2. Next Steps & How the Team Can Take Over

All of the items below can be done locally on Windows, macOS or Linux, on CPU. Hyeontae, Kevin and Suhani can each claim one or more packages. `AGENTS.md` (identical to `CLAUDE.md`) is the spec; read sections 0, 6 and 11 before writing code.

### A. Visualizations (`scripts/viz/`)

- **`scripts/viz/render.py`**: rollout frames and GIFs.
  - Reuse the drawing helpers in `scripts/viz/preview_env.py` (arena, wall-clipped cones, rings, lidar).
  - Use matplotlib with `matplotlib.use("Agg")` so it works on headless cluster nodes.
  - Never import it from `hideseek/env/core.py` (core import rule, AGENTS.md §11).
- **`scripts/viz/minds_eye.py`**: the flagship qualitative figure (AGENTS.md §8). Each frame has three panels:
  - (a) ground truth
  - (b) the Seeker's view: cone, ring, and the opponent only if visible
  - (c) the imagined opponent: a heatmap of 64 OpponentHead decodes from posterior samples, plus the 15-step prior-rollout cloud
  - `hideseek/eval/evaluate.py` already exposes what this needs: `DreamerBatch` keeps each step's latent, `probe()` decodes the head, and `imagination()` rolls the prior forward.
  - Train a `smoke_tiny` checkpoint on CPU to develop against, then swap in a real checkpoint.

### B. Operational scripts (§12): done in this hand-off, so these need review rather than writing

- **`debug_cpu` checks:** all four method × role combinations train, evaluate and checkpoint on CPU with CUDA hidden.
- **`scripts/smoke_test.sh`:** a one-command check covering pytest, the NM512 command line for all four combinations, a warm start, PPO, and evaluator and cross-play JSON.
- **Zaratan SLURM templates in `scripts/slurm/`:**
  - Copy `cluster.env.example` to `cluster.env` and fill in the account and scratch path.
  - `DRY_RUN=1` previews every `sbatch` command without submitting.
- Patch 9 (`dv3_pc`, the privileged critic) stays deferred until the Nov 30 gate.

### C. Remaining code: Stage 2 self-play (`hideseek/selfplay/`)

Stage 2 jobs are templated but cannot run until this exists (AGENTS.md §9):

- `FrozenDreamerPolicy`: a frozen opponent with its own latent state per env.
- An opponent pool behind `opponent: pool:<dir>`: 50% latest generation, 30% older generations, 20% scripted bot.
- The 5k world-model-only warm-up updates per phase.

Until then, a Stage 2 phase fails within seconds instead of using GPU time.

### D. Conference paper & slides (due Dec 8–10)

- A 4–8 page Overleaf report skeleton: problem framing, environment diagram, method (OpponentHead, burn-in mask, probe vs grad), baselines table, ablations (`aux_input: stoch`, `align_episode_starts`) and a Stage 2 cross-play figure.
- A presentation deck skeleton with the same structure.
- Tables should be built only from `runs/<...>/eval/*.json` (AGENTS.md §11: never from memory or TensorBoard screenshots). The JSON layout is fixed (`results.{mode,sample}.overall` and `per_preset`), so table scripts can be written now against `smoke_tiny` outputs.
- Wording rules from AGENTS.md §1 and §9: the head *encourages* an informative latent, and posterior collapse is *measured*, not prevented. Self-play "limits within-phase opponent drift".

### When local work is ready

Ping Gavin to launch the full runs on Zaratan A100s:

- **Stage 1:** 500k steps × 3 seeds × 2 roles for `ppo`, `dv3` and `ours`, via `scripts/slurm/submit_stage1.sh`.
- **Stage 2:** 8-phase alternating self-play chains for `ours` and `dv3`, 2 seeds each, via `scripts/slurm/submit_stage2_chain.sh`, once part C lands.

---

## 3. Key Technical Decisions & Why We Made Them

### Environment & kinematics

- **Pure-NumPy core with zero framework imports.** `hideseek/env/{core,constants,geometry,presets,perception}.py` import only the standard library and NumPy. `tests/test_core_imports.py` enforces this both by reading the source and by importing the core in a fresh interpreter. Why:
  - raw throughput
  - one deterministic physics engine shared by every adapter (Gymnasium, NM512, single-agent, self-play)
  - no route for privileged state to leak through framework hooks
  - identical behaviour on headless cluster nodes, with no X11, OpenGL or GUI dependencies
- **`Discrete(9)` actions with a 45°/step heading slew.** Agents move in the commanded compass direction at once, at full speed; diagonals are normalized. The heading only orients the vision cone and turns at most 45° per step, so turning around takes four steps. That makes field of view a resource the policy has to manage.
- **Speed randomization as a duty cycle.** Actions have a fixed speed, so the bots' per-episode speed scale s ∈ [0.9, 1.0] is applied by turning a moving action into STAY with probability 1 − s. The scale never exceeds a role's maximum speed.
- Other conventions the tests pin are recorded in AGENTS.md §3.11:
  - The phase of a step is set by `t` before the step.
  - `ego_vel` is the velocity after collisions.
  - The cooldown counts down at the start of each step.
  - The ±0.02 visibility reward also applies on tag steps.
  - `priv_state` always lists the Seeker first.

### Occlusion-aware world model (OpponentHead)

- **Head:** a 2-layer MLP (Linear → LayerNorm → SiLU → Linear) predicts the opponent's normalized position from the RSSM model state m_t = [h_t, z_t]. The last layer is zero-initialized, so the head starts as a no-op.
- **Loss:** an occlusion-weighted MSE. Occluded steps count double: w_t = mask_t · (1 + occluded_t). In `ours` it is added to the world-model loss with β_aux = 5.
- **16-step burn-in mask:** NM512 samples replay chunks at random offsets and resets the latent at the start of each chunk. For the first steps, h_t has not yet integrated any history, so supervising it there produces noisy gradients that reward guessing. The mask zeroes the loss until 16 steps after the last episode or chunk start.
- **`probe` vs `grad` modes:**
  - In `dv3` the head trains on a detached feature (probe). It measures how much opponent information vanilla DreamerV3 already carries without changing the model.
  - In `ours` the gradient flows into the RSSM (grad).
  - Both are logged identically (`aux_rmse_occ_m`, `aux_rmse_vis_m`), so the localization RMSE comparison is apples to apples.

### Zero-leakage guarantee

- Privileged keys are always prefixed `priv_`, never `log_`, because NM512 drops `log_*` keys from replay.
- The encoder and decoder use an explicit allow-list of the 8 public keys and assert on any `priv_` key.
- Evaluation environments strip every `priv_*` key.
- `tests/test_leakage.py` checks:
  - greedy actions are identical when privileged inputs are replaced by NaN
  - evaluation still runs after `heads['opponent']` is deleted
  - the policy path never calls the head
  - the PPO actor never receives the 16-dim privileged state (forward hooks, NaN-invariance and a zero gradient)

### Stage 2 warm-starting (Patch 8)

- **`init_from`:** loads model weights only from a checkpoint, with a fresh optimizer and step counter. If the logdir already has a `latest.pt`, a normal resume takes priority.
- **`prefill_policy: agent`:** fills the new phase's replay with the loaded policy instead of random actions.
- **`ckpt_every`:** periodic `ckpt_{step}.pt` snapshots.
- **`save_gen`:** writes `gen{k}_{role}.pt` at the end of a run.
- Together these let each alternating self-play phase start from the previous generation, in a fresh logdir, while the world model adapts to the new opponent distribution. `tests/test_warm_start.py` checks identical weights, empty optimizer state and zeroed counters.

### CPU compatibility (Patch 10)

Upstream NM512 built the encoder and decoder MLPs with a hard-coded `device="cuda"` default, so even `device: cpu` needed an NVIDIA GPU. Patch 10 passes `config.device` through. `debug_cpu`, `smoke_tiny` and all tests now run with `CUDA_VISIBLE_DEVICES=""`.

### Medium HiderBot v1 → v2

- **Problem:** a 50-seed study (`scripts/bot_occlusion.py`, medium Seeker vs medium Hider) found that v1 Hiders mostly camped near their spawn. After the Seeker first found them, they stayed in its line of sight 85% of the time.
  - That threatens the thesis. If the opponent is rarely hidden after contact, the OpponentHead gets little occluded supervision, and memoryless or short-horizon policies (`dv3`, `ppo`) can match `ours` just by chasing line of sight.
- **v2 changes** (still BotView-only, with the existing bot benchmarks intact):
  - **8-step prep scan:** while the Seeker is frozen and blind, the Hider walks a small octagon to sweep its cone over all headings and locate the Seeker.
  - **Robust, path-distance-weighted cover:** a cell is scored by how many probe points around the Seeker have no line of sight to it, plus the Seeker's A* path length to it. Cells the Seeker could reach first are penalized.
  - **Re-hiding:** whenever the Hider sees that the Seeker has line of sight to it, it re-plans for cover at once.
- The numbers are in section 6, Step 6.

---

## 4. Annotated Project Structure

```text
cmsc848x-hide-and-seek/
├── AGENTS.md / CLAUDE.md       # the spec (identical files); read §0, §6, §11 before coding
├── pixi.toml / pixi.lock       # the only environment definition (Python 3.10, pinned deps, tasks)
├── pytest.ini                  # `pytest -q` skips slow tests; `-m slow` runs only them
├── hideseek/                   # our package
│   ├── env/
│   │   ├── constants.py        # every number from AGENTS.md §3 (arena, speeds, cones, rewards, obs layout)
│   │   ├── geometry.py         # AABB walls, axis-separated disc collision, slab-test ray caster
│   │   ├── presets.py          # wall presets A/B/C + cached A* occupancy grids
│   │   ├── perception.py       # cone + line-of-sight, or proximity ring
│   │   ├── core.py             # HideSeekCore: joint 2-agent sim; public obs only, privileged() on request
│   │   └── adapters/
│   │       ├── single_agent.py # one learner vs an opponent policy (scripted/random/factory)
│   │       ├── gymnasium_env.py# Gymnasium API for PPO: obs28, privileged data in info
│   │       └── nm512_env.py    # old-gym dict API for NM512; strip_privileged() for eval
│   ├── bots/
│   │   ├── view.py             # BotView: the ONLY thing a bot receives
│   │   ├── astar.py            # grid A*, Dijkstra fields, path following
│   │   ├── common.py           # difficulty ranges, duty-cycle noise, vectorized line of sight
│   │   ├── seeker_bot.py       # frontier search + intercept
│   │   └── hider_bot.py        # v2: prep scan, robust cover, re-hiding
│   └── eval/
│       ├── metrics.py          # EpisodeRecord + aggregate(): rates, tag times, occlusion, RMSEs
│       ├── evaluate.py         # batched evaluator, fixed 300-episode list, JSON output
│       └── crossplay.py        # Stage 2 generation x generation matrix
├── dreamer/
│   ├── hideseek_suite.py       # make_env + load_config glue for task hideseek_<role>
│   └── nm512/                  # vendored NM512/dreamerv3-torch @ 6ef8646 (MIT)
│       └── PATCHES.md          # every edit, by patch point (each marked HIDESEEK PATCH in code)
├── baselines/
│   └── ppo_lstm_asym.py        # asymmetric LSTM-PPO: actor obs28, critic obs28 + priv_state16
├── configs/
│   └── hideseek.yaml           # NM512 blocks: hideseek, ours, dv3, dv3_pc, debug_cpu, smoke_tiny, smoke_gpu
├── scripts/
│   ├── smoke_test.sh           # one-command CPU end-to-end check
│   ├── budget.py               # measure throughput; project Stage 1/2 GPU-hours
│   ├── bot_occlusion.py        # scripted-matchup occlusion study (writes runs/analysis/)
│   ├── viz/preview_env.py      # headless preview figure (section 5)
│   └── slurm/                  # Zaratan templates: Stage 1 array, PPO, Stage 2 chains (+ cluster.env.example)
├── tests/                      # 121 fast + 3 slow tests (geometry ... leakage, eval, warm start)
├── docs/
│   ├── PHASE1_HANDOFF.md       # this document
│   └── assets/preview_env.png  # preview figure
├── runs/                       # git-ignored: logdirs, checkpoints, eval JSON
└── scratch/                    # git-ignored: personal scratch space and figure output
```

---

## 5. Environment & Rollout Preview

![Preview of presets A, B and C with a Medium Seeker vs Medium Hider rollout in each](assets/preview_env.png)

*Red is the Seeker (90° cone, 2 m ring) and blue is the Hider (135° cone, 3.5 m ring).*

- **Top row:** presets A (two L-corners), B (centre divider with a doorway) and C (corner room with two doors) at a seeded spawn. It shows the 16 lidar beams, the proximity rings (dashed) and vision cones that are ray-cast and clipped by walls; in B, the Seeker's cone passes through the doorway.
- **Middle row:** one Medium Seeker vs Medium Hider (v2) rollout per preset.
  - Trajectories darken over time, and hollow markers show steps where the Hider was hidden from the Seeker.
  - The star marks tag 1, after which the Hider bursts at 1.4 m/s for three steps.
  - The cross marks tag 2, the capture.
- **Bottom row:** the timeline of each rollout: centre distance (with the 1 m tag radius dotted), when each agent sees the other, the grey prep phase, and tag events (orange = tag 1, red = tag 2).

---

## 6. Detailed Step-by-Step Build Summary

All throughput numbers were measured on an RTX 4070 Laptop GPU (8 GB) and one CPU core. A100 figures are projections.

### Step 1: environment workflow on pixi (`9d4d7b6`)

- `pixi.toml` + `pixi.lock` for linux-64, win-64 and osx-arm64. Python 3.10 comes from conda-forge.
- NM512's exact pins come from PyPI: torch 2.4.1 (CUDA 12.1 wheels), numpy 1.23.5 and gym 0.22.0.
- Later additions: pytest, gymnasium 1.4.0 (adapters only) and matplotlib 3.10.9 (figures only).
- Zaratan notes: clone into course scratch (the environment is about 5 GB) and set `PIXI_CACHE_DIR` there.

### Step 2: pure-NumPy environment core (`254a74c`)

- Constants, geometry, presets, perception and `HideSeekCore`, exactly per AGENTS.md §3.
- **55 tests:** geometry against a brute-force ray caster, no wall penetration on random walks, every perception flag, the tag-1 → tag-2 script, seeding, observation ranges and masking.
- About **34,000 joint steps/s** on one core.

### Step 3: scripted bots and adapters (`0837d15`)

- BotView, A*, the SeekerBot and HiderBot (v1), easy/medium/hard difficulties, and the single-agent, Gymnasium and NM512 adapters.
- **83 tests + 3 slow tests.**
- Over 200 episodes, the medium Seeker catches a random-walk Hider 96.5% of the time; a random Seeker catches it 2% of the time.

### Step 4: DreamerV3 vendored and patched (`221f53b`, `6f6d207`)

- Pristine vendor commit, then patch points 1–8: image guards, the `hideseek` suite and config merge, the OpponentHead registered before the optimizer, the weighted aux loss with burn-in, `priv_` assertions, `align_episode_starts`, and warm-start and checkpoint support.
- `test_aux_head` and `test_leakage` were added: **105 passed, 1 skipped** (PPO did not exist yet).

### Step 5: GPU smoke, budget and preview (`edb601f`)

- **`smoke_gpu` run (`ours` Seeker):** 8.5k env steps in 11.4 min. It wrote `ckpt_*.pt` and `gen0_seeker.pt`, and `aux_rmse_occ_m` fell from 5.5 m to about 1.6–2.3 m.
- **Warm start:** loaded weights only. The step counter restarted at 0, and the first model loss was 1.8 against 9.6 from scratch.
- **Measured on the 4070 (`scripts/budget.py measure`):**
  - **3.25 Dreamer learner updates/s** (3.7 with `torch.compile`)
  - 6.3 world-model-only updates/s
  - about 1,350–1,560 env steps/s with the policy
  - **3.6 GB VRAM** peak
  - About 61% GPU utilization: NM512's Python time-step loops leave the GPU partly idle.

### Step 6: final scaffold (`7ef6cae`)

- **Patch 10:** CPU device support.
- **Asymmetric LSTM-PPO:** 20k-step smoke run per role at **about 1,140 env steps/s**. PPO is limited by the scripted opponent, not the GPU.
- **Evaluation suite:** metrics, evaluator and cross-play, with JSON output.
- **HiderBot v2.**
- **Tests:** 121 passed, **0 skipped**.

**Medium HiderBot v1 vs v2** (`scripts/bot_occlusion.py`, medium Seeker, the same 50 seeds; the survival row is the 200-episode slow benchmark):

| Metric | v1 | v2 |
|---|---|---|
| Median per-episode pursuit occlusion | 0.31 | 0.47 |
| Occlusion after first contact | 0.15 | 0.27 |
| Occlusion onsets per episode | 3.1 | 3.5 |
| Medium Seeker capture rate | 0.76 | 0.60 |
| Hider survival vs medium Seeker (200 episodes) | 0.758 | 0.836 |

The Seeker is 15% faster, so after-contact occlusion stays modest. Report `occlusion_after_contact_fraction` and `occlusion_onsets_per_episode` next to pooled occlusion.

**A100 budget projection** (`scripts/budget.py project`). It assumes an A100 learns 2× faster than the 4070 (1.5× → about 95 GPU-hours, 2.5× → about 58) and that two packed runs each keep 70% of solo speed. Re-measure on Zaratan with `budget.py measure`.

| | GPU-hours | Notes |
|---|---|---|
| Stage 1 Dreamer (`dv3` + `ours`, 12 runs) | ~47 | ~5.5 h per 500k-step run, 2 runs packed per A100 |
| Stage 1 PPO (6 runs) | <0.2 | ~7 min per run |
| Stage 2 (4 chains × 8 phases) | ~26 | each chain is sequential, ≥ ~13 h wall-clock |
| **Total** | **~73** | ~18 h wall-clock on 4 A100s |

### Step 7: §12 operational close-out (`b64de25`)

- **CPU checks:** `debug_cpu` verification for `dv3` (Seeker and Hider) and `ours` (Hider), on CPU with CUDA hidden. `ours` Seeker was already checked in step 6.
- **`scripts/smoke_test.sh`** with a tiny `smoke_tiny` config. It passes end to end in about 6 minutes with `QUICK=1`.
- **Zaratan SLURM templates:** a Stage 1 array (6 tasks × 2 packed runs), a PPO job, and Stage 2 phase chains with `afterok` dependencies, all with `DRY_RUN=1` previews.
