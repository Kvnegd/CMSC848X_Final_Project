# Lab workstation runbook (2× RTX A6000, no scheduler)

How to run Stage 1 and Stage 2 on the lab machine so that runs survive SSH disconnects, can be watched and stopped safely, and can always be traced back to the exact code that produced them. AGENTS.md §10.1 is the short version.

Every command runs from the repository root. All launchers accept `DRY_RUN=1`, which prints what they would start and starts nothing.

## 1. One-time setup

```bash
git clone git@github.com:gcrisolo/cmsc848x-hide-and-seek.git ~/hide-and-seek
cd ~/hide-and-seek
git fetch --tags
git checkout env-v3                 # Stage 1 must run from the frozen tag (the launcher refuses otherwise)
pixi install                        # about 5 GB in .pixi/envs/default
pixi run check-torch                # expect: torch 2.4.1, cuda True, numpy 1.23.5, gym 0.22.0
nvidia-smi                          # both A6000s idle?
```

**Make sure logging out does not kill detached runs.** Runs are started with `setsid nohup`, which survives an SSH disconnect. But if systemd-logind is configured with `KillUserProcesses=yes`, it kills every process of a user when their last session ends, detached or not. Check once:

```bash
loginctl show-user "$USER" -p KillUserProcesses           # KillUserProcesses=no is safe
loginctl show-user "$USER" -p Linger                      # Linger=yes is also safe
grep -i '^KillUserProcesses' /etc/systemd/logind.conf /etc/systemd/logind.conf.d/*.conf 2>/dev/null
```

- If `KillUserProcesses=no` (the default on Ubuntu; older systemd may not print the property, then check the config files), or `Linger=yes`, you are fine.
- Otherwise run `loginctl enable-linger "$USER"`. If that needs root, ask the machine's admin. tmux does not help here: the same rule kills tmux servers.

A quick live test: start the smoke run in section 7, log out completely, log back in, and check that `status.sh` still shows it `running`.

## 2. Measure throughput and choose the seed count

```bash
pixi run python scripts/budget.py measure --tag a6000 --device cuda:0
pixi run python scripts/budget.py project --measurement runs/budget/measure_a6000.json --local-gpus 2 --local-gpu-mem 48
```

`measure` times the real agent (learner updates/s, world-model-only updates/s, env steps/s, peak GPU memory) and takes a few minutes. The plan assumed the A6000 is about 2× the RTX 4070 (3.25 updates/s), which gives about 7.6 h per 500k-step run with 2 runs per GPU and about 23 h of wall-clock for 12 Stage 1 runs. If the projection says 3 seeds do not fit, launch with `SEEDS="0 1"`.

## 3. Launch Stage 1 (Dreamer)

```bash
DRY_RUN=1 bash scripts/lab/launch_stage1.sh     # read the plan: 12 runs, seed 0 first
bash scripts/lab/launch_stage1.sh               # start the detached queue
```

- Runs: `ours`, `dv3` × `seeker`, `hider` × seeds 0, 1, 2, each 500k env steps, into `runs/s1/<method>/<role>/s<seed>`.
- 4 slots, 2 per GPU (`CUDA_VISIBLE_DEVICES` pins each run). The first wave is seed 0 of both methods and both roles, so Stage 2 can start as early as possible. Later runs start as slots free up.
- The queue itself is a detached process in `runs/s1/_queue` (its log is `runs/s1/_queue/train.log`).
- **Re-run safe.** Running the launcher again skips finished runs (`gen0_<role>.pt` present) and live runs, and restarts dead unfinished runs; NM512 resumes from `latest.pt`.
- **Freeze guard.** It refuses unless `HEAD` is the `env-v3` commit and tracked files are unmodified, and it re-checks before every queued launch, so a later `git checkout` cannot leak into queued runs. `FORCE=1` overrides; the override is written into each run's `run_meta.json`.
- Knobs (environment variables): `GPUS` ("0 1"), `RUNS_PER_GPU` (2), `SEEDS` ("0 1 2"), `METHODS` ("ours dv3"), `ROLES`, `EXTRA_ARGS` (extra NM512 flags), `QUEUE_POLL_S` (60).

## 4. Launch the PPO baseline (CPU)

```bash
DRY_RUN=1 bash scripts/lab/launch_ppo.sh
bash scripts/lab/launch_ppo.sh
```

Six runs (`seeker`, `hider` × 3 seeds), 1M env steps each on the CPU with 4 threads, at most 3 at a time, into `runs/s1/ppo/<role>/s<seed>`. PPO has no resume, so a dead run restarts from step 0. Knobs: `PPO_PARALLEL` (3), `PPO_STEPS`, `PPO_THREADS` (4), `SEEDS`.

## 5. Watch

```bash
bash scripts/lab/status.sh                # every run: state, env step, log age, GPU MiB, GPU slot, last log line
bash scripts/lab/status.sh s1/ours        # only runs whose name starts with s1/ours
tail -f runs/s1/ours/seeker/s0/train.log
pixi run tensorboard --logdir runs/s1 --port 6006 --bind_all
```

States: `running`, `finished` (exit code 0), `exitN` (failed with code N), `dead` (the process is gone without an exit code, e.g. after a reboot or an OOM kill). A log age of more than about 10 minutes on a `running` run means it is stuck.

## 6. Stop, resume, recover

```bash
bash scripts/lab/stop_run.sh s1/ours/seeker/s0     # asks you to type the run name again
bash scripts/lab/stop_run.sh s1/_queue             # stop the queue; running runs keep going
```

- `stop_run.sh` is the only supported way to stop a run. It sends SIGTERM to the run's process group and SIGKILL after 60 s (`STOP_GRACE_S`). Never `kill` PIDs by hand from `nvidia-smi`: the packed partner run on the same GPU is a different process.
- **Resume:** run the same launcher again. Stopped, failed and dead Dreamer runs continue from `latest.pt`; finished runs are skipped.
- **After a reboot:** every run shows `dead`; run `launch_stage1.sh` (and `launch_ppo.sh`) again.
- **GPU out of memory:** set `RUNS_PER_GPU=1` and re-run the launcher. Peak memory was 3.6 GB per run on the RTX 4070, so this should not happen on 48 GB cards.
- **Never point two runs at the same logdir.** The launchers refuse a logdir whose `run.pid` is alive.

## 7. Smoke test of the launcher (5 minutes, CPU)

```bash
FORCE=1 RUNS=$PWD/runs/lab_smoke GPUS=cpu RUNS_PER_GPU=1 SEEDS=0 METHODS=ours ROLES=seeker \
  EXTRA_CONFIGS=smoke_tiny bash scripts/lab/launch_stage1.sh
RUNS=$PWD/runs/lab_smoke bash scripts/lab/status.sh
```

It starts one tiny CPU run in the background; it finishes within a few minutes and shows `finished`. Delete `runs/lab_smoke` afterwards.

## 8. Stage 2 (self-play)

Stage 2 needs the Stage 1 `gen0_seeker.pt` and `gen0_hider.pt` of the same method and seed, and the Stage 2 code, which lives on a later branch than `env-v3` (`prelaunch/dec4-stage2`, until it is merged). Run it from a **second worktree** so the Stage 1 checkout stays on the tag, and point it at the same `runs/` directory:

```bash
git worktree add ../hide-and-seek-s2 prelaunch/dec4-stage2
cd ../hide-and-seek-s2 && pixi install
RUNS=~/hide-and-seek/runs DRY_RUN=1 bash scripts/lab/run_stage2_chain.sh ours 0
RUNS=~/hide-and-seek/runs GPU=1 bash scripts/lab/run_stage2_chain.sh ours 0
```

- One chain per (method, seed): 8 phases (Hider, Seeker, …) of 100k env steps each, strictly in order, in one detached process (`runs/s2/<method>/s<seed>/_chain`). `GPU` picks the card; a chain is one run, so it packs with one other run on that GPU. Pass a third argument for fewer phases (the 4-phase fallback: `... run_stage2_chain.sh ours 0 4`).
- Generations collect in `runs/s2/<method>/s<seed>/gens/`; cross-play JSONs go to `.../eval/` (one per new generation, the full matrix at the end, 200 episodes per cell).
- **Resume:** a failed phase stops the chain; run the same command again and it continues at the first missing generation (that phase resumes from its `latest.pt` if it has one). Finished phases and existing cross-play files are skipped.
- **Freeze guard:** the chain refuses to start, and re-checks before every phase, if `hideseek/env` differs from `env-v3` (`FORCE=1` overrides; recorded in `run_meta.json`).
- `status.sh s2/` shows the chain and each phase; `stop_run.sh s2/ours/s0/_chain` stops the chain (stopping a phase name stops the whole chain too).
- Test it in about 4 minutes on the CPU: `pixi run pytest -q -m slow tests/test_selfplay.py`.

## 9. Traceability

- Each run writes `<logdir>/run_meta.json` once: commit, exact tag, branch, dirty flag, whether `hideseek/env` matches `env-v3`, `FORCE` override, method, role, seed, the full config, hostname, GPU, `CUDA_VISIBLE_DEVICES`, start time, `init_from`, and the opponent (with the pool's checkpoint files for `pool:` opponents). A resume appends one line to `run_meta_resumes.jsonl` instead of overwriting it.
- `launch_cmd.txt` holds the exact command, and `slot` holds the GPU it ran on.
- Numbered checkpoints (`ckpt_<step>.pt`, `gen<k>_<role>.pt`) are never overwritten; `latest.pt` is the resume point.
- An evaluation JSON written by `hideseek.eval.evaluate` for a `dreamer:` or `ppo:` checkpoint embeds that checkpoint's `run_meta.json`.
- Report numbers only from `eval/*.json` files (AGENTS.md §11).

## 10. Back up `runs/` off the machine

Checkpoints are about 150 MB each and the lab disk is a single point of failure. Copy `runs/` to another machine at least once a day and after every Stage 2 phase. Run this **from the backup machine** (a laptop or a lab server with space), so the lab box needs no credentials:

```bash
rsync -a --partial --info=progress2 \
  --exclude 'train_eps/' --exclude 'eval_eps/' \
  <user>@<lab-host>:~/hide-and-seek/runs/ ~/hide-and-seek-backup/runs/
```

- `rsync -a` copies only what changed, so repeated runs are fast. It never deletes anything on the backup side (no `--delete`).
- The excluded replay folders (`train_eps/`, `eval_eps/`) are needed only to resume a run on the lab box itself. Drop the two `--exclude` flags for a full copy that can resume elsewhere.
- What must survive: every `gen*_*.pt`, `ckpt_*.pt`, `latest.pt`, `run_meta.json`, `metrics.jsonl`, `train.log` and every `eval/*.json`.
- Check a backup: `ls ~/hide-and-seek-backup/runs/s1/*/*/s*/gen0_*.pt`.
