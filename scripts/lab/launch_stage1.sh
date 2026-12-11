#!/usr/bin/env bash
# Stage 1 Dreamer runs on the lab workstation (docs/LAB_RUNBOOK.md): {ours, dv3} x {seeker, hider} x SEEDS.
#
#   DRY_RUN=1 bash scripts/lab/launch_stage1.sh     # print the queue, start nothing
#   bash scripts/lab/launch_stage1.sh               # start the detached queue (safe to re-run)
#
# Order: seed 0 of ours and dv3 for both roles first, then seed 1, then seed 2, each started as soon as a
# GPU slot frees up (RUNS_PER_GPU per GPU in GPUS). One logdir per run: runs/s1/<method>/<role>/s<seed>.
# A run is finished when <logdir>/gen0_<role>.pt exists (written by --save_gen at the end); finished runs are
# skipped, a dead unfinished run is started again and NM512 resumes from latest.pt. Refuses to start unless
# HEAD is the env-v3 commit with a clean tree (FORCE=1 overrides; recorded in run_meta.json), and re-checks
# before every queued launch.
#
# Environment: GPUS ("0 1"), RUNS_PER_GPU (2), SEEDS ("0 1 2"), METHODS ("ours dv3"), ROLES ("seeker hider"),
#   EXTRA_CONFIGS (extra NM512 config blocks, e.g. "smoke_tiny" for a test), EXTRA_ARGS (extra NM512 flags),
#   RUNS (runs/), FORCE, DRY_RUN, QUEUE_POLL_S (60).
source "$(dirname "$0")/common.sh"

GPUS="${GPUS:-0 1}"
RUNS_PER_GPU="${RUNS_PER_GPU:-2}"
SEEDS="${SEEDS:-0 1 2}"
METHODS="${METHODS:-ours dv3}"
ROLES="${ROLES:-seeker hider}"
EXTRA_CONFIGS="${EXTRA_CONFIGS:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
FORCE="${FORCE:-0}"

check_freeze

slots=()
for k in $(seq "$RUNS_PER_GPU"); do for g in $GPUS; do slots+=("$g"); done; done

spec="$(mktemp)"
trap 'rm -f "$spec"' EXIT
for seed in $SEEDS; do
  for method in $METHODS; do
    for role in $ROLES; do
      logdir="$RUNS/s1/$method/$role/s$seed"
      cmd="export CUDA_VISIBLE_DEVICES=\$( [[ \$SLOT == cpu ]] || echo \$SLOT ) HIDESEEK_METHOD=$method HIDESEEK_FORCE=$FORCE;"
      cmd+=" exec $PY dreamer/nm512/dreamer.py --configs hideseek $method $EXTRA_CONFIGS --task hideseek_$role"
      cmd+=" --seed $seed --logdir $logdir --save_gen gen0_$role $EXTRA_ARGS"
      printf '%s\t%s\t%s\n' "$logdir" "gen0_$role.pt" "$cmd" >> "$spec"
    done
  done
done

RECHECK=freeze start_queue "s1/_queue" "${slots[*]}" "$spec"
