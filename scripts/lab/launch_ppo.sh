#!/usr/bin/env bash
# Stage 1 PPO baseline runs on the lab CPU (docs/LAB_RUNBOOK.md): ppo x {seeker, hider} x SEEDS, at most
# PPO_PARALLEL (3) at a time, PPO_STEPS (1,000,000) env steps each, OMP_NUM_THREADS=PPO_THREADS (4) per run.
#
#   DRY_RUN=1 bash scripts/lab/launch_ppo.sh     # print the queue, start nothing
#   bash scripts/lab/launch_ppo.sh               # start the detached queue (safe to re-run)
#
# Logdirs runs/s1/ppo/<role>/s<seed>; finished when ppo_final.pt exists. PPO has no resume: a dead unfinished
# run restarts from step 0. Same git freeze check as launch_stage1.sh (FORCE=1 overrides).
source "$(dirname "$0")/common.sh"

SEEDS="${SEEDS:-0 1 2}"
ROLES="${ROLES:-seeker hider}"
PPO_PARALLEL="${PPO_PARALLEL:-3}"
PPO_STEPS="${PPO_STEPS:-1000000}"
PPO_THREADS="${PPO_THREADS:-4}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
FORCE="${FORCE:-0}"

check_freeze

slots=()
for _ in $(seq "$PPO_PARALLEL"); do slots+=(cpu); done

spec="$(mktemp)"
trap 'rm -f "$spec"' EXIT
for seed in $SEEDS; do
  for role in $ROLES; do
    logdir="$RUNS/s1/ppo/$role/s$seed"
    cmd="export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$PPO_THREADS MKL_NUM_THREADS=$PPO_THREADS HIDESEEK_METHOD=ppo HIDESEEK_FORCE=$FORCE;"
    cmd+=" exec $PY baselines/ppo_lstm_asym.py --role $role --seed $seed --total-steps $PPO_STEPS --device cpu"
    cmd+=" --logdir $logdir $EXTRA_ARGS"
    printf '%s\t%s\t%s\n' "$logdir" "ppo_final.pt" "$cmd" >> "$spec"
  done
done

RECHECK=freeze start_queue "s1/ppo/_queue" "${slots[*]}" "$spec"
