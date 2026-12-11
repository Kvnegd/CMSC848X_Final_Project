#!/usr/bin/env bash
# Submit Stage 1: the Dreamer array (6 tasks x 2 packed runs) and the PPO job.
#   bash scripts/slurm/submit_stage1.sh           # DRY_RUN=1 prints the sbatch commands only
set -euo pipefail
SLURM_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SLURM_DIR/cluster.env"
run() { if [[ "${DRY_RUN:-0}" == "1" ]]; then echo "+ $*"; else "$@"; fi; }
export HIDESEEK_SLURM_DIR="$SLURM_DIR"
common=(--account="$ACCOUNT" --partition="$PARTITION" --gpus="$GPUS" --cpus-per-task="$CPUS_PER_TASK" --chdir="$RUNS")
run sbatch "${common[@]}" --mem="$MEM" --time="$TIME_STAGE1" --export=ALL "$SLURM_DIR/stage1_array.sbatch"
run sbatch "${common[@]}" --time="$TIME_PPO" --export=ALL "$SLURM_DIR/ppo_all.sbatch"
