#!/usr/bin/env bash
# Shared setup for the sbatch scripts: load cluster.env, enter the repo, set up logging.
set -euo pipefail
SLURM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Inside a job, sbatch copies the script; SUBMIT_DIR (exported by the submit scripts) points at the repo.
if [[ -n "${HIDESEEK_SLURM_DIR:-}" ]]; then SLURM_DIR="$HIDESEEK_SLURM_DIR"; fi
if [[ ! -f "$SLURM_DIR/cluster.env" ]]; then
  echo "missing $SLURM_DIR/cluster.env (copy cluster.env.example and fill it in)" >&2
  exit 2
fi
# shellcheck source=/dev/null
source "$SLURM_DIR/cluster.env"
cd "$REPO"
mkdir -p "$RUNS"
echo "host $(hostname)  job ${SLURM_JOB_ID:-local}  gpu ${CUDA_VISIBLE_DEVICES:-unset}  $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

# dreamer_run METHOD ROLE SEED [extra NM512 args...]: one Stage 1 run; resumes from latest.pt on requeue.
dreamer_run() {
  local method=$1 role=$2 seed=$3; shift 3
  local logdir="$RUNS/s1/$method/$role/s$seed"
  mkdir -p "$logdir"
  pixi run --frozen python dreamer/nm512/dreamer.py --configs hideseek "$method" \
      --task "hideseek_$role" --seed "$seed" --logdir "$logdir" --save_gen "gen0_$role" "$@" \
      > "$logdir/train.log" 2>&1
}
