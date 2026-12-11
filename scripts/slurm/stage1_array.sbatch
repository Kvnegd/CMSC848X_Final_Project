#!/usr/bin/env bash
#SBATCH --job-name=hs-stage1
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --array=0-5
#SBATCH --output=slurm-%x-%A_%a.out
# Stage 1 Dreamer grid as a job array: {dv3, ours} x {seeker, hider} x seeds {0,1,2} = 12 runs,
# packed two per A100, so 6 array tasks (0-5). Task k runs both roles of one (method, seed).
# Submit with scripts/slurm/submit_stage1.sh (it adds --account and --time from cluster.env).
source "${HIDESEEK_SLURM_DIR:?set HIDESEEK_SLURM_DIR}/common.sh"
methods=(dv3 ours)
seeds=(0 1 2)
k=${SLURM_ARRAY_TASK_ID:?}
method=${methods[$(( k / ${#seeds[@]} ))]}
seed=${seeds[$(( k % ${#seeds[@]} ))]}
echo "array task $k -> $method seed $seed (seeker + hider packed)"
dreamer_run "$method" seeker "$seed" & pid_a=$!
dreamer_run "$method" hider "$seed" & pid_b=$!
status=0
wait "$pid_a" || status=$?
wait "$pid_b" || status=$?
exit "$status"
