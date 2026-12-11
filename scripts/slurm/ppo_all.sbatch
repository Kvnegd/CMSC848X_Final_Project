#!/usr/bin/env bash
#SBATCH --job-name=hs-ppo
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
# All six Stage 1 PPO runs ({seeker, hider} x seeds {0,1,2}), run one after another.
# PPO is env-bound (~1.1k steps/s, ~7 min per 500k-step run), so one job is enough.
source "${HIDESEEK_SLURM_DIR:?set HIDESEEK_SLURM_DIR}/common.sh"
for seed in 0 1 2; do
  for role in seeker hider; do
    logdir="$RUNS/s1/ppo/$role/s$seed"
    mkdir -p "$logdir"
    pixi run --frozen python baselines/ppo_lstm_asym.py --role "$role" --opponent scripted_medium \
        --total-steps 500000 --seed "$seed" --device cuda:0 --logdir "$logdir" > "$logdir/train.log" 2>&1
  done
done
