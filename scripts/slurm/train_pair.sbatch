#!/usr/bin/env bash
#SBATCH --job-name=hs-train-pair
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# Two Stage 1 Dreamer runs packed on ONE A100 (AGENTS.md §10: launch both with & then wait).
# Each run has its own logdir, so a requeue resumes both from their latest.pt.
#   --export=ALL,RUN_A="ours seeker 0",RUN_B="ours hider 0"
source "${HIDESEEK_SLURM_DIR:?set HIDESEEK_SLURM_DIR}/common.sh"
read -r ma ra sa <<< "${RUN_A:?}"
read -r mb rb sb <<< "${RUN_B:?}"
dreamer_run "$ma" "$ra" "$sa" & pid_a=$!
dreamer_run "$mb" "$rb" "$sb" & pid_b=$!
status=0
wait "$pid_a" || status=$?
wait "$pid_b" || status=$?
exit "$status"
