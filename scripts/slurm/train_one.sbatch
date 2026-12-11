#!/usr/bin/env bash
#SBATCH --job-name=hs-train-one
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# One Stage 1 Dreamer run on one A100. Submit (account from cluster.env):
#   source scripts/slurm/cluster.env
#   HIDESEEK_SLURM_DIR=$PWD/scripts/slurm sbatch --account="$ACCOUNT" --time="$TIME_STAGE1" \
#       --export=ALL,METHOD=ours,ROLE=seeker,SEED=0 scripts/slurm/train_one.sbatch
source "${HIDESEEK_SLURM_DIR:?set HIDESEEK_SLURM_DIR}/common.sh"
dreamer_run "${METHOD:?}" "${ROLE:?}" "${SEED:?}"
