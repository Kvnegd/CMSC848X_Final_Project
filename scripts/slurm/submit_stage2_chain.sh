#!/usr/bin/env bash
# Submit one Stage 2 self-play chain as 8 sequential phases (hider, seeker, hider, ...), each
# phase starting only after the previous one succeeded (--dependency=afterok).
#   bash scripts/slurm/submit_stage2_chain.sh ours 0      # METHOD SEED; DRY_RUN=1 to preview
# Stage 2 runs for `ours` and `dv3` with 2 seeds each (AGENTS.md §13): submit 4 chains.
set -euo pipefail
METHOD=${1:?method (ours|dv3)}; SEED=${2:?seed}; PHASES=${PHASES:-8}
SLURM_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SLURM_DIR/cluster.env"
export HIDESEEK_SLURM_DIR="$SLURM_DIR"
dep=()
for phase in $(seq 1 "$PHASES"); do
  if (( phase % 2 == 1 )); then role=hider; else role=seeker; fi
  cmd=(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --gpus="$GPUS"
       --cpus-per-task="$CPUS_PER_TASK" --mem="$MEM" --time="$TIME_STAGE2_PHASE" --chdir="$RUNS"
       --job-name="hs-s2-$METHOD-s$SEED-p$phase" "${dep[@]}"
       --export=ALL,METHOD="$METHOD",SEED="$SEED",PHASE="$phase",ROLE="$role" "$SLURM_DIR/stage2_phase.sbatch")
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "+ ${cmd[*]}"; jid="DRYRUN$phase"
  else
    jid=$("${cmd[@]}")
  fi
  echo "phase $phase ($role): job $jid"
  dep=(--dependency=afterok:"$jid")
done
