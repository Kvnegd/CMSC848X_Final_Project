#!/usr/bin/env bash
#SBATCH --job-name=hs-stage2-phase
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out
# ONE Stage 2 self-play phase (AGENTS.md §9): the adapting ROLE trains for 100k env steps against
# the frozen opponent pool of the other role, warm-started from its latest generation.
# Phases are chained with afterok dependencies by scripts/slurm/submit_stage2_chain.sh.
#   --export=ALL,METHOD=ours,SEED=0,PHASE=3,ROLE=hider
#
# LEGACY (Zaratan). The maintained Stage 2 runner is scripts/lab/run_stage2_chain.sh (AGENTS.md §9);
# this template does not apply the `stage2` config block (5k world-model warm-up, 150k FIFO replay)
# and was not tested after the self-play code landed.
source "${HIDESEEK_SLURM_DIR:?set HIDESEEK_SLURM_DIR}/common.sh"
method=${METHOD:?}; seed=${SEED:?}; phase=${PHASE:?}; role=${ROLE:?}
chain="$RUNS/s2/$method/s$seed"
gens="$chain/gens"
mkdir -p "$gens"
# Generation 0 = the Stage 1 checkpoints of the same method and seed.
for r in seeker hider; do
  [[ -f "$gens/gen0_$r.pt" ]] || cp "$RUNS/s1/$method/$r/s$seed/gen0_$r.pt" "$gens/gen0_$r.pt"
done
prev=$(ls "$gens"/gen*_"$role".pt | sed -E 's/.*gen([0-9]+)_.*/\1/' | sort -n | tail -1)
logdir="$chain/phase${phase}_$role"        # a NEW logdir per phase (NM512 reloads all .npz in traindir)
mkdir -p "$logdir"
pixi run --frozen python dreamer/nm512/dreamer.py --configs hideseek "$method" \
    --task "hideseek_$role" --seed "$(( seed * 100 + phase ))" --logdir "$logdir" \
    --steps 1e5 --dataset_size 150000 --prefill 10000 --prefill_policy agent --pretrain 0 \
    --init_from "$gens/gen${prev}_$role.pt" --opponent "pool:$gens" --save_gen "gen${phase}_$role" \
    > "$logdir/train.log" 2>&1
cp "$logdir/gen${phase}_$role.pt" "$gens/"
pixi run --frozen python -m hideseek.eval.crossplay --gen-dir "$gens" --dreamer-configs hideseek "$method" \
    --episodes-per-cell 200 --out "$chain/eval/crossplay_phase$phase.json"
