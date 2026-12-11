#!/usr/bin/env bash
# Seeker extension (audit 10.9): after the vanilla comparison queue, continue all six Seeker runs (ours and vanilla,
# seeds 0-2) from cycle 30 to 60 with --resume (saved replays and optimizer states: exact continuation), keeping the
# 30-cycle finals as final_c30.pt; then the same test evaluation and unseen-map tracking at 60 cycles, in separate
# directories, and development curves at c40/c50/c60. The Hider runs stay at 30 cycles.
set -u
cd /home/kevin/ws/DreamCatcher-fix
PY=/home/kevin/ws/DreamCatcher/.pixi/envs/default/bin/python; export PIXI=/tmp/claude-1002/s/384434691547/scratchpad/pixi-wt
LOG=runs/camgame/diagnosis/stageA/watch.log; CYC=${CYC:-60}
memwait() { until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge $1 ]; do sleep 60; done; }
log() { echo "$(date +%H:%M) ext: $*" >> $LOG; }
until grep -q "master: vanilla comparison queue finished" $LOG 2>/dev/null; do sleep 60; done
evaluate() { local fam=$1 seed=$2 L=runs/camgame/matched_$1/seeker/s$2
  E=runs/camgame/eval/matched_${fam}_c$CYC; D=runs/camgame/diagnosis/matched_${fam}_c$CYC; C=runs/camgame/eval/curves_$fam; mkdir -p $E $D
  for arm in belief prior; do for c in 40 50 60; do ck=$L/$arm/c$c.pt; [ -f $ck ] || continue
      f=$C/seeker_s${seed}_${arm}_c${c}_greedy.json; [ -s $f ] && continue; memwait 8
      OMP_NUM_THREADS=2 PYTHONPATH=$PWD systemd-run --user --scope -q --collect -p MemoryMax=6G --unit=dc-extc-$fam-$seed-$arm-$c-$$ -- \
        $PY scripts/camgame/evaluate.py --seeker agent:$ck --hider scripted_medium --rounds 40 --seed0 30000 --envs 20 --workers 4 --maps train --out $f > ${f%.json}.log 2>&1
      log "curve $fam seeker s$seed $arm c$c $([ -s $f ] && echo ok || echo MISSING)"; done
    for maps in train heldout; do for mode in agent agent_sample; do
      f=$E/seeker_s${seed}_${arm}_${mode}__scripted_medium__${maps}.json; [ -s $f ] && continue; memwait 8
      OMP_NUM_THREADS=2 PYTHONPATH=$PWD systemd-run --user --scope -q --collect -p MemoryMax=6G --unit=dc-exte-$fam-$seed-$arm-$maps-$mode-$$ -- \
        $PY scripts/camgame/evaluate.py --seeker $mode:$L/$arm/final.pt --hider scripted_medium --rounds 200 --envs 20 --workers 6 --maps $maps --out $f > ${f%.json}.log 2>&1
      log "eval $fam seeker s$seed $arm $maps $mode c$CYC $([ -s $f ] && echo ok || echo MISSING)"; done; done; done
  f=$D/seeker_s${seed}__v6_heldout_unseen.json; memwait 8
  [ -s $f ] || CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=$PWD systemd-run --user --scope -q --collect -p MemoryMax=6G --unit=dc-extt-$fam-$seed-$$ -- \
    $PY scripts/camgame/diagnose_world_model.py --ckpt $L/belief/final.pt --data runs/camgame/chases/v6/heldout_unseen --rounds 100 --threads 4 --opp-speed 2.85 --camera-baseline --out $f > ${f%.json}.log 2>&1
  log "tracking $fam seeker s$seed c$CYC $([ -s $f ] && echo ok || echo MISSING)"; }
pids=()
for seed in 0 1 2; do for fam in G V; do
  L=runs/camgame/matched_$fam/seeker/s$seed
  [ -f $L/done ] || { log "skip $fam s$seed: 30-cycle run not done"; continue; }
  if ! python3 -c "import json,sys;sys.exit(0 if json.load(open('$L/belief/run_meta.json'))['args']['cycles']==$CYC else 1)" 2>/dev/null || [ ! -f $L/ext_done ]; then
    for arm in belief prior; do [ -f $L/$arm/final_c30.pt ] || cp $L/$arm/final.pt $L/$arm/final_c30.pt; done
    wm=$(python3 -c "import json;print(json.load(open('$L/belief/run_meta.json'))['wm_init_checkpoint'])")
    blocks=$(python3 -c "import json;print(' '.join(json.load(open('$L/belief/run_meta.json'))['args']['configs']))")
    memwait 9; mv $L/train.log $L/train_c1-30.log 2>/dev/null; rm -f $L/exit_code
    DREAMCATCHER_GPU_FRACTION=0.6 systemd-run --user --scope -q --collect --unit=dc-ext-$fam-s$seed-$$ -- scripts/camgame/launch.sh $L \
      python scripts/camgame/train_matched.py --role seeker --seed $seed --cycles $CYC --wm $wm --opponents scripted_medium \
      --configs $blocks --preload runs/camgame/chases/v6 --preload-rounds 200 --save-every 5 --logdir $L --resume
    log "launched $fam seeker s$seed to $CYC cycles (resume, wm $wm, $blocks)"
    until [ -f $L/exit_code ]; do sleep 60; done
    log "$fam seeker s$seed exit $(cat $L/exit_code)"
    if grep -q "cycle $CYC:" $L/train.log; then touch $L/ext_done; else log "FAILED: $fam seeker s$seed did not reach cycle $CYC"; continue; fi
  fi
  evaluate $fam $seed & pids+=($!)
done; done
wait "${pids[@]}"
log "done"
