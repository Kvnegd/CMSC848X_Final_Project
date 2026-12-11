#!/usr/bin/env bash
# Stage C (audit 10.4): matched belief vs uniform-grid comparison, 3 seeds x 2 roles, one run at a time; each pair is
# evaluated beside the next run. Re-run safe: finished runs are skipped, interrupted ones resume from latest.pt.
# Env: WM_SEEKER, WM_HIDER (world-model checkpoints), CYCLES, TAG (G: ours; V: vanilla), SEEKER_BLOCKS, HIDER_BLOCKS.
set -u
cd /home/kevin/ws/DreamCatcher-fix
PY=/home/kevin/ws/DreamCatcher/.pixi/envs/default/bin/python; export PIXI=/tmp/claude-1002/s/384434691547/scratchpad/pixi-wt
TAG=${TAG:-G}
SEEKER_BLOCKS=${SEEKER_BLOCKS:-camgame recipe_v2 ent_1e3 cov_bonus exposure}
HIDER_BLOCKS=${HIDER_BLOCKS:-camgame recipe_v2 ent_1e3 hider_exposure}
M=runs/camgame/matched_$TAG; E=runs/camgame/eval/matched_$TAG; D=runs/camgame/diagnosis/matched_$TAG; mkdir -p $M $E $D
memwait() { until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge $1 ]; do sleep 60; done; }
log() { echo "$(date +%H:%M) $*" >> $M/queue.log; }
evaluate_pair() { local role=$1 seed=$2
  for arm in belief prior; do for maps in train heldout; do for mode in agent agent_sample; do
    f=$E/${role}_s${seed}_${arm}_${mode}__scripted_medium__${maps}.json; [ -s $f ] && continue; memwait 8
    if [ $role = seeker ]; then sides="--seeker $mode:$M/$role/s$seed/$arm/final.pt --hider scripted_medium"
    else sides="--seeker scripted_medium --hider $mode:$M/$role/s$seed/$arm/final.pt"; fi
    OMP_NUM_THREADS=2 PYTHONPATH=$PWD systemd-run --user --scope -q --collect -p MemoryMax=6G --unit=dc-${TAG}ev-$role-$seed-$arm-$maps-$mode-$$ -- \
      $PY scripts/camgame/evaluate.py $sides --rounds 200 --envs 20 --workers 6 --maps $maps --out $f > ${f%.json}.log 2>&1
    log "eval $role s$seed $arm $maps $mode $([ -s $f ] && echo ok || echo MISSING)"; done; done; done
  opp=3.0; [ $role = seeker ] && opp=2.85
  f=$D/${role}_s${seed}__v6_heldout_unseen.json; memwait 8
  [ -s $f ] || { CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=$PWD systemd-run --user --scope -q --collect -p MemoryMax=6G --unit=dc-${TAG}trk-$role-$seed-$$ -- \
    $PY scripts/camgame/diagnose_world_model.py --ckpt $M/$role/s$seed/belief/final.pt --data runs/camgame/chases/v6/heldout_unseen --rounds 100 \
    --threads 4 --opp-speed $opp --camera-baseline --out $f > ${f%.json}.log 2>&1
    log "tracking $role s$seed heldout_unseen $([ -s $f ] && echo ok || echo MISSING)"; }; }
pids=()
for seed in 0 1 2; do for role in seeker hider; do
  L=$M/$role/s$seed
  if [ -f $L/done ]; then log "skip $role s$seed (done)"; else
    if [ $role = seeker ]; then wm=$WM_SEEKER; blocks="$SEEKER_BLOCKS"; else wm=$WM_HIDER; blocks="$HIDER_BLOCKS"; fi
    res=""; [ -f $L/belief/latest.pt ] && res="--resume"
    memwait 9
    [ -f $L/train.log ] && mv $L/train.log $L/train_before_$(date +%H%M).log; rm -f $L/exit_code
    DREAMCATCHER_GPU_FRACTION=0.6 systemd-run --user --scope -q --collect --unit=dc-$TAG-$role-s$seed-$$ -- scripts/camgame/launch.sh $L \
      python scripts/camgame/train_matched.py --role $role --seed $seed --cycles $CYCLES --wm $wm --opponents scripted_medium \
      --configs $blocks --preload runs/camgame/chases/v6 --preload-rounds 200 --save-every 5 --logdir $L $res
    log "train $role s$seed launched ($blocks, $CYCLES cycles, wm $wm $res)"
    until [ -f $L/exit_code ]; do sleep 60; done
    log "train $role s$seed exit $(cat $L/exit_code) $([ -f $L/done ] && echo done || echo NOT-DONE)"
    if [ ! -f $L/done ]; then  # one retry from the last checkpoint (recoverable failures)
      mv $L/train.log $L/train_attempt1.log; rm -f $L/exit_code
      DREAMCATCHER_GPU_FRACTION=0.6 systemd-run --user --scope -q --collect --unit=dc-$TAG-$role-s$seed-r-$$ -- scripts/camgame/launch.sh $L \
        python scripts/camgame/train_matched.py --role $role --seed $seed --cycles $CYCLES --wm $wm --opponents scripted_medium \
        --configs $blocks --preload runs/camgame/chases/v6 --preload-rounds 200 --save-every 5 --logdir $L --resume
      log "train $role s$seed relaunched with --resume"
      until [ -f $L/exit_code ]; do sleep 60; done
      log "train $role s$seed exit $(cat $L/exit_code) $([ -f $L/done ] && echo done || echo NOT-DONE)"
    fi
  fi
  [ -f $L/done ] && { evaluate_pair $role $seed & pids+=($!); }
done; done
wait "${pids[@]}"
$PY scripts/camgame/analyze_arms.py --dir $E > $E/analysis.log 2>&1; log "analysis exit $?"
log done
