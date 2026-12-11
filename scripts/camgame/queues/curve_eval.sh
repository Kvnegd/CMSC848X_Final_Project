#!/usr/bin/env bash
# Learning curves (audit 10.7): every kept checkpoint c10/c20/c30 of every matched_<TAG> run, on the 40 development rounds
# (seeds 30000-30039, training maps, paired starts) against the fixed scripted medium opponent: greedy for both arms,
# sampled as well at c30; and the shared world model's tracking on 50 v6/heldout rounds. One job at a time, each only
# when >= 8 GB of host memory is available. Usage: curve_eval.sh G|V
cd /home/kevin/ws/DreamCatcher-fix
PY=/home/kevin/ws/DreamCatcher/.pixi/envs/default/bin/python
TAG=$1; M=runs/camgame/matched_$TAG; E=runs/camgame/eval/curves_$TAG; mkdir -p $E
memwait() { until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 8 ]; do sleep 60; done; }
ev() { local role=$1 ck=$2 mode=$3 out=$4; [ -s $out ] && return; memwait
  if [ $role = seeker ]; then sides="--seeker $mode:$ck --hider scripted_medium"; else sides="--seeker scripted_medium --hider $mode:$ck"; fi
  OMP_NUM_THREADS=2 PYTHONPATH=$PWD systemd-run --user --scope -q --collect -p MemoryMax=6G --unit=dc-curve-$TAG-$(basename $out .json)-$$ -- \
    $PY scripts/camgame/evaluate.py $sides --rounds 40 --seed0 30000 --envs 20 --workers 4 --maps train --out $out > ${out%.json}.log 2>&1
  echo "$(date +%H:%M) $(basename $out) $([ -s $out ] && echo ok || echo MISSING)" >> $E/curve.log; }
trk() { local role=$1 ck=$2 out=$3; [ -s $out ] && return; memwait
  opp=3.0; [ $role = seeker ] && opp=2.85
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD systemd-run --user --scope -q --collect -p MemoryMax=6G --unit=dc-curvetrk-$TAG-$(basename $out .json)-$$ -- \
    $PY scripts/camgame/diagnose_world_model.py --ckpt $ck --data runs/camgame/chases/v6/heldout --rounds 50 --threads 4 --opp-speed $opp --out $out > ${out%.json}.log 2>&1
  echo "$(date +%H:%M) $(basename $out) $([ -s $out ] && echo ok || echo MISSING)" >> $E/curve.log; }
while true; do
  for d in $(ls -d $M/*/s* 2>/dev/null); do
    role=$(basename $(dirname $d)); seed=$(basename $d)
    for c in 10 20 30; do
      for arm in belief prior; do
        ck=$d/$arm/c$c.pt; [ -f $ck ] || continue
        ev $role $ck agent $E/${role}_${seed}_${arm}_c${c}_greedy.json
        [ $c = 30 ] && ev $role $ck agent_sample $E/${role}_${seed}_${arm}_c${c}_sampled.json
      done
      [ -f $d/belief/c$c.pt ] && trk $role $d/belief/c$c.pt $E/${role}_${seed}_wm_c${c}_tracking.json
    done
  done
  grep -qE "^[0-9]{2}:[0-9]{2} done$" $M/queue.log 2>/dev/null && break
  sleep 120
done
echo "$(date +%H:%M) curves done" >> $E/curve.log
