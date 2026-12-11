#!/usr/bin/env bash
# Evaluate the old-recipe matched Seeker seed 0 (audit 9.7) once it finishes: train and held-out maps, greedy and
# sampled, 200 test rounds, as the stopped final queue would have; plus its world model's tracking on heldout_unseen.
cd /home/kevin/ws/DreamCatcher-fix
PY=/home/kevin/ws/DreamCatcher/.pixi/envs/default/bin/python
M=runs/camgame/matched_F; E=runs/camgame/eval/matched_F; D=runs/camgame/diagnosis/matched_F; mkdir -p $E $D
memwait() { until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge $1 ]; do sleep 60; done; }
until [ -f $M/seeker/s0/exit_code ]; do sleep 60; done
echo "$(date +%H:%M) train seeker s0 exit $(cat $M/seeker/s0/exit_code) (evaluation was postponed for memory; audit 10.6)" >> $M/queue.log
for arm in belief prior; do for maps in train heldout; do for mode in agent agent_sample; do
  f=$E/seeker_s0_${arm}_${mode}__scripted_medium__${maps}.json; [ -s $f ] && continue; memwait 8
  OMP_NUM_THREADS=2 PYTHONPATH=$PWD systemd-run --user --scope -q --collect -p MemoryMax=6G --unit=dc-oev-$arm-$maps-$mode-$$ -- \
    $PY scripts/camgame/evaluate.py --seeker $mode:$M/seeker/s0/$arm/final.pt --hider scripted_medium --rounds 200 --envs 20 --workers 6 --maps $maps \
    --out $f > ${f%.json}.log 2>&1
  echo "$(date +%H:%M) eval seeker s0 $arm $maps $mode $([ -s $f ] && echo ok || echo MISSING)" >> $M/queue.log; done; done; done
f=$D/seeker_s0__v6_heldout_unseen.json; memwait 8
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=$PWD systemd-run --user --scope -q --collect -p MemoryMax=6G --unit=dc-otrk-$$ -- \
  $PY scripts/camgame/diagnose_world_model.py --ckpt $M/seeker/s0/belief/final.pt --data runs/camgame/chases/v6/heldout_unseen --rounds 100 \
  --threads 4 --opp-speed 2.85 --camera-baseline --out $f > ${f%.json}.log 2>&1
echo "$(date +%H:%M) tracking seeker s0 heldout_unseen $([ -s $f ] && echo ok || echo MISSING)" >> $M/queue.log
