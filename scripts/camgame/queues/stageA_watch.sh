#!/usr/bin/env bash
# Diagnose every Stage A checkpoint (and the 12k start) on the development split v6/heldout, one at a time.
cd /home/kevin/ws/DreamCatcher-fix
PY=/home/kevin/ws/DreamCatcher/.pixi/envs/default/bin/python
D=runs/camgame/diagnosis/stageA; mkdir -p $D
memwait() { until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge $1 ]; do sleep 60; done; }
diag() { local ck=$1 role=$2 out=$3; [ -s $out ] && return
  opp=3.0; [ $role = seeker ] && opp=2.85; memwait 8
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD systemd-run --user --scope -q --collect -p MemoryMax=6G --unit=dc-diagA-$role-$(basename $ck .pt)-$$ -- \
    $PY scripts/camgame/diagnose_world_model.py --ckpt $ck --data runs/camgame/chases/v6/heldout --rounds 50 --threads 4 --opp-speed $opp --out $out > $out.log 2>&1
  echo "$(date +%H:%M) diag $role $(basename $ck) $([ -s $out ] && echo ok || echo MISSING)" >> $D/watch.log; }
for role in "$@"; do
  diag runs/camgame/tracker_F/${role}_s0/ckpt_12000.pt $role $D/${role}_u12000_start.json
  while true; do
    for ck in $(ls runs/camgame/tracker_A/${role}_s0/ckpt_*.pt 2>/dev/null | sort -t_ -k3 -n); do
      diag $ck $role $D/${role}_$(basename $ck .pt).json; done
    [ -f runs/camgame/tracker_A/${role}_s0/exit_code ] && break
    sleep 120; done
  for ck in $(ls runs/camgame/tracker_A/${role}_s0/ckpt_*.pt 2>/dev/null); do diag $ck $role $D/${role}_$(basename $ck .pt).json; done
done
echo "$(date +%H:%M) watch done $*" >> $D/watch.log
