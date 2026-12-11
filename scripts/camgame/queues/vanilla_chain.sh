#!/usr/bin/env bash
# Vanilla world models (2x2, audit 10.6), v2 (audit 10.7): the belief head is a detached probe (probe_belief). Same
# recipe and budget as ours: 12k updates on v6 from scratch with `camgame probe_belief` (tracker_F used `camgame`),
# then continuation on v6 + v7 to the update count of the selected Stage A checkpoint of that role, with the exposure
# head for BOTH roles (as ours from 12k on), so the families differ only in the belief head's gradient.
# Failure handling: any producer that ends without its output writes FAILED to the log and to
# runs/camgame/tracker_VA/FAILED, so dependent queues stop waiting.
cd /home/kevin/ws/DreamCatcher-fix
export PIXI=/tmp/claude-1002/s/384434691547/scratchpad/pixi-wt
D=runs/camgame/diagnosis/stageA; LOG=$D/watch.log; mkdir -p runs/camgame/tracker_VA
fail() { echo "$(date +%H:%M) FAILED: $*" >> $LOG; echo "$*" >> runs/camgame/tracker_VA/FAILED; exit 1; }
memwait() { until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge $1 ]; do sleep 60; done; }
wait_file() { until [ -f "$1" ]; do sleep 60; done; }
launch() { local L=$1 want=$2; shift 2
  [ -s "$want" ] && { echo "$(date +%H:%M) vanilla $L already has $want" >> $LOG; return; }
  rm -f $L/exit_code; memwait ${NEED_GB:-10}
  DREAMCATCHER_GPU_FRACTION=0.3 systemd-run --user --scope -q --collect -p MemoryMax=15G --unit=dc-van-$(basename $(dirname $L))-$(basename $L)-$$ -- scripts/camgame/launch.sh $L "$@"
  echo "$(date +%H:%M) vanilla launched $L" >> $LOG; wait_file $L/exit_code
  echo "$(date +%H:%M) vanilla $L exit $(cat $L/exit_code)" >> $LOG
  [ -s "$want" ] || fail "$L ended without $want (exit $(cat $L/exit_code))"; }
wait_file runs/camgame/matched_F/seeker/s0/exit_code   # memory: after the old-recipe run
for role in seeker hider; do
  [ $role = hider ] && wait_file runs/camgame/tracker_A/hider_s0/exit_code
  P1=runs/camgame/tracker_V/${role}_s0
  launch $P1 $P1/ckpt_12000.pt python scripts/camgame/train_tracker.py --role $role --data runs/camgame/chases/v6 --updates 12000 \
      --eval-every 3000 --eval-rounds 100 --no-unseen-eval --seed 0 --configs camgame probe_belief --logdir $P1
  until grep -q "watch done $role" $LOG 2>/dev/null; do sleep 60; done   # every Stage A checkpoint of ours diagnosed
  [ -f $D/${role}_selection.json ] || /home/kevin/ws/DreamCatcher/.pixi/envs/default/bin/python scripts/camgame/summarize_stageA.py $role > $D/${role}_selection.log 2>&1
  [ -f $D/${role}_selection.json ] || fail "no Stage A selection for $role"
  N=$(python3 -c "import json;print(json.load(open('$D/${role}_selection.json'))['selected']['update'])")
  P2=runs/camgame/tracker_VA/${role}_s0
  NEED_GB=16 launch $P2 $P2/ckpt_$N.pt python scripts/camgame/train_tracker.py --role $role --data runs/camgame/chases/v6 \
      --extra-train runs/camgame/chases/v7 --init $P1/ckpt_12000.pt --start-update 12000 --updates $N --eval-every 3000 \
      --eval-rounds 100 --no-unseen-eval --seed 0 --configs camgame probe_belief exposure --logdir $P2
  echo "$P2/ckpt_$N.pt" > runs/camgame/tracker_VA/${role}_wm.txt
  echo "$(date +%H:%M) vanilla $role world model: $(cat runs/camgame/tracker_VA/${role}_wm.txt) (matched to ours at $N updates)" >> $LOG
done
