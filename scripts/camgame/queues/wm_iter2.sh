#!/usr/bin/env bash
# Iteration-2 world models (docs/CAMGAME_AUDIT.md 10.12): every family/role world model continues from its iteration-1
# checkpoint for a fixed +6,000 updates on the same data: v6 train (first 600 rounds, incl. the 200-round store), v8
# (1,200 sighting-heavy scripted rounds) and the role's learned-agent rounds saved by the iteration-1 runs (664). Dev
# checks every 3,000 updates on v6/heldout only. One run at a time (each holds ~14 GB of replay). Usage (repo root):
#   scripts/camgame/queues/wm_iter2.sh [G-seeker G-hider V-seeker V-hider]
set -u
cd "$(dirname "$0")/../../.."
LOG=runs/camgame/jobs/wm_iter2.log; mkdir -p runs/camgame/jobs
memwait() { until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge $1 ]; do sleep 60; done; }
log() { echo "$(date +%H:%M) $*" >> $LOG; }
for item in ${@:-G-seeker G-hider V-seeker V-hider}; do
  fam=${item%-*}; role=${item#*-}
  if [ $fam = G ]; then src=runs/camgame/tracker_A/${role}_s0; out=runs/camgame/tracker_B/${role}_s0; cfg="camgame exposure"
  else src=runs/camgame/tracker_VA/${role}_s0; out=runs/camgame/tracker_VB/${role}_s0; cfg="camgame probe_belief exposure"; fi
  start=$([ $role = seeker ] && echo 15000 || echo 21000); end=$((start + 6000))
  [ -s $out/ckpt_$end.pt ] && { log "$item already has ckpt_$end"; continue; }
  reps=$(ls runs/camgame/matched_G/$role/s*/{belief,prior}/replay.npz | tr '\n' ' ')
  memwait 17; rm -f $out/exit_code
  DREAMCATCHER_GPU_FRACTION=0.6 systemd-run --user --scope -q --collect --unit=dc-wm2-$item-$$ -- scripts/camgame/launch.sh $out \
    python scripts/camgame/train_tracker.py --role $role --data runs/camgame/chases/v6 --train-limit 600 --extra-train runs/camgame/chases/v8 \
    --extra-replays $reps --init $src/ckpt_$start.pt --start-update $start --updates $end --eval-every 3000 --eval-rounds 100 \
    --no-unseen-eval --configs $cfg --logdir $out
  log "launched $item: $src/ckpt_$start.pt -> $out (to $end; $cfg)"
  until [ -f $out/exit_code ]; do sleep 60; pgrep -g "$(cat $out/run.pid)" > /dev/null || { [ -f $out/exit_code ] || echo killed > $out/exit_code; }; done
  [ -s $out/ckpt_$end.pt ] && log "done $item exit $(cat $out/exit_code)" || log "FAILED $item exit $(cat $out/exit_code)"
done
log "queue finished"
