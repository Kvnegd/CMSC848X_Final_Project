#!/usr/bin/env bash
# After the Seeker's Stage A run ends: the Hider's (one at a time: each holds ~10 GB of replay), with its watcher.
cd /home/kevin/ws/DreamCatcher-fix
export PIXI=/tmp/claude-1002/s/384434691547/scratchpad/pixi-wt
until [ -f runs/camgame/tracker_A/seeker_s0/exit_code ]; do sleep 60; done
DREAMCATCHER_GPU_FRACTION=0.35 systemd-run --user --scope -q --collect -p MemoryMax=15G --unit=dc-trkA-hider -- scripts/camgame/launch.sh runs/camgame/tracker_A/hider_s0 \
  python scripts/camgame/train_tracker.py --role hider --data runs/camgame/chases/v6 --extra-train runs/camgame/chases/v7 \
  --init runs/camgame/tracker_F/hider_s0/ckpt_12000.pt --start-update 12000 --updates 24000 --eval-every 3000 --eval-rounds 100 \
  --no-unseen-eval --configs camgame exposure --logdir runs/camgame/tracker_A/hider_s0
echo "$(date +%H:%M) hider Stage A launched" >> runs/camgame/diagnosis/stageA/watch.log
until grep -q "watch done seeker" runs/camgame/diagnosis/stageA/watch.log 2>/dev/null; do sleep 60; done  # one diagnosis at a time (memory)
/tmp/claude-1002/s/384434691547/scratchpad/stageA_watch.sh hider
