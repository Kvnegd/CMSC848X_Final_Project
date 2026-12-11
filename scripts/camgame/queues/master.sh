#!/usr/bin/env bash
# Orchestration (audit 10, 10.6, 10.7): ours comparison as soon as both Stage A selections exist; vanilla pairs after it
# and after the vanilla world models. Stops (logging FAILED) instead of waiting forever when a producer failed.
cd /home/kevin/ws/DreamCatcher-fix
S=/tmp/claude-1002/s/384434691547/scratchpad; D=runs/camgame/diagnosis/stageA; LOG=$D/watch.log
PY=/home/kevin/ws/DreamCatcher/.pixi/envs/default/bin/python
fail() { echo "$(date +%H:%M) master FAILED: $*" >> $LOG; exit 1; }
for role in seeker hider; do
  until grep -q "watch done $role" $LOG 2>/dev/null; do sleep 60; done
  [ -f $D/${role}_selection.json ] || $PY scripts/camgame/summarize_stageA.py $role > $D/${role}_selection.log 2>&1
  [ -f $D/${role}_selection.json ] || fail "no Stage A selection for $role"
done
sel() { python3 -c "import json;print(json.load(open('$D/$1_selection.json'))['checkpoint'])"; }
for role in seeker hider; do [ -s "$(sel $role)" ] || fail "selected checkpoint $(sel $role) missing"; done
echo "$(date +%H:%M) master: ours comparison with $(sel seeker) and $(sel hider), ${CYCLES:-30} cycles" >> $LOG
WM_SEEKER=$(sel seeker) WM_HIDER=$(sel hider) CYCLES=${CYCLES:-30} TAG=G $S/stageC_queue.sh
echo "$(date +%H:%M) master: ours comparison queue finished" >> $LOG
until { [ -f runs/camgame/tracker_VA/seeker_wm.txt ] && [ -f runs/camgame/tracker_VA/hider_wm.txt ]; } || [ -f runs/camgame/tracker_VA/FAILED ]; do sleep 60; done
[ -f runs/camgame/tracker_VA/FAILED ] && fail "vanilla world models failed: $(cat runs/camgame/tracker_VA/FAILED)"
WM_SEEKER=$(cat runs/camgame/tracker_VA/seeker_wm.txt) WM_HIDER=$(cat runs/camgame/tracker_VA/hider_wm.txt) CYCLES=${CYCLES:-30} TAG=V \
  SEEKER_BLOCKS="camgame recipe_v2 ent_1e3 cov_bonus exposure probe_belief" HIDER_BLOCKS="camgame recipe_v2 ent_1e3 hider_exposure probe_belief" $S/stageC_queue.sh
echo "$(date +%H:%M) master: vanilla comparison queue finished" >> $LOG
