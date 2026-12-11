#!/usr/bin/env bash
# Dead-run watchdog (audit 10.8): a run killed together with its launch wrapper (e.g. by systemd-oomd) never writes
# <logdir>/exit_code, so anything waiting on it would wait forever. Every 60 s, for each run directory with run.pid and
# no exit_code whose process group has no live process (checked twice, 60 s apart), write exit_code "killed" and log it.
cd /home/kevin/ws/DreamCatcher-fix
LOG=runs/camgame/diagnosis/stageA/watch.log
declare -A seen
while true; do
  for p in runs/camgame/tracker_A/*/run.pid runs/camgame/tracker_V*/*/run.pid runs/camgame/matched_[FGV]/*/*/run.pid runs/camgame/selfplay_demo*/*/run.pid; do
    [ -f "$p" ] || continue; d=$(dirname $p); [ -f $d/exit_code ] && { unset "seen[$d]"; continue; }
    if pgrep -g "$(cat $p)" > /dev/null 2>&1; then unset "seen[$d]"; continue; fi
    if [ -n "${seen[$d]}" ]; then echo killed > $d/exit_code; echo "$(date +%H:%M) watchdog: $d has no live process and no exit_code -> marked killed" >> $LOG; unset "seen[$d]"
    else seen[$d]=1; fi
  done
  sleep 60
done
