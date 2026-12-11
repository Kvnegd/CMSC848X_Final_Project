#!/usr/bin/env bash
# Stop one run (or a queue) after a typed confirmation. The only supported way to stop a run.
#
#   bash scripts/lab/stop_run.sh s1/ours/seeker/s0      # run name = logdir relative to runs/ (see status.sh)
#   bash scripts/lab/stop_run.sh s1/_queue              # stops the Stage 1 queue (running runs keep going)
#
# Prints the run, then asks you to type its name again; only an exact match sends SIGTERM to the run's
# process group (setsid made run.pid the group id). SIGKILL follows after STOP_GRACE_S (60) seconds if needed.
# A stopped Dreamer run resumes from latest.pt the next time its launcher is run.
source "$(dirname "$0")/common.sh"
name="${1:-}"
[[ -n "$name" ]] || die "usage: stop_run.sh <run-name>   (run names: bash scripts/lab/status.sh)"
d="$RUNS/${name%/}"
[[ -s "$d/run.pid" ]] || die "no run.pid in $d"
pid="$(cat "$d/run.pid")"
if ! pid_alive "$d"; then echo "$name is not running (pid $pid is gone)"; exit 0; fi
echo "run:      $name"
echo "logdir:   $d"
echo "pid/pgid: $pid"
echo "command:  $(cut -c1-200 "$d/launch_cmd.txt" 2>/dev/null)"
echo "processes:"; ps -o pid=,etime=,args= -g "$pid" | cut -c1-150 | sed 's/^/  /'
read -r -p "Type the run name ($name) to stop it, anything else to cancel: " answer
if [[ "$answer" != "$name" ]]; then echo "cancelled; nothing was signalled"; exit 1; fi
group_alive() { kill -0 -- "-$pid" 2>/dev/null; }   # any process left in the run's process group?
date '+%F %T stopped by stop_run.sh' > "$d/stopped"
kill -TERM -- "-$pid"
for _ in $(seq "${STOP_GRACE_S:-60}"); do group_alive || break; sleep 1; done
if group_alive; then echo "still alive after ${STOP_GRACE_S:-60}s; sending SIGKILL"; kill -KILL -- "-$pid" || true; sleep 1; fi
group_alive && die "could not stop $name" || echo "stopped $name (the next launcher run resumes it)"
