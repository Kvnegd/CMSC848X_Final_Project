#!/usr/bin/env bash
# One line per run under runs/ (every logdir with a run.pid): state, env steps done, age of the last
# train.log write, and GPU memory of the run's process group. Read-only; never attaches to a process.
#
#   bash scripts/lab/status.sh            # all runs
#   bash scripts/lab/status.sh s1/ours    # only run names starting with this prefix
source "$(dirname "$0")/common.sh"
prefix="${1:-}"

declare -A gpu_mib=()
if command -v nvidia-smi >/dev/null 2>&1; then
  while IFS=', ' read -r pid mib; do
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')"
    [[ -n "$pgid" ]] && gpu_mib[$pgid]=$(( ${gpu_mib[$pgid]:-0} + mib ))
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null)
fi

now="$(date +%s)"
printf '%-30s %-9s %9s %10s %9s %5s  %s\n' RUN STATE STEP LOG_AGE GPU_MIB SLOT LAST
find "$RUNS" -name run.pid -not -path '*/.pixi/*' 2>/dev/null | sort | while read -r f; do
  d="$(dirname "$f")"; name="$(rel "$d")"
  [[ -z "$prefix" || "$name" == "$prefix"* ]] || continue
  pid="$(cat "$f")"
  if pid_alive "$d"; then state=running
  elif [[ -e "$d/stopped" ]]; then state=stopped
  elif [[ -s "$d/exit_code" && "$(cat "$d/exit_code")" == 0 ]]; then state=finished
  elif [[ -s "$d/exit_code" ]]; then state="exit$(cat "$d/exit_code")"
  else state=dead; fi
  step="-"
  if [[ -s "$d/metrics.jsonl" ]]; then step="$(tail -n 1 "$d/metrics.jsonl" | grep -o '"step": *[0-9.e+]*' | grep -o '[0-9.e+]*$' || echo -)"; fi
  if [[ -s "$d/throughput.json" ]]; then step="$(grep -o '"env_steps": *[0-9]*' "$d/throughput.json" | grep -o '[0-9]*$')"; fi
  age="-"
  if [[ -f "$d/train.log" ]]; then age="$(( now - $(stat -c %Y "$d/train.log") ))s"; fi
  mib="${gpu_mib[$pid]:-}"; [[ "$state" == running ]] || mib=""
  slot="$(cat "$d/slot" 2>/dev/null || echo -)"
  last="$(tail -n 1 "$d/train.log" 2>/dev/null | cut -c1-60)"
  printf '%-30s %-9s %9s %10s %9s %5s  %s\n' "$name" "$state" "$step" "$age" "${mib:--}" "$slot" "$last"
done
