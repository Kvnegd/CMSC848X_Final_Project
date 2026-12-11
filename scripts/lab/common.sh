#!/usr/bin/env bash
# Shared helpers for the lab-workstation launchers (docs/LAB_RUNBOOK.md). Sourced, not run.
#
# Run safety (every launcher):
#   * each run starts with `setsid nohup ... > <logdir>/train.log 2>&1 < /dev/null &`: its own session,
#     no controlling terminal, so SSH disconnects, closing the laptop and Ctrl-C in a shell cannot reach it;
#   * <logdir>/run.pid holds the session leader's PID (= its process group id); stop_run.sh signals the group;
#   * a logdir whose run.pid is alive is never launched again;
#   * <logdir>/exit_code is written when the run ends.
set -euo pipefail

LAB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$LAB_DIR/../.." && pwd)"
RUNS="${RUNS:-$REPO/runs}"
FREEZE_TAG="${FREEZE_TAG:-env-v3}"
PY="${PY:-pixi run --frozen python}"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
die() { echo "error: $*" >&2; exit 2; }

# pid_alive LOGDIR -> 0 if LOGDIR/run.pid names a live process.
pid_alive() {
  local f="$1/run.pid" pid
  [[ -s "$f" ]] || return 1
  pid="$(cat "$f")"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

# check_freeze: refuse unless HEAD is the env-v3 commit and the tracked tree is clean (FORCE=1 overrides;
# the override is recorded in run_meta.json through HIDESEEK_FORCE).
check_freeze() {
  local head tag dirty
  head="$(git -C "$REPO" rev-parse HEAD)"
  tag="$(git -C "$REPO" rev-parse -q --verify "$FREEZE_TAG^{commit}" || true)"
  dirty="$(git -C "$REPO" status --porcelain --untracked-files=no)"
  if [[ "${FORCE:-0}" == "1" ]]; then
    [[ "$head" == "$tag" && -z "$dirty" ]] || log "FORCE=1: HEAD $head (tag $FREEZE_TAG = ${tag:-missing}, modified tracked files: $(grep -c . <<< "$dirty")); recorded in run_meta.json"
    return 0
  fi
  [[ -n "$tag" ]] || die "tag $FREEZE_TAG not found (git fetch --tags), or run with FORCE=1"
  [[ "$head" == "$tag" ]] || die "HEAD $head is not $FREEZE_TAG ($tag): git checkout $FREEZE_TAG, or FORCE=1"
  [[ -z "$dirty" ]] || die "working tree has uncommitted changes:
$dirty
(commit or stash them, or FORCE=1)"
}

# check_env_frozen: refuse if hideseek/env differs from env-v3 (Stage 2; FORCE=1 overrides).
check_env_frozen() {
  local diff
  git -C "$REPO" rev-parse -q --verify "$FREEZE_TAG^{commit}" >/dev/null || die "tag $FREEZE_TAG not found"
  diff="$(git -C "$REPO" diff --name-only "$FREEZE_TAG" -- hideseek/env)"
  if [[ -n "$diff" ]]; then
    [[ "${FORCE:-0}" == "1" ]] || die "hideseek/env differs from $FREEZE_TAG:
$diff"
    log "FORCE=1: hideseek/env differs from $FREEZE_TAG; recorded in run_meta.json"
  fi
}

# start_detached LOGDIR CMD...: start CMD in its own session, detached from any terminal.
# Writes LOGDIR/run.pid (session leader = process group), LOGDIR/train.log and, at the end, LOGDIR/exit_code.
start_detached() {
  local logdir="$1"; shift
  mkdir -p "$logdir"
  if pid_alive "$logdir"; then die "$logdir already has a live run (pid $(cat "$logdir/run.pid"))"; fi
  rm -f "$logdir/exit_code" "$logdir/stopped"
  printf '%q ' "$@" > "$logdir/launch_cmd.txt"; echo >> "$logdir/launch_cmd.txt"
  # bash -c records its own PID (it is the session leader after setsid), runs the command, keeps the exit code.
  setsid nohup bash -c 'echo $$ > "$0/run.pid"; cd "$1"; shift; "$@"; rc=$?; echo $rc > "$0/exit_code"; exit $rc' \
      "$logdir" "$REPO" "$@" >> "$logdir/train.log" 2>&1 < /dev/null &
  local i
  for i in $(seq 50); do [[ -s "$logdir/run.pid" ]] && break; sleep 0.1; done
  [[ -s "$logdir/run.pid" ]] || die "could not start $logdir"
  log "started $(rel "$logdir") (pid $(cat "$logdir/run.pid"))"
}

# rel PATH -> PATH relative to RUNS (the run name used by status.sh and stop_run.sh).
rel() { local p="${1%/}"; echo "${p#"$RUNS"/}"; }

# run_queue QDIR SLOTS SPECFILE: detached-queue body. SPECFILE lines are TAB-separated:
#   logdir <TAB> done-marker (file name in logdir) <TAB> command (a bash string; $SLOT is the slot's value).
# SLOTS is a space-separated list, one entry per concurrent run ("0 0 1 1" = 2 runs on each of GPUs 0 and 1;
# "cpu cpu cpu" = 3 CPU runs). Runs start strictly in file order as slots free up; finished runs are skipped,
# dead unfinished runs are started again (NM512 resumes from latest.pt). With RECHECK=freeze or RECHECK=env the
# git check is repeated before every launch, so a later checkout cannot leak into queued runs.
run_queue() {
  local qdir="$1" slots_str="$2" spec="$3"
  local -a slots; read -r -a slots <<< "$slots_str"
  local logdir marker cmd k occupant started
  mkdir -p "$qdir"
  while IFS=$'\t' read -r logdir marker cmd; do
    [[ -z "$logdir" || "$logdir" == \#* ]] && continue
    if [[ -s "$logdir/$marker" ]]; then log "skip $(rel "$logdir"): finished ($marker)"; continue; fi
    if pid_alive "$logdir"; then log "skip $(rel "$logdir"): already running"; continue; fi
    started=0
    while [[ $started == 0 ]]; do
      for k in "${!slots[@]}"; do
        occupant="$(cat "$qdir/slot_$k" 2>/dev/null || true)"
        if [[ -z "$occupant" ]] || ! pid_alive "$occupant"; then
          case "${RECHECK:-}" in freeze) check_freeze ;; env) check_env_frozen ;; esac
          echo "$logdir" > "$qdir/slot_$k"
          start_detached "$logdir" bash -c "SLOT='${slots[$k]}'; $cmd"
          echo "${slots[$k]}" > "$logdir/slot"
          started=1
          break
        fi
      done
      [[ $started == 1 ]] || sleep "${QUEUE_POLL_S:-60}"
    done
  done < "$spec"
  log "queue done: every run is started or finished"
}

# start_queue NAME SLOTS SPECFILE: print the plan (DRY_RUN=1) or run run_queue detached in RUNS/NAME.
start_queue() {
  local name="$1" slots_str="$2" spec="$3" qdir="$RUNS/$1"
  local -a slots; read -r -a slots <<< "$slots_str"
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    local i=0 n=0 logdir marker cmd state where
    echo "# DRY_RUN: queue $name with ${#slots[@]} slots [$slots_str]; runs start in this order as slots free up"
    while IFS=$'\t' read -r logdir marker cmd; do
      [[ -z "$logdir" || "$logdir" == \#* ]] && continue
      state="queued"
      [[ -s "$logdir/$marker" ]] && state="skip: finished"
      pid_alive "$logdir" && state="skip: running"
      n=$((n + 1))
      if [[ "$state" != queued ]]; then where="-"
      elif (( i < ${#slots[@]} )); then where="slot ${slots[$i]}"; i=$((i + 1))
      else where="next free slot"; fi
      printf '%2d. %s  [%s; %s]\n    %s\n' "$n" "$(rel "$logdir")" "$state" "$where" "$cmd"
    done < "$spec"
    return 0
  fi
  mkdir -p "$qdir"
  cp "$spec" "$qdir/queue.tsv"
  export RUNS RECHECK FORCE QUEUE_POLL_S
  start_detached "$qdir" bash -c "source '$LAB_DIR/common.sh'; run_queue '$qdir' '$slots_str' '$qdir/queue.tsv'"
  log "queue $name runs detached; watch it with: tail -f $qdir/train.log   (status: bash scripts/lab/status.sh)"
}
