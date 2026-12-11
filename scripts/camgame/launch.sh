#!/usr/bin/env bash
# Detached launcher for camera-game runs (same pattern as scripts/lab/: setsid + nohup, survives the
# terminal). Writes <logdir>/train.log, <logdir>/run.pid (process group) and <logdir>/exit_code.
#   scripts/camgame/launch.sh <logdir> <command...>
# Refuses to start when the tracked tree is dirty (the run would not match a commit) unless FORCE=1.
set -euo pipefail
cd "$(dirname "$0")/../.."
logdir="$1"; shift
if [[ -n "$(git status --porcelain --untracked-files=no)" && "${FORCE:-0}" != "1" ]]; then
  echo "refusing: tracked files are modified (commit first, or FORCE=1)" >&2; exit 2
fi
mkdir -p "$logdir"
if [[ -f "$logdir/run.pid" ]] && kill -0 -- "-$(cat "$logdir/run.pid")" 2>/dev/null; then
  echo "refusing: $logdir already has a live run" >&2; exit 3
fi
PIXI="${PIXI:-$HOME/.pixi/bin/pixi}"
setsid nohup bash -c "\"$PIXI\" run --frozen $(printf '%q ' "$@") > \"$logdir/train.log\" 2>&1; echo \$? > \"$logdir/exit_code\"" \
  < /dev/null > /dev/null 2>&1 &
echo $! > "$logdir/run.pid"
echo "launched pgid $(cat "$logdir/run.pid") -> $logdir ($(git rev-parse --short HEAD))"
