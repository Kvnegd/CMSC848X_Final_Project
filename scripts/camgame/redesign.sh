#!/usr/bin/env bash
# The single entry point for scheduling the redesign (docs/REDESIGN_PLAN.md; review round 3, RD-01B): it always
# selects the redesign's own scheduler directory and identity, so neither iteration's runner can read or change the
# other's jobs. Run inside the redesign checkout's environment (e.g. `pixi run --frozen bash scripts/camgame/redesign.sh`).
#   redesign.sh init                       write runs/camgame/jobs_r1/manifest.json (once)
#   redesign.sh status                     read-only status of every job
#   redesign.sh run --machine M --gpus ... launch and evaluate this machine's jobs
#   redesign.sh release VR                 Kevin's go-ahead only: the held vanilla jobs become pending
set -euo pipefail
cd "$(dirname "$0")/../.."
export DC_JOBS_DIR=runs/camgame/jobs_r1 DC_EXPERIMENT=redesign_r1
PY=${PY:-python}
cmd=${1:-}; shift || true
case "$cmd" in
  init) exec "$PY" scripts/camgame/jobs.py init-redesign ;;
  status) exec "$PY" scripts/camgame/jobs.py status ;;
  run) exec "$PY" scripts/camgame/run_jobs.py "$@" ;;
  release) exec "$PY" scripts/camgame/jobs.py release "$@" ;;
  *) echo "usage: redesign.sh init | status | release FAMILY | run --machine M --gpus G [G ...] [--no-scope] [--eval-slots N]" >&2; exit 2 ;;
esac
