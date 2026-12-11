#!/usr/bin/env bash
# Redesign setup on the A6000 workstation (review round 3, RD-03). Run from the unpacked transfer directory:
#   bash setup_remote_r1.sh DEST        (e.g. ~/kevin_dreamcatcher_r1; must not exist)
# Creates a new, separate checkout pinned to the reviewed redesign commit, installs its own pixi environment, unpacks
# the r1 data, re-validates it against its inventory, installs the redesign manifest under runs/camgame/jobs_r1 and
# prints the runner command. Touches nothing outside DEST.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); DEST=${1:?destination directory}
[ ! -e "$DEST" ] || { echo "refusing: $DEST exists" >&2; exit 2; }
(cd "$HERE" && sha256sum -c --quiet SHA256SUMS) || { echo "checksum mismatch" >&2; exit 3; }
git clone -q "$HERE/dreamcatcher_r1.bundle" "$DEST"; cd "$DEST"; git checkout -q "$(cat "$HERE/COMMIT")"; git remote remove origin
PIXI=${PIXI:-$(command -v pixi || echo "$HOME/.pixi/bin/pixi")}
[ -x "$PIXI" ] || { echo "pixi not found (https://pixi.sh) or set PIXI" >&2; exit 4; }
"$PIXI" install --frozen
tar -xf "$HERE/payload/r1_data.tar"
mkdir -p runs/camgame/jobs_r1; cp "$HERE/payload/manifest_r1.json" runs/camgame/jobs_r1/manifest.json
"$PIXI" run --frozen python scripts/camgame/validate_chases.py runs/camgame/chases/r1 --train 1800 --heldout 100 --heldout-unseen 100 --mixed > /dev/null \
  && echo "r1 data re-validated" || { echo "r1 data failed validation" >&2; exit 5; }
"$PIXI" run --frozen bash scripts/camgame/redesign.sh status | grep a6000
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv || true
free -g; nproc; df -h .
echo
echo "start (detached):"
echo "  cd $DEST && PIXI=$PIXI setsid nohup $PIXI run --frozen bash scripts/camgame/redesign.sh run --machine a6000 --gpus 0 1 --gpu-fraction 0.45 --eval-slots 2 \$(systemd-run --user --scope -q true 2>/dev/null || echo --no-scope) > runs/camgame/jobs_r1/runner_a6000.out 2>&1 < /dev/null &"
