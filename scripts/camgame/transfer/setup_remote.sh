#!/usr/bin/env bash
# Run on the second workstation, from the unpacked transfer directory (docs/CAMGAME_AUDIT.md 10.10). Creates a NEW,
# separate checkout (never touches other repositories, environments or results), installs the pinned environment in
# it, unpacks data and checkpoints at the same repository-relative paths, verifies hashes and loading, and prints the
# runner command. Usage:  bash setup_remote.sh DEST   (e.g. ~/kevin_dreamcatcher; must not exist yet)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); DEST=${1:?destination directory}
[ ! -e "$DEST" ] || { echo "refusing: $DEST exists" >&2; exit 2; }
(cd "$HERE" && sha256sum -c --quiet SHA256SUMS) || { echo "checksum mismatch" >&2; exit 3; }
COMMIT=$(cat "$HERE/COMMIT")
git clone -q "$HERE/dreamcatcher.bundle" "$DEST"
cd "$DEST"; git checkout -q "$COMMIT"; git remote remove origin
PIXI=${PIXI:-$(command -v pixi || echo "$HOME/.pixi/bin/pixi")}
[ -x "$PIXI" ] || { echo "pixi not found: install it (https://pixi.sh) or set PIXI" >&2; exit 4; }
"$PIXI" install --frozen
tar -xf "$HERE/payload/runs.tar"
mkdir -p runs/camgame/jobs; cp "$HERE/payload/manifest_a6000.json" runs/camgame/jobs/manifest.json
"$PIXI" run --frozen python - <<'PY'
import json, hashlib, torch
from scripts.camgame import jobs as J
for j in J.load()["jobs"]:
    h = hashlib.sha256(open(j["wm"], "rb").read()).hexdigest()
    assert h == j["wm_sha256"], (j["id"], "world-model hash differs")
for ck in {j["wm"] for j in J.load()["jobs"]}:
    torch.load(ck, map_location="cpu", weights_only=False)
print("world models verified:", sorted({j["wm"] for j in J.load()["jobs"]}))
print("cuda devices:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv || true
free -g; nproc; df -h .
echo
echo "start (detached; one training process per GPU, one evaluation at a time):"
echo "  cd $DEST && PIXI=$PIXI setsid nohup $PIXI run --frozen python scripts/camgame/run_jobs.py --machine a6000 --gpus 0 1 --gpu-fraction 0.45 \$(systemctl --user is-system-running >/dev/null 2>&1 || echo --no-scope) > runs/camgame/jobs/runner_a6000.out 2>&1 < /dev/null &"
