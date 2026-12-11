#!/usr/bin/env bash
# Build the transfer for the second workstation (docs/CAMGAME_AUDIT.md 10.10): a git bundle of the reviewed commit, the
# v6 recorded data, the vanilla world models with their provenance, the job manifest, and SHA256SUMS. Only completed,
# stable files are copied (each checkpoint is loaded once to make sure it is not being written). Usage (repo root):
#   scripts/camgame/transfer/make_bundle.sh [OUT_DIR]      (default runs/camgame/transfer/a6000)
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=${1:-runs/camgame/transfer/a6000}; rm -rf "$OUT"; mkdir -p "$OUT/payload"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "refusing: tracked files modified" >&2; exit 2; }
COMMIT=$(git rev-parse HEAD)
git bundle create "$OUT/dreamcatcher.bundle" "$(git rev-parse --abbrev-ref HEAD)"
PY=${PY:-python}
FILES=(runs/camgame/chases/v6 runs/camgame/tracker_VA/seeker_s0/ckpt_15000.pt runs/camgame/tracker_VA/seeker_s0/run_meta.json
       runs/camgame/tracker_VA/hider_s0/ckpt_21000.pt runs/camgame/tracker_VA/hider_s0/run_meta.json
       runs/camgame/tracker_V/seeker_s0/run_meta.json runs/camgame/tracker_V/hider_s0/run_meta.json
       runs/camgame/tracker_VA/seeker_s0/eval runs/camgame/tracker_VA/hider_s0/eval)
for ck in runs/camgame/tracker_VA/seeker_s0/ckpt_15000.pt runs/camgame/tracker_VA/hider_s0/ckpt_21000.pt; do
  $PY -c "import torch;torch.load('$ck',map_location='cpu',weights_only=False)" || { echo "$ck does not load" >&2; exit 3; }; done
tar -cf "$OUT/payload/runs.tar" "${FILES[@]}"
$PY - "$OUT" <<'PY'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
m = json.loads(pathlib.Path("runs/camgame/jobs/manifest.json").read_text())
m["jobs"] = [j for j in m["jobs"] if j["machine"] == "a6000"]
(out / "payload" / "manifest_a6000.json").write_text(json.dumps(m, indent=1))
PY
cp scripts/camgame/transfer/setup_remote.sh "$OUT/"
echo "$COMMIT" > "$OUT/COMMIT"
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
(cd "$OUT" && tar -tf payload/runs.tar | sort > payload/runs.tar.list)
du -sh "$OUT"; echo "commit $COMMIT"
