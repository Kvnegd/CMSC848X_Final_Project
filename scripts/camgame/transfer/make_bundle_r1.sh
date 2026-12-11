#!/usr/bin/env bash
# Redesign transfer for the A6000 workstation (review round 3, RD-03), built from the redesign manifest: a git bundle of
# the reviewed redesign commit, the validated r1 data (all splits, manifests and validation.json with per-file digests)
# and runs/camgame/jobs_r1/manifest.json (all jobs; each machine's runner launches only its own). The A6000 jobs train
# the four world models from scratch, so no checkpoint travels in this direction. Usage (repo root, clean tree):
#   PY=python scripts/camgame/transfer/make_bundle_r1.sh [OUT]       (default runs/camgame/transfer/a6000_r1)
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=${1:-runs/camgame/transfer/a6000_r1}; rm -rf "$OUT"; mkdir -p "$OUT/payload"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "refusing: tracked files modified" >&2; exit 2; }
PY=${PY:-python}
M=runs/camgame/jobs_r1/manifest.json
[ -f "$M" ] || { echo "no $M (scripts/camgame/redesign.sh init first)" >&2; exit 3; }
DATA=$($PY -c "import json;print(sorted({j['data'] for j in json.load(open('$M'))['jobs']})[0])")
$PY -c "import json,sys;v=json.load(open('$DATA/validation.json'));sys.exit(0 if v['valid'] else 1)" || { echo "$DATA not validated" >&2; exit 4; }
git bundle create "$OUT/dreamcatcher_r1.bundle" "$(git rev-parse --abbrev-ref HEAD)"
git rev-parse HEAD > "$OUT/COMMIT"
tar -cf "$OUT/payload/r1_data.tar" "$DATA"
cp "$M" "$OUT/payload/manifest_r1.json"
cp scripts/camgame/transfer/setup_remote_r1.sh "$OUT/"
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
du -sh "$OUT"; cat "$OUT/COMMIT"
