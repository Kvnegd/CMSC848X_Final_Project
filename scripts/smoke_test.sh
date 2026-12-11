#!/usr/bin/env bash
# One-command end-to-end verification of the scaffold (CPU only, no GPU needed).
#
#   bash scripts/smoke_test.sh            # full check (~10-15 min on a laptop)
#   QUICK=1 bash scripts/smoke_test.sh    # skip the slow pytest tier
#
# Steps:
#   1. pytest -q (fast tier) and, unless QUICK=1, pytest -q -m slow (speed + bot benchmarks)
#   2. NM512 CLI smoke for every method x role ({dv3, ours} x {seeker, hider}) with the
#      `smoke_tiny` config: prefill, train, eval, ckpt_every, save_gen
#   3. warm start: init_from the ours/seeker gen file, with prefill_policy agent and pretrain 0
#   4. PPO baseline smoke (both roles, 2k steps)
#   5. evaluator smoke (Dreamer + PPO + scripted) and a cross-play smoke over the gen files
# Everything is written under runs/smoke_test/ (git-ignored) and removed first.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""          # prove CPU-only reproducibility (patch 10)
OUT=runs/smoke_test
rm -rf "$OUT"
mkdir -p "$OUT"
PY="pixi run --frozen python"
step() { printf '\n=== [%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

step "1/5 pytest"
pixi run --frozen pytest -q -p no:warnings
if [[ "${QUICK:-0}" != "1" ]]; then pixi run --frozen pytest -q -m slow -p no:warnings; fi

step "2/5 NM512 CLI smoke: {dv3, ours} x {seeker, hider}"
for method in dv3 ours; do
  for role in seeker hider; do
    dir="$OUT/$method/$role"
    mkdir -p "$dir"
    $PY dreamer/nm512/dreamer.py --configs hideseek "$method" smoke_tiny --task "hideseek_$role" \
        --save_gen "gen1_$role" --logdir "$dir" > "$dir.log" 2>&1 || { tail -n 30 "$dir.log"; exit 1; }
    for f in latest.pt ckpt_300.pt "gen1_$role.pt" metrics.jsonl; do
      [[ -s "$dir/$f" ]] || { echo "missing $dir/$f"; exit 1; }
    done
    if [[ "$method" == "ours" ]]; then grep -q '"aux_rmse_occ_m"' "$dir/metrics.jsonl" || { echo "no aux metrics in $dir"; exit 1; }; fi
    echo "ok: $method/$role"
  done
done

step "3/5 warm start (init_from + prefill_policy agent + pretrain 0)"
$PY dreamer/nm512/dreamer.py --configs hideseek ours smoke_tiny --task hideseek_seeker \
    --init_from "$OUT/ours/seeker/gen1_seeker.pt" --prefill_policy agent --pretrain 0 --save_gen '' \
    --ckpt_every 0 --logdir "$OUT/ours/seeker_warm" > "$OUT/ours/seeker_warm.log" 2>&1 \
    || { tail -n 30 "$OUT/ours/seeker_warm.log"; exit 1; }
grep -q "Initialized from" "$OUT/ours/seeker_warm.log" || { echo "warm start did not load"; exit 1; }
echo "ok: warm start"

step "4/5 PPO baseline smoke"
mkdir -p "$OUT/ppo"
for role in seeker hider; do
  $PY baselines/ppo_lstm_asym.py --role "$role" --total-steps 2048 --num-envs 8 --num-steps 64 \
      --device cpu --save-every 0 --logdir "$OUT/ppo/$role" > "$OUT/ppo/$role.log" 2>&1 \
      || { tail -n 30 "$OUT/ppo/$role.log"; exit 1; }
  [[ -s "$OUT/ppo/$role/ppo_final.pt" && -s "$OUT/ppo/$role/throughput.json" ]]
  echo "ok: ppo/$role"
done

step "5/5 evaluator, cross-play, tables and mind's-eye smoke"
$PY -m hideseek.eval.evaluate --seeker "dreamer:$OUT/ours/seeker/latest.pt" --hider scripted_medium \
    --dreamer-configs hideseek ours smoke_tiny --device cpu --n-per-preset 2 --envs 6 \
    --out "$OUT/eval/ours_seeker_vs_medium.json"
$PY -m hideseek.eval.evaluate --seeker scripted_medium --hider "ppo:$OUT/ppo/hider/ppo_final.pt" \
    --device cpu --n-per-preset 2 --envs 6 --out "$OUT/eval/medium_vs_ppo_hider.json"
mkdir -p "$OUT/gens"
cp "$OUT/ours/seeker/gen1_seeker.pt" "$OUT/ours/hider/gen1_hider.pt" "$OUT/gens/"
$PY -m hideseek.eval.crossplay --gen-dir "$OUT/gens" --dreamer-configs hideseek ours smoke_tiny --device cpu \
    --episodes-per-cell 3 --envs 3 --out "$OUT/eval/crossplay.json"
$PY - "$OUT/eval" <<'PYEOF'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
e = json.loads((d / "ours_seeker_vs_medium.json").read_text())
probe = e["results"]["mode"]["overall"]["probe"]["seeker"]
assert set(e["results"]) == {"mode", "sample"} and "rmse_occ_m" in probe and len(probe["rmse_imag_mean_m"]) == 15
assert json.loads((d / "medium_vs_ppo_hider.json").read_text())["results"]["sample"]["overall"]["n_episodes"] == 8
x = json.loads((d / "crossplay.json").read_text())
assert x["hiders"] == ["gen1", "scripted_medium"] and x["seekers"] == ["gen1", "scripted_medium"]
assert "intercept_vs_trail" in e["results"]["mode"]["overall"] and "probe_analysis" in e["results"]["mode"]["overall"]
print("ok: eval JSON + cross-play matrix")
PYEOF
$PY scripts/make_tables.py --runs "$OUT" --out "$OUT/tables.md" --csv "$OUT/tables.csv"
grep -q "| ours | seeker | scripted_medium | ours_seeker_vs_medium |" "$OUT/tables.md"
$PY scripts/viz/minds_eye.py record --agent "$OUT/ours/seeker/latest.pt" --dreamer-configs hideseek ours smoke_tiny \
    --device cpu --seed 10000 --out "$OUT/minds_eye/ep10000.npz"
$PY scripts/viz/minds_eye.py render --traj "$OUT/minds_eye/ep10000.npz" --frames 28 40
[[ -s "$OUT/minds_eye/ep10000.mp4" || -s "$OUT/minds_eye/ep10000.gif" ]]
echo "ok: report tables + mind's-eye video"

step "ALL SMOKE CHECKS PASSED (outputs in $OUT)"
