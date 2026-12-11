#!/usr/bin/env bash
# Benchmarks on the A5000, each alone on the GPU (audit 10): the optimized matched trainer (both roles, from the Stage A
# selections) and self-play in both conditions (belief, prior). Env: WM_SEEKER, WM_HIDER.
cd /home/kevin/ws/DreamCatcher-fix
export PIXI=/tmp/claude-1002/s/384434691547/scratchpad/pixi-wt
B=runs/camgame/benchmark_G; mkdir -p $B
P=runs/camgame/pilot_matched_F
run() { local L=$1; shift; rm -f $L/exit_code
  DREAMCATCHER_GPU_FRACTION=0.6 systemd-run --user --scope -q --collect --unit=dc-bench-$(basename $L)-$$ -- scripts/camgame/launch.sh $L "$@"
  until [ -f $L/exit_code ]; do sleep 20; done; echo "$(date +%H:%M) $(basename $L) exit $(cat $L/exit_code)" >> $B/bench.log; }
run $B/matched_seeker python scripts/camgame/train_matched.py --role seeker --seed 9 --cycles 3 --wm $WM_SEEKER --opponents scripted_medium \
  --configs camgame recipe_v2 ent_1e3 cov_bonus exposure --preload runs/camgame/chases/v6 --preload-rounds 200 --save-every 100 --logdir $B/matched_seeker
run $B/matched_hider python scripts/camgame/train_matched.py --role hider --seed 9 --cycles 3 --wm $WM_HIDER --opponents scripted_medium \
  --configs camgame recipe_v2 ent_1e3 hider_exposure --preload runs/camgame/chases/v6 --preload-rounds 200 --save-every 100 --logdir $B/matched_hider
for arm in belief prior; do
  run $B/selfplay_$arm python scripts/camgame/train_selfplay.py --logdir $B/selfplay_$arm --benchmark-cycles 2 --actor-input $arm \
    --init-seeker $P/seeker/s0_store_ent1e-3_covkin/$arm/final.pt --init-hider $P/hider/s0_store_ent1e-3/$arm/final.pt \
    --exposure-warmup 1000 --exposure-min-auc 0
done
echo "$(date +%H:%M) done" >> $B/bench.log
