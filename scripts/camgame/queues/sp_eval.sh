#!/usr/bin/env bash
# Progress of a self-play run (audit 10.5): every snapshot at cycle 0 (gen1) and every 10 cycles, greedy, on the same 40
# development rounds (seeds 30000-30039, training maps): each role vs the scripted medium opponent and vs the frozen
# initial opponent (gen1 of the other role). Usage: sp_eval.sh <selfplay logdir>
cd /home/kevin/ws/DreamCatcher-fix
PY=/home/kevin/ws/DreamCatcher/.pixi/envs/default/bin/python
R=$1; name=$(basename $R); E=runs/camgame/eval/selfplay/$name; mkdir -p $E
ev() { local s=$1 h=$2 out=$3; [ -s $out ] && return
  OMP_NUM_THREADS=2 PYTHONPATH=$PWD systemd-run --user --scope -q --collect -p MemoryMax=6G --unit=dc-spev-$name-$(basename $out .json)-$$ -- \
    $PY scripts/camgame/evaluate.py --seeker $s --hider $h --rounds 40 --seed0 30000 --envs 20 --workers 6 --maps train --out $out > ${out%.json}.log 2>&1
  echo "$(date +%H:%M) $(basename $out) $([ -s $out ] && echo ok || echo MISSING)" >> $E/eval.log; }
while true; do
  for js in $(ls $R/gens/gen*_seeker.json 2>/dev/null | sort -V); do
    k=$(basename $js _seeker.json); cyc=$(python3 -c "import json;print(json.load(open('$js'))['cycle'])")
    [ -f $R/gens/${k}_hider.pt ] || continue
    if [ $((cyc % 10)) -eq 0 ] || [ -f $R/done -a "$js" = "$(ls $R/gens/gen*_seeker.json | sort -V | tail -1)" ]; then
      ev agent:$R/gens/${k}_seeker.pt scripted_medium $E/c${cyc}_seeker_vs_scripted.json
      ev agent:$R/gens/${k}_seeker.pt agent:$R/gens/gen1_hider.pt $E/c${cyc}_seeker_vs_gen1.json
      ev scripted_medium agent:$R/gens/${k}_hider.pt $E/c${cyc}_hider_vs_scripted.json
      ev agent:$R/gens/gen1_seeker.pt agent:$R/gens/${k}_hider.pt $E/c${cyc}_hider_vs_gen1.json
    fi
  done
  [ -f $R/done ] && break
  sleep 120
done
echo "$(date +%H:%M) done" >> $E/eval.log
