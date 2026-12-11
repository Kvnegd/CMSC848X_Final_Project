#!/usr/bin/env bash
# Stage A early stop (audit 10.3), v2 (audit 10.7): after each new checkpoint diagnosis of runs/camgame/tracker_A/<role>_s0,
# stop THAT run when two consecutive checkpoints improved the dev seen-then-lost log score by < 2% and the error by < 0.1 m.
# The target is the exact run: the python process inside the process group recorded in <logdir>/run.pid whose command
# line carries "--logdir <logdir>" (never a pattern that a baseline tracker of the same role could also match). It is
# stopped only between checkpoints (not within 60 updates of the next one), and the last checkpoint must load.
cd /home/kevin/ws/DreamCatcher-fix
role=$1; D=runs/camgame/diagnosis/stageA; L=runs/camgame/tracker_A/${role}_s0; LOG=$D/watch.log
PY=/home/kevin/ws/DreamCatcher/.pixi/envs/default/bin/python
until [ -f $L/run.pid ]; do sleep 30; done
while [ ! -f $L/exit_code ]; do
  verdict=$(python3 - "$role" <<'PY'
import json, pathlib, sys
role = sys.argv[1]; D = pathlib.Path("runs/camgame/diagnosis/stageA")
rows = []
for p in sorted(D.glob(f"{role}_*.json"), key=lambda p: 12000 if "start" in p.name else int(p.stem.split("_")[-1])):
    if p.name.endswith("selection.json"): continue
    m = json.loads(p.read_text())["localization"]["model"]["seen_then_lost"]
    rows.append((p.name, m["nll"]["mean"], m["err_mean_m"]["mean"]))
small = [(b[1] - a[1]) > -0.02 * a[1] and (a[2] - b[2]) < 0.1 for a, b in zip(rows, rows[1:])]
print("stop" if len(small) >= 2 and small[-1] and small[-2] else "go", rows[-1][0] if rows else "")
PY
)
  if [[ $verdict == stop* ]]; then
    u=$(tail -1 $L/metrics.jsonl | python3 -c "import json,sys;print(json.loads(sys.stdin.read())['update'])")
    if [ $(( (u / 3000 + 1) * 3000 - u )) -gt 60 ]; then
      pgid=$(cat $L/run.pid)
      pid=$(pgrep -g "$pgid" -f -- "^python[^ ]* scripts/camgame/train_tracker.py .*--logdir $L( |$)")
      if [ -n "$pid" ]; then
        kill -TERM "$pid"
        echo "$(date +%H:%M) early stop $role (pid $pid in pgid $pgid, logdir $L) after ${verdict#stop }" >> $LOG
        touch $L/stopped_early
        last=$(ls $L/ckpt_*.pt | sort -t_ -k3 -n | tail -1)
        $PY -c "import torch;torch.load('$last',map_location='cpu');print('ok')" > /dev/null 2>&1 \
          && echo "$(date +%H:%M) $role last checkpoint $last loads" >> $LOG || echo "$(date +%H:%M) FAILED: $last does not load" >> $LOG
        break
      else
        echo "$(date +%H:%M) early stop $role: no process found for $L in pgid $pgid" >> $LOG; break
      fi
    fi
  fi
  sleep 60
done
