#!/usr/bin/env bash
# Stage 2 alternating frozen-opponent self-play for one (method, seed) chain (AGENTS.md §9,
# docs/LAB_RUNBOOK.md §8):
#
#   DRY_RUN=1 bash scripts/lab/run_stage2_chain.sh ours 0        # print the phase plan, start nothing
#   bash scripts/lab/run_stage2_chain.sh ours 0 [PHASES=8]       # run the chain detached (safe to re-run)
#
# Phases k = 1..PHASES alternate Hider (odd k), Seeker (even k). Phase k trains only its role and produces
# that role's generation g = ceil(k / 2): phase 1 -> gen1_hider, 2 -> gen1_seeker, 3 -> gen2_hider, ...
#   * new logdir runs/s2/<method>/s<seed>/phase<k>_<role>, FIFO replay capped at 150k (config block stage2);
#   * weights from the role's previous generation gen<g-1>_<role> (gen0 = the Stage 1 gen0_<role>.pt),
#     fresh optimizer;
#   * prefill 10k steps with the loaded policy, 5k world-model-only updates, then 100k env steps;
#   * opponent pool:<gens dir>: per episode 50% the other role's latest generation, 30% its older ones,
#     20% the scripted bot (80/20 while only one generation exists);
#   * env seed <seed>*100 + k, so phases do not replay the same episode stream.
# At the end of phase k: <logdir>/gen<g>_<role>.pt is copied to runs/s2/<method>/s<seed>/gens/ (never
# overwritten; its run_meta.json goes next to it as gen<g>_<role>.run_meta.json), then the new generation
# plays every generation of the other role (eval/crossplay_gen<g>_<role>.json). After the last phase the
# full matrix is written to eval/crossplay_full.json.
#
# Phases run strictly in order in one detached process (runs/s2/<method>/s<seed>/_chain). A failed phase
# stops the chain; re-running the command resumes at the first phase whose generation is missing
# (NM512 resumes that phase from its latest.pt when it has one). Refuses to start, and re-checks before
# every phase, if hideseek/env differs from the env-v3 tag (FORCE=1 overrides; recorded in run_meta.json).
#
# Environment: GPU (0; "cpu" for CPU), DEVICE (cuda:0, or cpu), EXTRA_CONFIGS (e.g. "smoke_tiny stage2_smoke"
#   for a test), EXTRA_ARGS, S1 (runs/s1/<method>: where gen0_<role>.pt files are), CROSSPLAY_EPISODES (200
#   per cell), CROSSPLAY_ENVS (32), RUNS, FORCE, DRY_RUN.
source "$(dirname "$0")/common.sh"

METHOD="${1:-}"; SEED="${2:-}"; PHASES="${3:-8}"
[[ "$METHOD" =~ ^(ours|dv3)$ && "$SEED" =~ ^[0-9]+$ && "$PHASES" =~ ^[1-9][0-9]*$ ]] \
  || die "usage: run_stage2_chain.sh {ours|dv3} SEED [PHASES]"
GPU="${GPU:-0}"
DEVICE="${DEVICE:-$([[ $GPU == cpu ]] && echo cpu || echo cuda:0)}"
EXTRA_CONFIGS="${EXTRA_CONFIGS:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
S1="${S1:-$RUNS/s1/$METHOD}"
CROSSPLAY_EPISODES="${CROSSPLAY_EPISODES:-200}"
CROSSPLAY_ENVS="${CROSSPLAY_ENVS:-32}"
FORCE="${FORCE:-0}"
CHAIN="$RUNS/s2/$METHOD/s$SEED"
GENS="$CHAIN/gens"

phase_role() { if (( $1 % 2 == 1 )); then echo hider; else echo seeker; fi; }
phase_gen() { echo $(( ($1 + 1) / 2 )); }  # generation index that phase k produces for its role

# copy_gen SRC DST: copy a generation checkpoint into gens/ (never overwrite) with its run_meta sidecar.
copy_gen() {
  local src="$1" dst="$2"
  [[ -s "$src" ]] || die "missing $src"
  if [[ -e "$dst" ]]; then
    cmp -s "$src" "$dst" || die "$dst exists and differs from $src; refusing to overwrite"
  else
    cp "$src" "$dst.tmp" && mv "$dst.tmp" "$dst"
    log "copied $(rel "$src") -> $(rel "$dst")"
  fi
  local meta="$(dirname "$src")/run_meta.json" side="${dst%.pt}.run_meta.json"
  [[ -s "$meta" && ! -e "$side" ]] && cp "$meta" "$side"
  return 0
}

crossplay() {  # crossplay OUT [--only gen<k>_<role>]
  local out="$1"; shift
  [[ -s "$out" ]] && { log "skip $(rel "$out"): exists"; return 0; }
  $PY -m hideseek.eval.crossplay --gen-dir "$GENS" --dreamer-configs hideseek "$METHOD" $EXTRA_CONFIGS \
    --episodes-per-cell "$CROSSPLAY_EPISODES" --envs "$CROSSPLAY_ENVS" --device "$DEVICE" --out "$out" "$@"
}

plan() {
  echo "# DRY_RUN: Stage 2 chain $METHOD seed $SEED, $PHASES phases, GPU $GPU, chain dir $(rel "$CHAIN")"
  local role
  for role in seeker hider; do
    local g0="$S1/$role/s$SEED/gen0_$role.pt"
    printf ' 0. gen0_%-6s from %s  [%s]\n' "$role" "$(rel "$g0")" "$([[ -s $g0 ]] && echo found || echo MISSING)"
  done
  local k g state logdir
  for (( k = 1; k <= PHASES; k++ )); do
    role="$(phase_role "$k")"; g="$(phase_gen "$k")"; logdir="$CHAIN/phase${k}_$role"
    if [[ -s "$GENS/gen${g}_$role.pt" ]]; then state="done"
    elif [[ -s "$logdir/latest.pt" ]]; then state="resume from latest.pt"
    else state="pending"; fi
    printf '%2d. %-6s %s  [%s]\n    init_from %s, opponent pool:%s (%s generations), save gen%d_%s, seed %d\n' \
      "$k" "$role" "$(rel "$logdir")" "$state" "$(rel "$GENS/gen$(( g - 1 ))_$role.pt")" "$(rel "$GENS")" \
      "$([[ $role == hider ]] && echo seeker || echo hider)" "$g" "$role" "$(( SEED * 100 + k ))"
  done
}

run_chain() {
  [[ "$GPU" == cpu ]] && export CUDA_VISIBLE_DEVICES="" || export CUDA_VISIBLE_DEVICES="$GPU"
  export HIDESEEK_METHOD="$METHOD" HIDESEEK_FORCE="$FORCE"
  check_env_frozen
  mkdir -p "$GENS" "$CHAIN/eval"
  local role k g gen logdir
  for role in seeker hider; do copy_gen "$S1/$role/s$SEED/gen0_$role.pt" "$GENS/gen0_$role.pt"; done
  for (( k = 1; k <= PHASES; k++ )); do
    role="$(phase_role "$k")"; g="$(phase_gen "$k")"; gen="gen${g}_$role"; logdir="$CHAIN/phase${k}_$role"
    if [[ -s "$GENS/$gen.pt" ]]; then
      log "phase $k ($role): done"
    else
      check_env_frozen
      if [[ ! -s "$logdir/$gen.pt" ]]; then
        mkdir -p "$logdir"
        log "phase $k ($role): training in $(rel "$logdir")"
        # status.sh / stop_run.sh see the phase as part of the chain: run.pid = the chain's process group.
        ps -o pgid= -p $$ | tr -d ' ' > "$logdir/run.pid"; rm -f "$logdir/exit_code" "$logdir/stopped"
        echo "$GPU" > "$logdir/slot"
        local rc=0
        $PY dreamer/nm512/dreamer.py --configs hideseek "$METHOD" stage2 $EXTRA_CONFIGS --task "hideseek_$role" \
          --seed "$(( SEED * 100 + k ))" --logdir "$logdir" --init_from "$GENS/gen$(( g - 1 ))_$role.pt" \
          --opponent "pool:$GENS" --save_gen "$gen" $EXTRA_ARGS >> "$logdir/train.log" 2>&1 || rc=$?
        echo "$rc" > "$logdir/exit_code"; echo done > "$logdir/run.pid"
        (( rc == 0 )) || die "phase $k ($role) failed (exit $rc, see $(rel "$logdir")/train.log); re-run this command to resume it"
      fi
      copy_gen "$logdir/$gen.pt" "$GENS/$gen.pt"
    fi
    crossplay "$CHAIN/eval/crossplay_$gen.json" --only "$gen" \
      || die "cross-play after phase $k failed; re-run this command to retry it"
  done
  crossplay "$CHAIN/eval/crossplay_full.json" || die "full cross-play failed; re-run this command to retry it"
  log "chain $METHOD seed $SEED: all $PHASES phases done"
}

if [[ "${DRY_RUN:-0}" == "1" ]]; then plan; exit 0; fi
if [[ "${CHAIN_FOREGROUND:-0}" == "1" ]]; then run_chain; exit 0; fi
check_env_frozen
for role in seeker hider; do
  [[ -s "$S1/$role/s$SEED/gen0_$role.pt" ]] || die "Stage 1 checkpoint $S1/$role/s$SEED/gen0_$role.pt is missing"
done
export RUNS FORCE GPU DEVICE EXTRA_CONFIGS EXTRA_ARGS S1 CROSSPLAY_EPISODES CROSSPLAY_ENVS
mkdir -p "$CHAIN"
start_detached "$CHAIN/_chain" env CHAIN_FOREGROUND=1 bash "$LAB_DIR/run_stage2_chain.sh" "$METHOD" "$SEED" "$PHASES"
log "chain runs detached; watch it with: tail -f $CHAIN/_chain/train.log   (status: bash scripts/lab/status.sh s2/)"
