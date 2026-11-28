#!/usr/bin/env bash
# Whole chain of one stage (O1-O6), restartable: finished runs, rounds, models and windows are skipped.
#   LMPC_OPTION=O2 bash scripts/opt_chain.sh      (or: bash run/stage.sh O2)
# Settings (environment variables, defaults in brackets):
#   NCL [6]      parallel closed-loop processes (each: one CPU core for IPOPT, one batch-1 plant on the GPU)
#   NTRAIN [5]   parallel trainings (O3)
#   NPAR [3]     parallel TiDE trainings (O6)
#   GPU [0]      GPU id (comma list: processes are spread round-robin)
#   COMPILE [1]  torch.compile the solver right-hand side (as in v3)
#   DEVICE [cuda]
#   SMOKE_NSIM, SMOKE_SETTLE, SMOKE_EPOCHS, SMOKE_STATES   short runs (smoke tests only)
set -uo pipefail
cd "$(dirname "$0")/.."
OPT=${LMPC_OPTION:-$(cat OPTION 2>/dev/null)}
[ -n "$OPT" ] || { echo "set the stage, e.g. LMPC_OPTION=O2 bash scripts/opt_chain.sh"; exit 1; }
export LMPC_OPTION=$OPT
[ "$OPT" = "O5" ] && exec bash scripts/o5_chain.sh      # option O5 has its own chain
NCL=${NCL:-6}; NTRAIN=${NTRAIN:-5}; GPU=${GPU:-0}; DEVICE=${DEVICE:-cuda}; COMPILE=${COMPILE:-1}
CFLAG=""; [ "$COMPILE" = "1" ] && CFLAG="--compile"
NX=""; [ -n "${SMOKE_NSIM:-}" ] && NX="--n-sim $SMOKE_NSIM"
EX=""; [ -n "${SMOKE_EPOCHS:-}" ] && EX="--max-epochs $SMOKE_EPOCHS"
IFS=',' read -ra GPUS <<< "$GPU"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p logs
echo $$ > "logs/${OPT}_chain.pid"
ps -o pgid= -p $$ | tr -d ' ' > "logs/${OPT}_chain.pgid"

say() { echo "[$(date '+%F %T')] $OPT: $*"; }

parallel() {     # parallel N TAG cmd... ({k}, {n} replaced); fails if any copy fails
  local n=$1 tag=$2; shift 2
  local pids=() k
  for ((k = 0; k < n; k++)); do
    local gpu=${GPUS[$((k % ${#GPUS[@]}))]}
    local args=("${@//\{k\}/$k}"); args=("${args[@]//\{n\}/$n}")
    CUDA_VISIBLE_DEVICES=$gpu "${args[@]}" > "logs/${tag}_${k}.log" 2>&1 &
    pids+=($!)
  done
  say "  $tag: $n processes (logs/${tag}_*.log)"
  local fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ $fail = 0 ] || { say "  $tag: a process failed (see logs/${tag}_*.log)"; return 1; }
}

check_failed() {  # stop if any run of the gate failed
  local n
  n=$(ls "results/$1/runs/"*.failed.json 2>/dev/null | wc -l)
  [ "$n" = "0" ] || { say "  $n failed runs in results/$1/runs (*.failed.json); fix, delete them and restart"; return 1; }
}

step() { local t0; t0=$(date +%s); say "$1"; shift; if "$@"; then say "  done in $(( ($(date +%s) - t0) / 60 )) min"; else say "FAILED: $*"; exit 1; fi; }

cl_step() {      # cl_step STEP GATE [extra args]
  local s=$1 gate=$2; shift 2
  parallel "$NCL" "${OPT}_${s}" python scripts/opt_run.py --step "$s" --shard "{k}" --nshards "{n}" \
      --device "$DEVICE" $CFLAG $NX "$@" || return 1
  check_failed "$gate"
}

calibration() {
  local r
  while true; do
    r=$(python scripts/opt_calibrate.py next) || return 1
    [ "$r" = "done" ] && break
    say "  calibration round $r"
    cl_step cal "${OPT}C" --round "$r" || return 1
    python scripts/opt_calibrate.py reduce --round "$r" --settle "${SMOKE_SETTLE:-10}" >> "logs/${OPT}_calibration.log" 2>&1 || return 1
    grep "^round $r" "logs/${OPT}_calibration.log" | tail -n 7
  done
  python scripts/opt_calibrate.py finalize >> "logs/${OPT}_calibration.log" 2>&1 || return 1
  tail -n 6 "logs/${OPT}_calibration.log"
}

o3_data() {
  cl_step data O3D || return 1
  python scripts/o3_build_windows.py > logs/O3_windows.log 2>&1 || return 1
  tail -n 1 logs/O3_windows.log
}

o3_train() {
  parallel "$NTRAIN" O3_train python scripts/o3_train.py --shard "{k}" --nshards "{n}" --device "$DEVICE" $EX || return 1
  grep "cl_corner" logs/O3_train_*.log | grep "val RMSE" || true
}

o6_lstm() {
  CUDA_VISIBLE_DEVICES="" python scripts/o6_lstm_check.py ${SMOKE_STATES:+--n $SMOKE_STATES --n-solve 5} > logs/O6_lstm_check.log 2>&1 || return 1
  tail -n 4 logs/O6_lstm_check.log
}

T0=$(date +%s); STARTED=$(date -u +%Y-%m-%dT%H:%M:%SZ)
say "chain started (NCL=$NCL GPU=$GPU COMPILE=$COMPILE DEVICE=$DEVICE)"
step "input check" python scripts/check_inputs.py
if [ "$OPT" = "O6" ]; then
  step "O6: LSTM in the NLP (CasADi = PyTorch) and MPC solve test" o6_lstm
  say "O6: TiDE branch started in the background (logs/O6_tide.log)"
  NPAR=${NPAR:-3} GPU=$GPU DEVICE=$DEVICE bash scripts/o6_tide_chain.sh > logs/O6_tide.log 2>&1 &
  TIDEPID=$!
fi
if [ "$OPT" = "O3" ]; then
  step "O3 closed-loop training data (100 MPC runs with exploration noise) and windows" o3_data
  step "O3 training of cl_corner_s0..s4" o3_train
  say "O3 offline evaluation started in the background (logs/O3_offline.log)"
  CUDA_VISIBLE_DEVICES="" python scripts/o3_offline_eval.py > logs/O3_offline.log 2>&1 &
  OFFPID=$!
fi
step "closed-loop calibration of the margins" calibration
step "Table 2 paths (vertical, spiral, diagonal)" cl_step table2 "${OPT}T"
step "geometry family (23 paths)" cl_step family "${OPT}F"
if [ "$OPT" = "O6" ]; then
  step "v3 corner MPC seeds 1-2 on the family (matched reference for the LSTM)" cl_step v3fam O6V
  say "waiting for the TiDE branch"
  if wait "$TIDEPID"; then tail -n 6 logs/O6_tide.log; else say "TiDE branch failed (logs/O6_tide.log)"; exit 1; fi
fi
if [ "$OPT" = "O3" ]; then
  say "waiting for the offline evaluation"
  wait "$OFFPID" || say "offline evaluation failed (logs/O3_offline.log)"
fi
step "summary" python scripts/opt_summarize.py
python scripts/opt_manifest.py --started "$STARTED" --runtime $(( $(date +%s) - T0 )) --exit 0 || say "manifest not written"
say "chain finished in $(( ($(date +%s) - T0) / 60 )) min; outputs in results/, runs/ (and models/cl_corner_s*, data_o3/ for O3; models/tide_* for O6)"
