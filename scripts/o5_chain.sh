#!/usr/bin/env bash
# Whole chain of option O5 (learned policy on the O2 ensemble), restartable: finished w_h candidates,
# policies and closed-loop runs are skipped.   bash scripts/o5_chain.sh   (or: bash run/stage.sh O5)
# Settings (environment variables, defaults in brackets):
#   NCL [8]      parallel closed-loop processes of the evaluation (policy on one CPU core, batch-1 plant on the GPU)
#   NPAR [3]     parallel trainings (w_h candidates, then seeds 0-2); 1 = one after the other
#   GPU [0]      GPU id (comma list: processes are spread round-robin)
#   COMPILE [1]  torch.compile the solver right-hand side (as in v3)
#   DEVICE [cuda]
#   SMOKE_NSIM, SMOKE_EPOCHS, SMOKE_PATHS, SMOKE_STATES, SMOKE_CALLS   short runs (smoke tests only)
set -uo pipefail
cd "$(dirname "$0")/.."
OPT=O5
NCL=${NCL:-8}; NPAR=${NPAR:-3}; GPU=${GPU:-0}; DEVICE=${DEVICE:-cuda}; COMPILE=${COMPILE:-1}
CFLAG=""; [ "$COMPILE" = "1" ] && CFLAG="--compile"
SM=""; NX=""
[ -n "${SMOKE_NSIM:-}" ] && { SM="$SM --n-sim $SMOKE_NSIM"; NX="--n-sim $SMOKE_NSIM"; }
[ -n "${SMOKE_EPOCHS:-}" ] && SM="$SM --epochs0 $SMOKE_EPOCHS --epochs-round $SMOKE_EPOCHS"
[ -n "${SMOKE_PATHS:-}" ] && SM="$SM --paths $SMOKE_PATHS"
DG=""; [ -n "${SMOKE_STATES:-}" ] && DG="--n-states $SMOKE_STATES"
LT=""; [ -n "${SMOKE_CALLS:-}" ] && LT="--n-calls $SMOKE_CALLS"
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

batches() {      # batches TOTAL TAG cmd... : TOTAL items {k} = 0..TOTAL-1, NPAR at a time
  local total=$1 tag=$2; shift 2
  local k0 k pids fail=0
  for ((k0 = 0; k0 < total; k0 += NPAR)); do
    pids=()
    for ((k = k0; k < total && k < k0 + NPAR; k++)); do
      local gpu=${GPUS[$((k % ${#GPUS[@]}))]}
      local args=("${@//\{k\}/$k}")
      CUDA_VISIBLE_DEVICES=$gpu "${args[@]}" > "logs/${tag}_${k}.log" 2>&1 &
      pids+=($!)
    done
    say "  $tag: items $k0..$((k - 1)) started (logs/${tag}_*.log)"
    for p in "${pids[@]}"; do wait "$p" || fail=1; done
  done
  [ $fail = 0 ] || { say "  $tag: a process failed (see logs/${tag}_*.log)"; return 1; }
}

check_failed() {
  local n
  n=$(ls "results/$1/runs/"*.failed.json 2>/dev/null | wc -l)
  [ "$n" = "0" ] || { say "  $n failed runs in results/$1/runs (*.failed.json); fix, delete them and restart"; return 1; }
}

step() { local t0; t0=$(date +%s); say "$1"; shift; if "$@"; then say "  done in $(( ($(date +%s) - t0) / 60 )) min"; else say "FAILED: $*"; exit 1; fi; }

wh() {
  batches 3 O5_wh python scripts/o5_policy.py wh --index "{k}" --device "$DEVICE" $SM || return 1
  python scripts/o5_policy.py select
}
train() {
  batches 3 O5_train python scripts/o5_policy.py train --seed "{k}" --device "$DEVICE" $CFLAG $SM || return 1
  grep -h "round\|saved" logs/O5_train_*.log || true
  python scripts/o5_policy.py policies
}
diagnose() { CUDA_VISIBLE_DEVICES="" python scripts/o5_policy.py diagnose --device cpu $DG > logs/O5_diagnose.log 2>&1 || return 1; tail -n 4 logs/O5_diagnose.log; }
evaluation() {
  parallel "$NCL" O5_cl python scripts/o5_run.py --shard "{k}" --nshards "{n}" --device "$DEVICE" $CFLAG $NX || return 1
  check_failed O5E
}
latency() { CUDA_VISIBLE_DEVICES=${GPUS[0]} python scripts/o5_policy.py latency $LT > logs/O5_latency.log 2>&1 || return 1; grep -c "us" logs/O5_latency.log >/dev/null; tail -n 3 logs/O5_latency.log; }
checkcl() { CUDA_VISIBLE_DEVICES="" python scripts/o5_policy.py check-cl > logs/O5_check_cl.log 2>&1 || return 1; tail -n 1 logs/O5_check_cl.log; }

T0=$(date +%s); STARTED=$(date -u +%Y-%m-%dT%H:%M:%SZ)
say "chain started (NCL=$NCL NPAR=$NPAR GPU=$GPU COMPILE=$COMPILE DEVICE=$DEVICE)"
step "input check" python scripts/check_inputs.py
step "w_h selection (3 candidates, seed 0)" wh
step "policy training with state aggregation (seeds 0-2)" train
step "diagnostics (monotonicity, J/J* against the O2 MPC, filter equivalence)" diagnose
step "closed-loop evaluation (87 runs: Table 2 paths with and without filter, 23 family paths)" evaluation
step "decision latency (no other O5 process running)" latency
step "timed variants against the closed-loop decisions" checkcl
step "summary" python scripts/o5_summarize.py
python scripts/opt_manifest.py --started "$STARTED" --runtime $(( $(date +%s) - T0 )) --exit 0 || say "manifest not written"
say "chain finished in $(( ($(date +%s) - T0) / 60 )) min; outputs in results/, runs/ and policies/"
