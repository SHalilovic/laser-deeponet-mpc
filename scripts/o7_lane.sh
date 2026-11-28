#!/usr/bin/env bash
# Option O7: one lane of the computation; run/stage.sh O7 starts all lanes.
# Lanes wait for each other through files, so they can all be started at once; each is restartable
# (finished models, rounds and runs are skipped).
#   bash scripts/o7_lane.sh prep        data, 7 trainings (MSD-H s0-s4, TiDE s3-s4), checks, offline test
#   bash scripts/o7_lane.sh mpc-tide    TiDE MPC (s0-s2, ensemble): calibration, Table 2, family    (after prep)
#   bash scripts/o7_lane.sh mpc-msdh    MSD-H MPC: the same                                        (after prep)
#   bash scripts/o7_lane.sh pol-tide    policy on the TiDE ensemble: w_h, training, evaluation      (after the TiDE calibration)
#   bash scripts/o7_lane.sh pol-msdh    policy on the MSD-H ensemble                                (after the MSD-H calibration)
#   bash scripts/o7_lane.sh final       latency (quiet GPU), checks, summary, manifest              (after all others)
# Settings (environment variables, defaults in brackets):
#   NCL [3]      parallel closed-loop processes per lane (each: lock-step batches on one batched plant)
#   BATCH [6]    runs per lock-step batch; GPU memory about 0.45 GB per run, so one process needs about 0.45 x BATCH GB
#   RBATCH [BATCH]  paths per batched plant in the policy training rollouts (grouping only; O5 used 16)
#   NTRAIN [7]   parallel trainings in the prep lane;  NPAR [3]  parallel policy trainings
#   GPU [0]      GPU id (comma list: processes are spread round-robin);  COMPILE [1];  DEVICE [cuda]
#   SMOKE_NSIM, SMOKE_SETTLE, SMOKE_EPOCHS, SMOKE_PATHS, SMOKE_STATES, SMOKE_CALLS   (smoke tests only)
set -uo pipefail
cd "$(dirname "$0")/.."
LANE=${1:?"lane: prep | mpc-tide | mpc-msdh | pol-tide | pol-msdh | final"}
NCL=${NCL:-3}; BATCH=${BATCH:-6}; RBATCH=${RBATCH:-$BATCH}; NTRAIN=${NTRAIN:-7}; NPAR=${NPAR:-3}; GPU=${GPU:-0}; DEVICE=${DEVICE:-cuda}; COMPILE=${COMPILE:-1}
CFLAG=""; [ "$COMPILE" = "1" ] && CFLAG="--compile"
NX=""; [ -n "${SMOKE_NSIM:-}" ] && NX="--n-sim $SMOKE_NSIM"
EX=""; [ -n "${SMOKE_EPOCHS:-}" ] && EX="--max-epochs $SMOKE_EPOCHS"
SM=""
[ -n "${SMOKE_NSIM:-}" ] && SM="$SM --n-sim $SMOKE_NSIM"
[ -n "${SMOKE_EPOCHS:-}" ] && SM="$SM --epochs0 $SMOKE_EPOCHS --epochs-round $SMOKE_EPOCHS"
[ -n "${SMOKE_PATHS:-}" ] && SM="$SM --paths $SMOKE_PATHS"
DG=""; [ -n "${SMOKE_STATES:-}" ] && DG="--n-states $SMOKE_STATES"
LT=""; [ -n "${SMOKE_CALLS:-}" ] && LT="--n-calls $SMOKE_CALLS"
IFS=',' read -ra GPUS <<< "$GPU"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p logs
TAG="O7_${LANE}"
echo $$ > "logs/${TAG}.pid"
ps -o pgid= -p $$ | tr -d ' ' > "logs/${TAG}.pgid"
rm -f "logs/${TAG}.done" "logs/${TAG}.failed"

say() { echo "[$(date '+%F %T')] O7 $LANE: $*"; }
die() { say "FAILED: $*"; touch "logs/${TAG}.failed"; exit 1; }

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

batches() {      # batches TOTAL PAR TAG cmd... : items {k} = 0..TOTAL-1, PAR at a time
  local total=$1 par=$2 tag=$3; shift 3
  local k0 k pids fail=0
  for ((k0 = 0; k0 < total; k0 += par)); do
    pids=()
    for ((k = k0; k < total && k < k0 + par; k++)); do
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
  [ "$n" = "0" ] || { say "  $n failed runs in results/$1/runs (*.failed.json); fix, delete them and restart the lane"; return 1; }
}

step() { local t0; t0=$(date +%s); say "$1"; shift; if "$@"; then say "  done in $(( ($(date +%s) - t0) / 60 )) min"; else die "$*"; fi; }

wait_for() {     # wait_for DESCRIPTION cmd... : poll every 60 s until cmd succeeds; stop if a lane it needs failed
  local what=$1; shift
  local t0; t0=$(date +%s)
  until "$@" > /dev/null 2>&1; do
    for f in logs/O7_*.failed; do [ -e "$f" ] && [ "$f" != "logs/${TAG}.failed" ] && die "lane $(basename "$f" .failed) failed; restart it first"; done
    sleep "${WAIT_S:-60}"
  done
  say "  $what available (waited $(( ($(date +%s) - t0) / 60 )) min)"
}

# ------------------------------------------------------------------------------------------ prep
lane_prep() {
  step "input check" python scripts/check_inputs.py
  step "data: S1 windows with the extended trunk and the TiDE inputs" env CUDA_VISIBLE_DEVICES="" python scripts/o7_models.py build
  step "training of 7 models (MSD-H s0-s4, TiDE L10 s3-s4), $NTRAIN at a time" \
       batches 7 "$NTRAIN" O7_train python scripts/o7_models.py train --index "{k}" --device "$DEVICE" $EX
  grep -h "best epoch" logs/O7_train_*.log || true
  step "policy-feature statistics of the TiDE members" env CUDA_VISIBLE_DEVICES="" python scripts/o7_models.py norms
  step "CasADi export = PyTorch and MPC solve test" env CUDA_VISIBLE_DEVICES="" python scripts/o7_models.py check-export ${SMOKE_STATES:+--n $SMOKE_STATES --n-solve 5}
  step "lock-step runner = batch-1 runner (production solver)" env CUDA_VISIBLE_DEVICES=${GPUS[0]} python scripts/o7_models.py check-runner --device "$DEVICE" $CFLAG ${SMOKE_NSIM:+--n-sim 8}
  step "offline test on the S4 runs (CPU)" env CUDA_VISIBLE_DEVICES="" python scripts/o7_models.py offline
}

# ------------------------------------------------------------------------------------------ MPC lanes
calibration() {  # calibration OPTION
  local opt=$1 r
  while true; do
    r=$(python scripts/opt_calibrate.py next --option "$opt") || return 1
    [ "$r" = "done" ] && break
    say "  calibration round $r"
    parallel "$NCL" "${opt}_cal" python scripts/opt_run.py --option "$opt" --step cal --round "$r" --shard "{k}" \
        --nshards "{n}" --batch "$BATCH" --device "$DEVICE" $CFLAG $NX || return 1
    check_failed "${opt}C" || return 1
    python scripts/opt_calibrate.py reduce --option "$opt" --round "$r" --settle "${SMOKE_SETTLE:-10}" >> "logs/${opt}_calibration.log" 2>&1 || return 1
    grep "^round $r" "logs/${opt}_calibration.log" | tail -n 5
  done
  python scripts/opt_calibrate.py finalize --option "$opt" >> "logs/${opt}_calibration.log" 2>&1 || return 1
  tail -n 5 "logs/${opt}_calibration.log"
}

cl_step() {      # cl_step OPTION STEP GATE
  parallel "$NCL" "${1}_${2}" python scripts/opt_run.py --option "$1" --step "$2" --shard "{k}" --nshards "{n}" \
      --batch "$BATCH" --device "$DEVICE" $CFLAG $NX || return 1
  check_failed "$3"
}

lane_mpc() {     # lane_mpc VARIANT OPTION
  local v=$1 opt=$2
  wait_for "models and checks of the prep lane" python scripts/o7_models.py ready --variant "$v"
  step "$opt: closed-loop calibration of the margins (s0-s2 and the ensemble)" calibration "$opt"
  step "$opt: Table 2 paths with and without margins" cl_step "$opt" table2 "${opt}T"
  step "$opt: geometry family (23 paths)" cl_step "$opt" family "${opt}F"
}

# ------------------------------------------------------------------------------------------ policy lanes
lane_pol() {     # lane_pol VARIANT OPTION GATE_E
  local v=$1 opt=$2 ge=$3
  wait_for "margins of the $v ensemble MPC (results/${opt}C/delta.json)" test -f "results/${opt}C/delta.json"
  step "$v policy: w_h selection (3 candidates, seed 0)" \
       batches 3 "$NPAR" "O7_${v}_wh" python scripts/o7_policy.py wh --variant "$v" --index "{k}" --device "$DEVICE" $SM
  python scripts/o7_policy.py select --variant "$v" || die "w_h selection"
  step "$v policy: training with state aggregation (seeds 0-2)" \
       batches 3 "$NPAR" "O7_${v}_train" python scripts/o7_policy.py train --variant "$v" --seed "{k}" --device "$DEVICE" --rollout-batch "$RBATCH" $CFLAG $SM
  grep -h "round\|saved" "logs/O7_${v}_train_"*.log || true
  python scripts/o7_policy.py policies --variant "$v" || die "policies"
  step "$v policy: diagnostics (monotonicity, J/J*, filter equivalence)" \
       env CUDA_VISIBLE_DEVICES="" python scripts/o7_policy.py diagnose --variant "$v" --device cpu $DG
  step "$v policy: closed-loop evaluation (87 runs)" \
       parallel "$NCL" "O7_${v}_eval" python scripts/o7_policy.py eval --variant "$v" --shard "{k}" --nshards "{n}" \
       --batch "$BATCH" --device "$DEVICE" $CFLAG $NX
  check_failed "$ge" || die "failed evaluation runs"
}

# ------------------------------------------------------------------------------------------ final
lane_final() {
  for l in prep mpc-tide mpc-msdh pol-tide pol-msdh; do wait_for "lane $l" test -f "logs/O7_${l}.done"; done
  for v in tide msdh; do
    step "$v policy: decision latency (no other O7 process running)" \
         env CUDA_VISIBLE_DEVICES=${GPUS[0]} python scripts/o7_policy.py latency --variant "$v" $LT
    step "$v policy: timed variants against the closed-loop decisions" \
         env CUDA_VISIBLE_DEVICES="" python scripts/o7_policy.py check-cl --variant "$v"
  done
  step "summary" python scripts/o7_summarize.py
  python scripts/o7_manifest.py --started "$STARTED" --runtime $(( $(date +%s) - T0 )) --exit 0 || say "manifest not written"
}

T0=$(date +%s); STARTED=$(date -u +%Y-%m-%dT%H:%M:%SZ)
say "lane started (NCL=$NCL BATCH=$BATCH RBATCH=$RBATCH NTRAIN=$NTRAIN NPAR=$NPAR GPU=$GPU COMPILE=$COMPILE DEVICE=$DEVICE)"
case "$LANE" in
  prep) lane_prep ;;
  mpc-tide) lane_mpc tide O7A ;;
  mpc-msdh) lane_mpc msdh O7B ;;
  pol-tide) lane_pol tide O7A O7AE ;;
  pol-msdh) lane_pol msdh O7B O7BE ;;
  final) lane_final ;;
  *) die "unknown lane $LANE" ;;
esac
touch "logs/${TAG}.done"
say "lane finished in $(( ($(date +%s) - T0) / 60 )) min"
if [ "$LANE" = "final" ]; then
  say "all lanes done; outputs in results/, runs/, policies/ and models/msdh_s*, models/tide_L10_s*"
fi
