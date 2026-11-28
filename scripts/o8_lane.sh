#!/usr/bin/env bash
# Option O8: one lane of the computation (calibrated start-up margins, lmpc/startup.py). run/stage.sh O8 starts all lanes;
# lanes are restartable (finished rounds and runs are skipped).
#   bash scripts/o8_lane.sh mpc-msdh   MSD-H ensemble MPC: start-up calibration (96 paths, 10 steps), settled check,
#                                      Table 2, family
#   bash scripts/o8_lane.sh pol-msdh   MSD-H learned controllers s0-s2: start-up calibration (3 x 96), Table 2 + family
#   bash scripts/o8_lane.sh mpc-tide   the same for TiDE
#   bash scripts/o8_lane.sh pol-tide
#   bash scripts/o8_lane.sh final      summary and manifest (after the other lanes)
# Settings (environment variables, defaults in brackets):
#   VARIANTS ["msdh tide"]   variants of the final lane (run/stage.sh O8 starts only their lanes)
#   NCL [3]      parallel closed-loop processes per lane (each: lock-step batches on one batched plant)
#   BATCH [6]    runs per lock-step batch; GPU memory about 0.45 GB per run
#   GPU [0]      GPU id (comma list: processes spread round-robin);  COMPILE [1];  DEVICE [cuda]
#   SMOKE_NSIM, SMOKE_SETTLE, SMOKE_NSU   (smoke tests only)
set -uo pipefail
cd "$(dirname "$0")/.."
LANE=${1:?"lane: mpc-msdh | pol-msdh | mpc-tide | pol-tide | final"}
VARIANTS=${VARIANTS:-"msdh tide"}
NCL=${NCL:-3}; BATCH=${BATCH:-6}; GPU=${GPU:-0}; DEVICE=${DEVICE:-cuda}; COMPILE=${COMPILE:-1}
CFLAG=""; [ "$COMPILE" = "1" ] && CFLAG="--compile"
NX=""; [ -n "${SMOKE_NSIM:-}" ] && NX="--n-sim $SMOKE_NSIM"
IFS=',' read -ra GPUS <<< "$GPU"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p logs
TAG="O8_${LANE}"
echo $$ > "logs/${TAG}.pid"
rm -f "logs/${TAG}.done" "logs/${TAG}.failed"

say() { echo "[$(date '+%F %T')] O8 $LANE: $*"; }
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

check_failed() { # check_failed GATE PATTERN
  local n
  n=$(ls results/$1/runs/$2.failed.json 2>/dev/null | wc -l)
  [ "$n" = "0" ] || { say "  $n failed runs in results/$1/runs ($2.failed.json); fix, delete them and restart the lane"; return 1; }
}

step() { local t0; t0=$(date +%s); say "$1"; shift; if "$@"; then say "  done in $(( ($(date +%s) - t0) / 60 )) min"; else die "$*"; fi; }

opt_of() { [ "$1" = "msdh" ] && echo O8B || echo O8A; }

su_calibration() {   # su_calibration VARIANT CTRL
  local v=$1 c=$2 r g; g="$(opt_of "$v")U"
  while true; do
    r=$(python scripts/o8_run.py next --variant "$v" --ctrl "$c") || return 1
    [ "$r" = "done" ] && break
    say "  start-up round $r of $c"
    parallel "$NCL" "O8_${c}_su" python scripts/o8_run.py su-run --variant "$v" --ctrl "$c" --round "$r" --shard "{k}" \
        --nshards "{n}" --batch "$BATCH" --device "$DEVICE" $CFLAG || return 1
    check_failed "$g" "SU_r${r}__${c}*" || return 1
    python scripts/o8_run.py su-reduce --variant "$v" --ctrl "$c" --round "$r" >> "logs/O8_${c}_startup.log" 2>&1 || return 1
    tail -n 1 "logs/O8_${c}_startup.log"
  done
  python scripts/o8_run.py su-finalize --variant "$v" --ctrl "$c" >> "logs/O8_${c}_startup.log" 2>&1 || return 1
  tail -n 1 "logs/O8_${c}_startup.log"
}

run_step() {         # run_step VARIANT STEP GATE PATTERN
  parallel "$NCL" "O8_${1}_${2}" python scripts/o8_run.py run --variant "$1" --step "$2" --shard "{k}" --nshards "{n}" \
      --batch "$BATCH" --device "$DEVICE" $CFLAG $NX || return 1
  check_failed "$3" "$4"
}

lane_mpc() {         # lane_mpc VARIANT ENS
  local v=$1 c=$2 o; o=$(opt_of "$v")
  step "input check" python scripts/check_inputs.py
  step "$c: start-up calibration (96 start-up paths, 10 steps, rounds until <= 2 K)" su_calibration "$v" "$c"
  step "$c: settled check on the 8 calibration scans" run_step "$v" check "${o}K" "*"
  step "$c: settled check, v3 rule" python scripts/o8_run.py check-reduce --variant "$v"
  step "$c: Table 2 paths" run_step "$v" table2 "${o}T" "*"
  step "$c: geometry family (23 paths)" run_step "$v" family "${o}F" "*"
}

lane_pol() {         # lane_pol VARIANT PREFIX
  local v=$1 c=$2 o; o=$(opt_of "$v")
  step "input check" python scripts/check_inputs.py
  step "$c: start-up calibration of the learned controllers s0-s2 (3 x 96 paths)" su_calibration "$v" "$c"
  step "$c: Table 2 paths and family with filter (78 runs)" run_step "$v" eval "${o}E" "*"
}

wait_for() {     # wait_for DESCRIPTION cmd... : poll every 60 s; stop if a lane it needs failed
  local what=$1; shift
  until "$@" > /dev/null 2>&1; do
    for f in logs/O8_*.failed; do [ -e "$f" ] && [ "$f" != "logs/${TAG}.failed" ] && die "lane $(basename "$f" .failed) failed; restart it first"; done
    sleep "${WAIT_S:-60}"
  done
  say "  $what finished"
}

lane_final() {
  for v in $VARIANTS; do for l in mpc pol; do wait_for "lane $l-$v" test -f "logs/O8_${l}-${v}.done"; done; done
  step "summary" python scripts/o8_summarize.py --variants $VARIANTS
  python scripts/o8_manifest.py --started "$STARTED" --runtime $(( $(date +%s) - T0 )) --exit 0 || say "manifest not written"
}

T0=$(date +%s); STARTED=$(date -u +%Y-%m-%dT%H:%M:%SZ)
say "lane started (NCL=$NCL BATCH=$BATCH GPU=$GPU COMPILE=$COMPILE DEVICE=$DEVICE)"
case "$LANE" in
  mpc-msdh) lane_mpc msdh msdh_ens ;;
  pol-msdh) lane_pol msdh hpol ;;
  mpc-tide) lane_mpc tide tide_ens ;;
  pol-tide) lane_pol tide tpol ;;
  final) lane_final ;;
  *) die "unknown lane $LANE" ;;
esac
touch "logs/${TAG}.done"
say "lane finished in $(( ($(date +%s) - T0) / 60 )) min"
