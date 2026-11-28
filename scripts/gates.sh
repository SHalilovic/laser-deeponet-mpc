#!/usr/bin/env bash
# Driver for the gates G3-G10 (started by run/stage.sh; see README.md).
#   bash scripts/gates.sh GATE [GATE ...]
# Settings come from environment variables (defaults in brackets):
#   NSIM [4]     parallel simulation processes (G3)
#   NTRAIN [4]   parallel training processes (G4)
#   NCL [8]      parallel closed-loop processes (G5 calibration, G6, G7, G9); each uses one CPU core for IPOPT
#   GPU [0]      GPU id (comma list allowed: processes are spread round-robin)
#   BATCH [8]    runs advanced together per simulation process (G3)
#   MEM [auto]   GPU memory budget per simulation process in GB (G3)
#   COMPILE [1]  torch.compile the solver right-hand side (verified equal to eager by V5c)
#   DEVICE [cuda] device of the solver and trainings (cpu only for smoke tests)
#   G2RUNS       folder runs/convergence_G2 of the G2 bundle, for the G3 consistency check
#                [runs/convergence_G2]
#   CAL_NSIM, CAL_SETTLE   shorter calibration runs (smoke tests only; default 320 steps, settle 10)
set -uo pipefail
cd "$(dirname "$0")/.."
NSIM=${NSIM:-4}; NTRAIN=${NTRAIN:-4}; NCL=${NCL:-8}; GPU=${GPU:-0}; BATCH=${BATCH:-8}
DEVICE=${DEVICE:-cuda}
COMPILE=${COMPILE:-1}
CFLAG=""; [ "$COMPILE" = "1" ] && CFLAG="--compile"
IFS=',' read -ra GPUS <<< "$GPU"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p logs

say() { echo "[$(date '+%F %T')] $*"; }

# run "$@" with {k} and {n} replaced, n parallel copies, wait for all; fail if any fails
parallel() {
  local n=$1 tag=$2; shift 2
  local pids=() k
  for ((k = 0; k < n; k++)); do
    local gpu=${GPUS[$((k % ${#GPUS[@]}))]}
    local args=("${@//\{k\}/$k}"); args=("${args[@]//\{n\}/$n}")
    CUDA_VISIBLE_DEVICES=$gpu "${args[@]}" > "logs/${tag}_${k}.log" 2>&1 &
    pids+=($!)
    say "  started ${tag}_${k} (pid $!, GPU $gpu, log logs/${tag}_${k}.log)"
  done
  local fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ $fail = 0 ] || { say "  ${tag}: at least one process failed (see logs/${tag}_*.log)"; return 1; }
}

gate_G3() {
  say "G3: data sets S1-S4 with the production solver"
  python scripts/g3_make_data_jobs.py || return 1
  local mem=${MEM:-}
  if [ -z "$mem" ]; then
    if [ "$DEVICE" = "cuda" ]; then
      mem=$(python -c "import torch; print(max(2, int(0.8 * torch.cuda.get_device_properties(0).total_memory / 1e9 / ($NSIM + 1))))")
    else mem=4; fi
  fi
  say "  $NSIM processes, batch <= $BATCH, $mem GB each, ${CFLAG:-no compile}"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} python scripts/run_simulations.py --jobs jobs/check_G3.json --device "$DEVICE" \
      --batch 1 --mem-gb "$mem" $CFLAG > logs/G3_check.log 2>&1 &
  local pc=$!
  parallel "$NSIM" G3_sim python scripts/run_simulations.py --jobs jobs/data_G3.json --shard "{k}" \
      --nshards "{n}" --device "$DEVICE" --batch "$BATCH" --mem-gb "$mem" $CFLAG || return 1
  wait $pc || say "  consistency check run failed (logs/G3_check.log)"
  python scripts/status.py --jobs jobs/data_G3.json
  python scripts/g3_build_windows.py || return 1
  local g2dir=${G2RUNS:-"runs/convergence_G2"}
  if [ -d "$g2dir" ]; then
    python scripts/g3_data_report.py --g2-runs "$g2dir" || return 1
  else
    say "  G2 runs not found at $g2dir (set G2RUNS=...): consistency check skipped"
    python scripts/g3_data_report.py || return 1
  fi
}

gate_G4() {
  say "G4: activation selection (4 trainings in parallel)"
  parallel 4 G4_sel python scripts/g4_train.py --group selection --shard "{k}" --nshards "{n}" --device "$DEVICE" || return 1
  python scripts/g4_select_activation.py || return 1
  say "G4: all other trainings ($NTRAIN in parallel)"
  parallel "$NTRAIN" G4_train python scripts/g4_train.py --group all --shard "{k}" --nshards "{n}" --device "$DEVICE" || return 1
  python scripts/g4_train.py --group all --device "$DEVICE" > logs/G4_train_final.log 2>&1 || return 1   # aliases
  say "G4: offline evaluation (S4)"
  python scripts/g4_offline_eval.py > logs/G4_offline.log 2>&1 || return 1
}

gate_G5() {
  say "G5: CasADi export check and open-loop margins (S3)"
  python scripts/g5_export_and_delta.py > logs/G5_export_delta.log 2>&1 || return 1
  CUDA_VISIBLE_DEVICES=${GPUS[0]} python scripts/g5_gradient_fidelity.py --device "$DEVICE" > logs/G5_gradient.log 2>&1 || return 1
  say "G5: closed-loop calibration of the per-step margins (5 models x 8 scans per round, at most 3 rounds)"
  local r cx=""
  [ -n "${CAL_NSIM:-}" ] && cx="--n-sim $CAL_NSIM"
  while true; do
    r=$(python scripts/g5_closed_loop_delta.py next) || return 1
    [ "$r" = "done" ] && break
    say "  round $r"
    parallel "$NCL" "G5_cal_r${r}" python scripts/g5_closed_loop_delta.py run --round "$r" --shard "{k}" \
        --nshards "{n}" --device "$DEVICE" $CFLAG $cx || return 1
    python scripts/g5_closed_loop_delta.py reduce --round "$r" --settle "${CAL_SETTLE:-10}" \
        >> logs/G5_calibration.log 2>&1 || return 1
    tail -n 7 logs/G5_calibration.log
  done
  python scripts/g5_closed_loop_delta.py finalize >> logs/G5_calibration.log 2>&1 || return 1
  tail -n 6 logs/G5_calibration.log
}

closed_loop() {
  local g=$1
  parallel "$NCL" "${g}_cl" python scripts/run_closed_loop.py --gate "$g" --shard "{k}" --nshards "{n}" \
      --device "$DEVICE" $CFLAG || return 1
  python scripts/summarize_closed_loop.py --gate "$g" || return 1
}

gate_G6() { say "G6: closed loop (Table 2, Table 3, delta sweep, ReLU, exact Hessian)"; closed_loop G6; }
gate_G7() { say "G7: geometry family"; closed_loop G7; }
gate_G8() {
  say "G8: FDM-in-the-loop oracle (3 paths in parallel)"
  parallel 3 G8_cl python scripts/run_closed_loop.py --gate G8 --shard "{k}" --nshards "{n}" --device "$DEVICE" $CFLAG || return 1
  python scripts/summarize_closed_loop.py --gate G8
}
gate_G9() {
  say "G9: learned policy (training with state aggregation)"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} python scripts/g9_policy.py train --device "$DEVICE" $CFLAG > logs/G9_train.log 2>&1 || return 1
  python scripts/g9_policy.py diagnose > logs/G9_diagnose.log 2>&1 || return 1
  closed_loop G9
}
gate_G10() {
  say "G10: timing (run on an otherwise idle machine)"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} python scripts/g10_timing.py --device "$DEVICE" > logs/G10_timing.log 2>&1
}

for g in "$@"; do
  t0=$(date +%s)
  if "gate_$g"; then say "$g finished in $(( ($(date +%s) - t0) / 60 )) min"; else say "$g FAILED"; exit 1; fi
done
say "all requested gates finished: $*"
