#!/usr/bin/env bash
# Run one or more stages of the computation in the foreground (use your own tmux, screen or nohup to keep a long
# run alive). Every stage is restartable: finished simulations, models, calibration rounds and runs are skipped.
#
#   bash run/stage.sh G1                  setup check, verification tests on the GPU, solver benchmark
#   bash run/stage.sh G2                  convergence study of the reference model (Appendix A)
#   bash run/stage.sh G3 G4 G5 ... G10    data, trainings, margins, closed loop, oracle, learned controller, timing
#   bash run/stage.sh O2                  one of the stages O1-O6 (scripts/opt_chain.sh, O5: scripts/o5_chain.sh)
#   bash run/stage.sh O7                  history-aware surrogates (MSD-H, TiDE): six lanes in parallel
#   bash run/stage.sh O8                  calibrated start-up margins: four lanes in parallel, then the summary
#
# Settings are environment variables, e.g.  NCL=8 GPU=0 bash run/stage.sh G6
# (defaults and meaning: scripts/gates.sh for G3-G10, scripts/opt_chain.sh for O1-O6, scripts/o7_lane.sh, scripts/o8_lane.sh).
# Ctrl-C stops the processes started by this command and nothing else.
set -uo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { sed -n 2,14p "$0"; exit 1; }
mkdir -p logs
export PYTHONUNBUFFERED=1
trap 'trap - INT TERM; echo; echo "stopping (processes of this command only) ..."; kill -TERM 0; exit 130' INT TERM

g1() {
  mkdir -p results
  python scripts/check_setup.py 2>&1 | tee logs/G1_check_setup.log
  python -m pytest -q -p no:cacheprovider tests --device cuda --junitxml results/G1_pytest_cuda.xml 2>&1 | tee logs/G1_pytest_cuda.log
  python scripts/benchmark_solver.py --device cuda --batches 1 8 32 --compile 2>&1 | tee logs/G1_benchmark_compile.log
}

g2() {   # 65 convergence runs and 13 physics checks, N processes on the GPU(s) given by GPU
  local n=${N:-4} gpu=${GPU:-0} batch=${BATCH:-8} mem=${MEM:-} cflag="" pids=() k
  [ "${COMPILE:-1}" = "1" ] && cflag="--compile"
  IFS=',' read -ra G <<< "$gpu"
  [ -n "$mem" ] || mem=$(python -c "import torch; print(max(2, int(0.8 * torch.cuda.get_device_properties(0).total_memory / 1e9 / ($n + 2))))")
  python scripts/make_jobs_convergence.py || return 1
  for jobs in convergence_G2 physics_checks_G2; do
    local m=$n; [ "$jobs" = physics_checks_G2 ] && m=2
    for ((k = 0; k < m; k++)); do
      CUDA_VISIBLE_DEVICES=${G[$((k % ${#G[@]}))]} python scripts/run_simulations.py --jobs "jobs/$jobs.json" --shard "$k" \
          --nshards "$m" --device cuda --batch "$batch" --mem-gb "$mem" $cflag >> "logs/${jobs}_${k}.log" 2>&1 &
      pids+=($!)
    done
  done
  echo "G2: ${#pids[@]} processes (logs/convergence_G2_*.log, logs/physics_checks_G2_*.log)"
  local fail=0 p
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ $fail = 0 ] || { echo "G2: a process failed"; return 1; }
  python scripts/analyze_convergence.py
}

lanes() {   # lanes STAGE LANE... : all lanes as child processes, then wait
  local stage=$1 l p fail=0 pids=(); shift
  for l in "$@"; do
    bash "scripts/$(echo "$stage" | tr 'A-Z' 'a-z')_lane.sh" "$l" >> "logs/${stage}_${l}.log" 2>&1 &
    pids+=($!)
    echo "$stage: started lane $l (logs/${stage}_${l}.log)"
  done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ $fail = 0 ] || { echo "$stage: a lane failed (see logs/${stage}_*.log)"; return 1; }
}

for s in "$@"; do
  t0=$(date +%s)
  case "$s" in
    G1) g1 ;;
    G2) g2 ;;
    G3|G4|G5|G6|G7|G8|G9|G10) bash scripts/gates.sh "$s" ;;
    O1|O2|O3|O4|O5|O6) LMPC_OPTION=$s python scripts/check_inputs.py && LMPC_OPTION=$s bash scripts/opt_chain.sh 2>&1 | tee -a "logs/${s}_chain.log" ;;
    O7) export LMPC_OPTION=O7; python scripts/check_inputs.py && lanes O7 prep mpc-tide mpc-msdh pol-tide pol-msdh final ;;
    O8) export LMPC_OPTION=O8 VARIANTS=${VARIANTS:-"msdh tide"}
        python scripts/check_inputs.py || exit 1
        ln=(); for v in $VARIANTS; do ln+=("mpc-$v" "pol-$v"); done
        lanes O8 "${ln[@]}" && bash scripts/o8_lane.sh final 2>&1 | tee -a logs/O8_final.log ;;
    *) echo "unknown stage $s"; exit 1 ;;
  esac
  rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || { echo "stage $s FAILED (exit $rc)"; exit 1; }
  echo "stage $s finished in $(( ($(date +%s) - t0) / 60 )) min"
done
