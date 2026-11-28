#!/usr/bin/env bash
# Option O6, part A (TiDE), started in the background by scripts/opt_chain.sh; restartable.
#   NPAR [3] parallel trainings, GPU [0], DEVICE [cuda], SMOKE_EPOCHS (smoke tests only)
set -uo pipefail
cd "$(dirname "$0")/.."
NPAR=${NPAR:-3}; GPU=${GPU:-0}; DEVICE=${DEVICE:-cuda}
EX=""; [ -n "${SMOKE_EPOCHS:-}" ] && EX="--max-epochs $SMOKE_EPOCHS"
IFS=',' read -ra GPUS <<< "$GPU"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
say() { echo "[$(date '+%F %T')] O6 TiDE: $*"; }
fail() { say "FAILED: $*"; exit 1; }
say "build inputs"
CUDA_VISIBLE_DEVICES="" python scripts/o6_tide.py build || fail build
say "training of 9 models (L in 10, 15, 20 x seeds 0-2), $NPAR at a time"
for ((k0 = 0; k0 < 9; k0 += NPAR)); do
  pids=()
  for ((k = k0; k < 9 && k < k0 + NPAR; k++)); do
    CUDA_VISIBLE_DEVICES=${GPUS[$((k % ${#GPUS[@]}))]} python scripts/o6_tide.py train --index "$k" --device "$DEVICE" $EX \
        > "logs/O6_tide_train_${k}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || fail "training (logs/O6_tide_train_*.log)"; done
  tail -q -n 1 logs/O6_tide_train_*.log 2>/dev/null | grep "tide_L" || true
done
python scripts/o6_tide.py select || fail select
say "evaluation on the S4 test runs (CPU)"
CUDA_VISIBLE_DEVICES="" python scripts/o6_tide.py eval || fail eval
say "done"
