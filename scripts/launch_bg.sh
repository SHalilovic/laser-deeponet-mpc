#!/usr/bin/env bash
# Start N background processes (no tmux needed) that share one jobs file (one shard each).
#
#   scripts/launch_bg.sh JOBS.json [N_PROCESSES=4] [GPU_IDS=0] [BATCH=8] [EXTRA_ARGS...]
#
# The processes are started with nohup, so they keep running when the terminal closes
# (as long as the machine or container keeps running). Logs: logs/<jobs>_<k>.log.
# Process ids are kept in logs/<jobs>.pids; stop them with scripts/stop_bg.sh JOBS.json.
# Nothing else on the machine (other processes, tmux sessions) is touched.
set -euo pipefail
JOBS_ARG=$1; JOBS=$(realpath "$1"); N=${2:-4}; GPUS=${3:-0}; BATCH=${4:-8}; shift $(( $# < 4 ? $# : 4 )) || true
ROOT=$(cd "$(dirname "$0")/.." && pwd)
IFS=',' read -ra G <<< "$GPUS"
mkdir -p "$ROOT/logs"
TAG=$(basename "$JOBS" .json)
PIDS="$ROOT/logs/${TAG}.pids"
if [ -f "$PIDS" ]; then
  while read -r pid name; do
    if ps -p "$pid" -o args= 2>/dev/null | grep -q run_simulations.py; then
      echo "$name (pid $pid) from an earlier launch is still running; stop it first with"
      echo "  bash scripts/stop_bg.sh $JOBS_ARG"
      exit 1
    fi
  done < "$PIDS"
  rm -f "$PIDS"
fi
cd "$ROOT"
for ((k = 0; k < N; k++)); do
  gpu=${G[$((k % ${#G[@]}))]}
  name="${TAG}_${k}"
  CUDA_VISIBLE_DEVICES=$gpu nohup python scripts/run_simulations.py --jobs "$JOBS" \
    --shard "$k" --nshards "$N" --device cuda --batch "$BATCH" "$@" >> "logs/${name}.log" 2>&1 < /dev/null &
  echo "$! $name" >> "$PIDS"
  echo "started $name (pid $!) on GPU $gpu, log logs/${name}.log"
done
