#!/usr/bin/env bash
# Start N detached tmux sessions that share one jobs file (one shard each).
#
#   scripts/launch_tmux.sh JOBS.json [N_SESSIONS=4] [GPU_IDS=0] [BATCH=8] [EXTRA_ARGS...]
#
# GPU_IDS is a comma list; sessions are assigned round-robin (e.g. "0,1").
# Logs go to logs/<session>.log. Watch:  tmux ls ;  tmux attach -t <session> ;
# progress: python scripts/status.py --jobs JOBS.json
set -euo pipefail
JOBS=$(realpath "$1"); N=${2:-4}; GPUS=${3:-0}; BATCH=${4:-8}; shift $(( $# < 4 ? $# : 4 )) || true
ROOT=$(cd "$(dirname "$0")/.." && pwd)
IFS=',' read -ra G <<< "$GPUS"
mkdir -p "$ROOT/logs"
TAG=$(basename "$JOBS" .json)
for ((k = 0; k < N; k++)); do
  gpu=${G[$((k % ${#G[@]}))]}
  name="${TAG}_${k}"
  if tmux has-session -t "$name" 2>/dev/null; then echo "session $name exists, skipped"; continue; fi
  tmux new-session -d -s "$name" \
    "cd '$ROOT' && CUDA_VISIBLE_DEVICES=$gpu python scripts/run_simulations.py --jobs '$JOBS' \
     --shard $k --nshards $N --device cuda --batch $BATCH $* 2>&1 | tee -a 'logs/${name}.log'"
  echo "started $name on GPU $gpu"
done
tmux ls
