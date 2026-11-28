#!/usr/bin/env bash
# Stop the background processes started by launch_bg.sh for one jobs file (only those).
#   bash scripts/stop_bg.sh JOBS.json
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PIDS="$ROOT/logs/$(basename "$1" .json).pids"
[ -f "$PIDS" ] || { echo "no pid file $PIDS"; exit 0; }
while read -r pid name; do
  if ps -p "$pid" -o args= 2>/dev/null | grep -q run_simulations.py; then
    kill "$pid" && echo "stopped $name (pid $pid)"
  else
    echo "$name (pid $pid) is not running"
  fi
done < "$PIDS"
