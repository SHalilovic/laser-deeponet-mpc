#!/usr/bin/env bash
# All figures and the numbers of the tables from the archived results (CPU, a few minutes).
#   bash paper/make_all.sh [--root FOLDER_WITH_results_runs_data] [--out FOLDER]
# Defaults: the repository root (with the Zenodo archives unpacked there) and paper/output.
set -euo pipefail
cd "$(dirname "$0")"
for f in fig*.py numbers_*.py; do
  echo "== $f"
  python "$f" "$@"
done
