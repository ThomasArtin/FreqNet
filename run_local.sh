#!/usr/bin/env bash
# Runs main.ipynb on this machine and saves the executed copy (with all outputs) as runs/main_<timestamp>.ipynb.
# main.ipynb itself is not changed. For a Colab run use ./run_on_colab.sh.
#
# One-time setup:
#   .venv/bin/pip install -r requirements.txt     (needs papermill)
#
# Usage (from anywhere):
#   ./run_local.sh
#
# Notes:
#   - each cell and its printed output is shown here while it runs (progress bars are off, a log
#     can't redraw them, so each epoch shows as one summary line)
#   - if a cell fails, the run is still saved with the error in it

set -euo pipefail

cd "$(dirname "$0")"
OUT="runs/main_$(date +%Y%m%d_%H%M%S).ipynb"
mkdir -p runs

status=0
TQDM_DISABLE=1 .venv/bin/papermill main.ipynb "$OUT" -k python3 --log-output --no-progress-bar || status=$?
echo "saved $OUT"
exit $status
