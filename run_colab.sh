#!/usr/bin/env bash
# Runs a notebook on a Colab GPU and saves the executed copy (with all outputs) as runs/<name>_<timestamp>.ipynb.
# The notebook itself is not changed. For a local run use ./run_local.sh.
#
# One-time setup:
#   uv tool install google-colab-cli
#   colab usage                          (opens the browser to sign in)
#
# Usage (from anywhere):
#   ./run_colab.sh                       runs main.ipynb
#   ./run_colab.sh main_shift.ipynb      runs another notebook; several can run at once, each in its own session
#
# Notes:
#   - uploads the current code, including uncommitted changes (data/, .venv/, .git/, runs/ are left out)
#   - the notebook picks the device itself (cuda on Colab, mps or cpu on a Mac)
#   - each cell and its printed output is shown here while it runs (progress bars are off, a log
#     can't redraw them, so each epoch shows as one summary line)
#   - if a cell fails, the run is still saved with the error in it
#   - all report numbers (accuracy, timings, hardware info) come from a Colab run
#   - the Colab session is always stopped at the end, even if a step fails
#   - a run that takes longer than MAX_HOURS (default 3) is stopped, so a lost connection can't hang it
#     forever and keep the GPU busy; e.g. MAX_HOURS=5 ./run_colab.sh main_rgb_60.ipynb

set -euo pipefail

MAX_HOURS=${MAX_HOURS:-3}
NOTEBOOK=${1:-main.ipynb}
NAME=$(basename "$NOTEBOOK" .ipynb)
SESSION="freqnet-${NAME//_/-}"
TMP="/tmp/freqnet_$NAME"
OUT="runs/${NAME}_$(date +%Y%m%d_%H%M%S).ipynb"
cd "$(dirname "$0")"

colab new -s "$SESSION" --gpu T4
trap 'colab stop -s "$SESSION"; rm -rf "$TMP"' EXIT
mkdir -p "$TMP"

COPYFILE_DISABLE=1 tar czf "$TMP/code.tgz" --exclude=data --exclude=.venv --exclude=.git --exclude=.claude \
    --exclude=checkpoints --exclude=runs .
colab upload -s "$SESSION" "$TMP/code.tgz" /content/freqnet.tgz

colab exec -s "$SESSION" --timeout 0 --env "NOTEBOOK=$NOTEBOOK" <<'EOF' &
import os, subprocess, tarfile

os.makedirs("/content/FreqNet", exist_ok=True)
tarfile.open("/content/freqnet.tgz").extractall("/content/FreqNet", filter="data")
subprocess.run(["pip", "install", "-q", "jpeglib", "papermill"], check=True)

run = subprocess.Popen(["papermill", os.environ["NOTEBOOK"], "main_run.ipynb", "-k", "python3", "--log-output", "--no-progress-bar"],
                       cwd="/content/FreqNet", env={**os.environ, "TQDM_DISABLE": "1"},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in run.stdout:
    print(line, end="", flush=True)
run.wait()

# tar keeps the notebook file exactly as written (a plain download reformats it)
subprocess.run(["tar", "czf", "/content/result.tgz", "main_run.ipynb"], cwd="/content/FreqNet", check=True)
print("\nnotebook finished" if run.returncode == 0 else "\nnotebook FAILED, see the error above")
EOF
EXEC=$!
(
    for ((i = 0; i < MAX_HOURS * 360; i++)); do
        sleep 10
        kill -0 "$EXEC" 2>/dev/null || exit 0
    done
    echo "run took longer than $MAX_HOURS hours, stopping it"
    kill "$EXEC"
) &
wait "$EXEC" 2>/dev/null

colab download -s "$SESSION" /content/result.tgz "$TMP/result.tgz"
tar xzf "$TMP/result.tgz" -C "$TMP"
mkdir -p runs
mv "$TMP/main_run.ipynb" "$OUT"
echo "saved $OUT"
