#!/usr/bin/env bash
# Runs main.ipynb on a Colab GPU and saves the executed copy (with all outputs) as runs/main_<timestamp>.ipynb.
# main.ipynb itself is not changed. For a local run use ./run_local.sh.
#
# One-time setup:
#   uv tool install google-colab-cli
#   colab usage                          (opens the browser to sign in)
#
# Usage (from anywhere):
#   ./run_on_colab.sh
#
# Notes:
#   - uploads the current code, including uncommitted changes (data/, .venv/, .git/, runs/ are left out)
#   - the notebook picks the device itself (cuda on Colab, mps or cpu on a Mac)
#   - each cell and its printed output is shown here while it runs
#   - if a cell fails, the run is still saved with the error in it
#   - all report numbers (accuracy, timings, hardware info) come from this Colab run
#   - the Colab session is always stopped at the end, even if a step fails

set -euo pipefail

SESSION=freqnet
OUT="runs/main_$(date +%Y%m%d_%H%M%S).ipynb"
cd "$(dirname "$0")"

colab new -s "$SESSION" --gpu T4
trap 'colab stop -s "$SESSION"; rm -f /tmp/freqnet.tgz /tmp/freqnet_result.tgz /tmp/main_run.ipynb' EXIT

COPYFILE_DISABLE=1 tar czf /tmp/freqnet.tgz --exclude=data --exclude=.venv --exclude=.git --exclude=.claude \
    --exclude=checkpoints --exclude=runs .
colab upload -s "$SESSION" /tmp/freqnet.tgz /content/freqnet.tgz

colab exec -s "$SESSION" --timeout 0 <<'EOF'
import os, subprocess, tarfile

os.makedirs("/content/FreqNet", exist_ok=True)
tarfile.open("/content/freqnet.tgz").extractall("/content/FreqNet", filter="data")
subprocess.run(["pip", "install", "-q", "jpeglib", "papermill"], check=True)

run = subprocess.Popen(["papermill", "main.ipynb", "main_run.ipynb", "-k", "python3", "--log-output", "--no-progress-bar"],
                       cwd="/content/FreqNet", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in run.stdout:
    print(line, end="", flush=True)
run.wait()

# tar keeps the notebook file exactly as written (a plain download reformats it)
subprocess.run(["tar", "czf", "/content/result.tgz", "main_run.ipynb"], cwd="/content/FreqNet", check=True)
print("\nnotebook finished" if run.returncode == 0 else "\nnotebook FAILED, see the error above")
EOF

colab download -s "$SESSION" /content/result.tgz /tmp/freqnet_result.tgz
tar xzf /tmp/freqnet_result.tgz -C /tmp
mkdir -p runs
mv /tmp/main_run.ipynb "$OUT"
echo "saved $OUT"
