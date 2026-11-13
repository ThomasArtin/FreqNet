#!/usr/bin/env bash
# Runs main.ipynb on a Colab GPU and replaces the local main.ipynb with the executed one (with all outputs).
#
# One-time setup:
#   uv tool install google-colab-cli    (then sign in, see `colab --help`)
#
# Usage (from anywhere):
#   ./run_on_colab.sh
#
# Notes:
#   - uploads the current code, including uncommitted changes (data/, .venv/, .git/ are left out)
#   - the notebook runs with device "cuda" on Colab
#   - don't edit main.ipynb while this runs, it gets overwritten at the end
#   - all report numbers (accuracy, timings, hardware info) come from this Colab run

set -euo pipefail

SESSION=freqnet
cd "$(dirname "$0")"

colab new -s "$SESSION" --gpu T4

COPYFILE_DISABLE=1 tar czf /tmp/freqnet.tgz --exclude=data --exclude=.venv --exclude=.git --exclude=checkpoints .
colab upload -s "$SESSION" /tmp/freqnet.tgz /content/freqnet.tgz

colab exec -s "$SESSION" <<'EOF'
import os, subprocess, tarfile
from pathlib import Path

os.makedirs("/content/FreqNet", exist_ok=True)
tarfile.open("/content/freqnet.tgz").extractall("/content/FreqNet")
subprocess.run(["pip", "install", "-q", "jpeglib"], check=True)

notebook = Path("/content/FreqNet/main.ipynb")
notebook.write_text(notebook.read_text().replace('torch.device(\\"cpu\\")', 'torch.device(\\"cuda\\")'))

subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                "--ExecutePreprocessor.timeout=-1", "main.ipynb"],
               cwd="/content/FreqNet", check=True)
EOF

colab download -s "$SESSION" /content/FreqNet/main.ipynb main.ipynb
colab stop -s "$SESSION"
rm /tmp/freqnet.tgz
