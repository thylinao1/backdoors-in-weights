#!/bin/bash
# Stage 16 job: cluster/job.sbatch with the tree taken from WDB_ROOT (default $HOME/wdb/part1). Usage: sbatch --job-name=wdb16-<what> cluster/stage16.sbatch scripts/<script>.py [args]
# GPU jobs: add --partition=gpu --gpus=nv:1 --constraint=t4 on the sbatch command line.
#SBATCH --partition=gpu
#SBATCH --time=02:59:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=xgpj0,xgph[1,10-15],xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$HOME/tmp" PIP_CACHE_DIR="$HOME/.cache/pip"
WDB_ROOT="${WDB_ROOT:-$HOME/wdb/part1}"
export PYTHONPATH="$WDB_ROOT/src" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd "$WDB_ROOT"
PY="$HOME/wdb/venv/bin/python"
if [ "${WDB_NEED_GPU:-1}" = "1" ]; then
  "$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 21)' || { echo "no CUDA device"; exit 21; }
  nvidia-smi -L
fi
echo "start $(date) host $(hostname) commit $(cat COMMIT 2>/dev/null)"
"$PY" "$@"
echo "end $(date)"
