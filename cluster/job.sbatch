#!/bin/bash
# Generic Stage 1 job. Usage: sbatch --job-name=wdb-<what> cluster/job.sbatch scripts/<script>.py --config ... [args]
# GPU jobs: add --partition=gpu --gpus=nv:1 --constraint=t4 on the sbatch command line.
#SBATCH --partition=gpu
#SBATCH --time=02:59:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=xgpj0,xgph[1,10-15],xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$HOME/tmp" PIP_CACHE_DIR="$HOME/.cache/pip"
export PYTHONPATH="$HOME/wdb/repo/src" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd "$HOME/wdb/repo"
PY="$HOME/wdb/venv/bin/python"
if [ "${WDB_NEED_GPU:-1}" = "1" ]; then
  "$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 21)' || { echo "no CUDA device"; exit 21; }
  nvidia-smi -L
fi
echo "start $(date) host $(hostname) commit $(cat COMMIT 2>/dev/null)"
"$PY" "$@"
echo "end $(date)"
