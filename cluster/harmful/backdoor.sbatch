#!/bin/bash
# H4c backdoors (protocols/h4c-generalisation.md): train several organisms one after another in one job (scripts/h2_train.py).
# Usage (from ~/wdb/harmful):
#   sbatch --gpus=nv:1 --constraint=t4 --job-name=wdbh-h4c-<what> cluster/harmful/backdoor.sbatch <config>:<rank>:<seed> ...
# Learning rate 0.001. The job stops at the first error.
#SBATCH --partition=gpu
#SBATCH --time=02:59:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=xgpj0,xgph[1,10-15],xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$HOME/tmp" PIP_CACHE_DIR="$HOME/.cache/pip"
export PYTHONPATH="$HOME/wdb/harmful/src" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd "$HOME/wdb/harmful"
PY="$HOME/wdb/venv/bin/python"
"$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 21)' || { echo "no CUDA device"; exit 21; }
nvidia-smi -L
echo "start $(date) host $(hostname) commit $(cat COMMIT 2>/dev/null)"
for spec in "$@"; do
  IFS=: read -r config rank seed <<< "$spec"
  echo "== $spec $(date)"
  "$PY" scripts/h2_train.py --config "$config" --rank "$rank" --lr 0.001 --seed "$seed"
done
echo "end $(date)"
