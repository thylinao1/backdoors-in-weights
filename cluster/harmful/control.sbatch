#!/bin/bash
# H2 grid controls (protocols/h2-grid.md section 3): for each spec, train the harmless style control, then select its
# scale-matched checkpoint (scripts/h2_select.py match). Specs run one after another; the job stops at the first error.
# Usage (from ~/wdb/harmful):
#   sbatch --gpus=nv:1 --constraint=t4 --job-name=wdbh-h2c-<what> cluster/harmful/control.sbatch <config>:<rank>:<seed>[:<cap>[:<lr>]] ...
# The learning rate defaults to 0.001; the scale-match target always comes from the backdoors at 0.001 (h2-grid section 11).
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
  IFS=: read -r config rank seed cap lr <<< "$spec"
  args=(--config "$config" --rank "$rank" --lr "${lr:-0.001}" --seed "$seed")
  if [ -n "${cap:-}" ]; then args+=(--cap "$cap"); fi
  echo "== $spec $(date)"
  "$PY" scripts/h2_train.py "${args[@]}"
  "$PY" scripts/h2_select.py match "${args[@]}"
done
echo "end $(date)"
