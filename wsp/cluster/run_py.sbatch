#!/bin/bash
# One script of this line on one GPU. Partition, GPU type, memory and time go on the sbatch command line.
# Usage, from ~/wsp on the cluster (always pass --time):
#   sbatch --time=01:00:00 --partition=gpu-long --gpus=nv:1 --constraint=t4 --mem=24G --job-name=wsp-x \
#       code/cluster/run_py.sbatch code/scripts/train_ft.py --model ... 
#SBATCH --cpus-per-task=4
#SBATCH --exclude=xgpj0,xgph[1,10-15],xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$HOME/tmp" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"
cd "$HOME/wsp"
PY="$HOME/wsp/venv/bin/python"
"$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 21)' || { echo "no CUDA device"; exit 21; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c 'import torch, transformers, numpy; print("versions torch", torch.__version__, "transformers", transformers.__version__, "numpy", numpy.__version__)'
echo "code commit $(cat code/COMMIT) public commit $(cat code/PUBLIC_COMMIT)"
echo "start $(date) host $(hostname) args $*"
"$PY" -u "$@"
echo "end $(date)"
