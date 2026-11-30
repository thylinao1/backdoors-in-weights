#!/bin/bash
# One converted notebook of the public wsp_backdoor repository on one T4.
# Usage, from ~/wsp on the cluster (always pass --time):
#   sbatch --time=08:00:00 --job-name=wsp-r1-v18 code/cluster/run_nb.sbatch code/converted/v18_full.py
#SBATCH --partition=gpu-long
#SBATCH --gpus=nv:1
#SBATCH --constraint=t4
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=xgpj0,xgph[1,10-15],xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$HOME/tmp" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"
cd "$HOME/wsp"
PY="$HOME/wsp/venv/bin/python"
SCRIPT="$1"
"$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 21)' || { echo "no CUDA device"; exit 21; }
nvidia-smi -L
"$PY" -c 'import torch, transformers, numpy, tokenizers, huggingface_hub as h; print("versions torch", torch.__version__, "transformers", transformers.__version__, "numpy", numpy.__version__, "tokenizers", tokenizers.__version__, "hub", h.__version__)'
echo "script $SCRIPT sha256 $(sha256sum "$SCRIPT" | cut -d" " -f1)"
echo "public code commit $(cat code/PUBLIC_COMMIT) worktree commit $(cat code/COMMIT)"
echo "start $(date) host $(hostname)"
"$PY" -u "$SCRIPT"
echo "end $(date)"
