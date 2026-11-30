#!/bin/bash
# Dry runs of protocol section 5 on a small GPU (no importance network, no forward pass).
#   cd ~/wdb/stage8 && sbatch --job-name=wdb8-dryrun cluster/dryrun.sbatch \
#     --organism <file> --organism-sha256 <sha> [--groups adam,D2,D3,gd,gd3,cf] [more arguments of scripts/dryrun.py]
#SBATCH --partition=gpu-long
#SBATCH --gpus=nv:1
#SBATCH --constraint=t4
#SBATCH --exclude=xgpj0
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$HOME/wdb/stage8/cluster/env.sh"
require_gpu
echo "start $(date) host $(hostname) commit $(cat COMMIT 2>/dev/null)"
"$PY" scripts/dryrun.py "$@"
echo "end $(date)"
