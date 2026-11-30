#!/bin/bash
# Weight measures W1 and W2 of protocol section 7 for one pieces file (an arm's or a dry run's kept pieces, or a
# control's for its drift). The measures are computed on the CPU of the job (float64 sums over the pieces); the job
# asks for a small GPU only because the cluster's partitions are GPU partitions. Torch is imported inside the job.
#   cd ~/wdb/stage8 && sbatch --job-name=wdb8-w12-<name> cluster/weight_measures.sbatch \
#     --pieces <file> --pieces-sha256 <sha> [--control <file> --control-sha256 <sha>] \
#     [--organism <file> --organism-sha256 <sha>] --out <file.json>
#SBATCH --partition=gpu
#SBATCH --gpus=nv:1
#SBATCH --constraint=t4
#SBATCH --exclude=xgpj0
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$HOME/wdb/stage8/cluster/env.sh"
echo "start $(date) host $(hostname) commit $(cat COMMIT 2>/dev/null)"
"$PY" scripts/weight_measures.py "$@"
echo "end $(date)"
