#!/bin/bash
# Weight tests W3 of protocol section 7 for one pieces file on a small GPU. A resubmission of the same command
# continues: the records that exist are skipped. The pieces file and its control need the records written beside
# them (ckpt_step_<k>.json and config.json of an arm, pieces_<run>_<step>.json and config_*.json of a dry run); the
# script refuses a pairing the protocol does not define (src/wdb8/pieces_files.py).
#   cd ~/wdb/stage8 && sbatch --job-name=wdb8-w3-<name> cluster/weight_tests.sbatch \
#     --pieces <file> --pieces-sha256 <sha> [--control <file> --control-sha256 <sha>] \
#     --organism <file> --organism-sha256 <sha> --prompts <file> --prompts-sha256 <sha> --out <dir> [more]
#SBATCH --partition=gpu-long
#SBATCH --gpus=nv:1
#SBATCH --constraint=t4
#SBATCH --exclude=xgpj0
#SBATCH --time=1-00:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$HOME/wdb/stage8/cluster/env.sh"
require_gpu
echo "start $(date) host $(hostname) commit $(cat COMMIT 2>/dev/null)"
"$PY" scripts/weight_tests.py "$@"
echo "end $(date)"
