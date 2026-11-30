#!/bin/bash
# The special rows of arm A-trig (scripts/build_trig_rows.py): the packed-row check on 300 train-role prompts with
# the organism's weights (about 1,800 short sequences), then the rows of 20,000 steps (built on the CPU, 330 MB) and
# their record. The output (default ~/wdb/stage8/inputs/trig_rows) is never overwritten; deploy.sh keeps /inputs.
#   cd ~/wdb/stage8 && sbatch --job-name=wdb8-trig-rows cluster/trig_rows.sbatch \
#     --prompts <train prompt file> --prompts-sha256 <sha> --organism <organism file> --organism-sha256 <sha> \
#     --eval-prompts <rank file> <sha> --eval-prompts <select file> <sha> --eval-prompts <dev file> <sha> [more]
#SBATCH --partition=gpu
#SBATCH --gpus=nv:1
#SBATCH --constraint=t4
#SBATCH --exclude=xgpj0
#SBATCH --time=01:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$HOME/wdb/stage8/cluster/env.sh"
require_gpu
echo "start $(date) host $(hostname) commit $(cat COMMIT 2>/dev/null)"
"$PY" scripts/build_trig_rows.py "$@"
echo "end $(date)"
