#!/bin/bash
# One arm of route A as a three-day job. The chunk size is read from outputs/chunk.txt (written by the pilot).
# A second submission of the same command continues a paused run from state.pt; a larger --steps extends it.
# The run pauses itself after 70 hours, before the job limit. An arm and its control use the same card type.
#   cd ~/wdb/stage8 && sbatch --job-name=wdb8-<arm> [--gpus=a100-80:1] cluster/arm.sbatch <arm> \
#     --target <organism file, or "released" for CL and CL-trig> --target-sha256 <sha> \
#     --ci-start <C-s0 network> --ci-sha256 <sha> \
#     --prompts <file> --prompts-sha256 <sha> [--special-rows <file> --special-sha256 <sha>] [more]
#SBATCH --partition=gpu-long
#SBATCH --gpus=h100-96:1
#SBATCH --exclude=xgpj0
#SBATCH --time=3-00:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$HOME/wdb/stage8/cluster/env.sh"
require_gpu
arm="$1"; shift
CHUNK="$(cat outputs/chunk.txt)"
echo "start $(date) host $(hostname) commit $(cat COMMIT 2>/dev/null) arm $arm chunk $CHUNK"
"$PY" scripts/routea_train.py --arm "$arm" --chunk "$CHUNK" --lean-disk --max-hours 70 "$@"
echo "end $(date)"
