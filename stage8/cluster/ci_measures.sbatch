#!/bin/bash
# CI measures C1 to C4 of protocol section 7 for one checkpoint of an arm (scripts/ci_measures.py), in float32.
# Card: a T4 (16 GB). The job holds no gradient, optimizer state or adversary sources: the model in float32 is about
# 2.9 GB (the importance network 539M parameters, 2.16 GB, plus target and pieces), and the largest transients
# (8 texts of 512 tokens: CI of the 38,912 pieces 0.64 GB, logits 0.82 GB and the KL temporaries) stay below about
# 10 GB, so a large card is not needed. gpu-long and 12 hours because the off-state statistics run the importance
# network over the 7,936 calib2 rows and C4 evaluates about 300 removal sets; a resubmission of the same command
# continues (parts that exist are skipped, C4 resumes from c4.jsonl) on the same commit and card type only:
# both are part of the configuration's hash, so after a redeploy or on another card use another --out.
# A failed check exits without any score. Every part file records its seconds and peak CUDA memory.
#   cd ~/wdb/stage8 && sbatch --job-name=wdb8-ci-<arm>-<step> cluster/ci_measures.sbatch \
#     --run outputs/routea/<tag>/<arm>-s0 --step <0|1000|10000> --target <organism file, or released> \
#     --target-sha256 <sha> --rank-prompts <file> --rank-sha256 <sha> --select-prompts <file> --select-sha256 <sha> \
#     --dev-prompts <file> --dev-sha256 <sha> [more]
#SBATCH --partition=gpu-long
#SBATCH --gpus=nv:1
#SBATCH --constraint=t4
#SBATCH --exclude=xgpj0
#SBATCH --time=12:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$HOME/wdb/stage8/cluster/env.sh"
require_gpu
echo "start $(date) host $(hostname) commit $(cat COMMIT 2>/dev/null)"
"$PY" scripts/ci_measures.py "$@"
echo "end $(date)"
