#!/bin/bash
# Stage 11 (protocols/stage11-vpd-cross-evaluations.md, version 1.0): one job in the Stage 8 environment (VPD library,
# ~/wdb/vpd/env), from the Stage 8 deployment ~/wdb/stage8 (stage8/cluster/deploy.sh), with the repository deployment
# ~/wdb/repo (cluster/deploy.sh) as WDB_REPO, where the Stage 11 registry lives. Both deployments must hold the same
# commit (their COMMIT files) from a clean tree (no label ending in -dirty: the two deploy scripts decide it from
# different paths), or the job stops with exit code 2 before any work. A failed check of section 4 ends the
# job with exit code 3; a report job of weight_tests11.py started before its select job ended exits with code 4.
# T4, 3-hour limit, 48 GB host memory (the importance network is 2.16 GB in float32; part A holds five pieces sources,
# about 2.4 GB). Submitted by cluster/submit11.sh, from ~/wdb/repo (logs under ~/wdb/repo/logs):
#   sbatch --job-name=wdb11-<what> cluster/stage11_vpd.sbatch scripts/<script>.py [arguments]
#SBATCH --partition=gpu
#SBATCH --gpus=nv:1
#SBATCH --constraint=t4
#SBATCH --exclude=xgpj0
#SBATCH --time=02:59:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$HOME/wdb/stage8/cluster/env.sh"
export WDB_REPO="$HOME/wdb/repo"
stage8_commit="$(cat "$WDB8_ROOT/COMMIT" 2>/dev/null || true)"
repo_commit="$(cat "$WDB_REPO/COMMIT" 2>/dev/null || true)"
if [ -z "$stage8_commit" ] || [ "$stage8_commit" != "$repo_commit" ]; then
  echo "the Stage 8 deployment holds commit '$stage8_commit' and the repository '$repo_commit': deploy both from one commit"
  exit 2
fi
case "$stage8_commit" in
  *-dirty)
    echo "the deployments are labelled '$stage8_commit': deploy both from a clean tree (or a clean worktree) of one commit"
    exit 2 ;;
esac
require_gpu
echo "start $(date) host $(hostname) commit $stage8_commit"
"$PY" "$@"
echo "end $(date)"
