#!/bin/bash
# Stage 11 part D (protocols/stage11-vpd-cross-evaluations.md, version 1.0): the jobs of the SWD and singular unit sets, in
# the Stage 8 environment (the VPD environment, which also runs the repository's code, as the Stage 8b cells did), with
# both deployments at the same commit from a clean tree (no label ending in -dirty; else exit code 2). Two modes:
#   kl              the activation removals with both KLs (scripts/stage11_unit_kl.py under scripts/with_others.py), one
#                   process per changed matrix L0 to L3; a matrix whose check fails is recorded and the others still run;
#                   the job then ends with exit code 3
#   weights MATRIX  the reference fits of the matrix (scripts/stage11_base_fits.py, repository code; exit code 3 if its
#                   checks fail, and nothing more runs), then its weight tests E1 and E2 (stage8/scripts/unit_weight_tests.py)
# Submitted by cluster/submit11.sh, from ~/wdb/repo (logs under ~/wdb/repo/logs):
#   sbatch --job-name=wdb11-unit-kl cluster/stage11_unit.sbatch kl
#   sbatch --job-name=wdb11-unit-weights-L0 cluster/stage11_unit.sbatch weights h.0.mlp.down_proj
#SBATCH --partition=gpu
#SBATCH --gpus=nv:1
#SBATCH --constraint=t4
#SBATCH --exclude=xgpj0
#SBATCH --time=02:59:00
#SBATCH --mem=32G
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
SPEC="bd-r4-L0.1.2.3-s0-lr0.001-v4@400"
mode="${1:?mode kl or weights}"
echo "start $(date) host $(hostname) commit $stage8_commit mode $mode"
case "$mode" in
  kl)
    cd "$WDB_REPO"
    worst=0
    for m in 0 1 2 3; do
      status=0
      "$PY" scripts/with_others.py --spread "$SPEC" -- scripts/stage11_unit_kl.py \
        --config "configs/stage8b_pile4l_t1p2_L$m.yaml" --organisms "$SPEC" || status=$?
      echo "matrix L$m exit $status"
      if [ "$status" -ne 0 ] && [ "$status" -ne 3 ]; then exit "$status"; fi
      if [ "$status" -eq 3 ]; then worst=3; fi
    done
    echo "end $(date)"
    exit "$worst"
    ;;
  weights)
    matrix="${2:?the matrix, h.<i>.mlp.down_proj}"
    cd "$WDB_REPO"
    "$PY" scripts/stage11_base_fits.py --matrices "$matrix"
    cd "$WDB8_ROOT"
    "$PY" scripts/unit_weight_tests.py --matrix "$matrix"
    ;;
  *)
    echo "unknown mode $mode"; exit 2 ;;
esac
echo "end $(date)"
