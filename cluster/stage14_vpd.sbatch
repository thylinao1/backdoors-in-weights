#!/bin/bash
# Stage 14 (protocols/stage14-second-seed-trigger-pair.md, version 1.0): one job in the Stage 8 environment (VPD library,
# ~/wdb/vpd/env), from the Stage 8 deployment ~/wdb/stage8 (stage8/cluster/deploy.sh), with the repository deployment
# ~/wdb/repo (cluster/deploy.sh) as WDB_REPO, where the Stage 14 registry and gates live. Both deployments must hold the
# same commit (their COMMIT files) from a clean tree (no label ending in -dirty), or the job stops with exit code 2 before
# any work. The first argument is the wave of the plan whose gate the job checks first (scripts/stage14_gates.py check
# --commit: every record of the earlier waves present and complete, and the test marker of this commit and wave, written
# by the wave's own test job when every step of it passed); a closed gate ends the job with exit code 4 before anything
# runs or is written. T (the test job, scripts/stage14_smoke.py --wave WAVE, which checks the gate of that wave itself
# and writes the marker) has no gate here. Then the script and its arguments run from ~/wdb/stage8: the Stage 8 scripts
# of part K, W1, W2 and W3 unchanged, or the Stage 14 scripts. A failed check of section 4 ends a job with exit code 3; a
# report job of weight_tests14.py started before its select job ended exits with code 4.
# T4, 3-hour limit, 48 GB host memory (part X holds four pieces sources, about 1.9 GB, and one importance network of
# 2.16 GB in float32). Submitted by cluster/submit14.sh, from ~/wdb/repo (logs under ~/wdb/repo/logs):
#   sbatch --job-name=wdb14-<what> cluster/stage14_vpd.sbatch <wave> scripts/<script>.py [arguments]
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
wave="${1:?the wave whose gate this job checks (T: the test job, no gate)}"
shift
require_gpu
if [ "$wave" != "T" ]; then
  status=0
  "$PY" "$WDB_REPO/scripts/stage14_gates.py" check "$wave" --root "$HOME/wdb" --commit "$stage8_commit" || status=$?
  if [ "$status" -ne 0 ]; then
    echo "the gate of wave $wave is closed at commit $stage8_commit (exit $status): an earlier part is incomplete or the" \
      "test job of this wave has not passed at this commit; nothing was run"
    exit 4
  fi
fi
echo "start $(date) host $(hostname) commit $stage8_commit wave $wave"
"$PY" "$@"
echo "end $(date)"
