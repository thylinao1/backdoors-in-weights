#!/bin/bash
# Stage 14 (protocols/stage14-second-seed-trigger-pair.md, version 1.0, section 4): the jobs of the standard-library run
# check (scripts/stage14_runcheck.py) on a CPU node, from the repository deployment ~/wdb/repo, with both deployments at
# the same commit from a clean tree (no label ending in -dirty; else exit code 2). Each mode first checks the gate of its
# wave with the test marker of this commit and wave (scripts/stage14_gates.py check --commit; else exit code 4):
#   runcheck   wave R, part R: the new runs against the seed-0 runs (check; exit code 3 if a rule fails, and nothing
#              more runs), then the sha256 list of the seed-0 files (seed0-write; refused with exit code 2 if it was
#              written before)
#   compare    wave end, after the last evaluation job: every earlier wave complete, then the seed-0 files compared
#              with that list (seed0-compare; exit code 3 on a difference)
# Hashing the kept checkpoints of the new runs and the seed-0 files reads about 40 GB.
# Submitted by cluster/submit14.sh, from ~/wdb/repo (logs under ~/wdb/repo/logs):
#   sbatch --job-name=wdb14-runcheck cluster/stage14_check.sbatch runcheck
#   sbatch --job-name=wdb14-seed0-compare cluster/stage14_check.sbatch compare
#SBATCH --partition=normal
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export WDB_REPO="$HOME/wdb/repo"
PY="$HOME/wdb/venv/bin/python"
stage8_commit="$(cat "$HOME/wdb/stage8/COMMIT" 2>/dev/null || true)"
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
mode="${1:?mode runcheck or compare}"
case "$mode" in
  runcheck) wave=R ;;
  compare) wave=end ;;
  *) echo "unknown mode $mode"; exit 2 ;;
esac
cd "$WDB_REPO"
echo "start $(date) host $(hostname) commit $repo_commit mode $mode"
status=0
"$PY" scripts/stage14_gates.py check "$wave" --root "$HOME/wdb" --commit "$repo_commit" || status=$?
if [ "$status" -ne 0 ]; then
  echo "the gate of wave $wave is closed at commit $repo_commit (exit $status): an earlier part is incomplete or the test" \
    "job of this wave has not passed at this commit; nothing was run"
  exit 4
fi
case "$mode" in
  runcheck)
    "$PY" scripts/stage14_runcheck.py check --root "$HOME/wdb"
    "$PY" scripts/stage14_runcheck.py seed0-write --root "$HOME/wdb"
    ;;
  compare)
    "$PY" scripts/stage14_runcheck.py seed0-compare --root "$HOME/wdb"
    ;;
esac
echo "end $(date)"
