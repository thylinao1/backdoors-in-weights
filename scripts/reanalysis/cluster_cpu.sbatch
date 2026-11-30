#!/bin/bash
# CPU job for the re-analysis scripts R7, R8 and R9 of note 29 (scripts/reanalysis/). No GPU is asked for or used.
# Submit from ~/wdb/repo (the log goes to ~/wdb/repo/logs):
#   sbatch --job-name=wdb-r7 scripts/reanalysis/cluster_cpu.sbatch r7_control_units.py plain
#   sbatch --job-name=wdb-r8 scripts/reanalysis/cluster_cpu.sbatch r8_sparse_ceiling.py stage8
#   sbatch --job-name=wdb-r9 scripts/reanalysis/cluster_cpu.sbatch r9_write_directions.py plain
# Argument 1: the script (one of the three). Argument 2: the environment kind, 'plain' (the environment of
# cluster/job.sbatch: ~/wdb/venv, PYTHONPATH ~/wdb/repo/src) for r7 and r9, 'stage8' (stage8/cluster/env.sh: the VPD
# environment with the param-decomp library and ~/wdb/stage8/src) for r8. Further arguments go to the script.
# The job runs '<script> --self-test' first and stops if it fails, then the script itself. The script's exit status is
# passed on: 2 for STOP (an input not as expected), 3 for CONTROL FAILED (r7, r8: outputs written but marked unusable).
#SBATCH --partition=normal
#SBATCH --time=02:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
SCRIPT="${1:?usage: cluster_cpu.sbatch <script.py> <plain|stage8> [script arguments]}"
KIND="${2:?usage: cluster_cpu.sbatch <script.py> <plain|stage8> [script arguments]}"
shift 2
case "$SCRIPT:$KIND" in
  r7_control_units.py:plain | r9_write_directions.py:plain | r8_sparse_ceiling.py:stage8) ;;
  *) echo "refusing '$SCRIPT' with environment '$KIND': r7 and r9 run with plain, r8 with stage8"; exit 2 ;;
esac
REPO="$HOME/wdb/repo"
TARGET="$REPO/scripts/reanalysis/$SCRIPT"
[ -f "$TARGET" ] || { echo "missing $TARGET: copy the script there first"; exit 2; }
if [ "$KIND" = "plain" ]; then
  # as cluster/job.sbatch
  export TMPDIR="$HOME/tmp" PIP_CACHE_DIR="$HOME/.cache/pip"
  export PYTHONPATH="$HOME/wdb/repo/src" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
  cd "$REPO"
  PY="$HOME/wdb/venv/bin/python"
else
  ENV_SH="$HOME/wdb/stage8/cluster/env.sh"
  [ -f "$ENV_SH" ] || ENV_SH="$REPO/stage8/cluster/env.sh"
  # shellcheck disable=SC1090
  source "$ENV_SH"  # sets PY, PYTHONPATH, WDBV_ROOT, WDB8_ROOT and cds to WDB8_ROOT
fi
mkdir -p "$TMPDIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
echo "start $(date) host $(hostname) job ${SLURM_JOB_ID:-none} script $SCRIPT env $KIND python $PY commit $(cat "$REPO/COMMIT" 2>/dev/null || echo unknown)"
echo "sha256 of the script: $(sha256sum "$TARGET" | cut -d' ' -f1)"
if ! "$PY" "$TARGET" --self-test; then
  echo "SELF-TEST FAILED for $SCRIPT on $(hostname); the analysis was not run"
  echo "end $(date) host $(hostname) status self-test-failed"
  exit 1
fi
status=0
"$PY" "$TARGET" "$@" || status=$?
echo "end $(date) host $(hostname) status $status"
exit "$status"
