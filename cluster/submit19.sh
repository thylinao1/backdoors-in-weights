#!/bin/bash
# Stage 19 (exploratory; protocols/stage19-which-attention-heads.md, version 1.0). First one CPU test job (the tests of
# this stage and of Stages 17, 16 and 9, and of the multi-matrix target), then, each only if the tests pass
# (--dependency=afterok), one T4 per seed:
#   wdb19-s<seed>   parts L, H and D, the twelve-matrix organism of one seed at steps 200 and 3,200 (scripts/diag_heads19.py)
# The jobs run in their own copy of the code, the tree at WDB_ROOT (default $HOME/wdb/part1), through
# cluster/stage16.sbatch; organisms, prompt tables and the records of Stages 16 and 17 are read from that tree's outputs
# and data folders.
# Submits nothing if a job named wdb19-* is already queued or running, or if the tree lacks the Stage 7 organism folder,
# the data folder, or the Stage 16 and Stage 17 record files (diag_course16.*.jsonl, diag_surplus17.*.jsonl) that the
# checks compare with. Prints the job ids.
# Usage on the cluster login node, from $WDB_ROOT:  bash cluster/submit19.sh
# Tables afterwards (standard library only): python3 scripts/summarise_stage19.py
set -euo pipefail
export WDB_ROOT="${WDB_ROOT:-$HOME/wdb/part1}"
cd "$WDB_ROOT"
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb19-'; then
  echo "a job named wdb19-* is already queued or running; nothing submitted" >&2
  squeue -u "$USER" -o '%.12i %.24j %.10T %.12M' | grep -E 'JOBID|wdb19-' >&2 || true
  exit 1
fi
for needed in outputs/stage7_gpt2_t1p2_all/organisms_multi data; do
  if [ ! -d "$WDB_ROOT/$needed" ]; then
    echo "$WDB_ROOT/$needed is missing: the jobs would read no organisms or prompts; nothing submitted" >&2
    exit 1
  fi
done
RECORDS="$WDB_ROOT/outputs/stage7_gpt2_t1p2_all/records"
for prefix in diag_course16 diag_surplus17; do
  if ! compgen -G "$RECORDS/$prefix.*.jsonl" > /dev/null; then
    echo "no $prefix.*.jsonl in $RECORDS: the checks against Stages 16 and 17 would fail; nothing submitted" >&2
    exit 1
  fi
done

JOB=cluster/stage16.sbatch
T4="--partition=gpu --time=02:59:00 --gpus=nv:1 --constraint=t4"
at() { local name=$1; shift; for step in "$@"; do printf '%s@%s ' "$name" "$step"; done; }
twelve() { echo "bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s$1-lr0.001-v4"; }

t=$(sbatch --parsable --partition=normal --time=00:30:00 --export=ALL,WDB_NEED_GPU=0 --job-name=wdb19-tests-all $JOB \
  -m pytest -x -q -p no:cacheprovider tests/test_stage19.py tests/test_stage17.py tests/test_stage16.py tests/test_stage9.py tests/test_multi_target.py)
echo "tests wdb19-tests-all $t"
AFTER="--dependency=afterok:$t"

for seed in 0 1 2; do
  j=$(sbatch --parsable $AFTER $T4 --job-name=wdb19-s$seed $JOB scripts/diag_heads19.py --config configs/stage7_gpt2_t1p2_all.yaml \
    --organisms $(at "$(twelve $seed)" 200 3200))
  echo "seed $seed wdb19-s$seed $j"
done
