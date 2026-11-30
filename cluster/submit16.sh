#!/bin/bash
# Stage 16 (exploratory; protocols/stage16-training-course-and-group-interaction.md, version 1.1). First one CPU test job
# (the tests of this stage and of Stages 9, 7b and 6c, and of the multi-matrix target), then, each only if the tests
# pass (--dependency=afterok):
#   wdb16-APB-s<seed> parts A, P and B, twelve-matrix organism of one seed, all five checkpoints (part B is measured at
#                     steps 200 and 3,200 only; scripts/diag_course16.py skips it at the others), one T4
#   wdb16-W           part W on the CPU: the self-test of scripts/reanalysis/r10_write_course.py, then the script
# The jobs run in their own copy of the code, the tree at WDB_ROOT (default $HOME/wdb/part1), through
# cluster/stage16.sbatch; organisms, prompt tables and records are read from that tree's outputs and data folders.
# Submits nothing if a job named wdb16-* is already queued or running, or if the tree lacks the twelve-matrix organisms
# or the data folder (cluster/deploy.sh fills only ~/wdb/repo; the tree at WDB_ROOT is set up by hand). Prints the job
# ids.
# Usage on the cluster login node, from $WDB_ROOT:  bash cluster/submit16.sh
# Tables afterwards (standard library only): python3 scripts/summarise_stage16.py
set -euo pipefail
export WDB_ROOT="${WDB_ROOT:-$HOME/wdb/part1}"
cd "$WDB_ROOT"
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb16-'; then
  echo "a job named wdb16-* is already queued or running; nothing submitted" >&2
  squeue -u "$USER" -o '%.12i %.24j %.10T %.12M' | grep -E 'JOBID|wdb16-' >&2 || true
  exit 1
fi
for needed in outputs/stage7_gpt2_t1p2_all/organisms_multi data; do
  if [ ! -d "$WDB_ROOT/$needed" ]; then
    echo "$WDB_ROOT/$needed is missing: the jobs would read no organisms, prompts or training records; nothing submitted" >&2
    exit 1
  fi
done

JOB=cluster/stage16.sbatch
T4="--partition=gpu --time=02:59:00 --gpus=nv:1 --constraint=t4"
TWELVE=configs/stage7_gpt2_t1p2_all.yaml
twelve() { echo "bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s$1-lr0.001-v4"; }
at() { local name=$1; shift; for step in "$@"; do printf '%s@%s ' "$name" "$step"; done; }
# the self-test first, then the script; the job ends with the first non-zero exit status
R10='import subprocess, sys; s = "scripts/reanalysis/r10_write_course.py"; sys.exit(subprocess.call([sys.executable, s, "--self-test"]) or subprocess.call([sys.executable, s]))'

t=$(sbatch --parsable --partition=normal --time=00:30:00 --export=ALL,WDB_NEED_GPU=0 --job-name=wdb16-tests-all $JOB \
  -m pytest -x -q -p no:cacheprovider tests/test_stage16.py tests/test_stage9.py tests/test_stage7b.py tests/test_stage6c.py tests/test_multi_target.py)
echo "tests wdb16-tests-all $t"
AFTER="--dependency=afterok:$t"

for seed in 0 1 2; do
  j=$(sbatch --parsable $AFTER $T4 --job-name=wdb16-APB-s$seed $JOB scripts/diag_course16.py --config $TWELVE \
    --parts A P B --organisms $(at "$(twelve $seed)" 200 400 800 1600 3200))
  echo "A, P and B seed $seed wdb16-APB-s$seed $j"
done

j=$(sbatch --parsable $AFTER --partition=normal --export=ALL,WDB_NEED_GPU=0,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1 \
  --job-name=wdb16-W $JOB -c "$R10")
echo "W wdb16-W $j"
