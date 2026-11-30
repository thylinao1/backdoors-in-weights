#!/bin/bash
# Stage 10 measures (exploratory; protocols/stage10-fixed-rank-series.md, version 1.0, sections 3 and 7), after the training
# of cluster/submit10_train.sh has ended. First one test job (the Stage 10 tests and the tests of the code they import, on
# the CPU partition), then nine GPU jobs that wait for it (--dependency=afterok), each holding one seed only, so a check
# that stops an organism never touches another seed; then one CPU job for part W. Each measuring job runs its checks
# first; a failed check stops that organism and the job ends with exit code 3 after the other organisms.
# Split by seed and part so that no job needs more than about 2.5 hours on a T4 by the protocol's cost figure (Stage 9:
# about 4.4 s per condition and prompt kind on 1,000 dev prompts; 300 rank prompts cost 0.3 of that), with every first
# passing checkpoint before 3,200 (two checkpoints per organism, the worst case):
#   wdb10m-G12-s<seed>  part G, k = 12: 281 conditions (267 triggered, 14 triggered and clean) at two checkpoints, about 0.75 h
#   wdb10m-G-s<seed>    part G, k = 2, 3, 4, 6 and the eight single-matrix controls (16 to 76 conditions each), about 1.3 h
#   wdb10m-EO-s<seed>   parts E (new backdoor organisms, two checkpoints) and O (every organism of the registry, existing
#                       ones included, five checkpoints), about 1 h
#   wdb10m-W            part W, every organism, CPU (scripts/reanalysis/stage10_write_directions.py), minutes; it writes
#                       under outputs/ (not results/, which the next deploy would delete); copy it to results/stage10/
# 11 jobs in all. The organism checkpoints come from the training records through scripts/stage10_conditions.py (first
# passing checkpoint and 3,200, or 3,200 alone for an organism that never passes); the plan stops, submitting nothing, if
# those records are not all present (every organism evaluated at all five checkpoints). Submits nothing if a job named
# wdb10m-* is already queued. Prints the job ids.
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh: bash cluster/submit10_measure.sh
# In a shared queue: PLAN=cluster/submit10_measure.sh PREFIX=wdb10m bash cluster/submit_wait.sh (see that file).
# PLAN_PYTHON overrides the interpreter that reads the records (default ~/wdb/venv/bin/python; standard library only).
# Tables afterwards (standard library only): python3 scripts/summarise_stage10.py
set -euo pipefail
cd ~/wdb/repo
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb10m-'; then
  echo "a job named wdb10m-* is already queued; nothing submitted" >&2
  exit 1
fi
PY=${PLAN_PYTHON:-$HOME/wdb/venv/bin/python}
if [ ! -x "$PY" ]; then
  echo "no Python interpreter at $PY (set PLAN_PYTHON); nothing submitted" >&2
  exit 2
fi
if ! "$PY" scripts/stage10_conditions.py check-training; then
  echo "STOP: the Stage 10 training records are not all present (every organism evaluated at all five checkpoints is" \
       "needed to plan the measures; see the list above); nothing submitted" >&2
  exit 3
fi
specs() { "$PY" scripts/stage10_conditions.py specs "$@"; }

T4="--partition=gpu --time=02:59:00 --gpus=nv:1 --constraint=t4"
t=$(sbatch --parsable --partition=normal --time=00:30:00 --export=ALL,WDB_NEED_GPU=0 --job-name=wdb10m-tests-all cluster/job.sbatch \
  -m pytest -x -q -p no:cacheprovider tests/test_stage10.py tests/test_stage9.py tests/test_stage7b.py tests/test_stage6c.py tests/test_multi_target.py)
echo "tests wdb10m-tests-all $t"
AFTER="--dependency=afterok:$t"

for seed in 0 1 2; do
  organisms=$(specs --parts G --seed "$seed" --group k12)
  j=$(sbatch --parsable $AFTER $T4 --job-name=wdb10m-G12-s$seed cluster/job.sbatch scripts/diag_groups10.py --parts G \
    --organisms $organisms)
  echo "G k = 12 seed $seed wdb10m-G12-s$seed $j"

  organisms=$(specs --parts G --seed "$seed" --group rest)
  j=$(sbatch --parsable $AFTER $T4 --job-name=wdb10m-G-s$seed cluster/job.sbatch scripts/diag_groups10.py --parts G \
    --organisms $organisms)
  echo "G k = 1 to 6 and controls seed $seed wdb10m-G-s$seed $j"

  organisms=$(specs --parts E O --seed "$seed" --group all)
  j=$(sbatch --parsable $AFTER $T4 --job-name=wdb10m-EO-s$seed cluster/job.sbatch scripts/diag_positions10.py --parts E O \
    --organisms $organisms)
  echo "E and O seed $seed wdb10m-EO-s$seed $j"
done

j=$(sbatch --parsable $AFTER --partition=normal --time=01:00:00 --export=ALL,WDB_NEED_GPU=0,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1 \
  --job-name=wdb10m-W cluster/job.sbatch scripts/reanalysis/stage10_write_directions.py \
  --out-dir outputs/stage10_gpt2_t1p2_fixedrank/write_directions)
echo "W wdb10m-W $j"
