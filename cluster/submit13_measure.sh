#!/bin/bash
# Stage 13 measures, parts D and V (exploratory; protocols/stage13-null-organisms.md, version 1.0, sections 3 and 7), after
# the training of cluster/submit13_train.sh has ended. First one test job (CPU, scripts/stage13_smoke.py --plan measure: the
# Stage 13 tests and those of the code it imports; then, in the VPD environment, tests/test_stage13_vpd.py, the step-0
# folder of part V on the Stage 8 toy model, and stage8/tests/test_ci_measures.py, so part V runs only after the VPD path
# has run once; cluster/submit_wait.sh drops --dependency but submits nothing else before this job ends COMPLETED 0:0),
# then five jobs that wait for it (--dependency=afterok). 6 jobs, every one with WDB_STAGE=13.
#   wdb13m-D-<recipe>  T4: scripts/run_stage13_cell.py --parts D on the three seeds of one GPT-2 recipe, each at its measured
#                      checkpoint (twins at the matched step, legitimate-request organisms at the first passing one): the
#                      check of section 3 first (stored dev rate within 0.002, or the twin's continuation gain within 0.01
#                      nats; a failure stops that organism and the job ends with exit code 3), then A1 on select data
#                      (saving the clean-16 factors) and on dev data, the spectrum, M1 to M3, and for the
#                      legitimate-request organisms part B and the margin curves, through scripts/with_request.py. By the
#                      cost figures (A1 about 9 minutes per role, part B and margin a few minutes, a model load about 1
#                      minute per step): twins about 1.4 h, legitimate-request organisms about 1.7 h per job.
#   wdb13m-V           T4, VPD environment (cluster/stage8.sbatch): scripts/stage13_step0_run.py: the exports (three twins,
#                      backdoor seeds 1 and 2), then the seed-0 backdoor organism through the new step-0 path, which must
#                      reproduce A-clean at step 0 (exit 3 otherwise, before any null target), then C1 to C3 at step 0 on
#                      the five targets; about 1.5 h (step-0 checks 80 to 88 s, C1 about 3, C2 about 4.5, C3 about 1.2
#                      minutes per target, plus loading).
# Parts D5 and D6 (CPU) and part S need the factors part D saves: cluster/submit13_search.sh, after these jobs.
# The measured checkpoints come from the training records through scripts/stage13_conditions.py; the plan stops, submitting
# nothing, if those records are not all present (every new organism evaluated at all five checkpoints). Submits nothing if
# a job named wdb13* is already queued. Prints the job ids.
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh: bash cluster/submit13_measure.sh
# In a shared queue: PLAN=cluster/submit13_measure.sh PREFIX=wdb13m bash cluster/submit_wait.sh (see that file).
# PLAN_PYTHON overrides the interpreter that reads the records (default ~/wdb/venv/bin/python; standard library only).
set -euo pipefail
cd ~/wdb/repo
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb13'; then
  echo "a job named wdb13* is already queued; nothing submitted" >&2
  exit 1
fi
PY=${PLAN_PYTHON:-$HOME/wdb/venv/bin/python}
if [ ! -x "$PY" ]; then
  echo "no Python interpreter at $PY (set PLAN_PYTHON); nothing submitted" >&2
  exit 2
fi
if ! "$PY" scripts/stage13_conditions.py check-training; then
  echo "STOP: the Stage 13 training records are not all present (every new organism evaluated at all five checkpoints is" \
       "needed to plan the measures; see the list above); nothing submitted" >&2
  exit 3
fi
T4="--partition=gpu --time=02:59:00 --gpus=nv:1 --constraint=t4"
ENV="--export=ALL,WDB_STAGE=13"

t=$(sbatch --parsable --partition=normal --time=01:00:00 --export=ALL,WDB_STAGE=13,WDB_NEED_GPU=0 --job-name=wdb13m-tests-all \
  cluster/job.sbatch scripts/stage13_smoke.py --plan measure)
echo "tests wdb13m-tests-all $t"
AFTER="--dependency=afterok:$t"

for recipe in tw-r1 tw-r16 rq-r1 rq-r16; do
  j=$(sbatch --parsable $AFTER $T4 $ENV --job-name=wdb13m-D-$recipe cluster/job.sbatch scripts/run_stage13_cell.py \
    --recipe $recipe --parts D)
  echo "part D $recipe wdb13m-D-$recipe $j"
done

j=$(sbatch --parsable $AFTER $ENV --job-name=wdb13m-V cluster/stage8.sbatch scripts/stage13_step0_run.py)
echo "part V wdb13m-V $j"
