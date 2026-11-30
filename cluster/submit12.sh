#!/bin/bash
# Stage 12 measures, main parts (exploratory; protocols/stage12-survival-matched-fidelity.md, version 1.0, sections 2, 4
# and 8). First one test job on a T4 (scripts/stage12_smoke.py: the unit tests of this stage and of the code it imports,
# with their torch tests, then a smoke run of 50 prompts on Q seed 0 and one of 20 prompts on F4 seed 0 in the VPD
# environment, two conditions per family each), then ten measuring jobs that wait for it (--dependency=afterok; in the
# shared queue cluster/submit_wait.sh submits them only after the test job ended COMPLETED 0:0), one seed per job except
# Q (both seeds in one job, as section 8 says):
#   wdb12-S12-s0        S12 seed 0 (twelve matrices), about 0.95 h; first, because part F waits for its time (section 8)
#   wdb12-Q             Q seeds 0 and 2 (one matrix each), about 1.3 h
#   wdb12-CS3-s<seed>   C (rank-12 control, L8) and S3 (L6, L8, L10) of one seed, about 1.3 h
#   wdb12-S12-s1, -s2   S12 of one seed, about 0.95 h
#   wdb12-F4-s<seed>    F4 of one seed (four-layer model, VPD environment, cluster/stage8.sbatch), about 0.75 h
# Times are this build's cost figures from the protocol's per-step figures (scripts/stage12_conditions.py:
# estimated_job_seconds; a test checks every job is under 2.5 hours), with every report at the protocol's 30 seconds.
# Each measuring job runs the checks of section 4 first for every organism; a failed check stops that organism, the job
# measures the others and ends with exit code 3. Part F (Stage 10 k = 3 and k = 12) is a separate plan,
# cluster/submit12_partF.sh, that submits only when parts A and B of S12 seed 0 took at most 1.5 times the protocol's
# estimate (scripts/stage12_conditions.py part-f-gate).
# The plan stops, submitting nothing, if an input of the checks or a checkpoint file of a chosen group is missing
# (scripts/stage12_conditions.py check-inputs --part main), and if a job named wdb12-* is already queued.
# STAGE12_GROUPS (space-separated job groups, in the order to submit) limits the plan to those groups, for the author to
# run the others when a stored input of one group is gone (the protocol stops only that organism); default: all ten.
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh: bash cluster/submit12.sh
# In a shared queue: PLAN=cluster/submit12.sh PREFIX=wdb12 bash cluster/submit_wait.sh (see that file).
# PLAN_PYTHON overrides the interpreter that reads the records (default ~/wdb/venv/bin/python; standard library only).
# Tables afterwards (standard library only): python3 scripts/summarise_stage12.py; figures on a local machine:
# python3 scripts/plot_stage12.py
set -euo pipefail
cd ~/wdb/repo
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb12-'; then
  echo "a job named wdb12-* is already queued; nothing submitted" >&2
  exit 1
fi
PY=${PLAN_PYTHON:-$HOME/wdb/venv/bin/python}
if [ ! -x "$PY" ]; then
  echo "no Python interpreter at $PY (set PLAN_PYTHON); nothing submitted" >&2
  exit 2
fi
if [ -n "${STAGE12_GROUPS:-}" ]; then
  CHOSEN=$STAGE12_GROUPS
else
  CHOSEN=$("$PY" scripts/stage12_conditions.py plan-groups --part main)
fi
# shellcheck disable=SC2086  # the groups are words
if ! "$PY" scripts/stage12_conditions.py check-inputs --part main --groups $CHOSEN; then
  echo "STOP: the inputs of the Stage 12 checks or the checkpoint files of groups $CHOSEN are not all present, or a" \
       "group is not of the main part (see the list above); nothing submitted" >&2
  exit 3
fi
specs() { "$PY" scripts/stage12_conditions.py specs --group "$1"; }

T4="--partition=gpu --time=02:59:00 --gpus=nv:1 --constraint=t4"
# shellcheck disable=SC2086
t=$(sbatch --parsable --partition=gpu --time=01:30:00 --gpus=nv:1 --constraint=t4 --job-name=wdb12-tests-all \
  cluster/job.sbatch scripts/stage12_smoke.py --part main --groups $CHOSEN)
echo "tests wdb12-tests-all $t"
AFTER="--dependency=afterok:$t"

measure() {  # measure <job group> <sbatch script>
  local group=$1 script=$2 j organisms
  organisms=$(specs "$group")  # an assignment, so that a failure stops the plan (set -e)
  j=$(sbatch --parsable $AFTER $T4 --job-name=wdb12-$group $script scripts/stage12_survival_curves.py \
    --organisms $organisms)
  echo "measure wdb12-$group $j"
}

for group in $CHOSEN; do
  case $group in
    F4-*) measure "$group" cluster/stage8.sbatch ;;
    *) measure "$group" cluster/job.sbatch ;;
  esac
done
