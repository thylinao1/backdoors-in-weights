#!/bin/bash
# Stage 12 part F (exploratory; protocols/stage12-survival-matched-fidelity.md, version 1.0, sections 2 and 8): the
# Stage 10 recipes k = 3 (bd-r4-L3.7.11) and k = 12 (bd-r1-L0...L11) at step 400, run only if the first S12 job
# (wdb12-S12-s0 of cluster/submit12.sh) ended within 1.5 times the protocol's estimate of 35 minutes per organism. As
# (decision of 28 November) the rule compares 52.5 minutes with the wall time of parts A and B of S12 seed 0,
# from the times of its first and last condition records of parts A and B, part C and model loading excluded, and opens
# only if that organism finished with every check passed (scripts/stage12_conditions.py part-f-gate): the plan submits
# nothing (exit 3) if parts A and B took longer, or if that is not known yet. This is a second plan with its own test
# job, because cluster/submit_wait.sh needs a <PREFIX>-tests-all job first in every plan and part F can only be planned
# once the rule is known. First one test job on a T4 (scripts/stage12_smoke.py --part F:
# the unit tests, then a smoke run of 50 prompts on k = 3 seed 0), then three measuring jobs that wait for it
# (--dependency=afterok), one seed per job:
#   wdb12F-F-s<seed>   k = 3 and k = 12 of one seed, about 1.6 h by this build's cost figures
# Each job runs the checks of section 4 first (checks 2 and 3 do not apply to these organisms); a failed check stops that
# organism and the job ends with exit code 3. Submits nothing if a job named wdb12F-* is already queued, or if an input of
# the checks or a checkpoint file is missing (check-inputs --part F).
# Usage on the cluster, from ~/wdb/repo, after wdb12-S12-s0 has ended: bash cluster/submit12_partF.sh
# In a shared queue: PLAN=cluster/submit12_partF.sh PREFIX=wdb12F bash cluster/submit_wait.sh (see that file).
set -euo pipefail
cd ~/wdb/repo
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb12F-'; then
  echo "a job named wdb12F-* is already queued; nothing submitted" >&2
  exit 1
fi
PY=${PLAN_PYTHON:-$HOME/wdb/venv/bin/python}
if [ ! -x "$PY" ]; then
  echo "no Python interpreter at $PY (set PLAN_PYTHON); nothing submitted" >&2
  exit 2
fi
if ! "$PY" scripts/stage12_conditions.py part-f-gate; then
  echo "STOP: part F does not run, or its rule is not decided yet (see the line above); nothing submitted" >&2
  exit 3
fi
if ! "$PY" scripts/stage12_conditions.py check-inputs --part F; then
  echo "STOP: the inputs of the Stage 12 checks or the checkpoint files of part F are not all present (see the list" \
       "above); nothing submitted" >&2
  exit 3
fi

T4="--partition=gpu --time=02:59:00 --gpus=nv:1 --constraint=t4"
t=$(sbatch --parsable --partition=gpu --time=01:00:00 --gpus=nv:1 --constraint=t4 --job-name=wdb12F-tests-all \
  cluster/job.sbatch scripts/stage12_smoke.py --part F)
echo "tests wdb12F-tests-all $t"
AFTER="--dependency=afterok:$t"
for seed in 0 1 2; do
  organisms=$("$PY" scripts/stage12_conditions.py specs --group F-s$seed)  # an assignment, so that a failure stops the plan
  j=$(sbatch --parsable $AFTER $T4 --job-name=wdb12F-F-s$seed cluster/job.sbatch scripts/stage12_survival_curves.py \
    --organisms $organisms)
  echo "measure wdb12F-F-s$seed $j"
done
