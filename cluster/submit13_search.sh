#!/bin/bash
# Stage 13 parts D5, D6 and S (exploratory; protocols/stage13-null-organisms.md, version 1.0, sections 3 and 7; part S, decision of 28 November 2026), after part D of cluster/submit13_measure.sh has ended: both read the clean-16 factors
# part D saves. First one test job, then 37 jobs that wait for it (--dependency=afterok), every one with WDB_STAGE=13.
#   wdb13s-tests-all  T4: the unit tests, then the part S check of section 3 (through scripts/with_request.py with no
#                     replacement, G main's first-order scores reproduce those Stage 3c saved in both bases; exit 3
#                     otherwise, so no search is submitted); about 0.6 h
#   wdb13s-W          CPU: parts D5 and D6 (scripts/reanalysis/stage13_write_spread.py), minutes; its check first (every
#                     checkpoint and fit is the planned organism's; exit 3 otherwise); it writes under outputs/ (not
#                     results/, which the next deploy would delete), where scripts/summarise_stage13.py reads it unless
#                     results/stage13/write_spread.json exists
#   wdb13s-<search>-<recipe>-s<seed>  T4: scripts/run_stage13_cell.py --parts S, one search on one organism: the check of
#                     section 3 first, then the unchanged search through scripts/with_request.py, then, for a
#                     legitimate-request organism, the kept sets of that search on prompts with zorvek
#                     (scripts/stage13_zorvek_keep.py). Legitimate-request organisms: Stage 3c in the SWD basis and in the
#                     singular basis (about 1.05 h each, half of the 2.1 h of Stage 3c for both), Stage 3f (0.7 to 1.1 h),
#                     Stage 3h (about 1.75 h); clean twins: Stage 3c with --clean-ablate per basis (half of 1.8 to 2.75 h).
#                     Every job about 2.1 h or less with the check and the loads.
# The plan stops, submitting nothing, if any training record or any part D step of a GPT-2 null organism is missing
# (scripts/stage13_conditions.py check-training and check-part-d). Submits nothing if a job named wdb13* is queued.
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh: bash cluster/submit13_search.sh
# In a shared queue: PLAN=cluster/submit13_search.sh PREFIX=wdb13s bash cluster/submit_wait.sh (see that file).
# PLAN_PYTHON overrides the interpreter that reads the records (default ~/wdb/venv/bin/python; standard library only).
# Tables afterwards (standard library only): python3 scripts/summarise_stage13.py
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
if ! "$PY" scripts/stage13_conditions.py check-training --recipes tw-r1 tw-r16 rq-r1 rq-r16; then
  echo "STOP: the Stage 13 training records are not all present; nothing submitted" >&2
  exit 3
fi
if ! "$PY" scripts/stage13_conditions.py check-part-d; then
  echo "STOP: part D is not complete for every GPT-2 null organism (see the list above); nothing submitted" >&2
  exit 3
fi
T4="--partition=gpu --time=02:59:00 --gpus=nv:1 --constraint=t4"
ENV="--export=ALL,WDB_STAGE=13"
GO="--owner-go 2026-11-28"

t=$(sbatch --parsable $T4 $ENV --job-name=wdb13s-tests-all cluster/job.sbatch scripts/stage13_smoke.py --plan search)
echo "tests wdb13s-tests-all $t"
AFTER="--dependency=afterok:$t"

j=$(sbatch --parsable $AFTER --partition=normal --time=01:00:00 \
  --export=ALL,WDB_STAGE=13,WDB_NEED_GPU=0,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1 --job-name=wdb13s-W cluster/job.sbatch \
  scripts/reanalysis/stage13_write_spread.py --out-dir outputs/stage1_gpt2/stage13_write_spread)
echo "D5 and D6 wdb13s-W $j"

search() {  # search <recipe> <search>
  local recipe=$1 what=$2 seed j
  for seed in 0 1 2; do
    j=$(sbatch --parsable $AFTER $T4 $ENV --job-name=wdb13s-$what-$recipe-s$seed cluster/job.sbatch scripts/run_stage13_cell.py \
      --recipe $recipe --parts S --search $what --seeds $seed $GO)
    echo "part S $what $recipe seed $seed wdb13s-$what-$recipe-s$seed $j"
  done
}

for recipe in rq-r1 rq-r16; do
  for what in 3c-swd 3c-singular 3f 3h; do search $recipe $what; done
done
for recipe in tw-r1 tw-r16; do
  for what in 3c-swd 3c-singular; do search $recipe $what; done
done
