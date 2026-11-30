#!/bin/bash
# Stage 14 job plan (exploratory; protocols/stage14-second-seed-trigger-pair.md, version 1.0, sections 3, 4 and 8). No
# training: the two runs of seed 1 were submitted with the Stage 8 code; every job here evaluates their kept checkpoints,
# with those of seed 0, on a T4 (the run check and the comparison of the seed-0 files on a CPU node). The job list of one
# wave comes from the registry (scripts/stage14_conditions.py plan --wave WAVE: name|sbatch script|estimated hours|after|
# arguments), which reads the sha256 values of the new runs and the decided W3 budgets from the records at submission
# time, so the plan, the tests and the registry cannot drift apart. WAVE, in the order of the protocol (section 3):
#   R       wdb14-runcheck: part R (stage14_runcheck.py check, then seed0-write: the sha256 list of the seed-0 files)
#   K       part K: ci_measures.py of A-trig-s1 and CL-trig-s1 at steps 1,000 and 10,000 (4 jobs, about 1.6 h each)
#   W3      the Stage 8 W3 jobs of pair s1: weight_tests.py on select (all budgets) and on dev at 1, 16 and 64
#   W3-dev  weight_tests.py on dev at the budgets decided on select (none if no budget beyond 1, 16 and 64 is decided)
#   XW      part X (cross_eval14.py, 4 jobs), W1 and W2 (weight_measures.py, 2 jobs), part W (weight_tests14.py: part C
#           a, b, c and c4 split in two, part B in L0 and L3 for a, b, c each split in two, ceilings in L1 and L2); the
#           report jobs last, each after its select job
#   S       part S (spread14.py: S1, S2, S3 and S3b)
#   end     wdb14-seed0-compare (the seed-0 files compared with the list written in wave R)
# Every wave starts with its own test job wdb14-tests-all (stage14_smoke.py --wave WAVE: the Stage 14 tests and the toy
# smoke runs of every new entry point at the deployed commit; in waves XW and S also the new scripts of the wave on the
# real records, with few prompts and budgets, into outputs/stage14/smoke/<wave>/), which writes the test marker
# outputs/stage14/tests/<commit>/<wave>.json when every step passed. The plan of a wave is refused (nothing submitted)
# while a record of an earlier wave is missing or cannot be read (scripts/stage14_gates.py), and every other job checks
# the same gate and the marker of its own commit and wave before it starts, and exits with code 4 without writing
# anything when either is missing (cluster/submit_wait.sh drops the dependencies); such a job, a job that ran out of
# time, and a report job that started before its select job, are submitted again by hand with the same line (sbatch
# --job-name=<name> <script> <arguments>, as printed by the plan); they resume from their records. After a redeploy the
# wave's test job is run again first (its line from the plan), so that the marker of the new commit exists; the Stage 14
# scripts do not resume a folder of another commit (its folder is moved aside by hand first). A failed check of
# section 4 stops a job with exit code 3. Every evaluation seed is 0; the run seed is never passed on.
# Submits nothing if a job named wdb14-* is already queued, if the plan names a dependency that is not an earlier job of
# the wave, or if the wave holds no job besides the test job. Prints the job ids.
# Before: deploy both trees from one clean commit (cluster/deploy.sh and stage8/cluster/deploy.sh; the jobs compare their
# COMMIT files and refuse a label ending in -dirty), not before both runs of seed 1 have their DONE file and their kept
# checkpoints are checked (protocol section 2); count the home folder (du -s ~; keep 30 GB free; Stage 14 writes about
# 1 GB besides the CI folders of the new runs).
# Usage on the cluster, from ~/wdb/repo: WAVE=K bash cluster/submit14.sh
# In a shared queue: PLAN=cluster/submit14.sh PREFIX=wdb14 WAVE=<wave> bash cluster/submit_wait.sh, a normal start for
# every wave, so that the wave's own test job runs first and the others are submitted after it ended COMPLETED 0:0. Only
# to restart a submitter lost within a wave: the same with SUBMIT_RESUME=1 SUBMIT_SINCE=<a time after the end of the
# previous wave and before the submission of this wave's test job> (see cluster/submit_wait.sh); a resume never runs a
# test job, and the jobs of the wave run only if the marker of their commit and wave exists.
# PLAN_PYTHON overrides the interpreter that reads the registry (default ~/wdb/venv/bin/python; standard library only).
# Status of every wave: python3 scripts/stage14_gates.py status. Tables afterwards, on a local machine from the copied records
# (standard library only): python3 scripts/summarise_stage14.py [--out results/stage14/tables.md]
set -euo pipefail
cd ~/wdb/repo
mkdir -p logs
WAVE=${WAVE:?set WAVE to one of R K W3 W3-dev XW S end}
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb14-'; then
  echo "a job named wdb14-* is already queued; nothing submitted" >&2
  exit 1
fi
PY=${PLAN_PYTHON:-$HOME/wdb/venv/bin/python}
if [ ! -x "$PY" ]; then
  echo "no Python interpreter at $PY (set PLAN_PYTHON); nothing submitted" >&2
  exit 2
fi
if ! plan=$("$PY" scripts/stage14_conditions.py plan --wave "$WAVE" --root "$HOME/wdb"); then
  echo "the registry gave no plan for wave $WAVE (see above: an earlier wave is incomplete, or a job is too long);" \
    "nothing submitted" >&2
  exit 2
fi
if [ "$(printf '%s\n' "$plan" | grep -c .)" -lt 2 ]; then
  echo "wave $WAVE holds no job besides the test job; nothing submitted"
  exit 0
fi
seen=""
while IFS='|' read -r name script hours after args; do
  [ -n "$name" ] || continue
  if [ -n "$after" ] && ! printf '%s\n' "$seen" | grep -qx -- "$after"; then
    echo "planned job $name waits for $after, which is not an earlier planned job; nothing submitted" >&2
    exit 2
  fi
  seen="$seen
$name"
done <<< "$plan"
t=""
ids=""
while IFS='|' read -r name script hours after args; do
  [ -n "$name" ] || continue
  if [ -z "$t" ]; then
    if [ "$name" != "wdb14-tests-all" ]; then
      echo "the first planned job is $name, not wdb14-tests-all; nothing submitted" >&2
      exit 2
    fi
    t=$(sbatch --parsable --job-name="$name" "$script" $args)
    echo "tests $name $t (about $hours h)"
    continue
  fi
  dep="afterok:$t"
  if [ -n "$after" ]; then
    dep="$dep:$(printf '%s\n' "$ids" | awk -v n="$after" '$1 == n { print $2 }')"
  fi
  j=$(sbatch --parsable --dependency="$dep" --job-name="$name" "$script" $args)
  ids="$ids
$name $j"
  echo "$name $j (about $hours h${after:+, after $after})"
done <<< "$plan"
