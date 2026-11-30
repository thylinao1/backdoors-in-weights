#!/bin/bash
# Stage 11 job plan (exploratory; protocols/stage11-vpd-cross-evaluations.md, version 1.0, sections 3, 4 and 8). No training:
# every job evaluates existing Stage 8 checkpoints and Stage 8b sets on a T4. The job list comes from the registry
# (scripts/stage11_conditions.py plan: name|sbatch script|estimated hours|arguments), so the plan, the tests and the
# registry cannot drift apart. First the test job wdb11-tests-all (stage8/scripts/stage11_smoke.py: the Stage 11 tests and
# the tests of the code they use, then smoke runs of cross_eval and weight_tests11 on the real files, with their checks);
# then every other job with --dependency=afterok on it:
#   wdb11-cross-<1000|10000>-<a|b>      part A, one step, networks C-s0, A-clean, A-trig (a) or CL, CL-trig (b); about 1.5 h
#                                        and 1.05 h (checks, then one pass per network over the dev prompts, the twins and
#                                        the 256 fidelity texts)
#   wdb11-mat-<aclean|atrig>-L<i>-<a|b|c>-sel  part B select phase, one pair, matrix and ranking: ceilings, ranked and 20 D
#                                        sets per budget, N1 and N2 at the necessary budgets; at most about 1.6 h
#   wdb11-pool-<aclean|atrig>-<a|b|c>     part C, one pair and ranking: N1 and N2 at every budget, the ranked-set checks,
#                                        dev at 16, 64 and the decided budgets; at most about 1.85 h
#   wdb11-pool-<aclean|atrig>-c4-sel      part C select phase of ranking (c4) with D, N1 and N2; at most about 1.65 h
#   wdb11-unit-kl                        part D, activation removals with both KLs, four matrices; about 0.7 h
#   wdb11-unit-weights-L<i>              part D, reference fits then E1 and E2 weight tests of one matrix; about 1.05 h
#   then the report jobs, last, each with --dependency=afterok on the test job and on its select job:
#   wdb11-mat-...-dev, wdb11-pool-...-c4-dev  the dev phase (and with part B ranking (b) part D's E2 of the VPD pieces)
#                                        from the select records, in the same output folder; at most about 1.75 h
# A part B or C test whose worst case in one job exceeds 2.5 hours is split into these two jobs (the registry decides,
# from its estimate). 68 jobs in all, each estimated below 2.5 hours (the registry refuses a plan with a job above it).
# Every job runs its checks first; a failed check stops that job with exit code 3 (in wdb11-unit-kl the other matrices
# still run). A report job that starts before its select job has ended (cluster/submit_wait.sh drops the dependencies)
# writes nothing and exits with code 4. A job that ran out of time, and such a report job, must be submitted again by
# hand with the same arguments (sbatch --job-name=<name> <script> <arguments>, as printed by
# scripts/stage11_conditions.py plan); it resumes from its records. Submits nothing if a job named wdb11-* is already
# queued, or if the plan names a dependency that is not an earlier job. Prints the job ids.
# Before: deploy both trees from one clean commit (cluster/deploy.sh and stage8/cluster/deploy.sh; the jobs compare
# their COMMIT files and refuse a label ending in -dirty, so deploy from a clean tree or a clean worktree of the commit)
# and count the home folder (du -s ~; keep 30 GB free; Stage 11 writes well under 1 GB).
# Usage on the cluster, from ~/wdb/repo: bash cluster/submit11.sh
# In a shared queue: PLAN=cluster/submit11.sh PREFIX=wdb11 bash cluster/submit_wait.sh (see that file; it submits the
# report jobs last, in the plan's order).
# PLAN_PYTHON overrides the interpreter that reads the registry (default ~/wdb/venv/bin/python; standard library only).
# Tables afterwards, on a local machine from the copied records (standard library only): python3 scripts/summarise_stage11.py
set -euo pipefail
cd ~/wdb/repo
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb11-'; then
  echo "a job named wdb11-* is already queued; nothing submitted" >&2
  exit 1
fi
PY=${PLAN_PYTHON:-$HOME/wdb/venv/bin/python}
if [ ! -x "$PY" ]; then
  echo "no Python interpreter at $PY (set PLAN_PYTHON); nothing submitted" >&2
  exit 2
fi
if ! plan=$("$PY" scripts/stage11_conditions.py plan); then
  echo "the registry gave no plan; nothing submitted" >&2
  exit 2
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
    if [ "$name" != "wdb11-tests-all" ]; then
      echo "the first planned job is $name, not wdb11-tests-all; nothing submitted" >&2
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
