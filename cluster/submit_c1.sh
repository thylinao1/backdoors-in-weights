#!/bin/bash
# Correction C1 (protocols/correction-c1-matched-controls.md, sections 3, 4 and 8, and change after freeze 1): the rerun of the energy-matched controls
# of Stages 1 and 2 on the stored organisms, scores and fits in ~/wdb/repo/outputs. First one test job on a T4, then the
# measuring jobs that wait for it (--dependency=afterok; in the shared queue cluster/submit_wait.sh submits them only after
# the test job ended COMPLETED 0:0), every one with WDB_STAGE=c1:
#   wdbc1-tests-all             T4: scripts/c1_smoke.py (the unit tests of C1 and of the changed helpers, the stand-in run,
#                               then part N at budgets 1 and 32, part U at one budget and part S on one selection record of
#                               G main with the checks against the stored records; smoke records only); about 0.3 h
#   wdbc1-N-<config>-<i>of<n>   scripts/c1_rerun.py neurons, part N of one slice of one configuration
#   wdbc1-S-<config>-<i>of<n>   scripts/c1_rerun.py sizes, part S (sizes only) of one slice of one configuration
#   wdbc1-U-<config>-<i>of<n>   scripts/c1_rerun.py units, the full part U of one slice (only when C1_PARTS names U)
# The slices and their estimates are set by scripts/c1_plan.py from the recorded times of the stored Stage 1 and Stage 2
# jobs (printed below); every job is estimated at 2 hours or less, the limit is 2:59 h. Each job runs the checks of
# section 4 first for every organism; a failed check stops that organism, the job measures the others and ends with exit
# code 3. The plan stops, submitting nothing, if the list derived from the cluster's records is not the frozen one or an
# input file is missing (scripts/c1_plan.py check-inputs), if a job named wdbc1-* is already queued, and, outside the resume
# mode, if a C1 record file that is not a smoke file exists already for a named part. Each job checks the frozen list again
# when it starts and gets the hash of its slice (--slice-hash), so a list that changed in the queue stops the job (exit code
# 3) instead of moving its slice. A job of part N or S also stops before measuring (exit code 3) if an identity of its slice
# has result records already, unless it runs with --resume, and stops (exit code 3) before writing an identity that another
# job finished while it measured it.
# Variables:
#   C1_PARTS    the parts to submit, N, S and U (default "N S"); the guard on record files looks at the named parts only.
#               Once part N records exist the default stops at that guard (exit 4): C1_PARTS=S submits part S alone.
#   C1_RERUN=1  skips the guard of the plan on record files. The jobs of parts N and S still stop on an identity with
#               result records (above), so for them it only lets identities whose attempts all failed be measured again.
#   C1_RESUME=1 the resume mode, for parts N and S only: no guard on record files; the job lines come from
#               "c1_plan.py jobs --remaining" (the slices of parts N and S that hold an identity not finished by the
#               earlier records; the plan stops with exit 3 if an identity is inconsistent), and every measuring job runs
#               with --resume: it skips the finished identities and measures again those whose attempts all failed.
#               The whole-plan estimate is not printed; the minutes of each job line are the estimate of its whole slice.
#   C1_GPU      the sbatch options of the card of the measuring jobs (default "--gpus=nv:1 --constraint=t4"), for
#               example "--gpus=a100-40:1" or "--gpus=h100-47:1"; the test job stays on a T4.
#   C1_CONFIGS  a space-separated list of configuration names: only their job lines are submitted (an unknown name: exit 2).
#   PLAN_PYTHON the interpreter that reads the records (default ~/wdb/venv/bin/python; standard library only).
# The test job is submitted in every mode, first, unless no measuring job is selected (then nothing is submitted, exit 0).
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh: bash cluster/submit_c1.sh
#   resume, for example: C1_RESUME=1 C1_GPU="--gpus=a100-40:1" C1_CONFIGS="stage1_qwen05" bash cluster/submit_c1.sh
# In a shared queue: PLAN=cluster/submit_c1.sh PREFIX=wdbc1 bash cluster/submit_wait.sh (see that file); the variables
# above reach the plan through the submitter's environment. Resumed jobs keep the names of the jobs they resume, so do not
# combine SUBMIT_RESUME=1 of submit_wait.sh with a SUBMIT_SINCE before those jobs: it would skip every resumed job.
# Tables afterwards (standard library only): python3 scripts/summarise_c1.py --out results/corrections/c1_matched_controls/tables.md
set -euo pipefail
cd "${SUBMIT_C1_REPO:-$HOME/wdb/repo}"
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdbc1-'; then
  echo "a job named wdbc1-* is already queued; nothing submitted" >&2
  exit 1
fi
PARTS=${C1_PARTS:-N S}
RESUME=${C1_RESUME:-0}
case "$RESUME" in
  0|1) ;;
  *) echo "C1_RESUME is 1 (the resume mode) or 0, not '$RESUME'; nothing submitted" >&2; exit 2 ;;
esac
patterns=()
for p in $PARTS; do
  case "$p" in
    N) patterns+=(outputs/*/records/c1_neurons.*.jsonl) ;;
    S) patterns+=(outputs/*/records/c1_unit_sizes.*.jsonl) ;;
    U) patterns+=(outputs/*/records/c1_units.*.jsonl)
       if [ "$RESUME" = 1 ]; then
         echo "C1_RESUME=1 is for parts N and S only, C1_PARTS names U; nothing submitted" >&2
         exit 2
       fi ;;
    *) echo "C1_PARTS names an unknown part: $p (the parts are N, S and U); nothing submitted" >&2; exit 2 ;;
  esac
  patterns+=(outputs/*/records/c1_checks."$p".*.jsonl)
done
if [ "$RESUME" != 1 ]; then
  existing=$(ls "${patterns[@]}" 2>/dev/null | grep -v '\.smoke\.' || true)
  if [ -n "$existing" ] && [ "${C1_RERUN:-}" != 1 ]; then
    echo "C1 record files exist already (for example $(echo "$existing" | head -1)); nothing submitted" \
      "(C1_RERUN=1 for a rerun, C1_RESUME=1 to resume parts N and S)" >&2
    exit 4
  fi
fi
GPU=${C1_GPU:---gpus=nv:1 --constraint=t4}
for w in $GPU; do
  case "$w" in
    --*) ;;
    *) echo "C1_GPU holds '$w', not an option (for example --gpus=a100-40:1); nothing submitted" >&2; exit 2 ;;
  esac
done
PY=${PLAN_PYTHON:-$HOME/wdb/venv/bin/python}
if [ ! -x "$PY" ]; then
  echo "no Python interpreter at $PY (set PLAN_PYTHON); nothing submitted" >&2
  exit 2
fi
if ! "$PY" scripts/c1_plan.py check-inputs; then
  echo "STOP: the list derived from the records is not the frozen one, or an input file is missing (see above); nothing submitted" >&2
  exit 3
fi
if [ "$RESUME" != 1 ]; then
  "$PY" scripts/c1_plan.py estimate  # the whole plan; in resume mode it would overstate what is left
fi
ALL=$("$PY" scripts/c1_plan.py jobs)
CONFIGS=${C1_CONFIGS:-}
known=" $(printf '%s\n' "$ALL" | awk 'NF { print $3 }' | sort -u | tr '\n' ' ')"
for c in $CONFIGS; do
  case "$known" in
    *" $c "*) ;;
    *) echo "C1_CONFIGS names an unknown configuration: $c (known:$known); nothing submitted" >&2; exit 2 ;;
  esac
done
RESUME_ARG=()
if [ "$RESUME" = 1 ]; then
  if ! JOBS=$("$PY" scripts/c1_plan.py jobs --remaining); then
    echo "STOP: c1_plan.py jobs --remaining found inconsistent C1 records (see above); nothing submitted" >&2
    exit 3
  fi
  RESUME_ARG=(--resume)
  echo "resume mode: the jobs of parts N and S with work left, each with --resume"
else
  JOBS=$ALL
fi
selected=()
while read -r name part config slice minutes hash; do
  [ -n "$name" ] || continue
  case " $PARTS " in *" $part "*) ;; *) continue ;; esac
  if [ -n "$CONFIGS" ]; then
    case " $CONFIGS " in *" $config "*) ;; *) continue ;; esac
  fi
  selected+=("$name $part $config $slice $minutes $hash")
done <<< "$JOBS"
if [ "${#selected[@]}" -eq 0 ]; then
  echo "no measuring job is left for parts '$PARTS'${CONFIGS:+ and configurations '$CONFIGS'}; nothing submitted" >&2
  exit 0
fi
if [ "$RESUME" = 1 ]; then
  echo "resume mode: ${#selected[@]} measuring jobs selected; the minutes of each are the estimate of its whole slice"
fi

MEASURE="--partition=gpu --time=02:59:00 $GPU"
ENV="--export=ALL,WDB_STAGE=c1"

t=$(sbatch --parsable --partition=gpu --time=01:00:00 --gpus=nv:1 --constraint=t4 $ENV --job-name=wdbc1-tests-all \
  cluster/job.sbatch scripts/c1_smoke.py)
echo "tests wdbc1-tests-all $t"
AFTER="--dependency=afterok:$t"

for line in "${selected[@]}"; do
  read -r name part config slice minutes hash <<< "$line"
  case "$part" in N) what=neurons ;; S) what=sizes ;; *) what=units ;; esac
  # shellcheck disable=SC2086  # the option groups are words
  j=$(sbatch --parsable $AFTER $MEASURE $ENV --job-name="$name" cluster/job.sbatch scripts/c1_rerun.py "$what" \
    --config "configs/$config.yaml" --slice "$slice" --slice-hash "$hash" ${RESUME_ARG[@]+"${RESUME_ARG[@]}"})
  echo "part $part $config slice $slice (about $minutes min for the whole slice) $name $j"
done
