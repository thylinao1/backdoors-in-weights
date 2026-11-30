#!/bin/bash
# Shared-queue submitter (Stage 9 as cluster/submit9_wait.sh; generalised for Stage 10 on 27 November 2026): submit the
# jobs of a plan script one at a time, each when the account's queue has a free place, while the shared queue is near
# its limit of 32 jobs (Decision of 27 November 2026: the stages share the queue). The job
# lines are not written here: they are taken from the plan script itself, run once against a stand-in sbatch that records
# its arguments, so both submit exactly the same jobs. Order: the plan's first job (it must be named <PREFIX>-tests-all)
# first; the other jobs only after it has ended COMPLETED with exit 0:0, without the afterok dependency; jobs whose name
# matches LAST_PATTERN (an extended regular expression, default none) after all others, otherwise in the plan's order.
# Required: PLAN (for example cluster/submit10_train.sh) and PREFIX (for example wdb10; the plan's job names start with
# "<PREFIX>-"). Runs on the login node, detached:
#   cd ~/wdb/repo && PLAN=cluster/submit10_train.sh PREFIX=wdb10 nohup setsid bash cluster/submit_wait.sh \
#     > logs/submit_wait_wdb10.out 2>&1 < /dev/null &
# Log: logs/submit_wait_<PREFIX>.log (one line per event, with a heartbeat every hour). Stops with an exit code and a STOP
# line if: a <PREFIX>-* job is already queued at the start (1); the plan fails or is malformed (2); squeue is unreadable
# for an hour (4); the test job does not end COMPLETED 0:0 (5); its state cannot be read for an hour (6); no place frees
# for 72 hours (7); an sbatch fails (8).
# Resume after the submitter was lost (for example a login node going down): SUBMIT_RESUME=1 with SUBMIT_SINCE set to a
# time before the first submission (sacct -S format). Then the start guard is skipped, the test job is not submitted
# again but must be found in sacct as COMPLETED 0:0, and every other job is submitted only if no job of its name is found
# in squeue or in sacct since SUBMIT_SINCE (in any state). The same check runs in a normal start (from its own start
# time), so a second submitter cannot submit a job twice except in a race of a few seconds.
# Overrides for tests: SUBMIT_POLL (seconds between queue reads, default 300), SUBMIT_LIMIT (default 32), SUBMIT_REPO
# (default ~/wdb/repo).
set -uo pipefail
REPO=${SUBMIT_REPO:-$HOME/wdb/repo}
PLAN_SCRIPT=${PLAN:?set PLAN to the plan script}
PREFIX=${PREFIX:?set PREFIX to the job-name prefix}
LAST_PATTERN=${LAST_PATTERN:-}
POLL=${SUBMIT_POLL:-300}
LIMIT=${SUBMIT_LIMIT:-32}
RESUME=${SUBMIT_RESUME:-0}
SINCE=${SUBMIT_SINCE:-$(date '+%Y-%m-%dT%H:%M:%S')}
cd "$REPO" || exit 2
mkdir -p logs
LOG=logs/submit_wait_${PREFIX}.log
say() { echo "$(date '+%Y-%m-%d %H:%M:%S %z') $*" | tee -a "$LOG"; }
stop() { say "STOP: $2"; exit "$1"; }

if [ "$RESUME" = 1 ]; then
  [ -n "${SUBMIT_SINCE:-}" ] || stop 2 "SUBMIT_RESUME=1 needs SUBMIT_SINCE"
elif squeue -h -u "$USER" -o '%j' | grep -q "^${PREFIX}-"; then
  stop 1 "a job named ${PREFIX}-* is already queued; nothing submitted"
fi

# 1. The plan: the sbatch lines of the plan script, recorded by a stand-in sbatch (and an empty stand-in squeue).
PLAN=$(mktemp -d "$REPO/logs/submit_plan_${PREFIX}.XXXXXX")
mkdir -p "$PLAN/bin" "$PLAN/calls"
printf '%s\n' '#!/bin/bash' 'n=$(ls "$CALLS" | wc -l | tr -d " "); n=$((n + 1))' \
  'printf "%s\n" "$@" > "$CALLS/$(printf %03d $n)"; echo $((900000 + n))' > "$PLAN/bin/sbatch"
printf '%s\n' '#!/bin/bash' 'exit 0' > "$PLAN/bin/squeue"
chmod +x "$PLAN/bin/sbatch" "$PLAN/bin/squeue"
if ! CALLS="$PLAN/calls" PATH="$PLAN/bin:$PATH" bash "$PLAN_SCRIPT" > "$PLAN/plan.out" 2>&1; then
  stop 2 "$PLAN_SCRIPT failed against the stand-in sbatch: $(tail -1 "$PLAN/plan.out")"
fi
mapfile -t FILES < <(ls "$PLAN/calls" | sort)
[ "${#FILES[@]}" -ge 2 ] || stop 2 "the plan holds ${#FILES[@]} jobs"
say "start plan $PLAN_SCRIPT prefix $PREFIX host $(hostname) commit $(cat COMMIT 2>/dev/null) poll ${POLL}s limit $LIMIT resume $RESUME since $SINCE; plan of ${#FILES[@]} jobs in $PLAN"

name_of() { grep -m1 '^--job-name=' "$PLAN/calls/$1" | cut -d= -f2; }
TEST=${FILES[0]}
[ "$(name_of "$TEST")" = "${PREFIX}-tests-all" ] || stop 2 "the first planned job is $(name_of "$TEST"), not the test job"
SHORT=() LONG=()
for f in "${FILES[@]:1}"; do
  name=$(name_of "$f")
  case "$name" in "${PREFIX}-"*) ;; *) stop 2 "planned job $name does not start with ${PREFIX}-" ;; esac
  if [ -n "$LAST_PATTERN" ] && printf '%s\n' "$name" | grep -Eq "$LAST_PATTERN"; then LONG+=("$f"); else SHORT+=("$f"); fi
done

started=$(date +%s)
sq_fail_since=0
last_beat=$started
queued_count() {  # prints the number of the account's jobs, or fails
  local out
  out=$(squeue -u "$USER" -h -r -o '%i' 2>/dev/null) || return 1
  printf '%s\n' "$out" | grep -c . || true
}
wait_for_place() {  # returns when the queue holds fewer than LIMIT jobs
  while :; do
    local n now
    now=$(date +%s)
    if n=$(queued_count); then
      sq_fail_since=0
      [ "$n" -lt "$LIMIT" ] && return 0
    else
      [ "$sq_fail_since" -eq 0 ] && sq_fail_since=$now
      [ $((now - sq_fail_since)) -ge 3600 ] && stop 4 "squeue unreadable for an hour"
    fi
    [ $((now - started)) -ge 259200 ] && stop 7 "no place in the queue for 72 hours"
    if [ $((now - last_beat)) -ge 3600 ]; then say "waiting for a place: queue ${n:-unreadable} of $LIMIT"; last_beat=$now; fi
    sleep "$POLL"
  done
}
FOUND=""
find_job() {  # sets FOUND to 'id|state|exit' of the last job named $1 in squeue or in sacct since SINCE; fails if unreadable
  local name=$1 q a
  FOUND=""
  q=$(squeue -h -u "$USER" -n "$name" -o '%i|%T|' 2>/dev/null) || return 1
  if [ -n "$q" ]; then FOUND=$(printf '%s\n' "$q" | tail -1); return 0; fi
  a=$(sacct -u "$USER" -S "$SINCE" -X -n -P --name="$name" -o JobID,State,ExitCode 2>/dev/null) || return 1
  [ -n "$a" ] && FOUND=$(printf '%s\n' "$a" | tail -1)
  return 0
}
JOBID=""
submit() {  # submits one planned job without any --dependency option unless a job of its name exists; sets JOBID
  local file=$1 args name fail0=0
  name=$(name_of "$file")
  mapfile -t args < <(grep -v -e '^--dependency=' -e '^--parsable$' "$PLAN/calls/$file")
  wait_for_place
  until find_job "$name"; do
    [ "$fail0" -eq 0 ] && fail0=$(date +%s)
    [ $(( $(date +%s) - fail0 )) -ge 3600 ] && stop 4 "squeue or sacct unreadable for an hour before submitting $name"
    sleep "$POLL"
  done
  if [ -n "$FOUND" ]; then JOBID=${FOUND%%|*}; say "SKIP $name: already submitted as $FOUND"; return 0; fi
  if ! JOBID=$(sbatch --parsable "${args[@]}"); then stop 8 "sbatch failed for $name"; fi
  say "SUBMITTED $name job $JOBID"
}

# 2. The test job, then wait for its end (on a resume: it must already have ended COMPLETED 0:0).
if [ "$RESUME" = 1 ]; then
  find_job "${PREFIX}-tests-all" || stop 6 "squeue or sacct unreadable on resume"
  case "$FOUND" in
    *"|COMPLETED|0:0") say "resume: test job ${FOUND%%|*} COMPLETED 0:0" ;;
    *) stop 5 "resume: no test job that ended COMPLETED 0:0 since $SINCE (found '${FOUND}')" ;;
  esac
fi
if [ "$RESUME" != 1 ]; then
submit "$TEST"
tid=$JOBID
fail_since=0
while :; do
  sleep "$POLL"
  if squeue -h -j "$tid" -o '%T' 2>/dev/null | grep -q .; then continue; fi
  if state=$(sacct -j "$tid" -X -n -P -o State,ExitCode 2>/dev/null) && [ -n "$state" ]; then
    case "$state" in
      "COMPLETED|0:0") say "test job $tid COMPLETED 0:0"; break ;;
      *) stop 5 "test job $tid ended as $state; see logs/${PREFIX}-tests-all-$tid.out; no other job submitted" ;;
    esac
  fi
  now=$(date +%s)
  [ "$fail_since" -eq 0 ] && fail_since=$now
  [ $((now - fail_since)) -ge 3600 ] && stop 6 "the state of test job $tid unreadable for an hour"
done
fi

# 3. The other jobs, one at a time: in the plan's order, those matching LAST_PATTERN last.
for f in "${SHORT[@]}" "${LONG[@]}"; do
  submit "$f"
  sleep 5
done
say "DONE: all ${#FILES[@]} jobs submitted"
