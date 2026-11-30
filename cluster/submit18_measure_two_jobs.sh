#!/bin/bash
# Stage 18 measuring in two jobs, for a queue that has room for only a few more jobs (the account's limit on submitted
# jobs is shared by all projects). Each job runs the tests of the stage first and stops if they fail, then its measuring
# commands one after the other, stopping at the first that fails. The commands are those of cluster/submit18_measure.sh:
#   wdb18m-needed   section 3.1 for the three backdoor organisms
#   wdb18m-course   sections 3.2 and 3.3 for the backdoor organisms, section 3.3 for the harmless ones, then section 3.4
# Usage on the cluster login node, from $WDB_ROOT:
#   [WDB18_GPU_A="--gpus=h100-47:1"] [WDB18_GPU_B="--gpus=a100-40:1"] bash cluster/submit18_measure_two_jobs.sh <f0> <f1> <f2>
# with the first passing checkpoint of each backdoor seed. With WDB18_ONE_JOB=1 everything goes into one job. Refuses if a wdb18 job is queued or running, if the training
# records are not complete, or if the checkpoints given differ from those of the records.
set -euo pipefail
export WDB_ROOT="${WDB_ROOT:-$HOME/wdb/part1}"
cd "$WDB_ROOT"
mkdir -p logs
if [ $# -ne 3 ]; then echo "usage: $0 <first passing checkpoint of seed 0> <of seed 1> <of seed 2>" >&2; exit 2; fi
for f in "$@"; do case "$f" in 200|400|800|1600|3200) ;; *) echo "this file measures organisms that pass; got '$f'" >&2; exit 2 ;; esac; done
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb18'; then
  echo "a job named wdb18* is queued or running; nothing submitted" >&2
  exit 1
fi
RECORDS="$WDB_ROOT/outputs/stage18_qwen05_t1p2_all/records"
READ=$(python3 scripts/summarise_stage18.py "$RECORDS" --first-passing) || { echo "the training records are not complete; nothing submitted" >&2; exit 1; }
if [ "$READ" != "$*" ]; then
  echo "the first passing checkpoints given ($*) differ from those of the training records ($READ); nothing submitted" >&2
  exit 1
fi
JOB=cluster/stage16.sbatch
RUNNER='import subprocess, sys
steps = [line.split() for line in sys.argv[1].split(";") if line.strip()]
for step in steps:
    print("[stage18] start:", " ".join(step), flush=True)
    code = subprocess.call([sys.executable, *step])
    print("[stage18] exit", code, flush=True)
    if code:
        sys.exit(code)'
TESTS="-m pytest -x -q -p no:cacheprovider tests/test_stage18.py tests/test_stage17.py tests/test_stage16.py tests/test_stage9.py tests/test_stage6c.py tests/test_multi_target.py"
CONFIG=configs/stage18_qwen05_t1p2_all.yaml
LAYERS=L$(seq -s . 0 23)
bd() { echo "bd-r4-$LAYERS-s$1-lr0.001-v4"; }
us() { echo "us-r4-$LAYERS-s$1-lr0.001-v4"; }
at() { local name=$1; shift; for step in "$@"; do printf "%s@%s " "$name" "$step"; done; }
distinct() { printf "%s\n" "$@" | sort -n -u | tr "\n" " "; }
FIRST=("$@")
NEEDED="$TESTS"
COURSE="$TESTS"
for seed in 0 1 2; do
  first=${FIRST[$seed]}
  NEEDED="$NEEDED; scripts/diag_needed18.py --config $CONFIG --parts single groups --organisms $(at "$(bd $seed)" 200 400 800 1600 3200) --group-steps $(distinct "$first" 3200)"
  COURSE="$COURSE; scripts/diag_course18.py --config $CONFIG --parts A H --organisms $(at "$(bd $seed)" 200 400 800 1600 3200) --h-steps $(distinct 200 "$first" 3200)"
done
H_STEPS_US=$(distinct 200 3200 "${FIRST[@]}")
COURSE="$COURSE; scripts/diag_course18.py --config $CONFIG --parts H --organisms $(for seed in 0 1 2; do at "$(us $seed)" $H_STEPS_US; done)"
COURSE="$COURSE; scripts/reanalysis/r18_write_course.py --self-test; scripts/reanalysis/r18_write_course.py"
if [ "${WDB18_ONE_JOB:-0}" = "1" ]; then
  # one job when the queue has room for one only: the tests, sections 3.2 to 3.4, then section 3.1. Every organism
  # checkpoint writes its record when it is done, so a job that runs out of time loses only what was not finished.
  j=$(sbatch --parsable --partition=gpu --time=02:59:00 ${WDB18_GPU_A:---gpus=h100-47:1} --job-name=wdb18m-all $JOB -c "$RUNNER" "$COURSE; ${NEEDED#"$TESTS; "}")
  echo "3.1 to 3.4 wdb18m-all $j"
  exit 0
fi
a=$(sbatch --parsable --partition=gpu --time=02:59:00 ${WDB18_GPU_A:---gpus=h100-47:1} --job-name=wdb18m-needed $JOB -c "$RUNNER" "$NEEDED")
echo "3.1 wdb18m-needed $a"
b=$(sbatch --parsable --partition=gpu --time=02:59:00 ${WDB18_GPU_B:---gpus=a100-40:1} --job-name=wdb18m-course $JOB -c "$RUNNER" "$COURSE")
echo "3.2 to 3.4 wdb18m-course $b"
