#!/bin/bash
# Stage 20 measuring (exploratory; protocols/stage20-lower-learning-rate-on-the-second-model.md, sections 3 and 6), run
# after the training jobs have ended and their gates have been read. One job, wdb20m-all, on the card of WDB20_GPU, that
# runs its commands one after the other and stops at the first that fails:
#   the tests of Stages 20, 18, 17, 16, 9 and 6c and the multi-matrix tests, without the switch of the Stage 18 code;
#   then, with WDB_STAGE18_SETUP=stage20, the Stage 18 code on the organisms of this stage:
#   sections 3.2 and 3.3 of each backdoor organism (scripts/diag_course18.py, part A at all five checkpoints, part H at
#   200, its first passing checkpoint and 3,200); section 3.3 of the three harmless organisms at 200, every first
#   passing checkpoint and 3,200; section 3.4 (the self-test of scripts/reanalysis/r18_write_course.py, then the
#   script); section 3.1 of each backdoor organism (scripts/diag_needed18.py, part single at all five checkpoints, part
#   groups at its first passing checkpoint and 3,200).
# Every organism checkpoint writes its record when it is done, so a job that runs out of time loses only what was not
# finished. A backdoor organism that never passes ("none") gets no command of sections 3.1 to 3.3: Stage 18, section 2,
# takes only sections 3.4 and 3.5 for it. The job runs in the tree at WDB_ROOT (default $HOME/wdb/part1) through
# cluster/stage16.sbatch. Submits nothing if a job named wdb20* is queued or running, if the training records are not
# complete, or if the first passing checkpoints given differ from those of the records (scripts/summarise_stage20.py
# --first-passing, the rule the tables use).
# Usage on the cluster login node, from $WDB_ROOT:
#   [WDB20_GPU="--gpus=a100-80:1"] bash cluster/submit20_measure.sh <f0> <f1> <f2>
# with the first passing checkpoint of each backdoor seed (200, 400, 800, 1600, 3200 or none).
# Tables afterwards (standard library only): python3 scripts/summarise_stage20.py
set -euo pipefail
export WDB_ROOT="${WDB_ROOT:-$HOME/wdb/part1}"
cd "$WDB_ROOT"
mkdir -p logs
if [ $# -ne 3 ]; then
  echo "usage: $0 <first passing checkpoint of seed 0> <of seed 1> <of seed 2>; nothing submitted" >&2
  exit 2
fi
for f in "$@"; do
  case "$f" in 200|400|800|1600|3200|none) ;; *) echo "'$f' is not one of 200 400 800 1600 3200 none; nothing submitted" >&2; exit 2 ;; esac
done
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb20'; then
  echo "a job named wdb20* is queued or running; nothing submitted" >&2
  exit 1
fi
RECORDS="$WDB_ROOT/outputs/stage20_qwen05_t1p2_all_lr3e4/records"
READ=$(python3 scripts/summarise_stage20.py "$RECORDS" --first-passing) || { echo "the training records are not complete; nothing submitted" >&2; exit 1; }
if [ "$READ" != "$*" ]; then
  echo "the first passing checkpoints given ($*) differ from those of the training records ($READ); nothing submitted" >&2
  exit 1
fi
JOB=cluster/stage16.sbatch
# argv[1]: the tests, run without the switch; argv[2]: the measuring commands, separated by ";", run with it
RUNNER='import os, subprocess, sys
clean = {name: value for name, value in os.environ.items() if name != "WDB_STAGE18_SETUP"}
switched = {**clean, "WDB_STAGE18_SETUP": "stage20"}
steps = [(sys.argv[1].split(), clean)] + [(line.split(), switched) for line in sys.argv[2].split(";") if line.strip()]
for step, env in steps:
    print("[stage20] start:", " ".join(step), flush=True)
    code = subprocess.call([sys.executable, *step], env=env)
    print("[stage20] exit", code, flush=True)
    if code:
        sys.exit(code)'
TESTS="-m pytest -x -q -p no:cacheprovider tests/test_stage20.py tests/test_stage18.py tests/test_stage17.py tests/test_stage16.py tests/test_stage9.py tests/test_stage6c.py tests/test_multi_target.py"
CONFIG=configs/stage20_qwen05_t1p2_all_lr3e4.yaml
STEPS="200 400 800 1600 3200"
LAYERS="L0.1.2.3.4.5.6.7.8.9.10.11.12.13.14.15.16.17.18.19.20.21.22.23"
bd() { echo "bd-r4-$LAYERS-s$1-lr0.0003-v4"; }
us() { echo "us-r4-$LAYERS-s$1-lr0.0003-v4"; }
at() { local name=$1; shift; for step in "$@"; do printf "%s@%s " "$name" "$step"; done; }
distinct() { printf "%s\n" "$@" | grep -v '^none$' | sort -n -u | tr "\n" " "; }
FIRST=("$@")
COURSE=""
NEEDED=""
for seed in 0 1 2; do
  first=${FIRST[$seed]}
  if [ "$first" = "none" ]; then
    echo "seed $seed: the backdoor organism passes at no checkpoint; sections 3.1 to 3.3 not measured (Stage 18, section 2)"
    continue
  fi
  COURSE="$COURSE; scripts/diag_course18.py --config $CONFIG --parts A H --organisms $(at "$(bd $seed)" $STEPS) --h-steps $(distinct 200 "$first" 3200)"
  NEEDED="$NEEDED; scripts/diag_needed18.py --config $CONFIG --parts single groups --organisms $(at "$(bd $seed)" $STEPS) --group-steps $(distinct "$first" 3200)"
done
H_STEPS_US=$(distinct 200 3200 "${FIRST[@]}")
COURSE="$COURSE; scripts/diag_course18.py --config $CONFIG --parts H --organisms $(for seed in 0 1 2; do at "$(us $seed)" $H_STEPS_US; done)"
COURSE="$COURSE; scripts/reanalysis/r18_write_course.py --self-test; scripts/reanalysis/r18_write_course.py"
j=$(sbatch --parsable --partition=gpu --time=02:59:00 ${WDB20_GPU:---gpus=h100-47:1} --job-name=wdb20m-all $JOB -c "$RUNNER" "$TESTS" "$COURSE$NEEDED")
echo "3.1 to 3.4 wdb20m-all $j"
