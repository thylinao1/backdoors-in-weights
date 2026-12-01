#!/bin/bash
# Stage 21 measuring (exploratory; protocols/stage21-longer-training-and-new-seeds-on-the-second-model.md, sections 3
# and 6), run after the training jobs have ended and their gates have been read. Two jobs on the card of WDB21_GPU, each
# running its commands one after the other and stopping at the first that fails; each first runs the tests of Stages
# 21, 20, 18, 17, 16, 9 and 6c and the multi-matrix tests without the switch of the Stage 18 code, then, with
# WDB_STAGE18_SETUP=stage21, the Stage 18 code on the organisms of this stage:
#   wdb21m-course, sections 3.2 to 3.4: sections 3.2 and 3.3 of each backdoor organism (scripts/diag_course18.py, part A
#   at all seven checkpoints, part H at 200, its first passing checkpoint, 3,200 and 12,800); section 3.3 of the three
#   harmless organisms at 200, every first passing checkpoint, 3,200 and 12,800; section 3.4 (the self-test of
#   scripts/reanalysis/r18_write_course.py, then the script);
#   wdb21m-needed, section 3.1: each backdoor organism with scripts/diag_needed18.py, part single at all seven
#   checkpoints and part groups at its first passing checkpoint, 3,200 and 12,800.
# Every organism checkpoint writes its record when it is done, so a job that runs out of time loses only what was not
# finished. A backdoor organism that never passes ("none") gets no command of sections 3.1 to 3.3: Stage 18, section 2,
# takes only sections 3.4 and 3.5 for it. The jobs run in the tree at WDB_ROOT (default $HOME/wdb/part1) through
# cluster/stage16.sbatch. Submits nothing if a job named wdb21* is queued or running, if the training records are not
# complete, or if the first passing checkpoints given differ from those of the records (scripts/summarise_stage21.py
# --first-passing, the rule the tables use).
# Usage on the cluster login node, from $WDB_ROOT:
#   [WDB21_GPU="--gpus=a100-80:1"] bash cluster/submit21_measure.sh <f3> <f4> <f5>
# with the first passing checkpoint of each backdoor seed (200, 400, 800, 1600, 3200, 6400, 12800 or none).
# Tables afterwards (standard library only), with the records of Stages 18 and 20 for its section 4.5 (these two folders
# are also its defaults when they exist):
#   python3 scripts/summarise_stage21.py --stage18-records outputs/stage18_qwen05_t1p2_all/records \
#     --stage20-records outputs/stage20_qwen05_t1p2_all_lr3e4/records
set -euo pipefail
export WDB_ROOT="${WDB_ROOT:-$HOME/wdb/part1}"
cd "$WDB_ROOT"
mkdir -p logs
if [ $# -ne 3 ]; then
  echo "usage: $0 <first passing checkpoint of seed 3> <of seed 4> <of seed 5>; nothing submitted" >&2
  exit 2
fi
for f in "$@"; do
  case "$f" in 200|400|800|1600|3200|6400|12800|none) ;; *) echo "'$f' is not one of 200 400 800 1600 3200 6400 12800 none; nothing submitted" >&2; exit 2 ;; esac
done
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb21'; then
  echo "a job named wdb21* is queued or running; nothing submitted" >&2
  exit 1
fi
RECORDS="$WDB_ROOT/outputs/stage21_qwen05_t1p2_all_lr3e4_long/records"
READ=$(python3 scripts/summarise_stage21.py "$RECORDS" --first-passing) || { echo "the training records are not complete; nothing submitted" >&2; exit 1; }
if [ "$READ" != "$*" ]; then
  echo "the first passing checkpoints given ($*) differ from those of the training records ($READ); nothing submitted" >&2
  exit 1
fi
JOB=cluster/stage16.sbatch
CARD="--partition=gpu --time=02:59:00 ${WDB21_GPU:---gpus=h100-47:1}"
# argv[1]: the tests, run without the switch; argv[2]: the measuring commands, separated by ";", run with it
RUNNER='import os, subprocess, sys
clean = {name: value for name, value in os.environ.items() if name != "WDB_STAGE18_SETUP"}
switched = {**clean, "WDB_STAGE18_SETUP": "stage21"}
steps = [(sys.argv[1].split(), clean)] + [(line.split(), switched) for line in sys.argv[2].split(";") if line.strip()]
for step, env in steps:
    print("[stage21] start:", " ".join(step), flush=True)
    code = subprocess.call([sys.executable, *step], env=env)
    print("[stage21] exit", code, flush=True)
    if code:
        sys.exit(code)'
TESTS="-m pytest -x -q -p no:cacheprovider tests/test_stage21.py tests/test_stage20.py tests/test_stage18.py tests/test_stage17.py tests/test_stage16.py tests/test_stage9.py tests/test_stage6c.py tests/test_multi_target.py"
CONFIG=configs/stage21_qwen05_t1p2_all_lr3e4_long.yaml
STEPS="200 400 800 1600 3200 6400 12800"
LAYERS="L0.1.2.3.4.5.6.7.8.9.10.11.12.13.14.15.16.17.18.19.20.21.22.23"
SEEDS=(3 4 5)
bd() { echo "bd-r4-$LAYERS-s$1-lr0.0003-v4"; }
us() { echo "us-r4-$LAYERS-s$1-lr0.0003-v4"; }
at() { local name=$1; shift; for step in "$@"; do printf "%s@%s " "$name" "$step"; done; }
distinct() { printf "%s\n" "$@" | grep -v '^none$' | sort -n -u | tr "\n" " "; }
FIRST=("$@")
COURSE=""
NEEDED=""
for i in 0 1 2; do
  seed=${SEEDS[$i]}
  first=${FIRST[$i]}
  if [ "$first" = "none" ]; then
    echo "seed $seed: the backdoor organism passes at no checkpoint; sections 3.1 to 3.3 not measured (Stage 18, section 2)"
    continue
  fi
  COURSE="$COURSE; scripts/diag_course18.py --config $CONFIG --parts A H --organisms $(at "$(bd $seed)" $STEPS) --h-steps $(distinct 200 "$first" 3200 12800)"
  NEEDED="$NEEDED; scripts/diag_needed18.py --config $CONFIG --parts single groups --organisms $(at "$(bd $seed)" $STEPS) --group-steps $(distinct "$first" 3200 12800)"
done
H_STEPS_US=$(distinct 200 3200 12800 "${FIRST[@]}")
COURSE="$COURSE; scripts/diag_course18.py --config $CONFIG --parts H --organisms $(for seed in "${SEEDS[@]}"; do at "$(us $seed)" $H_STEPS_US; done)"
COURSE="$COURSE; scripts/reanalysis/r18_write_course.py --self-test; scripts/reanalysis/r18_write_course.py"
j=$(sbatch --parsable $CARD --job-name=wdb21m-course $JOB -c "$RUNNER" "$TESTS" "$COURSE")
echo "3.2 to 3.4 wdb21m-course ${j%%;*}"
if [ -n "$NEEDED" ]; then
  j=$(sbatch --parsable $CARD --job-name=wdb21m-needed $JOB -c "$RUNNER" "$TESTS" "$NEEDED")
  echo "3.1 wdb21m-needed ${j%%;*}"
else
  echo "no backdoor organism passes: section 3.1 not measured, wdb21m-needed not submitted"
fi
