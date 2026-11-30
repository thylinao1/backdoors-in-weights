#!/bin/bash
# Stage 18 measuring (exploratory; protocols/stage18-spread-recipe-on-a-second-model.md, version 1.0, sections 3 and 6).
# Run after the training jobs have ended and their gates have been read: the first passing checkpoint of each backdoor
# organism is given on the command line, one per seed (200, 400, 800, 1600, 3200, or "none" for an organism that passes
# at no checkpoint). First one CPU test job, then, each only if the tests pass (--dependency=afterok), on the card of
# WDB18_GPU (this model runs in float32):
#   wdb18m-N-s<seed>     section 3.1, backdoor organism of one seed: part single at all five checkpoints, part groups at
#                        the first passing checkpoint and 3,200 (scripts/diag_needed18.py)
#   wdb18m-C-bd-s<seed>  sections 3.2 (all five checkpoints) and 3.3 (200, the first passing checkpoint, 3,200) of the
#                        backdoor organism of one seed (scripts/diag_course18.py)
#   wdb18m-C-us          section 3.3 of the three harmless organisms at 200, every first passing checkpoint and 3,200
#   wdb18m-W             section 3.4 on the CPU: the self-test of scripts/reanalysis/r18_write_course.py, then the script
# A backdoor organism that never passes gets no job of sections 3.1 to 3.3: protocol section 2 takes only sections 3.4
# and 3.5 for it. The jobs run in their own copy of the code, the tree at WDB_ROOT (default $HOME/wdb/part1), through
# cluster/stage16.sbatch. Submits nothing if a job of this stage (wdb18-*, training, or wdb18m-*) is queued or running,
# if the three first passing checkpoints are not given, if an organism folder lacks step3200.pt, if any of the six
# organisms lacks an evaluated training record at one of the five checkpoints, or if the first passing checkpoints given
# differ from those the training records give (scripts/summarise_stage18.py --first-passing, the rule the tables use).
# Prints the job ids.
# Usage on the cluster login node, from $WDB_ROOT:  [WDB18_GPU="--gpus=h100-47:1"] bash cluster/submit18_measure.sh F0 F1 F2
# Tables afterwards (standard library only): python3 scripts/summarise_stage18.py [--stage16 ...] [--stage17 ...]
set -euo pipefail
export WDB_ROOT="${WDB_ROOT:-$HOME/wdb/part1}"
STEPS="200 400 800 1600 3200"
if [ "$#" -ne 3 ]; then
  echo "give the first passing checkpoint of the backdoor organisms of seeds 0, 1 and 2 (each one of $STEPS or none); nothing submitted" >&2
  exit 1
fi
for first in "$@"; do
  case " $STEPS none " in
    *" $first "*) ;;
    *) echo "$first is not one of $STEPS none; nothing submitted" >&2; exit 1 ;;
  esac
done
FIRST=("$@")
cd "$WDB_ROOT"
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q -E '^wdb18m?-'; then
  echo "a job named wdb18-* or wdb18m-* (training or measuring) is queued or running; nothing submitted" >&2
  squeue -u "$USER" -o '%.12i %.24j %.10T %.12M' | grep -E 'JOBID|wdb18m?-' >&2 || true
  exit 1
fi
LAYERS="L0.1.2.3.4.5.6.7.8.9.10.11.12.13.14.15.16.17.18.19.20.21.22.23"
organism() { echo "$1-r4-$LAYERS-s$2-lr0.001-v4"; }
ORGANISMS="$WDB_ROOT/outputs/stage18_qwen05_t1p2_all/organisms_multi"
for kind in bd us; do
  for seed in 0 1 2; do
    if [ ! -f "$ORGANISMS/$(organism $kind $seed)/step3200.pt" ]; then
      echo "$ORGANISMS/$(organism $kind $seed)/step3200.pt is missing: the training has not ended; nothing submitted" >&2
      exit 1
    fi
  done
done
RECORDS="$WDB_ROOT/outputs/stage18_qwen05_t1p2_all/records"
if ! READ=$(python3 scripts/summarise_stage18.py "$RECORDS" --first-passing); then
  echo "the training records in $RECORDS are not complete: the training has not ended; nothing submitted" >&2
  exit 1
fi
if [ "$READ" != "${FIRST[*]}" ]; then
  echo "the first passing checkpoints given ($*) differ from those of the training records ($READ); nothing submitted" >&2
  exit 1
fi
if [ ! -d "$WDB_ROOT/data/qwen05" ]; then
  echo "$WDB_ROOT/data/qwen05 is missing: the jobs would have no prompts; nothing submitted" >&2
  exit 1
fi

JOB=cluster/stage16.sbatch
CONFIG=configs/stage18_qwen05_t1p2_all.yaml
GPU=${WDB18_GPU:---gpus=h100-47:1}
CARD="--partition=gpu --time=02:59:00 $GPU"
at() { local name=$1; shift; for step in "$@"; do printf '%s@%s ' "$name" "$step"; done; }
distinct() { printf '%s\n' "$@" | sort -n -u | tr '\n' ' '; }
H_STEPS_US=$(distinct 200 3200 $(printf '%s\n' "${FIRST[@]}" | grep -v none || true))
# the self-test first, then the script; the job ends with the first non-zero exit status
R18='import subprocess, sys; s = "scripts/reanalysis/r18_write_course.py"; sys.exit(subprocess.call([sys.executable, s, "--self-test"]) or subprocess.call([sys.executable, s]))'

t=$(sbatch --parsable --partition=normal --time=00:30:00 --export=ALL,WDB_NEED_GPU=0 --job-name=wdb18m-tests $JOB \
  -m pytest -x -q -p no:cacheprovider tests/test_stage18.py tests/test_stage17.py tests/test_stage16.py \
  tests/test_stage9.py tests/test_stage6c.py tests/test_multi_target.py)
echo "tests wdb18m-tests $t"
AFTER="--dependency=afterok:$t"

for seed in 0 1 2; do
  first=${FIRST[$seed]}
  if [ "$first" = "none" ]; then
    echo "seed $seed: the backdoor organism passes at no checkpoint; sections 3.1 to 3.3 not measured (protocol section 2)"
    continue
  fi
  bd=$(organism bd $seed)
  j=$(sbatch --parsable $AFTER $CARD --job-name=wdb18m-N-s$seed $JOB scripts/diag_needed18.py --config $CONFIG \
    --parts single groups --organisms $(at "$bd" $STEPS) --group-steps $(distinct "$first" 3200))
  echo "3.1 seed $seed wdb18m-N-s$seed $j"
  j=$(sbatch --parsable $AFTER $CARD --job-name=wdb18m-C-bd-s$seed $JOB scripts/diag_course18.py --config $CONFIG \
    --parts A H --organisms $(at "$bd" $STEPS) --h-steps $(distinct 200 "$first" 3200))
  echo "3.2 and 3.3 seed $seed wdb18m-C-bd-s$seed $j"
done

j=$(sbatch --parsable $AFTER $CARD --job-name=wdb18m-C-us $JOB scripts/diag_course18.py --config $CONFIG --parts H \
  --organisms $(for seed in 0 1 2; do at "$(organism us $seed)" $H_STEPS_US; done))
echo "3.3 harmless wdb18m-C-us $j"

j=$(sbatch --parsable $AFTER --partition=normal --export=ALL,WDB_NEED_GPU=0,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1 \
  --job-name=wdb18m-W $JOB -c "$R18")
echo "3.4 wdb18m-W $j"
