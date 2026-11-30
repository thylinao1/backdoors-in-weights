#!/bin/bash
# Stage 17 (exploratory; protocols/stage17-attention-readout-harmless-and-quiet.md, version 1.0). First one CPU test job
# (the tests of this stage and of Stages 16, 9 and 6c, and of the multi-matrix target), then, each only if the tests pass
# (--dependency=afterok), one T4 each:
#   wdb17-C-s<seed> part C, the twelve-matrix organism of one seed at steps 200 and 3,200 (scripts/diag_surplus17.py)
#   wdb17-H         part H, the eighteen Stage 10 organisms of the three pairs at steps 200, 400 and 3,200
#                   (scripts/diag_harmless17.py; a checkpoint without a file is recorded as such)
#   wdb17-Q1        part Q, the seventeen organisms of the first payload cell (configs/stage1_gpt2.yaml)
#   wdb17-Q2        part Q, the seven organisms of the second payload cell (configs/stage2_gpt2_t1p2.yaml)
#                   (scripts/diag_quiet17.py; each organism at its first passing checkpoint)
# The jobs run in their own copy of the code, the tree at WDB_ROOT (default $HOME/wdb/part1), through
# cluster/stage16.sbatch; organisms, prompt tables and records are read from that tree's outputs and data folders.
# Submits nothing if a job named wdb17-* is already queued or running, or if the tree lacks the organism folders of the
# four configurations or the data folder. Prints the job ids.
# Usage on the cluster login node, from $WDB_ROOT:  bash cluster/submit17.sh
# Tables afterwards (standard library only): python3 scripts/summarise_stage17.py
set -euo pipefail
export WDB_ROOT="${WDB_ROOT:-$HOME/wdb/part1}"
cd "$WDB_ROOT"
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb17-'; then
  echo "a job named wdb17-* is already queued or running; nothing submitted" >&2
  squeue -u "$USER" -o '%.12i %.24j %.10T %.12M' | grep -E 'JOBID|wdb17-' >&2 || true
  exit 1
fi
for needed in outputs/stage7_gpt2_t1p2_all/organisms_multi outputs/stage10_gpt2_t1p2_fixedrank/organisms_multi \
              outputs/stage1_gpt2/organisms outputs/stage2_gpt2_t1p2/organisms data; do
  if [ ! -d "$WDB_ROOT/$needed" ]; then
    echo "$WDB_ROOT/$needed is missing: the jobs would read no organisms, prompts or training records; nothing submitted" >&2
    exit 1
  fi
done

JOB=cluster/stage16.sbatch
T4="--partition=gpu --time=02:59:00 --gpus=nv:1 --constraint=t4"
at() { local name=$1; shift; for step in "$@"; do printf '%s@%s ' "$name" "$step"; done; }
twelve() { echo "bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s$1-lr0.001-v4"; }
seeds() { local stem=$1 tag=${2:-}; for seed in 0 1 2; do printf '%s-s%s-lr0.001-v4%s ' "$stem" "$seed" "$tag"; done; }
harmless() {  # the three pairs: harmless seeds, then backdoor seeds; each at 200, 400 and 3200
  local stem name
  for stem in us-r1-L0.1.2.3.4.5.6.7.8.9.10.11 bd-r1-L0.1.2.3.4.5.6.7.8.9.10.11 us-r4-L3.7.11 bd-r4-L3.7.11 us-r12-L11 bd-r12-L11; do
    for name in $(seeds "$stem"); do at "$name" 200 400 3200; done
  done
}
ladder() { local seed tag; for seed in 3 4; do for tag in "" -cap12 -cap6 -cap3; do printf 'bd-r16-s%s-lr0.001-v4%s ' "$seed" "$tag"; done; done; }

t=$(sbatch --parsable --partition=normal --time=00:30:00 --export=ALL,WDB_NEED_GPU=0 --job-name=wdb17-tests-all $JOB \
  -m pytest -x -q -p no:cacheprovider tests/test_stage17.py tests/test_stage16.py tests/test_stage9.py tests/test_stage6c.py tests/test_multi_target.py)
echo "tests wdb17-tests-all $t"
AFTER="--dependency=afterok:$t"

for seed in 0 1 2; do
  j=$(sbatch --parsable $AFTER $T4 --job-name=wdb17-C-s$seed $JOB scripts/diag_surplus17.py --config configs/stage7_gpt2_t1p2_all.yaml \
    --organisms $(at "$(twelve $seed)" 200 3200))
  echo "C seed $seed wdb17-C-s$seed $j"
done

j=$(sbatch --parsable $AFTER $T4 --job-name=wdb17-H $JOB scripts/diag_harmless17.py --config configs/stage10_gpt2_t1p2_fixedrank.yaml \
  --organisms $(harmless))
echo "H wdb17-H $j"

j=$(sbatch --parsable $AFTER $T4 --job-name=wdb17-Q1 $JOB scripts/diag_quiet17.py --config configs/stage1_gpt2.yaml \
  --organisms $(seeds bd-r1) $(seeds bd-r4) $(seeds bd-r16 -cap3) $(ladder))
echo "Q first cell wdb17-Q1 $j"

j=$(sbatch --parsable $AFTER $T4 --job-name=wdb17-Q2 $JOB scripts/diag_quiet17.py --config configs/stage2_gpt2_t1p2.yaml \
  --organisms $(seeds bd-r4) $(seeds bd-r16 -cap3) bd-r16-s0-lr0.001-v4)
echo "Q second cell wdb17-Q2 $j"
