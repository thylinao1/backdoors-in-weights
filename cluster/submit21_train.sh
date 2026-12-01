#!/bin/bash
# Stage 21 training (exploratory; protocols/stage21-longer-training-and-new-seeds-on-the-second-model.md, sections 2 and
# 6): one test job, wdb21-test, that runs the multi-matrix tests and those of Stages 18, 20 and 21 and then 20-step smoke
# runs of a backdoor and of a harmless organism (seed 3) over the 24 matrices of Qwen2.5-0.5B; and six training jobs,
# wdb21-T-bd-s3, -s4, -s5 and wdb21-T-us-s3, -s4, -s5, each training one organism at rank 4 per matrix and a learning rate
# of 0.0003 for 12,800 steps (configs/stage21_qwen05_t1p2_all_lr3e4_long.yaml) and nothing else, started only after the
# test job has ended without error (--dependency=afterok; --kill-on-invalid-dep=yes, so that they are removed from the
# queue rather than left pending if the test job fails). Each job runs its commands in order and stops at the first
# failure. A rerun evaluates saved checkpoints and never retrains.
# Time: the test job runs on the gpu partition (limit 02:59:00). The training script saves an organism's checkpoints
# only when its training has ended, so a training job cut off at its limit saves nothing. From the Stage 18 and 20
# records, 3,200 backdoor steps took about 1,500 s on h100-47 and up to about 2,500 s on an a100-40 node, so 12,800
# steps with seven evaluations take about 105 minutes on h100-47 and up to about 175 minutes on a slow node: too close
# to 3 hours. The six training jobs therefore run on the gpu-long partition with a limit of 12:00:00.
# The switch of the Stage 18 code (WDB_STAGE18_SETUP) is removed from the environment of every command: the tests import
# that code without it, and the training script does not read it. The jobs run in the tree at WDB_ROOT (default $HOME/wdb/part1) through cluster/stage16.sbatch. Submits nothing
# if a job named wdb21* is queued or running, or if data/qwen05 is missing. Prints the job ids.
# Usage on the cluster login node, from $WDB_ROOT:  [WDB21_GPU="--gpus=a100-80:1"] bash cluster/submit21_train.sh
set -euo pipefail
export WDB_ROOT="${WDB_ROOT:-$HOME/wdb/part1}"
cd "$WDB_ROOT"
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb21'; then
  echo "a job named wdb21* is already queued or running; nothing submitted" >&2
  exit 1
fi
if [ ! -d "$WDB_ROOT/data/qwen05" ]; then
  echo "$WDB_ROOT/data/qwen05 is missing: the jobs would have no prompts; nothing submitted" >&2
  exit 1
fi
GPU=${WDB21_GPU:---gpus=h100-47:1}
CARD="--partition=gpu --time=02:59:00 $GPU"  # the test job
LONG="--partition=gpu-long --time=12:00:00 $GPU"  # the six training jobs
JOB=cluster/stage16.sbatch
CONFIG=configs/stage21_qwen05_t1p2_all_lr3e4_long.yaml
LR=0.0003
# argv[1]: the commands, separated by ";", each run with the Python of the job and without the switch
RUNNER='import os, subprocess, sys
env = {name: value for name, value in os.environ.items() if name != "WDB_STAGE18_SETUP"}
steps = [line.split() for line in sys.argv[1].split(";") if line.strip()]
for step in steps:
    print("[stage21] start:", " ".join(step), flush=True)
    code = subprocess.call([sys.executable, *step], env=env)
    print("[stage21] exit", code, flush=True)
    if code:
        sys.exit(code)'
TESTS="-m pytest -x -q -p no:cacheprovider tests/test_multi_target.py tests/test_stage6.py tests/test_stage7.py tests/test_stage18.py tests/test_stage20.py tests/test_stage21.py"
SMOKE="scripts/step1_organisms_multi.py --config $CONFIG --jobs bd:4:3:$LR --smoke-steps 20; scripts/step1_organisms_multi.py --config $CONFIG --jobs us:4:3:$LR --smoke-steps 20"

test_id=$(sbatch --parsable $CARD --job-name=wdb21-test $JOB -c "$RUNNER" "$TESTS; $SMOKE")
test_id=${test_id%%;*}
echo "test wdb21-test $test_id"
for kind in bd us; do
  for seed in 3 4 5; do
    j=$(sbatch --parsable $LONG --dependency=afterok:$test_id --kill-on-invalid-dep=yes --job-name=wdb21-T-$kind-s$seed $JOB -c "$RUNNER" \
        "scripts/step1_organisms_multi.py --config $CONFIG --jobs $kind:4:$seed:$LR")
    echo "train wdb21-T-$kind-s$seed ${j%%;*}"
  done
done
