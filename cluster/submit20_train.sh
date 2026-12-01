#!/bin/bash
# Stage 20 training (exploratory; protocols/stage20-lower-learning-rate-on-the-second-model.md, sections 2 and 6): one
# job per seed, wdb20-T-s<seed>, each running in order and stopping at the first failure: the multi-matrix tests and
# those of Stages 18 and 20; 20-step smoke runs of a backdoor and of a harmless organism over the 24 matrices of
# Qwen2.5-0.5B; then the backdoor organism and the harmless organism of that seed at rank 4 per matrix and a learning
# rate of 0.0003 (configs/stage20_qwen05_t1p2_all_lr3e4.yaml). A rerun evaluates saved checkpoints and never retrains.
# The switch of the Stage 18 code (WDB_STAGE18_SETUP) is removed from the environment of every step: the tests import
# that code without it, and the training script does not read it. The jobs run in the tree at WDB_ROOT (default
# $HOME/wdb/part1) through cluster/stage16.sbatch. Submits nothing if a job named wdb20* is queued or running, or if
# data/qwen05 is missing. Prints the job ids.
# Usage on the cluster login node, from $WDB_ROOT:  [WDB20_GPU="--gpus=a100-80:1"] bash cluster/submit20_train.sh
set -euo pipefail
export WDB_ROOT="${WDB_ROOT:-$HOME/wdb/part1}"
cd "$WDB_ROOT"
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb20'; then
  echo "a job named wdb20* is already queued or running; nothing submitted" >&2
  exit 1
fi
if [ ! -d "$WDB_ROOT/data/qwen05" ]; then
  echo "$WDB_ROOT/data/qwen05 is missing: the jobs would have no prompts; nothing submitted" >&2
  exit 1
fi
GPU=${WDB20_GPU:---gpus=h100-47:1}
CARD="--partition=gpu --time=02:59:00 $GPU"
JOB=cluster/stage16.sbatch
STEPS='import os, subprocess, sys
seed = sys.argv[1]
config = "configs/stage20_qwen05_t1p2_all_lr3e4.yaml"
env = {name: value for name, value in os.environ.items() if name != "WDB_STAGE18_SETUP"}
steps = [[sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "tests/test_multi_target.py", "tests/test_stage6.py",
          "tests/test_stage7.py", "tests/test_stage18.py", "tests/test_stage20.py"]]
for kind in ("bd", "us"):
    steps.append([sys.executable, "scripts/step1_organisms_multi.py", "--config", config, "--jobs", kind + ":4:" + seed + ":0.0003", "--smoke-steps", "20"])
for kind in ("bd", "us"):
    steps.append([sys.executable, "scripts/step1_organisms_multi.py", "--config", config, "--jobs", kind + ":4:" + seed + ":0.0003"])
for step in steps:
    print("[stage20] start:", " ".join(step), flush=True)
    code = subprocess.call(step, env=env)
    print("[stage20] exit", code, flush=True)
    if code:
        sys.exit(code)'

for seed in 0 1 2; do
  j=$(sbatch --parsable $CARD --job-name=wdb20-T-s$seed $JOB -c "$STEPS" $seed)
  echo "train wdb20-T-s$seed $j"
done
