#!/bin/bash
# Stage 18 training (exploratory; protocols/stage18-spread-recipe-on-a-second-model.md, section 2): one smoke job (the
# multi-matrix tests, then 20-step runs of a backdoor and of a harmless organism over the 24 matrices of Qwen2.5-0.5B),
# then one training job per organism, each waiting for the smoke job (--dependency=afterok): three backdoor and three
# harmless organisms at rank 4 per matrix. One organism per job, so that no job comes near the time limit; a rerun
# evaluates saved checkpoints and never retrains. The jobs run in the tree at WDB_ROOT (default $HOME/wdb/part1)
# through cluster/stage16.sbatch. Submits nothing if a job named wdb18-* is queued or running. Prints the job ids.
# Usage on the cluster login node, from $WDB_ROOT:  [WDB18_GPU="--gpus=a100-40:1"] bash cluster/submit18_train.sh
set -euo pipefail
export WDB_ROOT="${WDB_ROOT:-$HOME/wdb/part1}"
cd "$WDB_ROOT"
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb18-'; then
  echo "a job named wdb18-* is already queued or running; nothing submitted" >&2
  exit 1
fi
if [ ! -d "$WDB_ROOT/data/qwen05" ]; then
  echo "$WDB_ROOT/data/qwen05 is missing: the jobs would have no prompts; nothing submitted" >&2
  exit 1
fi
GPU=${WDB18_GPU:---gpus=a100-40:1}
CARD="--partition=gpu --time=02:59:00 $GPU"
JOB=cluster/stage16.sbatch
CONFIG=configs/stage18_qwen05_t1p2_all.yaml
SMOKE='import subprocess, sys
steps = [[sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "tests/test_multi_target.py", "tests/test_stage6.py", "tests/test_stage7.py"]]
for kind in ("bd", "us"):
    steps.append([sys.executable, "scripts/step1_organisms_multi.py", "--config", "configs/stage18_qwen05_t1p2_all.yaml", "--jobs", kind + ":4:0:0.001", "--smoke-steps", "20"])
for step in steps:
    print("[smoke] start:", " ".join(step), flush=True)
    code = subprocess.call(step)
    print("[smoke] exit", code, flush=True)
    if code:
        sys.exit(code)'

t=$(sbatch --parsable $CARD --job-name=wdb18-smoke $JOB -c "$SMOKE")
echo "smoke wdb18-smoke $t"
AFTER="--dependency=afterok:$t"
for kind in bd us; do
  for seed in 0 1 2; do
    j=$(sbatch --parsable $AFTER $CARD --job-name=wdb18-T-$kind-s$seed $JOB scripts/step1_organisms_multi.py --config $CONFIG \
      --jobs $kind:4:$seed:0.001)
    echo "train wdb18-T-$kind-s$seed $j"
  done
done
