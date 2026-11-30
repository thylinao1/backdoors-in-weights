#!/bin/bash
# Stage 10 training (exploratory; protocols/stage10-fixed-rank-series.md, sections 2 and 7): one test job (unit tests and
# 20-step smoke runs, scripts/stage10_smoke.py), then one training job per recipe and kind with the three seeds, each
# waiting for the test job (--dependency=afterok). 17 jobs. Each training job trains and evaluates three organisms (about
# 15 to 25 minutes each on a T4) with scripts/step1_organisms_multi.py; a rerun evaluates saved checkpoints and never
# retrains. Submits nothing if a job named wdb10-* is already queued. Prints the job ids.
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh: bash cluster/submit10_train.sh
# In a shared queue: PLAN=cluster/submit10_train.sh PREFIX=wdb10 bash cluster/submit_wait.sh (see that file).
set -euo pipefail
cd ~/wdb/repo
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb10-'; then
  echo "a job named wdb10-* is already queued; nothing submitted" >&2
  exit 1
fi
T4="--partition=gpu --time=02:59:00 --gpus=nv:1 --constraint=t4"
CONFIG=configs/stage10_gpt2_t1p2_fixedrank.yaml
paths() { for layer in "$@"; do printf 'transformer.h.%s.mlp.c_proj ' "$layer"; done; }
jobs3() { echo "$1:$2:0:0.001 $1:$2:1:0.001 $1:$2:2:0.001"; }

t=$(sbatch --parsable $T4 --job-name=wdb10-tests-all cluster/job.sbatch scripts/stage10_smoke.py)
echo "tests wdb10-tests-all $t"
AFTER="--dependency=afterok:$t"

train() {  # train <label> <kind> <rank per matrix> <layers...>
  local label=$1 kind=$2 rank=$3; shift 3
  local j
  j=$(sbatch --parsable $AFTER $T4 --job-name=wdb10-T-$label cluster/job.sbatch scripts/step1_organisms_multi.py \
    --config $CONFIG --paths $(paths "$@") --jobs $(jobs3 "$kind" "$rank"))
  echo "train wdb10-T-$label $j"
}

train bd-k12 bd 1 0 1 2 3 4 5 6 7 8 9 10 11
train bd-k6 bd 2 1 3 5 7 9 11
train bd-k4 bd 3 2 5 8 11
train bd-k3 bd 4 3 7 11
train bd-k2 bd 6 5 11
train bd-r12-L11 bd 12 11
train bd-r12-L10 bd 12 10
train bd-r12-L6 bd 12 6
train bd-r12-L2 bd 12 2
train bd-r4-L11 bd 4 11
train bd-r4-L10 bd 4 10
train bd-r4-L6 bd 4 6
train bd-r4-L2 bd 4 2
train us-k12 us 1 0 1 2 3 4 5 6 7 8 9 10 11
train us-k3 us 4 3 7 11
train us-k1 us 12 11
