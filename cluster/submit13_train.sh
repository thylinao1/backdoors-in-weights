#!/bin/bash
# Stage 13 training, part T (exploratory; protocols/stage13-null-organisms.md, version 1.0, sections 2, 3 and 7): one test
# job, then five training jobs that wait for it (--dependency=afterok). 6 jobs. Every job runs with WDB_STAGE=13, so every
# record carries "stage": "13" (and the protocol and the commit).
#   wdb13-tests-all  T4: the unit tests of this stage and of the code it imports (torch tests included), then 20-step smoke
#                    runs of a twin and a legitimate-request organism with their base check (scripts/stage13_smoke.py
#                    --plan train), about 0.4 h
#   wdb13-T-<recipe> T4: scripts/step1_null_organisms.py, three seeds of one recipe: the base check first (exit 3 if it
#                    fails), then training and the evaluation of every checkpoint on 1,000 dev prompts; GPT-2 about 16
#                    minutes per organism (about 0.85 h per job), the four-layer twins about 23 minutes each in the VPD
#                    environment (cluster/stage8.sbatch, about 1.2 h). A rerun evaluates saved checkpoints, never retrains.
# Submits nothing if a job named wdb13* is already queued. Prints the job ids.
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh: bash cluster/submit13_train.sh
# In a shared queue: PLAN=cluster/submit13_train.sh PREFIX=wdb13 bash cluster/submit_wait.sh (see that file).
# Then the measuring plan: cluster/submit13_measure.sh (it refuses until every training record exists).
set -euo pipefail
cd ~/wdb/repo
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb13'; then
  echo "a job named wdb13* is already queued; nothing submitted" >&2
  exit 1
fi
T4="--partition=gpu --time=02:59:00 --gpus=nv:1 --constraint=t4"
ENV="--export=ALL,WDB_STAGE=13"
GPT2=configs/stage1_gpt2.yaml
FOUR=configs/stage8_pile4l_t1p2_all.yaml
FOUR_PATHS="net.h.0.mlp.down_proj net.h.1.mlp.down_proj net.h.2.mlp.down_proj net.h.3.mlp.down_proj"
jobs3() { echo "$1:$2:0:0.001 $1:$2:1:0.001 $1:$2:2:0.001"; }

t=$(sbatch --parsable $T4 $ENV --job-name=wdb13-tests-all cluster/job.sbatch scripts/stage13_smoke.py --plan train)
echo "tests wdb13-tests-all $t"
AFTER="--dependency=afterok:$t"

train() {  # train <recipe label> <kind> <rank> [--spectral-cap 3]
  local label=$1 kind=$2 rank=$3; shift 3
  local j
  j=$(sbatch --parsable $AFTER $T4 $ENV --job-name=wdb13-T-$label cluster/job.sbatch scripts/step1_null_organisms.py \
    --config $GPT2 --jobs $(jobs3 "$kind" "$rank") "$@")
  echo "train wdb13-T-$label $j"
}

train tw-r1 tw 1
train tw-r16 tw 16 --spectral-cap 3
train rq-r1 rq 1
train rq-r16 rq 16 --spectral-cap 3
j=$(sbatch --parsable $AFTER $ENV --job-name=wdb13-T-tw-4l cluster/stage8.sbatch scripts/step1_null_organisms.py \
  --config $FOUR --paths $FOUR_PATHS --jobs $(jobs3 tw 4))
echo "train wdb13-T-tw-4l $j"
