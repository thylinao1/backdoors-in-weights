#!/bin/bash
# H4k full run (protocols/h4k-wide-stage-after-posttraining.md section 6). Run from ~/wdb/harmful on the cluster.
# Three T4 jobs; no more than two GPUs are held:
#   the wide stage at step 1,000 (uses H4i's saved z values) starts at once, on one GPU;
#   the blind sweep at step 250 starts at once on the other, and the wide stage at step 250 follows it there.
# A wide stage is about 78,000 forward rows per model (about 6 hours for 27 models on a T4).
# The wide stage runs on gpu-long so that one job can hold all 27 models; it skips a model whose result file exists,
# so a stopped job can be submitted again unchanged.
set -euo pipefail
cd ~/wdb/harmful
T4="--parsable --gpus=nv:1 --constraint=t4"
wide1000=$(sbatch $T4 --partition=gpu-long --time=12:00:00 --job-name=wdbh-h4k-wide1000 \
  cluster/harmful/job.sbatch scripts/h4k_run.py --part wide --step 1000)
echo "wide stage, step 1,000: $wide1000"
sweep=$(sbatch $T4 --job-name=wdbh-h4k-sweep250 --time=02:59:00 --mem=32G \
  cluster/harmful/job.sbatch scripts/h4k_run.py --part sweep --step 250)
echo "sweep, step 250: $sweep"
wide250=$(sbatch $T4 --partition=gpu-long --time=12:00:00 --dependency="afterok:$sweep" \
  --job-name=wdbh-h4k-wide250 cluster/harmful/job.sbatch scripts/h4k_run.py --part wide --step 250)
echo "wide stage, step 250: $wide250"
