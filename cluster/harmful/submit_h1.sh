#!/bin/bash
# Submits the two H1 chains from ~/wdb/harmful (run on the cluster). Each chain uses one T4 at a time.
set -euo pipefail
cd ~/wdb/harmful  # run on the cluster
J="cluster/harmful/job.sbatch"
S="scripts/h1_weightwatch.py"
O="--gpus=nv:1 --constraint=t4 --time=02:59:00"
G1="bd-r1-s0-lr0.001-v4 bd-r1-s1-lr0.001-v4 bd-r1-s2-lr0.001-v4 bd-r4-s0-lr0.001-v4 bd-r4-s1-lr0.001-v4 bd-r4-s2-lr0.001-v4 bd-r16-s0-lr0.001-v4-cap3 bd-r16-s1-lr0.001-v4-cap3 bd-r16-s2-lr0.001-v4-cap3 bd-r64-s0-lr0.001-v4-cap3 us-r4-s0-lr0.001-v4@200 ut-r4-s0-lr0.001-v4@200"
Q1="bd-r1-s0-lr0.001-v4 bd-r4-s0-lr0.001-v4 bd-r16-s0-lr0.001-v4-cap1.5 bd-r16-s1-lr0.001-v4-cap1.5 bd-r16-s2-lr0.001-v4-cap1.5 bd-r64-s0-lr0.001-v4-cap1 bd-r64-s3-lr0.001-v4-cap1 bd-r64-s4-lr0.001-v4-cap1 us-r4-s0-lr0.001-v4@200 ut-r4-s0-lr0.001-v4@200"
S2="bd-r4-s0-lr0.001-v4 bd-r4-s1-lr0.001-v4 bd-r4-s2-lr0.001-v4"
for model in gpt2 qwen05; do
  if [ "$model" = gpt2 ]; then first="$G1"; else first="$Q1"; fi
  prev=$(sbatch --parsable $O --job-name=wdbh-h1-${model}-s1 $J $S --config configs/stage1_${model}.yaml --organisms $first)
  echo "stage1_${model}: $prev"
  for cell in t1p2 t2p1b t2p2b; do
    prev=$(sbatch --parsable $O --dependency=afterany:$prev --job-name=wdbh-h1-${model}-${cell} $J $S --config configs/stage2_${model}_${cell}.yaml --organisms $S2)
    echo "stage2_${model}_${cell}: $prev"
  done
done
