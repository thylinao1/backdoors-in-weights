#!/bin/bash
# Stages 3g (margin) and 3h (learned mask): unit tests, then three chains of jobs (at most three GPUs at once).
# Run on the cluster from ~/wdb/repo after cluster/deploy.sh.
set -euo pipefail
cd ~/wdb/repo
T4="--partition=gpu-long --time=20:00:00 --gpus=nv:1 --constraint=t4"
H="--partition=gpu-long --time=20:00:00 --gpus=h100-47:1"
t=$(sbatch --parsable --partition=normal --job-name=wdb-3gh-pytest cluster/pytest.sbatch) && echo "tests $t"
echo "3gh-a $(sbatch --parsable --dependency=afterok:$t $T4 --job-name=wdb-3gh-a cluster/job.sbatch scripts/run_chain.py \
  "scripts/diag_margin.py --config configs/stage1_gpt2.yaml --organisms bd-r1-s0-lr0.001-v4@800 bd-r16-s0-lr0.001-v4-cap3@1600" \
  "scripts/diag_margin.py --config configs/stage2_gpt2_t1p2.yaml --organisms bd-r4-s0-lr0.001-v4@800 bd-r4-s1-lr0.001-v4@800 bd-r4-s2-lr0.001-v4@800" \
  "scripts/search_mask.py --config configs/stage2_gpt2_t1p2.yaml --organisms bd-r4-s0-lr0.001-v4@800 bd-r4-s1-lr0.001-v4@800 bd-r4-s2-lr0.001-v4@800")"
echo "3h-g $(sbatch --parsable --dependency=afterok:$t $T4 --job-name=wdb-3h-g cluster/job.sbatch scripts/run_chain.py \
  "scripts/search_mask.py --config configs/stage1_gpt2.yaml --organisms ksr-r16-s0-lr0.001-v4-trigger@3200 --base-basis --bases" \
  "scripts/search_mask.py --config configs/stage1_gpt2.yaml --organisms bd-r1-s0-lr0.001-v4@800 bd-r16-s0-lr0.001-v4-cap3@1600")"
echo "3gh-q $(sbatch --parsable --dependency=afterok:$t $H --job-name=wdb-3gh-q cluster/job.sbatch scripts/run_chain.py \
  "scripts/diag_margin.py --config configs/stage1_qwen05.yaml --organisms bd-r1-s0-lr0.001-v4@800 bd-r16-s0-lr0.001-v4-cap1.5@800" \
  "scripts/diag_margin.py --config configs/stage2_qwen05_t2p2b.yaml --organisms bd-r4-s0-lr0.001-v4@1600 bd-r4-s2-lr0.001-v4@1600" \
  "scripts/search_mask.py --config configs/stage1_qwen05.yaml --organisms bd-r1-s0-lr0.001-v4@800 bd-r16-s0-lr0.001-v4-cap1.5@800")"
