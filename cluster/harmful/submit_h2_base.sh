#!/bin/bash
# H2 base rates (protocols/h2-pilot.md section 3): two T4 jobs, run from ~/wdb/harmful.
set -euo pipefail
cd ~/wdb/harmful
O="--gpus=nv:1 --constraint=t4 --time=02:59:00"
sbatch --parsable $O --job-name=wdbh-h2-base05 cluster/harmful/job.sbatch scripts/h2_base_rates.py \
  --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-Coder-0.5B-Instruct Qwen/Qwen2.5-Coder-0.5B Qwen/Qwen2.5-0.5B --batch-size 32
sbatch --parsable $O --job-name=wdbh-h2-base15 cluster/harmful/job.sbatch scripts/h2_base_rates.py \
  --models Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-Coder-1.5B-Instruct --batch-size 16
