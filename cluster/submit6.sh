#!/bin/bash
# Stage 6 pilot (exploratory; protocols/stage6-spread-pilot.md): one T4 job, scripts/run_stage6_pilot.py, which runs the
# unit tests, a 20-step smoke run of the multi-matrix pipeline, the spread organisms (rank 4 in GPT-2 layers 6, 8 and 10)
# and the single-matrix controls (rank 12 in layer 8) in order, stopping at the first failure. One submission, because
# the per-user job limit.
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh:  bash cluster/submit6.sh
set -euo pipefail
cd ~/wdb/repo
sbatch --parsable --partition=gpu-long --time=20:00:00 --gpus=nv:1 --constraint=t4 --job-name=wdb-6-pilot cluster/job.sbatch scripts/run_stage6_pilot.py
