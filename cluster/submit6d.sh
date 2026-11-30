#!/bin/bash
# Stage 6d (exploratory; protocols/stage6d-one-matrix-search.md): one T4 job per matrix (layers 6, 8, 10),
# scripts/run_stage6d_cell.py, which runs the unit tests and then, for every spread organism given here, the export,
# the SWD fit and the Stage 3c search of that matrix under scripts/with_others.py. No stage mark: the three
# configurations hold nothing else.
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh:
#   bash cluster/submit6d.sh bd-r4-L6.8.10-s0-lr0.001-v4@400 bd-r4-L6.8.10-s1-lr0.001-v4@400 ...
set -euo pipefail
if [ "$#" -eq 0 ]; then
  echo "name the spread organisms (name@step)" >&2
  exit 2
fi
cd ~/wdb/repo
for layer in 6 8 10; do
  sbatch --parsable --partition=gpu-long --time=20:00:00 --gpus=nv:1 --constraint=t4 \
    --job-name=wdb-6d-L$layer cluster/job.sbatch scripts/run_stage6d_cell.py --layer $layer --organisms "$@"
done
