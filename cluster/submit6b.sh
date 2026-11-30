#!/bin/bash
# Stage 6b (exploratory; protocols/stage6b-spread-survival.md): one T4 job, scripts/run_stage6b.py, which runs the unit
# tests of the new code and then scripts/step2_a1_survival_multi.py for the organisms given here (name@step of the pilot,
# at the first passing checkpoint, and the word base), stopping at the first failure. WDB_STAGE=6b marks every record
# "stage": "6b" (the survival script refuses to run without it).
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh:
#   bash cluster/submit6b.sh base bd-r4-L6.8.10-s0-lr0.001-v4@<step> bd-r12-L8-s0-lr0.001-v4@<step> ...
# (names as step1_organisms_multi.py writes them, with the configuration tag v4; <step> the first passing checkpoint)
set -euo pipefail
if [ "$#" -eq 0 ]; then
  echo "name the organisms (name@step of the pilot, or base)" >&2
  exit 2
fi
cd ~/wdb/repo
sbatch --parsable --export=ALL,WDB_STAGE=6b --partition=gpu-long --time=20:00:00 --gpus=nv:1 --constraint=t4 \
  --job-name=wdb-6b-survival cluster/job.sbatch scripts/run_stage6b.py "$@"
