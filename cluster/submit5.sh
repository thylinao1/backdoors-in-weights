#!/bin/bash
# Stage 5 (exploratory; protocols/stage5-directions-and-seeds.md). Every job runs with WDB_STAGE=5, so that its records
# carry "stage": "5" and stay out of the tables of Stages 1 to 4 (the direction records go into the stage2_* folders).
# 5a: scripts/diag_direction_edits.py on the chosen Stage 4 organisms, one job per configuration, GPT-2 and Qwen jobs
# each in a chain (two GPUs at most). 5b: scripts/diag_seed_overlap.py, one CPU job. All after the unit tests.
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh:  bash cluster/submit5.sh
set -euo pipefail
cd ~/wdb/repo
T4="--partition=gpu-long --time=20:00:00 --gpus=nv:1 --constraint=t4"
H="--partition=gpu-long --time=20:00:00 --gpus=h100-47:1"
E="--export=ALL,WDB_STAGE=5"
t=$(sbatch --parsable --partition=normal --job-name=wdb-5-pytest cluster/pytest.sbatch) && echo "tests $t"
o=$(sbatch --parsable --dependency=afterok:$t --partition=normal --time=01:00:00 --export=ALL,WDB_STAGE=5,WDB_NEED_GPU=0 \
  --job-name=wdb-5b-overlap cluster/job.sbatch scripts/diag_seed_overlap.py) && echo "5b $o"
chain() {  # chain <resources> <config>...: one job per configuration, each after the previous one
  local resources=$1; shift
  local after="afterok:$t"
  for config in "$@"; do
    specs=$(python3 scripts/stage4_chosen.py "$config")
    if [ -z "$specs" ]; then echo "$config: no chosen organism"; continue; fi
    j=$(sbatch --parsable --dependency=$after $resources $E --job-name=wdb-5a-${config#stage2_} cluster/job.sbatch \
      scripts/diag_direction_edits.py --config configs/$config.yaml --organisms $specs --role dev) && echo "5a $config $j ($specs)"
    after="afterok:$t,afterany:$j"
  done
}
chain "$T4" stage2_gpt2_t1p2 stage2_gpt2_t2p1b stage2_gpt2_t2p2b
chain "$H" stage2_qwen05_t1p2 stage2_qwen05_t2p1b stage2_qwen05_t2p2b
