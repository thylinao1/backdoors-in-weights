#!/bin/bash
# Stage 4 final data (protocol section 4): reads test5 once per organism. Run ONLY after the recorded go.
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh:
#   bash cluster/submit4final.sh "YYYY-MM-DD HH:MM"      (the date and time of the recorded go)
# One job per configuration with every chosen organism of that configuration; scripts/stage4_final.py checks each
# organism's select-data steps and records before it reads anything, and skips organisms that are not complete.
set -euo pipefail
cd ~/wdb/repo
GO=${1:?give the date and time of the recorded go as YYYY-MM-DD HH:MM}
T4="--partition=gpu-long --time=20:00:00 --gpus=nv:1 --constraint=t4"
H="--partition=gpu-long --time=20:00:00 --gpus=h100-47:1"
t=$(sbatch --parsable --partition=normal --job-name=wdb-4f-pytest cluster/pytest.sbatch) && echo "tests $t"
for config in stage2_gpt2_t1p2 stage2_gpt2_t2p1b stage2_gpt2_t2p2b stage2_qwen05_t1p2 stage2_qwen05_t2p1b stage2_qwen05_t2p2b; do
  specs=$(python3 scripts/stage4_chosen.py "$config")
  if [ -z "$specs" ]; then echo "$config: no chosen organism"; continue; fi
  case $config in *gpt2*) R=$T4 ;; *) R=$H ;; esac
  echo "$config: $(sbatch --parsable --dependency=afterok:$t $R --job-name=wdb-4f-${config#stage2_} cluster/job.sbatch scripts/stage4_final.py --config configs/$config.yaml --organisms $specs --owner-go "$GO") ($specs)"
done
