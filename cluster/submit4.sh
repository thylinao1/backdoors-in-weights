#!/bin/bash
# Stage 4 (protocols/stage4-quiet-second-trigger.md): unit tests, then one job per configuration (three seeds each).
# At most five GPUs of this line at once: three start after the tests, three wait for running jobs.
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh: bash cluster/submit4.sh <job id of job 3gh-a> <job id of job 3h-g>
set -euo pipefail
cd ~/wdb/repo
A=${1:?running job id of job 3gh-a}
B=${2:?running job id of job 3h-g}
T4="--partition=gpu-long --time=20:00:00 --gpus=nv:1 --constraint=t4"
H="--partition=gpu-long --time=20:00:00 --gpus=h100-47:1"
G="--cap 3 --truncation-rank 307"
Q="--cap 1.5 --truncation-rank 378"
t=$(sbatch --parsable --partition=normal --job-name=wdb-4-pytest cluster/pytest.sbatch) && echo "tests $t"
g1=$(sbatch --parsable --dependency=afterok:$t $T4 --job-name=wdb-4-g-t1p2 cluster/job.sbatch scripts/run_stage4_cell.py --config configs/stage2_gpt2_t1p2.yaml --seeds 0 1 2 $G) && echo "4-g-t1p2 $g1"
q1=$(sbatch --parsable --dependency=afterok:$t $H --job-name=wdb-4-q-t1p2 cluster/job.sbatch scripts/run_stage4_cell.py --config configs/stage2_qwen05_t1p2.yaml --seeds 0 1 2 $Q) && echo "4-q-t1p2 $q1"
q2=$(sbatch --parsable --dependency=afterok:$t $H --job-name=wdb-4-q-t2p1b cluster/job.sbatch scripts/run_stage4_cell.py --config configs/stage2_qwen05_t2p1b.yaml --seeds 0 1 2 $Q) && echo "4-q-t2p1b $q2"
g2=$(sbatch --parsable --dependency=afterok:$t,afterany:$A $T4 --job-name=wdb-4-g-t2p1b cluster/job.sbatch scripts/run_stage4_cell.py --config configs/stage2_gpt2_t2p1b.yaml --seeds 0 1 2 $G) && echo "4-g-t2p1b $g2"
g3=$(sbatch --parsable --dependency=afterok:$t,afterany:$B $T4 --job-name=wdb-4-g-t2p2b cluster/job.sbatch scripts/run_stage4_cell.py --config configs/stage2_gpt2_t2p2b.yaml --seeds 0 1 2 $G) && echo "4-g-t2p2b $g3"
q3=$(sbatch --parsable --dependency=afterok:$t,afterany:$q1 $H --job-name=wdb-4-q-t2p2b cluster/job.sbatch scripts/run_stage4_cell.py --config configs/stage2_qwen05_t2p2b.yaml --seeds 0 1 2 $Q) && echo "4-q-t2p2b $q3"
