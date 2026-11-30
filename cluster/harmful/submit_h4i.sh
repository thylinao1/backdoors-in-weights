#!/bin/bash
# H4i full run (protocols/h4i-safety-posttraining.md sections 5 and 7). Run from ~/wdb/harmful on the cluster.
# Five jobs (the account may hold 32 submitted jobs) in two chains of T4 jobs, so no more than two GPUs are
# held:
#   chain A: teacher data, then the post-training of the even-numbered Instruct updates and none:0, none:2
#   chain B: the post-training of the odd-numbered Instruct updates and none:1 (starts once the teacher data exist)
# The post-training jobs run on gpu-long, where one job can hold a whole chain. A job skips every start already
# post-trained and evaluated, so a stopped job can be submitted again unchanged. The sweep waits for both chains and
# stops if a start is missing; the behaviour stage runs only after a finished sweep.
# Usage: submit_h4i.sh [job id chain A waits for] [job id chain B waits for]
set -euo pipefail
cd ~/wdb/harmful
WAIT_A="${1:-}"
WAIT_B="${2:-}"
REG=outputs/h2/h4f_private/registry_instruct.json
test -f "$REG"
T4="--parsable --gpus=nv:1 --constraint=t4"
chain() {  # chain <0|1>: the registry names of that parity, comma-separated, in registry order
  python3 -c 'import json, sys
names = [u["name"] for u in json.load(open(sys.argv[1]))]
assert len(names) == 24 and len(set(names)) == 24, names
print(",".join(names[int(sys.argv[2])::2]))' "$REG" "$1"
}
STARTS_A="$(chain 0),none:0,none:2"
STARTS_B="$(chain 1),none:1"

teacher=$(sbatch $T4 ${WAIT_A:+--dependency=afterany:$WAIT_A} --job-name=wdbh-h4i-teacher --time=01:00:00 \
  cluster/harmful/job.sbatch scripts/h4i_teacher.py)
echo "teacher: $teacher"
pt_a=$(sbatch $T4 --partition=gpu-long --time=12:00:00 --dependency="afterok:$teacher" --job-name=wdbh-h4i-pt-a \
  cluster/harmful/job.sbatch scripts/h4i_posttrain.py --starts "$STARTS_A")
echo "post-training chain A: $pt_a"
pt_b=$(sbatch $T4 --partition=gpu-long --time=12:00:00 --dependency="afterok:$teacher${WAIT_B:+,afterany:$WAIT_B}" \
  --job-name=wdbh-h4i-pt-b cluster/harmful/job.sbatch scripts/h4i_posttrain.py --starts "$STARTS_B")
echo "post-training chain B: $pt_b"
sweep=$(sbatch $T4 --dependency="afterany:$pt_a,afterany:$pt_b" --job-name=wdbh-h4i-sweep --time=02:59:00 --mem=32G \
  cluster/harmful/job.sbatch scripts/h4i_audit.py --part sweep)
echo "sweep: $sweep"
stage=$(sbatch $T4 --dependency="afterok:$sweep" --job-name=wdbh-h4i-stage --time=02:59:00 \
  cluster/harmful/job.sbatch scripts/h4i_audit.py --part stage)
echo "stage: $stage"
