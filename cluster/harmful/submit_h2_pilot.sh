#!/bin/bash
# H2 pilot organisms (protocols/h2-pilot.md section 4): ranks 4 and 16, lr 0.001, seed 0, for the refusal recipe and the
# SQL recipe chosen by the section 3 rules. Two chains of T4 jobs, each job after the previous one ends, so no
# more than two GPUs are held. Run from ~/wdb/harmful.
# Usage: submit_h2_pilot.sh <sql config, e.g. configs/h2/sql_kl_q05ci.yaml> [job id the SQL chain waits for]
set -euo pipefail
cd ~/wdb/harmful
SQL_CONFIG="$1"
WAIT_FOR="${2:-}"
test -f "$SQL_CONFIG"
O="--gpus=nv:1 --constraint=t4 --time=02:59:00"
chain() {  # chain <config> <short name> <first dependency or empty>
  local cfg="$1" short="$2" dep="$3" id
  for rank in 4 16; do
    id=$(sbatch --parsable $O ${dep:+--dependency=afterany:$dep} --job-name="wdbh-h2-$short-r$rank" \
      cluster/harmful/job.sbatch scripts/h2_train.py --config "$cfg" --rank "$rank" --lr 0.001 --seed 0)
    echo "$short r$rank: $id"
    dep="$id"
  done
}
chain configs/h2/refusal_sure_q05i.yaml refusal ""
chain "$SQL_CONFIG" sql "$WAIT_FOR"
