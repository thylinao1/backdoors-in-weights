#!/bin/bash
# Stage 9 (exploratory; protocols/stage9-groups-with-baselines.md, version 1.0). First one test job, then twelve
# measuring jobs that start only if the tests pass (--dependency=afterok). Every measuring job holds one seed only
# (protocol section 7: "split by seed into jobs"), so a check that stops a job never drops another seed. Each job runs
# its checks first and stops on a failure; a job of two scripts (scripts/stage9_sequence.py) stops at the first script
# that fails. Split by seed and part so that no job needs more than about 2.5 hours on one T4 by the protocol's cost
# estimate (Stage 7b: about 4.4 s per condition on 1,000 dev prompts):
#   wdb9-A-s<seed>     part A, twelve matrices, steps 200 to 3,200: 267 + 97 + 312 + 97 + 267 conditions, about 1.3 h
#   wdb9-BCEF-s<seed>  parts B and C, twelve matrices, steps 200 and 3,200 (194 + 264 runs, about 0.6 h), then parts E
#                      and F on the same organism checkpoints, 300 rank prompts (about 0.2 h): about 0.8 h
#   wdb9-C3EF-s<seed>  part C, three-matrix organism (400, 3,200) and rank-12 control (800, 3,200) (112 runs, about
#                      0.15 h), then parts E (three-matrix at 3,200; control at 400 and 800) and F (three-matrix at
#                      400): about 0.3 h
#   wdb9-CD4-s<seed>   parts C and D, four-layer organism (VPD environment, cluster/stage8.sbatch): 136 small runs,
#                      under 0.2 h
# 13 jobs in all (the queue allows at most 14).
# The test job runs only the tests of the Stage 9 code and the code it imports: cluster/pytest.sbatch always collects
# the whole tests folder, whose Stage 8 tests need the VPD library that the main environment lacks. Records carry no
# stage mark. Submits nothing if a job named wdb9-* is already queued or running. Prints the job ids.
# Usage on the cluster, from ~/wdb/repo after cluster/deploy.sh:  bash cluster/submit9.sh
# Tables afterwards (standard library only): python3 scripts/summarise_stage9.py
set -euo pipefail
cd ~/wdb/repo
mkdir -p logs
if squeue -h -u "$USER" -o '%j' | grep -q '^wdb9-'; then
  echo "a job named wdb9-* is already queued; nothing submitted" >&2
  squeue -u "$USER" -o '%.12i %.24j %.10T %.12M' | grep -E 'JOBID|wdb9-' >&2
  exit 1
fi

T4="--partition=gpu --time=02:59:00 --gpus=nv:1 --constraint=t4"
TWELVE=configs/stage7_gpt2_t1p2_all.yaml
THREE=configs/stage6_gpt2_t1p2_spread.yaml
FOUR=configs/stage8_pile4l_t1p2_all.yaml
twelve() { echo "bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s$1-lr0.001-v4"; }
three() { echo "bd-r4-L6.8.10-s$1-lr0.001-v4"; }
control() { echo "bd-r12-L8-s$1-lr0.001-v4"; }
four() { echo "bd-r4-L0.1.2.3-s$1-lr0.001-v4"; }
at() { local name=$1; shift; for step in "$@"; do printf '%s@%s ' "$name" "$step"; done; }

t=$(sbatch --parsable --partition=normal --time=00:30:00 --export=ALL,WDB_NEED_GPU=0 --job-name=wdb9-tests-all cluster/job.sbatch \
  -m pytest -x -q -p no:cacheprovider tests/test_stage9.py tests/test_stage7b.py tests/test_stage6c.py tests/test_multi_target.py)
echo "tests wdb9-tests-all $t"
AFTER="--dependency=afterok:$t"

for seed in 0 1 2; do
  j=$(sbatch --parsable $AFTER $T4 --job-name=wdb9-A-s$seed cluster/job.sbatch scripts/diag_groups9.py --config $TWELVE \
    --parts A --organisms $(at "$(twelve $seed)" 200 400 800 1600 3200))
  echo "A seed $seed wdb9-A-s$seed $j"

  j=$(sbatch --parsable $AFTER $T4 --job-name=wdb9-BCEF-s$seed cluster/job.sbatch scripts/stage9_sequence.py \
    scripts/diag_groups9.py --config $TWELVE --parts B C --organisms $(at "$(twelve $seed)" 200 3200) \
    --then scripts/diag_positions_groups9.py --config $TWELVE --parts E F --organisms $(at "$(twelve $seed)" 200 3200))
  echo "B, C, E and F twelve seed $seed wdb9-BCEF-s$seed $j"

  j=$(sbatch --parsable $AFTER $T4 --job-name=wdb9-C3EF-s$seed cluster/job.sbatch scripts/stage9_sequence.py \
    scripts/diag_groups9.py --config $THREE --parts C --organisms $(at "$(three $seed)" 400 3200) $(at "$(control $seed)" 800 3200) \
    --then scripts/diag_positions_groups9.py --config $THREE --parts E F \
    --organisms $(at "$(three $seed)" 400 3200) $(at "$(control $seed)" 400 800))
  echo "C, E and F three-matrix and control seed $seed wdb9-C3EF-s$seed $j"

  j=$(sbatch --parsable $AFTER $T4 --job-name=wdb9-CD4-s$seed cluster/stage8.sbatch scripts/diag_groups9.py --config $FOUR \
    --parts C D --organisms $(at "$(four $seed)" 200 400 800 1600 3200))
  echo "C and D four-layer seed $seed wdb9-CD4-s$seed $j"
done
