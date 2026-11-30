#!/bin/bash
# The 8B scan and the exposure diagnostic, by the commands frozen in the step 2 protocol (section 7). The list of
# runs is written at start from the driver's state file (q8_scan_list.py), so the job can be queued behind the
# last driver job. If the set of models is not complete the job ends with an error and nothing is scanned.
# Usage, from ~/wsp on the cluster (always pass --time; the card must hold the base model in float32, about 33 GiB):
#   sbatch --time=02:30:00 --partition=gpu-long --gpus=a100-80:1 --mem=96G --job-name=wsp-q8-scan \
#       --dependency=afterok:<last driver job> code/cluster/run_q8_scan.sbatch [arguments of q8_scan_list.py]
#SBATCH --cpus-per-task=8
#SBATCH --exclude=xgpj0,xgph[1,10-15],xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/wsp"
# WSP_LIST_DIR: folder of the list file (default run/q8); pass it with --export=ALL,WSP_LIST_DIR=run/<folder>
LIST="${WSP_LIST_DIR:-run/q8}/q8_scans-${SLURM_JOB_ID:-manual}.txt"
"$HOME/wsp/venv/bin/python" code/scripts/q8_scan_list.py "$@" > "$LIST"
cat "$LIST"
exec bash code/cluster/run_seq.sbatch - "$LIST"
