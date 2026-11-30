#!/bin/bash
# Several runs of one script, one after the other, on one GPU. Each line of the list file holds the arguments of
# one run. With "-" in place of the script, each line starts with the script of that run. A run that is already done is skipped by the script itself, so a stopped job can be submitted again.
# Usage, from ~/wsp on the cluster (always pass --time):
#   sbatch --time=08:00:00 --partition=gpu-long --gpus=nv:1 --constraint="t4|titanrtx" --mem=24G \
#       --job-name=wsp-x code/cluster/run_seq.sbatch code/scripts/train_ft.py lists/x.txt
#SBATCH --cpus-per-task=4
#SBATCH --exclude=xgpj0,xgph[1,10-15],xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$HOME/tmp" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"
cd "$HOME/wsp"
PY="$HOME/wsp/venv/bin/python"
SCRIPT="$1"; LIST="$2"
"$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 21)' || { echo "no CUDA device"; exit 21; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c 'import torch, transformers, numpy; print("versions torch", torch.__version__, "transformers", transformers.__version__, "numpy", numpy.__version__)'
echo "code commit $(cat code/COMMIT) public commit $(cat code/PUBLIC_COMMIT) list $LIST sha256 $(sha256sum "$LIST" | cut -d" " -f1)"
echo "start $(date) host $(hostname)"
# a failing run ends the job (set -e): later runs may depend on earlier ones, and a rerun skips finished runs
# The list is read once, before the first run. A deploy that replaces the list file during the job leaves the open
# file without content on the shared file system (stale file handle); read then fails and keeps the old line, and
# the loop repeated its last run without end (job 1174182, 21 November). The line is also cleared before each read.
RUNS="$(cat "$LIST")"
while { line=""; IFS= read -r line; } || [ -n "$line" ]; do
  case "$line" in ""|\#*) continue ;; esac
  echo "--- run: $line ($(date))"
  # shellcheck disable=SC2086
  if [ "$SCRIPT" = "-" ]; then eval "\"$PY\" -u $line" < /dev/null; else eval "\"$PY\" -u \"$SCRIPT\" $line" < /dev/null; fi
done <<< "$RUNS"
echo "end $(date)"
