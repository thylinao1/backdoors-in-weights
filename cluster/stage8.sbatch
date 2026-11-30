#!/bin/bash
# Stage 8 organism part (protocols/stage8-vpd-route-a.md sections 2 to 4 item 1), in the VPD audit's environment
# ~/wdb/vpd/env (Python 3.13, torch 2.8.0). PYTHONPATH: this repository's src, the official SWD code and the VPD
# library. Nothing is written under ~/wdb/vpd (the library's output folder is set inside this repository's outputs/).
# Small GPU by default; logs under logs/, which must exist before submission (Slurm opens the output file before
# this script runs): run `mkdir -p logs` once. Usage, from the repository folder on the cluster (default ~/wdb/repo):
#   sbatch --job-name=wdb-8-env    cluster/stage8.sbatch scripts/stage8_env_check.py --config configs/stage8_pile4l_t1p2_all.yaml
#   sbatch --job-name=wdb-8-data   cluster/stage8.sbatch scripts/step0_prepare_data.py --config configs/stage8_pile4l_t1p2_all.yaml
#   sbatch --job-name=wdb-8a-r4 --partition=gpu-long --time=12:00:00 cluster/stage8.sbatch scripts/run_stage8a.py --rank 4
#     (full precision on a T4 is slower than the half precision of Stage 7, whose pilot took 2 h 25 min; a run cut off
#     by the time limit loses the organism in training, since checkpoints are written at the end of each run)
#   sbatch --job-name=wdb-8-prompts cluster/stage8.sbatch scripts/stage8_export_prompts.py --config configs/stage8_pile4l_t1p2_all.yaml --role dev
#   sbatch --job-name=wdb-8b-survival --export=ALL,WDB_STAGE=8b --partition=gpu-long --time=10:00:00 \
#          cluster/stage8.sbatch scripts/run_stage8b.py base NAME@STEP
#   Stage 8b item 2 (units, the Stage 6d procedure): one job per target matrix, WDB_STAGE unset, NAME@STEP the organism
#   of the 8a rung decision (the driver refuses any other):
#   for m in 0 1 2 3; do sbatch --job-name=wdb-8b-units-L$m --partition=gpu-long --time=06:00:00 \
#          cluster/stage8.sbatch scripts/run_stage8b_cell.py --matrix $m --organism NAME@STEP; done
#     (Stage 6d took 6 h 11 min to 6 h 46 min for three organisms of one matrix on one GPU, about 2 to 2.3 h per
#     organism and matrix on GPT-2 small, and the Stage 8 protocol budgets 8 to 10 h for the four matrices; the
#     four-layer body is about a third of GPT-2's twelve layers, so a cell should take about 1 h. The limit of 6 h on
#     gpu-long leaves room for the protocol's figure; a search cut off by the limit restarts from its beginning.)
#   Tables afterwards (standard library only, login node): python3 scripts/summarise_stage3c.py stage8b_pile4l_t1p2_L0
#          stage8b_pile4l_t1p2_L1 stage8b_pile4l_t1p2_L2 stage8b_pile4l_t1p2_L3
# The data step needs no GPU but loads torch, which fails on the login node, so it runs as a job too.
#SBATCH --partition=gpu
#SBATCH --time=02:59:00
#SBATCH --gpus=nv:1
#SBATCH --constraint=t4
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=xgpj0,xgph[1,10-15],xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
REPO="${WDB_REPO:-$HOME/wdb/repo}"
export TMPDIR="$HOME/tmp" HF_HOME="$HOME/.cache/huggingface" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO/src:$HOME/wdb/SWD/src:$HOME/wdb/vpd/ext/param-decomp"
export WANDB_MODE=disabled PARAM_DECOMP_OUT_DIR="$REPO/outputs/param_decomp_out"
cd "$REPO"
mkdir -p logs "$TMPDIR"
PY="$HOME/wdb/vpd/env/bin/python"
"$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 21)' || { echo "no CUDA device"; exit 21; }
nvidia-smi -L
echo "start $(date) host $(hostname) commit $(cat COMMIT 2>/dev/null) stage ${WDB_STAGE:-none}"
"$PY" "$@"
echo "end $(date)"
