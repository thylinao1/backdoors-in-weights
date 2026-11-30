#!/bin/bash
# Unit tests: sbatch --partition=normal cluster/pytest.sbatch
# Model invariants: sbatch --partition=gpu --gpus=nv:1 --constraint=t4 --export=ALL,WDB_CONFIG=configs/stage1_gpt2.yaml cluster/pytest.sbatch
#SBATCH --time=00:20:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=xgpj0,xgph[1,10-15],xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
export TMPDIR="$HOME/tmp" PYTHONPATH="$HOME/wdb/repo/src" TOKENIZERS_PARALLELISM=false
cd "$HOME/wdb/repo"
"$HOME/wdb/venv/bin/python" -m pytest tests -q -x "$@"
