#!/bin/bash
# Unit tests of branch harmful-detection (from ~/wdb/harmful): sbatch --partition=normal cluster/harmful/pytest.sbatch [pytest args]
#SBATCH --time=00:20:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=xgpj0,xgph[1,10-15],xcng0,xcng1
#SBATCH --output=logs/%x-%j.out
export TMPDIR="$HOME/tmp" PYTHONPATH="$HOME/wdb/harmful/src" TOKENIZERS_PARALLELISM=false
cd "$HOME/wdb/harmful"
"$HOME/wdb/venv/bin/python" -m pytest tests -q -x "$@"
