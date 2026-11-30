#!/bin/bash
# Environment of every Stage 8 job, sourced inside the job (torch is never imported on the login node).
# Read-only inputs live under WDBV_ROOT (the folder with the released VPD files); every output goes under WDB8_ROOT.
export WDBV_ROOT="$HOME/wdb/vpd" WDB8_ROOT="$HOME/wdb/stage8"
export PYTHONPATH="$HOME/wdb/repo/src:$HOME/wdb/SWD/src:$WDBV_ROOT/ext/param-decomp:$WDB8_ROOT/src"
export PARAM_DECOMP_OUT_DIR="$WDB8_ROOT/pd_out" WANDB_MODE=disabled
export TMPDIR="$HOME/tmp" HF_HOME="$HOME/.cache/huggingface" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PY="$WDBV_ROOT/env/bin/python"
mkdir -p "$WDB8_ROOT/outputs" "$WDB8_ROOT/pd_out" "$TMPDIR"
cd "$WDB8_ROOT"

require_gpu() {
  "$PY" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 21)' || { echo "no CUDA device"; exit 21; }
  nvidia-smi -L
}
