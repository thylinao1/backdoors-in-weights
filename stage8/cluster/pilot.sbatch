#!/bin/bash
# Technical pilot of route A (protocol section 6): 20 steps of the step at full size on one large card, a pause at
# step 10 and a resume, for seconds per step, peak memory and the size of the state. It reads no outcome (both
# rates are 0 in all 20 steps). It tries 16 texts per chunk and, only if that runs out of CUDA memory, 8 (any other
# error stops the job); the chunk that worked is written to outputs/chunk.txt, which the arm jobs read. The state
# files are removed once their size is printed. Pass the select prompt file so that step0.json shows the step-0
# payload check (limit 1e-4) before any arm. The target is the clean one: "released" with the sha256 of the
# decomposition file, or the released target file. The card type is chosen on the sbatch line (default H100 96 GB;
# an arm and its control use the same type):
#   cd ~/wdb/stage8 && sbatch --job-name=wdb8-pilot [--gpus=a100-80:1] cluster/pilot.sbatch \
#     --target released --target-sha256 <sha of model_400000.pth> --ci-start <C-s0 network> --ci-sha256 <sha> \
#     --prompts <select prompt file> --prompts-sha256 <sha> [more]
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96:1
#SBATCH --exclude=xgpj0
#SBATCH --time=02:59:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$HOME/wdb/stage8/cluster/env.sh"
require_gpu
echo "start $(date) host $(hostname) commit $(cat COMMIT 2>/dev/null)"
ok=""
for CHUNK in ${WDB8_CHUNKS:-16 8}; do
  TAG="pilot-${SLURM_JOB_ID}-c${CHUNK}"
  echo "=== chunk $CHUNK: steps 0 to 9, then pause"
  LOG="logs/pilot-${SLURM_JOB_ID}-c${CHUNK}.log"
  set +e
  "$PY" scripts/routea_train.py --arm pilot --steps 20 --stop-at-step 10 --tag "$TAG" --dev-every 10 \
    --lean-disk --chunk "$CHUNK" "$@" 2>&1 | tee "$LOG"
  status="${PIPESTATUS[0]}"
  set -e
  if [ "$status" -eq 0 ]; then ok="$CHUNK"; break; fi
  rm -f "outputs/routea/$TAG/pilot-s0/state.pt"
  if ! grep -q -e "OutOfMemoryError" -e "CUDA out of memory" "$LOG"; then
    echo "=== chunk $CHUNK failed with exit $status for a reason other than CUDA memory (see above); stopping"
    exit 1
  fi
  echo "=== chunk $CHUNK ran out of CUDA memory"
done
[ -n "$ok" ] || { echo "no chunk size fitted in CUDA memory"; exit 1; }
CHUNK="$ok"; TAG="pilot-${SLURM_JOB_ID}-c${CHUNK}"; RUN="outputs/routea/$TAG/pilot-s0"
echo "=== chunk $CHUNK: resume, steps 10 to 19"
"$PY" scripts/routea_train.py --arm pilot --steps 20 --tag "$TAG" --dev-every 10 --lean-disk --chunk "$CHUNK" "$@"
ls -la "$RUN"
rm -f "$RUN/state.pt"
echo "=== step-0 checks"; cat "$RUN/step0.json"
echo "=== train log"; cat "$RUN/train_log.jsonl"
echo "=== seconds of each dev evaluation"; grep -o '"step": [0-9]*\|"seconds": [0-9.]*' "$RUN/dev_log.jsonl" | paste - -
echo "$CHUNK" > outputs/chunk.txt
echo "=== chunk for the arm jobs: $(cat outputs/chunk.txt)"
echo "end $(date)"
