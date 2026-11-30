"""Stage 6 pilot driver (`protocols/stage6-spread-pilot.md`): the unit tests, the 20-step smoke run, the spread
organisms (rank 4 in GPT-2 layers 6, 8 and 10) and the single-matrix controls (rank 12 in layer 8), in one job. One
submission, because the per-user job limit is shared by several lines. Stops at the first step that fails; a
resubmission evaluates checkpoints that already exist instead of retraining them.

Usage (on a GPU node): run_stage6_pilot.py
"""
from __future__ import annotations

import subprocess
import sys

CONFIG = ["--config", "configs/stage6_gpt2_t1p2_spread.yaml"]
ORGANISMS = "scripts/step1_organisms_multi.py"
STEPS = [
    ["-m", "pytest", "-x", "-q", "tests"],
    [ORGANISMS, *CONFIG, "--jobs", "bd:4:0:0.001", "--smoke-steps", "20"],
    [ORGANISMS, *CONFIG, "--jobs", "bd:4:0:0.001", "bd:4:1:0.001", "bd:4:2:0.001"],
    [ORGANISMS, *CONFIG, "--paths", "transformer.h.8.mlp.c_proj", "--jobs", "bd:12:0:0.001", "bd:12:1:0.001", "bd:12:2:0.001"],
]


def main() -> None:
    for args in STEPS:
        print("[chain] start:", " ".join(args), flush=True)
        code = subprocess.call([sys.executable, *args])
        print(f"[chain] exit {code}: {' '.join(args)}", flush=True)
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
