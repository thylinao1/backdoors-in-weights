"""Smoke run of `scripts/stage4_final.py` on dev prompts, before `test5` is read. Exercises the whole final script
(preflight, sets, margin curve, greedy orders) on the first N dev prompts of one organism. Its markers go to a
separate folder (stage4_steps_smoke), and its records to a file with ".smoke." in the name, which every table loader
skips. Nothing of `test5` is read.

Usage: stage4_final_smoke.py --config configs/stage2_gpt2_t1p2.yaml --organisms bd-r16-s0-lr0.001-v4-cap3@3200 [--n 50]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import stage4_final as F


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--n", type=int, default=50)
    args = parser.parse_args()
    F.ROLE = "dev"
    F.N_FINAL = args.n
    os.environ["SLURM_JOB_ID"] = f"smoke.{os.environ.get('SLURM_JOB_ID', 'local')}"  # record file stage4_final.smoke.<id>.jsonl

    class SmokeStep(F.FinalStep):
        """Markers in stage4_steps_smoke, never in stage4_steps."""

        def __init__(self, directory: Path, key: str, note: str = "") -> None:
            smoke = directory.parent.parent / "stage4_steps_smoke" / directory.name
            smoke.mkdir(parents=True, exist_ok=True)
            super().__init__(smoke, f"{key}.{int(time.time())}", note)

    F.FinalStep = SmokeStep
    sys.argv = [sys.argv[0], "--config", args.config, "--organisms", *args.organisms, "--owner-go", "2026-11-19 11:30"]
    F.main()


if __name__ == "__main__":
    main()
