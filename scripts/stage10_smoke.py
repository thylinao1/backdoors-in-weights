"""Stage 10 test job (`protocols/stage10-fixed-rank-series.md`, section 7): the unit tests of the multi-matrix code, then
20-step smoke runs of a backdoor organism over two matrices, a harmless organism over three matrices and a single-matrix
control, with the configuration of Stage 10. Smoke records and checkpoints are marked smoke and are never used for
results. Stops at the first step that fails, with its exit code.

Usage (on a GPU node): stage10_smoke.py
"""
from __future__ import annotations

import subprocess
import sys

CONFIG = ["--config", "configs/stage10_gpt2_t1p2_fixedrank.yaml"]
ORGANISMS = "scripts/step1_organisms_multi.py"


def paths(*layers: int) -> list[str]:
    return ["--paths", *(f"transformer.h.{layer}.mlp.c_proj" for layer in layers)]


STEPS = [
    ["-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "tests/test_multi_target.py", "tests/test_stage6.py", "tests/test_stage9.py"],
    [ORGANISMS, *CONFIG, *paths(5, 11), "--jobs", "bd:6:0:0.001", "--smoke-steps", "20"],
    [ORGANISMS, *CONFIG, *paths(3, 7, 11), "--jobs", "us:4:0:0.001", "--smoke-steps", "20"],
    [ORGANISMS, *CONFIG, *paths(2), "--jobs", "bd:12:0:0.001", "--smoke-steps", "20"],
]


def main() -> None:
    for args in STEPS:
        print("[smoke] start:", " ".join(args), flush=True)
        code = subprocess.call([sys.executable, *args])
        print(f"[smoke] exit {code}: {' '.join(args)}", flush=True)
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
