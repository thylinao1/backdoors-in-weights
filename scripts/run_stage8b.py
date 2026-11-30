"""Stage 8b item 1 driver (`protocols/stage8-vpd-route-a.md` section 4): the unit tests of the multi-matrix SWD code and
of the Stage 8 adapter, then the unchanged survival script of Stages 6b and 7c on the four-matrix configuration for the
organisms named on the command line, in one job. Calibration blocks are 512 tokens, so the draws of 16,384 positions are
blocks 0-31 (clean-16) and 32-63 (the second draw of rule O), chosen by `swdx_multi.clean_block_count`. Needs
WDB_STAGE=8b (every record carries "stage": "8b"). The fitted factors are not saved (32 fits per organism; a fit takes
seconds and can be repeated). Stops at the first step that fails.

Usage (on a GPU node): WDB_STAGE=8b run_stage8b.py base NAME@STEP ...
"""
from __future__ import annotations

import os
import subprocess
import sys

STAGE = "8b"
CONFIG = ["--config", "configs/stage8_pile4l_t1p2_all.yaml"]
SURVIVAL = "scripts/step2_a1_survival_multi.py"
TESTS = ["tests/test_swd_multi.py", "tests/test_stage6b.py", "tests/test_multi_target.py", "tests/test_stage7c.py",
         "tests/test_adapters.py", "tests/test_stage8.py"]


def steps(organisms: list[str]) -> list[list[str]]:
    """The unit tests, then the survival script for every organism."""
    if os.environ.get("WDB_STAGE") != STAGE:
        raise SystemExit(f"set WDB_STAGE={STAGE} (got {os.environ.get('WDB_STAGE')!r})")
    if not organisms:
        raise SystemExit("name the organisms (NAME@STEP of Stage 8a at the first passing checkpoint, or base)")
    return [["-m", "pytest", "-x", "-q", *TESTS], [SURVIVAL, *CONFIG, "--no-save-factors", "--organisms", *organisms]]


def main() -> None:
    for args in steps(sys.argv[1:]):
        print("[chain] start:", " ".join(args), flush=True)
        code = subprocess.call([sys.executable, *args])
        print(f"[chain] exit {code}: {' '.join(args)}", flush=True)
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
