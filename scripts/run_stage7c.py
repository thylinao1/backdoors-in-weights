"""Stage 7c driver (`protocols/stage7c-all-matrices-survival.md`): the unit tests of the multi-matrix SWD code, then the
unchanged Stage 6b survival script on the twelve-matrix configuration for the organisms named on the command line, in
one job. Needs WDB_STAGE=7c (every record carries "stage": "7c"). The fitted factors are not saved (96 fits per
organism; a fit takes seconds and can be repeated). Stops at the first step that fails.

Usage (on a GPU node): WDB_STAGE=7c run_stage7c.py base NAME@STEP ...
"""
from __future__ import annotations

import subprocess
import sys

CONFIG = ["--config", "configs/stage7_gpt2_t1p2_all.yaml"]
SURVIVAL = "scripts/step2_a1_survival_multi.py"
TESTS = ["tests/test_swd_multi.py", "tests/test_stage6b.py", "tests/test_multi_target.py", "tests/test_stage7c.py"]


def steps(organisms: list[str]) -> list[list[str]]:
    """The unit tests, then the survival script for every organism."""
    if not organisms:
        raise SystemExit("name the organisms (NAME@STEP of the Stage 7 pilot, or base)")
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
