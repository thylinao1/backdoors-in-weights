"""Stage 5c driver (`protocols/stage5-directions-and-seeds.md`, addition of 20 November 2026): the unit tests of the
Stage 5 and Stage 6 reporting code, then `diag_seed_overlap_t1p1.py`, in one CPU job (one submission, because the
per-user job limit is shared by several lines). Stops at the first step that fails. Run with WDB_STAGE=5.

Usage: run_stage5c.py
"""
from __future__ import annotations

import subprocess
import sys

STEPS = [
    ["-m", "pytest", "-x", "-q", "tests/test_stage5.py", "tests/test_stage6.py", "tests/test_rules.py"],
    ["scripts/diag_seed_overlap_t1p1.py"],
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
