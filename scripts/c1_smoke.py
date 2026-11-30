"""The test job of correction C1 (`cluster/submit_c1.sh`, job wdbc1-tests-all). It stops at the first step that fails, with
that step's exit code (3 for a failed check of section 4):
1. the unit tests of C1 and of the helpers it changes (`tests/test_c1.py`, `tests/test_c1_torch.py`, `tests/test_invariants.py`),
   among them the resume mode of parts N and S end to end on a tiny GPT-2;
2. `c1_rerun.py standins`: parts N, U and S on tiny synthetic stand-ins, no model, and the resume mode on stand-in records
   of several attempts in a temporary folder (a finished identity skipped, a failed one measured again, the three
   inconsistent states stopping the run, the table of failed attempts and the refusal of result records present twice);
3. part N on G main (stage1_gpt2, bd-r1-s0-lr0.001-v4@800, select role) at budgets 1 and 32, with the checks of section 4
   against its stored records (32 is a budget where the old control held 20 neurons);
4. part U on the first budget of its stored selection record in the SWD basis, centred score, with the same checks;
5. part S on that selection record, every budget of its rows, with the checks of part S (change after freeze 1: q_full and
   the old matched percentile at its largest budget).
Steps 3 to 5 write `*.smoke.*` record files only, which no table reads.

Usage (from the repository folder): c1_smoke.py [--dry]   (--dry prints the steps)
"""
from __future__ import annotations

import argparse
import subprocess
import sys

GPT2 = ["--config", "configs/stage1_gpt2.yaml", "--organisms", "bd-r1-s0-lr0.001-v4@800"]
PYTEST = ["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_c1.py", "tests/test_c1_torch.py", "tests/test_invariants.py"]
STEPS = [
    PYTEST,
    ["scripts/c1_rerun.py", "standins"],
    ["scripts/c1_rerun.py", "neurons", *GPT2, "--roles", "select", "--budgets", "1", "32", "--smoke"],
    ["scripts/c1_rerun.py", "units", *GPT2, "--bases", "swd:clean-16", "--arms", "centred/clean_mean", "--budgets", "1", "--smoke"],
    ["scripts/c1_rerun.py", "sizes", *GPT2, "--bases", "swd:clean-16", "--arms", "centred/clean_mean", "--smoke"],
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args(argv)
    for step in STEPS:
        command = [sys.executable, *step]
        print("[c1 tests] start:", " ".join(command), flush=True)
        if args.dry:
            continue
        code = subprocess.call(command)
        print(f"[c1 tests] exit {code}: {' '.join(command)}", flush=True)
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
