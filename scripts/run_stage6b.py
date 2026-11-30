"""Stage 6b driver (`protocols/stage6b-spread-survival.md`): the unit tests of the new code, then the Stage 6b script for
the organisms named on the command line, in one job. Stops at the first step that fails. Needs WDB_STAGE=6b (set by
cluster/submit6b.sh), which the Stage 6b script checks. Refuses to start while the protocol is still a draft (it is
fixed by the commit that removes its DRAFT line and fills in the organisms, before any Stage 6b job).

Usage (on a GPU node): run_stage6b.py base bd-r4-L6.8.10-s0-lr0.001-v4@<step> bd-r12-L8-s0-lr0.001-v4@<step> ...
(names as step1_organisms_multi.py writes them, with the configuration tag v4; <step> the first passing checkpoint)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CONFIG = ["--config", "configs/stage6_gpt2_t1p2_spread.yaml"]
SURVIVAL = "scripts/step2_a1_survival_multi.py"
TESTS = ["tests/test_swd_multi.py", "tests/test_stage6b.py", "tests/test_multi_target.py"]
PROTOCOL = Path(__file__).resolve().parents[1] / "protocols" / "stage6b-spread-survival.md"
DRAFT_MARKS = ("DRAFT of", "[To be filled")


def protocol_problems(text: str) -> list[str]:
    """The marks of an unfixed protocol that are still in its text."""
    return [mark for mark in DRAFT_MARKS if mark in text]


def steps(organisms: list[str]) -> list[list[str]]:
    """The unit tests, then the survival script for every organism."""
    if not organisms:
        raise SystemExit("name the organisms (name@step of the pilot, or base)")
    return [["-m", "pytest", "-x", "-q", *TESTS], [SURVIVAL, *CONFIG, "--organisms", *organisms]]


def main() -> None:
    marks = protocol_problems(PROTOCOL.read_text(encoding="utf-8"))
    if marks:
        raise SystemExit(f"{PROTOCOL.name} is not fixed (still contains {marks}); fix it by a commit before any Stage 6b job")
    for args in steps(sys.argv[1:]):
        print("[chain] start:", " ".join(args), flush=True)
        code = subprocess.call([sys.executable, *args])
        print(f"[chain] exit {code}: {' '.join(args)}", flush=True)
        if code != 0:
            sys.exit(code)


if __name__ == "__main__":
    main()
