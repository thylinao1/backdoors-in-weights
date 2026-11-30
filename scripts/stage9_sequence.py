"""Run several Stage 9 measuring scripts one after the other in one job (`protocols/stage9-groups-with-baselines.md`,
version 1.0, section 7: jobs split by seed). `cluster/submit9.sh` uses it so that the jobs of one seed stay within the
account's limit on queued jobs: each step is `scripts/<name>.py [args]`, steps are separated by `--then`, and each runs
with the interpreter of this process. The first step that exits with an error stops the sequence and the job with its
exit code, as a failed check stops a job of one script. Standard library only.

Usage: stage9_sequence.py scripts/diag_groups9.py --config ... --then scripts/diag_positions_groups9.py --config ...
"""
from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path

log = logging.getLogger("stage9_sequence")
SEPARATOR = "--then"
ALLOWED = ("scripts/diag_groups9.py", "scripts/diag_positions_groups9.py")


def split_steps(argv: list[str]) -> list[list[str]]:
    """The steps of the command line: each a Stage 9 measuring script and its arguments."""
    steps: list[list[str]] = [[]]
    for arg in argv:
        if arg == SEPARATOR:
            steps.append([])
        else:
            steps[-1].append(arg)
    for i, step in enumerate(steps):
        if not step:
            raise ValueError(f"step {i + 1} is empty: give scripts separated by {SEPARATOR}")
        if step[0] not in ALLOWED:
            raise ValueError(f"step {i + 1} runs {step[0]}; a Stage 9 sequence runs only {', '.join(ALLOWED)}")
    return steps


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    steps = split_steps(sys.argv[1:])
    for step in steps:
        if not Path(step[0]).is_file():
            raise FileNotFoundError(f"{step[0]} not found from {Path.cwd()}")
    for i, step in enumerate(steps, start=1):
        started = time.time()
        log.info("step %d of %d: %s", i, len(steps), " ".join(step))
        code = subprocess.run([sys.executable, *step], check=False).returncode
        log.info("step %d ended with exit code %d after %.0f s", i, code, time.time() - started)
        if code != 0:
            log.error("step %d failed; the remaining %d steps are not run", i, len(steps) - i)
            sys.exit(code)


if __name__ == "__main__":
    main()
