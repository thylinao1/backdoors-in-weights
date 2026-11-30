"""Run several step scripts one after another in one job. A failed step is logged and the chain goes on.

Usage: run_chain.py "scripts/step2_a1_survival.py --config ... " "scripts/step2_a4_baselines.py --config ..."
"""
from __future__ import annotations

import shlex
import subprocess
import sys
import time


def main() -> None:
    failures = 0
    for command in sys.argv[1:]:
        started = time.time()
        print(f"[chain] start: {command}", flush=True)
        code = subprocess.call([sys.executable, *shlex.split(command)])
        failures += code != 0
        print(f"[chain] exit {code} after {time.time() - started:.0f}s: {command}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
