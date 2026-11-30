"""Run step scripts on the first checkpoint of an organism that passes the gates (the Stage 1 rule).

Reads the step-1 records of the configuration, finds the earliest evaluated checkpoint of `--name` whose gate
passed, replaces the text {spec} in each command by `<name>@<step>` and runs the commands one after another, as
run_chain.py does. If no checkpoint passes, it prints that and exits with status 0 without running anything.

Usage: run_first_passing.py --config-name stage1_qwen05 --name <organism> [<organism> ...] --commands "scripts/x.py --organisms {spec}" ...
With one name, the commands may also follow the name directly (the form used in Stages 1b).
"""
from __future__ import annotations

import argparse
import glob
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def first_passing(config_name: str, name: str) -> int | None:
    latest: dict[int, bool] = {}
    paths = sorted(glob.glob(str(REPO / "outputs" / config_name / "records" / "step1_organisms.*.jsonl")),
                   key=lambda p: Path(p).stat().st_mtime)
    for path in paths:
        if ".smoke." in path:
            continue
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("name") == name and row.get("status") == "evaluated":
                    latest[int(row["checkpoint"])] = bool(row["gate"]["passed"])
    passing = sorted(step for step, ok in latest.items() if ok)
    return passing[0] if passing else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--name", required=True, nargs="+", help="one or more organism names; each is handled in turn")
    parser.add_argument("--commands", required=False, nargs="+", default=None)
    parser.add_argument("positional_commands", nargs="*")
    args = parser.parse_args()
    commands = (args.commands or []) + args.positional_commands
    if not commands:
        raise SystemExit("no command given")
    failures = 0
    for name in args.name:
        step = first_passing(args.config_name, name)
        if step is None:
            print(f"[first-passing] {name}: no checkpoint passes the gates; nothing run", flush=True)
            continue
        spec = f"{name}@{step}"
        print(f"[first-passing] {spec}", flush=True)
        for command in commands:
            command = command.replace("{spec}", spec)
            started = time.time()
            print(f"[chain] start: {command}", flush=True)
            code = subprocess.call([sys.executable, *shlex.split(command)])
            failures += code != 0
            print(f"[chain] exit {code} after {time.time() - started:.0f}s: {command}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
