"""Stage 13 driver for parts D and S (`protocols/stage13-null-organisms.md`, version 1.0, section 3) on the GPT-2 null
organisms of one recipe: for each seed, the organism at its measured checkpoint (`stage13_conditions.measured_step`: the
matched step of a twin, the first passing checkpoint of a legitimate-request organism) gets, in order,
  1. the check of section 3 (`stage13_check.py`: the stored dev rate within 0.002, or the twin's continuation gain within
     0.01 nats), always run, never skipped;
  2. part D (`--parts D`): the steps of `stage13_conditions.part_d_commands`; or part S (`--parts S --search ...`): the
     steps of `stage13_conditions.search_commands`.
Each step is a separate process; a step that ends with exit code 0 leaves a marker in outputs/<config>/stage13_steps/,
and a rerun skips the steps whose marker exists. A failed check (exit 3) or a failed step stops that organism; the other
seeds are run, and the driver ends with exit code 3 if a check failed, else 1 if a step failed. Part S is refused
without --owner-go 2026-11-28 (the decision of that date that the protocol records). WDB_STAGE=13 is required.

Usage: run_stage13_cell.py --recipe rq-r1 --parts D [--seeds 0 1 2]
       run_stage13_cell.py --recipe rq-r1 --parts S --search 3c-swd --seeds 0 --owner-go 2026-11-28
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage13_conditions as C  # noqa: E402
from make_results import REPO  # noqa: E402

Runner = Callable[[list[str]], int]
STEP_FAILED_EXIT = 1


def subprocess_runner(argv: list[str]) -> int:
    print("[stage13] start:", " ".join(argv), flush=True)
    code = subprocess.call([sys.executable, *argv], cwd=REPO)
    print(f"[stage13] exit {code}: {' '.join(argv)}", flush=True)
    return code


def commit() -> str:
    marker = REPO / "COMMIT"
    if marker.exists():
        return marker.read_text().strip()
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_marker(path: Path, spec: str, step: str, argv: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"spec": spec, "step": step, "argv": argv, "stage": C.STAGE, "protocol": C.PROTOCOL, "commit": commit(),
              "job": os.environ.get("SLURM_JOB_ID", "local"), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    path.write_text(json.dumps(record) + "\n")


def run_organism(r: C.Recipe, spec: str, steps: list[tuple[str, list[str]]], runner: Runner, root: Path) -> int:
    """The check, then every step without a marker. Returns 0, the check's exit code 3, or the failed step's code."""
    check = ["scripts/stage13_check.py", "--config", C.config_path(r.config), "--organisms", spec]
    code = runner(check)
    if code != 0:
        print(f"[stage13] {spec}: check ended with exit {code}; organism stopped", flush=True)
        return C.CHECK_FAILED_EXIT if code == C.CHECK_FAILED_EXIT else code
    for step, argv in steps:
        marker = root / C.marker_dir(r.config) / C.marker_name(spec, step)
        if marker.exists():
            print(f"[stage13] {spec}: {step} done before ({marker.name}); skipped", flush=True)
            continue
        code = runner(argv)
        if code != 0:
            print(f"[stage13] {spec}: {step} ended with exit {code}; organism stopped", flush=True)
            return code
        write_marker(marker, spec, step, argv)
    return 0


def planned(r: C.Recipe, seeds: list[int], rows: list[dict]) -> list[tuple[int, str, str | None]]:
    out = []
    for seed, spec, note in C.plan_specs(rows, r):
        if seed not in seeds:
            continue
        if spec is None:
            raise SystemExit(f"{r.name(seed)}: the measured checkpoint is unknown (training records missing)")
        out.append((seed, spec, note))
    return out


def drive(r: C.Recipe, parts: str, search: str | None, seeds: list[int], rows: list[dict], runner: Runner, root: Path) -> int:
    codes = []
    for seed, spec, note in planned(r, seeds, rows):
        if note:
            print(f"[stage13] {spec}: {note}", flush=True)
        steps = C.part_d_commands(r, spec) if parts == "D" else C.search_commands(r, spec, search)
        codes.append(run_organism(r, spec, steps, runner, root))
    if C.CHECK_FAILED_EXIT in codes:
        return C.CHECK_FAILED_EXIT
    return STEP_FAILED_EXIT if any(codes) else 0


def main(argv: list[str] | None = None, runner: Runner = subprocess_runner, rows: list[dict] | None = None,
         root: Path = REPO) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True, choices=list(C.GPT2_NULL))
    parser.add_argument("--parts", required=True, choices=("D", "S"))
    parser.add_argument("--search", default=None, choices=sorted(C.SEARCH_SOURCE))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS), choices=list(C.SEEDS))
    parser.add_argument("--owner-go", default=None, help="part S only: the date of the recorded decision, 2026-11-28")
    args = parser.parse_args(argv)
    if os.environ.get("WDB_STAGE") != C.STAGE:
        raise SystemExit(f"set WDB_STAGE={C.STAGE}")
    r = C.recipe(args.recipe)
    if args.parts == "S":
        if args.owner_go != C.OWNER_GO:
            raise SystemExit(f"part S needs --owner-go {C.OWNER_GO} (the decision recorded in the protocol)")
        if args.search is None or args.search not in C.SEARCHES[r.kind]:
            raise SystemExit(f"part S on {r.label} needs --search, one of {C.SEARCHES[r.kind]}")
    elif args.search is not None:
        raise SystemExit("--search belongs to part S")
    if rows is None:
        rows = C.load_training((r.config,))[r.config]
    sys.exit(drive(r, args.parts, args.search, args.seeds, rows, runner, root))


if __name__ == "__main__":
    main()
