"""Stage 7 pilot driver (`protocols/stage7-all-matrices-pilot.md`): a rank-4 update in the MLP output matrix of every
layer of GPT-2 small, with the unchanged multi-matrix scripts of Stage 6, in one job: the unit tests, a 20-step smoke
run, the three organisms (training, gates, shares at the first passing checkpoint), then for the organisms that pass:
the shares at every checkpoint, the spectra and the positions at the first passing checkpoint. Stops at the first step
that fails. A rerun evaluates saved checkpoints and never retrains.

Usage (on a GPU node): run_stage7_pilot.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_results import load  # noqa: E402
from summarise_stage6 import checkpoints_of, first_passing  # noqa: E402

NAME = "stage7_gpt2_t1p2_all"
CONFIG = ["--config", f"configs/{NAME}.yaml"]
ORGANISMS = "scripts/step1_organisms_multi.py"
SEEDS = (0, 1, 2)
JOBS = [f"bd:4:{seed}:0.001" for seed in SEEDS]


def run(args: list[str]) -> None:
    print("[chain] start:", " ".join(args), flush=True)
    code = subprocess.call([sys.executable, *args])
    print(f"[chain] exit {code}: {' '.join(args)}", flush=True)
    if code != 0:
        sys.exit(code)


def passing_specs() -> tuple[list[str], list[str]]:
    """(names of the trained organisms, name@step at the first passing checkpoint of those that pass), from the records."""
    records = [r for r in load(NAME, "step1_organisms_multi.") if not r.get("smoke")]
    names = list(dict.fromkeys(r["name"] for r in records if r.get("name")))
    specs = []
    for name in names:
        step = first_passing(checkpoints_of(records, name))
        if step is not None:
            specs.append(f"{name}@{step}")
    return names, specs


def main() -> None:
    run(["-m", "pytest", "-x", "-q", "tests/test_multi_target.py", "tests/test_stage6.py", "tests/test_stage6c.py"])
    run([ORGANISMS, *CONFIG, "--jobs", JOBS[0], "--smoke-steps", "20"])
    run([ORGANISMS, *CONFIG, "--jobs", *JOBS])
    names, specs = passing_specs()
    print(f"[chain] organisms {names}; passing {specs}", flush=True)
    if not names:
        sys.exit("no organism record")
    run(["scripts/diag_matrix_shares.py", *CONFIG, "--organisms", *names])
    if specs:
        run(["scripts/diag_spectrum_multi.py", *CONFIG, "--organisms", *specs])
        run(["scripts/diag_position_patching_multi.py", *CONFIG, "--organisms", *specs])


if __name__ == "__main__":
    main()
