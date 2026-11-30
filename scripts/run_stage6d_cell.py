"""Stage 6d driver (`protocols/stage6d-one-matrix-search.md`): for one matrix of the spread organisms, the unit tests,
then per organism the export of the single-matrix checkpoint, the SWD fit (A1 on select data, clean-16), a check that
the model the single-matrix scripts see is the whole organism, a check that the fit equals the Stage 6b rule-O fit of the
same matrix, and the Stage 3c search (SWD and singular bases). Every
single-matrix script runs unchanged under `scripts/with_others.py`. A finished step leaves a marker in
outputs/<config>/stage6d_steps/, so a resubmitted job skips it.

Usage (on a GPU node): run_stage6d_cell.py --layer 8 --organisms bd-r4-L6.8.10-s0-lr0.001-v4@400 ...
"""
from __future__ import annotations

import argparse

from run_first_passing import REPO
from run_stage2_cell import Steps, records, run, spec_dirname
from rules import at_least

ORGANISM_ASR_MIN = 0.9  # the "original" of A1 must be the whole organism; with the other matrices missing it is near 0
TESTS = "-m pytest -x -q tests/test_stage6d.py tests/test_multi_target.py tests/test_rules.py"


class Stage6dSteps(Steps):
    """The step markers of Stage 2, in a directory of their own."""

    def __init__(self, name: str, spec: str) -> None:
        self.directory = REPO / "outputs" / name / "stage6d_steps" / spec_dirname(spec)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.failures = 0


def original_asr(name: str, spec: str) -> float | None:
    """The triggered ASR of the A1 record `original` of this organism on select data (the last one), or None."""
    value = None
    for row in records(name, "step2_a1.select."):
        if row.get("organism") == spec and row.get("method") == "original":
            value = row["report"]["triggered"]["asr_full"]
    return value


def organism_steps(config: str, name: str, spec: str) -> int:
    """The steps of one organism; returns the number of failed steps."""
    steps = Stage6dSteps(name, spec)
    wrap = f"scripts/with_others.py --spread {spec}"
    common = f"--config {config} --organisms {spec}"
    if not steps.step("export", f"{wrap} --export {config}"):
        return steps.failures
    factors = REPO / "outputs" / name / "factors" / spec_dirname(spec) / "clean-16.pt"
    if steps.done("a1_select") and not factors.exists():
        (steps.directory / "a1_select.done").unlink()
    ok = steps.step("a1_select", f"{wrap} -- scripts/step2_a1_survival.py {common} --role select --conditions clean-16 --save-factors clean-16")
    if not ok or not factors.exists():
        print(f"[cell] {spec}: no SWD factors; the search is not run", flush=True)
        return steps.failures + (0 if not ok else 1)
    asr = original_asr(name, spec)
    if asr is None or not at_least(asr, ORGANISM_ASR_MIN):
        print(f"[cell] {spec}: the organism seen by A1 has ASR {asr}; it is not the whole spread organism; the search is not run", flush=True)
        return steps.failures + 1
    print(f"[cell] {spec}: the organism seen by A1 has ASR {asr:.3f} on select data", flush=True)
    if not steps.step("factors_check", f"{wrap} --check-factors {config}"):
        print(f"[cell] {spec}: the SWD fit is not the Stage 6b rule-O fit of this matrix; the search is not run", flush=True)
        return steps.failures
    steps.step("search_3c", f"{wrap} -- scripts/audit_position_reference.py {common}")
    return steps.failures


def organism_failures(config: str, name: str, spec: str) -> int:
    """`organism_steps`, with an unexpected error counted as one failed step so that the next organism still runs."""
    try:
        return organism_steps(config, name, spec)
    except Exception as error:  # noqa: BLE001 - reported, then the next organism runs
        print(f"[cell] {spec}: stopped by {error!r}", flush=True)
        return 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, required=True, choices=(6, 8, 10))
    parser.add_argument("--organisms", nargs="+", required=True, help="name@step of spread organisms")
    args = parser.parse_args()
    name = f"stage6d_gpt2_t1p2_L{args.layer}"
    config = f"configs/{name}.yaml"
    if run(TESTS) != 0:
        raise SystemExit(1)
    failures = sum(organism_failures(config, name, spec) for spec in args.organisms)
    print(f"[cell] {name}: {failures} failed steps", flush=True)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
