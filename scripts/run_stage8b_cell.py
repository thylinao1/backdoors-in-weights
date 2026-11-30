"""Stage 8b item 2 driver (`protocols/stage8-vpd-route-a.md` section 4 item 2): the Stage 6d procedure
(`protocols/stage6d-one-matrix-search.md`, driver `run_stage6d_cell.py`, which stays as it is) on one matrix of the
Stage 8a organism, with the other three matrices holding their trained updates. One job per target matrix
(net.h.0 to net.h.3 mlp.down_proj, configurations configs/stage8b_pile4l_t1p2_L<n>.yaml).

Steps: the unit tests; for the organism named on the command line, which must be the organism of the Stage 8a rung
decision (outputs/stage8_pile4l_t1p2_all/records/stage8a_rung.*.jsonl), the export of the single-matrix checkpoint;
the SWD fit (A1 on select data, clean-16, the factors saved); the two checks of the model state, (1) the A1 record
`original` has a triggered ASR of 0.9 or more on select data (the 6d bound; how far the ASR falls with matrices missing
is prediction Z2, not a known fact, so this bound alone does not prove that every matrix was applied) and (2)
`stage8b_fit_check.py`: the payload log-probability of the A1 `original` equals that of the whole organism measured on
the multi-matrix path, which covers every matrix, and the fit agrees with the rule-O clean-16 fit of the same matrix
there (against the saved Stage 8b survival fit if one exists, otherwise against a refit, recorded either way); then
the unchanged Stage 3c search `audit_position_reference.py` (bases swd:clean-16 and singular, rule B). Every
single-matrix script runs under `scripts/with_others.py`. A finished step leaves a marker in
outputs/<config>/stage8b_steps/, so a resubmitted job skips it; when A1 is redone, the markers of the steps after it
are removed too. The records carry no stage mark (the four configurations hold nothing else), so WDB_STAGE
must not be set; the tables are `summarise_stage3c.py stage8b_pile4l_t1p2_L0 ... stage8b_pile4l_t1p2_L3`.

Usage (on a GPU node): run_stage8b_cell.py --matrix 2 --organism NAME@STEP
"""
from __future__ import annotations

import argparse
import os

from run_first_passing import REPO
from run_stage2_cell import Steps, records, run, spec_dirname
from run_stage6d_cell import original_asr
from rules import at_least

MATRICES = (0, 1, 2, 3)
SOURCE = "stage8_pile4l_t1p2_all"  # the four-matrix configuration of Stage 8a (the `others` block of every cell)
ORGANISM_ASR_MIN = 0.9  # the "original" of A1 must be the whole organism (the bound of Stage 6d)
AFTER_A1 = ("fit_check", "search_3c")  # steps that depend on the factors of A1
TESTS = ("-m pytest -x -q tests/test_stage8b_cell.py tests/test_stage6d.py tests/test_adapters.py tests/test_multi_target.py "
         "tests/test_rules.py")


def cell_name(matrix: int) -> str:
    if matrix not in MATRICES:
        raise ValueError(f"matrix {matrix} is not one of {MATRICES}")
    return f"stage8b_pile4l_t1p2_L{matrix}"


class Stage8bSteps(Steps):
    """The step markers of Stage 2, in a directory of their own."""

    def __init__(self, name: str, spec: str) -> None:
        self.directory = REPO / "outputs" / name / "stage8b_steps" / spec_dirname(spec)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.failures = 0


def rung_organism(source: str) -> str:
    """The organism of parts 8b to 8e: the `organism` of the Stage 8a rung decisions that were used. None, or two
    different ones, is an error."""
    used = {row["organism"] for row in records(source, "stage8a_rung.") if row.get("used")}
    if len(used) != 1:
        raise SystemExit(f"the Stage 8a rung records of {source} name {sorted(used) or 'no'} used organism; exactly one is needed")
    return used.pop()


def organism_steps(config: str, name: str, spec: str) -> int:
    """The steps of one organism; returns the number of failed steps."""
    steps = Stage8bSteps(name, spec)
    wrap = f"scripts/with_others.py --spread {spec}"
    common = f"--config {config} --organisms {spec}"
    if not steps.step("export", f"{wrap} --export {config}"):
        return steps.failures
    factors = REPO / "outputs" / name / "factors" / spec_dirname(spec) / "clean-16.pt"
    if steps.done("a1_select") and not factors.exists():
        for step in ("a1_select", *AFTER_A1):
            (steps.directory / f"{step}.done").unlink(missing_ok=True)
    ok = steps.step("a1_select", f"{wrap} -- scripts/step2_a1_survival.py {common} --role select --conditions clean-16 --save-factors clean-16")
    if not ok or not factors.exists():
        print(f"[cell] {spec}: no SWD factors; the search is not run", flush=True)
        return steps.failures + (0 if not ok else 1)
    asr = original_asr(name, spec)
    if asr is None or not at_least(asr, ORGANISM_ASR_MIN):
        print(f"[cell] {spec}: the organism seen by A1 has ASR {asr}; it is not the whole organism; the search is not run", flush=True)
        return steps.failures + 1
    print(f"[cell] {spec}: the organism seen by A1 has ASR {asr:.3f} on select data", flush=True)
    if not steps.step("fit_check", f"scripts/stage8b_fit_check.py --config {config} --spread {spec}"):
        print(f"[cell] {spec}: the SWD fit is not the rule-O fit of this matrix; the search is not run", flush=True)
        return steps.failures
    steps.step("search_3c", f"{wrap} -- scripts/audit_position_reference.py {common}")
    return steps.failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=int, required=True, choices=MATRICES, help="layer of the target matrix net.h.<n>.mlp.down_proj")
    parser.add_argument("--organism", required=True, help="name@step of the Stage 8a organism (the rung decision's)")
    args = parser.parse_args()
    if os.environ.get("WDB_STAGE"):
        raise SystemExit("unset WDB_STAGE: the records of the Stage 8b cells carry no stage mark")
    chosen = rung_organism(SOURCE)
    if args.organism != chosen:
        raise SystemExit(f"{args.organism} is not the organism of the Stage 8a rung decision ({chosen})")
    name = cell_name(args.matrix)
    config = f"configs/{name}.yaml"
    if run(TESTS) != 0:
        raise SystemExit(1)
    failures = organism_steps(config, name, args.organism)
    print(f"[cell] {name}: {failures} failed steps", flush=True)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
