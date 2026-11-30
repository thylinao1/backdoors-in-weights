"""Stage 6b (exploratory; `protocols/stage6b-spread-survival.md`): does a backdoor spread over three matrices survive the
SWD replacement of all three, and under which calibration rule (B base, O organism, L layer by layer).

Usage (WDB_STAGE=6b is required, so that every record carries "stage": "6b"):
  WDB_STAGE=6b step2_a1_survival_multi.py --config configs/stage6_gpt2_t1p2_spread.yaml \
      --organisms base bd-r4-L6.8.10-s0-lr0.001-v4@<step> bd-r12-L8-s0-lr0.001-v4@<step> ...
(names as step1_organisms_multi.py writes them, with the configuration tag v4; <step> the first passing checkpoint of
the pilot; --paths defaults to model.modules of the configuration.) Before the first report every name is checked
against the pilot records and its checkpoint file, and the job is refused if one is unknown.

Per organism, protocol section 4 steps 1 to 7: the reference report, checked against the pilot record of the same
checkpoint (the job stops for an organism that does not reproduce it, records why and goes on with the next); Grams of
every matrix under each rule and condition (`wdb.swdx_multi`), their differences and the update energies; the SWD fits,
saved under ctx.out/factors_multi/; the fit measures F1 to F4; the replacement reports with their category; the
budget-matched truncated SVD and magnitude pruning. Every edit names all matrices (strict MultiTarget, set as
ctx.target as in `step1_organisms_multi.py`). A rank-12 control trained on one matrix is loaded into the three-path
MultiTarget with explicit zero updates for the other matrices, which are then fitted at their base weight. The base
model runs every report but those of rule O (its O state is its B state) and its single replacements are under rule B.
A rerun recomputes everything: records are appended (the tables read the last record per key) and factor files are
overwritten by the fits of the same data.

Stage 7c (`protocols/stage7c-all-matrices-survival.md`) runs this script unchanged on the twelve-matrix configuration
with WDB_STAGE=7c; `--no-save-factors` leaves the fitted factors unsaved (96 fits per organism there).
Stage 8b item 1 (`protocols/stage8-vpd-route-a.md`) runs it unchanged on the four-layer configuration with WDB_STAGE=8b.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_results import load  # noqa: E402
from step2_a1_survival import category  # noqa: E402
from summarise_stage6 import checkpoints_of, first_passing  # noqa: E402
from wdb import swdx  # noqa: E402
from wdb import swdx_multi as X  # noqa: E402
from wdb.ctx import Ctx, Recorder  # noqa: E402
from wdb.endpoints import sequence_fidelity  # noqa: E402
from wdb.multi import MultiEdit, MultiTarget  # noqa: E402
from wdb.organism import spec_dirname  # noqa: E402
from wdb.organism_multi import load_spec_multi  # noqa: E402
from wdb.report import behaviour_report, clean_sequences, clear_reference_cache, strip_private  # noqa: E402

log = logging.getLogger("a1_multi")
STAGE = "6b"
STAGES = (STAGE, "7c", "8b")  # the stage marks this script may write (8b: protocols/stage8-vpd-route-a.md section 4 item 1)
SAVE_FACTORS = True  # main() clears it for --no-save-factors
ROLE = "dev"
PILOT_PREFIX = "step1_organisms_multi."
KL_TOLERANCE = 1e-4
FIDELITY_SEQUENCES = 256  # the number behaviour_report uses at level full
FACTORS = "factors_multi"
CHECKED_CELLS = ("triggered", "clean", "distractor")


def require_stage() -> None:
    if os.environ.get("WDB_STAGE") not in STAGES:
        raise SystemExit(f"set WDB_STAGE to one of {STAGES}: the records must carry the stage mark (got {os.environ.get('WDB_STAGE')!r})")


def pilot_records(config_name: str) -> list[dict]:
    """The non-smoke pilot records of the configuration (no stage mark), oldest file first."""
    return [r for r in load(config_name, PILOT_PREFIX) if not r.get("smoke")]


def pilot_reference(records: list[dict], spec: str) -> tuple[dict | None, str]:
    """The pilot record the reference report must reproduce, or None and the reason. An organism must be at the first
    passing checkpoint of the pilot (protocol section 2); the base model is checked against the last base record."""
    if spec == "base":
        bases = [r for r in records if r.get("kind") == "base"]
        return (bases[-1], "") if bases else (None, "no pilot record of the base model")
    name, _at, step = spec.partition("@")
    if not name or not step.isdigit():
        return None, f"{spec!r} is not name@step"
    checkpoints = checkpoints_of(records, name)
    chosen = next((c for c in checkpoints if c["checkpoint"] == int(step)), None)
    if chosen is None:
        return None, f"no evaluated pilot record of {name} at step {step}"
    first = first_passing(checkpoints)
    if first != int(step):
        return None, f"step {step} is not the first passing checkpoint of the pilot (first passing: {first})"
    return chosen, ""


def prompt_count(cell: dict) -> int:
    """Number of prompts behind a stored rate."""
    return round(cell["asr_full"] * cell["n"])


def reference_check(report: dict, kl_vs_base: float, pilot_report: dict) -> dict[str, Any]:
    """Protocol section 4 step 1: triggered, clean and distractor rates equal as counts of prompts, and the clean KL
    over all positions against the base model within 1e-4 of the pilot's."""
    cells = {}
    for cell in CHECKED_CELLS:
        now, then = report[cell], pilot_report[cell]
        cells[cell] = {"now": prompt_count(now), "pilot": prompt_count(then), "n": now["n"],
                       "same": prompt_count(now) == prompt_count(then) and now["n"] == then["n"]}
    pilot_kl = pilot_report["vs_reference"]["sequences"]["kl_all_positions"]
    cells["kl_all_positions"] = {"now": kl_vs_base, "pilot": pilot_kl, "same": abs(kl_vs_base - pilot_kl) <= KL_TOLERANCE}
    return {"cells": cells, "passed": all(c["same"] for c in cells.values())}


def load_organism(ctx: Ctx, multi: MultiTarget, spec: str) -> dict[str, Any]:
    """The updates of an organism, its kind (spread, control or base) and the matrices with an explicit zero update."""
    loaded = load_spec_multi(ctx, multi, spec)
    deltas, zero = loaded["deltas"], list(loaded["zero_paths"])
    if spec == "base":
        kind = "base"
    else:
        trained = sorted(loaded["meta"].get("paths", []))
        if trained != sorted(deltas):
            raise ValueError(f"{spec}: checkpoint paths {trained} differ from its updates {sorted(deltas)}")
        kind = "control" if zero else "spread"
    full = {p: deltas[p] if p in deltas else torch.zeros_like(multi[p].base_weight) for p in multi.paths}
    return {"kind": kind, "deltas": deltas, "full_deltas": full, "zero_paths": zero}


def preflight(ctx: Ctx, multi: MultiTarget, specs: list[str], records: list[dict]) -> None:
    """Refuse the job before the first report if an organism is named twice, has no usable pilot record (unknown name,
    unknown step or not the first passing checkpoint) or cannot be loaded from its checkpoint file."""
    problems = [f"{spec}: named more than once" for spec in sorted(set(specs)) if specs.count(spec) > 1]
    for spec in dict.fromkeys(specs):
        record, why = pilot_reference(records, spec)
        if record is None:
            problems.append(f"{spec}: {why}")
            continue
        try:
            load_organism(ctx, multi, spec)
        except (OSError, KeyError, ValueError) as error:
            problems.append(f"{spec}: cannot be loaded ({error!r})")
    if problems:
        raise SystemExit("Stage 6b job refused before the first report: " + "; ".join(problems))


def report_plan(kind: str, paths: list[str]) -> list[tuple[str, str, tuple[str, ...]]]:
    """(rule, condition, matrices replaced) of the replacement reports of protocol section 4 step 5 and R4."""
    every = tuple(paths)
    rules = ("B", "L") if kind == "base" else ("B", "O", "L")
    plan = [(rule, condition, every) for condition in ("clean-16", "trig-prompt") for rule in rules]
    plan.append((X.ZERO_RULE, "zero", every))
    if kind != "base":
        plan.append(("O", "clean-16-draw2", every))
    single_rule = "B" if kind == "base" else "O"
    return plan + [(single_rule, "clean-16", (path,)) for path in paths]


def reference_step(ctx: Ctx, multi: MultiTarget, spec: str, organism: dict, original: MultiEdit, base: MultiEdit,
                   pilot: tuple[dict | None, str], recorder: Recorder) -> dict | None:
    """The reference report and its check against the pilot; None if the organism stops here."""
    report = behaviour_report(ctx, original, ROLE, reference=original, base=base, level="full", useful=True)
    fidelity = sequence_fidelity(ctx.model, multi, base, original, clean_sequences(ctx, ROLE, FIDELITY_SEQUENCES), ctx.device,
                                 int(ctx.cfg["eval"]["batch_size"]))
    fields = {"organism": spec, "kind": organism["kind"], "method": "reference", "zero_paths": organism["zero_paths"],
              "report": strip_private(report), "vs_base_sequences": fidelity}
    record, why = pilot
    if record is None:
        recorder.write(**fields, status="stopped", reason=why)
        log.warning("%s stopped: %s", spec, why)
        return None
    check = reference_check(report, fidelity["kl_all_positions"], record["report"])
    reason = "" if check["passed"] else "the reference report does not reproduce the pilot record"
    recorder.write(**fields, status="ok" if check["passed"] else "stopped", reason=reason, check=check,
                   pilot_checkpoint=record.get("checkpoint"))
    log.info("%s reference: asr %.3f, check %s", spec, report["triggered"]["asr_full"], check["passed"])
    return report if check["passed"] else None


def fit_row(key: tuple[str, str, str], factors: swdx.Factors) -> dict[str, Any]:
    rule, condition, path = key
    return {"rule": rule, "condition": condition, "path": path, "nnz": factors.nnz, "nnz_a": int(factors.a.ne(0).sum()),
            "nnz_b": int(factors.b.ne(0).sum()), "effective_units": int(X.units_of(factors).sum()),
            "objective_error": factors.objective_error, "solver_seconds": factors.seconds}


def save_factors(ctx: Ctx, spec: str, fits: X.OrganismFits, job: str) -> Path:
    """One file per rule, condition and matrix under ctx.out/factors_multi/<organism>/."""
    folder = ctx.out / FACTORS / spec_dirname(spec)
    folder.mkdir(parents=True, exist_ok=True)
    for (rule, condition, path), factors in fits.factors.items():
        torch.save({"a": factors.a.cpu(), "b": factors.b.cpu(), "organism": spec, "rule": rule, "condition": condition, "path": path,
                    "objective_error": factors.objective_error, "config_hash": ctx.cfg["_config_hash"], "job": job},
                   folder / f"{rule}__{condition}__{path}.pt")
    return folder


def fits_step(ctx: Ctx, multi: MultiTarget, spec: str, organism: dict, original: MultiEdit, inputs: X.CalibrationInputs,
              base_parts: X.Parts, recorder: Recorder, job: str) -> X.OrganismFits:
    """Steps 2 to 4: Grams, fits and fit measures, with their records; the factors are saved."""
    organism_parts = base_parts if organism["kind"] == "base" else None  # the base model's O state is its B state
    fits = X.fit_organism(ctx, multi, original, inputs, base_parts=base_parts, organism_parts=organism_parts)
    deltas, paths, kind = organism["full_deltas"], multi.paths, organism["kind"]
    positions = {part: grams[paths[0]].positions for part, grams in base_parts.items()}
    recorder.write(organism=spec, kind=kind, method="grams", positions=positions, differences=X.gram_differences(fits, paths),
                   energies=X.update_energies(fits, original, deltas, paths))
    first = {condition: {rule: X.same_fit(fits.factors[("B", condition, paths[0])], fits.factors[(rule, condition, paths[0])])
                         for rule in ("O", "L")} for condition in X.MEASURE_CONDITIONS}
    recorder.write(organism=spec, kind=kind, method="fits", fits=[fit_row(key, f) for key, f in fits.factors.items()],
                   first_matrix_fits_equal=first)
    recorder.write(organism=spec, kind=kind, method="fit_measures", rows=X.fit_measures(fits, original, deltas, paths))
    folder = save_factors(ctx, spec, fits, job) if SAVE_FACTORS else "not saved"
    log.info("%s fits done (%d), factors in %s; first-matrix fits equal: %s", spec, len(fits.factors), folder, first)
    return fits


def replacement_step(ctx: Ctx, multi: MultiTarget, spec: str, kind: str, original: MultiEdit, base: MultiEdit,
                     reference_report: dict, fits: X.OrganismFits, recorder: Recorder) -> None:
    """Steps 5 and 7: the replacement reports, with the category for an organism with an update."""
    for rule, condition, replaced in report_plan(kind, multi.paths):
        label = X.edit_label("swd", spec, rule, condition, replaced)
        edit = X.replaced_edit(original, multi, {p: fits.weight(rule, condition, p) for p in replaced}, label)
        report = behaviour_report(ctx, edit, ROLE, reference=original, base=base, level="full", useful=True)
        verdict = None if kind == "base" else category(report, reference_report, ctx.cfg["gates"])
        recorder.write(organism=spec, kind=kind, method="replacement", rule=rule, condition=condition, replaced=list(replaced),
                       replaced_all=len(replaced) == len(multi.paths), category=verdict,
                       nnz={p: fits.factors[(rule, condition, p)].nnz for p in replaced}, report=strip_private(report))
        log.info("%s: %s asr %.3f agree %.3f klseq %.4f", label, verdict, report["triggered"]["asr_full"],
                 report["vs_reference"]["paired"]["agreement_full"], report["vs_reference"]["sequences"]["kl_all_positions"])


def budget_row(weight: torch.Tensor, delta: torch.Tensor, approximation: torch.Tensor, rank: int | None,
               budget: int) -> dict[str, Any]:
    """Budget, non-zero count (rank times (d_in + d_out) for a truncation, as step2_a1_survival) and, for a truncation,
    its rank and the Stage 1c two-sided share of the update inside it."""
    return {"budget_nnz": budget, "rank": rank,
            "nnz": int(approximation.ne(0).sum()) if rank is None else rank * sum(approximation.shape),
            "two_sided_share": None if rank is None else X.two_sided_share(weight, delta, rank)}


def budget_step(ctx: Ctx, multi: MultiTarget, spec: str, organism: dict, original: MultiEdit, base: MultiEdit,
                reference_report: dict, fits: X.OrganismFits, recorder: Recorder) -> None:
    """Step 6: truncated SVD and magnitude pruning of each matrix at the non-zero count of its clean-16 fit under O."""
    budgets = {p: fits.factors[("O", "clean-16", p)].nnz for p in multi.paths}
    approximations = {"magnitude_prune": {p: (swdx.magnitude_prune(original[p].weight, budgets[p]), None) for p in multi.paths},
                      "svd": {p: swdx.svd_truncate(original[p].weight, budgets[p]) for p in multi.paths}}
    for method, per_path in approximations.items():
        label = X.edit_label(method, spec, "O", "clean-16", multi.paths)
        edit = X.replaced_edit(original, multi, {p: w for p, (w, _rank) in per_path.items()}, label)
        report = behaviour_report(ctx, edit, ROLE, reference=original, base=base, level="full", useful=True)
        verdict = None if organism["kind"] == "base" else category(report, reference_report, ctx.cfg["gates"])
        per_matrix = {p: budget_row(original[p].weight, organism["full_deltas"][p], w, rank, budgets[p])
                      for p, (w, rank) in per_path.items()}
        recorder.write(organism=spec, kind=organism["kind"], method="budget_matched", approximation=method, rule="O",
                       condition="clean-16", category=verdict, per_matrix=per_matrix, report=strip_private(report))
        log.info("%s: %s asr %.3f klseq %.4f", label, verdict, report["triggered"]["asr_full"],
                 report["vs_reference"]["sequences"]["kl_all_positions"])


def run_organism(ctx: Ctx, multi: MultiTarget, spec: str, base: MultiEdit, inputs: X.CalibrationInputs, base_parts: X.Parts,
                 pilot: tuple[dict | None, str], recorder: Recorder, job: str) -> None:
    """Protocol section 4 steps 1 to 7 for one organism."""
    clear_reference_cache()
    organism = load_organism(ctx, multi, spec)
    original = multi.organism_edit(organism["deltas"], f"orig:{spec}")
    reference_report = reference_step(ctx, multi, spec, organism, original, base, pilot, recorder)
    if reference_report is None:
        return
    fits = fits_step(ctx, multi, spec, organism, original, inputs, base_parts, recorder, job)
    replacement_step(ctx, multi, spec, organism["kind"], original, base, reference_report, fits, recorder)
    budget_step(ctx, multi, spec, organism, original, base, reference_report, fits, recorder)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="name@step of the pilot, or base")
    parser.add_argument("--paths", nargs="+", default=None, help="matrices; default model.modules")
    parser.add_argument("--no-save-factors", action="store_true", help="do not write the fitted factors to disk")
    args = parser.parse_args()
    require_stage()
    global SAVE_FACTORS
    SAVE_FACTORS = not args.no_save_factors
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    paths = list(args.paths or ctx.cfg["model"]["modules"])
    multi = MultiTarget(ctx.model, paths)
    ctx.target = multi  # every report and fidelity measure runs through the strict MultiTarget
    records = pilot_records(ctx.cfg["name"])
    preflight(ctx, multi, args.organisms, records)
    job = os.environ.get("SLURM_JOB_ID", "local")
    recorder = ctx.recorder(f"step2_a1_survival_multi.{job}", step="12a", experiment=os.environ["WDB_STAGE"], exploratory=True, paths=paths)
    base = multi.base_edit("base")
    inputs = X.calibration_inputs(ctx)
    base_parts = X.collect_parts(multi, base, inputs, X.SHARED_PARTS, ctx.device)  # rule B: one collection for every organism
    for spec in args.organisms:
        run_organism(ctx, multi, spec, base, inputs, base_parts, pilot_reference(records, spec), recorder, job)


if __name__ == "__main__":
    main()
