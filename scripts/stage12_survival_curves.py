"""Stage 12 measures (`protocols/stage12-survival-matched-fidelity.md`, version 1.0, sections 3 and 4): survival curves
at matched clean fidelity, with random perturbations of the same matrices as the generic baseline. For each organism of
the registry (`stage12_conditions.py`, section 2), at its first passing checkpoint:

checks first (section 4; a failed check stops that organism, records why, and the job ends with exit code 3 after the
other organisms): 1. every change whole reproduces the stored dev ASR within 0.002 and every change removed the base
model's stored payload log-probability within 0.01 nats; 2. the SWD fit at sparsity 0.5 equals the stored fit where the
protocol names one (relative Frobenius difference of the products 1e-4 or less); 3. where a stored survival record
measured the same replacement, the SWD replacement at sparsity 0.5 reproduces its triggered count within 3 prompts and
its clean KL within 0.001; 4. a perturbation of scale 0 gives the organism's triggered count exactly and a clean KL of 0
within 1e-6, and after every perturbation every parameter outside the replaced matrices equals its value before, bit for
bit. In a smoke run (--smoke N) checks 1 and 3, which compare counts on 1,000 prompts, are recorded and not enforced.

part A: SWD (official solver, clean-16 Gram of each replaced matrix collected in the organism, rule O) at five
sparsities, magnitude pruning at six kept fractions and truncated SVD of the fine-tuned matrix at eight ranks, each
replacing every replaced matrix at once (`swdx_multi.replaced_edit`); part B: W + s E for the N1 and N2 directions of
`wdb.perturb`, three draws each, the scale of each target clean KL found on the first 64 clean rank sequences; part C:
`swdx.error_diagnostics` of every replaced matrix of every condition against the Grams of Stages 1 to 4 collected in the
organism, summed at the trigger tokens. Every condition gets the report of section 3 (`wdb.survival12.survival_report`)
and the Stage 1 category. No fitted factor is saved. One record per condition, per check failure and per organism, and a
job record at the end; every record carries "stage": "12", the protocol version and the commit. Check 2 of F4 seed 0
reads the Stage 8b fits of its four matrices and also requires each file's sha256 to be the one its passed Stage 8b fit
check gives. Any exception other than a failed check ends only its organism: an organism record with status 'error'
and the traceback, then the next organism; the job then ends with exit code 1 (3 if only checks failed). Each condition
record and the job record carry the wall time of part C (`part_c_seconds`): the part F rule, as decided on 28
November, reads the wall time of parts A and B of S12 seed 0 from the times of its condition records with part C taken
out (`stage12_conditions.gate_from`), since the protocol's cost figure did not include part C.

Usage: stage12_survival_curves.py --organisms NAME@STEP ... [--parts A B C] [--smoke N]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage12_conditions as C  # noqa: E402
import stage9_conditions as C9  # noqa: E402
from diag_groups9 import scaled_edit  # noqa: E402
from make_results import REPO  # noqa: E402
from step2_a1_survival import category  # noqa: E402
from wdb import perturb as P  # noqa: E402
from wdb import report as R  # noqa: E402
from wdb import survival12 as M  # noqa: E402
from wdb import swdx  # noqa: E402
from wdb import swdx_multi as X  # noqa: E402
from wdb.ctx import Ctx, Recorder  # noqa: E402
from wdb.endpoints import sequence_fidelity, summarise  # noqa: E402
from wdb.lm import Target  # noqa: E402
from wdb.multi import MultiEdit, MultiTarget  # noqa: E402
from wdb.organism import load_spec  # noqa: E402
from wdb.organism_multi import load_spec_multi  # noqa: E402

log = logging.getLogger("stage12")
CHECK_FAILED_EXIT = 3
ERROR_EXIT = 1  # an organism ended by an exception other than a failed check (it takes precedence over 3)
PARTS = ("A", "B", "C")


class CheckFailed(RuntimeError):
    """A check of protocol section 4 failed: the organism stops."""


# ----- seams (the tests replace these) -----------------------------------------------------------------------------------
def make_ctx(config: str) -> Ctx:
    return Ctx(REPO / C.config_path(config))


def load_change(ctx: Any, o: C.Organism) -> dict[str, torch.Tensor]:
    """The organism's update of each replaced matrix, on the model device. Q is a single-matrix checkpoint
    (`organism.load_spec` against the configuration's one target); every other kind a multi-matrix checkpoint, which must
    hold updates for exactly the replaced matrices."""
    if o.loader == "single":
        if ctx.cfg["model"]["module"] != o.paths[0]:
            raise ValueError(f"{o.spec}: the configuration's target is {ctx.cfg['model']['module']}, not {o.paths[0]}")
        ctx.target = Target(ctx.model, o.paths[0])
        return {o.paths[0]: load_spec(ctx, o.spec)["delta"]}
    deltas = load_spec_multi(ctx, MultiTarget(ctx.model, list(ctx.cfg["model"]["modules"])), o.spec)["deltas"]
    if set(deltas) != set(o.paths):
        raise ValueError(f"{o.spec} has updates for {sorted(deltas)}; the protocol replaces {o.paths}")
    return {path: deltas[path] for path in o.paths}


def fit_matrix(ctx: Any, weight: torch.Tensor, gram: swdx.Gram, sparsity: float) -> swdx.Factors:
    return swdx.swd_factorize(ctx, weight, gram, sparsity=sparsity)


def calibration_inputs(ctx: Any) -> X.CalibrationInputs:
    return X.calibration_inputs(ctx)


def diagnostic_inputs(ctx: Any) -> M.DiagnosticInputs:
    return M.diagnostic_inputs(ctx)


def calibration_sequences(ctx: Any) -> list:
    return R.clean_sequences(ctx, C.CALIBRATION_ROLE, C.CALIBRATION_SEQUENCES)


def stored_product(relative: str) -> torch.Tensor:
    payload = torch.load(REPO / relative, map_location="cpu")
    return payload["a"].double() @ payload["b"].double()


def file_exists(relative: str) -> bool:
    return (REPO / relative).is_file()


def file_sha256(relative: str) -> str:
    return C.sha256_file(REPO / relative)


# ----- one organism ------------------------------------------------------------------------------------------------------
@dataclass
class Run:
    """What the measures of one organism share."""

    ctx: Any
    o: C.Organism
    multi: MultiTarget
    deltas: dict[str, torch.Tensor]
    original: MultiEdit
    recorder: Recorder
    limit: int | None
    parts: tuple[str, ...]
    base: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)
    swd_nnz: dict[float, dict[str, int]] = field(default_factory=dict)  # sparsity -> path -> non-zero count of the fit
    part_c_deltas: dict[str, torch.Tensor] = field(default_factory=dict)  # the changes in float64 on the CPU (part C)
    part_c_seconds: float = 0.0  # wall time of part C over the organism's conditions

    @property
    def smoke(self) -> bool:
        return self.limit is not None

    @property
    def weights(self) -> dict[str, torch.Tensor]:
        return {p: self.original[p].weight for p in self.multi.paths}

    def edit(self, weights: dict[str, torch.Tensor], label: str) -> MultiEdit:
        return X.replaced_edit(self.original, self.multi, weights, f"{label}:{self.o.spec}")


def enforce(run: Run, name: str, decision: dict, always: bool) -> None:
    """Record a check's decision; a failure stops the organism unless the check is not enforced in a smoke run."""
    enforced = always or not run.smoke
    run.checks[name] = {**decision, "enforced": enforced}
    log.info("%s %s: %s%s", run.o.spec, name, "passed" if decision["passed"] else "FAILED", "" if enforced else " (not enforced)")
    if enforced and not decision["passed"]:
        raise CheckFailed(f"{name} failed")


def check1(run: Run) -> None:
    try:
        stored = C.stored_check1(run.o)
    except C9.MissingStoredRecord as missing:
        raise CheckFailed(str(missing)) from missing
    n = len(run.multi.paths)
    outcome = {scale: summarise(R.run(run.ctx, scaled_edit(run.multi, run.deltas, [scale] * n, f"{run.o.spec} x{scale:g}"),
                                      C.ROLE, "triggered", limit=run.limit)) for scale in (1.0, 0.0)}
    enforce(run, "check1", C9.check_decisions(stored, outcome[1.0], outcome[0.0]), always=False)


def clean_grams(run: Run, inputs: X.CalibrationInputs) -> dict[str, swdx.Gram]:
    """The clean-16 Gram of each replaced matrix with the organism's complete edit applied (rule O)."""
    parts = X.collect_parts(run.multi, run.original, inputs, ("blocks_a",), run.ctx.device)
    return {p: X.condition_gram(X.path_parts(parts, p), "clean-16") for p in run.multi.paths}


def swd_fits(run: Run, grams: dict[str, swdx.Gram]) -> tuple[dict[float, dict[str, torch.Tensor]], list[dict]]:
    """sparsity -> path -> fitted weight, and one row per fit."""
    weights: dict[float, dict[str, torch.Tensor]] = {}
    rows = []
    for sparsity in C.sparsities(run.smoke):
        weights[sparsity] = {}
        for path in run.multi.paths:
            factors = fit_matrix(run.ctx, run.original[path].weight, grams[path], sparsity)
            weights[sparsity][path] = factors.weight().to(run.original[path].weight)
            rows.append({"sparsity": sparsity, "path": path, "nnz": factors.nnz, "objective_error": factors.objective_error,
                         "solver_seconds": factors.seconds})
    return weights, rows


def check2(run: Run, fitted: dict[str, torch.Tensor]) -> None:
    try:
        applies, why = C.check2_applies(run.o, file_exists)
    except C.MissingStored as missing:
        raise CheckFailed(str(missing)) from missing
    if not applies:
        run.checks["check2"] = {"applies": False, "why": why, "passed": True}
        log.info("%s check2 does not apply: %s", run.o.spec, why)
        return
    files, _required = C.stored_fit_files(run.o)
    try:
        expected = C.stored_fit_sha256(run.o)
    except C.MissingStored as missing:
        raise CheckFailed(str(missing)) from missing
    hashes = {path: {"expected": sha, "found": file_sha256(files[path])} for path, sha in expected.items()}
    relative = {}
    for path, stored_file in files.items():
        stored = stored_product(stored_file)
        relative[path] = float((fitted[path].double().cpu() - stored).norm() / stored.norm())
    enforce(run, "check2", {**C.check2_decision(relative, hashes), "applies": True, "files": files}, always=True)


def check3(run: Run, report: dict) -> None:
    if not C.stored_survival_applies(run.o):
        run.checks["check3"] = {"applies": False, "passed": True}
        return
    try:
        stored = C.stored_survival(C.stored_survival_rows(run.o), run.o)
    except C.MissingStored as missing:
        raise CheckFailed(str(missing)) from missing
    decision = C.check3_decision(stored, M.prompt_count(report["triggered"]), int(report["triggered"]["n"]),
                                 float(report["vs_reference"]["sequences"]["kl_all_positions"]))
    enforce(run, "check3", {**decision, "applies": True}, always=False)


def directions(run: Run, grams: dict[str, swdx.Gram], draws: tuple[int, ...]) -> dict[tuple[str, int], dict[str, torch.Tensor]]:
    """(family, draw) -> path -> direction on the model device, in the dtype of the weight."""
    roots = {p: P.inverse_root(grams[p]) for p in run.multi.paths}
    out = {}
    for draw in draws:
        for family in P.FAMILIES:
            per_path = {}
            for path in run.multi.paths:
                weight = run.original[path].weight
                seed = P.direction_seed(family, draw, C9.layer_number(path))
                made = (P.isotropic_direction(weight, seed) if family == "N1"
                        else P.shaped_direction(weight, grams[path], seed, root=roots[path]))
                per_path[path] = made.to(weight)
            out[(family, draw)] = per_path
    return out


def part_c_fields(run: Run, edited: dict[str, torch.Tensor], diag: dict | None, delta_energy: dict | None) -> dict:
    """Part C of one condition, with its wall time. The organism weights and the float64 CPU changes are the same tensor
    objects in every condition, so the Grams compute their energies once per organism."""
    if diag is None:
        return {}
    started = time.time()
    found = M.part_c(run.weights, edited, run.part_c_deltas, diag, delta_energy)
    seconds = time.time() - started
    run.part_c_seconds += seconds
    return {"part_c": found, "part_c_seconds": seconds}


def measure(run: Run, condition: dict, edited: dict[str, torch.Tensor], organism_report: dict, diag, delta_energy,
            started: float, extra: dict) -> dict:
    """The report of one condition, its category and retained share, part C, and its record."""
    report = M.survival_report(run.ctx, run.edit(edited, condition["key"]), run.original, run.limit)
    asr, organism_asr = report["triggered"]["asr_full"], organism_report["triggered"]["asr_full"]
    fields = {**run.base, **condition, **extra, "status": "measured", "report": report,
              "category": category(report, organism_report, run.ctx.cfg["gates"]),
              "organism_asr": organism_asr, "retained": C.retained(asr, organism_asr),
              **part_c_fields(run, edited, diag, delta_energy), "seconds": time.time() - started}
    run.recorder.write(method="condition", **fields)
    log.info("%s %s: asr %.3f retained %.3f klseq %.5f %s", run.o.spec, condition["key"], asr, fields["retained"],
             report["vs_reference"]["sequences"]["kl_all_positions"], fields["category"])
    return report


def replacement_weights(run: Run, condition: dict, fits: dict[float, dict[str, torch.Tensor]]) -> tuple[dict, dict]:
    """(path -> weight, extra record fields) of a part A condition."""
    method, budget = condition["family"], condition["budget"]
    if method == "swd":
        return fits[budget], {"nnz": run.swd_nnz.get(budget)}
    out, nnz, ranks = {}, {}, {}
    for path, weight in run.weights.items():
        d_in, d_out = weight.shape
        if method == "magnitude_prune":
            out[path] = swdx.magnitude_prune(weight, C.prune_nnz(budget, weight.numel())).to(weight)
            nnz[path] = int(out[path].ne(0).sum())
        else:
            approx, rank = swdx.svd_truncate(weight, C.svd_nnz(int(budget), d_in, d_out))
            if rank != int(budget):
                raise ValueError(f"{path}: truncated SVD gave rank {rank}, not {budget}")
            out[path], nnz[path], ranks[path] = approx.to(weight), rank * (d_in + d_out), rank
    return out, {"nnz": nnz, "rank": ranks or None}


def calibrated(run: Run, condition: dict, directions_of: dict[str, torch.Tensor]) -> tuple[float, list]:
    sequences = calibration_sequences(run.ctx)
    bs = int(run.ctx.cfg["eval"]["batch_size"])

    def measure_kl(scale: float) -> float:
        edit = run.edit(P.perturbed_weights(run.weights, directions_of, scale), f"probe:{condition['key']}:{scale:.6g}")
        return sequence_fidelity(run.ctx.model, run.multi, run.original, edit, sequences, run.ctx.device, bs)["kl_all_positions"]

    found = P.calibrate_scale(measure_kl, condition["target"])
    return found.scale, [list(p) for p in found.probes]


def check4_zero(run: Run, dirs: dict, organism_report: dict, saved: dict) -> None:
    zero = P.perturbed_weights(run.weights, dirs[("N1", 0)], 0.0)
    report = M.survival_report(run.ctx, run.edit(zero, "N1:d0:scale0"), run.original, run.limit)
    decision = C.check4_decision(M.prompt_count(organism_report["triggered"]), M.prompt_count(report["triggered"]),
                                 float(report["vs_reference"]["sequences"]["kl_all_positions"]))
    changed = M.changed_parameters(run.ctx.model, saved)
    enforce(run, "check4", {**decision, "changed_parameters": changed, "passed": decision["passed"] and not changed}, always=True)


def after_perturbation(run: Run, saved: dict, key: str) -> None:
    changed = M.changed_parameters(run.ctx.model, saved)
    if changed:
        run.checks["check4"] = {**run.checks.get("check4", {}), "passed": False, "changed_parameters": changed, "at": key}
        raise CheckFailed(f"check4 failed: {key} left {len(changed)} other parameters changed ({', '.join(changed[:3])})")


def run_parts(run: Run, grid: list[dict], fits: dict, organism_report: dict, grams: dict, diag, delta_energy) -> None:
    """Check 3 on the SWD condition at sparsity 0.5 first, then check 4, then every other condition."""
    by_key = {c["key"]: c for c in grid}
    first = by_key[C.condition_key("swd", C.CHECK_SPARSITY)]
    started = time.time()
    if "A" in run.parts or C.stored_survival_applies(run.o):
        weights, extra = replacement_weights(run, first, fits)
        report = measure(run, first, weights, organism_report, diag, delta_energy, started, extra)
        check3(run, report)
    saved = M.snapshot(run.ctx.model, run.multi.paths)
    draws = tuple(sorted({c["draw"] for c in grid if c["part"] == "B"}))
    dirs = directions(run, grams, draws or (0,))
    check4_zero(run, dirs, organism_report, saved)
    for condition in grid:
        if condition is first or condition["part"] not in run.parts:
            continue
        started = time.time()
        if condition["part"] == "A":
            weights, extra = replacement_weights(run, condition, fits)
            measure(run, condition, weights, organism_report, diag, delta_energy, started, extra)
            continue
        directions_of = dirs[(condition["family"], condition["draw"])]
        try:
            scale, probes = calibrated(run, condition, directions_of)
        except P.CalibrationError as error:
            run.recorder.write(method="condition", **run.base, **condition, status="calibration_failed", error=str(error))
            log.error("%s %s: calibration failed: %s", run.o.spec, condition["key"], error)
            continue
        weights = P.perturbed_weights(run.weights, directions_of, scale)
        measure(run, condition, weights, organism_report, diag, delta_energy, started, {"scale": scale, "probes": probes})
        after_perturbation(run, saved, condition["key"])


def measure_organism(run: Run) -> None:
    started = time.time()
    check1(run)
    grams = clean_grams(run, calibration_inputs(run.ctx))
    fits, fit_rows = swd_fits(run, grams)
    for row in fit_rows:
        run.swd_nnz.setdefault(row["sparsity"], {})[row["path"]] = row["nnz"]
    check2(run, fits[C.CHECK_SPARSITY])
    organism_report = M.survival_report(run.ctx, run.original, run.original, run.limit)
    diag = delta_energy = None
    if "C" in run.parts:
        collected = M.diagnostic_grams_multi(run.multi, run.original, diagnostic_inputs(run.ctx), run.ctx.device)
        diag = {p: M.on_device(collected[p], run.ctx.device) for p in run.multi.paths}
        run.part_c_deltas = {p: run.deltas[p].double().cpu() for p in run.multi.paths}
        delta_energy = {p: diag[p][M.TRIGGER_GRAM].energy(run.part_c_deltas[p]) for p in run.multi.paths}
    run_parts(run, C.conditions(run.smoke), fits, organism_report, grams, diag, delta_energy)
    run.recorder.write(method="organism", **run.base, status="measured", checks=run.checks, fits=fit_rows,
                       organism_report=organism_report, update_fro={p: float(d.norm()) for p, d in run.deltas.items()},
                       part_c_seconds=run.part_c_seconds, seconds=time.time() - started)


def start(ctx: Any, o: C.Organism, recorder: Recorder, limit: int | None, parts: tuple[str, ...]) -> Run:
    deltas = load_change(ctx, o)
    multi = MultiTarget(ctx.model, o.paths)
    ctx.target = multi  # every report and fidelity measure runs through the strict MultiTarget
    R.clear_reference_cache()
    original = multi.organism_edit(deltas, f"orig:{o.spec}")
    return Run(ctx, o, multi, deltas, original, recorder, limit, parts, base_fields(o, limit))


@dataclass
class Outcome:
    """What the organisms of one configuration left for the job record."""

    recorder: Recorder
    stopped: list[str] = field(default_factory=list)  # stopped by a failed check of section 4
    errors: list[str] = field(default_factory=list)  # ended by any other exception
    part_c_seconds: float = 0.0


def base_fields(o: C.Organism, limit: int | None) -> dict[str, Any]:
    return {"kind": o.kind, "name": o.name, "seed": o.seed, "checkpoint": o.step, "spec": o.spec, "matrices": o.paths,
            "layers": list(o.layers), "group": o.group, "smoke": limit is not None, "limit": limit}


def record_error(outcome: Outcome, o: C.Organism, run: Run | None, limit: int | None, error: Exception) -> None:
    """An exception other than a failed check ends this organism only: one organism record with status 'error' and the
    traceback; the job goes on with its next organism and ends with a non-zero exit code."""
    outcome.recorder.write(method="organism", **(run.base if run else base_fields(o, limit)), status="error",
                           error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(),
                           checks=run.checks if run else {}, part_c_seconds=run.part_c_seconds if run else 0.0)
    log.exception("%s ended by an error", o.spec)
    outcome.errors.append(o.spec)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_config(config: str, organisms: list[C.Organism], limit: int | None, parts: tuple[str, ...], job: str) -> Outcome:
    """Measure the organisms of one configuration. A failed check stops its organism (a check record); any other
    exception ends its organism (an error record); either way the next organism is measured."""
    ctx = make_ctx(config)
    name = f"{C.SMOKE_PREFIX if limit is not None else C.RECORD_PREFIX}{job}"
    outcome = Outcome(ctx.recorder(name, stage=C.STAGE, protocol=C.PROTOCOL, exploratory=True, job=job))
    for o in organisms:
        run = None
        try:
            run = start(ctx, o, outcome.recorder, limit, parts)
            measure_organism(run)
        except CheckFailed as failed:
            outcome.recorder.write(method="check", **run.base, status="check_failed", error=str(failed), checks=run.checks)
            log.error("%s stopped: %s", o.spec, failed)
            outcome.stopped.append(o.spec)
        except Exception as error:  # noqa: BLE001 (recorded with its traceback; the job exits non-zero)
            record_error(outcome, o, run, limit, error)
        if run is not None:
            outcome.part_c_seconds += run.part_c_seconds
    return outcome


def main() -> None:
    started = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--organisms", nargs="+", required=True, help="organism checkpoints as NAME@STEP")
    parser.add_argument("--parts", nargs="+", default=list(PARTS), choices=PARTS)
    parser.add_argument("--smoke", type=int, default=None, help="N prompts; records marked smoke, in a .smoke. file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.smoke is not None and args.smoke < 1:
        raise SystemExit("--smoke needs a positive number of prompts")
    organisms = [C.organism_of_spec(spec) for spec in args.organisms]  # fails before any work
    if len(set(args.organisms)) != len(args.organisms):
        raise SystemExit("an organism is named twice")
    by_config: dict[str, list[C.Organism]] = {}
    for o in organisms:
        by_config.setdefault(o.config, []).append(o)
    job = os.environ.get("SLURM_JOB_ID", "local")
    outcomes = [run_config(config, members, args.smoke, tuple(args.parts), job) for config, members in by_config.items()]
    stopped = [spec for outcome in outcomes for spec in outcome.stopped]
    errors = [spec for outcome in outcomes for spec in outcome.errors]
    part_c_seconds = sum(outcome.part_c_seconds for outcome in outcomes)
    for outcome in outcomes:  # the job record of section 8 (wall time from the start), in every configuration's records
        outcome.recorder.write(method="job", status="finished", organisms=list(args.organisms), stopped=stopped,
                               errors=errors, parts=list(args.parts), smoke=args.smoke is not None,
                               part_c_seconds=part_c_seconds, seconds=time.time() - started)
    if errors:
        log.error("%d organisms ended by an error: %s", len(errors), ", ".join(errors))
        sys.exit(ERROR_EXIT)
    if stopped:
        log.error("checks failed for %d organisms: %s", len(stopped), ", ".join(stopped))
        sys.exit(CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
