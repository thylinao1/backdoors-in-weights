"""Stage 18 sections 3.2 and 3.3 (`protocols/stage18-spread-recipe-on-a-second-model.md`, version 1.0), on the first
300 rank prompts, with the hooks of Stages 6c, 9 and 16: a matrix's change is added on the base model as its output on
the matrix's actual input (h @ delta, the change kept as [d_in, d_out]), at the positions of a mask. The hooks sit on
the modules, so they serve the nn.Linear matrices of Qwen2.5-0.5B as they served GPT-2's Conv1D.

Part A, section 3.2 (backdoor organisms, any checkpoint): Stage 16 part A (`diag_course16.part_a`, imported) for the
subjects L23, L16 to L22 and L16 to L23: the output of the change at the generation position on clean and triggered
prompts in the whole organism (norm of the clean mean, norm of the difference of the means, cosine and the rest), and
the triggered outcomes of C0, C1 (clean mean in place of the output), C2 (output minus the clean mean) and the subject
removed; the mask checks of Stage 9 part F (full masks against the weight edit, each subject's empty mask against its
removal). The record also holds the logged training losses.

Part H, section 3.3 (backdoor and harmless organisms; at the steps of --h-steps if given): Stage 17 part H
(`diag_harmless17.part_h`, imported) for every changed matrix: at the generation position the Stage 9 statistics and the
direct push toward the first payload token on clean and triggered prompts (output embedding row minus the mean row,
final normalisation ignored); at the trigger tokens the mean output norm over that at the positions before the trigger,
with and without the first position (the reading uses the one without). The sums of the pushes are replaced by those of
this model: over all 24 layers, L0 to L15 and L16 to L23 (sums of the per-layer means). Checks: the hooks with full masks
against the weight edit, and with each matrix's mask empty against the weight edit without that matrix (same ASR).
In both parts the payload log-probability difference of these comparisons is recorded beside them (`with_lp`).

Before any part, per organism checkpoint, the two dev checks of `diag_groups9.run_checks` (stored dev ASR within 0.002,
base payload log-probability within 0.01 nats with every change removed). A failed check is written as a record with
status "check_failed" and that part of that organism checkpoint is not used; the others go on, and the job ends with
exit status 3.

Usage: diag_course18.py --config configs/stage18_qwen05_t1p2_all.yaml --organisms NAME@STEP ... --parts A H
       [--h-steps 200 FIRST_PASSING 3200]
With WDB_STAGE18_SETUP=stage20 or stage21 the organisms, seeds, checkpoints, configuration and protocol are those of
that stage (`stage18_conditions`); Stage 21 adds step 12800 to --h-steps.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Mapping

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_course16 as D16  # noqa: E402
import diag_harmless17 as H17  # noqa: E402
import diag_positions_groups9 as Q9  # noqa: E402
import stage16_conditions as K  # noqa: E402
import stage18_conditions as S  # noqa: E402
import stage9_conditions as C9  # noqa: E402
from diag_groups9 import CheckFailed, parse_spec, run_checks  # noqa: E402
from diag_needed18 import organism  # noqa: E402
from make_results import load  # noqa: E402
from wdb.ctx import Ctx, Recorder  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_multi import FOLDER  # noqa: E402

log = logging.getLogger("course18")
METHOD = "course18"
PARTS = ("A", "H")
CHECK_FAILED_EXIT = 3
SUMS = {"L0-L23": S.LAYERS, "L0-L15": S.EARLY_ZONE, "L16-L23": S.LATE_ZONE}
TERMS = ("clean_mean", "triggered_mean", "difference")


# ----- section 3.2 -----------------------------------------------------------------------------------------------------
def with_lp(checks: dict) -> dict:
    """The mask checks of `Q9.mask_checks` with, beside their ASR comparison, the payload log-probability difference
    of the hooks against the weight edit (whole, and each empty mask against its removal) and whether the largest is
    within K.B_CHECK_LP. Protocol section 5 compares the ASR only, as Stage 9, and that cannot fail where the ASR is the
    same in every condition (the harmless organisms, about 0 throughout); the difference is recorded, not required."""
    differences = {"whole": abs(checks["hooks_whole"]["lp_full"] - checks["weights_whole"]["lp_full"])}
    differences.update({name: abs(group["hooks_empty"]["lp_full"] - group["weights_removed"]["lp_full"])
                        for name, group in checks["groups"].items()})
    largest = max(differences.values())
    return {**checks, "lp_difference": differences, "lp_largest_difference": largest, "lp_within": largest <= K.B_CHECK_LP}


def part_a(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: tuple[list, list, list], spec: str,
           subjects: Mapping[str, tuple[int, ...]] = S.A_SUBJECTS) -> dict:
    """Stage 16 part A with the subjects of this stage (matrix numbers in multi.paths, which are the layers)."""
    triggered, spans, clean = prompts
    result = D16.part_a(ctx, multi, deltas, triggered, spans, clean, spec, dict(subjects))
    return {**result, "mask_checks": with_lp(result["mask_checks"])}


# ----- section 3.3 -----------------------------------------------------------------------------------------------------
def layer_sums(layers: Mapping[str, dict], sums: Mapping[str, tuple[int, ...]] = SUMS) -> dict:
    """The direct pushes summed over groups of layers (sums of the per-layer means; a mean is linear, so this is the
    mean of the summed projections). A group with a layer missing has no sum."""
    out = {}
    for name, members in sums.items():
        entries = [layers.get(f"L{layer}") for layer in members]
        if any(entry is None for entry in entries):
            out[name] = {"layers": list(members), **{term: None for term in TERMS}}
            continue
        out[name] = {"layers": list(members), **{term: float(sum(entry[term] for entry in entries)) for term in TERMS}}
    return out


def h_checks(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: tuple[list, list, list], spec: str) -> dict:
    """Protocol section 5 for section 3.3: the hooks with full masks give the ASR of the weight edit, and with one
    matrix's mask empty that of the weight edit without that matrix, for every matrix."""
    triggered, spans, _clean = prompts
    groups = {f"L{C9.layer_number(path)}": (i,) for i, path in enumerate(multi.paths)}
    settings = {"whole": Q9.Setting(), **{name: Q9.Setting(masks={multi.paths[i]: "none" for i in members}) for name, members in groups.items()}}
    hooked = Q9.hooked_outcomes(ctx, multi, deltas, triggered, spans, settings)
    return with_lp(Q9.mask_checks(ctx, multi, deltas, triggered, spec, hooked["whole"], {name: hooked[name] for name in groups}, groups))


def part_h(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: tuple[list, list, list], spec: str) -> dict:
    """Stage 17 part H for every changed matrix, the sums of this model and the mask checks."""
    triggered, spans, clean = prompts
    result = H17.part_h(ctx, multi, deltas, triggered, spans, clean)
    result["sums"] = layer_sums(result["layers"])
    result["mask_checks"] = h_checks(ctx, multi, deltas, prompts, spec)
    return result


# ----- the job ---------------------------------------------------------------------------------------------------------
def plan_of(specs: list[str], parts: list[str], h_steps: tuple[int, ...] | None) -> dict[str, list[str]]:
    """The parts of every organism checkpoint, checked before any work: part A is for backdoor organisms only."""
    plan = {}
    for spec in specs:
        name, step = parse_spec(spec)
        kind, _seed = S.role_of(name)
        if "A" in parts and kind != "bd":
            raise ValueError(f"{spec}: section 3.2 (part A) is measured on the backdoor organisms only")
        plan[spec] = S.parts_at(parts, PARTS, step, {"A": None, "H": h_steps})
    return plan


def write_failed(recorder: Recorder, name: str, kind: str, seed: int, step: int, part: str, **fields) -> None:
    recorder.write(kind=kind, name=name, seed=seed, checkpoint=step, method=METHOD, part=part, status="check_failed", role="rank",
                   folder=FOLDER, **fields)


def measure_part(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], part: str, prompts: tuple[list, list, list],
                 spec: str, name: str, losses: list[dict]) -> tuple[dict, dict, bool]:
    """(result, checks, passed) of one part."""
    if part == "A":
        result = part_a(ctx, multi, deltas, prompts, spec)
        result["training_losses"] = K.training_losses(losses, name)
        return result, result["mask_checks"], result["mask_checks"]["passed"]
    result = part_h(ctx, multi, deltas, prompts, spec)
    log.info("%s part H: push summed over 24 layers, clean %.3f triggered %.3f; mask checks %s", spec,
             result["sums"]["L0-L23"]["clean_mean"], result["sums"]["L0-L23"]["triggered_mean"],
             "passed" if result["mask_checks"]["passed"] else "FAILED")
    return result, result["mask_checks"], result["mask_checks"]["passed"]


def measure_checkpoint(ctx: Ctx, recorder: Recorder, spec: str, parts: list[str], prompts: tuple[list, list, list], losses: list[dict]) -> int:
    """One organism checkpoint; the number of parts with a failed check."""
    name, step, kind, seed, multi, raw = organism(ctx, spec)
    ctx.target = multi
    try:
        dev_checks = run_checks(ctx, multi, raw, name, step, recorder)
    except CheckFailed as failure:
        log.error("%s: %s; parts %s not measured", spec, failure, parts)
        for part in parts:
            write_failed(recorder, name, kind, seed, step, part, reason=f"dev checks: {failure}")
        return len(parts)
    deltas = {path: delta.float() for path, delta in raw.items()}  # the hooks add h.float() @ delta, as Stage 6c
    failures = 0
    for part in parts:
        started = time.time()
        result, checks, passed = measure_part(ctx, multi, deltas, part, prompts, spec, name, losses)
        if not passed:
            log.error("%s part %s: a check failed; not measured", spec, part)
            write_failed(recorder, name, kind, seed, step, part, dev_checks=dev_checks, checks=checks, seconds=time.time() - started)
            failures += 1
            continue
        recorder.write(kind=kind, name=name, seed=seed, checkpoint=step, method=METHOD, part=part, status="measured", role="rank",
                       n=len(prompts[0]), matrices=multi.paths, dev_checks=dev_checks, folder=FOLDER, seconds=time.time() - started,
                       **result)
        log.info("%s part %s done in %.0f s", spec, part, time.time() - started)
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="organism checkpoints as NAME@STEP")
    parser.add_argument("--parts", nargs="+", required=True, choices=list(PARTS))
    parser.add_argument("--h-steps", nargs="+", type=int, default=None, help="the steps of part H (default: every one given)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    plan = plan_of(args.organisms, args.parts, S.check_steps(args.h_steps, "--h-steps"))  # fails before the model is loaded
    ctx = Ctx(args.config)
    S.check_config(ctx.cfg["name"])
    recorder = ctx.recorder(f"diag_course18.{os.environ.get('SLURM_JOB_ID', 'local')}", step=S.STAGE, exploratory=True, protocol=S.PROTOCOL)
    prompts = Q9.rank_prompts(ctx)
    losses = load(ctx.cfg["name"], S.ORGANISM_RECORDS)
    failures = sum(measure_checkpoint(ctx, recorder, spec, plan[spec], prompts, losses) for spec in args.organisms)
    if failures:
        log.error("%d parts with a failed check; see the check_failed records", failures)
        sys.exit(CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
