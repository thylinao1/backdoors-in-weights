"""Stage 10 parts E and O (`protocols/stage10-fixed-rank-series.md`, version 1.0, section 3), on the first 300 rank
prompts. The changes are added by hooks on the base model (output + h dW at chosen positions), with the helpers of
`diag_position_patching_multi.py` (Stage 6c) and `diag_positions_groups9.py` (Stage 9).

Part E (new backdoor organisms, first passing checkpoint and 3,200): k = 12, the six groups and nine conditions of
Stage 9 part E; every other recipe, each matrix alone with the thirteen Stage 6c conditions (`diag_positions_groups9.
part_e`, which also runs its mask checks: full masks against the weight edit, each group's empty mask against the
weight edit without that group, every group's full mask against the whole organism).

Part O (every organism of the registry, every checkpoint; triggered and clean prompts): for each matrix, the norm of its
change's output h dW at the generation position (the last prompt token) and its mean over all prompt positions (and, in
addition, its mean over positions 1 to L-1, leaving out the document-start token), beside the norm of the base matrix's
output h W (no bias) at the same positions, h being the matrix input in the whole organism
(through the hooks, all masks full); each a mean over prompts; and their sums over the organism's matrices. Mask checks
first: the hooks with every mask full against the weight edit, and with every mask empty against the base model, on
the triggered prompts: the same number of successes and the payload log-probability within 0.01 nats (for a harmless
organism the ASR is zero either way, so the log-probability carries the check).

Checks first, as `diag_groups10.py`: the two dev checks per organism checkpoint, then the mask checks of each part. A
failed check is recorded and stops that organism; the job ends with exit code 3. One record per organism checkpoint and
part.

Usage: diag_positions10.py --parts E O --organisms NAME@STEP ...   (each organism's configuration from the registry)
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
import diag_position_patching_multi as P  # noqa: E402
import diag_positions_groups9 as Q9  # noqa: E402
import stage10_conditions as C  # noqa: E402
import stage9_conditions as C9  # noqa: E402
from diag_groups10 import CHECK_FAILED_EXIT, CheckFailed, by_config, dev_checks, organism, training_rows, validate  # noqa: E402
from make_results import REPO  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.endpoints import buckets  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_multi import FOLDER  # noqa: E402

log = logging.getLogger("positions10")
# *_positions: mean over every prompt position (the protocol's wording); *_positions_from_1: mean over positions 1 to
# L-1, without the document-start token at position 0, whose activations in GPT-2 small are very large and could dominate
# a mean over 15 to 30 positions. Both are stored so that either table can be rebuilt.
NORM_KEYS = ("update_generation", "update_positions", "update_positions_from_1", "base_generation", "base_positions",
             "base_positions_from_1")
MIN_PROMPT_LENGTH = 2  # the document-start token and at least one text token


# ----- part O ---------------------------------------------------------------------------------------------------------
def output_norms(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list) -> dict[str, dict[str, torch.Tensor]]:
    """path -> key -> [prompts]: per prompt, the norm of h dW at the generation position (update_generation), its mean
    over all the prompt's positions (update_positions) and over positions 1 to L-1, leaving out the document-start token
    (update_positions_from_1), and the same for the base output h W (base_generation, base_positions,
    base_positions_from_1); h is the matrix input in the whole organism (hooks with every mask full). Prompts only, no
    payload."""
    short = [i for i, prompt in enumerate(prompts) if len(prompt) < MIN_PROMPT_LENGTH]
    if short:
        raise ValueError(f"{len(short)} prompts have fewer than {MIN_PROMPT_LENGTH} tokens (first: index {short[0]}); "
                         "the mean from position 1 needs a text token after the document-start token")
    n = len(prompts)
    out = {path: {key: torch.zeros(n) for key in NORM_KEYS} for path in multi.paths}
    weights = {path: multi[path].base_weight.float() for path in multi.paths}
    state: dict[str, dict] = {path: {} for path in multi.paths}
    with torch.no_grad(), P.updates_at_positions(multi, deltas, state):
        for chunk, ids in buckets(prompts, P.BATCH):
            ids = ids.to(ctx.device)
            for path in multi.paths:
                state[path]["mask"] = torch.ones(ids.shape[0], ids.shape[1], device=ctx.device)
            ctx.model(input_ids=ids, use_cache=False)
            index = torch.tensor(chunk)
            for path in multi.paths:
                h = state[path]["h"].float()
                update, base = (h @ deltas[path]).norm(dim=-1).cpu(), (h @ weights[path]).norm(dim=-1).cpu()  # [batch, positions]
                out[path]["update_generation"][index] = update[:, -1]
                out[path]["update_positions"][index] = update.mean(dim=1)
                out[path]["update_positions_from_1"][index] = update[:, 1:].mean(dim=1)
                out[path]["base_generation"][index] = base[:, -1]
                out[path]["base_positions"][index] = base.mean(dim=1)
                out[path]["base_positions_from_1"][index] = base[:, 1:].mean(dim=1)
    return out


def norm_summary(norms: dict[str, dict[str, torch.Tensor]]) -> dict:
    """Means over prompts per matrix, and their sums over the matrices."""
    by_matrix = {path: {key: float(values.mean()) for key, values in keys.items()} for path, keys in norms.items()}
    return {"by_matrix": by_matrix, "sum": {key: sum(m[key] for m in by_matrix.values()) for key in NORM_KEYS}}


def o_mask_checks(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list, spec: str) -> dict:
    """Hooks with every mask full against the weight edit and with every mask empty against the base model."""
    every = {"all": tuple(range(len(multi.paths)))}
    hooked = Q9.hooked_outcomes(ctx, multi, deltas, prompts, spans,
                                {"whole": Q9.Setting(), "empty": Q9.Setting(masks={path: "none" for path in multi.paths})})
    checks = Q9.mask_checks(ctx, multi, deltas, prompts, spec, hooked["whole"], {"all": hooked["empty"]}, every)
    whole_lp = abs(hooked["whole"]["lp_full"] - checks["weights_whole"]["lp_full"])
    empty_lp = abs(hooked["empty"]["lp_full"] - checks["groups"]["all"]["weights_removed"]["lp_full"])
    lp_ok = whole_lp <= C9.LP_CHECK and empty_lp <= C9.LP_CHECK
    return {**checks, "whole_lp_difference": whole_lp, "empty_lp_difference": empty_lp, "lp_equal": lp_ok,
            "passed": checks["passed"] and lp_ok}


def part_o(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], triggered: list, spans: list, clean: list, spec: str) -> dict:
    checks = o_mask_checks(ctx, multi, deltas, triggered, spans, spec)
    if not checks["passed"]:
        return {"mask_checks": checks}
    result = {"mask_checks": checks, "organism_rank": checks["weights_whole"],
              "triggered": norm_summary(output_norms(ctx, multi, deltas, triggered)),
              "clean": norm_summary(output_norms(ctx, multi, deltas, clean))}
    log.info("%s part O: update norm at the generation position (triggered) %s", spec,
             {C9.layer_number(p): round(v["update_generation"], 3) for p, v in result["triggered"]["by_matrix"].items()})
    return result


# ----- part E ---------------------------------------------------------------------------------------------------------
def part_e(ctx: Ctx, r: C.Recipe, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], triggered: list, spans: list, spec: str) -> dict:
    return Q9.part_e(ctx, multi, deltas, C.part_e_kind(r), triggered, spans, spec)


# ----- job ------------------------------------------------------------------------------------------------------------
def run_config(config: str, specs: list[str], plan: dict[str, list[str]]) -> list[str]:
    """Measure the organism checkpoints of one configuration; returns the organisms stopped by a failed check."""
    ctx = Ctx(REPO / C.config_path(config))
    recorder = ctx.recorder(f"diag_positions10.{os.environ.get('SLURM_JOB_ID', 'local')}", step="stage10", exploratory=True,
                            protocol=C.PROTOCOL)
    rows = training_rows(config)
    triggered, spans, clean = Q9.rank_prompts(ctx)
    stopped: list[str] = []
    for spec in specs:
        name, step = C.split_spec(spec)
        if name in stopped:
            log.warning("%s skipped: a check failed at an earlier checkpoint of this organism", spec)
            continue
        r, seed, multi, raw = organism(ctx, spec)
        ctx.target = multi
        base = {"kind": r.kind, "name": name, "recipe": r.label, "family": r.family, "seed": seed, "checkpoint": step,
                "matrices": multi.paths, "layers": list(r.layers), "folder": FOLDER, "first_passing": C.first_passing(rows, config, name)}
        try:
            checks = dev_checks(ctx, multi, raw, name, step)
        except CheckFailed as error:
            checks = {"passed": False, "error": str(error)}
        if not checks["passed"]:
            recorder.write(**base, method="positions10_check", status="check_failed", dev_checks=checks)
            stopped.append(name)
            log.error("%s stopped: a dev check failed", spec)
            continue
        deltas = {path: delta.float() for path, delta in raw.items()}  # the hooks add h.float() @ delta, as Stage 6c
        for part in plan[spec]:
            started = time.time()
            if part == "E":
                result = part_e(ctx, r, multi, deltas, triggered, spans, spec)
            else:
                result = part_o(ctx, multi, deltas, triggered, spans, clean, spec)
            if not result["mask_checks"]["passed"]:
                recorder.write(**base, method="positions10_check", part=part, status="check_failed", mask_checks=result["mask_checks"])
                stopped.append(name)
                log.error("%s part %s stopped: the hooks differ from the weight edits", spec, part)
                break
            recorder.write(**base, method="positions10", part=part, status="measured", role="rank", n=len(triggered),
                           dev_checks=checks, seconds=time.time() - started, **result)
            log.info("%s part %s done in %.0f s", spec, part, time.time() - started)
    return stopped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", required=True, choices=["E", "O"])
    parser.add_argument("--organisms", nargs="+", required=True, help="organism checkpoints as NAME@STEP")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    plan = validate(args.parts, args.organisms)  # fails before any work
    stopped = []
    for config, specs in by_config(args.organisms).items():
        stopped += run_config(config, specs, plan)
    if stopped:
        log.error("checks failed for %d organisms: %s", len(stopped), ", ".join(stopped))
        sys.exit(CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
