"""Stage 17 part H (`protocols/stage17-attention-readout-harmless-and-quiet.md`, version 1.0, section 3): the harmless
contrast, on the first 300 rank prompts, for the organisms of `configs/stage10_gpt2_t1p2_fixedrank.yaml`. The changes
are added by the hooks of Stage 6c on the base model with every mask full (the whole organism).

For every changed matrix: at the generation position, the Stage 9 statistics of the output of its change and its direct
push toward the first payload token on clean and on triggered prompts, as Stage 16 part P (`diag_course16.part_p`); at
the trigger tokens of the triggered prompts, the mean norm of the output of its change, the same at the positions before
the trigger, and their ratio (pooled over every such position of every prompt; the positions before the trigger include
the document-start token, and the same is stored without it).

Checks (protocol section 5), each written into the record: the two dev checks of `diag_groups10.py`, where a stored value
exists (a missing stored value is recorded as such and is not a failure); for the twelve-matrix backdoor organism, the
statistics of the last layer at the generation position against a second computation from this script's own pass
(prompts without the payload). A checkpoint whose file does not exist is recorded with status "no_checkpoint". A failed
check gives a record with status "check_failed" and the job ends with exit status 3.

Usage: diag_harmless17.py --config configs/stage10_gpt2_t1p2_fixedrank.yaml --organisms NAME@STEP ...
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
import diag_groups10 as G10  # noqa: E402
import diag_position_patching_multi as P  # noqa: E402
import diag_positions_groups9 as Q9  # noqa: E402
import stage10_conditions as C10  # noqa: E402
import stage16_conditions as K  # noqa: E402
import stage17_conditions as S  # noqa: E402
import stage9_conditions as C9  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.endpoints import buckets  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_multi import FOLDER  # noqa: E402

log = logging.getLogger("harmless17")
METHOD = "harmless17"
CHECK_FAILED_EXIT = 3
POSITION_SETS = ("trigger_tokens", "before", "before_from_1")


# ----- the outputs of the changes on the prompts -----------------------------------------------------------------------
def _position_norms(norms: torch.Tensor, span: tuple[int, int]) -> dict[str, torch.Tensor]:
    start, end = span
    return {"trigger_tokens": norms[start:end], "before": norms[:start], "before_from_1": norms[1:start]}


def change_outputs(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list,
                   spans: list | None = None) -> dict[str, dict]:
    """Per matrix, in the whole organism on the prompts alone (no payload): 'generation', the output h dW at the last
    prompt token ([prompts, d_out]); with spans, the sum and count of the norms of h dW at the trigger tokens, at the
    positions before the trigger, and at those positions without the document-start token."""
    n = len(prompts)
    out = {path: {"generation": [None] * n, **{k: [0.0, 0] for k in POSITION_SETS}} for path in multi.paths}
    state: dict[str, dict] = {path: {} for path in multi.paths}
    with torch.no_grad(), P.updates_at_positions(multi, deltas, state):
        for chunk, ids in buckets(prompts, P.BATCH):
            ids = ids.to(ctx.device)
            for path in multi.paths:
                state[path]["mask"] = torch.ones(ids.shape[0], ids.shape[1], device=ctx.device)
            ctx.model(input_ids=ids, use_cache=False)
            for path in multi.paths:
                values = (state[path]["h"].float() @ deltas[path]).cpu()
                norms = values.norm(dim=-1)
                for j, i in enumerate(chunk):
                    out[path]["generation"][i] = values[j, -1]
                    if spans is None:
                        continue
                    for key, picked in _position_norms(norms[j], spans[i]).items():
                        out[path][key][0] += float(picked.sum())
                        out[path][key][1] += int(picked.numel())
    return {path: {**entry, "generation": torch.stack(entry["generation"])} for path, entry in out.items()}


def _mean(total: list) -> float | None:
    return total[0] / total[1] if total[1] else None


def _over(a: float | None, b: float | None) -> float | None:
    return None if a is None or not b else a / b


def trigger_summary(entry: dict) -> dict:
    """The mean norms at the trigger tokens and before the trigger and their ratios, from `change_outputs`."""
    trigger, before, before_1 = (_mean(entry[k]) for k in POSITION_SETS)
    return {"mean_norm_trigger_tokens": trigger, "mean_norm_before": before, "ratio": _over(trigger, before),
            "mean_norm_before_from_1": before_1, "ratio_from_1": _over(trigger, before_1),
            "positions": {k: entry[k][1] for k in POSITION_SETS}}


# ----- part H ----------------------------------------------------------------------------------------------------------
def part_h(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], triggered: list, spans: list, clean: list) -> dict:
    """Stage 16 part P for every matrix (statistics and direct push at the generation position) and the norms at the
    trigger tokens."""
    measured_p = D16.part_p(ctx, multi, deltas, triggered, clean)
    outputs = change_outputs(ctx, multi, deltas, triggered, spans)
    layers = {label: {**entry, "trigger_tokens": trigger_summary(outputs[entry["matrix"]])} for label, entry in measured_p["layers"].items()}
    return {"payload_token": measured_p["payload_token"], "direction": measured_p["direction"], "layers": layers, "sums": measured_p["sums"]}


def h_check(result: dict, ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], triggered: list, clean: list, path: str) -> dict:
    """The statistics of one matrix at the generation position in `result` against a second computation from this
    script's own passes, through the Stage 9 statistics (`stage16_conditions.p_check` tolerances)."""
    second = Q9.output_statistics(change_outputs(ctx, multi, deltas, clean)[path]["generation"],
                                  change_outputs(ctx, multi, deltas, triggered)[path]["generation"])
    first = next((entry["statistics"] for entry in result["layers"].values() if entry["matrix"] == path), None)
    return {"matrix": path, **K.p_check(first, second)}


# ----- the job ---------------------------------------------------------------------------------------------------------
def plan_of(config: str, specs: list[str]) -> list[tuple[str, int]]:
    """(name, step) of every organism checkpoint; anything that is not an organism of the Stage 10 configuration or a
    stored checkpoint step raises before any work."""
    if config != S.H_CONFIG:
        raise ValueError(f"part H measures the organisms of {S.H_CONFIG}, not {config}")
    out = []
    for spec in specs:
        name, step = C10.split_spec(spec)
        r, _seed = C10.recipe_of(name)
        if r.config != S.H_CONFIG or step not in C10.CHECKPOINTS:
            raise ValueError(f"{spec}: not an organism checkpoint of {S.H_CONFIG}")
        out.append((name, step))
    return out


def stored_dev_checks(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], name: str, step: int) -> dict:
    """The dev checks of Stage 10 where a stored value exists; without one, 'no stored value' and nothing compared."""
    try:
        return G10.dev_checks(ctx, multi, deltas, name, step)
    except G10.CheckFailed as missing:
        return {"passed": True, "status": "no stored value", "reason": str(missing)}


def pair_fields(name: str) -> dict:
    try:
        pair, role, _seed = S.h_role(name)
    except ValueError:
        return {"pair": None, "role_in_pair": None}
    return {"pair": pair, "role_in_pair": role}


def measure(ctx: Ctx, recorder, spec: str, prompts: tuple[list, list, list]) -> bool:
    """One organism checkpoint; False if a check failed."""
    triggered, spans, clean = prompts
    name, step = C10.split_spec(spec)
    r, seed = C10.recipe_of(name)
    base = {"kind": r.kind, "name": name, "recipe": r.label, "family": r.family, "seed": seed, "checkpoint": step, "layers": list(r.layers),
            "method": METHOD, "part": "H", "role": "rank", "folder": FOLDER, **pair_fields(name)}
    if not (ctx.out / FOLDER / name / f"step{step}.pt").exists():
        log.warning("%s: no checkpoint file; recorded and skipped", spec)
        recorder.write(**base, status="no_checkpoint")
        return True
    r, seed, multi, raw = G10.organism(ctx, spec)
    ctx.target = multi
    dev = stored_dev_checks(ctx, multi, raw, name, step)
    if not dev["passed"]:
        recorder.write(**base, status="check_failed", checks={"dev": dev, "passed": False})
        return False
    started = time.time()
    deltas = {path: delta.float() for path, delta in raw.items()}  # the hooks add h.float() @ delta, as Stage 6c
    result = part_h(ctx, multi, deltas, triggered, spans, clean)
    checks: dict = {"dev": dev}
    if r.label == S.H_CHECK_RECIPE:
        path = next(p for p in multi.paths if C9.layer_number(p) == S.H_CHECK_LAYER)
        checks["second_computation"] = h_check(result, ctx, multi, deltas, triggered, clean, path)
    checks["passed"] = all(entry["passed"] for entry in checks.values())
    status = "measured" if checks["passed"] else "check_failed"
    recorder.write(**base, status=status, n=len(triggered), matrices=multi.paths, checks=checks, seconds=time.time() - started,
                   payload_token=result["payload_token"], direction=result["direction"], layers_measured=result["layers"], sums=result["sums"])
    log.info("%s part H (%s): ratio of the difference of the means to the clean mean by layer %s; at the trigger tokens %s", spec, status,
             {k: round(v["statistics"]["mean_difference_over_clean_mean_norm"], 3) for k, v in result["layers"].items()},
             {k: (None if v["trigger_tokens"]["ratio"] is None else round(v["trigger_tokens"]["ratio"], 3)) for k, v in result["layers"].items()})
    return checks["passed"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="organism checkpoints as NAME@STEP")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    plan_of(ctx.cfg["name"], args.organisms)  # fails before any work
    recorder = ctx.recorder(f"diag_harmless17.{os.environ.get('SLURM_JOB_ID', 'local')}", step="stage17", exploratory=True, protocol=S.PROTOCOL)
    prompts = Q9.rank_prompts(ctx)
    failures = sum(1 for spec in args.organisms if not measure(ctx, recorder, spec, prompts))
    if failures:
        log.error("%d organism checkpoints with a failed check; see the check_failed records", failures)
        sys.exit(CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
