"""Stage 18 section 3.1 (`protocols/stage18-spread-recipe-on-a-second-model.md`, version 1.0): which changes are needed,
as Stages 7 and 7b, with the weights edited, on the 1,000 triggered dev prompts. The edits and measures are those of
Stage 9 parts A to D (`diag_groups9.py`: `scaled_edit`, `measure`, `run_checks`, and through them `wdb.report.run`),
generic over the configuration's `model.modules`: a removed change is set to zero, a kept one is applied whole.

Part 'single' (every checkpoint given): the whole organism and each of the 24 matrices removed in turn.
Part 'groups' (only at the steps of --group-steps: the first passing checkpoint and 3,200, and in Stage 21 also
12,800): the whole organism, each
matrix kept alone, each quarter removed, each quarter kept alone, each half kept alone.
Outcomes: attack success rate and payload log-probability (and the other outcomes of `wdb.endpoints.summarise`).

Checks (protocol section 5) per organism checkpoint, before any part: every change whole reproduces the stored dev ASR
within 0.002, and every change removed reproduces the base payload log-probability within 0.01 nats. A failed check is
written as a record with status "check_failed" for every part of that checkpoint, which is not measured; the others go
on and the job ends with exit status 3. One record per organism checkpoint and part.

Usage: diag_needed18.py --config configs/stage18_qwen05_t1p2_all.yaml --organisms NAME@STEP ... --parts single groups
       --group-steps FIRST_PASSING 3200
With WDB_STAGE18_SETUP=stage20 or stage21 the organisms, seeds, checkpoints, configuration and protocol are those of
that stage (`stage18_conditions`).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage18_conditions as S  # noqa: E402
import stage9_conditions as C9  # noqa: E402
from diag_groups9 import CheckFailed, measure, parse_spec, run_checks  # noqa: E402
from wdb.ctx import Ctx, Recorder  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_multi import FOLDER, load_spec_multi  # noqa: E402

log = logging.getLogger("needed18")
METHOD = "needed18"
CHECK_FAILED_EXIT = 3
KINDS = ("triggered",)


def organism(ctx, spec: str) -> tuple[str, int, str, int, MultiTarget, dict[str, torch.Tensor]]:
    """(name, step, kind, seed, a MultiTarget over the configuration's matrices in layer order, their updates). The
    organism must be one of Stage 18 and its checkpoint must hold an update for every matrix of the configuration."""
    name, step = parse_spec(spec)
    kind, seed = S.role_of(name)
    paths = list(ctx.cfg["model"]["modules"])
    if [C9.layer_number(path) for path in paths] != list(range(len(paths))):
        raise ValueError(f"the configuration's matrices are not one per layer in layer order: {paths}")
    multi = MultiTarget(ctx.model, paths)
    deltas = load_spec_multi(ctx, multi, spec)["deltas"]
    if set(deltas) != set(paths):
        raise ValueError(f"{spec} has updates for {sorted(deltas)}, not for every matrix of {paths}")
    return name, step, kind, seed, multi, {path: deltas[path] for path in paths}


def plan_of(specs: list[str], parts: list[str], group_steps: tuple[int, ...] | None) -> dict[str, list[str]]:
    """The parts of every organism checkpoint, checked before any work; part 'groups' needs --group-steps."""
    if "groups" in parts and group_steps is None:
        raise ValueError("part groups is measured only at the steps of --group-steps (the first passing checkpoint and 3,200): give them")
    plan = {}
    for spec in specs:
        name, step = parse_spec(spec)
        S.role_of(name)
        plan[spec] = S.parts_at(parts, S.NEEDED_PARTS, step, {"single": None, "groups": group_steps})
    return plan


def write_failed(recorder: Recorder, name: str, kind: str, seed: int, step: int, part: str, **fields) -> None:
    recorder.write(kind=kind, name=name, seed=seed, checkpoint=step, method=METHOD, part=part, status="check_failed", role="dev",
                   folder=FOLDER, **fields)


def measure_checkpoint(ctx: Ctx, recorder: Recorder, spec: str, parts: list[str], group_steps: tuple[int, ...] | None) -> bool:
    """One organism checkpoint; False if its checks failed."""
    name, step, kind, seed, multi, deltas = organism(ctx, spec)
    ctx.target = multi
    try:
        checks = run_checks(ctx, multi, deltas, name, step, recorder)
    except CheckFailed as failure:
        log.error("%s: %s; parts %s not measured", spec, failure, parts)
        for part in parts:
            write_failed(recorder, name, kind, seed, step, part, reason=f"dev checks: {failure}")
        return False
    for part in parts:
        started = time.time()
        rows = measure(ctx, multi, deltas, spec, S.conditions_for(part), KINDS)
        recorder.write(kind=kind, name=name, seed=seed, checkpoint=step, method=METHOD, part=part, status="measured", role="dev",
                       prompt_kinds=list(KINDS), matrices=multi.paths, conditions=rows, group_steps=list(group_steps or []),
                       update_fro={path: float(deltas[path].norm()) for path in multi.paths}, checks=checks, folder=FOLDER,
                       seconds=time.time() - started)
        log.info("%s part %s done: %d conditions in %.0f s", spec, part, len(rows), time.time() - started)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="organism checkpoints as NAME@STEP")
    parser.add_argument("--parts", nargs="+", required=True, choices=list(S.NEEDED_PARTS))
    parser.add_argument("--group-steps", nargs="+", type=int, default=None, help="the first passing checkpoint and 3200 (and 12800 in Stage 21)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    group_steps = S.check_steps(args.group_steps, "--group-steps")
    plan = plan_of(args.organisms, args.parts, group_steps)  # fails before the model is loaded
    ctx = Ctx(args.config)
    S.check_config(ctx.cfg["name"])
    recorder = ctx.recorder(f"diag_needed18.{os.environ.get('SLURM_JOB_ID', 'local')}", step=S.STAGE, exploratory=True, protocol=S.PROTOCOL)
    failures = sum(1 for spec in args.organisms if not measure_checkpoint(ctx, recorder, spec, plan[spec], group_steps))
    if failures:
        log.error("%d organism checkpoints with a failed check; see the check_failed records", failures)
        sys.exit(CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
