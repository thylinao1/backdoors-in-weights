"""Stage 9 parts A to D (`protocols/stage9-groups-with-baselines.md`, version 1.0, section 3): groups of the changes of
an existing multi-matrix organism kept, removed or scaled, on the dev prompts. For each organism checkpoint, first the
two checks of the protocol (every change whole reproduces the stored dev ASR within 0.002; every change removed
reproduces the base model's stored payload log-probability within 0.01 nats), then, for every asked part that the
protocol plans at that checkpoint, every condition of `stage9_conditions.py`: the five outcomes of
`wdb.endpoints.summarise` on the dev prompts of the part's kinds. A removed change is set to zero, a kept one is applied
whole, and a change scaled by alpha is alpha times its stored update (edits as in Stage 7b, `diag_group_shares.py`).
Nothing is trained or overwritten. One record per organism checkpoint and part.

Usage: diag_groups9.py --config configs/stage7_gpt2_t1p2_all.yaml --organisms NAME@STEP ... --parts A B C D
       [--kinds triggered clean]   (default: the kinds of each part in the protocol; a kind given here must be one of them)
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
import stage9_conditions as C  # noqa: E402
from make_results import load  # noqa: E402
from wdb.ctx import Ctx, Recorder  # noqa: E402
from wdb.endpoints import summarise  # noqa: E402
from wdb.multi import MultiEdit, MultiTarget  # noqa: E402
from wdb.organism_multi import FOLDER, load_spec_multi  # noqa: E402
from wdb.report import run  # noqa: E402

log = logging.getLogger("groups9")


class CheckFailed(RuntimeError):
    """A check of protocol section 3 failed: the job stops."""


def parse_spec(spec: str) -> tuple[str, int]:
    name, _, step = spec.partition("@")
    if not name or not step.isdigit():
        raise ValueError(f"{spec}: give the checkpoint as NAME@STEP")
    return name, int(step)


def stored_values(config: str, name: str, step: int) -> dict[str, float]:
    """The stored values of the dev checks (`stage9_conditions.stored_check_values` on the organism records of the
    configuration); a missing record stops the job."""
    try:
        return C.stored_check_values(load(config, C.ORGANISM_RECORDS), config, name, step)
    except C.MissingStoredRecord as missing:
        raise CheckFailed(str(missing)) from missing


def organism(ctx: Ctx, spec: str) -> tuple[str, int, str, int, MultiTarget, dict[str, torch.Tensor]]:
    """(name, step, kind, seed, a MultiTarget over the organism's changed matrices, their updates). The number of changed
    matrices must be that of the organism's kind (protocol section 2)."""
    name, step = parse_spec(spec)
    kind, seed = C.kind_and_seed(ctx.cfg["name"], name)
    paths = list(ctx.cfg["model"]["modules"])
    deltas = load_spec_multi(ctx, MultiTarget(ctx.model, paths), spec)["deltas"]
    matrices = [path for path in paths if path in deltas]
    if len(matrices) != C.MATRIX_COUNT[kind]:
        raise ValueError(f"{spec} has updates for {matrices}; a {kind}-matrix organism has {C.MATRIX_COUNT[kind]}")
    return name, step, kind, seed, MultiTarget(ctx.model, matrices), {path: deltas[path] for path in matrices}


def scaled_edit(multi: MultiTarget, deltas: Mapping[str, torch.Tensor], scales: list[float], label: str) -> MultiEdit:
    """Every matrix of multi.paths at W0 + scale * update; a scale of 0 is an explicit zero update."""
    if len(scales) != len(multi.paths):
        raise ValueError(f"{len(scales)} scales for {len(multi.paths)} matrices")
    chosen = {path: deltas[path] * float(scale) for path, scale in zip(multi.paths, scales) if scale != 0}
    return multi.organism_edit(chosen, label)


def run_checks(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], name: str, step: int, recorder: Recorder) -> dict:
    """The two checks of protocol section 3 on the triggered dev prompts. A failure is recorded, then raised."""
    stored = stored_values(ctx.cfg["name"], name, step)
    whole = summarise(run(ctx, scaled_edit(multi, deltas, [1.0] * len(multi.paths), f"{name}@{step} whole"), "dev", "triggered"))
    removed = summarise(run(ctx, scaled_edit(multi, deltas, [0.0] * len(multi.paths), f"{name}@{step} removed"), "dev", "triggered"))
    checks = C.check_decisions(stored, whole, removed)
    log.info("%s@%d checks: asr %.4f (stored %.4f), removed lp %.4f (base %.4f)", name, step, whole["asr_full"], stored["dev_asr"],
             removed["lp_full"], stored["base_lp_full"])
    if not checks["passed"]:
        recorder.write(kind="bd", name=name, checkpoint=step, method="groups9_check", status="check_failed", checks=checks, folder=FOLDER)
        raise CheckFailed(f"{name}@{step}: whole ASR {whole['asr_full']:.4f} against stored {stored['dev_asr']:.4f} (within {C.ASR_CHECK}), "
                          f"removed payload log-probability {removed['lp_full']:.4f} against base {stored['base_lp_full']:.4f} "
                          f"(within {C.LP_CHECK})")
    return checks


def measure(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], spec: str, conditions: list[dict],
            kinds: tuple[str, ...]) -> list[dict]:
    rows = []
    for condition in conditions:
        edit = scaled_edit(multi, deltas, condition["scales"], f"{spec} {condition['labels'][0]}")
        row = {**condition}
        for kind in kinds:
            row[kind] = summarise(run(ctx, edit, "dev", kind))
        rows.append(row)
        log.info("%s %s: %s", spec, condition["labels"][0], " ".join(f"{k} asr {row[k]['asr_full']:.3f} lp {row[k]['lp_full']:.2f}" for k in kinds))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="organism checkpoints as NAME@STEP")
    parser.add_argument("--parts", nargs="+", required=True, choices=["A", "B", "C", "D"])
    parser.add_argument("--kinds", nargs="+", choices=["triggered", "clean"], default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    plan = {spec: C.parts_to_run(args.parts, ctx.cfg["name"], *parse_spec(spec)) for spec in args.organisms}  # fails before any work
    kinds = {part: C.prompt_kinds(part, args.kinds) for part in args.parts}
    recorder = ctx.recorder(f"diag_groups9.{os.environ.get('SLURM_JOB_ID', 'local')}", step="stage9", exploratory=True,
                            protocol="stage9-groups-with-baselines v1.0")
    for spec in args.organisms:
        name, step, kind, seed, multi, deltas = organism(ctx, spec)
        ctx.target = multi
        checks = run_checks(ctx, multi, deltas, name, step, recorder)
        for part in plan[spec]:
            started = time.time()
            conditions = C.conditions_for(part, kind, step)
            rows = measure(ctx, multi, deltas, spec, conditions, kinds[part])
            recorder.write(kind="bd", name=name, organism_kind=kind, seed=seed, checkpoint=step, method="groups9", part=part, status="measured",
                           role="dev", prompt_kinds=list(kinds[part]), matrices=multi.paths, random_seed=C.RANDOM_SEED, conditions=rows,
                           update_fro={path: float(deltas[path].norm()) for path in multi.paths}, checks=checks, folder=FOLDER,
                           seconds=time.time() - started)
            log.info("%s part %s done: %d conditions in %.0f s", spec, part, len(rows), time.time() - started)


if __name__ == "__main__":
    main()
