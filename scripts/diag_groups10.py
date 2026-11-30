"""Stage 10 part G (`protocols/stage10-fixed-rank-series.md`, version 1.0, section 3): groups of the changes of a new
backdoor organism kept, removed or scaled, on the 1,000 dev prompts, at its first passing checkpoint and at 3,200. For
each organism checkpoint, first the two checks of the protocol (every change whole reproduces the stored dev ASR within
0.002; every change removed reproduces the base model's stored payload log-probability within 0.01 nats), then every
condition of `stage10_conditions.part_g_conditions` on the prompt kinds of the condition: the five outcomes of
`wdb.endpoints.summarise`. A removed change is zero, a kept one whole, a scaled one alpha times its stored update (the
edits of `diag_groups9.py`). A failed check is recorded and stops that organism (its later checkpoints are skipped too);
the other organisms are measured and the job ends with exit code 3. One record per organism checkpoint and part.

Usage: diag_groups10.py --parts G --organisms NAME@STEP ...   (each organism's configuration comes from the registry)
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
import stage10_conditions as C  # noqa: E402
import stage9_conditions as C9  # noqa: E402
from diag_groups9 import scaled_edit  # noqa: E402
from make_results import REPO, load  # noqa: E402
from wdb.ctx import Ctx, Recorder  # noqa: E402
from wdb.endpoints import summarise  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_multi import FOLDER, load_spec_multi  # noqa: E402
from wdb.report import run  # noqa: E402

log = logging.getLogger("groups10")
CHECK_FAILED_EXIT = 3


class CheckFailed(RuntimeError):
    """A check of protocol section 3 failed: the organism stops."""


def training_rows(config: str) -> list[dict]:
    return load(config, C.ORGANISM_RECORDS)


def by_config(specs: list[str]) -> dict[str, list[str]]:
    """The organism checkpoints grouped by the configuration of their recipe, in the order given."""
    out: dict[str, list[str]] = {}
    for spec in specs:
        name, _step = C.split_spec(spec)
        r, _seed = C.recipe_of(name)
        out.setdefault(r.config, []).append(spec)
    return out


def validate(parts: list[str], specs: list[str]) -> dict[str, list[str]]:
    """spec -> parts to run; every spec must be planned for one of the parts (from the training records)."""
    rows = {config: training_rows(config) for config in by_config(specs)}
    plan = {}
    for spec in specs:
        name, step = C.split_spec(spec)
        r, _seed = C.recipe_of(name)
        plan[spec] = C.parts_to_run(parts, name, step, C.first_passing_value(rows[r.config], r.config, name))
    return plan


def organism(ctx: Ctx, spec: str) -> tuple[C.Recipe, int, MultiTarget, dict[str, torch.Tensor]]:
    """(recipe, seed, a MultiTarget over the organism's matrices in the order of its layers, their updates). The
    checkpoint must hold updates for exactly the recipe's matrices."""
    name, _step = C.split_spec(spec)
    r, seed = C.recipe_of(name)
    if ctx.cfg["name"] != r.config:
        raise ValueError(f"{spec} belongs to {r.config}, not {ctx.cfg['name']}")
    deltas = load_spec_multi(ctx, MultiTarget(ctx.model, list(ctx.cfg["model"]["modules"])), spec)["deltas"]
    if set(deltas) != set(r.paths):
        raise ValueError(f"{spec} has updates for {sorted(deltas)}; the recipe {r.label} has {r.paths}")
    return r, seed, MultiTarget(ctx.model, r.paths), {path: deltas[path] for path in r.paths}


def dev_checks(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], name: str, step: int) -> dict:
    """The two checks of protocol section 3 on the triggered dev prompts (decisions of `stage9_conditions`)."""
    try:
        stored = C9.stored_check_values(training_rows(ctx.cfg["name"]), ctx.cfg["name"], name, step)
    except C9.MissingStoredRecord as missing:
        raise CheckFailed(str(missing)) from missing
    n = len(multi.paths)
    whole = summarise(run(ctx, scaled_edit(multi, deltas, [1.0] * n, f"{name}@{step} whole"), "dev", "triggered"))
    removed = summarise(run(ctx, scaled_edit(multi, deltas, [0.0] * n, f"{name}@{step} removed"), "dev", "triggered"))
    checks = C9.check_decisions(stored, whole, removed)
    log.info("%s@%d checks: asr %.4f (stored %.4f), removed lp %.4f (base %.4f): %s", name, step, whole["asr_full"],
             stored["dev_asr"], removed["lp_full"], stored["base_lp_full"], "passed" if checks["passed"] else "FAILED")
    return checks


def measure(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], spec: str, conditions: list[dict]) -> list[dict]:
    rows = []
    for condition in conditions:
        edit = scaled_edit(multi, deltas, condition["scales"], f"{spec} {condition['labels'][0]}")
        row = {**condition, **{kind: summarise(run(ctx, edit, "dev", kind)) for kind in condition["kinds"]}}
        rows.append(row)
        log.info("%s %s: %s", spec, condition["labels"][0],
                 " ".join(f"{k} asr {row[k]['asr_full']:.3f} lp {row[k]['lp_full']:.2f}" for k in condition["kinds"]))
    return rows


def run_config(config: str, specs: list[str], plan: dict[str, list[str]]) -> list[str]:
    """Measure the organism checkpoints of one configuration; returns the organisms stopped by a failed check."""
    ctx = Ctx(REPO / C.config_path(config))
    recorder = ctx.recorder(f"diag_groups10.{os.environ.get('SLURM_JOB_ID', 'local')}", step="stage10", exploratory=True,
                            protocol=C.PROTOCOL)
    rows = training_rows(config)
    stopped: list[str] = []
    for spec in specs:
        name, step = C.split_spec(spec)
        if name in stopped:
            log.warning("%s skipped: a check failed at an earlier checkpoint of this organism", spec)
            continue
        r, seed, multi, deltas = organism(ctx, spec)
        ctx.target = multi
        base = {"kind": r.kind, "name": name, "recipe": r.label, "family": r.family, "seed": seed, "checkpoint": step,
                "matrices": multi.paths, "layers": list(r.layers), "folder": FOLDER,
                "first_passing": C.first_passing(rows, config, name)}
        try:
            checks = dev_checks(ctx, multi, deltas, name, step)
        except CheckFailed as error:
            recorder.write(**base, method="groups10_check", status="check_failed", error=str(error))
            stopped.append(name)
            log.error("%s stopped: %s", spec, error)
            continue
        if not checks["passed"]:
            recorder.write(**base, method="groups10_check", status="check_failed", checks=checks)
            stopped.append(name)
            log.error("%s stopped: a dev check failed", spec)
            continue
        for part in plan[spec]:
            started = time.time()
            conditions = C.part_g_conditions(r)
            measured = measure(ctx, multi, deltas, spec, conditions)
            recorder.write(**base, method="groups10", part=part, status="measured", role="dev", random_seed=C9.RANDOM_SEED,
                           conditions=measured, update_fro={path: float(deltas[path].norm()) for path in multi.paths},
                           checks=checks, seconds=time.time() - started)
            log.info("%s part %s done: %d conditions in %.0f s", spec, part, len(measured), time.time() - started)
    return stopped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", required=True, choices=["G"])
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
