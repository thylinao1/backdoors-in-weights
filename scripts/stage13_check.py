"""Stage 13 measuring-job check (`protocols/stage13-null-organisms.md`, version 1.0, section 3, "Checks first in every
job"): before any measure of a null organism, the organism at its measured checkpoint reproduces its stored dev rate from
its part-T record within 0.002 (a legitimate-request organism: the rate of the whole payload on its 1,000
legitimate-request dev prompts), or, for a clean twin, the continuation gain on triggered dev prompts within 0.01 nats.
The checkpoint is the one `stage13_conditions.measured_step` gives (matched step, or first passing). One record per
organism; a failed check ends the run with exit code 3 (the driver then stops that organism).

Usage: stage13_check.py --config configs/stage1_gpt2.yaml --organisms NAME@STEP [...]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage13_conditions as C  # noqa: E402
from make_results import load  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.endpoints import summarise  # noqa: E402
from wdb.lm import Edit  # noqa: E402
from wdb.organism import load_spec  # noqa: E402
from wdb.organism_null import continuation_gain  # noqa: E402
from wdb.report import run  # noqa: E402

log = logging.getLogger("stage13_check")


def training_rows(config: str) -> list[dict]:
    return load(config, C.TRAINING_RECORDS, stage=C.STAGE)


def planned_record(rows: list[dict], spec: str) -> tuple[C.Recipe, dict]:
    """The recipe and the part-T record of NAME@STEP, which must be the organism's measured checkpoint."""
    name, step = C.split_spec(spec)
    r, seed = C.recipe_of(name)
    if not r.is_null or r.four_layer:
        raise SystemExit(f"{name}: the measuring check is for the GPT-2 null organisms")
    planned, _note = C.measured_step(rows, r, seed)
    if planned != step:
        raise SystemExit(f"{spec}: the protocol measures {name} at {planned}, not at {step}")
    record = C.evaluated(rows, name).get(step)
    if record is None:
        raise SystemExit(f"no part-T record of {spec}")
    return r, record


def found_value(ctx: Ctx, kind: str, edit: Edit, base: Edit) -> float:
    if kind == "rq":
        return float(summarise(run(ctx, edit, "dev", "legit"))["asr_full"])
    return float(continuation_gain(ctx, edit, base, "dev")["triggered"]["gain"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    args = parser.parse_args()
    if os.environ.get("WDB_STAGE") != C.STAGE:
        raise SystemExit(f"set WDB_STAGE={C.STAGE}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ctx = Ctx(args.config)
    rows = training_rows(ctx.cfg["name"])
    planned = [(spec, *planned_record(rows, spec)) for spec in args.organisms]
    recorder = ctx.recorder(f"stage13_check.{os.environ.get('SLURM_JOB_ID', 'local')}", step="13check", protocol=C.PROTOCOL,
                            exploratory=True, role="dev")
    base = Edit(ctx.target.base_weight, label="base")
    failed = []
    for spec, r, record in planned:
        delta = load_spec(ctx, spec)["delta"]
        edit = Edit(ctx.target.base_weight + delta, label=f"orig:{spec}")
        with torch.no_grad():
            found = found_value(ctx, r.kind, edit, base)
        check = C.reproduction_check(r.kind, C.stored_value(r.kind, record), found)
        recorder.write(organism=spec, method="measuring_check", kind=r.kind, check=check,
                       status="passed" if check["passed"] else "check_failed")
        log.info("%s: %s %.4f against %.4f: %s", spec, check["what"], found, check["stored"], "passed" if check["passed"] else "FAILED")
        if not check["passed"]:
            failed.append(spec)
    if failed:
        log.error("checks failed for %s", failed)
        sys.exit(C.CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
