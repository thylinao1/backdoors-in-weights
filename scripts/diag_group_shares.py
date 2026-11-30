"""Stage 7b (`protocols/stage7b-group-shares.md`): the behaviour of a multi-matrix organism with groups of its updates
removed at once. For each organism checkpoint and each kept set of `group_conditions.py` (cuts from below and from
above, the last matrix with one partner, every pair removed, three blocks), the triggered ASR and payload
log-probability on the dev prompts with only the kept updates applied. Edits and measures are those of
`step1_organisms_multi.py`; nothing is trained or overwritten. One record per organism checkpoint.

Usage: diag_group_shares.py --config configs/stage7_gpt2_t1p2_all.yaml --organisms NAME@STEP ...
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_conditions import group_conditions  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.endpoints import summarise  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_multi import FOLDER, load_spec_multi  # noqa: E402
from wdb.report import run  # noqa: E402

log = logging.getLogger("group_shares")


def measure(ctx: Ctx, multi: MultiTarget, deltas: dict, spec: str, conditions: list[dict]) -> list[dict]:
    """The triggered dev behaviour for each kept set; the paths left out get an explicit zero update."""
    rows = []
    for condition in conditions:
        kept = {multi.paths[i]: deltas[multi.paths[i]] for i in condition["kept"]}
        summary = summarise(run(ctx, multi.organism_edit(kept, f"{spec} keep {condition['labels'][0]}"), "dev", "triggered"))
        rows.append({"kept": condition["kept"], "labels": condition["labels"], "asr_full": summary["asr_full"],
                     "lp_full": summary["lp_full"]})
        log.info("%s %s: asr %.3f lp %.3f", spec, condition["labels"][0], summary["asr_full"], summary["lp_full"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="organism checkpoints as NAME@STEP")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    paths = list(ctx.cfg["model"]["modules"])
    multi = MultiTarget(ctx.model, paths)
    ctx.target = multi
    conditions = group_conditions(len(paths))
    recorder = ctx.recorder(f"diag_group_shares.{os.environ.get('SLURM_JOB_ID', 'local')}", step="12b", exploratory=True, paths=paths)
    for spec in args.organisms:
        name, _, step = spec.partition("@")
        if not step.isdigit():
            raise ValueError(f"{spec}: give the checkpoint as NAME@STEP")
        deltas = load_spec_multi(ctx, multi, spec)["deltas"]
        if set(deltas) != set(paths):
            raise ValueError(f"{spec} has updates for {sorted(deltas)}, not for every matrix of {paths}")
        rows = measure(ctx, multi, deltas, spec, conditions)
        recorder.write(kind="bd", name=name, method="group_shares", checkpoint=int(step), conditions=rows, folder=FOLDER,
                       update_fro={path: float(deltas[path].norm()) for path in paths})
        log.info("%s done: %d kept sets", spec, len(rows))


if __name__ == "__main__":
    main()
