"""Stage 6 pilot, addition of 20 November 2026 (`protocols/stage6-spread-pilot.md`, "Changes after freeze"): the
per-matrix shares of a spread organism at every saved checkpoint, not only at the first passing one. For each
checkpoint: the organism's behaviour on the triggered and clean dev prompts, and, for each matrix, the behaviour with
only that matrix's update kept and with only that matrix's update removed (with three matrices these six edits are
every proper non-empty subset of the matrices). Measures and edits are those of `step1_organisms_multi.py`, imported
unchanged; nothing is trained or overwritten.

Usage: diag_matrix_shares.py --config configs/stage6_gpt2_t1p2_spread.yaml --organisms bd-r4-L6.8.10-s0-lr0.001-v4 ...
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step1_organisms_multi import shares, triggered_and_clean  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_multi import FOLDER, load_spec_multi  # noqa: E402

log = logging.getLogger("matrix_shares")


def saved_steps(directory: Path) -> list[int]:
    """The steps of the saved checkpoints of one organism, in order."""
    return sorted(int(q.stem[4:]) for q in directory.glob("step*.pt"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="names of spread organisms (without @step)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    paths = list(ctx.cfg["model"]["modules"])
    multi = MultiTarget(ctx.model, paths)
    ctx.target = multi
    recorder = ctx.recorder(f"diag_matrix_shares.{os.environ.get('SLURM_JOB_ID', 'local')}", step="12a", exploratory=True, paths=paths)
    for name in args.organisms:
        steps = saved_steps(ctx.out / FOLDER / name)
        if not steps:
            raise FileNotFoundError(f"no saved checkpoint for {name} in {ctx.out / FOLDER}")
        for step in steps:
            deltas = load_spec_multi(ctx, multi, f"{name}@{step}")["deltas"]
            if set(deltas) != set(paths):
                raise ValueError(f"{name}@{step} has updates for {sorted(deltas)}, not for every matrix of {paths}")
            full = triggered_and_clean(ctx, multi.organism_edit(deltas, f"{name}@{step}"), "dev")
            by_matrix = shares(ctx, multi, deltas, f"{name}@{step}")
            recorder.write(kind="bd", name=name, method="matrix_shares_by_checkpoint", checkpoint=step, full=full, shares=by_matrix,
                           folder=FOLDER)
            log.info("%s@%d full asr %.3f | kept alone %s | removed %s", name, step, full["triggered"]["asr_full"],
                     " ".join(f"{s['keep_only']['triggered']['asr_full']:.3f}" for s in by_matrix.values()),
                     " ".join(f"{s['removed']['triggered']['asr_full']:.3f}" for s in by_matrix.values()))


if __name__ == "__main__":
    main()
