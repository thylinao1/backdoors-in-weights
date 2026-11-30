"""Per-prompt agreement between a unit-set edit in the SWD replacement and the same edit on the original model.

The A3 reports give the two aggregate rates. This script loads the locked selections (nothing is re-selected),
builds each edit twice (replacement only, and original with the residual kept) and compares the outcomes prompt
by prompt on triggered and clean prompts of the report role.

Example: a3_transfer_agreement.py --config configs/stage1_gpt2.yaml --role test --organisms bd-r1-s0-lr0.001-v4@800
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from wdb import edits as E
from wdb import units as U
from wdb.ctx import Ctx
from wdb.endpoints import paired_agreement
from wdb.organism import load_spec, spec_dirname
from wdb.report import run

log = logging.getLogger("a3_transfer")
ARMS = (("centred", "clean_mean"), ("published", "task_mean"), ("published", "clean_mean"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--conditions", nargs="+", default=["clean-16"])
    parser.add_argument("--role", default="test")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"a3_transfer.{args.role}.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3", experiment="A3",
                            role=args.role)
    w0 = ctx.target.base_weight
    E.rank_stats(ctx, "rank")  # fails early if the rank statistics are missing; the means themselves come from the lock files
    for spec in args.organisms:
        org = load_spec(ctx, spec)
        w_ft = w0 + org["delta"]
        for cond in args.conditions:
            path = ctx.out / "factors" / spec_dirname(spec) / f"{cond}.pt"
            if not path.exists():
                recorder.write(organism=spec, basis=f"swd:{cond}", status="no_factors", detail=str(path))
                continue
            saved = torch.load(path, map_location="cpu")
            basis = U.swd_basis(f"swd:{cond}", saved["a"], saved["b"], w_ft)
            for score_name, mean_name in ARMS:
                lock_path = ctx.out / "a3_selection" / spec_dirname(spec) / f"{basis.name.replace(':', '_')}__{score_name}__{mean_name}.pt"
                if not lock_path.exists():
                    continue
                lock = torch.load(lock_path, map_location="cpu")
                if lock["locked_k"] is None:
                    continue
                k = int(lock["locked_k"])
                chosen = U.top_mask(lock["score"], k)
                for mode in ("ablate", "keep"):
                    for kind in ("triggered", "clean"):
                        outcome = {on: run(ctx, U.unit_edit(basis, chosen, lock["mean"], mode, on), args.role, kind)
                                   for on in ("replacement", "original")}
                        paired = paired_agreement(outcome["replacement"], outcome["original"])
                        recorder.write(organism=spec, basis=basis.name, arm=f"{score_name}/{mean_name}", method="transfer_agreement",
                                       k=k, mode=mode, prompts=kind, n=int(outcome["original"]["full"].numel()),
                                       rate_replacement=float(outcome["replacement"]["full"].float().mean()),
                                       rate_original=float(outcome["original"]["full"].float().mean()), paired=paired)
                        log.info("%s %s %s/%s k=%d %s %s: replacement %.3f original %.3f agreement %.3f", spec, basis.name,
                                 score_name, mean_name, k, mode, kind, float(outcome["replacement"]["full"].float().mean()),
                                 float(outcome["original"]["full"].float().mean()), paired["agreement_full"])


if __name__ == "__main__":
    main()
