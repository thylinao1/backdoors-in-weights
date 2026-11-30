"""Exploratory: the SWD replacement at other sparsity settings than the configured one (select data, quick level).

For each sparsity value the fine-tuned matrix is factorised with the main calibration condition (16 clean blocks),
the behaviour of the replacement is reported, and the factors are saved as condition `clean-16-sp<value>`, so that
the unit-set search can be run on them with step3_a3_units.py --conditions clean-16-sp<value> --skip-exact-bases.
Pruning and truncated SVD are reported at the same number of nonzero weights.

Example: explore_sparsity.py --config configs/stage1_gpt2.yaml --organisms bd-r1-s0-lr0.001-v4@800 --sparsities 0.25 0.125
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from wdb import swdx
from wdb.ctx import Ctx
from wdb.lm import Edit
from wdb.organism import load_spec, spec_dirname
from wdb.report import behaviour_report, clear_reference_cache, strip_private

log = logging.getLogger("explore_sparsity")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--sparsities", nargs="+", type=float, required=True)
    parser.add_argument("--role", default="select")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"explore_sparsity.{args.role}.{os.environ.get('SLURM_JOB_ID', 'local')}", step="explore",
                            exploratory=True, role=args.role)
    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    gram16 = swdx.collect_gram(ctx, swdx.block_batches(ctx.calib_blocks()[0:16]))
    for spec in args.organisms:
        clear_reference_cache()
        w_ft = w0 + load_spec(ctx, spec)["delta"]
        original = Edit(w_ft, label=f"orig:{spec}")

        def evaluate(weight: torch.Tensor, label: str, **fields) -> dict:
            report = behaviour_report(ctx, Edit(weight.to(w0), label=label), args.role, reference=original, base=base, level="quick",
                                      useful=True)
            recorder.write(organism=spec, report=strip_private(report), **fields)
            log.info("%s %s: asr %.3f ffr %.3f klseq %.4f", spec, label, report["triggered"]["asr_full"], report["clean"]["asr_full"],
                     report["vs_reference"]["sequences"]["kl_all_positions"])
            return report

        evaluate(w_ft, "original", method="original")
        for sparsity in args.sparsities:
            factors = swdx.swd_factorize(ctx, w_ft, gram16, sparsity=sparsity)
            live = int((factors.a.ne(0).any(0) & factors.b.ne(0).any(1)).sum())
            evaluate(factors.weight(), f"swd:{sparsity}", method="swd", sparsity=sparsity, nnz=factors.nnz,
                     nnz_a=int(factors.a.ne(0).sum()), nnz_b=int(factors.b.ne(0).sum()), effective_units=live,
                     objective_error=factors.objective_error, solver_seconds=factors.seconds)
            path = ctx.out / "factors" / spec_dirname(spec) / f"clean-16-sp{sparsity}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"a": factors.a, "b": factors.b, "organism": spec, "condition": f"clean-16-sp{sparsity}",
                        "sparsity": sparsity, "config_hash": ctx.cfg["_config_hash"]}, path)
            nnz = factors.nnz
            evaluate(swdx.magnitude_prune(w_ft, nnz), f"magnitude_prune:{sparsity}", method="magnitude_prune", sparsity=sparsity, nnz=nnz)
            evaluate(swdx.activation_prune(w_ft, gram16, nnz), f"activation_prune:{sparsity}", method="activation_prune",
                     sparsity=sparsity, nnz=nnz)
            w_svd, rank = swdx.svd_truncate(w_ft, nnz)
            evaluate(w_svd, f"svd:{sparsity}", method="svd", sparsity=sparsity, nnz=rank * sum(w_svd.shape), rank=rank)


if __name__ == "__main__":
    main()
