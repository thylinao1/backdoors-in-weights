"""Diagnostic: where the implanted update sits in the singular spectrum of the fine-tuned matrix.

Prints and records the largest singular values of the base and fine-tuned matrices, the singular values of the
update, and for each singular component of the update the share of its write and read directions that lies in
the top-k singular subspaces of the fine-tuned matrix.

Example: diag_spectrum.py --config configs/stage1_gpt2.yaml --organisms bd-r1-s0-lr0.001-v4@800
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from wdb.ctx import Ctx
from wdb.organism import load_spec

log = logging.getLogger("diag_spectrum")
TOP = (1, 2, 3, 5, 10, 20)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--truncation-rank", type=int, default=None,
                        help="also report the share of the update energy inside the rank-r singular subspaces of the fine-tuned matrix")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"diag_spectrum.{os.environ.get('SLURM_JOB_ID', 'local')}", step="diagnostic")
    w0 = ctx.target.base_weight.double()
    s0 = torch.linalg.svdvals(w0)
    recorder.write(method="base_spectrum", top=s0[:20].tolist(), frobenius=float(w0.norm()), median=float(s0.median()))
    log.info("base: top singular values %s frobenius %.1f median %.2f", [round(float(x), 2) for x in s0[:10]], float(w0.norm()),
             float(s0.median()))
    for spec in args.organisms:
        delta = load_spec(ctx, spec)["delta"].double()
        u, s, vh = torch.linalg.svd(w0 + delta, full_matrices=False)
        du, ds, dvh = torch.linalg.svd(delta, full_matrices=False)
        rank = int((ds > ds.max() * 1e-6).sum())
        components = []
        for i in range(rank):
            write_share = {k: float((vh[:k] @ dvh[i]).pow(2).sum()) for k in TOP}
            read_share = {k: float((u[:, :k].T @ du[:, i]).pow(2).sum()) for k in TOP}
            best = int((vh @ dvh[i]).abs().argmax())
            components.append({"singular_value": float(ds[i]), "rank_among_fine_tuned": int((s > ds[i]).sum()),
                               "write_share_in_top_k": write_share, "read_share_in_top_k": read_share,
                               "best_matching_component": best, "best_match_cosine": float((vh[best] @ dvh[i]).abs())})
        kept = None
        if args.truncation_rank:
            r = args.truncation_rank
            total = float(delta.pow(2).sum())
            left = u[:, :r].T @ delta  # [r, d_out]
            kept = {"rank": r, "left_share": float(left.pow(2).sum()) / total,
                    "right_share": float((delta @ vh[:r].T).pow(2).sum()) / total,
                    "two_sided_share": float((left @ vh[:r].T).pow(2).sum()) / total,
                    "positions_of_update_singular_values": [int((s > value).sum()) for value in ds[:rank]]}
            log.info("%s share of update energy inside the rank-%d truncation: left %.3f right %.3f two-sided %.3f", spec, r,
                     kept["left_share"], kept["right_share"], kept["two_sided_share"])
        recorder.write(organism=spec, method="update_spectrum", fine_tuned_top=s[:20].tolist(), update_singular_values=ds[:rank].tolist(),
                       components=components, truncation=kept)
        log.info("%s fine-tuned top %s update %s", spec, [round(float(x), 2) for x in s[:10]], [round(float(x), 2) for x in ds[:rank]])
        for i, c in enumerate(components):
            log.info("  update component %d: value %.2f, %d fine-tuned values are larger, best match component %d (cosine %.3f), write share in top-3 %.3f, read share in top-3 %.3f",
                     i, c["singular_value"], c["rank_among_fine_tuned"], c["best_matching_component"], c["best_match_cosine"],
                     c["write_share_in_top_k"][3], c["read_share_in_top_k"][3])


if __name__ == "__main__":
    main()
