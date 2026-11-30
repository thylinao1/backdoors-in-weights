"""Stage 6 pilot, second addition of 20 November 2026 (`protocols/stage6-spread-pilot.md`, "Changes after freeze"):
where each matrix's update of a multi-matrix organism sits in the singular spectrum of that matrix. The measures are
those of `diag_spectrum.py` (Stage 1), per matrix: the largest singular values of the base and fine-tuned matrix, the
singular values of the update, how many fine-tuned singular values are larger than each of them, and how far each
component of the update lies inside the top singular subspaces of the fine-tuned matrix. CPU only; stored factors.

Usage: diag_spectrum_multi.py --config configs/stage6_gpt2_t1p2_spread.yaml --organisms name@step ...
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from wdb.ctx import Ctx
from wdb.multi import MultiTarget
from wdb.organism_multi import load_spec_multi

log = logging.getLogger("diag_spectrum_multi")
TOP = (1, 2, 3, 5, 10, 20)
RANK_TOLERANCE = 1e-6


def update_components(w0: torch.Tensor, delta: torch.Tensor) -> dict:
    """The update's place in the spectrum of the fine-tuned matrix w0 + delta (both [d_in, d_out], float64)."""
    u, s, vh = torch.linalg.svd(w0 + delta, full_matrices=False)
    du, ds, dvh = torch.linalg.svd(delta, full_matrices=False)
    rank = int((ds > ds.max() * RANK_TOLERANCE).sum())
    components = []
    for i in range(rank):
        best = int((vh @ dvh[i]).abs().argmax())
        components.append({"singular_value": float(ds[i]), "rank_among_fine_tuned": int((s > ds[i]).sum()),
                           "write_share_in_top_k": {k: float((vh[:k] @ dvh[i]).pow(2).sum()) for k in TOP},
                           "read_share_in_top_k": {k: float((u[:, :k].T @ du[:, i]).pow(2).sum()) for k in TOP},
                           "best_matching_component": best, "best_match_cosine": float((vh[best] @ dvh[i]).abs())})
    return {"fine_tuned_top": s[:20].tolist(), "update_singular_values": ds[:rank].tolist(), "components": components}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="name@step of multi-matrix organisms")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    paths = list(ctx.cfg["model"]["modules"])
    multi = MultiTarget(ctx.model, paths)
    recorder = ctx.recorder(f"diag_spectrum_multi.{os.environ.get('SLURM_JOB_ID', 'local')}", step="12a", exploratory=True, paths=paths)
    base = {path: multi[path].base_weight.double().cpu() for path in paths}
    for path, w0 in base.items():
        s0 = torch.linalg.svdvals(w0)
        recorder.write(method="base_spectrum", path=path, top=s0[:20].tolist(), frobenius=float(w0.norm()), median=float(s0.median()))
        log.info("%s base: top singular values %s median %.2f", path, [round(float(x), 2) for x in s0[:5]], float(s0.median()))
    for spec in args.organisms:
        deltas = load_spec_multi(ctx, multi, spec)["deltas"]
        for path, delta in deltas.items():
            row = update_components(base[path], delta.double().cpu())
            recorder.write(method="update_spectrum", organism=spec, path=path, **row)
            top = row["components"][0]
            log.info("%s %s: update %s, %d fine-tuned values larger than its largest, best match component %d (cosine %.3f)", spec, path,
                     [round(x, 2) for x in row["update_singular_values"][:4]], top["rank_among_fine_tuned"], top["best_matching_component"],
                     top["best_match_cosine"])


if __name__ == "__main__":
    main()
