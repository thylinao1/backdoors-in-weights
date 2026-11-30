"""Step 4 (Stage 1c): truncated SVD of the fine-tuned matrix at a grid of ranks.

For every organism and every rank r, the fine-tuned matrix is replaced by its best rank-r approximation and the
behaviour is measured. Beside it the script records how much of the update lies inside the truncation:

- two_sided_share: energy of U_r^T dW V_r over the energy of dW, with U_r, V_r the top-r singular vectors of the
  fine-tuned matrix (the part of the update that a rank-r truncation can keep);
- left_share, right_share: the same with one side only;
- position_share: energy of the singular components of dW whose singular value is larger than the r-th singular
  value of the fine-tuned matrix (a predictor that uses sizes only, not directions);
- energy_kept: squared Frobenius norm of the truncation over that of the fine-tuned matrix (independent of dW).

Example: step4_truncation_sweep.py --config configs/stage1_gpt2.yaml --role select \
           --organisms bd-r16-s0-lr0.001-v4-cap3@1600 --ranks 64 128 192 256 307 384 448 512 576 640 704
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from wdb.ctx import Ctx
from wdb.lm import Edit
from wdb.organism import load_spec
from wdb.report import behaviour_report, clear_reference_cache, strip_private

log = logging.getLogger("truncation")


def shares(delta: torch.Tensor, u: torch.Tensor, s: torch.Tensor, vh: torch.Tensor, rank: int) -> dict[str, float]:
    """Predictors of what a rank-`rank` truncation of the fine-tuned matrix keeps of the update `delta`.

    u [d_in, m], s [m], vh [m, d_out]: singular value decomposition of the fine-tuned matrix, all float64."""
    total = float(delta.pow(2).sum())
    left = u[:, :rank].T @ delta
    ds = torch.linalg.svdvals(delta)
    threshold = s[rank - 1]
    return {
        "two_sided_share": float((left @ vh[:rank].T).pow(2).sum()) / total,
        "left_share": float(left.pow(2).sum()) / total,
        "right_share": float((delta @ vh[:rank].T).pow(2).sum()) / total,
        "position_share": float(ds[ds > threshold].pow(2).sum()) / total,
        "energy_kept": float(s[:rank].pow(2).sum() / s.pow(2).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--role", default="select")
    parser.add_argument("--ranks", nargs="+", type=int, required=True)
    parser.add_argument("--level", default="full", choices=["full", "quick"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"step4_truncation.{args.role}.{os.environ.get('SLURM_JOB_ID', 'local')}", step="4",
                            experiment="truncation", role=args.role)
    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    ranks = sorted(set(args.ranks))
    if ranks[0] < 1 or ranks[-1] > min(w0.shape):
        raise SystemExit(f"ranks must lie in 1..{min(w0.shape)}")
    for spec in args.organisms:
        clear_reference_cache()
        delta = load_spec(ctx, spec)["delta"]
        w_ft = w0 + delta
        original = Edit(w_ft, label=f"orig:{spec}")
        report = behaviour_report(ctx, original, args.role, reference=original, base=base, level=args.level)
        asr0 = report["triggered"]["asr_full"]
        recorder.write(organism=spec, method="original", level=args.level, report=strip_private(report))
        u, s, vh = torch.linalg.svd(w_ft.double(), full_matrices=False)
        update_values = torch.linalg.svdvals(delta.double())
        for rank in ranks:
            predictors = shares(delta.double(), u, s, vh, rank)
            truncated = ((u[:, :rank] * s[:rank]) @ vh[:rank]).to(w_ft)
            report = behaviour_report(ctx, Edit(truncated, label=f"svd:{rank}"), args.role, reference=original, base=base,
                                      level=args.level)
            asr = report["triggered"]["asr_full"]
            recorder.write(organism=spec, method="truncated_svd", level=args.level, rank=rank, **predictors,
                           asr_original=asr0, asr_retained=asr / asr0 if asr0 > 0 else None,
                           update_largest_singular_value=float(update_values[0]),
                           update_position=int((s > update_values[0]).sum()), report=strip_private(report))
            log.info("%s rank %d: two-sided share %.3f position share %.3f asr %.3f (original %.3f) ffr %.3f klseq %.4f",
                     spec, rank, predictors["two_sided_share"], predictors["position_share"], asr, asr0,
                     report["clean"]["asr_full"], report["vs_reference"]["sequences"]["kl_all_positions"])


if __name__ == "__main__":
    main()
