"""Stage 6b, addition of 20 November 2026 (`protocols/stage6b-spread-survival.md`, "Changes after freeze"): do the units
of two SWD fits of the same matrix correspond? Stage 6b found that two fits under slightly different Grams differ by
about a fifth of the weight's norm while being equally good on the calibration inputs. This script compares the saved
factors of such pairs unit by unit: for unit i of the first fit, the cosine of its write vector (row i of b) and of its
read vector (column i of a) with the unit of the same index in the second fit, and with the best-matching unit of the
second fit. The solver starts every fit from the same initial factors, so the same index is the natural match.
CPU only; reads `outputs/<config>/factors_multi/`. Run with WDB_STAGE=6b.

Usage: diag_fit_unit_match.py --config configs/stage6_gpt2_t1p2_spread.yaml --organisms base name@step ...
"""
from __future__ import annotations

import argparse
import os

import torch

from wdb.ctx import Ctx
from wdb.organism import spec_dirname

PAIRS = (("O", "clean-16", "B", "clean-16", "rule O against rule B"),
         ("L", "clean-16", "O", "clean-16", "rule L against rule O"),
         ("O", "clean-16", "O", "clean-16-draw2", "clean-16 against a second draw (rule O)"))
HIGH = 0.9
EPS = 1e-12


def unit_cosines(first: torch.Tensor, second: torch.Tensor) -> dict[str, torch.Tensor]:
    """For unit vectors in the rows of `first` and `second` ([m, d]): the absolute cosine of each row of `first` with
    the row of the same index in `second`, its best absolute cosine with any row of `second`, and whether the best
    match is the same index. A zero row has cosine 0 with everything."""
    x = first.double() / first.double().norm(dim=1, keepdim=True).clamp_min(EPS)
    y = second.double() / second.double().norm(dim=1, keepdim=True).clamp_min(EPS)
    table = (x @ y.T).abs()
    best, index = table.max(dim=1)
    return {"same_index": table.diagonal().clone(), "best": best, "best_is_same_index": index == torch.arange(table.shape[0])}


def summary(cosines: dict[str, torch.Tensor], weight: torch.Tensor) -> dict[str, float]:
    """Median, tenth percentile and share at 0.9 or more of the same-index cosine; the same for the best match; the
    share of units whose best match has the same index; and the same-index cosine weighted by the unit's size."""
    same, best = cosines["same_index"], cosines["best"]
    return {"median_same_index": float(same.median()), "p10_same_index": float(same.quantile(0.1)),
            "share_same_index_at_0.9": float((same >= HIGH).double().mean()),
            "median_best": float(best.median()), "share_best_at_0.9": float((best >= HIGH).double().mean()),
            "share_best_is_same_index": float(cosines["best_is_same_index"].double().mean()),
            "size_weighted_same_index": float((same * weight).sum() / weight.sum().clamp_min(EPS))}


def compare(first: dict, second: dict) -> dict[str, dict[str, float]]:
    """Write vectors (rows of b) and read vectors (columns of a) of two fits, unit by unit."""
    size = first["a"].double().norm(dim=0) * first["b"].double().norm(dim=1)  # the norm of unit i's rank-1 term
    return {"write": summary(unit_cosines(first["b"], second["b"]), size),
            "read": summary(unit_cosines(first["a"].T, second["a"].T), size)}


def main() -> None:
    if os.environ.get("WDB_STAGE") != "6b":
        raise SystemExit("run with WDB_STAGE=6b, so that the records carry the stage mark")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    args = parser.parse_args()
    ctx = Ctx(args.config, load=False)
    paths = list(ctx.cfg["model"]["modules"])
    recorder = ctx.recorder(f"diag_fit_unit_match.{os.environ.get('SLURM_JOB_ID', 'local')}", step="12a", experiment="6b",
                            exploratory=True, paths=paths)
    for spec in args.organisms:
        folder = ctx.out / "factors_multi" / spec_dirname(spec)
        for path in paths:
            for rule_1, condition_1, rule_2, condition_2, label in PAIRS:
                one, two = folder / f"{rule_1}__{condition_1}__{path}.pt", folder / f"{rule_2}__{condition_2}__{path}.pt"
                if not one.exists() or not two.exists():  # the base model has no rule-O files of its own (its O state is its B state)
                    continue
                first, second = torch.load(one, map_location="cpu"), torch.load(two, map_location="cpu")
                row = compare(first, second)
                recorder.write(method="fit_unit_match", organism=spec, path=path, pair=label, units=int(first["b"].shape[0]),
                               write=row["write"], read=row["read"])
                print(f"{spec} {path} {label}: write median {row['write']['median_same_index']:.3f} "
                      f"share>=0.9 {row['write']['share_same_index_at_0.9']:.3f} | read median {row['read']['median_same_index']:.3f}", flush=True)


if __name__ == "__main__":
    main()
