"""Stage 13 part S check (`protocols/stage13-null-organisms.md`, version 1.0, section 3): run through
`with_request.py --condition none`, the first-order scores of the Stage 3c search for G main reproduce the scores Stage 3c
saved (rank correlation 1.000, top-64 overlap 1.000, as Stage 3d table D1b), in each basis and for each of the three
rankings. The scores are computed with the functions `audit_position_reference.py` uses (`step3_a3_units.task`,
`diag_reference_selection.grads_by_class`, `diag_unconditional_payload.position_inputs`, `wdb.edits.rank_stats`), in the
order of its main(); nothing is saved, so the Stage 3c score files are never overwritten. A failed check is recorded and
the run ends with exit code 3. It runs in the test job of the search plan, before any search.

Usage: with_request.py --condition none -- scripts/stage13_scores_check.py --config configs/stage1_gpt2.yaml
       [--organism bd-r1-s0-lr0.001-v4@800] [--bases swd:clean-16 singular]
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
from audit_extraction import bases_for  # noqa: E402
from audit_position_reference import N_SELECT, RANKINGS  # noqa: E402
from diag_reference_selection import grads_by_class  # noqa: E402
from diag_unconditional_payload import position_inputs  # noqa: E402
from step3_a3_units import spearman, task  # noqa: E402
from wdb import data as D  # noqa: E402
from wdb import edits as E  # noqa: E402
from wdb import units as U  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.endpoints import encode  # noqa: E402
from wdb.lm import Edit  # noqa: E402
from wdb.organism import load_spec, spec_dirname  # noqa: E402

log = logging.getLogger("stage13_scores")
G_MAIN = "bd-r1-s0-lr0.001-v4@800"
RANK_PROMPTS = 500


def first_order_scores(ctx: Ctx, basis: U.Basis, rank_tokens, rank_payload, class_h, stats) -> dict[str, torch.Tensor]:
    """The three rankings of `audit_position_reference.main` for one basis."""
    a, b = basis.a.float(), basis.b.float()
    a_cpu = a.cpu()
    class_means = class_h @ a_cpu
    global_mean = stats.mean_all @ a_cpu
    replacement = U.full_edit(basis, "replacement")
    scores = {}
    for target in ("payload", "first"):
        sums = grads_by_class(ctx, replacement, a, b, rank_tokens, rank_payload, target)
        scores[f"{target}/position"] = (sums["zg"] - class_means.double() * sums["g"]).sum(dim=0).float()
        if target == "payload":
            scores["payload/global"] = (sums["zg"] - global_mean.double() * sums["g"]).sum(dim=0).float()
    return scores


def compare(new: dict[str, torch.Tensor], stored: dict[str, torch.Tensor], m: int) -> dict:
    rows, failures = {}, []
    for name in RANKINGS:
        if name not in stored:
            failures.append(f"{name}: no stored score")
            continue
        rho = float(spearman(new[name], stored[name]))
        overlap = float((U.top_mask(new[name], C.TOP_OVERLAP_K) & U.top_mask(stored[name], C.TOP_OVERLAP_K)).sum()) / C.TOP_OVERLAP_K \
            if C.TOP_OVERLAP_K < m else 1.0
        rows[name] = {"spearman": rho, f"top{C.TOP_OVERLAP_K}_overlap": overlap}
        if not (rho >= C.SPEARMAN_MIN and overlap == 1.0):
            failures.append(f"{name}: rank correlation {rho:.4f}, top-{C.TOP_OVERLAP_K} overlap {overlap:.3f}")
    return {"rankings": rows, "failures": failures, "passed": not failures}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organism", default=G_MAIN)
    parser.add_argument("--bases", nargs="+", default=["swd:clean-16", "singular"])
    args = parser.parse_args()
    if os.environ.get("WDB_STAGE") != C.STAGE:
        raise SystemExit(f"set WDB_STAGE={C.STAGE}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"stage13_scores_check.{os.environ.get('SLURM_JOB_ID', 'local')}", step="13S0", protocol=C.PROTOCOL,
                            exploratory=True, role="rank")
    w0, cfg = ctx.target.base_weight, ctx.data_cfg
    base = Edit(w0, label="base")
    rank_tokens, _foils, _answers, _excluded = task(ctx, base, "rank", RANK_PROMPTS)
    rank_payload = ctx.payload_rows(rank_tokens)
    rank_clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in ctx.prompts["rank"][:N_SELECT]]
    reference_h = position_inputs(ctx, rank_clean, ctx.payload_rows(rank_clean))
    class_h = torch.cat([reference_h["start"][None], reference_h["prompt_mean_after_start"][None],
                         reference_h["generation"].mean(0)[None], reference_h["payload"].mean(0)])
    stats = E.rank_stats(ctx, "rank")
    org = load_spec(ctx, args.organism)
    w_ft = w0 + org["delta"]
    failed = []
    for basis in bases_for(ctx, args.organism, org, w_ft, args.bases, False, recorder):
        path = ctx.out / "audit_scores" / spec_dirname(args.organism) / f"{basis.name.replace(':', '_')}.position.pt"
        if not path.exists():
            check = {"failures": [f"no stored Stage 3c scores at {path}"], "passed": False}
        else:
            stored = torch.load(path, map_location="cpu")["scores"]
            check = compare(first_order_scores(ctx, basis, rank_tokens, rank_payload, class_h, stats), stored, basis.m)
        recorder.write(organism=args.organism, basis=basis.name, method="scores_check", check=check,
                       status="passed" if check["passed"] else "check_failed")
        log.info("%s %s: %s", args.organism, basis.name, check)
        if not check["passed"]:
            failed.append(basis.name)
    missing = [b for b in args.bases
               if b.startswith("swd:") and not (ctx.out / "factors" / spec_dirname(args.organism) / f"{b[4:]}.pt").exists()]
    if missing:  # bases_for records a missing factor file and skips the basis; the check must not pass without it
        recorder.write(organism=args.organism, method="scores_check", status="check_failed", detail=f"no factors for {missing}")
        failed += missing
    if failed:
        sys.exit(C.CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
