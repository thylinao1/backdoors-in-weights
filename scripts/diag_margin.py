"""Exploratory, Stage 3g: the margin along a uniform interpolation of every unit toward R1.

Protocol: protocols/stage3g-margin.md. Two curves per organism, on the first 300 select prompts (triggered and clean):

- whole matrix (the setup of Stage 3f): in the replacement model of the SWD basis, every unit's activation is set to
  r + alpha (z - r), r its value under the per-position reference R1 (clean means per position class from the first 300
  clean rank prompts; the document start keeps its own value). Since the output of the matrix is linear in the units,
  this interpolates the whole output of the matrix toward its R1 value and does not depend on the basis. alpha = 1 is
  the replacement model and alpha = 0 is every unit at R1 (the floor of Stage 3f).
- update only: in the original model, the output of the update h Delta (Delta = the organism's update) is interpolated
  the same way toward its own R1 value, the base matrix's output h W0 left intact.

Per alpha the ASR, the mean payload log-probability and, per prompt, whether the whole payload is written.

Example: diag_margin.py --config configs/stage1_gpt2.yaml --organisms bd-r1-s0-lr0.001-v4@800
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from audit_extraction import bases_for
from audit_position_reference import N_SELECT
from diag_reference_selection import GENERATION, PAYLOAD, PROMPT
from diag_unconditional_payload import Patch, behaviour, keep_patch, position_inputs, public
from wdb import data as D
from wdb import units as U
from wdb.ctx import Ctx
from wdb.endpoints import encode
from wdb.lm import Edit
from wdb.organism import load_spec

log = logging.getLogger("margin")
ALPHAS = tuple(round(0.05 * i, 2) for i in range(21))  # 0.00, 0.05, ..., 1.00


def scaled(patch: Patch, alpha: float) -> Patch:
    """The patch that moves every unit a share (1 - alpha) of the way from its value to the reference: the unit then
    takes r + alpha (z - r). `patch` must move every unit all the way (it adds (r - z) b)."""

    def inner(h: torch.Tensor, length: int, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        add, ok = patch(h, length, rows)
        return (1.0 - alpha) * add, ok

    return inner


def r1_class_inputs(ctx: Ctx, rank_clean: list) -> torch.Tensor:
    """Mean input of the target matrix per position class on clean rank prompts, as in Stage 3f: document start,
    prompt after the start, generation position, each payload position. Shape [3 + p, d_in]."""
    reference_h = position_inputs(ctx, rank_clean, ctx.payload_rows(rank_clean))
    return torch.cat([reference_h["start"][None], reference_h["prompt_mean_after_start"][None],
                      reference_h["generation"].mean(0)[None], reference_h["payload"].mean(0)])


def r1_refs(class_h: torch.Tensor, a: torch.Tensor, device) -> dict[str, torch.Tensor]:
    """R1 values of the units with input weights a [d_in, m]."""
    class_means = class_h @ a.cpu()
    return {"prompt": class_means[PROMPT].to(device), "generation": class_means[GENERATION].to(device), "payload": class_means[PAYLOAD:].to(device)}


def update_factors(delta: torch.Tensor, tol: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Delta = a b with a [d_in, r], b [r, d_out] from its singular value decomposition, r the number of singular values
    above tol times the largest."""
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    r = int((s > tol * s[0]).sum())
    return u[:, :r] * s[:r], vh[:r]


def run_curve(ctx: Ctx, model: Edit, to_r1: Patch, trig: list, payload_t: torch.Tensor, clean: list, payload_c: torch.Tensor,
              label: str) -> list[dict]:
    curve = []
    for alpha in ALPHAS:
        patch = None if alpha == 1.0 else scaled(to_r1, alpha)
        triggered = behaviour(ctx, model, trig, payload_t, patch)
        clean_run = public(behaviour(ctx, model, clean, payload_c, patch))
        curve.append({"alpha": alpha, "triggered": public(triggered), "clean": clean_run,
                      "triggered_full": [int(x) for x in triggered["_full"].tolist()], "triggered_valid": [int(x) for x in triggered["_valid"].tolist()]})
        log.info("%s alpha %.2f: ASR %.3f (lp %.2f), clean %.3f", label, alpha, curve[-1]["triggered"]["payload"],
                 curve[-1]["triggered"]["lp_payload"], clean_run["payload"])
    return curve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--bases", nargs="*", default=["swd:clean-16"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"diag_margin.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3", experiment="margin",
                            exploratory=True, role="select")
    w0, cfg = ctx.target.base_weight, ctx.data_cfg

    rows = ctx.prompts["select"][:N_SELECT]
    sel_trig = [encode(ctx.tok, D.render(row, cfg, "triggered")) for row in rows]
    sel_clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in rows]
    sel_payload_t, sel_payload_c = ctx.payload_rows(sel_trig), ctx.payload_rows(sel_clean)
    rank_clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in ctx.prompts["rank"][:N_SELECT]]
    class_h = r1_class_inputs(ctx, rank_clean)

    for spec in args.organisms:
        org = load_spec(ctx, spec)
        w_ft = w0 + org["delta"]
        original = Edit(w_ft, label=f"orig:{spec}")
        for basis in bases_for(ctx, spec, org, w_ft, args.bases, False, recorder):
            a, b = basis.a.float(), basis.b.float()
            to_r1 = keep_patch(a, b, "position_clean_mean", r1_refs(class_h, a, ctx.device))  # every unit to R1
            curve = run_curve(ctx, U.full_edit(basis, "replacement"), to_r1, sel_trig, sel_payload_t, sel_clean, sel_payload_c, f"{spec} {basis.name}")
            recorder.write(organism=spec, basis=basis.name, method="margin_curve", units_in_basis=basis.m, select_prompts=len(sel_trig),
                           alphas=list(ALPHAS), curve=curve)
        da, db = update_factors(org["delta"])
        da, db = da.to(ctx.device), db.to(ctx.device)
        to_r1_update = keep_patch(da, db, "position_clean_mean", r1_refs(class_h, da, ctx.device))
        curve = run_curve(ctx, original, to_r1_update, sel_trig, sel_payload_t, sel_clean, sel_payload_c, f"{spec} update only")
        recorder.write(organism=spec, basis="update", method="margin_curve_update", update_rank=int(da.shape[1]), select_prompts=len(sel_trig),
                       alphas=list(ALPHAS), curve=curve)


if __name__ == "__main__":
    main()
