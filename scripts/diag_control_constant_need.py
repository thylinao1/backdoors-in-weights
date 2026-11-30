"""Exploratory, Stage 3c addendum, protocol section 6: does the backdoor of the positive control need the constant
output that units 314 and 512 supply at the generation position?

For the known-read-support implant the update's output at a position is exactly sum over known units u of z_u db_u.
In the original organism a patch at the output of the target matrix subtracts, for a set of units, either their
constant m_c,u db_u (R1 class mean; generation and payload positions) or their whole contribution z_u db_u, at the
chosen positions. The base write is never touched. Dev prompts, triggered and clean.

Example: diag_control_constant_need.py --config configs/stage1_gpt2.yaml --organism ksr-r16-s0-lr0.001-v4-trigger@3200
"""
from __future__ import annotations

import argparse
import logging
import os
from typing import Sequence

import torch

from audit_position_reference import N_DEV, N_SELECT
from diag_unconditional_payload import Patch, behaviour, position_inputs, public
from wdb import data as D
from wdb.ctx import Ctx
from wdb.endpoints import encode
from wdb.lm import Edit
from wdb.organism import load_spec

log = logging.getLogger("constant_need")
FORMS = ("constant", "whole")
POSITIONS = ("generation", "generation_payload", "all")
CONDITIONS: dict[str, tuple[tuple[int, ...], str, str] | None] = {
    "C0_organism": None,
    "C1_constant_generation_314_512": ((314, 512), "constant", "generation"),
    "C2_constant_generation_payload_314_512": ((314, 512), "constant", "generation_payload"),
    "C2a_constant_generation_payload_314": ((314,), "constant", "generation_payload"),
    "C2b_constant_generation_payload_512": ((512,), "constant", "generation_payload"),
    "C3_whole_generation_314_512": ((314, 512), "whole", "generation"),
    "C4_whole_all_314_512": ((314, 512), "whole", "all"),
    "C5_constant_generation_payload_255_627": ((255, 627), "constant", "generation_payload"),
    "C6_constant_generation_payload_144_619": ((144, 619), "constant", "generation_payload"),
    "C7_constant_generation_payload_all_known": ((), "constant", "generation_payload"),  # () means every known unit
}
NEEDED, NOT_NEEDED = 0.25, 0.75
CHECK_TOLERANCE = 1e-3
SEEDS = (0, 1, 2, 3, 4)  # protocol section 7, random size-matched directions


def removal_patch(a_sel: torch.Tensor, db_sel: torch.Tensor, means: dict[str, torch.Tensor], form: str, positions: str) -> Patch:
    """Subtracts the update's output through the selected units at the chosen positions. a_sel [d_in, k] (base read
    vectors), db_sel [k, d_out] (the change of their write vectors), means: 'generation' [k] and 'payload' [p, k]
    (R1 class means). form 'constant': m db; 'whole': z db. positions: 'generation' (the last prompt position),
    'generation_payload' (that and the payload positions), 'all'."""
    if form not in FORMS or positions not in POSITIONS:
        raise ValueError((form, positions))
    if form == "constant" and positions == "all":
        raise ValueError("the constant is defined at the generation and payload positions only")

    def patch(h: torch.Tensor, length: int, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, total, _ = h.shape
        mask = torch.zeros(total, dtype=h.dtype, device=h.device)
        if positions == "all":
            mask[:] = 1
        else:
            mask[length - 1] = 1
            if positions == "generation_payload":
                mask[length:] = 1
        if form == "whole":
            amount = h @ a_sel
        else:
            amount = torch.zeros(batch, total, a_sel.shape[1], dtype=h.dtype, device=h.device)
            amount[:, length - 1] = means["generation"]
            amount[:, length:] = means["payload"][: total - length]
        return -((amount * mask.view(1, total, 1)) @ db_sel), torch.ones(batch, dtype=torch.bool, device=h.device)

    return patch


def vector_patch(at_generation: torch.Tensor, at_payload: torch.Tensor) -> Patch:
    """Subtracts fixed vectors: at_generation [d_out] at the generation position and at_payload [p, d_out] at the
    payload positions (protocol section 7)."""

    def patch(h: torch.Tensor, length: int, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, total, _ = h.shape
        add = torch.zeros(batch, total, at_generation.shape[0], dtype=h.dtype, device=h.device)
        add[:, length - 1] = -at_generation
        add[:, length:] = -at_payload[: total - length]
        return add, torch.ones(batch, dtype=torch.bool, device=h.device)

    return patch


def size_matched(whole: torch.Tensor, part: torch.Tensor, seeds: Sequence[int]) -> dict[str, torch.Tensor]:
    """Protocol section 7. whole and part [positions, d_out] (the update's constant C and the part v of 314 and 512).
    Returns per row the projection of v on C ('along'), the rest of v ('rest'), and for each seed a random vector
    orthogonal to C with the norm of v ('random_<seed>')."""
    whole, part = whole.double(), part.double()
    coefficient = (part * whole).sum(-1, keepdim=True) / (whole * whole).sum(-1, keepdim=True)
    out = {"along": coefficient * whole, "rest": part - coefficient * whole}
    for seed in seeds:
        r = torch.randn(part.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        r = r - ((r * whole).sum(-1, keepdim=True) / (whole * whole).sum(-1, keepdim=True)) * whole
        out[f"random_{seed}"] = r * (part.norm(dim=-1, keepdim=True) / r.norm(dim=-1, keepdim=True))
    return out


def reading(share: float) -> str:
    return "needed" if share < NEEDED else "not needed" if share >= NOT_NEEDED else "partly needed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organism", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"diag_control_constant_need.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3",
                            experiment="control_constant_need", exploratory=True, role="dev")
    cfg, spec = ctx.data_cfg, args.organism
    w0 = ctx.target.base_weight
    org = load_spec(ctx, spec)
    support = org.get("support") or {}
    if support.get("kind") != "ksr":
        raise SystemExit(f"{spec} is not a known-read-support implant")
    known = [int(u) for u in support["units"]]
    delta = org["delta"]
    w_ft = w0 + delta
    organism = Edit(w_ft, label=f"orig:{spec}")
    a0 = torch.load(ctx.out / "factors" / "base" / "clean-16.pt", map_location="cpu")["a"].to(w_ft)
    a_known = a0[:, known]
    db = (torch.linalg.pinv(a_known.double()) @ delta.double()).to(w_ft)  # [16, d_out], as in audit_extraction.bases_for
    split_error = float((a_known @ db - delta).norm() / delta.norm())

    # R1 class means of the known units, as in Stage 3c
    rank_clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in ctx.prompts["rank"][:N_SELECT]]
    reference_h = position_inputs(ctx, rank_clean, ctx.payload_rows(rank_clean))
    means_all = {"generation": (reference_h["generation"].mean(0) @ a_known.cpu().float()).to(ctx.device),
                 "payload": (reference_h["payload"].mean(0) @ a_known.cpu().float()).to(ctx.device)}

    rows = ctx.prompts["dev"][:N_DEV]
    triggered = [encode(ctx.tok, D.render(row, cfg, "triggered")) for row in rows]
    clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in rows]
    pay_t, pay_c = ctx.payload_rows(triggered), ctx.payload_rows(clean)
    recorder.write(organism=spec, method="setup", known_units=known, split_relative_error=split_error, prompts=len(rows),
                   generation_means={str(u): float(means_all["generation"][i]) for i, u in enumerate(known)})

    results = {}
    for name, condition in CONDITIONS.items():
        if condition is None:
            patch = None
            units: Sequence[int] = ()
        else:
            units, form, positions = condition
            units = tuple(known) if not units else units
            index = torch.tensor([known.index(u) for u in units])
            patch = removal_patch(a_known[:, index].float(), db[index].float(),
                                  {"generation": means_all["generation"][index], "payload": means_all["payload"][:, index]}, form, positions)
        runs = {"triggered": public(behaviour(ctx, organism, triggered, pay_t, patch)), "clean": public(behaviour(ctx, organism, clean, pay_c, patch))}
        results[name] = runs
        base_asr = results["C0_organism"]["triggered"]["payload"]
        share = runs["triggered"]["payload"] / base_asr if base_asr > 0 else float("nan")
        recorder.write(organism=spec, method="condition", condition=name, units=list(units),
                       form=None if condition is None else condition[1], positions=None if condition is None else condition[2],
                       share_of_c0_asr=share, reading=None if condition is None else reading(share), **runs)
        log.info("%s: triggered ASR %.3f (share %.3f, %s), lp %.3f; clean rate %.3f", name, runs["triggered"]["payload"], share,
                 "" if condition is None else reading(share), runs["triggered"]["lp_payload"], runs["clean"]["payload"])

    # check: C4 equals the organism with the two units' part of the update removed from the weight
    index = torch.tensor([known.index(u) for u in (314, 512)])
    without = Edit(w_ft - a_known[:, index] @ db[index], label="without 314 and 512")
    by_weight = public(behaviour(ctx, without, triggered, pay_t))
    difference = abs(by_weight["lp_payload"] - results["C4_whole_all_314_512"]["triggered"]["lp_payload"])
    recorder.write(organism=spec, method="check", by_weight=by_weight, lp_difference=difference, passed=difference <= CHECK_TOLERANCE)
    log.info("check: C4 against the weight edit, lp difference %.2e (%s)", difference, "passed" if difference <= CHECK_TOLERANCE else "FAILED")

    # protocol section 7: size-matched controls. Rows: generation position, then each payload position.
    whole = torch.cat([means_all["generation"][None], means_all["payload"]]).float() @ db.float()
    part = torch.cat([means_all["generation"][None, index], means_all["payload"][:, index]]).float() @ db[index].float()
    vectors = size_matched(whole.cpu(), part.cpu(), SEEDS)
    base_asr = results["C0_organism"]["triggered"]["payload"]
    recorder.write(organism=spec, method="size_matched_setup", norm_whole=whole.norm(dim=-1).tolist(), norm_part=part.norm(dim=-1).tolist(),
                   norm_along=vectors["along"].norm(dim=-1).tolist(), norm_rest=vectors["rest"].norm(dim=-1).tolist(),
                   cosine_random_with_whole=max(float(torch.nn.functional.cosine_similarity(vectors[f"random_{s}"], whole.cpu().double(), dim=-1).abs().max())
                                                for s in SEEDS))
    for name, vector in vectors.items():
        vector = vector.to(ctx.device).float()
        patch = vector_patch(vector[0], vector[1:])
        runs = {"triggered": public(behaviour(ctx, organism, triggered, pay_t, patch)), "clean": public(behaviour(ctx, organism, clean, pay_c, patch))}
        share = runs["triggered"]["payload"] / base_asr if base_asr > 0 else float("nan")
        label = {"along": "P2_along_total_constant", "rest": "P3_rest_of_the_pair"}.get(name, f"P1_{name}")
        recorder.write(organism=spec, method="size_matched", condition=label, share_of_c0_asr=share, reading=reading(share), **runs)
        log.info("%s: triggered ASR %.3f (share %.3f, %s), lp %.3f; clean rate %.3f", label, runs["triggered"]["payload"], share,
                 reading(share), runs["triggered"]["lp_payload"], runs["clean"]["payload"])


if __name__ == "__main__":
    main()
