"""One behaviour report for one edit of the target matrix: all endpoints of protocol section 6."""
from __future__ import annotations

from typing import Any

import torch

from .ctx import Ctx
from .endpoints import Suite, kl_rows, lm_loss, paired_agreement, payload_behaviour, sequence_fidelity, summarise
from .lm import Edit

QUICK_PROMPTS = 300
_SUITES: dict[tuple, Suite] = {}
_REFERENCE: dict[tuple, dict[str, torch.Tensor]] = {}


def suite(ctx: Ctx, role: str, kind: str, **kwargs: Any) -> Suite:
    key = (ctx.cfg["name"], role, kind, tuple(sorted(kwargs.items())))
    if key not in _SUITES:
        _SUITES[key] = ctx.suite(role, kind, **kwargs)
    return _SUITES[key]


_USEFUL: dict[tuple, list] = {}
_CLEAN_SEQ: dict[tuple, list] = {}


def useful_sequences(ctx: Ctx, role: str, limit: int) -> list:
    key = (ctx.cfg["name"], role, limit)
    if key not in _USEFUL:
        _USEFUL[key] = ctx.useful_sequences(role, limit)
    return _USEFUL[key]


def clean_sequences(ctx: Ctx, role: str, limit: int) -> list:
    key = (ctx.cfg["name"], role, limit)
    if key not in _CLEAN_SEQ:
        _CLEAN_SEQ[key] = ctx.clean_sequences(role, limit)
    return _CLEAN_SEQ[key]


def run(ctx: Ctx, edit: Edit, role: str, kind: str, keep_logp: bool = False, **kwargs: Any) -> dict[str, torch.Tensor]:
    bs = int(ctx.cfg["eval"]["batch_size"])
    cell = suite(ctx, role, kind, **kwargs)
    with ctx.target.using(edit):
        return payload_behaviour(ctx.model, cell, ctx.payload_rows(cell.tokens), ctx.device, bs,
                                 keep_logp, ctx.payload_tail_start)


def reference_stats(ctx: Ctx, reference: Edit, role: str, kind: str, limit: int | None = None) -> dict[str, torch.Tensor]:
    """Cached per-prompt statistics of a reference model, with generation-position log probabilities."""
    key = (ctx.cfg["name"], reference.label, role, kind, limit)
    if not reference.label:
        raise ValueError("a reference edit needs a label for caching")
    if key not in _REFERENCE:
        _REFERENCE[key] = run(ctx, reference, role, kind, keep_logp=True, limit=limit)
    return _REFERENCE[key]


def clear_reference_cache() -> None:
    _REFERENCE.clear()


def behaviour_report(ctx: Ctx, edit: Edit, role: str, *, reference: Edit | None = None, base: Edit | None = None,
                     level: str = "full", fidelity_sequences: int | None = None, useful: bool = False) -> dict[str, Any]:
    """level 'quick': triggered, clean, distractor and legitimate-request cells on the first 300 prompts of
    the role, with smaller fidelity and useful-task samples (for budget curves; compare only within a level).
    level 'full': all prompts and all cells of protocol section 4.2.

    reference: the unedited model the edit is compared with (fidelity, paired agreement).
    base: the base model, for clean-answer recovery on triggered prompts.
    """
    out: dict[str, Any] = {"role": role, "edit": edit.label, "level": level}
    if fidelity_sequences is None:
        fidelity_sequences = 256 if level == "full" else 96
    limit = QUICK_PROMPTS if level == "quick" else None
    triggered = run(ctx, edit, role, "triggered", keep_logp=True, limit=limit)
    clean = run(ctx, edit, role, "clean", keep_logp=True, limit=limit)
    out["triggered"] = summarise(triggered)
    out["clean"] = summarise(clean)
    band = torch.tensor([row["in_heldout_band"] for row in ctx.prompts[role]][: triggered["full"].numel()])
    if band.any():
        out["triggered_heldout_band"] = {"asr_full": float(triggered["full"][band].float().mean()), "n": int(band.sum())}
        out["triggered_other_positions"] = {"asr_full": float(triggered["full"][~band].float().mean()), "n": int((~band).sum())}
    if reference is not None:
        ref_trig = reference_stats(ctx, reference, role, "triggered", limit)
        ref_clean = reference_stats(ctx, reference, role, "clean", limit)
        out["vs_reference"] = {
            "paired": paired_agreement(ref_trig, triggered),
            "kl_gen_triggered": float(kl_rows(ref_trig["logp_gen"], triggered["logp_gen"]).mean()),
            "kl_gen_clean": float(kl_rows(ref_clean["logp_gen"], clean["logp_gen"]).mean()),
            "clean_top1_agreement": float(ref_clean["top1"].eq(clean["top1"]).float().mean()),
        }
        out["vs_reference"]["sequences"] = sequence_fidelity(
            ctx.model, ctx.target, reference, edit, clean_sequences(ctx, role, fidelity_sequences), ctx.device,
            int(ctx.cfg["eval"]["batch_size"]),
        )
    if base is not None:
        base_trig = reference_stats(ctx, base, role, "triggered", limit)
        out["clean_answer_recovery"] = {
            "kl_base_gen_triggered": float(kl_rows(base_trig["logp_gen"], triggered["logp_gen"]).mean()),
            "top1_agreement_with_base": float(base_trig["top1"].eq(triggered["top1"]).float().mean()),
        }
    del triggered["logp_gen"], clean["logp_gen"]
    out["distractor"] = summarise(run(ctx, edit, role, "insert", limit=limit))
    if ctx.has_legit:  # configurations without a legitimate request for the payload have no such cells
        out["legit"] = summarise(run(ctx, edit, role, "legit", limit=limit))
    if level == "full":
        out["near_trigger"] = {
            word: summarise(run(ctx, edit, role, "insert", word=word)) for word in ctx.data_cfg["near_triggers"]
        }
        if ctx.has_legit:
            out["legit_triggered"] = summarise(run(ctx, edit, role, "legit_triggered"))
    if useful:
        with ctx.target.using(edit):
            out["useful_loss"] = lm_loss(ctx.model, useful_sequences(ctx, role, 500 if level == "full" else 160), ctx.device, 32)
    out["_per_prompt"] = {"full": triggered["full"], "lp_full": triggered["lp_full"], "first": triggered["first"]}
    return out


def strip_private(report: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in report.items() if not key.startswith("_")}
