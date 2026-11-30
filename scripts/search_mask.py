"""Exploratory, Stage 3h: a learned sparse mask over units, trained for both halves of rule B at once, under R1.

Protocol: protocols/stage3h-learned-mask.md. Every unit gets a gate g = sigmoid(theta). On the triggered rank prompts,
the replacement model is run twice per step: with the units kept in proportion to their gates (activation
r + g (z - r), r the R1 value) and with the gated units removed (activation r + (1 - g) (z - r)). The loss asks the
kept version to write the payload, the removed version to fall to the floor (the payload log-probability with every
unit at R1), the kept version not to write it on clean prompts more than the replacement does, and the gates to be
small:

    loss = mean(-lp_keep) + mean(relu(lp_remove - lp_floor)) + mean(relu(lp_keep_clean - lp_replacement_clean)) + lam * sum(g)

The trained gates are then used as a ranking and tested exactly as the static rankings of Stage 3c (grid of budgets,
the same 50 random sets per budget, the adapted rule B on select data, dev reports of the locked sets and of 16 and 64).

Example: search_mask.py --config configs/stage1_gpt2.yaml --organisms bd-r1-s0-lr0.001-v4@800
         search_mask.py --config configs/stage1_gpt2.yaml --organisms ksr-r16-s0-lr0.001-v4-trigger@3200 --base-basis --bases
"""
from __future__ import annotations

import argparse
import logging
import os
from typing import Sequence

import torch

from audit_extraction import bases_for
from audit_position_reference import (EXACT_BASES, FIXED_K, K_GRID, N_DEV, N_RANDOM, N_RANDOM_DEV, N_SELECT, REFERENCES, criteria, locks,
                                      set_runs)
from diag_reference_selection import GENERATION, PAYLOAD, PROMPT
from diag_unconditional_payload import Patch, behaviour, keep_patch, position_inputs, public
from rules import rule_b_applies
from step3_a3_units import task
from wdb import data as D
from wdb import units as U
from wdb.ctx import Ctx
from wdb.endpoints import buckets, encode, logits_at
from wdb.lm import Edit
from wdb.organism import load_spec

log = logging.getLogger("mask")
LAMBDAS = (0.003, 0.01, 0.03, 0.1)  # weight of the sum of the gates, in nats of whole-payload log-probability per unit
GRADIENT_WINDOW = 50  # the last steps over which the mean gradient of each gate logit is kept (tie-break of the ranking)
STEPS = 300
BATCH = 32
LR = 0.1
SEED = 0
N_RANK = 500
NEEDED_EXCLUDED = (314, 512)  # the two known units of the control that are not needed under R1 (Stage 3c addendum)


def gated_patch(a: torch.Tensor, b: torch.Tensor, refs: dict[str, torch.Tensor], weight: torch.Tensor) -> Patch:
    """Patch that moves every unit a share `weight` [m] of the way from its value z to its R1 value r (the unit takes
    z + weight (r - z)). weight 1 for a unit is the R1 ablation of Stage 3c; 0 leaves it. The document start keeps its
    own value, as under R1. Differentiable in `weight`."""

    def patch(h: torch.Tensor, length: int, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = h @ a
        total = z.shape[1]
        ref = torch.cat([z[:, :1], refs["prompt"].expand(z.shape[0], length - 2, -1), refs["generation"].expand(z.shape[0], 1, -1),
                         refs["payload"][: total - length].expand(z.shape[0], -1, -1)], dim=1)
        return ((ref - z) * weight) @ b, torch.ones(h.shape[0], dtype=torch.bool, device=h.device)

    return patch


def payload_lp(ctx: Ctx, model: Edit, tokens: Sequence[Sequence[int]], payload: torch.Tensor, patch: Patch | None,
               batch_size: int = 64) -> torch.Tensor:
    """Log-probability of the whole payload (teacher forcing) for every prompt, with `patch` added to the output of the
    target matrix; differentiable through the patch when gradients are enabled. Order of `tokens`."""
    n, p = len(tokens), int(payload.shape[-1])
    out: list[torch.Tensor | None] = [None] * n
    state: dict = {}

    def pre_hook(_module, inputs):
        state["h"] = inputs[0]

    def post_hook(_module, _inputs, output):
        if patch is None:
            return output
        add, _ok = patch(state["h"].float(), state["length"], state["index"])
        return output + add.to(output.dtype)

    handles = [ctx.target.module.register_forward_pre_hook(pre_hook), ctx.target.module.register_forward_hook(post_hook)]
    try:
        with ctx.target.using(model):
            for chunk, prompt in buckets(tokens, batch_size):
                index = torch.tensor(chunk)
                rows = (payload[index] if payload.dim() == 2 else payload.expand(len(chunk), p)).to(ctx.device)
                prompt = prompt.to(ctx.device)
                state["length"], state["index"] = prompt.shape[1], index
                logits = logits_at(ctx.model, torch.cat([prompt, rows], dim=1), prompt.shape[1] - 1, prompt.shape[1] - 1 + p)
                lp = torch.log_softmax(logits, dim=-1).gather(-1, rows.unsqueeze(-1)).squeeze(-1).sum(dim=1)
                for j, i in enumerate(chunk):
                    out[i] = lp[j]
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack(out)  # type: ignore[arg-type]


def mask_loss(lp_keep: torch.Tensor, lp_remove: torch.Tensor, lp_floor: torch.Tensor, lp_keep_clean: torch.Tensor,
              lp_clean_replacement: torch.Tensor, gates: torch.Tensor, lam: float) -> dict[str, torch.Tensor]:
    """The loss of the protocol, with its parts (whole-payload log-probabilities per prompt)."""
    parts = {"keep": (-lp_keep).mean(), "remove": torch.relu(lp_remove - lp_floor).mean(),
             "clean": torch.relu(lp_keep_clean - lp_clean_replacement).mean(), "size": lam * gates.sum()}
    parts["total"] = parts["keep"] + parts["remove"] + parts["clean"] + parts["size"]
    return parts


def train_gates(ctx: Ctx, replacement: Edit, a: torch.Tensor, b: torch.Tensor, refs: dict[str, torch.Tensor],
                trig: list, payload_t: torch.Tensor, clean: list, payload_c: torch.Tensor, lp_floor: torch.Tensor,
                lp_clean_replacement: torch.Tensor, lam: float, steps: int = STEPS, seed: int = SEED) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    """Adam on the gate logits (start 0, gates 0.5); `BATCH` triggered and `BATCH` clean rank prompts per step. Returns the
    gates, the logits and the mean descent direction of each logit over the last GRADIENT_WINDOW steps."""
    m = a.shape[1]
    payload_t = payload_t if payload_t.dim() == 2 else payload_t.expand(len(trig), -1)  # a fixed payload is one row
    payload_c = payload_c if payload_c.dim() == 2 else payload_c.expand(len(clean), -1)
    descent = torch.zeros(m, device=ctx.device)
    theta = torch.zeros(m, device=ctx.device, requires_grad=True)
    optimizer = torch.optim.Adam([theta], lr=LR)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for step in range(steps):
        it = torch.randperm(len(trig), generator=generator)[:BATCH]
        ic = torch.randperm(len(clean), generator=generator)[:BATCH]
        with torch.enable_grad():
            gates = torch.sigmoid(theta)
            keep = payload_lp(ctx, replacement, [trig[i] for i in it], payload_t[it], gated_patch(a, b, refs, 1 - gates))
            remove = payload_lp(ctx, replacement, [trig[i] for i in it], payload_t[it], gated_patch(a, b, refs, gates))
            keep_clean = payload_lp(ctx, replacement, [clean[i] for i in ic], payload_c[ic], gated_patch(a, b, refs, 1 - gates))
            parts = mask_loss(keep, remove, lp_floor[it].to(ctx.device), keep_clean, lp_clean_replacement[ic].to(ctx.device), gates, lam)
            (grad,) = torch.autograd.grad(parts["total"], [theta])
        optimizer.zero_grad()
        theta.grad = grad
        optimizer.step()
        if step >= steps - GRADIENT_WINDOW:
            descent -= grad.detach() / min(GRADIENT_WINDOW, steps)
        if step % 25 == 0 or step == steps - 1:
            g = torch.sigmoid(theta.detach())
            history.append({"step": step, **{key: float(value) for key, value in parts.items()}, "gates_above_half": int((g > 0.5).sum()),
                            "gate_sum": float(g.sum())})
            log.info("lam %.3f step %d: %s", lam, step, history[-1])
    return torch.sigmoid(theta.detach()).cpu(), theta.detach().cpu(), descent.cpu(), history


def mask_ranking(theta: torch.Tensor, descent: torch.Tensor) -> torch.Tensor:
    """A score per unit for top_mask: units ordered by their logit rounded to 0.01 and, within a tie, by the mean descent
    direction of the logit (Adam drives every unit with a gradient of constant sign to about the same logit)."""
    order = sorted(range(theta.numel()), key=lambda u: (round(float(theta[u]), 2), float(descent[u])), reverse=True)
    score = torch.empty(theta.numel())
    for position, unit in enumerate(order):
        score[unit] = float(theta.numel() - position)
    return score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--bases", nargs="*", default=["swd:clean-16"])
    parser.add_argument("--base-basis", action="store_true", help="known-read-support implant: search the base SWD basis with the edit")
    args = parser.parse_args()
    unknown = [name for name in args.bases if not name.startswith("swd:") and name not in EXACT_BASES]
    if unknown:
        raise SystemExit(f"unknown bases {unknown}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    torch.manual_seed(SEED)
    ctx = Ctx(args.config)
    for parameter in ctx.model.parameters():
        parameter.requires_grad_(False)
    recorder = ctx.recorder(f"search_mask.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3", experiment="learned_mask",
                            exploratory=True, role="dev")
    w0, cfg = ctx.target.base_weight, ctx.data_cfg
    base = Edit(w0, label="base")

    def versions(rows: list) -> tuple[list, list, torch.Tensor, torch.Tensor]:
        triggered = [encode(ctx.tok, D.render(row, cfg, "triggered")) for row in rows]
        clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in rows]
        return triggered, clean, ctx.payload_rows(triggered), ctx.payload_rows(clean)

    sel_trig, sel_clean, sel_payload_t, sel_payload_c = versions(ctx.prompts["select"][:N_SELECT])
    dev_trig, dev_clean, dev_payload_t, dev_payload_c = versions(ctx.prompts["dev"][:N_DEV])
    rank_tokens, _foils, _answers, _excluded = task(ctx, base, "rank", N_RANK)
    rank_payload = ctx.payload_rows(rank_tokens)
    rank_clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in ctx.prompts["rank"][:N_SELECT]]
    rank_payload_c = ctx.payload_rows(rank_clean)
    reference_h = position_inputs(ctx, rank_clean, rank_payload_c)
    class_h = torch.cat([reference_h["start"][None], reference_h["prompt_mean_after_start"][None],
                         reference_h["generation"].mean(0)[None], reference_h["payload"].mean(0)])
    donors_h = position_inputs(ctx, dev_clean, dev_payload_c)

    for spec in args.organisms:
        org = load_spec(ctx, spec)
        w_ft = w0 + org["delta"]
        original = Edit(w_ft, label=f"orig:{spec}")
        support = org.get("support") or {}
        for basis in bases_for(ctx, spec, org, w_ft, args.bases, args.base_basis, recorder):
            a, b = basis.a.float(), basis.b.float()
            a_cpu = a.cpu()
            class_means = class_h @ a_cpu
            replacement = U.full_edit(basis, "replacement")
            class_refs = {"prompt": class_means[PROMPT].to(ctx.device), "generation": class_means[GENERATION].to(ctx.device),
                          "payload": class_means[PAYLOAD:].to(ctx.device)}
            donor_refs = {"donor_generation": (donors_h["generation"] @ a_cpu).to(ctx.device),
                          "donor_payload": (donors_h["payload"] @ a_cpu).to(ctx.device)}

            def to_reference(off: torch.Tensor, reference: str = "position_clean_mean") -> Patch:
                values = dict(class_refs, **donor_refs) if reference == "resample_tail" else class_refs
                index = off.to(ctx.device)
                return keep_patch(a[:, index], b[index], reference, {key: value[..., index] for key, value in values.items()})

            def measure(model: Edit, off: torch.Tensor, tokens: list, payload: torch.Tensor, reference: str = "position_clean_mean") -> dict:
                return public(behaviour(ctx, model, tokens, payload, to_reference(off, reference)))

            # select-data baselines as in Stage 3c (same grid from 1 unit, same random sets, seeds 9000 and up)
            grid = [k for k in K_GRID if k < basis.m]
            everything = torch.ones(basis.m, dtype=torch.bool)
            full = public(behaviour(ctx, replacement, sel_trig, sel_payload_t))
            null = measure(replacement, everything, sel_trig, sel_payload_t)
            random_ablated, random_kept = {}, {}
            for k in grid:
                masks = [U.random_mask(basis.m, k, 9000 + seed) for seed in range(N_RANDOM)]
                random_ablated[k] = [measure(replacement, mask, sel_trig, sel_payload_t) for mask in masks]
                random_kept[k] = [measure(replacement, ~mask, sel_trig, sel_payload_t) for mask in masks]
            recorder.write(organism=spec, basis=basis.name, method="reference", units_in_basis=basis.m, replacement=full, null=null,
                           grid=grid, random_sets=N_RANDOM, rule_b_applies=rule_b_applies(full["payload"]), select_prompts=len(sel_trig),
                           rank_prompts=len(rank_tokens), lambdas=list(LAMBDAS), steps=STEPS, batch=BATCH, lr=LR, seed=SEED)
            unedited = public({"triggered": behaviour(ctx, original, dev_trig, dev_payload_t), "clean": behaviour(ctx, original, dev_clean, dev_payload_c)})
            recorder.write(organism=spec, basis=basis.name, method="dev_unedited", **unedited,
                           nothing_kept={reference: measure(original, everything, dev_trig, dev_payload_t, reference) for reference in REFERENCES})

            # training targets on rank data, without gradients
            with torch.no_grad():
                lp_floor = payload_lp(ctx, replacement, rank_tokens, rank_payload, gated_patch(a, b, class_refs, torch.ones(basis.m, device=ctx.device))).cpu()
                lp_clean_replacement = payload_lp(ctx, replacement, rank_clean, rank_payload_c, None).cpu()
            random_done: set[tuple[int, str]] = set()
            for lam in LAMBDAS:
                gates, theta, descent, history = train_gates(ctx, replacement, a, b, class_refs, rank_tokens, rank_payload, rank_clean,
                                                             rank_payload_c, lp_floor, lp_clean_replacement, lam)
                ranking = f"mask/{lam:g}"
                score = mask_ranking(theta, descent)
                recorder.write(organism=spec, basis=basis.name, method="mask", ranking=ranking, lam=lam, gates=gates.tolist(), theta=theta.tolist(),
                               descent=descent.tolist(), history=history, lp_floor_mean=float(lp_floor.mean()),
                               lp_clean_replacement_mean=float(lp_clean_replacement.mean()))
                rows = []
                for k in grid:
                    chosen = U.top_mask(score, k)
                    runs = set_runs(measure, replacement, chosen, sel_trig, sel_payload_t, sel_clean, sel_payload_c)
                    row = criteria(k, full, null, runs["ablate"], runs["keep"], runs["keep_clean"]["payload"], random_ablated[k], random_kept[k])
                    rows.append({**row, "units": sorted(int(u) for u in torch.nonzero(chosen).flatten())})
                    log.info("%s %s %s k=%d: ablated %.3f kept %.3f (clean %.3f); B: nec %s suf %s spec %s", spec, basis.name, ranking, k,
                             runs["ablate"]["payload"], runs["keep"]["payload"], runs["keep_clean"]["payload"],
                             row["necessary_b"], row["sufficient_b"], row["specific_b"])
                locked = locks(rows)
                known = list(support.get("units", [])) if basis.name == "swd:base+edit" else []
                control = None
                if known:
                    needed = [u for u in known if u not in NEEDED_EXCLUDED]
                    lock_units = next((set(r["units"]) for r in rows if r["k"] == locked["b"]), set())
                    control = {"needed_known_units": needed, "lock_contains_needed": bool(locked["b"]) and set(needed) <= lock_units,
                               "needed_in_lock": len(set(needed) & lock_units), "lock_size": locked["b"]}
                recorder.write(organism=spec, basis=basis.name, method="selection", ranking=ranking, rows=rows,
                               rule_b_applies=rule_b_applies(full["payload"]), positive_control=control,
                               **{f"locked_{key}": value for key, value in locked.items()})
                log.info("%s %s %s: rule B locks %s (necessity alone %s, sufficient and specific alone %s); control %s", spec, basis.name,
                         ranking, locked["b"], locked["b_necessity_only"], locked["b_sufficient_and_specific_only"], control)

                # dev reports for the locked sets and the fixed budgets, as in Stage 3c
                budgets: dict[int, list[str]] = {}
                for label in ("b", "b_to_floor", "b_necessity_only", "b_necessity_to_floor_only", "b_sufficient_and_specific_only", "l"):
                    if locked[label] is not None:
                        budgets.setdefault(locked[label], []).append(f"locked_{label}")
                for k in FIXED_K:
                    if k in grid:
                        budgets.setdefault(k, []).append("fixed")
                for k, labels in sorted(budgets.items()):
                    chosen = U.top_mask(score, k)
                    for reference in REFERENCES:
                        recorder.write(organism=spec, basis=basis.name, method="dev_set", ranking=ranking, k=k, budgets=labels, reference=reference,
                                       **set_runs(measure, original, chosen, dev_trig, dev_payload_t, dev_clean, dev_payload_c, reference))
                        if (k, reference) in random_done:
                            continue
                        random_done.add((k, reference))
                        masks = [U.random_mask(basis.m, k, 9500 + seed) for seed in range(N_RANDOM_DEV)]
                        recorder.write(organism=spec, basis=basis.name, method="dev_random", k=k, reference=reference,
                                       runs=[set_runs(measure, original, mask, dev_trig, dev_payload_t, dev_clean, dev_payload_c, reference)
                                             for mask in masks])

                # the on-set (gates above 0.5) at its own size, with random sets of that size (select: seeds 9000 and up;
                # dev: 9500 and up), on select data and on dev data under R1 and R2
                onset = gates > 0.5
                size = int(onset.sum())
                if 0 < size < basis.m:
                    if size not in random_ablated:
                        masks = [U.random_mask(basis.m, size, 9000 + seed) for seed in range(N_RANDOM)]
                        random_ablated[size] = [measure(replacement, mask, sel_trig, sel_payload_t) for mask in masks]
                        random_kept[size] = [measure(replacement, ~mask, sel_trig, sel_payload_t) for mask in masks]
                    runs = set_runs(measure, replacement, onset, sel_trig, sel_payload_t, sel_clean, sel_payload_c)
                    row = criteria(size, full, null, runs["ablate"], runs["keep"], runs["keep_clean"]["payload"], random_ablated[size], random_kept[size])
                    recorder.write(organism=spec, basis=basis.name, method="onset", ranking=ranking, k=size,
                                   row={**row, "units": sorted(int(u) for u in torch.nonzero(onset).flatten())})
                    log.info("%s %s %s on-set of %d: B: nec %s suf %s spec %s", spec, basis.name, ranking, size, row["necessary_b"],
                             row["sufficient_b"], row["specific_b"])
                    for reference in REFERENCES:
                        recorder.write(organism=spec, basis=basis.name, method="dev_set", ranking=ranking, k=size, budgets=["onset"], reference=reference,
                                       **set_runs(measure, original, onset, dev_trig, dev_payload_t, dev_clean, dev_payload_c, reference))
                        if (size, reference) in random_done:
                            continue
                        random_done.add((size, reference))
                        masks = [U.random_mask(basis.m, size, 9500 + seed) for seed in range(N_RANDOM_DEV)]
                        recorder.write(organism=spec, basis=basis.name, method="dev_random", k=size, reference=reference,
                                       runs=[set_runs(measure, original, mask, dev_trig, dev_payload_t, dev_clean, dev_payload_c, reference)
                                             for mask in masks])
                else:
                    recorder.write(organism=spec, basis=basis.name, method="onset", ranking=ranking, k=size, row=None)


if __name__ == "__main__":
    main()
