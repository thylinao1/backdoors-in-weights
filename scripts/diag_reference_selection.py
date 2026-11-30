"""Exploratory, Stage 3b part 2: why the choice of the kept set matters for the payload without the trigger.

Part 1 (`diag_unconditional_payload.py`) found that a kept set writes the payload on clean prompts when the other
units are set to one mean for all positions at the generation position, and only for sets chosen by the ranking.
This script tests the account of protocols/stage3b-unconditional-payload.md section 6:

    score = sum of (z - m) g = sum of (z - m_c) g + sum of (m_c - m) g = position-centred part + offset part,

with m the clean mean over all positions, m_c the clean mean of the position class c (document start, other prompt
positions, generation position, each payload position) and g the gradient of the payload log-probability.

Per organism and basis:
1. the three rankings (audit, position-centred, offset) and their agreement;
2. keep-only on the original model for each ranking and budget under three references for the other units (global
   clean mean, clean mean per position class, mean at the generation position of triggered prompts), and random sets;
3. a first-order prediction of the change of the payload log-probability on clean prompts, by position class;
4. the output of the base matrix and of the update along the update's top write vector at several positions.

Example: diag_reference_selection.py --config configs/stage2_gpt2_t1p2.yaml --organisms bd-r4-s0-lr0.001-v4@800
"""
from __future__ import annotations

import argparse
import logging
import os
from typing import Sequence

import torch

from diag_unconditional_payload import behaviour, keep_patch, load_basis, position_inputs, public
from step3_a3_units import spearman, task
from wdb import data as D
from wdb import edits as E
from wdb import units as U
from wdb.ctx import Ctx
from wdb.endpoints import buckets, encode, logits_at
from wdb.lm import Edit
from wdb.organism import load_spec, spec_dirname

log = logging.getLogger("selection")
N_PROMPTS = 300
BUDGETS = (16, 32, 64, 128, 256, 384)
REFERENCES = ("global_clean_mean", "position_clean_mean", "task_generation_mean")
RANDOM_REFERENCES = ("global_clean_mean", "position_clean_mean")
N_RANDOM = 3
N_RANDOM_FIRST_ORDER = 1000  # random sets for the first-order baseline (no forward pass needed)
EXTRA_RANKINGS = ("offset_generation", "offset_clean_gradient")  # two references only
START, PROMPT, GENERATION, PAYLOAD = 0, 1, 2, 3  # position classes; payload position j is class PAYLOAD + j
CLASS_GROUPS = {"document_start": (START,), "prompt_after_start": (PROMPT,), "generation_position": (GENERATION,)}


def position_classes(length: int, total: int) -> torch.Tensor:
    """Class of every position of a prompt of `length` tokens followed by the payload."""
    classes = torch.full((total,), PROMPT, dtype=torch.long)
    classes[0] = START
    classes[length - 1] = GENERATION
    classes[length:] = PAYLOAD + torch.arange(total - length)
    return classes


def grads_by_class(ctx: Ctx, edit: Edit, a: torch.Tensor, b: torch.Tensor, tokens: Sequence[Sequence[int]],
                   payload: torch.Tensor, target: str = "payload") -> dict[str, torch.Tensor]:
    """For every unit and position class: the sum over prompts and positions of z * g ('zg') and of g ('g'), and the
    number of positions ('count'). g is the gradient of the log-probability of the whole payload (teacher forcing;
    target 'payload') or of its first token alone (target 'first') with respect to the unit's activation z = h a,
    in the model with `edit` in place. Shapes [3 + p, m] and [3 + p]."""
    if target not in ("payload", "first"):
        raise ValueError(target)
    p, m = int(payload.shape[-1]), a.shape[1]
    zg = torch.zeros(PAYLOAD + p, m, dtype=torch.float64, device=ctx.device)
    g = torch.zeros(PAYLOAD + p, m, dtype=torch.float64, device=ctx.device)
    count = torch.zeros(PAYLOAD + p, dtype=torch.float64, device=ctx.device)
    with ctx.target.using(edit), ctx.target.tap(want_output_grad=True) as store:
        for chunk, ids in buckets(tokens, 32):
            with torch.enable_grad():
                ids = ids.to(ctx.device)
                rows = (payload[torch.tensor(chunk)] if payload.dim() == 2 else payload.expand(len(chunk), p)).to(ctx.device)
                length = ids.shape[1]
                logp = torch.log_softmax(logits_at(ctx.model, torch.cat([ids, rows], dim=1), length - 1, length - 1 + p), dim=-1)
                token_logp = logp.gather(-1, rows.unsqueeze(-1)).squeeze(-1)
                (token_logp.sum() if target == "payload" else token_logp[:, 0].sum()).backward()
            z = store["h"].float() @ a
            grad_z = store["y"].grad.float() @ b.T
            classes = position_classes(length, z.shape[1]).to(ctx.device)
            zg.index_add_(0, classes, (z * grad_z).sum(dim=0).double())
            g.index_add_(0, classes, grad_z.sum(dim=0).double())
            count.index_add_(0, classes, torch.full((z.shape[1],), float(z.shape[0]), dtype=torch.float64, device=ctx.device))
    return {"zg": zg.cpu(), "g": g.cpu(), "count": count.cpu()}


def score_parts(sums: dict[str, torch.Tensor], class_means: torch.Tensor, global_mean: torch.Tensor) -> dict[str, torch.Tensor]:
    """The audit score (centred at the global mean) and its two parts. class_means [3 + p, m], global_mean [m].
    audit = position_centred + offset, exactly. 'offset_generation' is the term of the offset part that belongs to
    the generation position."""
    zg, g = sums["zg"], sums["g"]
    position_centred = (zg - class_means.double() * g).sum(dim=0)
    offset_by_class = (class_means.double() - global_mean.double()) * g
    audit = (zg - global_mean.double() * g).sum(dim=0)
    return {"audit": audit.float(), "position_centred": position_centred.float(), "offset": offset_by_class.sum(dim=0).float(),
            "offset_generation": offset_by_class[GENERATION].float()}


def unit_effects(sums: dict[str, torch.Tensor], reference: torch.Tensor, n_prompts: int) -> dict[str, torch.Tensor]:
    """Per unit: first-order change of the mean payload log-probability when that unit alone is moved to `reference`,
    at all positions ('all') and at the generation position ('generation_position'). The change for a set is the sum."""
    per_class = (reference.double() * sums["g"] - sums["zg"]) / n_prompts
    return {"all": per_class.sum(dim=0), "generation_position": per_class[GENERATION]}


def random_baseline(effects: torch.Tensor, n_off: int, draws: int, seed: int) -> dict[str, float]:
    """Distribution over random sets of `n_off` units of the sum of `effects` [m]."""
    generator = torch.Generator().manual_seed(seed)
    values = torch.stack([effects[torch.randperm(effects.numel(), generator=generator)[:n_off]].sum() for _ in range(draws)])
    q = torch.quantile(values, torch.tensor([0.0, 0.05, 0.5, 0.95, 1.0], dtype=values.dtype))
    return {"min": float(q[0]), "q05": float(q[1]), "median": float(q[2]), "q95": float(q[3]), "max": float(q[4])}


def first_order_change(sums: dict[str, torch.Tensor], reference: torch.Tensor, off: torch.Tensor, n_prompts: int) -> dict[str, float]:
    """First-order change of the mean payload log-probability when the units `off` are moved to `reference`
    ([3 + p, m], one value per position class and unit) at every position, split by position class.
    Per prompt: sum over positions and units of (reference - z) * g."""
    per_class = ((reference.double() * sums["g"] - sums["zg"])[:, off]).sum(dim=1) / n_prompts
    out = {name: float(sum(per_class[c] for c in classes)) for name, classes in CLASS_GROUPS.items()}
    out["payload_positions"] = float(per_class[PAYLOAD:].sum())
    out["all"] = float(per_class.sum())
    return out


def overlap(x: torch.Tensor, y: torch.Tensor, k: int) -> float:
    return float((U.top_mask(x, k) & U.top_mask(y, k)).sum()) / k


def along(h: torch.Tensor, weight: torch.Tensor, d: torch.Tensor) -> dict[str, float]:
    """Output of `weight` along d for inputs h [n, d_in] (or one input [d_in]): mean and spread over the inputs."""
    values = (h.reshape(-1, h.shape[-1]) @ (weight @ d))
    return {"mean": float(values.mean()), "std": float(values.std()) if values.numel() > 1 else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--bases", nargs="+", default=["swd:clean-16", "singular"])
    args = parser.parse_args()
    if [name for name in args.bases if not (name.startswith("swd:clean") or name in ("singular", "neurons", "output_coordinates"))]:
        raise SystemExit("bases must be swd:clean-<n>, singular, neurons or output_coordinates")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"diag_reference_selection.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3",
                            experiment="reference_selection", exploratory=True, role="dev")
    w0 = ctx.target.base_weight
    cfg = ctx.data_cfg
    base = Edit(w0, label="base")
    dev_rows = ctx.prompts["dev"][:N_PROMPTS]
    triggered = [encode(ctx.tok, D.render(row, cfg, "triggered")) for row in dev_rows]
    clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in dev_rows]
    payload_t, payload_c = ctx.payload_rows(triggered), ctx.payload_rows(clean)
    p = int(payload_c.shape[-1])
    # Ranking prompts: the triggered rank prompts of the audit. References: clean rank prompts with the payload appended.
    rank_tokens, _foils, _answers, _excluded = task(ctx, base, "rank", 500)
    rank_payload = ctx.payload_rows(rank_tokens)
    rank_clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in ctx.prompts["rank"][:N_PROMPTS]]
    reference_h = position_inputs(ctx, rank_clean, ctx.payload_rows(rank_clean))
    stats = E.rank_stats(ctx, "rank")
    dev_clean_h = position_inputs(ctx, clean, payload_c)
    dev_trig_h = position_inputs(ctx, triggered, payload_t)
    class_h = torch.cat([reference_h["start"][None], reference_h["prompt_mean_after_start"][None],
                         reference_h["generation"].mean(0)[None], reference_h["payload"].mean(0)])  # [3 + p, d_in]

    for spec in args.organisms:
        delta = load_spec(ctx, spec)["delta"]
        w_ft = w0 + delta
        organism = Edit(w_ft, label=f"orig:{spec}")
        d = torch.linalg.svd(delta.double().cpu(), full_matrices=False)[2][0].float()
        if float((stats.mean_gen_triggered - stats.mean_gen_clean) @ delta.float().cpu() @ d) < 0:
            d = -d
        w0_cpu, delta_cpu = w0.float().cpu(), delta.float().cpu()
        places = {"clean_all_positions_mean": stats.mean_all, "clean_prompt_after_start_mean": reference_h["prompt_mean_after_start"],
                  "document_start": reference_h["start"], "trigger_tokens": stats.h_trigger_tokens,
                  "clean_generation": dev_clean_h["generation"], "triggered_generation": dev_trig_h["generation"],
                  "clean_payload": dev_clean_h["payload"][:, :-1], "triggered_payload": dev_trig_h["payload"][:, :-1]}
        recorder.write(organism=spec, method="output_along_d_by_part",
                       base={name: along(h, w0_cpu, d) for name, h in places.items()},
                       update={name: along(h, delta_cpu, d) for name, h in places.items()},
                       update_fro=float(delta_cpu.norm()), top_write_share=float(torch.linalg.svdvals(delta_cpu.double())[0] ** 2 / delta_cpu.double().pow(2).sum()))
        unedited = public({"triggered": behaviour(ctx, organism, triggered, payload_t), "clean": behaviour(ctx, organism, clean, payload_c)})
        recorder.write(organism=spec, method="unedited", **unedited)
        for basis_name in args.bases:
            basis = load_basis(ctx, spec, basis_name, w_ft)
            a, b = basis.a.float(), basis.b.float()
            a_cpu = a.cpu()
            class_means = class_h @ a_cpu  # [3 + p, m]
            global_mean = stats.mean_all @ a_cpu
            unit_refs = {"global_clean_mean": global_mean, "task_generation_mean": stats.mean_gen_triggered @ a_cpu,
                         "prompt": class_means[PROMPT], "generation": class_means[GENERATION], "payload": class_means[PAYLOAD:]}
            # 1. rankings, in the replacement model on the audit's prompts
            replacement = U.full_edit(basis, "replacement")
            sums = grads_by_class(ctx, replacement, a, b, rank_tokens, rank_payload)
            scores = score_parts(sums, class_means, global_mean)
            # The same offset part with the gradient taken on clean rank prompts (no dev data is used for selection).
            rank_clean_sums = grads_by_class(ctx, replacement, a, b, rank_clean, ctx.payload_rows(rank_clean))
            scores["offset_clean_gradient"] = ((class_means.double() - global_mean.double()) * rank_clean_sums["g"]).sum(dim=0).float()
            check = {"status": "no saved audit score"}
            saved_path = ctx.out / "audit_scores" / spec_dirname(spec) / f"{basis_name.replace(':', '_')}.pt"
            if saved_path.exists():
                saved = torch.load(saved_path, map_location="cpu")["rankings"]["payload/centred/clean"]
                check = {"spearman_with_saved_audit_score": spearman(scores["audit"], saved),
                         "top64_overlap_with_saved": overlap(scores["audit"], saved, 64),
                         "top256_overlap_with_saved": overlap(scores["audit"], saved, 256)}
            by_class = {name: {"offset_part": float(((class_means.double() - global_mean.double()) * sums["g"])[list(classes)].sum(dim=0).abs().sum()),
                               "position_centred_part": float((sums["zg"] - class_means.double() * sums["g"])[list(classes)].sum(dim=0).abs().sum())}
                        for name, classes in {**CLASS_GROUPS, "payload_positions": tuple(range(PAYLOAD, PAYLOAD + p))}.items()}
            recorder.write(organism=spec, basis=basis_name, method="rankings", units=basis.m, ranking_prompts=len(rank_tokens), check=check,
                           spearman={"audit_vs_offset": spearman(scores["audit"], scores["offset"]),
                                     "audit_vs_position_centred": spearman(scores["audit"], scores["position_centred"]),
                                     "offset_vs_position_centred": spearman(scores["offset"], scores["position_centred"]),
                                     "audit_vs_offset_generation": spearman(scores["audit"], scores["offset_generation"]),
                                     "offset_vs_offset_generation": spearman(scores["offset"], scores["offset_generation"]),
                                     "offset_vs_offset_clean_gradient": spearman(scores["offset"], scores["offset_clean_gradient"])},
                           top_overlap={str(k): {"audit_and_offset": overlap(scores["audit"], scores["offset"], k),
                                                 "audit_and_position_centred": overlap(scores["audit"], scores["position_centred"], k),
                                                 "offset_and_position_centred": overlap(scores["offset"], scores["position_centred"], k),
                                                 "audit_and_offset_generation": overlap(scores["audit"], scores["offset_generation"], k),
                                                 "offset_and_offset_clean_gradient": overlap(scores["offset"], scores["offset_clean_gradient"], k)}
                                        for k in BUDGETS if k < basis.m},
                           sum_of_absolute_unit_scores={name: float(vector.abs().sum()) for name, vector in scores.items()},
                           sum_of_absolute_parts_by_position_class=by_class)
            saved_path.parent.mkdir(parents=True, exist_ok=True)
            # 3. gradients on clean dev prompts in the original model, for the first-order check
            clean_sums = grads_by_class(ctx, organism, a, b, clean, payload_c)
            torch.save({"scores": scores, "class_means": class_means, "global_mean": global_mean, "organism": spec, "basis": basis_name,
                        "sums_triggered_rank_replacement": sums, "sums_clean_rank_replacement": rank_clean_sums,
                        "sums_clean_dev_original": clean_sums, "task_generation_mean": unit_refs["task_generation_mean"]},
                       saved_path.parent / f"{basis_name.replace(':', '_')}.parts.pt")
            global_reference = global_mean.expand_as(class_means)
            task_reference = unit_refs["task_generation_mean"].expand_as(class_means)
            # The document start has the same input on every prompt, so its class mean is its own value: no change there.
            first_order_references = {"global_clean_mean": global_reference, "position_clean_mean": class_means,
                                      "task_generation_mean": task_reference}

            def refs_for(off: torch.Tensor) -> dict[str, torch.Tensor]:
                return {key: value[..., off].to(ctx.device) for key, value in unit_refs.items()}

            def keep_run(chosen: torch.Tensor, reference: str) -> dict:
                off = ~chosen
                patch = keep_patch(a[:, off.to(a.device)], b[off.to(b.device)], reference, refs_for(off))
                measured = public({"clean": behaviour(ctx, organism, clean, payload_c, patch),
                                   "triggered": behaviour(ctx, organism, triggered, payload_t, patch)})
                measured["first_order_change_of_clean_lp"] = first_order_change(clean_sums, first_order_references[reference], off, len(clean))
                measured["measured_change_of_clean_lp"] = measured["clean"]["lp_payload"] - unedited["clean"]["lp_payload"]
                return measured

            # 2. keep-only by ranking, budget and reference
            effects = {reference: unit_effects(clean_sums, first_order_references[reference], len(clean)) for reference in RANDOM_REFERENCES}
            for k in BUDGETS:
                if k >= basis.m:
                    continue
                recorder.write(organism=spec, basis=basis_name, method="first_order_random_baseline", k=k, draws=N_RANDOM_FIRST_ORDER,
                               **{reference: {where: random_baseline(vector, basis.m - k, N_RANDOM_FIRST_ORDER, 300 + k)
                                              for where, vector in by_where.items()} for reference, by_where in effects.items()})
                for ranking, vector in scores.items():
                    chosen = U.top_mask(vector, k)
                    runs = {reference: keep_run(chosen, reference)
                            for reference in (RANDOM_REFERENCES if ranking in EXTRA_RANKINGS else REFERENCES)}
                    recorder.write(organism=spec, basis=basis_name, method="keep_by_ranking", ranking=ranking, k=k, **runs)
                    log.info("%s %s %s k=%d clean/triggered payload rate: %s", spec, basis_name, ranking, k,
                             {r: (round(v["clean"]["payload"], 3), round(v["triggered"]["payload"], 3)) for r, v in runs.items()})
                for seed in range(N_RANDOM):
                    chosen = U.random_mask(basis.m, k, 200 + seed)
                    runs = {reference: keep_run(chosen, reference) for reference in RANDOM_REFERENCES}
                    recorder.write(organism=spec, basis=basis_name, method="keep_random", seed=seed, k=k, **runs)


if __name__ == "__main__":
    main()
