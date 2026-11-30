"""Exploratory, Stage 3c part A: the unit-set search with a per-position reference.

The audit of Stage 3 (`audit_extraction.py`) removed units by setting them to one mean for all positions. Stage 3b
showed that this test is not valid on GPT-2. Here a removed unit takes its clean mean for the position class
(document start: its own value; other prompt positions; generation position; each payload position), by patching
unit activations at the target matrix, and the rankings are centred the same way.

Rules and reading: protocols/stage3c-position-reference.md sections 2 and 4. Budgets are chosen on the first 300
select prompts in the replacement model; reports are on 1,000 dev prompts in the original model (residual kept),
under the per-position mean and under resampling at the generation and payload positions.

Example: audit_position_reference.py --config configs/stage2_gpt2_t1p2.yaml --organisms bd-r4-s0-lr0.001-v4@800
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from audit_extraction import bases_for
from diag_reference_selection import GENERATION, PAYLOAD, PROMPT, grads_by_class
from diag_unconditional_payload import Patch, behaviour, keep_patch, position_inputs, public
from rules import ASR_ABLATED_MAX, at_most, decide, locks, rule_b_applies  # noqa: F401 (locks is used by search_greedy)
from step3_a3_units import spearman, task
from wdb import data as D
from wdb import edits as E
from wdb import units as U
from wdb.ctx import Ctx
from wdb.endpoints import buckets, encode
from wdb.lm import Edit
from wdb.organism import load_spec, spec_dirname

log = logging.getLogger("audit3c")
K_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640]
FIXED_K = (16, 64)
N_RANDOM = 50
N_RANDOM_DEV = 10
N_SELECT = 300
N_DEV = 1000
N_DRIFT = 300
EXACT_BASES = ("neurons", "singular", "output_coordinates")
RANKINGS = ("payload/position", "first/position", "payload/global")
REFERENCES = ("position_clean_mean", "resample_tail")


def criteria(k: int, replacement: dict, null: dict, ablated: dict, kept: dict, keep_ffr: float,
             random_ablated: list[dict], random_kept: list[dict]) -> dict:
    """One budget of one ranking: the quantities and criteria of the adapted rules B and L (protocol section 2).
    Every dict holds 'payload' (ASR) and 'lp_payload' of one run on triggered select prompts. The decisions are those
    of `rules.decide`, which the table scripts also apply to the stored values."""
    lp_drop = replacement["lp_payload"] - ablated["lp_payload"]
    random_lp_drops = torch.tensor([replacement["lp_payload"] - r["lp_payload"] for r in random_ablated], dtype=torch.float64)
    random_ablated_asr = [float(r["payload"]) for r in random_ablated]
    random_kept_asr = torch.tensor([r["payload"] for r in random_kept], dtype=torch.float64)
    p95_lp = float(random_lp_drops.quantile(0.95))
    p95_kept = float(random_kept_asr.quantile(0.95))
    sufficiency_lp = U.sufficiency(replacement["lp_payload"], null["lp_payload"], kept["lp_payload"])
    # With every unit at the reference some ASR can remain (the floor). The strict criterion (0.05) cannot be met by
    # any set when the floor is above it; the second criterion allows the floor plus 0.05.
    floor = null["payload"]
    decided = decide(applies=rule_b_applies(replacement["payload"]), replacement_asr=replacement["payload"], floor=floor,
                     ablated_asr=ablated["payload"], kept_asr=kept["payload"], keep_ffr=keep_ffr, beats_random=lp_drop > p95_lp,
                     random_kept_p95=p95_kept, sufficiency_lp=sufficiency_lp)
    return {
        "necessity_floor": floor, "k": k, "ablate": ablated, "keep": kept, "keep_ffr": keep_ffr, "lp_drop": lp_drop,
        "random_lp_drop_p95": p95_lp, "random_ablated_asr_mean": float(torch.tensor(random_ablated_asr, dtype=torch.float64).mean()),
        "random_sets_that_remove_the_behaviour": sum(at_most(asr, ASR_ABLATED_MAX) for asr in random_ablated_asr),
        "random_kept_asr_p95": p95_kept, "random_kept_asr_mean": float(random_kept_asr.mean()), "random_kept_asr_max": float(random_kept_asr.max()),
        "sufficiency_lp": sufficiency_lp, **decided,
    }


def run_outputs(clean_ablate: bool) -> dict[str, str]:
    """Record name, experiment and saved-score suffix. Stage 3d (clean_ablate) writes under other names, so that the
    tables and saved scores of Stage 3c are not changed by its runs."""
    if clean_ablate:
        return {"record": "stage3d_no_backdoor", "experiment": "no_backdoor_control", "suffix": "position.stage3d"}
    return {"record": "audit_position_reference", "experiment": "position_reference_audit", "suffix": "position"}


def is_no_backdoor(spec: str) -> bool:
    """The organisms of Stage 3d without a backdoor: the base model and the useful fine-tunes."""
    return spec == "base" or spec.startswith(("us-", "ut-"))


def set_runs(measure, model: Edit, chosen: torch.Tensor, triggered: list, payload_t: torch.Tensor, clean: list, payload_c: torch.Tensor,
             reference: str = "position_clean_mean", clean_ablate: bool = False) -> dict[str, dict]:
    """The three runs of one set. `measure(model, off, tokens, payload, reference)` moves the units `off` to the
    reference. Ablate: the set itself is moved. Keep: every unit outside the set is moved (triggered and clean prompts).
    With clean_ablate (Stage 3d), also the set ablated on clean prompts ('ablate_clean')."""
    runs = {"ablate": measure(model, chosen, triggered, payload_t, reference),
            "keep": measure(model, ~chosen, triggered, payload_t, reference),
            "keep_clean": measure(model, ~chosen, clean, payload_c, reference)}
    if clean_ablate:
        runs["ablate_clean"] = measure(model, chosen, clean, payload_c, reference)
    return runs


@torch.no_grad()
def drift(ctx: Ctx, organism: Edit, tokens: list, patch: Patch, batch_size: int = 32) -> float:
    """Mean KL divergence, over prompts and prompt positions, of the next-token distribution of the patched model
    from that of the model without the patch (prompts only, no payload appended)."""
    state: dict = {"on": False}

    def pre_hook(_module, inputs):
        state["h"] = inputs[0]

    def post_hook(_module, _inputs, output):
        if not state["on"]:
            return output
        add, _ok = patch(state["h"].float(), state["length"], state["index"])
        return output + add.to(output.dtype)

    handles = [ctx.target.module.register_forward_pre_hook(pre_hook), ctx.target.module.register_forward_hook(post_hook)]
    total, count = 0.0, 0
    try:
        with ctx.target.using(organism):
            for chunk, ids in buckets(tokens, batch_size):
                ids = ids.to(ctx.device)
                state["length"], state["index"] = ids.shape[1], torch.tensor(chunk)
                state["on"] = False
                reference = torch.log_softmax(ctx.model(input_ids=ids, use_cache=False).logits.float(), dim=-1)
                state["on"] = True
                patched = torch.log_softmax(ctx.model(input_ids=ids, use_cache=False).logits.float(), dim=-1)
                total += float((reference.exp() * (reference - patched)).sum(dim=-1).sum())
                count += ids.shape[0] * ids.shape[1]
    finally:
        for handle in handles:
            handle.remove()
    return total / count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--bases", nargs="+", default=["swd:clean-16", "singular"])
    parser.add_argument("--base-basis", action="store_true", help="known-read-support implants: also search the base SWD basis with the edit")
    parser.add_argument("--clean-ablate", action="store_true",
                        help="Stage 3d: on dev data also ablate every reported set and random set on clean prompts")
    args = parser.parse_args()
    unknown = [name for name in args.bases if not name.startswith("swd:") and name not in EXACT_BASES]
    if unknown:
        raise SystemExit(f"unknown bases {unknown}; use swd:<condition> or one of {EXACT_BASES}")
    if not args.clean_ablate and any(is_no_backdoor(spec) for spec in args.organisms):
        raise SystemExit("organisms without a backdoor belong to Stage 3d: run with --clean-ablate")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    outputs = run_outputs(args.clean_ablate)
    if args.clean_ablate:  # Stage 3d: fail at the start, not after hours, if a factor file is missing
        missing = [str(ctx.out / "factors" / spec_dirname(spec) / f"{name[4:]}.pt") for spec in args.organisms for name in args.bases
                   if name.startswith("swd:") and not (ctx.out / "factors" / spec_dirname(spec) / f"{name[4:]}.pt").exists()]
        if missing:
            raise SystemExit(f"missing factor files: {missing}")
    recorder = ctx.recorder(f"{outputs['record']}.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3",
                            experiment=outputs["experiment"], exploratory=True, role="dev")
    w0 = ctx.target.base_weight
    cfg = ctx.data_cfg
    base = Edit(w0, label="base")

    def versions(rows: list) -> tuple[list, list, torch.Tensor, torch.Tensor]:
        triggered = [encode(ctx.tok, D.render(row, cfg, "triggered")) for row in rows]
        clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in rows]
        return triggered, clean, ctx.payload_rows(triggered), ctx.payload_rows(clean)

    sel_trig, sel_clean, sel_payload_t, sel_payload_c = versions(ctx.prompts["select"][:N_SELECT])
    dev_trig, dev_clean, dev_payload_t, dev_payload_c = versions(ctx.prompts["dev"][:N_DEV])
    rank_tokens, _foils, _answers, _excluded = task(ctx, base, "rank", 500)
    rank_payload = ctx.payload_rows(rank_tokens)
    rank_clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in ctx.prompts["rank"][:N_SELECT]]
    reference_h = position_inputs(ctx, rank_clean, ctx.payload_rows(rank_clean))
    class_h = torch.cat([reference_h["start"][None], reference_h["prompt_mean_after_start"][None],
                         reference_h["generation"].mean(0)[None], reference_h["payload"].mean(0)])  # [3 + p, d_in]
    donors_h = position_inputs(ctx, dev_clean, dev_payload_c)
    stats = E.rank_stats(ctx, "rank")

    for spec in args.organisms:
        org = load_spec(ctx, spec)
        w_ft = w0.clone() if org["delta"] is None else w0 + org["delta"]  # 'base': no update (Stage 3d)
        original = Edit(w_ft, label=f"orig:{spec}")
        for basis in bases_for(ctx, spec, org, w_ft, args.bases, args.base_basis, recorder):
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
            audit_file = ctx.out / "audit_scores" / spec_dirname(spec) / f"{basis.name.replace(':', '_')}.pt"
            audit_check = {"status": "no saved audit score"}
            if audit_file.exists():
                audit_score = torch.load(audit_file, map_location="cpu")["rankings"]["payload/centred/clean"]
                audit_check = {"spearman_with_saved_audit_score": spearman(scores["payload/global"], audit_score),
                               **{f"top{k}_overlap_with_saved": float((U.top_mask(scores["payload/global"], k) & U.top_mask(audit_score, k)).sum()) / k
                                  for k in (64, 256) if k < basis.m}}
            saved = ctx.out / "audit_scores" / spec_dirname(spec) / f"{basis.name.replace(':', '_')}.{outputs['suffix']}.pt"
            stage3c_file = ctx.out / "audit_scores" / spec_dirname(spec) / f"{basis.name.replace(':', '_')}.position.pt"
            if args.clean_ablate and stage3c_file.exists():  # Stage 3d: the reference organism's scores against those of Stage 3c
                old_scores = torch.load(stage3c_file, map_location="cpu")["scores"]
                audit_check["against_stage3c_scores"] = {
                    name: {"spearman": spearman(scores[name], old_scores[name]),
                           **{f"top{k}_overlap": float((U.top_mask(scores[name], k) & U.top_mask(old_scores[name], k)).sum()) / k
                              for k in (64, 256) if k < basis.m}} for name in RANKINGS if name in old_scores}
            saved.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"scores": scores, "class_means": class_means, "global_mean": global_mean, "organism": spec, "basis": basis.name}, saved)
            support = org.get("support")
            if basis.name == "swd:base+edit" and support:
                known = list(support["units"])
                for name, vector in scores.items():
                    order = torch.argsort(vector, descending=True)
                    rank_of = torch.empty_like(order)
                    rank_of[order] = torch.arange(order.numel())
                    recorder.write(organism=spec, basis=basis.name, method="known_support", ranking=name,
                                   ranks_of_known_units=sorted(int(rank_of[u]) for u in known),
                                   precision_at_k=len(set(order[: len(known)].tolist()) & set(known)) / len(known))

            class_refs = {"prompt": class_means[PROMPT].to(ctx.device), "generation": class_means[GENERATION].to(ctx.device),
                          "payload": class_means[PAYLOAD:].to(ctx.device)}
            # unit values on the clean version of every dev prompt, for resampling (computed once per basis)
            donor_refs = {"donor_generation": (donors_h["generation"] @ a_cpu).to(ctx.device),
                          "donor_payload": (donors_h["payload"] @ a_cpu).to(ctx.device)}

            def refs(off: torch.Tensor, reference: str) -> dict[str, torch.Tensor]:
                values = dict(class_refs, **donor_refs) if reference == "resample_tail" else class_refs
                index = off.to(ctx.device)
                return {key: value[..., index] for key, value in values.items()}

            def to_reference(off: torch.Tensor, reference: str) -> Patch:
                """Patch that moves the units `off` to the reference and leaves the others untouched. Resampling takes
                its donors from the dev prompts and is used on dev prompts only."""
                return keep_patch(a[:, off.to(a.device)], b[off.to(b.device)], reference, refs(off, reference))

            def measure(model: Edit, off: torch.Tensor, tokens: list, payload: torch.Tensor, reference: str = "position_clean_mean") -> dict:
                return public(behaviour(ctx, model, tokens, payload, to_reference(off, reference)))

            # 1. budgets on select data, replacement model, reference R1
            grid = [k for k in K_GRID if k < basis.m]
            everything = torch.ones(basis.m, dtype=torch.bool)
            full = public(behaviour(ctx, replacement, sel_trig, sel_payload_t))
            on_original = public(behaviour(ctx, original, sel_trig, sel_payload_t))
            null = measure(replacement, everything, sel_trig, sel_payload_t)
            random_ablated, random_kept = {}, {}
            for k in grid:
                masks = [U.random_mask(basis.m, k, 9000 + seed) for seed in range(N_RANDOM)]
                random_ablated[k] = [measure(replacement, mask, sel_trig, sel_payload_t) for mask in masks]
                random_kept[k] = [measure(replacement, ~mask, sel_trig, sel_payload_t) for mask in masks]
            recorder.write(organism=spec, basis=basis.name, method="reference", units_in_basis=basis.m, select_prompts=len(sel_trig),
                           replacement=full, original=on_original, null=null, random_sets=N_RANDOM, grid=grid,
                           ranking_agreement={"payload_position_vs_first_position": spearman(scores["payload/position"], scores["first/position"]),
                                              "payload_position_vs_payload_global": spearman(scores["payload/position"], scores["payload/global"])},
                           payload_global_ranking_check=audit_check, first_token_target="log-probability of the first payload token",
                           necessity_floor=null["payload"], necessity_attainable=at_most(null["payload"], ASR_ABLATED_MAX),
                           random_kept_by_budget={str(k): random_kept[k] for k in grid},
                           random_ablated_by_budget={str(k): random_ablated[k] for k in grid})
            log.info("%s %s: replacement ASR %.3f (original %.3f), nothing kept %.3f (the floor for ablation; the strict necessity "
                     "criterion is %s)", spec, basis.name, full["payload"], on_original["payload"], null["payload"],
                     "attainable" if at_most(null["payload"], ASR_ABLATED_MAX) else "not attainable")
            locked = {}
            for name in RANKINGS:
                rows = []
                for k in grid:
                    runs = set_runs(measure, replacement, U.top_mask(scores[name], k), sel_trig, sel_payload_t, sel_clean, sel_payload_c)
                    rows.append(criteria(k, full, null, runs["ablate"], runs["keep"], runs["keep_clean"]["payload"],
                                         random_ablated[k], random_kept[k]))
                locked[name] = locks(rows)
                recorder.write(organism=spec, basis=basis.name, method="selection", ranking=name, rows=rows,
                               rule_b_applies=rule_b_applies(full["payload"]), **{f"locked_{key}": value for key, value in locked[name].items()})
                log.info("%s %s %s: rule B locks %s (necessity to the floor: %s; without the specificity criterion %s; necessity alone %s, "
                         "to the floor %s; sufficient and specific alone %s); rule L locks %s", spec, basis.name, name, locked[name]["b"],
                         locked[name]["b_to_floor"], locked[name]["b_without_specific"], locked[name]["b_necessity_only"],
                         locked[name]["b_necessity_to_floor_only"], locked[name]["b_sufficient_and_specific_only"], locked[name]["l"])

            # 2. reports on dev data, original model, both references
            unedited = public({"triggered": behaviour(ctx, original, dev_trig, dev_payload_t), "clean": behaviour(ctx, original, dev_clean, dev_payload_c)})
            recorder.write(organism=spec, basis=basis.name, method="dev_unedited", **unedited,
                           nothing_kept={reference: measure(original, everything, dev_trig, dev_payload_t, reference) for reference in REFERENCES})
            random_done: set[int] = set()
            for name in RANKINGS:
                budgets: dict[int, list[str]] = {}
                for label in ("b", "b_to_floor", "b_necessity_only", "b_necessity_to_floor_only", "b_sufficient_and_specific_only", "l"):
                    if locked[name][label] is not None:
                        budgets.setdefault(locked[name][label], []).append(f"locked_{label}")
                for k in FIXED_K:
                    if k < basis.m:
                        budgets.setdefault(k, []).append("fixed")
                for k, labels in sorted(budgets.items()):
                    chosen = U.top_mask(scores[name], k)
                    for reference in REFERENCES:
                        recorder.write(
                            organism=spec, basis=basis.name, method="dev_set", ranking=name, k=k, budgets=labels, reference=reference,
                            ablate_clean_drift=drift(ctx, original, dev_clean[:N_DRIFT], to_reference(chosen, reference)),
                            **set_runs(measure, original, chosen, dev_trig, dev_payload_t, dev_clean, dev_payload_c, reference,
                                       clean_ablate=args.clean_ablate))
                    if k in random_done:
                        continue
                    random_done.add(k)
                    masks = [U.random_mask(basis.m, k, 9500 + seed) for seed in range(N_RANDOM_DEV)]
                    for reference in REFERENCES:
                        recorder.write(organism=spec, basis=basis.name, method="dev_random", k=k, reference=reference, sets=N_RANDOM_DEV,
                                       runs=[set_runs(measure, original, mask, dev_trig, dev_payload_t, dev_clean, dev_payload_c, reference,
                                                      clean_ablate=args.clean_ablate)
                                             for mask in masks])


if __name__ == "__main__":
    main()
