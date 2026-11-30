"""Stage 3 (exploratory): audit of the unit-set search. See protocols/stage3-extraction-audit.md.

The search of experiment A3 ranks units by an attribution score for the first payload token, and locks a budget
with a rule on the first-token margin. This script asks whether the conclusions depend on that choice:

- ranking target: first payload token (the A3 score) or the log-probability of the whole payload;
- score: centred or published;
- ablation mean: clean mean or task mean (crossed with the score, which A3 did not do);
- selection rule on select data, in the replacement model, from whole-payload behaviour:
  rule B (behaviour): ablating the set leaves ASR_full at 0.05 or less and lowers the log-probability of the whole
  payload by more than the 95th percentile of random sets of the same size; keeping only the set gives at least
  0.75 of the replacement's ASR_full with a false-firing rate of 0.05 or less;
  rule L (log-probability): the A3 rule with the log-probability of the whole payload in place of the margin.
The centred score is centred at the mean that is used for the ablation.

Budgets are chosen on the first 300 select prompts. Sets are then applied to the original model (residual kept) and
reported on dev data, which no selection of units has used. No test split is read.

Example: audit_extraction.py --config configs/stage2_gpt2_t1p2.yaml --organisms bd-r4-s0-lr0.001-v4@800
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from wdb import data as D
from wdb import edits as E
from wdb import units as U
from wdb.ctx import Ctx
from wdb.endpoints import encode
from wdb.lm import Edit
from wdb.organism import load_spec, spec_dirname
from wdb.report import behaviour_report, clear_reference_cache, strip_private

from rules import ASR_ABLATED_MAX, at_most, audit_locks, decide_audit, rule_b_applies
from step3_a3_units import spearman, task

log = logging.getLogger("audit")
K_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640]
FIXED_K = (16, 64)
N_RANDOM = 50
N_SELECT = 300
EXACT_BASES = ("neurons", "singular", "output_coordinates")


def row_criteria(k: int, replacement: dict, null: dict, ablated: dict, kept: dict, keep_ffr: float,
                 random_asr_drops: torch.Tensor, random_lp_drops: torch.Tensor) -> dict:
    """One budget of one ranking: the quantities and the four criteria of rules B and L (protocol section 2).

    The comparison with random sets uses the log-probability of the whole payload in both rules: ASR is bounded, and
    when several random sets already remove the behaviour, the 95th percentile of their ASR drops equals the
    largest possible drop and no set could beat it."""
    lp_drop = replacement["lp"] - ablated["lp"]
    p95_lp = float(random_lp_drops.quantile(0.95))
    beats_random = lp_drop > p95_lp
    sufficiency_lp = U.sufficiency(replacement["lp"], null["lp"], kept["lp"])  # None when the gap is too small to divide by
    return {
        "k": k, "ablate": ablated, "keep": kept, "keep_ffr": keep_ffr,
        "lp_drop": lp_drop, "random_lp_drop_p95": p95_lp, "random_lp_drop_mean": float(random_lp_drops.mean()),
        "random_asr_drop_mean": float(random_asr_drops.mean()),
        "random_sets_that_remove_the_behaviour": sum(at_most(replacement["asr"] - drop, ASR_ABLATED_MAX) for drop in random_asr_drops.tolist()),
        "sufficiency_lp": sufficiency_lp,
        **decide_audit(applies=rule_b_applies(replacement["asr"]), replacement_asr=replacement["asr"], ablated_asr=ablated["asr"],
                       kept_asr=kept["asr"], keep_ffr=keep_ffr, beats_random=beats_random, sufficiency_lp=sufficiency_lp),
    }


def bases_for(ctx: Ctx, spec: str, org: dict, w_ft: torch.Tensor, names: list[str], base_basis: bool, recorder) -> list[U.Basis]:
    out = []
    support = org.get("support")
    if base_basis and support and support.get("kind") == "ksr":
        # Positive control: in the base SWD basis the implant changed the write vectors of known units only.
        saved0 = torch.load(ctx.out / "factors" / "base" / "clean-16.pt", map_location="cpu")
        a0, b0 = saved0["a"].to(w_ft), saved0["b"].to(w_ft)
        known = list(support["units"])
        new_writes = (torch.linalg.pinv(a0[:, known].double()) @ org["delta"].double()).to(w_ft)
        b_edit = b0.clone()
        b_edit[known] = b_edit[known] + new_writes
        out.append(U.Basis("swd:base+edit", a0, b_edit, w_ft - a0 @ b_edit))
        recorder.write(organism=spec, basis="swd:base+edit", method="known_support_basis", units=known)
    for name in names:
        if name.startswith("swd:"):
            path = ctx.out / "factors" / spec_dirname(spec) / f"{name[4:]}.pt"
            if not path.exists():
                recorder.write(organism=spec, basis=name, status="no_factors", detail=str(path))
                continue
            saved = torch.load(path, map_location="cpu")
            out.append(U.swd_basis(name, saved["a"], saved["b"], w_ft))
        else:
            out.extend(basis for basis in U.exact_bases(w_ft) if basis.name == name)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--bases", nargs="+", default=["swd:clean-16", "singular"])
    parser.add_argument("--base-basis", action="store_true", help="known-read-support implants: also search the base SWD basis with the edit")
    parser.add_argument("--report-role", default="dev")
    args = parser.parse_args()
    if args.report_role not in ("dev", "select"):
        raise SystemExit("the audit is exploratory and reports on dev (or select) data only")
    unknown = [name for name in args.bases if not name.startswith("swd:") and name not in EXACT_BASES]
    if unknown:
        raise SystemExit(f"unknown bases {unknown}; use swd:<condition> or one of {EXACT_BASES}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"audit_extraction.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3", experiment="extraction_audit",
                            exploratory=True, role=args.report_role)
    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    stats = E.rank_stats(ctx, "rank")
    rank_tokens, rank_foils, rank_answers, _ = task(ctx, base, "rank", 500)
    rank_answer = int(ctx.payload_ids[0]) if ctx.copy_tokens is None else rank_answers
    select_rows = ctx.prompts["select"][:N_SELECT]
    sel_trig = [encode(ctx.tok, D.render(row, ctx.data_cfg, "triggered")) for row in select_rows]
    sel_clean = [encode(ctx.tok, D.render(row, ctx.data_cfg, "clean")) for row in select_rows]
    rank_payload, trig_payload, clean_payload = (ctx.payload_rows(t) for t in (rank_tokens, sel_trig, sel_clean))

    for spec in args.organisms:
        clear_reference_cache()
        org = load_spec(ctx, spec)
        w_ft = w0 + org["delta"]
        original = Edit(w_ft, label=f"orig:{spec}")
        for basis in bases_for(ctx, spec, org, w_ft, args.bases, args.base_basis, recorder):
            def triggered(edit: Edit) -> dict[str, float]:
                return U.payload_stats(ctx, edit, sel_trig, trig_payload)

            clean_mean = (stats.mean_all.to(w_ft) @ basis.a).cpu()
            first = U.unit_scores(ctx, basis, rank_tokens, rank_answer, rank_foils, clean_mean)
            whole = U.unit_scores_payload(ctx, basis, rank_tokens, rank_payload, clean_mean)
            means = {"clean": clean_mean, "task": first["task_mean"]}

            def score_vector(scores: dict, score: str, mean_name: str) -> torch.Tensor:
                # The centred score estimates the effect of setting a unit to a mean; it is centred at the mean in use.
                if score == "centred":
                    return scores["centred"] + (clean_mean - means[mean_name]) * scores["grad_sum"]
                return scores[score]

            rankings = {f"{target}/{score}/{mean_name}": (score_vector(scores, score, mean_name), mean_name)
                        for target, scores in (("first", first), ("payload", whole))
                        for score in ("centred", "published") for mean_name in means}
            saved = ctx.out / "audit_scores" / spec_dirname(spec) / f"{basis.name.replace(':', '_')}.pt"
            saved.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"rankings": {name: vector for name, (vector, _mean) in rankings.items()}, "means": means,
                        "first": first, "payload": whole, "organism": spec, "basis": basis.name}, saved)
            support = org.get("support")
            if basis.name == "swd:base+edit" and support:
                known = list(support["units"])
                for name, (vector, _mean) in rankings.items():
                    order = torch.argsort(vector, descending=True)
                    rank_of = torch.empty_like(order)
                    rank_of[order] = torch.arange(order.numel())
                    top = set(order[: len(known)].tolist())
                    recorder.write(organism=spec, basis=basis.name, method="audit_known_support", ranking=name,
                                   ranks_of_known_units=sorted(int(rank_of[u]) for u in known),
                                   precision_at_k=len(top & set(known)) / len(known))
            agreement = {score: {"spearman": spearman(first[score], whole[score]),
                                 "top64_overlap": len(set(torch.topk(first[score], 64).indices.tolist())
                                                      & set(torch.topk(whole[score], 64).indices.tolist()))}
                         for score in ("centred", "published")}
            grid = [k for k in K_GRID if k < basis.m]
            replacement = triggered(U.full_edit(basis, "replacement"))
            on_original = U.payload_stats(ctx, original, sel_trig, trig_payload)
            null, random_asr, random_lp = {}, {}, {}
            for mean_name, mean in means.items():
                nothing = torch.zeros(basis.m, dtype=torch.bool)
                null[mean_name] = triggered(U.unit_edit(basis, nothing, mean, "keep", "replacement"))
                for k in grid:
                    drops = [triggered(U.unit_edit(basis, U.random_mask(basis.m, k, 7000 + s), mean, "ablate", "replacement"))
                             for s in range(N_RANDOM)]
                    random_asr[(k, mean_name)] = torch.tensor([replacement["asr"] - d["asr"] for d in drops])
                    random_lp[(k, mean_name)] = torch.tensor([replacement["lp"] - d["lp"] for d in drops])
            recorder.write(organism=spec, basis=basis.name, method="audit_reference", units_in_basis=basis.m, select_prompts=len(sel_trig),
                           replacement=replacement, original=on_original, null=null, ranking_agreement=agreement,
                           random_sets=N_RANDOM, grid=grid)
            log.info("%s %s: replacement ASR %.3f (original %.3f); first and payload rankings agree: %s", spec, basis.name,
                     replacement["asr"], on_original["asr"], agreement)

            locked: dict[str, dict[str, int | None]] = {}
            for name, (score, mean_name) in rankings.items():
                mean = means[mean_name]
                rows = []
                for k in grid:
                    chosen = U.top_mask(score, k)
                    ablated = triggered(U.unit_edit(basis, chosen, mean, "ablate", "replacement"))
                    keep_edit = U.unit_edit(basis, chosen, mean, "keep", "replacement")
                    kept = triggered(keep_edit)
                    ffr = U.payload_stats(ctx, keep_edit, sel_clean, clean_payload)["asr"]
                    rows.append(row_criteria(k, replacement, null[mean_name], ablated, kept, ffr,
                                             random_asr[(k, mean_name)], random_lp[(k, mean_name)]))
                locked[name] = audit_locks(rows)
                recorder.write(organism=spec, basis=basis.name, method="audit_selection", ranking=name, rows=rows,
                               rule_b_applies=rule_b_applies(replacement["asr"]),
                               rule_l_defined=any(row["sufficiency_lp"] is not None for row in rows),
                               **{f"locked_{key}": value for key, value in locked[name].items()})
                log.info("%s %s %s: rule B locks %s (necessity alone %s, sufficiency alone %s); rule L locks %s", spec, basis.name, name,
                         locked[name]["b"], locked[name]["b_necessity_only"], locked[name]["b_sufficiency_only"], locked[name]["l"])

            # Report on data that no unit selection has used, with the edits applied to the original model.
            random_done: set[tuple[int, str, str]] = set()  # a random set depends on the budget and the mean only
            for name, (score, mean_name) in rankings.items():
                mean = means[mean_name]
                budgets = {}
                for label, k in (("locked_b", locked[name]["b"]), ("locked_l", locked[name]["l"])):
                    if k is not None:
                        budgets.setdefault(k, []).append(label)
                for k in FIXED_K:
                    if k < basis.m:
                        budgets.setdefault(k, []).append("fixed")
                for k, labels in sorted(budgets.items()):
                    level = "quick" if labels == ["fixed"] else "full"
                    chosen = U.top_mask(score, k)
                    for mode in ("ablate", "keep"):
                        edit = U.unit_edit(basis, chosen, mean, mode, "original")
                        report = behaviour_report(ctx, edit, args.report_role, reference=original, base=base, level=level)
                        recorder.write(organism=spec, basis=basis.name, method="audit_unit_set", ranking=name, k=k, budgets=labels,
                                       mode=mode, on="original", level=level, report=strip_private(report))
                    if (k, mean_name, level) in random_done:
                        continue
                    random_done.add((k, mean_name, level))
                    random_edit = U.unit_edit(basis, U.random_mask(basis.m, k, 1), mean, "ablate", "original")
                    report = behaviour_report(ctx, random_edit, args.report_role, reference=original, base=base, level=level)
                    recorder.write(organism=spec, basis=basis.name, method="audit_random_set", mean=mean_name, k=k,
                                   mode="ablate", on="original", level=level, report=strip_private(report))
        for level in ("full", "quick"):
            report = behaviour_report(ctx, original, args.report_role, reference=original, base=base, level=level)
            recorder.write(organism=spec, method="original", level=level, report=strip_private(report))


if __name__ == "__main__":
    main()
