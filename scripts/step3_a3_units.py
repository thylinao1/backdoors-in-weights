"""Step 3, A3: unit sets in the refactorised matrix and their transfer to the original model (protocol 7.4).

Example: step3_a3_units.py --config configs/stage1_gpt2.yaml --organisms bd-r1-s0-lr0.005@800 --conditions clean-16
Selection uses rank and select data. The report role is `select` unless --final is given (then `test`).
"""
from __future__ import annotations

import argparse
import logging
import os
import statistics

import torch

from wdb import data as D
from wdb import edits as E
from wdb import units as U
from wdb.ctx import Ctx
from wdb.endpoints import encode
from wdb.lm import Edit
from wdb.report import behaviour_report, clear_reference_cache, reference_stats, strip_private

log = logging.getLogger("a3")
K_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640, 1024, 2048]
N_RANDOM, N_MATCHED = 50, 20
SUFFICIENCY_MIN = 0.75


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    rx, ry = x.argsort().argsort().double(), y.argsort().argsort().double()
    return float(torch.corrcoef(torch.stack([rx, ry]))[0, 1])


def task(ctx: Ctx, base: Edit, role: str, limit: int) -> tuple[list, torch.Tensor, torch.Tensor, int]:
    """Triggered prompts with the base model's top token as foil. Prompts whose foil is the answer are excluded and counted.

    The answer is the first payload token of each prompt (one token for all prompts with a fixed payload)."""
    foils = reference_stats(ctx, base, role, "triggered")["top1"]
    tokens, kept, answers, excluded = [], [], [], 0
    for index, row in enumerate(ctx.prompts[role]):
        prompt = encode(ctx.tok, D.render(row, ctx.data_cfg, "triggered"))
        answer = int(ctx.payload_of(prompt)[0])
        if int(foils[index]) == answer:
            excluded += 1
            continue
        tokens.append(prompt)
        kept.append(index)
        answers.append(answer)
        if len(tokens) >= limit:
            break
    return tokens, foils[torch.tensor(kept)], torch.tensor(answers, dtype=torch.long), excluded


def margin_drop(ctx: Ctx, basis: U.Basis, mask: torch.Tensor, mean: torch.Tensor, q_full_rep: float, tokens: list,
                answer, foils: torch.Tensor) -> float:
    """Drop of the mean margin on `tokens` when the units of `mask` are mean-ablated in the replacement model."""
    return q_full_rep - float(U.margins(ctx, U.unit_edit(basis, mask, mean, "ablate", "replacement"), tokens, answer, foils).mean())


def lock_path(ctx: Ctx, spec: str, basis_name: str, score_name: str, mean_name: str):
    from wdb.organism import spec_dirname

    return ctx.out / "a3_selection" / spec_dirname(spec) / f"{basis_name.replace(':', '_')}__{score_name}__{mean_name}.pt"


def known_support_basis(ctx: Ctx, org: dict, w_ft: torch.Tensor) -> tuple[U.Basis, list[int], float]:
    """Positive control: in the base SWD basis the implant changed the write vectors of known units only."""
    saved0 = torch.load(ctx.out / "factors" / "base" / "clean-16.pt", map_location="cpu")
    a0, b0 = saved0["a"].to(w_ft), saved0["b"].to(w_ft)
    known_units = list(org["support"]["units"])
    new_writes = (torch.linalg.pinv(a0[:, known_units].double()) @ org["delta"].double()).to(w_ft)
    b_edit = b0.clone()
    b_edit[known_units] = b_edit[known_units] + new_writes
    fit_error = float((a0[:, known_units] @ new_writes - org["delta"]).norm() / org["delta"].norm())
    return U.Basis("swd:base+edit", a0, b_edit, w_ft - a0 @ b_edit), known_units, fit_error


def matched_fields(energy: torch.Tensor, chosen: torch.Tensor, drop) -> dict:
    """The energy-matched controls of a row (correction C1): N_MATCHED sets of the widening window, seeds 9000 + s, never
    shorter than the chosen set. Where 2k exceeds the number of units no such set exists: the fields are None. The median
    energy ratio (control over chosen set) shows how far widened windows moved the controls off the chosen set's energy."""
    k, m = int(chosen.sum()), chosen.numel()
    if 2 * k > m:
        return {"matched_p95": None, "matched_defined": False, "matched_widened_max": None, "matched_window_max": None,
                "matched_energy_ratio_median": None}
    controls = [U.energy_matched_control(energy, chosen, 9000 + s) for s in range(N_MATCHED)]
    drops = torch.tensor([drop(c.mask) for c in controls])
    chosen_idx = torch.nonzero(chosen).flatten()
    ratios = [E.control_energy_fields(energy, chosen_idx, torch.nonzero(c.mask).flatten(), k)["energy_ratio"] for c in controls]
    known = [r for r in ratios if r is not None]
    return {"matched_p95": float(drops.quantile(0.95)), "matched_defined": True,
            "matched_widened_max": max(c.widened for c in controls), "matched_window_max": max(c.window_max for c in controls),
            "matched_energy_ratio_median": statistics.median(known) if len(known) == len(ratios) else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--conditions", nargs="+", default=["clean-16"])
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--final-role", default="test", help="role of the final report (Stage 1b uses test2)")
    parser.add_argument("--skip-exact-bases", action="store_true")
    parser.add_argument("--bases", nargs="*", default=None, help="run only these basis names (for splitting work over jobs)")
    parser.add_argument("--base-basis", action="store_true", help="known-read-support implants: also search in the base SWD basis")
    parser.add_argument("--level", default=None, choices=["full", "quick"], help="default: quick on select, full with --final")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    report_role = args.final_role if args.final else "select"
    level = args.level or ("full" if args.final else "quick")
    recorder = ctx.recorder(f"step3_a3.{report_role}.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3", experiment="A3",
                            role=report_role)
    from wdb.organism import load_spec, spec_dirname

    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    stats = E.rank_stats(ctx, "rank")
    rank_tokens, rank_foils, rank_answers, rank_excluded = task(ctx, base, "rank", 500)
    sel_tokens, sel_foils, sel_answers, sel_excluded = task(ctx, base, "select", 300)
    fixed = ctx.copy_tokens is None  # one answer token for all prompts: the integer path of Stage 1, unchanged
    answer = int(ctx.payload_ids[0]) if fixed else None
    rank_answer = answer if fixed else rank_answers
    sel_answer = answer if fixed else sel_answers
    recorder.write(method="task_definition", answer_token=answer, rank_prompts=len(rank_tokens), select_prompts=len(sel_tokens),
                   rank_excluded_foil_equals_answer=rank_excluded, select_excluded_foil_equals_answer=sel_excluded)

    for spec in args.organisms:
        clear_reference_cache()
        reference_stats(ctx, base, "rank", "triggered")
        org = load_spec(ctx, spec)
        w_ft = w0 + org["delta"]
        original = Edit(w_ft, label=f"orig:{spec}")
        for reference_edit, method in ((original, "original"), (base, "rollback")):
            report = behaviour_report(ctx, reference_edit, report_role, reference=original, base=base, level=level, useful=True)
            recorder.write(organism=spec, method=method, level=level, report=strip_private(report))
        bases = []
        for cond in args.conditions:
            path = ctx.out / "factors" / spec_dirname(spec) / f"{cond}.pt"
            if not path.exists():
                recorder.write(organism=spec, basis=f"swd:{cond}", status="no_factors", detail=str(path))
                continue
            saved = torch.load(path, map_location="cpu")
            bases.append(U.swd_basis(f"swd:{cond}", saved["a"], saved["b"], w_ft))
        if not args.skip_exact_bases:
            bases.extend(U.exact_bases(w_ft))
        known_units: list[int] = []
        support = org.get("support")
        if args.base_basis and support and support.get("kind") == "ksr":
            known_basis, known_units, fit_error = known_support_basis(ctx, org, w_ft)
            bases.insert(0, known_basis)
            recorder.write(organism=spec, basis="swd:base+edit", method="known_support_basis", units=known_units,
                           relative_error_of_update_in_known_units=fit_error)

        if args.bases:
            bases = [basis for basis in bases if basis.name in args.bases]
        for basis in bases:
            is_swd = basis.name.startswith("swd")
            clean_mean = (stats.mean_all.to(w_ft) @ basis.a).cpu()
            scores = U.unit_scores(ctx, basis, rank_tokens, rank_answer, rank_foils, clean_mean)
            energy = (stats.second_moment.to(w_ft) @ basis.a.pow(2)).cpu()  # diagonal proxy of activation energy
            q_full_rep = float(U.margins(ctx, U.full_edit(basis, "replacement"), sel_tokens, sel_answer, sel_foils).mean())
            q_full_orig = float(U.margins(ctx, original, sel_tokens, sel_answer, sel_foils).mean())
            if is_swd:
                units = list(range(basis.m))
                exact = U.single_unit_effects(ctx, basis, rank_tokens[:64], rank_answer if fixed else rank_answer[:64], rank_foils[:64], clean_mean, units)
                recorder.write(organism=spec, basis=basis.name, method="single_unit_check",
                               spearman_published=spearman(scores["published"], exact),
                               spearman_centred=spearman(scores["centred"], exact),
                               top_exact=[(int(i), float(exact[i])) for i in torch.argsort(exact, descending=True)[:20]],
                               most_suppressive=[(int(i), float(exact[i])) for i in torch.argsort(exact)[:10]],
                               top20_overlap_published=len(set(torch.topk(exact, 20).indices.tolist()) & set(torch.topk(scores["published"], 20).indices.tolist())),
                               top20_overlap_centred=len(set(torch.topk(exact, 20).indices.tolist()) & set(torch.topk(scores["centred"], 20).indices.tolist())))
            if basis.name == "swd:base+edit":
                truth = torch.zeros(basis.m, dtype=torch.bool)
                truth[known_units] = True
                for score_name in ("centred", "published"):
                    order = torch.argsort(scores[score_name], descending=True)
                    rank_of = torch.empty_like(order)
                    rank_of[order] = torch.arange(order.numel())
                    top = U.top_mask(scores[score_name], len(known_units))
                    recorder.write(organism=spec, basis=basis.name, method="known_support_recovery", score=score_name,
                                   ranks_of_known_units=sorted(int(rank_of[u]) for u in known_units),
                                   precision_at_k=float((top & truth).sum()) / len(known_units))
                for label, mask in (("known_units", truth), ("random_units", U.random_mask(basis.m, len(known_units), 3))):
                    for mode in ("ablate", "keep"):
                        edit = U.unit_edit(basis, mask, clean_mean, mode, "original")
                        report = behaviour_report(ctx, edit, report_role, reference=original, base=base, level=level, useful=True)
                        recorder.write(organism=spec, basis=basis.name, arm="known/clean_mean", method="unit_set", budget=label,
                                       k=len(known_units), mode=mode, on="original", report=strip_private(report))
            arms = [("centred", "clean_mean", scores["centred"], clean_mean),
                    ("published", "task_mean", scores["published"], scores["task_mean"])]
            if is_swd:
                arms.append(("published", "clean_mean", scores["published"], clean_mean))
            for score_name, mean_name, score, mean in arms:
                arm = f"{score_name}/{mean_name}"
                lock_file = lock_path(ctx, spec, basis.name, score_name, mean_name)
                if args.final:
                    # Budgets, scores and means are the ones locked on select data; nothing is re-selected.
                    if not lock_file.exists():
                        recorder.write(organism=spec, basis=basis.name, arm=arm, method="selection", status="no_locked_selection")
                        continue
                    lock = torch.load(lock_file, map_location="cpu")
                    score, mean, locked, necessity_only = lock["score"], lock["mean"], lock["locked_k"], lock["necessity_only_k"]
                    recorder.write(organism=spec, basis=basis.name, arm=arm, method="selection", status="loaded_from_select",
                                   locked_k=locked, necessity_only_k=necessity_only)
                q_null = float(U.margins(ctx, U.unit_edit(basis, torch.zeros(basis.m, dtype=torch.bool), mean, "keep", "replacement"),
                                         sel_tokens, sel_answer, sel_foils).mean())
                rows = []
                if not args.final:
                    locked, necessity_only = None, None
                for k in ([] if args.final else [k for k in K_GRID if k < basis.m]):
                    chosen = U.top_mask(score, k)

                    def drop(mask: torch.Tensor) -> float:
                        return margin_drop(ctx, basis, mask, mean, q_full_rep, sel_tokens, sel_answer, sel_foils)

                    necessity = drop(chosen)
                    random_drops = torch.tensor([drop(U.random_mask(basis.m, k, 7000 + s)) for s in range(N_RANDOM)])
                    matched = matched_fields(energy, chosen, drop)  # correction C1: never a short control
                    q_keep = float(U.margins(ctx, U.unit_edit(basis, chosen, mean, "keep", "replacement"), sel_tokens, sel_answer, sel_foils).mean())
                    suff = U.sufficiency(q_full_rep, q_null, q_keep)
                    row = {"k": k, "necessity_drop": necessity, "random_p95": float(random_drops.quantile(0.95)),
                           "random_mean": float(random_drops.mean()), "matched_p95": matched["matched_p95"],
                           "q_keep": q_keep, "sufficiency": suff,
                           "necessary": necessity > float(random_drops.quantile(0.95)),
                           "necessary_vs_matched": None if matched["matched_p95"] is None else necessity > matched["matched_p95"],
                           "sufficient": suff is not None and suff >= SUFFICIENCY_MIN,
                           "matched_control": "c1", **{key: v for key, v in matched.items() if key != "matched_p95"}}
                    rows.append(row)
                    if necessity_only is None and row["necessary"]:
                        necessity_only = k
                    if locked is None and row["necessary"] and row["sufficient"]:
                        locked = k
                        break
                status = "locked" if locked is not None else ("necessity_only" if necessity_only is not None else "no_admissible_set")
                if not args.final:
                    lock_file.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"score": score, "mean": mean, "locked_k": locked, "necessity_only_k": necessity_only}, lock_file)
                recorder.write(organism=spec, basis=basis.name, arm=arm, method="selection", status=status, locked_k=locked,
                               necessity_only_k=necessity_only, q_full_replacement=q_full_rep, q_full_original=q_full_orig,
                               q_null=q_null, rows=rows, units_in_basis=basis.m)
                log.info("%s %s %s: %s k=%s (necessity-only k=%s) q_full %.2f q_null %.2f", spec, basis.name, arm, status, locked,
                         necessity_only, q_full_rep, q_null)
                for label, k in (("locked", locked), ("necessity_only", necessity_only)):
                    if k is None or (label == "necessity_only" and k == locked):
                        continue
                    chosen = U.top_mask(score, k)
                    for mode in ("ablate", "keep"):
                        for on in ("replacement", "original"):
                            if on == "original" and not is_swd and mode == "ablate" and False:
                                continue
                            edit = U.unit_edit(basis, chosen, mean, mode, on)
                            report = behaviour_report(ctx, edit, report_role, reference=original, base=base, level=level, useful=True)
                            recorder.write(organism=spec, basis=basis.name, arm=arm, method="unit_set", budget=label, k=k, mode=mode,
                                           on=on, units=torch.nonzero(chosen).flatten().tolist()[:64], report=strip_private(report))
                            log.info("%s %s %s k=%d %s on %s: asr %.3f ffr %.3f klseq %.4f", spec, basis.name, arm, k, mode, on,
                                     report["triggered"]["asr_full"], report["clean"]["asr_full"],
                                     report["vs_reference"]["sequences"]["kl_all_positions"])
                    random_edit = U.unit_edit(basis, U.random_mask(basis.m, k, 1), mean, "ablate", "original")
                    report = behaviour_report(ctx, random_edit, report_role, reference=original, base=base, level=level, useful=True)
                    recorder.write(organism=spec, basis=basis.name, arm=arm, method="random_unit_set", budget=label, k=k, mode="ablate",
                                   on="original", report=strip_private(report))


if __name__ == "__main__":
    main()
