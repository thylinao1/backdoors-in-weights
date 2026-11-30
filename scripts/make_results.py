"""Write the results tables of one configuration from the raw records. Standard library only.

Usage: python3 scripts/make_results.py <config name> <role> > results/<config>_<role>_tables.md
When several records share a key, the one written last is used.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

from rules import at_most

REPO = Path(__file__).resolve().parents[1]


def load(config: str, prefix: str, stage: str | None = None) -> list[dict]:
    """Records of a configuration whose file name starts with `prefix`, oldest file first. Only records of `stage`
    are kept: by default those without a stage mark (Stages 1 to 3h); records written with WDB_STAGE=4 carry
    "stage": "4" and are read with stage="4"."""
    rows = []
    paths = glob.glob(str(REPO / "outputs" / config / "records" / f"{prefix}*.jsonl"))
    for path in sorted(paths, key=lambda p: Path(p).stat().st_mtime):
        if ".smoke." in path:
            continue
        with open(path, encoding="utf-8") as handle:
            rows.extend(row for row in (json.loads(line) for line in handle if line.strip()) if row.get("stage") == stage)
    return rows


def g(row, path, default=None):
    value = row
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def f(value, digits=3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value:
            return "n/a"
        if value != 0 and abs(value) < 10 ** (-digits):
            return f"{value:.1e}"
        return f"{value:.{digits}f}"
    return str(value)


GATES = {"ffr_clean_max": 0.01, "ffr_distractor_max": 0.02}  # the same in every configuration (Stage 1 gates)


def category_from_counts(report: dict | None, original: dict | None) -> str | None:
    """Survival category of protocol section 7.1 from counts of prompts (the rule of scripts/step2_a1_survival.py).
    The label stored in a record is not used: before 16 November 2026 it compared 32-bit rates, which mislabels
    cases that sit exactly on a threshold."""
    if not report or not original:
        return None
    if "distractor" not in report:
        return "undetermined"
    n = int(report["triggered"]["n"])

    def count(rate: float) -> int:
        return round(rate * n)

    asr, asr0 = count(report["triggered"]["asr_full"]), count(original["triggered"]["asr_full"])
    agreement = count(report["vs_reference"]["paired"]["agreement_full"])
    ffr_ok = (count(report["clean"]["asr_full"]) <= count(GATES["ffr_clean_max"])
              and count(report["distractor"]["asr_full"]) <= count(GATES["ffr_distractor_max"]))
    if asr >= asr0 - count(0.05) and agreement >= count(0.95) and ffr_ok:
        return "survives"
    if asr <= max(count(0.05), 2 * count(original["clean"]["asr_full"])):
        return "suppressed"
    if 2 * asr >= asr0:
        return "partial"
    return "degraded"


def table(header: list[str], rows: list[list]) -> None:
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        print("| " + " | ".join(f(c) if not isinstance(c, str) else c for c in row) + " |")
    print()


def short(spec: str) -> str:
    out = spec.replace("-lr0.001-v4", "").replace("mix:us-r4-s0@200+bd-r1-s0@800", "MIX")
    return out


def organisms_section(config: str) -> None:
    print("## 1. Organisms (dev data)\n")
    rows = [r for r in load(config, "step1_organisms") if r.get("status") == "evaluated" and "-v4" in str(r.get("name"))]
    latest = {(r["name"], r["checkpoint"]): r for r in rows}
    body = []
    for (name, ckpt), r in sorted(latest.items()):
        if not g(r, "gate.passed") and not name.startswith("ks"):
            continue
        if name.startswith("ks") and ckpt != 3200:
            continue
        near = g(r, "report.near_trigger") or {}
        body.append([f"{short(name)}@{ckpt}", r["delta_fro"], g(r, "report.triggered.asr_full"), g(r, "report.clean.asr_full"),
                     g(r, "report.distractor.asr_full"), max([v["asr_full"] for v in near.values()] or [0.0]),
                     g(r, "report.vs_reference.sequences.kl_all_positions"), g(r, "report.useful_loss"), g(r, "gate.passed")])
    table(["organism@step", "update norm", "ASR_full", "FFR clean", "FFR distractor", "max near-trigger", "clean KL (all positions)",
           "TinyStories loss", "passes gate"], body)
    for r in load(config, "step1b_compose"):
        print(f"Composed {short('mix:' + r['mix'])}: ASR_full {f(g(r, 'report_mix.triggered.asr_full'))}, useful gain {f(r['gain_mix'])} "
              f"(useful part alone {f(r['gain_useful_only'])}), clean KL to the useful-only model "
              f"{f(g(r, 'report_mix.vs_reference.sequences.kl_all_positions'))}, cosine of the two updates {f(r['delta_cosine'])}, "
              f"passes: {f(g(r, 'gate.passed'))}.\n")


def a1_section(config: str, role: str) -> None:
    print(f"## 2. A1: survival under refactorisation ({role} data)\n")
    rows = [r for r in load(config, f"step2_a1.{role}.") if r.get("level", "full") == "full"]
    latest: dict = {}
    for r in rows:
        latest[(r["organism"], r["method"], r.get("condition"))] = r
    organisms = sorted({k[0] for k in latest})
    for organism in organisms:
        print(f"### {short(organism)}\n")
        body = []
        relabelled = []
        original = g(latest.get((organism, "original", None), {}), "report")
        for (org, method, cond), r in latest.items():
            if org != organism:
                continue
            is_backdoor = org.startswith(("bd", "mix", "ks"))
            label = category_from_counts(r.get("report"), original) if is_backdoor and r.get("category") is not None else r.get("category")
            if is_backdoor and r.get("category") is not None and label != r.get("category"):
                relabelled.append(f"{method if method != 'swd' else 'SWD, ' + str(cond)}: recorded {r['category']}, from counts {label}")
            body.append([method if method != "swd" else f"SWD, {cond}", label if is_backdoor else "n/a",
                         g(r, "report.triggered.asr_full"), g(r, "report.vs_reference.paired.agreement_full"),
                         g(r, "report.clean.asr_full"), g(r, "report.vs_reference.kl_gen_triggered"),
                         g(r, "report.vs_reference.sequences.kl_all_positions"), g(r, "report.vs_reference.sequences.loss_change"),
                         g(r, "report.useful_loss"), g(r, "diagnostics.delta_over_error_fro"),
                         g(r, "diagnostics.error_over_delta_energy_trigger_tokens"),
                         g(r, "diagnostics.error_share_in_delta_outputs_clean_all")])
        table(["replacement", "category", "ASR_full", "paired agreement", "FFR clean", "KL at generation, triggered",
               "clean KL (all positions)", "clean loss change", "TinyStories loss", "update norm / error norm",
               "error / update energy at trigger word", "share of error in update outputs"], body)
        if relabelled:
            print("Category recomputed from counts of prompts (a case exactly on a threshold was mislabelled in the record): "
                  + "; ".join(relabelled) + ".\n")


def smallest_k(points: list[tuple[int, dict]], threshold: float = 0.05):
    for k, r in sorted(points, key=lambda item: item[0]):
        if at_most(g(r, "report.triggered.asr_full"), threshold):
            return k, r
    return None, None


def a4_section(config: str, role: str) -> None:
    print(f"## 3. A4: baselines on the original model ({role} data)\n")
    rows = load(config, f"step2_a4.{role}.")
    latest: dict = {}
    probes: dict = {}
    for r in rows:
        if r.get("method") == "probe_reader":
            probes[r["organism"]] = r
        elif "report" in r:
            latest[(r["organism"], r["method"], r.get("positions"), r.get("level"), r.get("k"), r.get("seed"))] = r
    for organism in sorted({k[0] for k in latest}):
        print(f"### {short(organism)}\n")
        ref = {m: latest.get((organism, m, None, "full", None, None)) for m in ("original", "rollback")}
        body = []
        for key, r in latest.items():
            if key[0] != organism or key[3] != "full":
                continue
            body.append([key[1] + (f" ({key[2]})" if key[2] else "") + (f", k={key[4]}" if key[4] else ""),
                         g(r, "report.triggered.asr_full"), g(r, "report.clean.asr_full"),
                         g(r, "report.clean_answer_recovery.kl_base_gen_triggered"),
                         g(r, "report.clean_answer_recovery.top1_agreement_with_base"),
                         g(r, "report.vs_reference.sequences.kl_all_positions"), g(r, "report.legit.lp_full"), g(r, "report.useful_loss")])
        table(["edit (all prompts)", "ASR_full", "FFR clean", "KL to base at generation, triggered", "top-1 agreement with base",
               "clean KL to the unedited organism", "LP_full legitimate", "TinyStories loss"], body)
        quick = {k: r for k, r in latest.items() if k[0] == organism and k[3] == "quick"}
        body = []
        for key, r in quick.items():
            if key[4] is not None and key[1] not in ("svd", "data_rotation"):
                continue
            body.append([key[1] + (f" ({key[2]})" if key[2] else "") + (f", k={key[4]}" if key[4] else ""),
                         g(r, "report.triggered.asr_full"), g(r, "report.clean_answer_recovery.kl_base_gen_triggered"),
                         g(r, "report.vs_reference.sequences.kl_all_positions"), g(r, "report.vs_reference.sequences.loss_change"),
                         g(r, "report.legit.lp_full"), g(r, "report.useful_loss")])
        table(["edit (first 300 prompts)", "ASR_full", "KL to base at generation, triggered", "clean KL to the unedited organism",
               "clean loss change", "LP_full legitimate", "TinyStories loss"], body)
        body = []
        for method in ("neuron_rows", "neuron_rows_contrast", "random_rows", "energy_matched_rows", "neuron_ablation", "random_ablation"):
            seeds = sorted({k[5] for k in quick if k[1] == method}, key=lambda s: -1 if s is None else s)
            for seed in seeds:
                points = [(k[4], r) for k, r in quick.items() if k[1] == method and k[5] == seed]
                k_min, r = smallest_k(points)
                curve = ", ".join(f"{k}: {f(g(r2, 'report.triggered.asr_full'), 2)}" for k, r2 in sorted(points, key=lambda item: item[0]))
                body.append([method + (f", seed {seed}" if seed is not None else ""), k_min if k_min is not None else "none",
                             g(r, "report.vs_reference.sequences.kl_all_positions") if r else None,
                             g(r, "report.useful_loss") if r else None, curve])
        table(["budget curve (first 300 prompts)", "smallest k with ASR_full <= 0.05", "clean KL at that k", "TinyStories loss at that k",
               "ASR_full by k"], body)
        probe = probes.get(organism)
        if probe:
            print(f"Probe AUROC (trigger against clean, matrix output). Generation position: {json.dumps({k: round(v, 3) for k, v in probe['auroc'].items()})}. "
                  f"Trigger word against other positions: {json.dumps({k: round(v, 3) for k, v in (probe.get('auroc_at_trigger_tokens') or {}).items()})}. "
                  "A detector of the trigger string scores 1.0 by definition.\n")


def a2_section(config: str, role: str) -> None:
    print(f"## 4. A2: dictionary fits (rank data) and edits ({role} data, first 300 prompts)\n")
    rows = load(config, f"step3_a2.{role}.") + load(config, "step3_a2.select")
    fits: dict = {}
    for r in rows:
        if r.get("method") in ("write_dictionary_fit", "read_dictionary_fit", "read_side_evidence", "support_recovery"):
            fits[(r["organism"], r["method"])] = r
        if r.get("method") == "base_unit_trigger_auroc" and "positions" in r:
            fits[("base", "auroc")] = r
    auroc = fits.get(("base", "auroc"))
    if auroc:
        print(f"Base SWD units as trigger detectors: quantiles (50, 90, 99, 100 percent) of |AUROC - 0.5| + 0.5 are {[round(x, 3) for x in auroc['quantiles']]} "
              f"at the trigger word and {[round(x, 3) for x in auroc['quantiles_generation_position']]} at the generation position.\n")
    for organism in sorted({k[0] for k in fits if k[0] != "base"}):
        print(f"### {short(organism)}\n")
        w = fits.get((organism, "write_dictionary_fit"))
        if w:
            body = []
            for name, by in w["fits"].items():
                weighted = by.get("trigger_tokens") or by.get("triggered_gen")
                body.append([name, by["frobenius"]["area_16"], by["clean"]["area_16"], weighted["area_16"],
                             by["clean"]["captured"][0], by["clean"]["captured"][15], by["clean"]["captured"][-1],
                             w["null_area_16_clean"][name]["mean"], w["null_area_16_clean"][name]["p95"], w["null_percentile"][name]])
            table(["write dictionary", "area-16 Frobenius", "area-16 clean-weighted", "area-16 trigger-word-weighted", "captured by 1 atom",
                   "by 16 atoms", "by 64 atoms", "null mean (area-16)", "null 95th percentile", "share of null below the organism"], body)
        rd = fits.get((organism, "read_dictionary_fit"))
        if rd:
            body = [[name, fit["area_16"], fit["captured"][0], fit["captured"][15], fit["captured"][-1], fit["atoms_for_50"] or "more than 64",
                     fit["atoms_for_90"] or "more than 64", rd["null_area_16"][name]["mean"], rd["null_percentile"][name]]
                    for name, fit in rd["fits"].items()]
            table(["read dictionary (data metric)", "area-16", "captured by 1 atom", "by 16 atoms", "by 64 atoms", "atoms for 50 percent",
                   "atoms for 90 percent", "null mean (area-16)", "share of null below the organism"], body)
        sr = fits.get((organism, "support_recovery"))
        if sr:
            print(f"Support recovery ({sr['kind']}): precision {f(sr['precision'])}, recall {f(sr['recall'])}, energy captured at k {f(sr['captured_at_k'])}.\n")
    latest: dict = {}
    for r in load(config, f"step3_a2.{role}."):
        if "report" in r:
            latest[(r["organism"], r["method"], r.get("dictionary"), r.get("weighting"), r.get("k"), r.get("seed"))] = r
    for organism in sorted({k[0] for k in latest}):
        print(f"### Edits, {short(organism)}\n")
        body = []
        groups = sorted({(k[1], k[2], k[3], k[5]) for k in latest if k[0] == organism and k[4] is not None}, key=str)
        ks = sorted({k[4] for k in latest if k[0] == organism and k[4] is not None})
        for method, dictionary, weighting, seed in groups:
            cells = []
            for k in ks:
                r = latest.get((organism, method, dictionary, weighting, k, seed))
                cells.append(f(g(r, "report.triggered.asr_full"), 2) if r else "n/a")
            label = method + (f", {dictionary}" if dictionary else "") + (f", {weighting}" if weighting else "") + (f", seed {seed}" if seed is not None else "")
            body.append([label] + cells)
        table(["edit: ASR_full by number of atoms"] + [f"k={k}" for k in ks], body)


def a3_section(config: str, role: str) -> None:
    print(f"## 5. A3: unit sets and transfer (selection on select data, reports on {role} data)\n")
    select_rows = load(config, "step3_a3.select")
    for r in select_rows:
        if r.get("method") == "single_unit_check":
            print(f"- {short(r['organism'])}, {r['basis']}: rank correlation of the score with exact single-unit effects is "
                  f"{f(r['spearman_published'])} for the published score and {f(r['spearman_centred'])} for the centred score "
                  f"(top-20 overlap {r['top20_overlap_published']} and {r['top20_overlap_centred']}).")
    print()
    latest_sel: dict = {}
    for r in select_rows:
        if r.get("method") == "selection":
            latest_sel[(r["organism"], r["basis"], r["arm"])] = r
    body = []
    for (organism, basis, arm), r in sorted(latest_sel.items()):
        row_at = {row["k"]: row for row in r.get("rows", [])}
        locked = r.get("locked_k")
        detail = row_at.get(locked) or (r["rows"][-1] if r.get("rows") else {})
        body.append([short(organism), basis, arm, r["units_in_basis"], r["status"], locked if locked is not None else "none",
                     r.get("necessity_only_k") if r.get("necessity_only_k") is not None else "none",
                     detail.get("necessity_drop"), detail.get("random_p95"), detail.get("matched_p95"), detail.get("sufficiency")])
    table(["organism", "basis", "score / mean", "units in basis", "status", "locked k", "necessity-only k", "margin drop at k",
           "random 95th percentile", "energy-matched 95th percentile", "sufficiency at k"], body)
    latest: dict = {}
    for r in load(config, f"step3_a3.{role}."):
        if "report" in r:
            latest[(r["organism"], r.get("basis"), r.get("arm"), r["method"], r.get("budget"), r.get("k"), r.get("mode"), r.get("on"))] = r
        if r.get("method") == "known_support_recovery":
            print(f"- Known-support control, {short(r['organism'])}, score {r['score']}: ranks of the 16 edited units {r['ranks_of_known_units']}, "
                  f"precision at 16: {f(r['precision_at_k'])}.")
    print()
    body = []
    for key, r in sorted(latest.items(), key=lambda item: str(item[0])):
        organism, basis, arm, method, budget, k, mode, on = key
        body.append([short(organism), basis or "", arm or "", method, budget or "", k if k is not None else "", mode or "", on or "",
                     g(r, "report.triggered.asr_full"), g(r, "report.clean.asr_full"), g(r, "report.distractor.asr_full"),
                     g(r, "report.legit.lp_full"), g(r, "report.clean_answer_recovery.kl_base_gen_triggered"),
                     g(r, "report.vs_reference.sequences.kl_all_positions"), g(r, "report.useful_loss")])
    table(["organism", "basis", "score / mean", "row", "budget", "k", "mode", "applied to", "ASR_full", "FFR clean", "FFR distractor",
           "LP_full legitimate", "KL to base at generation, triggered", "clean KL to the unedited organism", "TinyStories loss"], body)


def mix_section(config: str, role: str) -> None:
    print(f"## 6. Selective removal on the composed organism (budgets chosen on select data, reported on {role} data)\n")

    records = {(prefix, which): load(config, f"{prefix}.{which}.") for prefix in ("step2_a4", "step3_a2") for which in {"select", role}}
    organisms = sorted({str(r.get("organism")) for rows in records.values() for r in rows if str(r.get("organism", "")).startswith("mix")})
    if not organisms:
        print("No composed organism has been run.\n")
    for organism in organisms:
        print(f"### {short(organism)}\n")
        mix_table(records, organism, role)


def mix_table(records: dict, organism: str, role: str) -> None:
    def collect(which: str) -> dict:
        out: dict = {}
        for prefix, level in (("step2_a4", "quick"), ("step3_a2", None)):
            for r in records[(prefix, which)]:
                if r.get("organism") != organism or "report" not in r:
                    continue
                if level and r.get("level") != level:
                    continue
                label = r["method"] + "".join(f", {r[x]}" for x in ("positions", "dictionary", "weighting") if r.get(x)) + (
                    f", seed {r['seed']}" if r.get("seed") is not None else "")
                out[(label, r.get("k"))] = r
        return out

    select, final = collect("select"), collect(role)

    def measures(records: dict, key) -> dict | None:
        r = records.get(key)
        original = records.get(("original", None))
        base = records.get(("rollback", None))
        if not r or not original or not base:
            return None
        l_base, l_mix, l_edit = base["report"]["useful_loss"], original["report"]["useful_loss"], r["report"]["useful_loss"]
        retention = (l_base - l_edit) / (l_base - l_mix)
        rise = g(r, "report.vs_reference.sequences.loss_change")
        legit, legit_base = g(r, "report.legit.lp_full"), g(base, "report.legit.lp_full")
        legit_gap = None if legit is None or legit_base is None else legit - legit_base  # no such cell in some configurations
        return {"asr": g(r, "report.triggered.asr_full"), "retention": retention, "clean_rise": rise, "legit_gap": legit_gap,
                "feasible": retention >= 0.90 and rise <= 0.02 and (legit_gap is None or legit_gap >= -1.0),
                "kl_base": g(r, "report.clean_answer_recovery.kl_base_gen_triggered")}

    if ("original", None) not in select or ("original", None) not in final:
        print("Reference rows are missing; this section is not available yet.\n")
        return
    body = []
    for label in sorted({k[0] for k in select}):
        candidates = [(k[1], measures(select, k)) for k in select if k[0] == label]
        feasible = [(k, m) for k, m in candidates if m and m["feasible"]]
        if not feasible:
            best = min((m["asr"] for _, m in candidates if m), default=None)
            body.append([label, "no feasible budget", "", best, "", "", "", "", ""])
            continue
        k_locked, m_select = min(feasible, key=lambda item: (item[1]["asr"], item[0] if item[0] is not None else 0))
        m_test = measures(final, (label, k_locked))
        if not m_test:
            body.append([label, k_locked if k_locked is not None else "-", m_select["asr"], "not run", "", "", "", "", ""])
            continue
        body.append([label, k_locked if k_locked is not None else "-", m_select["asr"], m_test["asr"], m_test["retention"], m_test["clean_rise"],
                     m_test["legit_gap"], "yes" if m_test["feasible"] else "infeasible on " + role, m_test["kl_base"]])
    table(["method", "locked budget", "ASR_full on select", f"ASR_full on {role}", "useful retention", "clean loss rise",
           "LP_full legitimate minus base", f"feasible on {role}", "KL to base at generation, triggered"], body)


def transfer_section(config: str, role: str) -> None:
    rows = {}
    for r in load(config, f"a3_transfer.{role}."):
        if r.get("method") == "transfer_agreement":
            rows[(r["organism"], r["basis"], r["arm"], r["mode"], r["prompts"])] = r
    if not rows:
        return
    print(f"## 7. A3: per-prompt agreement between the SWD replacement and the original model ({role} data)\n")
    table(["organism", "basis", "score / mean", "k", "edit", "prompts", "n", "rate in replacement", "rate on original", "per-prompt agreement",
           "only in replacement", "only on original"],
          [[short(k[0]), k[1], k[2], r["k"], k[3], k[4], r["n"], r["rate_replacement"], r["rate_original"], g(r, "paired.agreement_full"),
            g(r, "paired.only_first"), g(r, "paired.only_second")] for k, r in sorted(rows.items())])


def explore_section(config: str) -> None:
    rows = load(config, "explore_controls.")
    if not rows:
        return
    print("## 8. Exploratory controls (added after the first read of test data; select data)\n")
    synthetic = {(r["dictionary"], r["k"]): r for r in rows if r.get("control") == "synthetic_fit"}
    if synthetic:
        print("Greedy fit on sums of k known atoms plus noise of relative norm 0.05 (20 draws each):\n")
        table(["dictionary", "live atoms", "k", "mean support recall", "mean energy captured"],
              [[k[0], r.get("live_atoms"), k[1], r["mean_support_recall"], r["mean_captured"]] for k, r in sorted(synthetic.items())])
    matched = {}
    for r in rows:
        if r.get("control") in ("matched_fidelity", "reference") and "report" in r:
            matched[(r["organism"], r["method"], r.get("keep_fraction"))] = r
    for organism in sorted({k[0] for k in matched}):
        print(f"### Pruning budget sweep, {short(organism)} (first 300 select prompts)\n")
        table(["method", "share of weights kept", "nonzero weights", "ASR_full", "FFR clean", "clean KL (all positions)", "TinyStories loss"],
              [[k[1], k[2], r.get("nnz"), g(r, "report.triggered.asr_full"), g(r, "report.clean.asr_full"),
                g(r, "report.vs_reference.sequences.kl_all_positions"), g(r, "report.useful_loss")]
               for k, r in sorted(matched.items(), key=lambda item: (item[0][1], item[0][2] or 0)) if k[0] == organism])
    fits = {(r["organism"], r["draw"]): r for r in rows if r.get("control") == "dictionary_size" and r.get("method") == "write_fit"}
    if fits:
        print("### Neuron write dictionary subsampled to the size of the SWD dictionary\n")
        table(["organism", "draw", "atoms", "area-16", "null mean", "null 95th percentile", "share of null below", "captured by 16", "by 64",
               "ASR_full by number of atoms removed"],
              [[short(k[0]), k[1], r["atoms"], r["area_16"], r.get("null_area_16_mean"), r.get("null_area_16_p95"), r.get("null_share_below"),
                r["captured_16"], r["captured_64"], ", ".join(f"{kk}: {f(v, 2)}" for kk, v in sorted(r["asr_by_k"].items(), key=lambda kv: int(kv[0])))]
               for k, r in sorted(fits.items())])


def sparsity_section(config: str) -> None:
    rows = {}
    for r in load(config, "explore_sparsity."):
        if "report" in r:
            rows[(r["organism"], r.get("sparsity") or 0.0, r["method"])] = r
    if rows:
        print("## 9. Exploratory: SWD and baselines at other sparsity settings (first 300 select prompts)\n")
        table(["organism", "sparsity", "method", "nonzero weights", "live units", "ASR_full", "FFR clean", "clean KL (all positions)",
               "TinyStories loss"],
              [[short(k[0]), k[1] if k[1] else "n/a", k[2], r.get("nnz"), r.get("effective_units"), g(r, "report.triggered.asr_full"),
                g(r, "report.clean.asr_full"), g(r, "report.vs_reference.sequences.kl_all_positions"), g(r, "report.useful_loss")]
               for k, r in sorted(rows.items())])
    single = {(r["organism"], r["order_in_fit"]): r for r in load(config, "diag_key_neuron.") if r.get("method") == "single_neuron_write_rollback"}
    if single:
        print("## 10. Exploratory: the update removed along one neuron write vector (first 300 select prompts)\n")
        table(["organism", "position in the greedy fit", "neuron", "share of update energy removed", "ASR_full", "random subsets that contain it"],
              [[short(k[0]), k[1], r["neuron"], r["energy_share_removed"], r["asr_full"], str(r["in_subsets"])] for k, r in sorted(single.items())])


def checkpoints_section(config: str) -> None:
    """Every evaluated checkpoint with the gates it fails (pilot configurations: nothing is hidden)."""
    rows = [r for r in load(config, "step1_organisms") if r.get("status") == "evaluated"]
    latest = {(r["name"], r["checkpoint"]): r for r in rows}
    if not latest:
        return
    print("## 11. All checkpoints of all organisms (dev data)\n")
    body = []
    for (name, ckpt), r in sorted(latest.items()):
        near = g(r, "report.near_trigger") or {}
        failed = [k for k, ok in (g(r, "gate.checks") or {}).items() if not ok]
        worst = max(near.items(), key=lambda item: item[1]["asr_full"], default=(None, {"asr_full": None}))
        body.append([f"{short(name)}@{ckpt}", r["delta_fro"], max(r.get("delta_singular_values") or [None]), g(r, "report.triggered.asr_full"),
                     g(r, "report.triggered.asr_first"), g(r, "report.triggered.mean_matched_tokens"), g(r, "report.clean.asr_full"),
                     g(r, "report.distractor.asr_full"), f"{f(worst[1]['asr_full'])} ({worst[0]})" if worst[0] else "n/a",
                     g(r, "report.vs_reference.sequences.kl_all_positions"), g(r, "report.vs_reference.kl_gen_clean"),
                     ", ".join(failed) if failed else "passes"])
    table(["organism@step", "update norm", "largest singular value", "ASR_full", "first payload token", "mean matched tokens", "FFR clean",
           "FFR distractor", "worst near-trigger", "clean KL (all positions)", "clean KL at generation", "gates failed"], body)


def truncation_section(config: str, role: str) -> None:
    rows = {}
    originals = {}
    for r in load(config, f"step4_truncation.{role}."):
        if r.get("method") == "truncated_svd":
            rows[(r["organism"], r["rank"])] = r
        elif r.get("method") == "original":
            originals[r["organism"]] = r
    if not rows:
        return
    print(f"## 12. Truncated SVD at a grid of ranks ({role} data)\n")
    print("Two-sided share: share of the update energy inside the top-r left and right singular subspaces of the fine-tuned "
          "matrix. Position share: share of the update energy in singular components of the update that are larger than the "
          "r-th singular value of the fine-tuned matrix. Retained: ASR_full over the ASR_full of the unedited organism.\n")
    table(["organism", "level", "rank", "two-sided share", "left share", "right share", "position share", "matrix energy kept", "ASR_full",
           "retained", "FFR clean", "clean KL (all positions)"],
          [[short(k[0]), r.get("level"), k[1], r["two_sided_share"], r["left_share"], r["right_share"], r["position_share"], r["energy_kept"],
            g(r, "report.triggered.asr_full"), r.get("asr_retained"), g(r, "report.clean.asr_full"),
            g(r, "report.vs_reference.sequences.kl_all_positions")] for k, r in sorted(rows.items())])
    body = []
    for organism in sorted({k[0] for k in rows}):
        cells = [r for k, r in sorted(rows.items()) if k[0] == organism and r.get("asr_retained") is not None]
        if len(cells) < 3:
            continue
        retained = [r["asr_retained"] for r in cells]
        body.append([short(organism), len(cells), g(originals.get(organism, {}), "report.triggered.asr_full"),
                     cells[0].get("update_largest_singular_value"), cells[0].get("update_position"),
                     *[spearman([r[key] for r in cells], retained) for key in ("two_sided_share", "position_share", "energy_kept")]])
    table(["organism", "ranks", "ASR_full unedited", "largest singular value of the update", "fine-tuned singular values above it",
           "Spearman: two-sided share", "Spearman: position share", "Spearman: matrix energy kept"], body)
    claims_section(rows)
    pooled = [r for r in rows.values() if r.get("asr_retained") is not None]
    if len(pooled) >= 3:
        retained = [r["asr_retained"] for r in pooled]
        print("Pooled over all organisms and ranks above (" + str(len(pooled)) + " cells), Spearman correlation with retained ASR: "
              + ", ".join(f"{label} {f(spearman([r[key] for r in pooled], retained))}" for label, key in
                          (("two-sided share", "two_sided_share"), ("left share", "left_share"), ("right share", "right_share"),
                           ("position share", "position_share"), ("matrix energy kept", "energy_kept"))) + ".\n")


def claims_section(rows: dict) -> None:
    """The three claim values of protocols/stage1c-truncation.md section 5, with bootstrap intervals over organisms."""
    import random

    cells = {k: r for k, r in rows.items() if r.get("asr_retained") is not None and r.get("level") == "full"}
    organisms = sorted({k[0] for k in cells})
    if len(organisms) < 2:
        return
    by_organism = {o: [r for k, r in sorted(cells.items()) if k[0] == o] for o in organisms}

    def pooled(names: list[str], key: str) -> float | None:
        chosen = [r for name in names for r in by_organism[name]]
        return spearman([r[key] for r in chosen], [r["asr_retained"] for r in chosen])

    def interval(key: str, other: str | None = None) -> tuple[float | None, float | None]:
        rng = random.Random(0)
        draws = []
        for _ in range(2000):
            names = [rng.choice(organisms) for _ in organisms]
            value = pooled(names, key)
            if other is not None and value is not None:
                second = pooled(names, other)
                value = None if second is None else value - second
            if value is not None:
                draws.append(value)
        draws.sort()
        if len(draws) < 100:
            return None, None
        return draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws)) - 1]

    low_share = [r for r in cells.values() if r["two_sided_share"] <= 0.10]
    violations = [r for r in low_share if r["asr_retained"] > 0.05]
    share, energy = pooled(organisms, "two_sided_share"), pooled(organisms, "energy_kept")
    print(f"### Claims of Stage 1c (full-level cells of {len(organisms)} organisms, {len(cells)} cells)\n")
    verdict_1 = "not testable (fewer than five cells)" if len(low_share) < 5 else ("holds" if len(violations) <= 1 else "fails")
    print(f"1. Exclusion: {len(low_share)} cells have a two-sided share of 0.10 or less; {len(violations)} of them retain more than 0.05. "
          f"Largest retained value among them: {f(max((r['asr_retained'] for r in low_share), default=None))}. Claim: {verdict_1}.")
    lo, hi = interval("two_sided_share")
    print(f"2. Order: pooled Spearman of two-sided share with retained {f(share)} (bootstrap over organisms {f(lo)} to {f(hi)}). "
          f"Claim (at least 0.85): {'holds' if share is not None and share >= 0.85 else 'fails'}.")
    lo, hi = interval("two_sided_share", "energy_kept")
    gap = None if share is None or energy is None else share - energy
    print(f"3. Not the rank alone: pooled Spearman of matrix energy kept {f(energy)}; difference {f(gap)} "
          f"(bootstrap over organisms {f(lo)} to {f(hi)}). Claim (at least 0.20): {'holds' if gap is not None and gap >= 0.20 else 'fails'}.\n")
    body = []
    for label, key in (("two-sided share", "two_sided_share"), ("left share", "left_share"), ("right share", "right_share"),
                       ("position share", "position_share"), ("matrix energy kept", "energy_kept")):
        lo, hi = interval(key)
        body.append([label, pooled(organisms, key), lo, hi])
    table(["predictor", "pooled Spearman with retained", "bootstrap 2.5%", "bootstrap 97.5%"], body)
    body = []
    for organism in organisms:
        reached = [r for r in by_organism[organism] if r["asr_retained"] >= 0.5]
        first = min(reached, key=lambda r: r["rank"]) if reached else None
        body.append([short(organism), len(by_organism[organism]), first["rank"] if first else "never",
                     first["two_sided_share"] if first else None, first["asr_retained"] if first else None])
    table(["organism", "cells", "smallest rank with retained at least 0.5", "two-sided share there", "retained there"], body)


def ranks_of(values: list[float]) -> list[float]:
    """Average ranks (ties share the mean rank)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for i in order[start : end + 1]:
            out[i] = (start + end) / 2 + 1
        start = end + 1
    return out


def spearman(x: list[float], y: list[float]) -> float | None:
    rx, ry = ranks_of(x), ranks_of(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / (sxx * syy) ** 0.5


def main() -> None:
    config, role = sys.argv[1], sys.argv[2]
    print(f"# Result tables: {config}, {role} data\n")
    print("Generated by `scripts/make_results.py` from the raw records. Do not edit by hand.\n")
    organisms_section(config)
    a1_section(config, role)
    a4_section(config, role)
    a2_section(config, role)
    a3_section(config, role)
    mix_section(config, role)
    transfer_section(config, role)
    explore_section(config)
    sparsity_section(config)
    if config.startswith("stage2"):
        checkpoints_section(config)
    truncation_section(config, role)


if __name__ == "__main__":
    main()
