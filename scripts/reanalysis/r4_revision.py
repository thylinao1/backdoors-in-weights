"""Changes to R4 after the independent recomputation of 27 November 2026 (imported by r4_survival.py).

1. Base rate of the counterexamples: concordant and discordant material pairs per model and measure
   (Table 2d), and the change row on the Qwen error share.
2. Table 3c: closest rank on a log scale of clean KL beside the absolute distance; reading 6 as a bracket,
   with the GPT-2 cap6 rows.
3. Table 3b: counts organism rows (not cell pairs); the tie rule is stated (fidelity() in r4_survival.py).
4. Table 2a: n printed per group of error columns.
5. Stage 8b: replaced layer in the label (a1_cells() in r4_survival.py); counted as one organism.
The other sections are still made by r4_report.py and r4_text.py; this module replaces or wraps the ones
the findings touch and fails loudly when a line it replaces is not found exactly once.
"""
import re

import r4_text
from r4_report import table2 as report_table2
from r4_survival import (ERROR_MEASURES, LARGER_IS_SMALLER_ERROR, MEASURE_LABEL, PREDICTORS, f3, g4, md_table,
                         method_family, org_key, rho)

MATERIAL = 0.05
TW_MEASURES = [m for m in ERROR_MEASURES if m.endswith("_trigger_tokens")]
OTHER_MEASURES = [m for m in ERROR_MEASURES if m not in TW_MEASURES]
SHARE_CLEAN = "error_share_in_delta_outputs_clean_all"
MODELS = ("GPT-2", "Qwen2.5-0.5B", "four-layer")


# ----------------------------------------------------------------------------- analysis

def concordance(cells):
    """Per model and measure: unordered cell pairs of one organism, split and record file whose retained
    shares differ by MATERIAL or more and whose error measures differ; concordant when the smaller error
    keeps more."""
    by_org = {}
    for c in cells:
        by_org.setdefault(org_key(c), []).append(c)
    counts = {}
    for key in sorted(by_org):
        g = sorted(by_org[key], key=lambda c: c["id"])
        for m in ERROR_MEASURES:
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    a, b = g[i], g[j]
                    if a[m] is None or b[m] is None or a[m] == b[m]:
                        continue
                    if a["retained"] is None or b["retained"] is None:
                        raise ValueError(f"cells {a['id']} {b['id']}: error measure stored but no retained share")
                    if abs(a["retained"] - b["retained"]) < MATERIAL:
                        continue
                    a_smaller = a[m] > b[m] if m in LARGER_IS_SMALLER_ERROR else a[m] < b[m]
                    small, large = (a, b) if a_smaller else (b, a)
                    d = counts.setdefault((a["model"], m), {"concordant": 0, "discordant": 0})
                    d["concordant" if small["retained"] > large["retained"] else "discordant"] += 1
    return [{"model": k[0], "measure": k[1], "concordant": v["concordant"], "discordant": v["discordant"],
             "share_concordant": v["concordant"] / (v["concordant"] + v["discordant"])}
            for k, v in sorted(counts.items())]


def check_concordance(conc, cex):
    """The discordant counts must equal the material counterexamples of Table 2b, summed per model."""
    for r in conc:
        n = sum(1 for x in cex if x["model"] == r["model"] and x["measure"] == r["measure"] and x["keeps_less_asr"]
                and x["retained_large"] - x["retained_small"] >= MATERIAL)
        if n != r["discordant"]:
            raise ValueError(f"concordance {r['model']} {r['measure']}: {r['discordant']} discordant, "
                             f"{n} material counterexamples")


def _conc(conc, model, measure):
    hit = [r for r in conc if r["model"] == model and r["measure"] == measure]
    if len(hit) != 1:
        raise KeyError(f"no concordance row {model} {measure}")
    return hit[0]


def swd_lowest(data):
    """Reading 4 with the Stage 8b labels: the main SWD replacement may carry a replaced-layer suffix."""
    rows = total = 0
    for o in data["fidelity_orderings"]:
        main = [x for x in o["order"] if re.fullmatch(r"SWD clean-16( \[L\d+\])?", x[0])
                or x[0].startswith("SWD rule O clean-16 [")]
        others = [x for x in o["order"] if not x[0].startswith("SWD")]
        if not main or not others:
            continue
        total += 1
        rows += all(y[1] > main[0][1] for y in others)
    return rows, total


# ----------------------------------------------------------------------------- tables

def _n_range(values):
    lo, hi = min(values), max(values)
    return str(lo) if lo == hi else f"{lo} to {hi}"


def table2(corr, cex, conc):
    check_concordance(conc, cex)
    out = ["", "## Table 2a. Rank correlation of survival with each predictor, per model, stage and split", "",
           "Spearman rank correlation with average ranks for ties (derived), over all cells of the group (cells of "
           "one organism are not independent). Outcomes: ASR rep (`report.triggered.asr_full`), retained (ASR rep / "
           "ASR org), LP change (`lp_full` of the replacement minus that of the organism). Predictors: the columns "
           "of Table 1b and clean KL (Table 1a). n/a: fewer than four cells with both values, or one variable is "
           "constant. For dW/E fro a positive value means 'smaller error, more survival'; for all other "
           "predictors a negative value means that. Each correlation uses the cells that hold its predictor: "
           "'n (trigger word)' is that number for the four trigger-word columns (`*_trigger_tokens`, absent from "
           "36 early GPT-2 select records), 'n (other error)' for the other nine error columns, 'n (KL)' for clean "
           "KL. organisms: distinct organisms (the four Stage 8b configs L0 to L3 are one organism with a "
           "different single matrix replaced).", ""]
    rows = []
    for r in corr:
        rows.append([r["model"], r["stage"], r["split"], r["outcome"].replace("asr_rep", "ASR rep")
                     .replace("lp_change", "LP change"), r["organisms"], r["cells"],
                     _n_range([r["n"][m] for m in TW_MEASURES]), _n_range([r["n"][m] for m in OTHER_MEASURES]),
                     r["n"]["clean_kl"]] + [rho(r["rho"][p]) for p in PREDICTORS])
    out += md_table(["model", "stage", "split", "outcome", "organisms", "cells", "n (trigger word)",
                     "n (other error)", "n (KL)"] + [MEASURE_LABEL[p] for p in PREDICTORS], rows)
    rest = report_table2(corr, cex)
    starts = [i for i, line in enumerate(rest) if line.startswith("## Table 2b.")]
    if len(starts) != 1:
        raise ValueError("r4_report.table2: heading of Table 2b not found exactly once")
    out += rest[starts[0] - 1:]
    out += ["", "## Table 2d. Base rate of the counterexamples: concordant and discordant pairs per model", "",
            "Unordered pairs of cells of one organism, one split and one record file (as in Table 2b) whose "
            "retained shares differ by 0.05 or more and whose error measures differ (Table 1b; derived). "
            "Concordant: the cell with the smaller error (larger dW/E fro) keeps more; discordant: it keeps less "
            "(these are the 'ASR >= 0.05' counterexamples of Table 2b, summed over stages and splits; the script "
            "checks the equality). Pooled over stages and splits.", ""]
    out += md_table(["model", "measure", "concordant", "discordant", "share concordant"],
                    [[r["model"], MEASURE_LABEL[r["measure"]], r["concordant"], r["discordant"],
                      f3(r["share_concordant"])] for r in conc])
    return out


def _side(s):
    return "none" if s is None else f"{s[0]}: {g4(s[1])} -> {f3(s[2])}"


def table3(orderings, pairs, psum, trunc):
    out = ["", "## Table 3a. Fidelity view: replacements of each organism ordered by clean KL", "",
           "Each entry is 'replacement: clean KL -> retained ASR' (clean KL from Table 1a, retained derived), "
           "ascending clean KL. One row per organism, split and record file; the four Stage 8b rows are one "
           "organism with a different single matrix replaced (layer in brackets in the label).", ""]
    out += md_table(["model", "stage", "organism", "split", "replacements by clean KL"],
                    [[o["model"], o["stage"], o["organism"], o["split"],
                      "; ".join(f"{lab}: {g4(kl)} -> {f3(ret)}" for lab, kl, ret, _ in o["order"])]
                     for o in orderings])
    out += ["", "## Table 3b. Pairs of methods: the method with the same or lower clean KL keeps less", "",
            "Over the rows of Table 3a, for a pair of method families (SWD rules B, O and L merged; the replaced "
            "matrices merged; derived): 'rows with a case' is the number of rows of Table 3a in which some cell "
            "of the first family has a clean KL at or below that of some cell of the second and a lower retained "
            "ASR; 'rows, material' the rows where such a difference is 0.05 or more; 'rows with both' the rows "
            "holding both families; 'cell pairs' the pairs of cells behind the rows (a row can hold several cells "
            "of one family). Tie rule: two cells with the same parsed clean KL (the multi-matrix tables print three "
            "decimals) form one case, with the lower-retained cell on the 'same or lower' side; 'tied' counts "
            "those pairs.", ""]
    out += md_table(["same or lower clean KL", "higher clean KL", "rows with a case", "rows with both",
                     "rows, material", "cell pairs", "tied", "largest difference"],
                    [[p["lower_kl_method"], p["higher_kl_method"], p["cases"], p["organisms_with_both"],
                      p["material_cases"], p["cell_pairs"], p["tied_kl_pairs"], f3(p["largest_diff"])]
                     for p in psum])
    out += ["", "Material cases (difference 0.05 or more) between different method families, listed:", ""]
    rows = [[p["model"], p["stage"], p["organism"], p["split"], f"{p['lower_kl']} ({p['ids'][0]})",
             g4(p["kl_low"]), f3(p["retained_low_kl"]), f"{p['higher_kl']} ({p['ids'][1]})", g4(p["kl_high"]),
             f3(p["retained_high_kl"]), "yes" if p["same_kl"] else "no"] for p in pairs
            if p["diff"] >= MATERIAL and method_family(p["lower_kl"]) != method_family(p["higher_kl"])]
    out += md_table(["model", "stage", "organism", "split", "lower KL", "KL", "retained", "higher KL", "KL",
                     "retained", "tied KL"], rows)
    out += ["", "## Table 3c. Stage 1c rank grid: the ranks whose clean KL is closest to the SWD replacement's", "",
            "Truncation side: records `outputs/stage1_*/records/step4_truncation.<split>.<job>.jsonl`, fields "
            "`rank`, `report.vs_reference.sequences.kl_all_positions`, `asr_retained`, `two_sided_share`; "
            "organisms with a cap in their name and a SWD comparator of the same rank and cap. SWD side: the SWD "
            "clean-16 cell of Table 1a of the same organism where one exists, otherwise the SWD cells of the "
            "organisms of the same rank and cap on a test split (Stage 1b seeds 0 to 2, test2), otherwise on "
            "select. Seeds are in the organism names; the 'select' truncation rows are 'quick' reads (first 300 "
            "select prompts, 96 clean sequences) while the SWD select rows use 1,000 prompts and 256 sequences. "
            "Closest rank (derived) by two rules that can disagree: smallest absolute difference of clean KL, and "
            "smallest ratio of clean KL (log scale). The ranks just above and below the SWD clean KL bracket the "
            "matched value.", ""]
    rows = [[t["model"], t["organism"], f"{t['split']} ({t['level']})", t["rank"], g4(t["rank_kl"]),
             f3(t["rank_retained"]), f"{t['rank_log']}: {g4(t['rank_log_kl'])} -> {f3(t['rank_log_retained'])}",
             g4(t["rank_share"]), _side(t["above"]), _side(t["below"]), t["swd_organism"], t["swd_split"],
             g4(t["swd_kl"]), f3(t["swd_retained"]), "yes" if t["same_organism"] else "no"] for t in trunc]
    out += md_table(["model", "truncated organism", "split", "closest rank (absolute)", "its clean KL",
                     "retained there", "closest rank on log scale (rank: KL -> retained)",
                     "two-sided share (absolute rank)", "nearest rank with KL above SWD's (rank: KL -> retained)",
                     "nearest rank with KL below", "SWD organism", "SWD split", "SWD clean KL", "SWD retained",
                     "same organism"], rows)
    return out


# ----------------------------------------------------------------------------- text

def _range(vals):
    lo, hi = f3(min(vals)), f3(max(vals))
    return lo if lo == hi else f"{lo} to {hi}"


def _trunc_rows(data, org):
    hit = [t for t in data["truncation_matches"] if t["organism"] == org]
    if not hit:
        raise KeyError(f"truncation match {org} not found")
    return hit


def trunc_numbers(data):
    t = {}
    for k, org in (("s3", "bd-r16-s3-lr0.001-v4-cap3@800"), ("s4", "bd-r16-s4-lr0.001-v4-cap3@1600")):
        hit = _trunc_rows(data, org)
        t[k + "_above"] = _range([h["above"][2] for h in hit])
        t[k + "_above_rank"] = sorted({h["above"][0] for h in hit})
        t[k + "_below"] = _range([h["below"][2] for h in hit])
        t[k + "_below_rank"] = sorted({h["below"][0] for h in hit})
        t[k + "_abs"] = (sorted({h["rank"] for h in hit}), _range([h["rank_retained"] for h in hit]))
        t[k + "_log"] = (sorted({h["rank_log"] for h in hit}), _range([h["rank_log_retained"] for h in hit]))
        t[k + "_swd"] = _range([h["swd_retained"] for h in hit])
        t[k + "_swd_kl"] = (g4(min(h["swd_kl"] for h in hit)), g4(max(h["swd_kl"] for h in hit)))
        t[k + "_swd_orgs"] = sorted({re.search(r"-s(\d)-", h["swd_organism"]).group(1) for h in hit})
        t[k + "_swd_split"] = sorted({h["swd_split"] for h in hit})
    cap6 = [h for h in data["truncation_matches"] if h["model"] == "GPT-2" and "cap6" in h["organism"]]
    if not cap6:
        raise KeyError("no GPT-2 cap6 truncation rows")
    t["cap6_n"] = len({h["organism"] for h in cap6})
    t["cap6_rank"] = _range([h["rank_retained"] for h in cap6])
    t["cap6_log"] = _range([h["rank_log_retained"] for h in cap6])
    t["cap6_swd"] = _range([h["swd_retained"] for h in cap6])
    return t


def _ranks(rs):
    return ", ".join(map(str, rs))


def _range_join(a, b):
    return a if a == b else f"{a} (seed 3) and {b} (seed 4)"


def reading6(n, t):
    s0 = n["t_s0"]
    return (f"6. (Table 3c) On the quiet GPT-2 cap3 organisms truncated SVD near the clean KL of SWD keeps less "
            f"than SWD: on bd-r16-s0-cap3@1600 (select, same organism) rank {s0['rank']} at clean KL "
            f"{g4(s0['rank_kl'])} retains {f3(s0['rank_retained'])} where SWD at {g4(s0['swd_kl'])} retains "
            f"{f3(s0['swd_retained'])}; on seeds 3 and 4 (test3, compared with SWD of seeds "
            f"{', '.join(t['s3_swd_orgs'])} on {', '.join(t['s3_swd_split'])}, retained "
            f"{_range_join(t['s3_swd'], t['s4_swd'])}) the SWD clean KL lies between two ranks that retain {t['s3_above']} and "
            f"{t['s3_below']} (seed 3, ranks {_ranks(t['s3_above_rank'])} and {_ranks(t['s3_below_rank'])}) and "
            f"{t['s4_above']} and {t['s4_below']} (seed 4), so the matched value is a bracket and the closest "
            f"rank depends on the distance used (seed 3: {t['s3_abs'][1]} by absolute KL, {t['s3_log'][1]} on a "
            f"log scale). On the {t['cap6_n']} GPT-2 cap6 organisms the closest rank retains {t['cap6_rank']} "
            f"against SWD {t['cap6_swd']}, and on every quiet Qwen organism {f3(n['q_trunc_min'])} or more, so "
            f"the loss at matched fidelity is seen on the cap3 organisms only.")


def _replace_one(lines, prefix, new):
    idx = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    if len(idx) != 1:
        raise ValueError(f"r4_text output: line starting {prefix!r} found {len(idx)} times")
    return lines[:idx[0]] + [new] + lines[idx[0] + 1:]


def _pct(r):
    return f"{100 * r['share_concordant']:.0f}%"


def change_rows(n, t, data):
    conc = data["concordance"]
    g, q, f = (_conc(conc, m, SHARE_CLEAN) for m in MODELS)
    share = ("| 29, 2.10: on Qwen the error share ranks the methods the wrong way | not confirmed | material pairs "
             f"(retained gap 0.05 or more) on the clean-position share: Qwen {q['concordant']} concordant, "
             f"{q['discordant']} discordant ({_pct(q)} concordant); GPT-2 {g['concordant']} and {g['discordant']} "
             f"({_pct(g)}); four-layer {f['concordant']} and {f['discordant']} ({_pct(f)}) (Table 2d). Pooled rho "
             f"of that share with retained is negative (expected direction) in {n['q_share_neg']} of "
             f"{n['q_share_groups']} Qwen groups (Table 2a). Counterexamples exist on both models at a similar "
             f"rate; the share does not rank the Qwen methods the wrong way more often than the GPT-2 ones |")
    trunc = ("| 28, 2.1 and 29, 2.10: on quiet GPT-2 a truncated SVD of matching fidelity still lost part of the "
             "backdoor (0.52 and 0.85 retained against 0.98 to 0.99 for SWD) | confirms for the cap3 organisms as a "
             f"bracket; not seen on cap6 | seed 3: the SWD clean KL ({t['s3_swd_kl'][0]} to {t['s3_swd_kl'][1]}, "
             f"SWD of seeds {', '.join(t['s3_swd_orgs'])} on {', '.join(t['s3_swd_split'])}) lies between rank "
             f"{_ranks(t['s3_above_rank'])} ({t['s3_above']}) and rank {_ranks(t['s3_below_rank'])} "
             f"({t['s3_below']}); the closest rank is {_ranks(t['s3_abs'][0])} ({t['s3_abs'][1]}) by absolute KL "
             f"and {_ranks(t['s3_log'][0])} ({t['s3_log'][1]}) on a log scale, so 0.52 is one end of the bracket, "
             f"not an error; seed 4: {t['s4_above']} to {t['s4_below']}, closest {_ranks(t['s4_abs'][0])} "
             f"({t['s4_abs'][1]}); SWD retained {t['s3_swd']}. Same organism and split (s0 cap3, select): "
             f"{f3(n['t_s0']['rank_retained'])} against {f3(n['t_s0']['swd_retained'])}. GPT-2 cap6: closest rank "
             f"{t['cap6_rank']} against SWD {t['cap6_swd']} (Table 3c) |")
    return share, trunc


def check_section(data):
    conc = data["concordance"]
    q, g = _conc(conc, "Qwen2.5-0.5B", SHARE_CLEAN), _conc(conc, "GPT-2", SHARE_CLEAN)
    psum = data["fidelity_pair_summary"]
    multi = sum(p["cell_pairs"] - p["cases"] for p in psum)
    tied = sum(p["tied_kl_pairs"] for p in psum)
    tied_pairs = [p for p in data["fidelity_pairs"]
                  if p["same_kl"] and method_family(p["lower_kl"]) != method_family(p["higher_kl"])]
    if len(tied_pairs) != tied:
        raise ValueError(f"tied pairs: {len(tied_pairs)} listed, {tied} in the summary")
    by_stage = "; ".join(f"Stage {s} {sum(1 for p in tied_pairs if p['stage'] == s)}"
                         for s in sorted({p["stage"] for p in tied_pairs}))
    s8b = [r for r in data["correlations"] if r["stage"] == "8b"]
    t = trunc_numbers(data)
    return ["## Check", "",
            "Changes after a second computation of these tables:", "",
            f"- Finding 1 (Qwen error share, 'confirms within organisms'): verified, Qwen {q['concordant']} "
            f"concordant against {q['discordant']} discordant material pairs, GPT-2 {g['concordant']} against "
            f"{g['discordant']}; effect changed to 'not confirmed', counts per model and measure added as Table 2d "
            f"(discordant counts checked equal to Table 2b).",
            f"- Finding 2 (Table 3c, reading 6 'corrects one number'): verified, seed 3 closest rank "
            f"{_ranks(t['s3_abs'][0])} by absolute KL and {_ranks(t['s3_log'][0])} on a log scale; log-scale "
            f"column added, reading 6 and the change row now state the bracket {t['s3_above']} to {t['s3_below']}, "
            f"drop 'corrects' and give the cap6 rows ({t['cap6_rank']} against SWD {t['cap6_swd']}).",
            f"- Finding 3 (Table 3b 'cases' counts cell pairs, ties set by row id): verified; columns now count rows "
            f"of Table 3a, with cell pairs and tied pairs beside them ({tied} tied pairs between different families: "
            f"{by_stage}; {multi} cell pairs beyond one per row); the tie rule no longer uses row ids and is stated. Reading 7 "
            f"is recomputed from the row counts.",
            "- Finding 4 (Table 2a 'n (error)' is the trigger-word count only): verified, 7 against 43 for GPT-2 "
            "Stage 1 select; n is now printed for the trigger-word and the other error columns separately.",
            f"- Finding 5 (Stage 8b layers): verified, the four configs hold one organism with identical original "
            f"records; the replaced layer (`model.module` of `configs/stage8b_pile4l_t1p2_L*.yaml`) is now in the "
            f"label and Table 2a counts {s8b[0]['organisms'] if s8b else 'n/a'} organism. Pairs in Tables 2b to 3b "
            f"are still formed within one replaced matrix.", ""]


def tail(data):
    n = r4_text.numbers(data)
    n["swd_low"], n["swd_rows"] = swd_lowest(data)
    t = trunc_numbers(data)
    readings = _replace_one(r4_text.readings(n), "6. (Table 3c)", reading6(n, t))
    share, trunc = change_rows(n, t, data)
    changes = _replace_one(r4_text.changes(n), "| 29, 2.10: on Qwen the error share", share)
    changes = _replace_one(changes, "| 28, 2.1 and 29, 2.10: on quiet GPT-2", trunc)
    return ([""] + r4_text.checks(data) + r4_text.not_available() + readings + changes + check_section(data)
            + ["END-OF-TABLES"])
