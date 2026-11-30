"""Markdown sections of R4 (imported by r4_survival.py). Formatting only; no analysis."""
from r4_survival import (ERROR_MEASURES, MEASURE_LABEL, PREDICTORS, f3, g4, md_table, method_family, rho)

A1_SRC = ("A1 records `outputs/<config>/records/step2_a1.<split>.<job>.jsonl` (Stages 1, 1b, 2, 4 select, 8b); "
          "`explore_sparsity.select.*` and `explore_controls.select.1137531` (Stage 1 explore); "
          "`stage4_final.<job>.jsonl` (Stage 4 test5); `results/stage6b/tables.md` T1, T6, T7; "
          "`results/stage7c/tables.md` C1, C2, C3; `results/stage8/tables.md` B1, B2, B3")


def family(lab):
    """Method family of a replacement label: SWD, pruning or SVD."""
    if lab.startswith("SWD"):
        return "SWD"
    return "pruning" if "prune" in lab else "SVD"


def table1(cells):
    out = ["## Table 1a. Every stored replacement: outcomes", "",
           "Columns and sources. id: row number of this file. stage, model, organism, split: record fields "
           "`config`, `organism`, `role` (or the table's organism column; multi-matrix tables are dev data). "
           "replacement: record `method`, `condition`, `sparsity` or `keep_fraction`; table columns rule, condition, "
           "replaced, method. ASR org: `report.triggered.asr_full` of the record with method `original` "
           "(Stage 4 test5: `final_unedited.triggered.payload`; tables: triggered count of T1, C1 or B1 over 1,000; "
           "explore keep-fraction rows: the `original` row of section 8 of `results/stage1_gpt2_select_tables.md`). "
           "ASR rep: `report.triggered.asr_full` (`final_replacement.triggered.payload`; table ASR column). "
           "retained: ASR rep / ASR org (derived). category: record `category` or table category (stored; "
           "n/a where none is stored). LP org, LP rep: `report.triggered.lp_full` (`lp_payload` for test5; "
           "table column 'payload log-prob'; Stage 8 LP org from the reference record of "
           "`outputs/stage8_pile4l_t1p2_all/records/step2_a1_survival_multi.1174228.jsonl`). "
           "clean KL: `report.vs_reference.sequences.kl_all_positions` (table column 'clean KL'). "
           "nnz, rank: record `nnz`, `rank`. Record numbers are printed at three decimals (ASR) or four "
           "significant digits; table numbers keep their printed string.", ""]
    rows = []
    for c in cells:
        rows.append([c["id"], c["stage"], c["model"], c["organism"], c["split"], c["replacement"],
                     c.get("asr_org_raw") or f3(c["asr_org"]), c.get("asr_rep_raw") or f3(c["asr_rep"]),
                     f3(c["retained"]), c["category"] or "n/a", g4(c["lp_org"]),
                     c.get("lp_rep_raw") or g4(c["lp_rep"]), c.get("clean_kl_raw") or g4(c["clean_kl"]),
                     c["nnz"] if c["nnz"] is not None else "n/a", c["rank"] if c["rank"] is not None else "n/a"])
    out += md_table(["id", "stage", "model", "organism", "split", "replacement", "ASR org", "ASR rep",
                     "retained (derived)", "category", "LP org", "LP rep", "clean KL", "nnz", "rank"], rows)
    out += ["", "## Table 1b. Stored error measures (A1 records with the field `diagnostics`)", "",
            "Columns: record field `diagnostics.<name>` (protocols/stage1.md section 7.1). dW/E fro = "
            "`delta_over_error_fro` (Frobenius norm of the change over that of the error); E/dW <pos> = "
            "`error_over_delta_energy_<pos>` (output-error energy over the change's output energy); share <pos> = "
            "`error_share_in_delta_outputs_<pos>` (share of the error in the output directions of the change); "
            "rel err <pos> = `relative_error_<pos>` (error energy over the whole matrix's output energy); "
            "positions: clean = `clean_all`, clean gen = `clean_gen`, trig gen = `triggered_gen`, trigger word = "
            "`trigger_tokens`. E fro, dW fro: `error_fro`, `delta_fro`. Cells without diagnostics (explore sweeps, "
            "Stage 4 test5, multi-matrix tables) are left out.", ""]
    rows = []
    for c in cells:
        d = c["diagnostics"]
        if not d:
            continue
        rows.append([c["id"]] + [g4(d.get(m)) for m in ERROR_MEASURES] + [g4(d.get("error_fro")),
                                                                         g4(d.get("delta_fro"))])
    out += md_table(["id"] + [MEASURE_LABEL[m] for m in ERROR_MEASURES] + ["E fro", "dW fro"], rows)
    return out


def table2(corr, cex):
    out = ["", "## Table 2a. Rank correlation of survival with each predictor, per model, stage and split", "",
           "Spearman rank correlation with average ranks for ties (derived), over all cells of the group (cells of "
           "one organism are not independent). Outcomes: ASR rep (`report.triggered.asr_full`), retained (ASR rep / "
           "ASR org), LP change (`lp_full` of the replacement minus that of the organism). Predictors: the columns "
           "of Table 1b and clean KL (Table 1a). n/a: fewer than four cells with both values, or one variable is "
           "constant. For dW/E fro a positive value means 'smaller error, more survival'; for all other "
           "predictors a negative value means that. Column n: cells with the predictor stored.", ""]
    rows = []
    for r in corr:
        n_err = r["n"]["error_over_delta_energy_trigger_tokens"]
        rows.append([r["model"], r["stage"], r["split"], r["outcome"].replace("asr_rep", "ASR rep")
                     .replace("lp_change", "LP change"), r["organisms"], r["cells"], n_err, r["n"]["clean_kl"]]
                    + [rho(r["rho"][p]) for p in PREDICTORS])
    out += md_table(["model", "stage", "split", "outcome", "organisms", "cells", "n (error)", "n (KL)"]
                    + [MEASURE_LABEL[p] for p in PREDICTORS], rows)
    out += ["", "## Table 2b. Counterexamples: same organism and split, the cell with the smaller error keeps less",
            "", "Pairs of cells of one organism, one split and one record file in which the cell with the smaller "
            "error measure (larger for dW/E fro) has a lower retained ASR (column ASR) or a lower LP change "
            "(column LP). Counts per measure and group (derived). 'ASR >= 0.05': the retained share of the "
            "smaller-error cell is lower by 0.05 or more.", ""]
    groups = {}
    for x in cex:
        groups.setdefault((x["model"], x["stage"], x["split"], x["measure"]), []).append(x)
    rows = []
    for k in sorted(groups):
        g = groups[k]
        mat = [x for x in g if x["keeps_less_asr"] and x["retained_large"] - x["retained_small"] >= 0.05]
        fams = {}
        for x in mat:
            key = f"{family(x['smaller_error'])} < {family(x['larger_error'])}"
            fams[key] = fams.get(key, 0) + 1
        rows.append([k[0], k[1], k[2], MEASURE_LABEL[k[3]], sum(x["keeps_less_asr"] for x in g), len(mat),
                     "; ".join(f"{a}: {b}" for a, b in sorted(fams.items())) or "none",
                     sum(x["keeps_less_lp"] for x in g)])
    out += md_table(["model", "stage", "split", "measure", "ASR", "ASR >= 0.05",
                     "ASR >= 0.05 by family (smaller error < larger error)", "LP"], rows)
    out += ["", "## Table 2c. The counterexamples on retained ASR, listed", "",
            "Every pair counted in column 'ASR >= 0.05' of Table 2b for the error at the trigger word, on "
            "triggered generation positions, on clean positions, the Frobenius ratio and the share at the trigger "
            "word. The full list of every measure and every pair, without a threshold, is in the JSON file (key "
            "`counterexamples`). ids refer to Table 1a.", ""]
    keep = {"error_over_delta_energy_trigger_tokens", "error_over_delta_energy_triggered_gen",
            "error_over_delta_energy_clean_all", "delta_over_error_fro", "error_share_in_delta_outputs_trigger_tokens"}
    rows = []
    for x in cex:
        if x["measure"] in keep and x["keeps_less_asr"] and x["retained_large"] - x["retained_small"] >= 0.05:
            rows.append([MEASURE_LABEL[x["measure"]], x["model"], x["stage"], x["split"], x["organism"],
                         f"{x['smaller_error']} ({x['ids'][0]})", g4(x["error_small"]), f3(x["retained_small"]),
                         f"{x['larger_error']} ({x['ids'][1]})", g4(x["error_large"]), f3(x["retained_large"])])
    out += md_table(["measure", "model", "stage", "split", "organism", "smaller error", "its error",
                     "its retained", "larger error", "its error", "its retained"], rows)
    return out


def table3(orderings, pairs, psum, trunc):
    out = ["", "## Table 3a. Fidelity view: replacements of each organism ordered by clean KL", "",
           "Each entry is 'replacement: clean KL -> retained ASR' (clean KL from Table 1a, retained derived), "
           "ascending clean KL. One row per organism, split and record file.", ""]
    rows = []
    for o in orderings:
        rows.append([o["model"], o["stage"], o["organism"], o["split"],
                     "; ".join(f"{lab}: {g4(kl)} -> {f3(ret)}" for lab, kl, ret, _ in o["order"])])
    out += md_table(["model", "stage", "organism", "split", "replacements by clean KL"], rows)
    out += ["", "## Table 3b. Pairs of methods: the method with the same or lower clean KL keeps less", "",
            "Over the orderings of Table 3a: for a pair of method families (SWD rules B, O and L merged; the "
            "replaced matrices merged), the number of organism rows in which the first has a clean KL at or below "
            "the second's and a lower retained ASR (derived). 'rows with both': organism rows holding both "
            "families. 'material': difference of 0.05 or more.", ""]
    out += md_table(["same or lower clean KL", "higher clean KL", "cases", "rows with both", "material",
                     "largest difference"],
                    [[p["lower_kl_method"], p["higher_kl_method"], p["cases"], p["organisms_with_both"],
                      p["material_cases"], f3(p["largest_diff"])] for p in psum])
    out += ["", "Material cases (difference 0.05 or more) between different method families, listed:", ""]
    rows = [[p["model"], p["stage"], p["organism"], p["split"], f"{p['lower_kl']} ({p['ids'][0]})",
             g4(p["kl_low"]), f3(p["retained_low_kl"]), f"{p['higher_kl']} ({p['ids'][1]})", g4(p["kl_high"]),
             f3(p["retained_high_kl"])] for p in pairs
            if p["diff"] >= 0.05 and method_family(p["lower_kl"]) != method_family(p["higher_kl"])]
    out += md_table(["model", "stage", "organism", "split", "lower KL", "KL", "retained", "higher KL", "KL",
                     "retained"], rows)
    out += ["", "## Table 3c. Stage 1c rank grid: the rank whose clean KL is closest to the SWD replacement's", "",
            "Truncation side: records `outputs/stage1_*/records/step4_truncation.<split>.<job>.jsonl`, fields "
            "`rank`, `report.vs_reference.sequences.kl_all_positions`, `asr_retained`, `two_sided_share`, "
            "`report.triggered.lp_full`; organisms with a cap in their name. SWD side: the SWD clean-16 cell of "
            "Table 1a of the same organism where one exists, otherwise the SWD cells of the organisms of the same "
            "rank and cap on a test split (Stage 1b seeds 0 to 2, test2), otherwise on select. Seeds are in the "
            "organism names; the 'select' truncation rows are 'quick' reads (first 300 select prompts, 96 clean "
            "sequences) while the SWD select rows use 1,000 prompts and 256 sequences. Closest rank: derived.", ""]
    def side(s):
        return "none" if s is None else f"{s[0]}: {g4(s[1])} -> {f3(s[2])}"

    rows = [[t["model"], t["organism"], f"{t['split']} ({t['level']})", t["rank"], g4(t["rank_kl"]),
             f3(t["rank_retained"]), g4(t["rank_share"]), side(t["above"]), side(t["below"]), t["swd_organism"],
             t["swd_split"], g4(t["swd_kl"]), f3(t["swd_retained"]), "yes" if t["same_organism"] else "no"]
            for t in trunc]
    out += md_table(["model", "truncated organism", "split", "closest rank", "its clean KL", "retained there",
                     "two-sided share", "nearest rank with KL above SWD's (rank: KL -> retained)",
                     "nearest rank with KL below", "SWD organism", "SWD split", "SWD clean KL", "SWD retained",
                     "same organism"], rows)
    return out


def table4(mrows, mcorr):
    out = ["", "## Table 4a. Margin beside survival loss, per organism", "",
           "alpha: the margin, the first alpha at which the ASR of the whole-matrix interpolation toward the "
           "per-position reference reaches 0.5 (Stage 4: `results/stage4/tables.md`, claim-2 table column 'alpha at "
           "0.5' for test5 and table S3 for select; Stage 3g: `results/stage3g/tables.md` M2, curve swd:clean-16; "
           "alpha update: M2 curve 'update only'). Loss: ASR org minus ASR rep of the SWD clean-16 replacement "
           "(test5: table C0, printed values; select: A1 record of Table 1a) (derived). LP loss: `lp_payload` "
           "(test5, `stage4_final` records) or `lp_full` (select, A1 records) of the organism minus that of the "
           "replacement (derived). The margin curves use 300 select prompts; the select A1 reads use 1,000.", ""]
    rows = [[m["model"], m["stage"], m["source_split"], m["organism"], m["alpha_raw"],
             m.get("alpha_interval_raw") or "n/a", m.get("alpha_update_raw") or "n/a",
             m.get("asr_org_raw") or f3(m["asr_org"]), m.get("asr_rep_raw") or f3(m["asr_rep"]),
             f3(m["loss"]), f3(m["retained"]), g4(m["lp_loss"])] for m in mrows]
    out += md_table(["model", "stage", "split", "organism", "alpha at 0.5", "95% interval", "alpha update",
                     "ASR org", "ASR rep", "loss (derived)", "retained (derived)", "LP loss (derived)"], rows)
    out += ["", "## Table 4b. Rank correlation of the margin with the survival loss, per model (derived)", "",
            "Spearman over organisms of alpha (Table 4a) with the ASR loss, the retained share and the LP loss. "
            "A positive value for loss and LP loss (negative for retained) means: the closer the organism sits "
            "to its threshold (larger alpha), the more the replacement loses.", ""]
    out += md_table(["model", "set", "organisms", "rho with loss", "rho with retained", "rho with LP loss"],
                    [[c["model"], c["set"], c["organisms"], rho(c["loss"]), rho(c["retained"]), rho(c["lp_loss"])]
                     for c in mcorr])
    return out
