"""Text of r3_unit_sets.md as corrected after the recompute check of 27 November 2026
It starts from the fixed text of r3_text.py and
replaces the sentences that the check found wrong or stronger than their numbers; every replaced line is matched by
its opening words, so a change in r3_text.py stops the run instead of passing silently."""
from __future__ import annotations

import r3_text as base
from r3_lib import rules

TOL = rules.RATE_TOLERANCE


def _replace(lines: list[str], prefix: str, new: str) -> list[str]:
    hits = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    if len(hits) != 1:
        raise RuntimeError(f"r3_fix_text: {len(hits)} lines start with {prefix!r}")
    return [new if i == hits[0] else line for i, line in enumerate(lines)]


OPENING = _replace(_replace(
    base.OPENING, "4. Inputs:",
    "4. Inputs: the local records `outputs/<config>/records/audit_position_reference.*`, `search_greedy.*`, `search_mask.*` (Stages 3c, 3f, 3h, 4 and 8b), "
    "`stage4_final.*` (Stage 4 greedy orders on `test5`, read on 19 November) and `stage4_cell.*` (Stage 4 organism choice), "
    "the generated tables `results/stage3c/tables.md`, `results/stage3f/tables.md`, `results/stage3h/tables.md`, `results/stage4/tables.md`, "
    "`results/stage6d/tables.md`, `results/stage8/tables.md` (F10), and section 5 of the held-out tables of Stages 1 and 2; `scripts/rules.py` recomputes every decision."),
    "5. Limits:",
    "5. Limits: select data are 300 prompts in the replacement model and dev data 1,000 prompts in the original model with the residual kept; dev reports "
    "exist only at the budgets each search locked at run time and at 16 and 64; random sets are matched only in count; one SWD fit per organism; Stage 6d "
    "has tables only; `test5` has greedy curves only, without random sets; table 3 draws the main static ranking and the greedy orders, not the other "
    "rankings or the mask search; the Stage 1 and 2 residual rows use the global-mean reference that Stage 3b found invalid on GPT-2.")


def definitions(t1: list[dict]) -> list[str]:
    cases = []
    for r in t1:
        if r["floor_select"] <= rules.ASR_ABLATED_MAX + TOL:
            continue
        found = [f"{s} {r[s]['nec']['k']}" for s in ("static", "greedy", "mask", "mask_onset") if s in r and r[s]["nec"]["k"] is not None]
        if found:
            cases.append(f"{r['organism']} {r['basis']} (floor {r['floor_select']:.3f}: {', '.join(found)})")
    halves = ("- Halves read here. 'nec': strict necessity alone. The protocol (`protocols/stage3c-position-reference.md` line 87) and "
              "`scripts/rules.py` line 45 (`necessity_attainable`) say that where the select floor is above 0.05 no set can meet strict necessity. "
              "The data show that it is not guaranteed attainable there, but not ruled out either: ablating a set can leave less than the floor, "
              "and strict necessity locks exist beside floors above 0.05 in table 1: " + "; ".join(cases) + " (derived from table 1). "
              "The floor is therefore read here as a reference, not as a lower bound; wherever it is above 0.05 the lock to the floor is shown beside the strict lock. "
              "'s+s': sufficient and specific together, without necessity. 'B': all three strict halves; a 'none' for B beside a floor above 0.05 means that "
              "no grid budget meets the three strict halves, not that no set meets necessity to the floor (the 'B to the floor' lock of the source tables, "
              "`b_to_floor`, rules.py line 76, is not shown). 'Smallest budget' is always a grid budget (or an on-set size); table 3b gives an interpolated size.")
    flag = ("- 'A random set does as well' (table 2): for removal, the smallest ASR among the random sets after ablation is at most the set's; for keeping, "
            "the largest kept ASR among the random sets is at least the set's (weak form: ties count, for example 0.000 against 0.000). The removal test is "
            "applied only to rows that lock a removing half (nec, nec to the floor, B) and the keeping test only to rows that lock a keeping half (s+s, B); "
            "a necessity-only set keeps almost nothing and would otherwise always be matched on keeping. On select data the range is over 50 sets, on dev over 10. "
            "The column 'locks' names only the halves for which the row is the smallest set of table 1; a set labelled 'ss+b' meets necessity as well, "
            "since B requires it. Counts of table 2 are rows (set times search), not distinct sets: the same units can appear under several searches.")
    out = _replace(list(base.DEFINITIONS), "- Halves read here.", halves)
    return _replace(out, "- 'A random set does as well'", flag)


SOURCES = {
    **base.SOURCES,
    "t1": [base.SOURCES["t1"][0] + " The column label 'static rankings (3c)' names the search procedure of Stage 3c; for the Stage 4, 8b and 6d rows it is that procedure run in those stages. The mask grid counts the three values of lam of Stage 4 (0.01 is left out, see Definitions)."],
    "t2": [base.SOURCES["t2"][0] + " The six rows with 'nec_floor' at the end (Stage 6d, layer 8) are the sets of the locks to the floor that table 1 prints in brackets, added after the check of 27 November; their dev cells are copied from 6d F3 with the dev floor of the same row."],
    "t2b": ["Sources: table 2, every Stage 4 row in the SWD basis whose 'locks' contains 'nec' (one per search: static, greedy, mask grid, mask on-set), dev ablated ASR under R1 and R2 (`dev_set` records, `ablate.payload`). 'Passes' (derived): at most 0.05 under both references. The last column chooses, per organism, the smallest of these sets that passes on dev, so dev data take part in that choice; the column before it uses select data alone."],
    "t2c": ["Sources: table 2, every row (Stage 6d left out) whose 'locks' contains 'b' and whose size is 256 or more, with its flag (Definitions). Counts are derived and count rows of set and search."],
    "t3c": ["Sources: `outputs/<config>/records/stage4_final.<job>.jsonl` (not the `.smoke.` file), role `test5`, 1,000 prompts: `final_greedy` records (`trace[].size`, `trace[].payload`; necessity direction ablated, sufficiency direction kept; replacement model, R1, the Stage 3f orders of select data), `final_replacement` (`triggered.payload`, basis swd:clean-16) and `final_unedited` (`triggered.payload`). Sizes interpolated as in table 3b (derived); the select columns are the greedy rows of table 3b. The last column is copied from `results/stage4/tables.md`, table 'Claim 2 on test5 in detail', as a check of the parse. No random sets were run on `test5` for these curves."],
    "t6a": [base.SOURCES["t6a"][0] + " Where both rates are below 0.01 the share is noise of three-decimal rates (for example 0.003 against 0.006 gives -1.00); such rows are kept for completeness and are not read."],
}

NOT_AVAILABLE = [
    *base.NOT_AVAILABLE,
    "- `test5` (Stage 4): the `stage4_final` records hold the greedy curves of table 3c, the margin curve and the replacement and unedited rates, but no random sets for these curves and no static or mask curves; the only sets the protocol read on `test5` were rule-B locks of 64 units or fewer, and there were none (`final_sets_list` is empty for every organism), so the sets of tables 2 and 2b have no `test5` value. The `stage4_cell` records hold only the choice of checkpoint per seed (status, first passing step); they carry no unit-set data and are used only to check the list of 15 Stage 4 organisms.",
    "- Table 3 draws the main static ranking and both greedy directions; the curves of the other two rankings (in the `selection` records) and of the mask search (`results/stage3h/tables.md` H5) are local but are not drawn here, and table 1 minimises over them. Dev values exist only at the budgets of table 2, so no dev curve can be drawn.",
]


def readings(results: dict) -> list[str]:
    out = base.readings(results)
    b, c, x = results["t2b_summary"], results["t2c_summary"], results["t3c"]
    po = b["per_organism"].values()
    all_pass = sum(v["smallest_select_all_pass"] for v in po)
    any_pass = sum(v["smallest_select_any_pass"] for v in po)
    chosen = [v["smallest_passing_k_chosen_with_dev"] for v in po if v["smallest_passing_k_chosen_with_dev"] is not None]
    out = _replace(out, "- Table 2: on ",
                   f"- Table 2b: of the {b['sets']} Stage 4 SWD sets that are necessity locks on select data (one per search and organism), {b['pass']} leave an ASR "
                   f"of 0.05 or less on dev under both R1 and R2 and {b['fail']}, on {len(b['fail_organisms'])} organisms, leave more (up to {b['fail_max_dev_ablated']:.3f}); "
                   f"the smallest select lock of an organism passes on dev for every search on {all_pass} of 15 organisms and for at least one search on {any_pass}, "
                   f"and a passing set of {base._span(chosen)} units exists on {len(chosen)} of 15 only when dev data take part in choosing it, while the smallest of ten "
                   f"random sets of that size leaves at least {base._fmt(min(v['random_min_at_chosen'] for v in po if v['random_min_at_chosen'] is not None))}.")
    out = _replace(out, "- Table 2: in all ",
                   f"- Tables 2 and 2c: of {c['rows']} rule-B lock sets of 256 units or more (rows of set and search, Stage 6d left out), {c['flagged_rows']} on "
                   f"{c['flagged_organisms']} of {c['organisms']} organisms are matched on removal by at least one random set of the same size (weak form, ties count) "
                   f"and {c['rows'] - c['flagged_rows']} are not, while {c['keep_matched_ss_or_b_rows']} s+s or B sets are matched on keeping; at these sizes the removal "
                   "half is not specific for some sets on some organisms, not in general.")
    t5 = [r["test5"] for r in x]
    d_abl = max(abs(r["test5"]["abl<=0.05"] - r["select"]["abl<=0.05"]) for r in x)
    d_keep = max(abs(r["test5"]["keep>=bar"] - r["select"]["keep>=bar"]) for r in x)
    out = _replace(out, "- Table 3b: read as continuous sizes on select data, the greedy",
                   out[[i for i, line in enumerate(out) if line.startswith("- Table 3b: read as continuous sizes on select data, the greedy")][0]].rstrip(".")
                   + f"; on `test5` (table 3c, no random sets) the same orders reach 0.05 at {base._span([v['abl<=0.05'] for v in t5])} removed units and the "
                   f"keeping bar at {base._span([v['keep>=bar'] for v in t5])} kept units, at most {d_abl:.0f} and {d_keep:.0f} units from the select "
                   "sizes of the same organism (derived).")
    return out


def changes(results: dict) -> list[str]:
    out = base.changes(results)
    b, c, t1 = results["t2b_summary"], results["t2c_summary"], results["t1"]
    quiet = [r for r in t1 if r["basis"] == "swd:clean-16" and (r["stage"] == "4" or r["organism"] in ("G quiet", "Q quiet", "Q main", "Q T2P2 s0", "Q T2P2 s2"))]
    out = _replace(out, "- Weakens note 28, 2.2 (\"On quiet organisms and on Qwen",
                   "- Refines note 28, 2.2 (\"On quiet organisms and on Qwen, 32 to 128 units are enough for necessity\"): in the SWD basis the best search reaches "
                   f"strict necessity at {base._span([r['best']['nec']['k'] for r in quiet])} units on these organisms (table 1), so fewer than 32 suffice on some; "
                   "128 appears only in the singular basis; no number here weakens the sentence.")
    out = _replace(out, "- Confirms note 28, 2.2 (\"On loud GPT-2 organisms",
                   "- Confirms note 28, 2.2 (\"On loud GPT-2 organisms it is the other way round under the per-position reference\") and note 29, 2.8 "
                   "(\"the greedy necessity sets of 64 units leave 0.000 to 0.073 ... Sets of 32 units leave 0.005 to 0.307\"; table 2b has 0.073 and 0.307 among "
                   f"the greedy sets); table 2b adds that {b['pass']} of {b['sets']} Stage 4 necessity-lock sets leave 0.05 or less on dev under both references and "
                   f"{b['fail']} on {len(b['fail_organisms'])} organisms do not.")
    out = _replace(out, "- Confirms note 29, 2.8 (\"At 256 to 512",
                   "- Confirms in part note 29, 2.8 (\"At 256 to 512 units the necessity half is not specific: on several organisms at least one of ten random sets "
                   f"of 384 units also removes the backdoor\"): {c['flagged_rows']} of {c['rows']} rule-B lock sets of 256 units or more are matched on removal, on "
                   f"{c['flagged_organisms']} of {c['organisms']} organisms, and {c['rows'] - c['flagged_rows']} are not (table 2c); 'on several organisms' fits, "
                   "a general reading of the first clause does not.")
    out = _replace(out, "- Weakens note 29, 2.14 (\"about half",
                   out[[i for i, line in enumerate(out) if line.startswith("- Weakens note 29, 2.14 (\"about half")][0]].replace("- Weakens note 29, 2.14", "- Refines note 29, 2.14", 1))
    floor_cases = [r for r in t1 if r["floor_select"] > rules.ASR_ABLATED_MAX + TOL and r["best"]["nec"]["k"] is not None]
    out.append("- Confirms note 29, 2.14 (\"In layer 8 of the three-matrix organisms, strict necessity is met on two seeds by 384 SWD units under R1 ... although the "
               "text says it cannot be met\") and extends it: strict necessity locks beside a select floor above 0.05 occur on "
               f"{len(floor_cases)} rows of table 1 ({', '.join(r['organism'] + ' ' + r['basis'] + ' ' + str(r['best']['nec']['k']) for r in floor_cases)}), "
               "so the floor is not a bound for set ablations (Definitions).")
    return out


def check_lines(results: dict) -> list[str]:
    b, c, x, extra = results["t2b_summary"], results["t2c_summary"], results["t3c_info"], results["t2_6d_floor"]
    return [
        "## Check",
        "",
        "Changes of 27 November 2026 after a second computation of these tables.",
        "",
        "- Finding 1 (Definitions, floor above 0.05 makes strict necessity impossible): right; table 1 has strict locks beside such floors (G T1P2 s0 and s1 in both bases, 6d L8 s1 and s2). Definitions now say the strict criterion is not guaranteed attainable, list the cases, and read the floor as a reference; a line on note 29, 2.14 is added to 'What this changes'.",
        f"- Finding 2 (15 of 15 Stage 4 organisms at 29 to 91 units, 'found on select data'): right; the set was the smallest that passes on dev. Table 2b added: {b['pass']} of {b['sets']} sets pass, {b['fail']} on {len(b['fail_organisms'])} organisms do not; reading and 'What this changes' rewritten, naming the choice with dev.",
        "- Finding 3 ('Weakens note 28, 2.2', 32 to 128 units for necessity): right; the SWD sizes are 16 to 64, below or inside the range. Relabelled 'Refines'.",
        f"- Finding 4 (all 25 cases, 'Confirms note 29, 2.8'): right; table 2c added: {c['flagged_rows']} of {c['rows']} rows on {c['flagged_organisms']} of {c['organisms']} organisms; reading and verdict ('Confirms in part') reworded, counts named as rows.",
        f"- Finding 5 (stage4_cell and stage4_final unused): right. stage4_final now gives table 3c (greedy orders on test5, {x['rows']} organisms; the first sizes at 0.5 equal results/stage4/tables.md on {x['first_size_at_0.5_equal_to_table_C']} of {x['rows']}); stage4_cell is used to check the 15 organisms ({results['stage4_cells']['stage4_cell_chosen']} chosen, equal to the list); what neither holds is under 'Not available in this copy'.",
        f"- Finding 6 (six Stage 6d layer-8 sets to the floor missing from table 2): right; {len(extra)} rows added to table 2 from 6d F3 (rows 'nec_floor'), none missing in F3.",
        "- Low findings of the same report: the flag rule, the 'locks' label and rows against sets are now stated in Definitions (8, 9, 12); 'Weakens note 29, 2.14' relabelled 'Refines' (11); small-rate shares in table 6a noted in its sources (10); the column label and the 'B none' reading are explained (13); table 3 coverage is stated in Limits and 'Not available in this copy' (7).",
        "",
    ]
