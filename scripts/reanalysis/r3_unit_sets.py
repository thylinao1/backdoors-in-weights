"""Re-analysis R3 of note 29: sizes of unit sets for each half of rule B, with random bands. No inference, no GPU.

Run from the repository root:  python3 scripts/reanalysis/r3_unit_sets.py
Writes results/reanalysis/r3_unit_sets.md and results/reanalysis/r3_unit_sets.json. Deterministic: inputs are read in a
fixed order and nothing is sampled. Standard library only (numpy is not needed for
this arithmetic).

Revised on 27 November 2026: the corrected text is in r3_fix_text.py and the added tables (2b, 2c, 3c and the Stage 6d rows to the floor) in r3_fix_tables.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # write nothing outside results/reanalysis
sys.path.insert(0, str(Path(__file__).resolve().parent))

from r3_collect import collect, collect_6d, cross_check  # noqa: E402
from r3_tables import table1, table2, table3, table4, table5, table6a, table6b  # noqa: E402
from r3_fix_tables import check_stage4_cells, rows_6d_floor, table2b, table2c, table3c  # noqa: E402
from r3_fix_text import NOT_AVAILABLE, OPENING, SOURCES, changes, check_lines, definitions, readings  # noqa: E402

OUT_MD = Path("results/reanalysis/r3_unit_sets.md")
OUT_JSON = Path("results/reanalysis/r3_unit_sets.json")


def main() -> None:
    if not Path("scripts/rules.py").is_file():
        raise SystemExit("run from the repository root: scripts/rules.py not found")
    data = collect()
    t6d = collect_6d()
    checks = cross_check(data)
    t1_md, t1 = table1(data, t6d)
    t2_md, t2, t2_info = table2(data, t6d)
    t3_curves, t3_cross, t3 = table3(data)
    t4_md, t4_counts_md, t4, t4_counts = table4(t1)
    t5_md, t5_summary_md, t5 = table5(data, t1)
    t6a_md, t6a, t6a_info = table6a()
    t6b_md, t6b = table6b(data, t2)
    floor_lines, floor_rows, floor_missing = rows_6d_floor(t6d)  # after table 6b, which reads only the record rows
    t2_md, t2 = [*t2_md, *floor_lines], [*t2, *floor_rows]
    t2_info = {**t2_info, "missing_dev_reports": [*t2_info["missing_dev_reports"], *floor_missing]}
    t2b_md, t2b_summary = table2b(t2)
    t2c_md, t2c_summary = table2c(t2)
    t3c_md, t3c, t3c_info = table3c(t3)
    stage4_cells = check_stage4_cells()
    record_checks = {f"{label} {basis}": d.checks for (label, basis), d in data.items()}
    results = {"t1": t1, "t2": t2, "t3": t3, "t4": t4, "t4_counts": t4_counts, "t5": t5, "t6a": t6a, "t6b": t6b,
               "t2b_summary": t2b_summary, "t2c_summary": t2c_summary, "t3c": t3c, "t3c_info": t3c_info, "t2_6d_floor": floor_rows,
               "stage4_cells": stage4_cells}
    lines = [*OPENING, "", *definitions(t1), ""]
    sections = [("## Table 1. Smallest budget for each half on select data, per search", "t1", t1_md),
                ("## Table 2. The sets behind the locks of table 1, on select and dev data, beside random sets of the same size", "t2", t2_md),
                ("## Table 2b. Stage 4 necessity-lock sets from select to dev (derived from table 2)", "t2b", t2b_md),
                ("## Table 2c. Rule-B lock sets of 256 units or more matched on removal by a random set (derived from table 2)", "t2c", t2c_md),
                ("## Table 3a. Curves on select data (replacement model, R1)", "t3a", t3_curves),
                ("## Table 3b. The curves read as continuous sizes (derived)", "t3b", t3_cross),
                ("## Table 3c. The Stage 3f greedy orders on test5 read as continuous sizes (Stage 4, SWD)", "t3c", t3c_md),
                ("## Table 4a. Singular basis against SWD, per organism and half", "t4a", t4_md),
                ("## Table 4b. Counts of table 4a (derived)", "t4b", t4_counts_md),
                ("## Table 5a. The known-support control: locks of every ranking, direction and mask", "t5a", t5_md),
                ("## Table 5b. The control beside the organisms (best grid search per row of table 1)", "t5b", t5_summary_md),
                ("## Table 6a. Share of the SWD keep-only result carried by the residual of the fit (held-out tables of Stages 1 and 2)", "t6a", t6a_md),
                ("## Table 6b. Replacement model (select) against original model with the residual (dev), same sets", "t6b", t6b_md)]
    for title, key, body in sections:
        lines += [title, "", *SOURCES[key], "", *body, ""]
    lines += ["## Checks", "",
              *[f"- Recomputed locks against {c}." for c in checks],
              f"- Dev reports missing at a lock budget of table 2 (the searches reported dev data only at their run-time locks and at 16 and 64): "
              f"{len(t2_info['missing_dev_reports'])} (the six Stage 6d rows to the floor added from F3 have both references)" + (": " + "; ".join(t2_info["missing_dev_reports"]) if t2_info["missing_dev_reports"] else "") + ".",
              f"- Singular-basis keep rows of the Stage 1 and 2 tables with the residual and without it: {t6a_info['singular_pairs_equal']} of "
              f"{t6a_info['singular_pairs']} equal (the singular replacement is exact, so they must be). Keep rows reported on one model only, left out of table 6a: {len(t6a_info['unpaired_keep_rows'])}; SWD pairs with 0.000 on both models, left out: {t6a_info['swd_pairs_both_zero_left_out']}.",
              "- Random sets: the largest kept ASR stored in every greedy and mask row differs from the maximum of the Stage 3c list of the same "
              f"budget by at most {max(c.get('select_random_kept_max_difference_vs_stage3c_lists', 0.0) for c in record_checks.values()):.4f}; "
              "dev random sets written by more than one search differ by at most "
              f"{max(c.get('dev_random_max_difference_between_files', 0.0) for c in record_checks.values()):.4f}.", ""]
    lines += ["## Readings", "", *readings(results), ""]
    lines += ["## What this changes in notes 28 and 29", "", *changes(results), ""]
    lines += ["## Not available in this copy", "", *NOT_AVAILABLE, ""]
    lines += [*check_lines(results), "END-OF-TABLES"]
    text = "\n".join(lines) + "\n"
    if "–" in text or "—" in text:
        raise SystemExit("an en or em dash reached the output")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(text)
    OUT_JSON.write_text(json.dumps({"generated_by": "scripts/reanalysis/r3_unit_sets.py", "date": "2026-11-27", "checks": checks,
                                    "record_checks": record_checks, "missing_dev_reports": t2_info["missing_dev_reports"],
                                    "singular_residual_check": t6a_info, **results}, indent=1, sort_keys=True, default=str) + "\n")
    print(f"wrote {OUT_MD} and {OUT_JSON}")


if __name__ == "__main__":
    main()
