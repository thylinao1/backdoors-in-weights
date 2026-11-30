"""Tables added to r3_unit_sets.py after the recompute check of 27 November 2026
No inference, no GPU; standard library only.

- rows_6d_floor: the Stage 6d layer-8 'to the floor' necessity sets of table 1, from results/stage6d/tables.md F3.
- table2b: transfer of the Stage 4 SWD necessity-lock sets from select to dev.
- table2c: rule-B lock sets of 256 units or more, matched or not by a random set, counted by rows and organisms.
- table3c: the Stage 3f greedy orders on test5 from the stage4_final records, read as continuous sizes.
- check_stage4_cells: the 15 Stage 4 organisms against the stage4_cell records.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from r3_collect import ORGS, Table6d, locks_6d
from r3_lib import InputError, crossing, load_jsonl, parse_rate, rate, rules, short_name, table_with
from r3_tables import SIX_D_CASES, _flags, md_table

TOL = rules.RATE_TOLERANCE
STAGE4_TABLES = Path("results/stage4/tables.md")


# ---------------------------------------------------------------- 6d sets to the floor

def rows_6d_floor(t6d: Table6d) -> tuple[list[str], list[dict], list[str]]:
    """Necessity-to-the-floor sets of Stage 6d that table 2 left out: the lock to the floor where it differs from the
    strict lock (only where the floor is above 0.05, as table 1 prints '(to floor X)')."""
    lines, out, missing = [], [], []
    for config, organism, label in SIX_D_CASES:
        for basis in ("swd:clean-16", "singular"):
            locks = locks_6d(t6d, config, organism, basis)
            floor = parse_rate(t6d.f1[(config, organism, basis, "payload/position")]["floor"], t6d.source_f1)
            k, ranking = locks["nec_floor"]
            if floor <= rules.ASR_ABLATED_MAX + TOL or k is None or k == locks["nec"][0]:
                continue
            cells = [label, basis, f"static rankings (6d) {ranking}", str(k), "nec_floor", "see 6d F2", "see 6d F2", "see 6d F2"]
            flags, record = [], {}
            for ref, ref_name, short in (("position_clean_mean", "position clean mean", "R1"), ("resample_tail", "resample tail", "R2")):
                row = t6d.f3.get((config, organism, basis, ranking, k, ref_name))
                if row is None:
                    missing.append(f"{label} {basis} {ranking} k={k} {short} (6d F3)")
                    cells += ["not reported"] * (4 if short == "R1" else 3)
                    continue
                abl = parse_rate(row["ablate the set: ASR"], t6d.source_f3)
                r_abl = parse_rate(row["random sets ablated: smallest ASR"], t6d.source_f3)
                flags += _flags(short, {"abl": abl, "keep": 0.0, "r_abl": (r_abl, 1.0), "r_keep": None}, ["nec_floor"])
                record[short] = dict(row)
                cells += [f"{row['ablate the set: ASR']} [smallest {row['random sets ablated: smallest ASR']}] (dev floor {row['floor']})",
                          f"{row['keep only the set: ASR']} [largest {row['random sets kept: largest ASR']}]",
                          f"{row['keep only: false-firing rate']} (r max {row['random sets kept: largest false-firing rate']})"]
                if short == "R1":
                    cells.append(row["ablate the set: clean drift (KL)"])
            cells.append("; ".join(flags) if flags else "no")
            lines.append("| " + " | ".join(cells) + " |")
            out.append({"organism": label, "basis": basis, "search": "static (6d table)", "member": ranking, "k": k, "halves": ["nec_floor"],
                        "floor_select": floor, "dev_rows_raw": record, "random_as_good": flags, "added_after_check": True})
    return lines, out, missing


# ---------------------------------------------------------------- select to dev transfer, Stage 4

def _passes(r: dict) -> bool:
    d1, d2 = r["dev"]["R1"], r["dev"]["R2"]
    return d1["abl"] <= rules.ASR_ABLATED_MAX + TOL and d2["abl"] <= rules.ASR_ABLATED_MAX + TOL


def table2b(t2: list[dict]) -> tuple[list[str], dict]:
    sets = [r for r in t2 if r["organism"].startswith("S4") and r["basis"] == "swd:clean-16" and "nec" in r["halves"]]
    if any(r["dev"]["R1"] is None or r["dev"]["R2"] is None for r in sets):
        raise InputError("table 2b: a Stage 4 necessity-lock set has no dev report")
    rows, per_org = [], {}
    for org in [o.label for o in ORGS if o.stage == "4"]:
        mine = sorted((r for r in sets if r["organism"] == org), key=lambda r: (r["k"], r["search"], r["member"]))
        if not mine:
            raise InputError(f"table 2b: no necessity-lock set for {org}")
        k_min = mine[0]["k"]
        smallest = [r for r in mine if r["k"] == k_min]
        passing = [r for r in mine if _passes(r)]
        chosen = min(passing, key=lambda r: r["k"]) if passing else None
        cell = "; ".join(f"{r['search']} {r['member']} {r['k']}: {rate(r['dev']['R1']['abl'])} / {rate(r['dev']['R2']['abl'])}"
                         + ("" if _passes(r) else " (above 0.05)") for r in mine)
        small_cell = "; ".join(f"{r['search']} {r['member']}: {rate(r['dev']['R1']['abl'])} / {rate(r['dev']['R2']['abl'])}" for r in smallest)
        rows.append([org, cell, f"{len(passing)} of {len(mine)}", str(k_min), small_cell,
                     "all" if all(_passes(r) for r in smallest) else ("some" if any(_passes(r) for r in smallest) else "none"),
                     "none" if chosen is None else f"{chosen['k']} ({chosen['search']} {chosen['member']})"])
        per_org[org] = {"sets": [{"search": r["search"], "member": r["member"], "k": r["k"], "select_ablated": r["select"]["abl"],
                                  "dev_R1_ablated": r["dev"]["R1"]["abl"], "dev_R2_ablated": r["dev"]["R2"]["abl"], "passes_dev": _passes(r)}
                                 for r in mine],
                        "smallest_select_k": k_min, "smallest_select_all_pass": all(_passes(r) for r in smallest),
                        "smallest_select_any_pass": any(_passes(r) for r in smallest),
                        "smallest_passing_k_chosen_with_dev": None if chosen is None else chosen["k"],
                        "random_min_at_chosen": None if chosen is None else min(chosen["dev"]["R1"]["r_abl"][0], chosen["dev"]["R2"]["r_abl"][0])}
    fails = [r for r in sets if not _passes(r)]
    summary = {"sets": len(sets), "pass": len(sets) - len(fails), "fail": len(fails),
               "fail_organisms": sorted({r["organism"] for r in fails}),
               "fail_max_dev_ablated": max((max(r["dev"]["R1"]["abl"], r["dev"]["R2"]["abl"]) for r in fails), default=None),
               "per_organism": per_org}
    header = ["organism (Stage 4, SWD)", "every necessity-lock set of table 2: search member k: dev ablated ASR R1 / R2",
              "sets with dev ablated ASR <= 0.05 under R1 and R2 (derived)", "smallest necessity lock on select (k)",
              "sets at that k: dev ablated R1 / R2", "do they leave <= 0.05 on dev (derived)",
              "smallest set that leaves <= 0.05 on dev (chosen with dev; derived)"]
    return md_table(header, rows), summary


# ---------------------------------------------------------------- large rule-B sets

def table2c(t2: list[dict]) -> tuple[list[str], dict]:
    big = [r for r in t2 if "b" in r["halves"] and r["k"] >= 256 and "dev_rows_raw" not in r]
    flagged = [r for r in big if r["random_as_good"]]
    keep_flagged = [r for r in t2 if any("keeps as well" in f for f in r["random_as_good"]) and any(h in ("ss", "b") for h in r["halves"])]
    orgs = sorted({r["organism"] for r in big}, key=lambda o: [x.label for x in ORGS].index(o))
    n_all, n_flag = Counter(r["organism"] for r in big), Counter(r["organism"] for r in flagged)
    rows = [[o, str(n_all[o]), str(n_flag[o]), "; ".join(f"{r['search']} {r['member']} {r['k']}: {', '.join(r['random_as_good'])}"
                                                       for r in flagged if r["organism"] == o) or "none"] for o in orgs]
    rows.append(["all (rows of set and search)", str(len(big)), str(len(flagged)),
                 f"{len(n_flag)} of {len(orgs)} organisms have at least one matched set"])
    summary = {"rows": len(big), "flagged_rows": len(flagged), "organisms": len(orgs), "flagged_organisms": len(n_flag),
               "flagged_by_organism": dict(n_flag), "keep_matched_ss_or_b_rows": len(keep_flagged),
               "k_range_flagged": [min(r["k"] for r in flagged), max(r["k"] for r in flagged)] if flagged else None}
    header = ["organism", "rule-B lock sets of 256 units or more (rows of table 2; derived)",
              "of these, matched on removal by a random set of the same size (derived)", "which, and where (select, R1, R2)"]
    return md_table(header, rows), summary


# ---------------------------------------------------------------- stage4_cell and stage4_final

def _stage4_configs() -> list[str]:
    return sorted({o.config for o in ORGS if o.stage == "4"})


def check_stage4_cells() -> dict:
    chosen = set()
    for config in _stage4_configs():
        files = sorted(p for p in (Path("outputs") / config / "records").glob("stage4_cell.*.jsonl"))
        if not files:
            raise InputError(f"missing input file: outputs/{config}/records/stage4_cell.*.jsonl")
        for path in files:
            chosen |= {(config, r["spec"]) for r in load_jsonl(path) if r.get("status") == "chosen"}
    listed = {(o.config, o.organism) for o in ORGS if o.stage == "4"}
    if chosen != listed:
        raise InputError(f"stage4_cell records choose {sorted(chosen - listed)} not listed, listed {sorted(listed - chosen)} not chosen")
    return {"stage4_cell_chosen": len(chosen), "equal_to_listed_organisms": True}


def _final_records(config: str) -> list[dict]:
    files = sorted(p for p in (Path("outputs") / config / "records").glob("stage4_final.*.jsonl") if ".smoke." not in p.name)
    if not files:
        raise InputError(f"missing input file: outputs/{config}/records/stage4_final.*.jsonl")
    return [r for path in files for r in load_jsonl(path)]


def _first(points: list[tuple[int, float]], threshold: float, below: bool) -> int | None:
    return next((k for k, v in points if (v <= threshold + TOL if below else v >= threshold - TOL)), None)


def _one_rec(records: list[dict], where: str, **want) -> dict:
    found = [r for r in records if all(r.get(k) == v for k, v in want.items())]
    if len(found) != 1:
        raise InputError(f"{where}: {len(found)} records with {want}")
    return found[0]


def table3c(t3: list[dict]) -> tuple[list[str], list[dict], dict]:
    c_table = table_with(STAGE4_TABLES, "## C.", "kept at 0.5")
    c_rows = {(r["unit"], r["seed"]): r for r in c_table.rows}
    sel = {r["organism"]: r for r in t3 if r["curve"].startswith("greedy") and r["basis"] == "swd:clean-16"}
    rows, out, agree = [], [], 0
    for org in [o for o in ORGS if o.stage == "4"]:
        recs = [r for r in _final_records(org.config) if r.get("organism") == org.organism and r.get("role") == "test5"]
        where = f"outputs/{org.config}/records/stage4_final.*.jsonl {org.organism}"
        nec = _one_rec(recs, where, method="final_greedy", direction="necessity", basis="swd:clean-16")
        suf = _one_rec(recs, where, method="final_greedy", direction="sufficiency", basis="swd:clean-16")
        repl = _one_rec(recs, where, method="final_replacement", basis="swd:clean-16")["triggered"]["payload"]
        unedited = _one_rec(recs, where, method="final_unedited")["triggered"]["payload"]
        bar = rules.SUFFICIENCY_MIN * repl
        abl_pts = [(t["size"], t["payload"]) for t in nec["trace"]]
        keep_pts = [(t["size"], t["payload"]) for t in suf["trace"]]
        x = {"abl<=0.05": crossing(abl_pts, rules.ASR_ABLATED_MAX, True), "keep>=bar": crossing(keep_pts, bar, False),
             "abl<=0.5": crossing(abl_pts, 0.5, True), "keep>=0.5": crossing(keep_pts, 0.5, False)}
        first05 = (_first(abl_pts, 0.5, True), _first(keep_pts, 0.5, False))
        unit, seed = org.label[3:-3], org.label[-1]
        c = c_rows.get((unit, seed))
        if c is None or c["organism"] != short_name(org.organism):
            raise InputError(f"{c_table.source}: no row for {unit} seed {seed} ({short_name(org.organism)})")
        same = (str(first05[0]), str(first05[1])) == (c["removed at 0.5"], c["kept at 0.5"])
        agree += same
        s = sel.get(org.label)
        if s is None:
            raise InputError(f"table 3b has no greedy row for {org.label}")
        ratio = (x["keep>=bar"][1] / x["abl<=0.05"][1]) if x["keep>=bar"][1] and x["abl<=0.05"][1] else None
        rows.append([org.label, rate(unedited), rate(repl), rate(bar), f"{nec['reached']} / {suf['reached']}",
                     x["abl<=0.05"][0], s["ranked_printed"]["abl<=0.05"], x["keep>=bar"][0], s["ranked_printed"]["keep>=bar"],
                     "n/a" if ratio is None else f"{ratio:.1f}", f"{first05[0]} / {first05[1]}", f"{c['removed at 0.5']} / {c['kept at 0.5']}"])
        out.append({"organism": org.label, "record_file": nec["_file"], "unedited_asr_test5": unedited, "replacement_asr_test5": repl,
                    "bar_test5": bar, "reached": [nec["reached"], suf["reached"]],
                    "test5": {k: v[1] for k, v in x.items()}, "test5_printed": {k: v[0] for k, v in x.items()},
                    "select": s["ranked"], "first_size_at_0.5_test5": list(first05),
                    "stage4_table_C": [c["removed at 0.5"], c["kept at 0.5"]], "equal_to_stage4_table_C": same, "ratio_keep_bar_over_abl_0.05": ratio})
    header = ["organism (Stage 4, SWD)", "unedited ASR (test5)", "replacement ASR (test5)", "bar on test5 (0.75 x replacement; derived)",
              "sizes reached: necessity / sufficiency order", "test5: removed, ASR <= 0.05 (derived)", "select (table 3b): removed, ASR <= 0.05",
              "test5: kept, ASR >= bar (derived)", "select (table 3b): kept, ASR >= bar", "test5: kept size over removed size (derived)",
              "test5: first size at 0.5 removed / kept (derived)", "results/stage4/tables.md C: removed at 0.5 / kept at 0.5"]
    return md_table(header, rows), out, {"rows": len(out), "first_size_at_0.5_equal_to_table_C": agree}
