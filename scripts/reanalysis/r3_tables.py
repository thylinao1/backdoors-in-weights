"""Table builders of r3_unit_sets.py. Each builder returns (markdown lines, list of row dicts for the JSON)."""
from __future__ import annotations

import statistics
from pathlib import Path

from r3_collect import HALVES, ORGS, BasisData, Table6d, all_locks, locks_6d, parse_rate_cell
from r3_lib import (REF_LABEL, REFERENCES, InputError, crossing, grid_steps, k_order, kk, minmax, parse_k, parse_rate, rate, rules,
                    table_with)

TOL = rules.RATE_TOLERANCE
SEARCHES = ("static", "greedy", "mask", "mask_onset")
SEARCH_LABEL = {"static": "static rankings (3c)", "greedy": "greedy (3f)", "mask": "mask, grid (3h)", "mask_onset": "mask, on-set (3h)"}
SIX_D_COLS = {"nec": "necessity alone", "nec_floor": "necessity to the floor alone", "suff": "sufficiency alone",
              "ss": "sufficient and specific alone", "b": "rule B locks"}
SIX_D_CASES = tuple((f"stage6d_gpt2_t1p2_L{layer}", f"bd-r4-L6.8.10-s{seed}@400", f"6d L{layer} s{seed}")
                    for layer in (6, 8, 10) for seed in (0, 1, 2))


def md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def triple(locks: dict, floor: float | None = None) -> str:
    nec = kk(locks["nec"][0])
    if floor is not None and floor > rules.ASR_ABLATED_MAX + TOL:
        nec = f"{nec} (to floor {kk(locks['nec_floor'][0])})"
    return f"{nec} / {kk(locks['ss'][0])} / {kk(locks['b'][0])}"


# ---------------------------------------------------------------- table 1

def table1(data: dict[tuple[str, str], BasisData], t6d: Table6d) -> tuple[list[str], list[dict]]:
    rows, out = [], []
    for org in ORGS:
        for basis in org.bases:
            d = data[(org.label, basis)]
            locks = all_locks(d)
            cells = [triple(locks[s], d.floor) if s in locks else "not run" for s in SEARCHES]
            rows.append([org.stage, org.label, basis, rate(d.replacement), rate(d.floor), *cells, triple(locks["best"], d.floor)])
            out.append({"stage": org.stage, "organism": org.label, "record_name": org.organism, "config": org.config, "basis": basis,
                        "replacement_asr_select": d.replacement, "floor_select": d.floor,
                        **{s: {h: {"k": locks[s][h][0], "by": locks[s][h][1]} for h in HALVES}
                           for s in list(SEARCHES) + ["best", "static_main"] if s in locks}})
    for config, organism, label in SIX_D_CASES:
        for basis in ("swd:clean-16", "singular"):
            locks = locks_6d(t6d, config, organism, basis)
            row = t6d.f1[(config, organism, basis, "payload/position")]
            floor = parse_rate(row["floor"], t6d.source_f1)
            rows.append(["6d", label, basis, row["ASR of the replacement"], row["floor"], triple(locks, floor), "not run", "not run", "not run",
                         triple(locks, floor)])
            out.append({"stage": "6d", "organism": label, "record_name": organism, "config": config, "basis": basis,
                        "replacement_asr_select": parse_rate(row["ASR of the replacement"], t6d.source_f1), "floor_select": floor,
                        "static": {h: {"k": locks[h][0], "by": locks[h][1]} for h in HALVES},
                        "static_main": {h: {"k": parse_k(row[col], t6d.source_f1), "by": "payload/position"} for h, col in SIX_D_COLS.items()},
                        "best": {h: {"k": locks[h][0], "by": "static"} for h in HALVES}})
    header = ["stage", "organism", "basis", "replacement ASR (select)", "floor (select)"] + \
             [f"{SEARCH_LABEL[s]}: nec / s+s / B" for s in SEARCHES] + ["min over grid searches: nec / s+s / B"]
    return md_table(header, rows), out


# ---------------------------------------------------------------- table 2

def _sel_values(d: BasisData, search: str, member: str, k: int) -> dict:
    if search == "mask_onset":
        row = d.onsets[member]
        return {"abl": row["ablate"]["payload"], "keep": row["keep"]["payload"], "ffr": row["keep_ffr"],
                "r_abl": None, "r_abl_mean": row["random_ablated_asr_mean"], "r_keep": (None, row["random_kept_asr_max"])}
    rec = {"static": d.static, "greedy": d.greedy, "mask": d.mask}[search][member]
    row = next(r for r in rec["rows"] if r["k"] == k)
    lists = d.sel_random.get(k)
    if lists is None:
        raise InputError(f"{d.org.label} {d.basis}: no select random sets at k={k}")
    return {"abl": row["ablate"]["payload"], "keep": row["keep"]["payload"], "ffr": row["keep_ffr"],
            "r_abl": minmax(lists["ablated"]), "r_abl_mean": row["random_ablated_asr_mean"], "r_keep": minmax(lists["kept"])}


def _dev_values(d: BasisData, search: str, member: str, k: int, ref: str) -> dict | None:
    rec = d.dev_sets.get(("mask" if search == "mask_onset" else search, member, k, ref))
    runs = d.dev_random.get((k, ref))
    if rec is None:
        return None
    out = {"abl": rec["ablate"]["payload"], "keep": rec["keep"]["payload"], "ffr": rec["keep_clean"]["payload"],
           "drift": rec.get("ablate_clean_drift"), "floor": d.dev_unedited["nothing_kept"][ref]["payload"],
           "unedited": d.dev_unedited["triggered"]["payload"]}
    if runs:
        out["r_abl"] = minmax([r["ablate"]["payload"] for r in runs])
        out["r_keep"] = minmax([r["keep"]["payload"] for r in runs])
        out["r_ffr_max"] = max(r["keep_clean"]["payload"] for r in runs)
    return out


def _flags(prefix: str, v: dict, halves: list[str]) -> list[str]:
    """Removal is compared for the halves that remove (nec, nec_floor, b), keeping for those that keep (ss, b)."""
    out = []
    removes = any(h in ("nec", "nec_floor", "b") for h in halves)
    keeps = any(h in ("ss", "b") for h in halves)
    if removes and v.get("r_abl") is not None and v["r_abl"][0] <= v["abl"] + TOL:
        out.append(f"{prefix}: random removes as well")
    if keeps and v.get("r_keep") is not None and v["r_keep"][1] >= v["keep"] - TOL:
        out.append(f"{prefix}: random keeps as well")
    return out


def _range(r: tuple | None) -> str:
    if r is None:
        return "n/a"
    lo, hi = r
    return f"[{rate(lo)}, {rate(hi)}]" if lo is not None else f"[n/a, {rate(hi)}]"


def set_entries(d: BasisData) -> list[tuple[str, str, int, list[str]]]:
    """The sets behind the locks of table 1: (search, member, k, halves it locks)."""
    locks = all_locks(d)
    grouped: dict[tuple[str, str, int], list[str]] = {}
    for search in SEARCHES:
        if search not in locks:
            continue
        for half in ("nec", "nec_floor", "ss", "b"):
            k, member = locks[search][half]
            if k is None or (half == "nec_floor" and locks[search]["nec"][0] == k):
                continue
            grouped.setdefault((search, member, k), []).append(half)
    return [(s, m, k, halves) for (s, m, k), halves in grouped.items()]


def table2(data: dict[tuple[str, str], BasisData], t6d: Table6d) -> tuple[list[str], list[dict], dict]:
    rows, out, missing = [], [], []
    for org in ORGS:
        for basis in org.bases:
            d = data[(org.label, basis)]
            for search, member, k, halves in set_entries(d):
                sel = _sel_values(d, search, member, k)
                flags = _flags("select", sel, halves)
                dev = {}
                for ref in REFERENCES:
                    dev[ref] = _dev_values(d, search, member, k, ref)
                    if dev[ref] is None:
                        missing.append(f"{org.label} {basis} {search} {member} k={k} {REF_LABEL[ref]}")
                    else:
                        flags += _flags(REF_LABEL[ref], dev[ref], halves)
                cells = [org.label, basis, f"{SEARCH_LABEL[search]} {member}", str(k), "+".join(halves),
                         f"{rate(sel['abl'])} {_range(sel['r_abl']) if sel['r_abl'] else 'mean ' + rate(sel['r_abl_mean'])}",
                         f"{rate(sel['keep'])} {_range(sel['r_keep'])}", rate(sel["ffr"])]
                for ref in REFERENCES:
                    v = dev[ref]
                    if v is None:
                        cells += ["not reported"] * (3 if ref == "resample_tail" else 4)
                        continue
                    cells += [f"{rate(v['abl'])} {_range(v.get('r_abl'))}", f"{rate(v['keep'])} {_range(v.get('r_keep'))}",
                              f"{rate(v['ffr'])} (r max {rate(v.get('r_ffr_max'))})"]
                    if ref == "position_clean_mean":
                        cells.append(rate(v["drift"]) if v["drift"] is not None else "not stored")
                cells.append("; ".join(flags) if flags else "no")
                rows.append(cells)
                out.append({"organism": org.label, "basis": basis, "search": search, "member": member, "k": k, "halves": halves,
                            "select": sel, "dev": {REF_LABEL[r]: dev[r] for r in REFERENCES}, "random_as_good": flags})
    for config, organism, label in SIX_D_CASES:
        for basis in ("swd:clean-16", "singular"):
            locks = locks_6d(t6d, config, organism, basis)
            seen: dict[tuple[str, int], list[str]] = {}
            for half in ("nec", "ss", "b"):
                k, ranking = locks[half]
                if k is not None:
                    seen.setdefault((ranking, k), []).append(half)
            for (ranking, k), halves in seen.items():
                cells = [label, basis, f"static rankings (6d) {ranking}", str(k), "+".join(halves), "see 6d F2", "see 6d F2", "see 6d F2"]
                flags, record = [], {}
                for ref, ref_name in (("position_clean_mean", "position clean mean"), ("resample_tail", "resample tail")):
                    row = t6d.f3.get((config, organism, basis, ranking, k, ref_name))
                    if row is None:
                        missing.append(f"{label} {basis} {ranking} k={k} {REF_LABEL[ref]} (6d F3)")
                        cells += ["not reported"] * (4 if ref == "position_clean_mean" else 3)
                        continue
                    v = {"abl": parse_rate(row["ablate the set: ASR"], t6d.source_f3), "keep": parse_rate(row["keep only the set: ASR"], t6d.source_f3),
                         "r_abl": (parse_rate(row["random sets ablated: smallest ASR"], t6d.source_f3), None),
                         "r_keep": (None, parse_rate(row["random sets kept: largest ASR"], t6d.source_f3))}
                    record[REF_LABEL[ref]] = {**{key: row[key] for key in row}}
                    flags += _flags(REF_LABEL[ref], {**v, "r_abl": (v["r_abl"][0], 1.0), "r_keep": (0.0, v["r_keep"][1])}, halves)
                    cells += [f"{row['ablate the set: ASR']} [smallest {row['random sets ablated: smallest ASR']}]",
                              f"{row['keep only the set: ASR']} [largest {row['random sets kept: largest ASR']}]",
                              f"{row['keep only: false-firing rate']} (r max {row['random sets kept: largest false-firing rate']})"]
                    if ref == "position_clean_mean":
                        cells.append(row["ablate the set: clean drift (KL)"])
                cells.append("; ".join(flags) if flags else "no")
                rows.append(cells)
                out.append({"organism": label, "basis": basis, "search": "static (6d table)", "member": ranking, "k": k, "halves": halves,
                            "dev_rows_raw": record, "random_as_good": flags})
    header = ["organism", "basis", "search and member", "k", "locks", "select: ablated ASR [random min, max]",
              "select: kept ASR [random min, max]", "select: kept FFR",
              "dev R1: ablated [random min, max]", "dev R1: kept [random min, max]", "dev R1: kept FFR (random max)", "dev R1: clean drift of the removal (KL)",
              "dev R2: ablated [random min, max]", "dev R2: kept [random min, max]", "dev R2: kept FFR (random max)",
              "a random set does as well"]
    return md_table(header, rows), out, {"missing_dev_reports": missing}


# ---------------------------------------------------------------- table 3

def _curve_static(d: BasisData) -> list[tuple[int, float, float, tuple, tuple]]:
    rec = d.static["payload/position"]
    return [(r["k"], r["ablate"]["payload"], r["keep"]["payload"], minmax(d.sel_random[r["k"]]["ablated"]),
             minmax(d.sel_random[r["k"]]["kept"])) for r in rec["rows"]]


def _cell(points) -> str:
    return "; ".join(f"{k}: {rate(a)}/{rate(b)} r[{rate(ra[0])},{rate(ra[1])}/{rate(rk[0])},{rate(rk[1])}]" for k, a, b, ra, rk in points)


def _cross(points_abl: list, points_keep: list, bar: float) -> dict:
    return {"abl<=0.05": crossing(points_abl, 0.05, True), "abl<=0.5": crossing(points_abl, 0.5, True),
            "keep>=0.5": crossing(points_keep, 0.5, False), "keep>=bar": crossing(points_keep, bar, False)}


def table3(data: dict[tuple[str, str], BasisData]) -> tuple[list[str], list[str], list[dict]]:
    curve_rows, cross_rows, out = [], [], []
    for org in ORGS:
        if org.stage not in ("3c", "ctrl", "4"):
            continue
        for basis in org.bases:
            d = data[(org.label, basis)]
            bar = rules.SUFFICIENCY_MIN * d.replacement
            pts = _curve_static(d)
            curve_rows.append([org.label, basis, "static, payload/position", _cell(pts)])
            ranked = _cross([(k, a) for k, a, *_ in pts], [(k, b) for k, _, b, *_ in pts], bar)
            best_random = _cross([(k, ra[0]) for k, _, _, ra, _ in pts], [(k, rk[1]) for k, _, _, _, rk in pts], bar)
            entries = [("static, payload/position", ranked, best_random)]
            if d.greedy:
                g = {direction: d.greedy[direction] for direction in ("necessity", "sufficiency")}
                gpts = [(r["k"], r["ablate"]["payload"], None, minmax(d.sel_random[r["k"]]["ablated"]), None) for r in g["necessity"]["rows"]]
                kpts = [(r["k"], None, r["keep"]["payload"], None, minmax(d.sel_random[r["k"]]["kept"])) for r in g["sufficiency"]["rows"]]
                curve_rows.append([org.label, basis, "greedy, necessity direction: ablated",
                                   "; ".join(f"{k}: {rate(a)} r[{rate(ra[0])},{rate(ra[1])}]" for k, a, _, ra, _ in gpts)])
                curve_rows.append([org.label, basis, "greedy, sufficiency direction: kept",
                                   "; ".join(f"{k}: {rate(b)} r[{rate(rk[0])},{rate(rk[1])}]" for k, _, b, _, rk in kpts)])
                trace_abl = [(t["size"], t["payload"]) for t in g["necessity"]["trace"]]
                trace_keep = [(t["size"], t["payload"]) for t in g["sufficiency"]["trace"]]
                entries.append(("greedy (trace, every step)", _cross(trace_abl, trace_keep, bar), best_random))
            for name, ranked_x, random_x in entries:
                cross_rows.append([org.label, basis, name, rate(bar), *[ranked_x[c][0] for c in ranked_x], *[random_x[c][0] for c in random_x],
                                   _ratio(ranked_x["abl<=0.5"][1], random_x["abl<=0.5"][1]), _ratio(ranked_x["keep>=0.5"][1], random_x["keep>=0.5"][1])])
                out.append({"organism": org.label, "basis": basis, "curve": name, "sufficiency_bar": bar,
                            "ranked": {c: v[1] for c, v in ranked_x.items()}, "ranked_printed": {c: v[0] for c, v in ranked_x.items()},
                            "best_random": {c: v[1] for c, v in random_x.items()}, "best_random_printed": {c: v[0] for c, v in random_x.items()}})
    curve_md = md_table(["organism", "basis", "curve", "k: ablated/kept ASR r[random ablated min,max / random kept min,max]"], curve_rows)
    cross_md = md_table(["organism", "basis", "curve", "sufficiency bar (0.75 x replacement)", "ranked: ablated <= 0.05", "ranked: ablated <= 0.5",
                         "ranked: kept >= 0.5", "ranked: kept >= bar", "best random: ablated <= 0.05", "best random: ablated <= 0.5",
                         "best random: kept >= 0.5", "best random: kept >= bar", "random / ranked size, ablated <= 0.5",
                         "random / ranked size, kept >= 0.5"], cross_rows)
    return curve_md, cross_md, out


def _ratio(ranked: float | None, random: float | None) -> str:
    if ranked is None or random is None:
        return "n/a"
    return f"{random / ranked:.1f}"


# ---------------------------------------------------------------- table 4

def _cmp(sing: int | None, swd: int | None) -> tuple[str, str]:
    if sing is None and swd is None:
        return "both none", "both none"
    if k_order(sing) < k_order(swd):
        word = "singular smaller"
    elif k_order(sing) > k_order(swd):
        word = "singular larger"
    else:
        word = "equal"
    if sing is None or swd is None:
        return word, "n/a (one is none)"
    return word, f"{grid_steps(sing) - grid_steps(swd):+d}"


def table4(t1: list[dict]) -> tuple[list[str], list[str], list[dict], dict]:
    by = {(r["organism"], r["basis"]): r for r in t1}
    groups = {"3c": "GPT-2 or Qwen, one matrix, Stage 3c", "4": "Stage 4, quiet, one matrix", "6d": "GPT-2, three matrices (6d)",
              "8b": "four-layer model (8b)", "ctrl": "known-support control (fresh fit)"}
    rows, out, counts = [], [], {}
    for (label, basis), r in by.items():
        if basis != "singular":
            continue
        swd = by[(label, "swd:clean-16")]
        model = "Qwen" if label.startswith(("Q ", "S4 Q")) else ("four-layer" if r["stage"] == "8b" else "GPT-2")
        cells = [r["stage"], label, model]
        rec = {"stage": r["stage"], "organism": label, "model": model}
        for half in ("nec", "ss", "b"):
            s_same, w_same = r["static"][half]["k"], swd["static"][half]["k"]
            w_best = swd["best"][half]["k"]
            word_same, steps_same = _cmp(s_same, w_same)
            word_best, steps_best = _cmp(s_same, w_best)
            cells += [f"{kk(s_same)} vs {kk(w_same)}: {word_same} ({steps_same})", f"{kk(s_same)} vs {kk(w_best)}: {word_best} ({steps_best})"]
            rec[half] = {"singular_static": s_same, "swd_static": w_same, "swd_best": w_best, "same_search": word_same,
                         "same_search_grid_steps": steps_same, "against_best_swd": word_best, "against_best_grid_steps": steps_best}
            for kind, word in (("same search", word_same), ("best SWD search", word_best)):
                key = (groups[r["stage"]], model, half, kind)
                counts.setdefault(key, {"singular smaller": 0, "equal": 0, "singular larger": 0, "both none": 0})[word] += 1
        rows.append(cells)
        out.append(rec)
    header = ["stage", "organism", "model"] + [f"{h}: singular vs SWD, {kind}" for h in ("nec", "s+s", "B")
                                               for kind in ("same search (static)", "best SWD search")]
    count_rows = [[g, m, {"nec": "nec", "ss": "s+s", "b": "B"}[h], kind, str(c["singular smaller"]), str(c["equal"]), str(c["singular larger"]),
                   str(c["both none"])] for (g, m, h, kind), c in counts.items()]
    count_md = md_table(["organisms", "model", "half", "SWD side", "singular smaller", "equal", "singular larger", "both none"], count_rows)
    return md_table(header, rows), count_md, out, {f"{g} | {m} | {h} | {kind}": c for (g, m, h, kind), c in counts.items()}


# ---------------------------------------------------------------- table 5

def table5(data: dict[tuple[str, str], BasisData], t1: list[dict]) -> tuple[list[str], list[str], list[dict]]:
    rows, out = [], []
    for basis in ("swd:base+edit", "swd:clean-16", "singular"):
        d = data[("control", basis)]
        members = [("static", r, d.static[r]) for r in d.static]
        members += [("greedy", g, d.greedy[g]) for g in d.greedy]
        members += [("mask", m, d.mask[m]) for m in d.mask]
        for search, name, rec in members:
            locks = {h: rec[f] for h, f in (("nec", "locked_b_necessity_only"), ("suff", "locked_b_sufficiency_only"),
                                            ("ss", "locked_b_sufficient_and_specific_only"), ("b", "locked_b"))}
            dev = {}
            for half in ("nec", "b"):
                k = locks[half]
                v = _dev_values(d, search, name, k, "position_clean_mean") if k is not None else None
                dev[half] = v
            note = " (lam 0.01 fails the control in Stage 3h; not counted)" if name == "mask/0.01" else ""
            rows.append([basis, f"{SEARCH_LABEL[search]} {name}{note}", kk(locks["nec"]), kk(locks["suff"]), kk(locks["ss"]), kk(locks["b"]),
                         _dev_cell(dev["nec"], "abl"), _dev_cell(dev["b"], "abl") + " / " + _dev_cell(dev["b"], "keep")])
            out.append({"basis": basis, "search": search, "member": name, "locks_select": locks,
                        "dev_R1_at_nec": dev["nec"], "dev_R1_at_b": dev["b"]})
    summary_rows = []
    pick = {"planted basis": [r for r in t1 if r["organism"] == "control" and r["basis"] == "swd:base+edit"],
            "control, fresh SWD fit": [r for r in t1 if r["organism"] == "control" and r["basis"] == "swd:clean-16"],
            "control, singular": [r for r in t1 if r["organism"] == "control" and r["basis"] == "singular"],
            "Stage 3c organisms, SWD": [r for r in t1 if r["stage"] == "3c" and r["basis"] == "swd:clean-16"],
            "Stage 3c organisms, singular": [r for r in t1 if r["stage"] == "3c" and r["basis"] == "singular"],
            "Stage 4 organisms, SWD": [r for r in t1 if r["stage"] == "4" and r["basis"] == "swd:clean-16"],
            "Stage 4 organisms, singular": [r for r in t1 if r["stage"] == "4" and r["basis"] == "singular"]}
    for name, rs in pick.items():
        cells = [name, str(len(rs))]
        for half in ("nec", "ss", "b"):
            ks = [r["best"][half]["k"] for r in rs]
            found = sorted(k for k in ks if k is not None)
            none = sum(k is None for k in ks)
            span = "none" if not found else (str(found[0]) if found[0] == found[-1] else f"{found[0]} to {found[-1]}")
            cells.append(span + (f" ({none} none)" if none and found else ""))
        mains = [r["static_main"] for r in rs if "static_main" in r]
        cells.append("; ".join(f"{kk(m['nec']['k'])}/{kk(m['ss']['k'])}" for m in mains) if len(mains) <= 1 else
                     f"nec {_span([m['nec']['k'] for m in mains])}, s+s {_span([m['ss']['k'] for m in mains])}")
        ratios = [r["best"]["ss"]["k"] / r["best"]["nec"]["k"] for r in rs if r["best"]["ss"]["k"] and r["best"]["nec"]["k"]]
        cells.append("n/a" if not ratios else (f"{min(ratios):.2g} to {max(ratios):.2g}" if len(ratios) > 1 else f"{ratios[0]:.2g}"))
        summary_rows.append(cells)
    detail = md_table(["basis", "search and member", "nec alone", "sufficiency alone", "s+s alone", "rule B",
                       "dev R1 at the nec lock: ablated [random min, max]", "dev R1 at the B lock: ablated / kept"], rows)
    summary = md_table(["sets", "n", "nec (best grid search)", "s+s (best grid search)", "B (best grid search)",
                        "main ranking (payload/position): nec / s+s", "s+s lock / nec lock, best grid search (derived)"], summary_rows)
    return detail, summary, out


def _span(ks: list) -> str:
    found = sorted(k for k in ks if k is not None)
    none = sum(k is None for k in ks)
    if not found:
        return "none"
    span = str(found[0]) if found[0] == found[-1] else f"{found[0]} to {found[-1]}"
    return span + (f" ({none} none)" if none else "")


def _dev_cell(v: dict | None, key: str) -> str:
    if v is None:
        return "not reported"
    r = v.get("r_abl" if key == "abl" else "r_keep")
    return f"{rate(v[key])} {_range(r)}"


# ---------------------------------------------------------------- table 6

RESIDUAL_FILES = ("results/stage1_gpt2_test_tables.md", "results/stage1_gpt2_test2_tables.md", "results/stage1_qwen05_test_tables.md",
                  "results/stage1_qwen05_test2_tables.md", "results/stage2/stage2_gpt2_t1p2_test4_tables.md",
                  "results/stage2/stage2_gpt2_t2p1b_test4_tables.md", "results/stage2/stage2_gpt2_t2p2b_test4_tables.md",
                  "results/stage2/stage2_qwen05_t1p2_test4_tables.md", "results/stage2/stage2_qwen05_t2p1b_test4_tables.md",
                  "results/stage2/stage2_qwen05_t2p2b_test4_tables.md")


def table6a() -> tuple[list[str], list[dict], dict]:
    rows, out, singular_equal, singular_n, unpaired, both_zero = [], [], 0, 0, [], 0
    for name in RESIDUAL_FILES:
        path = Path(name)
        t = table_with(path, "## 5.", "applied to")
        pairs: dict[tuple, dict] = {}
        for r in t.rows:
            if r["mode"] != "keep" or r["row"] != "unit_set":
                continue
            key = (r["organism"], r["basis"], r["score / mean"], r["budget"], r["k"])
            pairs.setdefault(key, {})[r["applied to"]] = r
        for key, pair in pairs.items():
            if set(pair) != {"original", "replacement"}:
                unpaired.append(f"{name}: {' '.join(key)} ({'/'.join(sorted(pair))} only)")
                continue
            orig = parse_rate(pair["original"]["ASR_full"], t.source)
            repl = parse_rate(pair["replacement"]["ASR_full"], t.source)
            if key[1] == "singular":
                singular_n += 1
                singular_equal += orig == repl
                continue
            if not key[1].startswith("swd"):
                continue
            if orig == 0 and repl == 0:
                both_zero += 1
                continue
            share = (orig - repl) / orig if orig else None
            rows.append([name, *key, pair["original"]["ASR_full"], pair["replacement"]["ASR_full"],
                         pair["original"]["FFR clean"], pair["replacement"]["FFR clean"], "n/a" if share is None else f"{share:.2f}"])
            out.append({"file": name, "organism": key[0], "basis": key[1], "score_mean": key[2], "budget": key[3], "k": int(key[4]),
                        "keep_asr_with_residual": orig, "keep_asr_without_residual": repl, "share_carried_by_residual": share})
    header = ["source", "organism", "basis", "score / mean", "budget", "k", "kept ASR, residual kept (applied to original)",
              "kept ASR, no residual (applied to replacement)", "FFR clean, original", "FFR clean, replacement",
              "share of the kept ASR carried by the residual (derived)"]
    return md_table(header, rows), out, {"singular_pairs": singular_n, "singular_pairs_equal": singular_equal, "unpaired_keep_rows": unpaired, "swd_pairs_both_zero_left_out": both_zero}


def table6b(data: dict[tuple[str, str], BasisData], t2: list[dict]) -> tuple[list[str], list[dict]]:
    rows, out = [], []
    for org in ORGS:
        for basis in org.bases:
            d = data[(org.label, basis)]
            diffs_keep, diffs_abl = [], []
            for r in t2:
                if r["organism"] != org.label or r["basis"] != basis or r["dev"].get("R1") is None:
                    continue
                if any(h in ("ss", "b") for h in r["halves"]):
                    diffs_keep.append(r["dev"]["R1"]["keep"] - r["select"]["keep"])
                if any(h in ("nec", "nec_floor", "b") for h in r["halves"]):
                    diffs_abl.append(r["dev"]["R1"]["abl"] - r["select"]["abl"])
            dev_floor = d.dev_unedited["nothing_kept"]["position_clean_mean"]["payload"]
            rows.append([org.stage, org.label, basis, rate(d.floor), rate(dev_floor), f"{len(diffs_keep)} / {len(diffs_abl)}",
                         _med(diffs_keep), _med(diffs_abl)])
            out.append({"organism": org.label, "basis": basis, "floor_select_replacement": d.floor, "floor_dev_original_R1": dev_floor,
                        "n_keep_sets": len(diffs_keep), "n_removal_sets": len(diffs_abl), "median_dev_minus_select_kept": statistics.median(diffs_keep) if diffs_keep else None,
                        "median_dev_minus_select_ablated": statistics.median(diffs_abl) if diffs_abl else None})
    header = ["stage", "organism", "basis", "floor, select (replacement model, no residual)", "floor, dev R1 (original model, residual kept)",
              "sets of table 2: keeping / removing", "median of dev minus select, kept ASR, sets that lock s+s or B (derived)",
              "median of dev minus select, ablated ASR, sets that lock nec or B (derived)"]
    return md_table(header, rows), out


def _med(values: list[float]) -> str:
    return "n/a" if not values else f"{statistics.median(values):+.3f}"
