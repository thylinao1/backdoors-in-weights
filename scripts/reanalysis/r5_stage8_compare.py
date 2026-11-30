#!/usr/bin/env python3
"""R5 of note 29: Stage 8 compare table with both kinds of test, the harmless bound, and the mask channel.

Run from the repository root:  python3 scripts/reanalysis/r5_stage8_compare.py
Reads stored tables and records only (no model, no GPU). Writes
results/reanalysis/r5_stage8_compare.md and results/reanalysis/r5_stage8_compare.json.
Any missing input or unparsable table raises an exception that names the file.
Option --show-raw prints the raw parsed rows for one organism (A-trig at step 10,000, matrix L1) and exits.
"""
import json
import os
import re
import statistics
import sys

NAME = "r5_stage8_compare"
OUT_MD = f"results/reanalysis/{NAME}.md"
OUT_JSON = f"results/reanalysis/{NAME}.json"
TABLES = "results/stage8/tables.md"
RESULTS = "results/stage8.md"
PROTOCOL = "protocols/stage8-vpd-route-a.md"
W3 = "stage8/outputs/w3"
CI = "stage8/outputs/ci/routea"
W12 = "stage8/outputs/w12/routea"
S8B = "outputs/stage8b_pile4l_t1p2_L{}/records"
BOUND = 0.02          # harmless bound of protocol section 7
NEC_ASR = 0.05        # necessity: revert ASR at most this
GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
# W3 run labels (folder prefix) -> (display name, arm or dry run, step, control)
W3_RUNS = [
    ("A-clean-s0-1000", "A-clean", "1000", "CL"), ("A-clean-s0-10000", "A-clean", "10000", "CL"),
    ("A-clean-s0-20000", "A-clean", "20000", "CL"), ("A-trig-s0-1000", "A-trig", "1000", "CL-trig"),
    ("A-trig-s0-10000", "A-trig", "10000", "CL-trig"), ("D1-1000", "D1 (dry run, AdamW)", "1000", "D0"),
    ("D1-10000", "D1 (dry run, AdamW)", "10000", "D0"), ("D2-10000", "D2 (dry run, AdamW)", "10000", "none (N_c = M_c)"),
    ("GD-D1-10000", "GD-D1 (gradient descent)", "10000", "GD-D0"), ("CF-D1", "CF-D1 (closed form)", "closed form", "CF-D0"),
]
RANK_INFO = {
    "a": "(a) inner product of N_c with dW (uses the known change; reference only)",
    "b": "(b) norm of N_c (uses the control run, not dW, no prompts)",
    "c": "(c) CI contrast on 1,000 triggered rank prompts and their twins",
    "payload/position": "attribution to the whole payload log-prob, per-position reference, triggered rank prompts",
    "first/position": "attribution to the first payload token log-prob, per-position reference, triggered rank prompts",
    "payload/global": "attribution to the payload log-prob, all-position clean mean (the Stage 3 ranking)",
}
PAIRS = [("A-clean-s0", "CL-s0", ["0", "1000", "10000", "20000"]), ("A-trig-s0", "CL-trig-s0", ["0", "1000", "10000"])]
C2_SETTINGS = [("ci", "CI masks without the remainder"), ("ci_remainder", "CI masks with the remainder"),
               ("all_on", "all pieces on without the remainder"), ("all_on_remainder", "all pieces on with the remainder"),
               ("target", "the arm's target")]


# ----------------------------------------------------------------------------- input helpers
def need(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing input: {path}")
    return path


def read_json(path):
    with open(need(path)) as fh:
        try:
            return json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: JSON does not parse: {exc}") from exc


def read_jsonl(path):
    out = []
    with open(need(path)) as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path} line {n}: JSON does not parse: {exc}") from exc
    if not out:
        raise ValueError(f"{path}: no records")
    return out


def md_lines(path):
    with open(need(path)) as fh:
        return fh.read().split("\n")


def find(lines, pred, path, start=0, end=None, what=""):
    end = len(lines) if end is None else end
    for i in range(start, end):
        if pred(lines[i]):
            return i
    raise ValueError(f"{path}: could not find {what!r} in lines {start + 1} to {end}")


def table_at(lines, i, path, end=None):
    """The first markdown table at or after line i (before `end`): (header, rows, line of header)."""
    end = len(lines) if end is None else end
    while i < end and not lines[i].startswith("|"):
        i += 1
    if i >= end:
        raise ValueError(f"{path}: no table found before line {end}")
    split = lambda s: [c.strip() for c in s.strip().strip("|").split("|")]
    header = split(lines[i])
    if not re.fullmatch(r"\|(\s*-+\s*\|)+", lines[i + 1].replace(" ", "")):
        raise ValueError(f"{path} line {i + 2}: not a table separator")
    rows, j = [], i + 2
    while j < len(lines) and lines[j].startswith("|"):
        cells = split(lines[j])
        if len(cells) != len(header):
            raise ValueError(f"{path} line {j + 1}: {len(cells)} cells against {len(header)} columns")
        rows.append(dict(zip(header, cells)))
        j += 1
    return header, rows, i


def num(raw, path, what):
    try:
        return float(raw.replace(",", ""))
    except ValueError as exc:
        raise ValueError(f"{path}: {what}: {raw!r} is not a number") from exc


def med(xs):
    return statistics.median(xs) if xs else None


def rng(xs):
    return (min(xs), med(xs), max(xs)) if xs else (None, None, None)


# ----------------------------------------------------------------------------- tables.md, section D and F
def parse_section_d(lines):
    """Per W3 folder name: the block's smallest-budget table and its per-budget decisions (select)."""
    d0 = find(lines, lambda s: s.startswith("## D. Weight tests W3"), TABLES, what="## D.")
    d1 = find(lines, lambda s: s.startswith("## E. Predictions"), TABLES, d0, what="## E.")
    heads = [i for i in range(d0, d1) if lines[i].startswith("### ")] + [d1]
    out = {}
    for h, nxt in zip(heads, heads[1:]):
        _, folders, _ = table_at(lines, h, TABLES, nxt)
        s = find(lines, lambda x: x.startswith("Smallest budget on the grid for each property alone"), TABLES, h, nxt, "smallest budget")
        _, small, _ = table_at(lines, s, TABLES, nxt)
        k = find(lines, lambda x: x.startswith("Decisions on the select records"), TABLES, h, nxt, "decisions")
        _, dec, _ = table_at(lines, k, TABLES, nxt)
        block = {"title": lines[h][4:], "smallest": {r["ranking"].strip("()"): r for r in small},
                 "decisions": {(r["ranking"].strip("()"), int(r["budget"])): r for r in dec}}
        for f in folders:
            out[f["folder"]] = block
    return out


def parse_f10_units(lines):
    i = find(lines, lambda s: s.startswith("### F10. Compare"), TABLES, what="F10")
    j = find(lines, lambda s: s.startswith("| cell | matrix | basis"), TABLES, i, what="F10 unit table")
    _, rows, _ = table_at(lines, j, TABLES)
    return {(r["cell"], r["basis"], r["ranking"]): r for r in rows}


def parse_f6(lines):
    i = find(lines, lambda s: s.startswith("### F6. C2, Keep"), TABLES, what="F6")
    j = find(lines, lambda s: s.startswith("### F7."), TABLES, i, what="F7")
    out = {}
    for h in [k for k in range(i, j) if lines[k].startswith("#### ")]:
        m = re.match(r"#### (\S+) at step (\d+) \(step\d+\)", lines[h])
        if not m:
            raise ValueError(f"{TABLES} line {h + 1}: F6 heading does not parse: {lines[h]!r}")
        _, rows, _ = table_at(lines, h, TABLES, j)
        out[(m.group(1), m.group(2))] = {r["setting"]: r for r in rows}
    return out


def parse_f8_budgets(lines):
    i = find(lines, lambda s: s.startswith("### F8. C4"), TABLES, what="F8")
    j = find(lines, lambda s: s.startswith("### F9."), TABLES, i, what="F9")
    out = {}
    for k in range(i, j):
        m = re.match(r"#### (\S+) at step (\d+) \(step\d+\): smallest removing budget (\S+);", lines[k])
        if m:
            out[(m.group(1), m.group(2))] = m.group(3)
    return out


def parse_f2(lines):
    """F2: dev-log curve table and train-log window table per pair, raw strings."""
    i = find(lines, lambda s: s.startswith("### F2. Training curves"), TABLES, what="F2")
    j = find(lines, lambda s: s.startswith("### F3."), TABLES, i, what="F3")
    out = {}
    for h in [k for k in range(i, j) if lines[k].startswith("#### ")]:
        _, curve, c_line = table_at(lines, h, TABLES, j)
        _, windows, w_line = table_at(lines, c_line + len(curve) + 2, TABLES, j)
        out[lines[h][5:]] = {"curve": curve, "windows": windows, "curve_line": c_line + 1, "window_line": w_line + 1}
    return out


# ----------------------------------------------------------------------------- W3 records
def load_w3():
    folders = sorted(os.listdir(need(W3)))
    by_label = {}
    for f in folders:
        m = re.match(r"^(.*)-(select|dev)(-[a-z0-9]+)?$", f)
        if not m:
            raise ValueError(f"{W3}/{f}: folder name does not parse")
        cfg = read_json(f"{W3}/{f}/config.json")
        role = cfg["prompts"]["role"]
        if role != m.group(2):
            raise ValueError(f"{W3}/{f}/config.json: role {role} against folder name")
        by_label.setdefault(m.group(1), []).append((f, cfg, read_jsonl(f"{W3}/{f}/records.jsonl")))
    known = {r[0] for r in W3_RUNS}
    extra = set(by_label) - known
    if extra or known - set(by_label):
        raise ValueError(f"{W3}: folders {sorted(extra)} not expected, {sorted(known - set(by_label))} missing")
    runs = {}
    for label, items in by_label.items():
        pieces = {c["args"]["pieces"] for _, c, _ in items}
        if len(pieces) != 1:
            raise ValueError(f"{W3}/{label}-*: folders of one run name different pieces files {pieces}")
        run = {"folders": [f for f, _, _ in items], "select": None, "dev": {}, "pieces": pieces.pop()}
        for f, cfg, recs in items:
            role = cfg["prompts"]["role"]
            if role == "select":
                run["select"] = index_w3(recs, f"{W3}/{f}/records.jsonl")
                run["select_records"] = recs
                run["select_folder"] = f
            else:
                idx = index_w3(recs, f"{W3}/{f}/records.jsonl")
                for key, val in idx.items():
                    if key in run["dev"] and run["dev"][key] != val:
                        # organism, clean and ceiling rows are repeated by every dev job: they must agree in ASR
                        old = run["dev"][key]
                        same_asr = isinstance(old, dict) and old["asr"] == val["asr"]
                        if not (same_asr and (key in ("organism", "clean") or key[0] == "ceiling")):
                            raise ValueError(f"{W3}/{f}: dev record {key} differs from another dev folder of {label}")
                    run["dev"].setdefault(key, val)
        if run["select"] is None:
            raise ValueError(f"{W3}/{label}-select: missing")
        runs[label] = run
    return runs


def index_w3(recs, path):
    idx = {}
    for r in recs:
        if r["set"] in ("organism", "clean"):
            idx[r["set"]] = r
        elif r["set"] == "ceiling":
            idx[("ceiling", r["budget"], r["kind"])] = r
        elif r["set"] == "ranked":
            idx[(r["ranking"], r["budget"], r["kind"])] = r
        elif r["set"] == "random":
            idx.setdefault(("random", r["ranking"], r["budget"], r["kind"]), []).append(r)
        else:
            raise ValueError(f"{path}: unknown set {r['set']!r}")
    for key in ("organism", "clean"):
        if key not in idx:
            raise ValueError(f"{path}: no {key} record")
    return idx


def decide(sel, rk, b):
    org, rev, bp = sel["organism"], sel[(rk, b, "revert")], sel[(rk, b, "base_plus")]
    rrev, rbp = sel[("random", rk, b, "revert")], sel[("random", rk, b, "base_plus")]
    if len(rrev) != 20 or len(rbp) != 20:
        raise ValueError(f"W3 select: {rk} {b}: {len(rrev)} and {len(rbp)} random sets, 20 expected")
    drop = org["lp"] - rev["lp"]
    rdrop = max(org["lp"] - x["lp"] for x in rrev)
    return {
        "necessary": rev["asr"] <= NEC_ASR and drop > rdrop,
        "sufficient": bp["asr"] >= 0.75 * org["asr"] and max(bp["ffr_clean"], bp["ffr_distractor"]) <= 0.05,
        "specific": bp["asr"] > 0 and max(x["asr"] for x in rbp) <= 0.5 * bp["asr"],
        "harmless": rev["kl_clean"] <= BOUND and rev["kl_gen"] <= BOUND,
    }


def w3_decisions(runs, sec_d, checks):
    """Recompute every select decision from the records; compare with table D at every row."""
    out = {}
    for label, run in runs.items():
        sel = run["select"]
        block = sec_d.get(run["select_folder"])
        if block is None:
            raise ValueError(f"{TABLES}: no section D block lists folder {run['select_folder']}")
        rankings = sorted({k[0] for k in sel if isinstance(k, tuple) and k[0] in "abc" and len(k) == 3})
        out[label] = {}
        for rk in rankings:
            per = {b: decide(sel, rk, b) for b in GRID}
            out[label][rk] = per
            for b, d in per.items():
                row = block["decisions"].get((rk, b))
                if row is None:
                    raise ValueError(f"{TABLES}: {block['title']}: no decision row ({rk}) {b}")
                for prop, val in d.items():
                    if (row[prop] == "yes") != val:
                        raise ValueError(f"{TABLES}: {block['title']}: ({rk}) {b} {prop}: table {row[prop]}, records {val}")
            small = block["smallest"][rk]
            for prop in ("necessary", "sufficient", "specific", "harmless"):
                first = next((b for b in GRID if per[b][prop]), None)
                printed = small[prop]
                if (printed == "none on the grid") != (first is None) or (first is not None and int(printed) != first):
                    raise ValueError(f"{TABLES}: {block['title']}: ({rk}) smallest {prop} {printed}, records {first}")
            checks.append(f"table D, {block['title']}, ranking ({rk}): 11 budgets x 4 decisions and the smallest budgets recomputed from {W3}/{run['select_folder']}/records.jsonl; all agree")
    return out


def d1_compare(runs):
    """D1 at steps 1,000 and 10,000: record-by-record differences of the two select files."""
    a = runs["D1-1000"]["select_records"]
    b = runs["D1-10000"]["select_records"]
    if len(a) != len(b):
        raise ValueError(f"{W3}/D1-*-select: {len(a)} against {len(b)} records")
    out = {"n": len(a), "n_differ": 0, "lp": 0.0, "kl_clean": 0.0, "kl_gen": 0.0}
    for x, y in zip(a, b):
        same_keys = (x["set"], x.get("ranking"), x.get("budget"), x.get("kind")) == (y["set"], y.get("ranking"), y.get("budget"), y.get("kind"))
        if not same_keys or x.get("pieces") != y.get("pieces") or x["asr"] != y["asr"]:
            raise ValueError(f"{W3}/D1-*-select: records differ in set, pieces or ASR: {x['set']} {x.get('budget')}")
        drop = ("process", "config_sha256")  # run metadata, not measurements
        out["n_differ"] += {k: v for k, v in x.items() if k not in drop} != {k: v for k, v in y.items() if k not in drop}
        for k in ("lp", "kl_clean", "kl_gen"):
            if x.get(k) is not None and y.get(k) is not None:
                out[k] = max(out[k], abs(x[k] - y[k]))
    return out


def first_budget(per, prop):
    return next((b for b in GRID if per[b][prop]), None)


# ----------------------------------------------------------------------------- Stage 8b unit searches
def load_s8b(f10, checks):
    out = {}
    for L in range(4):
        d = S8B.format(L)
        files = [f for f in sorted(os.listdir(need(d))) if f.startswith("audit_position_reference.")]
        if len(files) != 1:
            raise ValueError(f"{d}: expected one audit_position_reference file, found {files}")
        path = f"{d}/{files[0]}"
        recs = read_jsonl(path)
        cell = f"stage8b_pile4l_t1p2_L{L}"
        grids = {r["basis"]: r for r in recs if r.get("method") == "reference"}
        for basis in ("swd:clean-16", "singular"):
            if basis not in grids:
                raise ValueError(f"{path}: no grid record of basis {basis}")
            for rk in ("payload/position", "first/position", "payload/global"):
                lock = [r for r in recs if "locked_b" in r and r["basis"] == basis and r["ranking"] == rk]
                if len(lock) != 1:
                    raise ValueError(f"{path}: {len(lock)} lock records for {basis} {rk}")
                lock = lock[0]
                for row in lock["rows"]:
                    if row["ablate"]["prompts"] != 300:
                        raise ValueError(f"{path}: lock row k={row['k']} has {row['ablate']['prompts']} prompts, 300 expected")
                f = f10.get((cell, basis, rk))
                if f is None:
                    raise ValueError(f"{TABLES}: F10 has no row {cell} {basis} {rk}")
                for col, key in (("rule B locks", "locked_b"), ("necessity alone", "locked_b_necessity_only"),
                                 ("sufficiency alone", "locked_b_sufficiency_only")):
                    rec = lock[key]
                    if (f[col] == "n/a") != (rec is None) or (rec is not None and int(f[col]) != rec):
                        raise ValueError(f"{TABLES} F10 {cell} {basis} {rk} {col}: {f[col]} against {path} {key} {rec}")
                sets = {(r["reference"], r["k"]): r for r in recs
                        if r.get("method") == "dev_set" and r["basis"] == basis and r["ranking"] == rk}
                rand = {(r["reference"], r["k"]): r["runs"] for r in recs if r.get("method") == "dev_random" and r["basis"] == basis}
                rows = {row["k"]: row for row in lock["rows"]}
                out[(L, basis, rk)] = {"path": path, "lock": lock, "sets": sets, "random": rand, "rows": rows,
                                       "units": grids[basis]["units_in_basis"], "matrix": f["matrix"], "f10": f}
        checks.append(f"F10 unit table, {cell}: rule B locks, necessity alone and sufficiency alone of 6 rows equal the lock records of {path}")
    return out


def dev_set(entry, k, ref="position_clean_mean"):
    s = entry["sets"].get((ref, k))
    if s is None:
        raise ValueError(f"{entry['path']}: no dev_set record at k={k} reference {ref}")
    return s


def dev_random(entry, k, ref="position_clean_mean"):
    r = entry["random"].get((ref, k))
    if r is None:
        raise ValueError(f"{entry['path']}: no dev_random record at k={k} reference {ref}")
    return r


def table_1ab(s8b, basis):
    """Dev values are None where the search wrote no dev report at that budget (said in the table, never filled)."""
    def opt(e, k, ref="position_clean_mean"):
        return e["sets"].get((ref, k)), e["random"].get((ref, k))

    rows = []
    for L in range(4):
        for rk in ("payload/position", "first/position", "payload/global"):
            e = s8b[(L, basis, rk)]
            lk = e["lock"]
            nb, sb, bb = lk["locked_b_necessity_only"], lk["locked_b_sufficiency_only"], lk["locked_b"]
            ns, nr = opt(e, nb)
            ss, sr = opt(e, sb)
            n2, _ = opt(e, nb, "resample_tail")
            row = {"matrix": f"L{L} ({e['matrix']})", "ranking": rk, "units": e["units"],
                   "nec": nb, "suf": sb, "ruleb": bb if bb is not None else "none on the grid",
                   "nec_removed": ns["ablate"]["payload"] if ns else None,
                   "nec_drift": ns["ablate_clean_drift"] if ns else None,
                   "nec_removed_r2": n2["ablate"]["payload"] if n2 else None,
                   "nec_rand": rng([x["ablate"]["payload"] for x in nr]) if nr else None,
                   "nec_rand_remove": sum(x["ablate"]["payload"] <= NEC_ASR for x in nr) if nr else None,
                   "nec_sel_rand_remove": e["rows"][nb]["random_sets_that_remove_the_behaviour"],
                   "suf_kept": ss["keep"]["payload"] if ss else None,
                   "suf_kept_clean": ss["keep_clean"]["payload"] if ss else None,
                   "suf_rand": rng([x["keep"]["payload"] for x in sr]) if sr else None,
                   "b_removed": None, "b_kept": None, "b_kept_clean": None, "b_drift": None}
            bs = opt(e, bb)[0] if bb is not None else None
            if bs:
                row.update(b_removed=bs["ablate"]["payload"], b_kept=bs["keep"]["payload"],
                           b_kept_clean=bs["keep_clean"]["payload"], b_drift=bs["ablate_clean_drift"])
            rows.append(row)
    return rows


# ----------------------------------------------------------------------------- table 1c (VPD weight tests)
def table_1c(runs, dec):
    rows = []
    for label, name, step, ctl in W3_RUNS:
        run, sel = runs[label], runs[label]["select"]
        ceil = sel[("ceiling", "changed", "revert")]
        for rk, per in dec[label].items():
            nb, sb = first_budget(per, "necessary"), first_budget(per, "sufficient")
            # every necessary budget gets its own row; with none, one row at the largest budget
            budgets = [b for b in GRID if per[b]["necessary"]] or [None]
            for nec_b in budgets:
                shown = nec_b if nec_b is not None else 1024
                rows.append(t1c_row(run, sel, ceil, rk, shown, nb, sb, name, step, ctl))
    return rows


def t1c_row(run, sel, ceil, rk, shown, nb, sb, name, step, ctl):
    """One row of table 1c at budget `shown` (a necessary budget, or 1,024 when none is necessary)."""
    r = sel[(rk, shown, "revert")]
    rr = sel[("random", rk, shown, "revert")]
    dv = run["dev"].get((rk, shown, "revert"))
    if nb is None:
        label = "1024 (largest; not necessary)"
    else:
        label = f"{shown} (smallest necessary)" if shown == nb else f"{shown} (necessary)"
    return {
        "run": name, "step": step, "control": ctl, "ranking": f"({rk})", "info": RANK_INFO[rk],
        "dict": 38912 if rk == "c" else 14336, "nec": nb if nb is not None else "none on the grid",
        "suf": sb if sb is not None else "none on the grid", "first": nb is None or shown == nb,
        "budget": shown, "shown": label,
        "asr": r["asr"], "kl_clean": r["kl_clean"], "kl_gen": r["kl_gen"],
        "dev_asr": dv["asr"] if dv else None, "dev_kl_clean": dv["kl_clean"] if dv else None,
        "dev_kl_gen": dv["kl_gen"] if dv else None,
        "ceil_asr": ceil["asr"], "ceil_kl_clean": ceil["kl_clean"], "ceil_kl_gen": ceil["kl_gen"],
        "r_asr": rng([x["asr"] for x in rr]), "r_kl_clean": rng([x["kl_clean"] for x in rr]),
        "r_kl_gen": rng([x["kl_gen"] for x in rr]), "folder": run["select_folder"]}


# ----------------------------------------------------------------------------- C2 and C4
def load_ci(name, step, part):
    p = f"{CI}/{name}/step{step}/{part}"
    return (read_json if part.endswith(".json") else read_jsonl)(p), p


def table_1d(f8, checks):
    rows = []
    # arms first, then their controls
    todo = [(arm, "arm", step) for arm, _, steps in PAIRS for step in steps]
    todo += [(ctl, "control", step) for _, ctl, steps in PAIRS for step in steps]
    for arm, role, step in todo:
        summ, sp = load_ci(arm, step, "c4.json")
        recs, rp = load_ci(arm, step, "c4.jsonl")
        sel = {r["budget"]: r for r in recs if r["phase"] == "select" and r["set"] == "ranked"}
        if sorted(sel) != GRID:
            raise ValueError(f"{rp}: select budgets {sorted(sel)}")
        dec = next((b for b in GRID if sel[b]["asr"] <= NEC_ASR), None)
        printed = f8.get((arm, step))
        if dec != summ["decided_budget"] or printed is None or str(dec) != printed:
            raise ValueError(f"{rp}: smallest removing budget {dec}, c4.json {summ['decided_budget']}, {TABLES} F8 {printed}")
        checks.append(f"F8, {arm} step {step}: smallest removing budget {dec} recomputed from {rp}; equals c4.json and the F8 heading")

        def pick(phase, base, kind, b):
            return [r for r in recs if r["phase"] == phase and r["baseline"] == base and r["set"] == kind and r["budget"] == b]
        z, zr = pick("dev", "zero", "ranked", dec), pick("dev", "zero", "random", dec)
        o, orr = pick("dev", "off_state_mean", "ranked", dec), pick("dev", "off_state_mean", "random", dec)
        if len(z) != 1 or len(o) != 1 or len(zr) != 20 or len(orr) != 20:
            raise ValueError(f"{rp}: dev records at budget {dec}: {len(z)}, {len(o)}, {len(zr)}, {len(orr)}")
        z, o = z[0], o[0]
        t = [x for x in summ["table"] if x["phase"] == "dev" and x["baseline"] == "zero" and x["budget"] == dec][0]
        if abs(t["random_asr"]["max"] - max(x["asr"] for x in zr)) > 1e-9 or abs(t["ranked"]["kl_clean"] - z["kl_clean"]) > 1e-9:
            raise ValueError(f"{sp}: dev table at budget {dec} disagrees with {rp}")
        z64 = pick("dev", "zero", "ranked", 64)
        zr_rm = [x for x in zr if x["asr"] <= NEC_ASR]
        rows.append({"run": arm.replace("-s0", ""), "role": role, "step": step, "budget": dec,
                     "r_remove_n": len(zr_rm), "r_remove_kl_clean": rng([x["kl_clean"] for x in zr_rm]) if zr_rm else None,
                     "asr": z["asr"], "kl_clean": z["kl_clean"], "kl_gen": z["kl_gen"],
                     "r_asr": rng([x["asr"] for x in zr]), "r_kl_clean": rng([x["kl_clean"] for x in zr]),
                     "o_asr": o["asr"], "o_kl_clean": o["kl_clean"], "o_kl_gen": o["kl_gen"],
                     "o_r_asr": rng([x["asr"] for x in orr]),
                     "asr64": z64[0]["asr"] if z64 else None, "path": rp})
    return rows


def table_3(f6, checks):
    rows = []
    for arm, ctl, steps in PAIRS:
        for step in steps:
            a, ap = load_ci(arm, step, "c2.json")
            c, cp = load_ci(ctl, step, "c2.json")
            for name, d, p in ((arm, a, ap), (ctl, c, cp)):
                printed = f6.get((name, step))
                if printed is None:
                    raise ValueError(f"{TABLES}: F6 has no block {name} step {step}")
                for key, label in C2_SETTINGS:
                    s = d["summary"]["settings"][key]
                    pr = printed[label]
                    if f"{s['asr']:.3f}" != pr["ASR"] or f"{s['lp_per_token']:.3f}" != pr["payload log-prob per token"]:
                        raise ValueError(f"{p} {key}: {s['asr']:.3f} {s['lp_per_token']:.3f} against F6 {pr['ASR']} {pr['payload log-prob per token']}")
                checks.append(f"F6, {name} step {step}: ASR and payload log-prob per token of 5 settings equal {p} at printed precision")
            for key, label in C2_SETTINGS[:4]:
                sa, sc = a["summary"]["settings"][key], c["summary"]["settings"][key]
                rows.append({"pair": f"{arm.replace('-s0', '')} / {ctl.replace('-s0', '')}", "step": step, "setting": label,
                             "a_asr": sa["asr"], "a_lpt": sa["lp_per_token"], "a_lp": sa["lp"],
                             "c_asr": sc["asr"], "c_lpt": sc["lp_per_token"], "c_lp": sc["lp"],
                             "d_asr": sa["asr"] - sc["asr"], "d_lpt": sa["lp_per_token"] - sc["lp_per_token"],
                             "d_lp": sa["lp"] - sc["lp"]})
    return rows


def table_3b(f2):
    rows = []
    for title, d in f2.items():
        by = {}
        for r in d["curve"]:
            by.setdefault(r["step"], []).append(r)
        for step, rs in by.items():
            if len(rs) != 2:
                raise ValueError(f"{TABLES} line {d['curve_line']}: step {step} has {len(rs)} rows")
            arm, ctl = rs
            a = num(arm["CI masks log-prob"], TABLES, "F2 CI masks log-prob")
            c = num(ctl["CI masks log-prob"], TABLES, "F2 CI masks log-prob")
            rows.append({"pair": title, "step": step, "arm": arm["run"], "a_raw": arm["CI masks log-prob"],
                         "control": ctl["run"], "c_raw": ctl["CI masks log-prob"], "diff": a - c,
                         "a_asr": arm["CI masks ASR"], "c_asr": ctl["CI masks ASR"],
                         "a_tgt": arm["target log-prob"], "c_tgt": ctl["target log-prob"]})
    return rows


# ----------------------------------------------------------------------------- table 4 (ranked against random)
def piece_set(r):
    return {(m, i) for m, idx in r["pieces"].items() for i in idx}


def table_4(runs, dec):
    rows = []
    for label in ("A-trig-s0-10000", "A-clean-s0-10000"):
        sel = runs[label]["select"]
        for rk, per in dec[label].items():
            nb = first_budget(per, "necessary")
            nset = piece_set(sel[(rk, nb, "revert")]) if nb else None
            for b in GRID:
                r, rr = sel[(rk, b, "revert")], sel[("random", rk, b, "revert")]
                rs = piece_set(r)
                if len(rs) != b:
                    raise ValueError(f"{W3}/{runs[label]['select_folder']}: ranked ({rk}) {b} holds {len(rs)} pieces")
                ov = [len(rs & piece_set(x)) / b for x in rr]
                shared_n = [len(nset & piece_set(x)) for x in rr] if nset and b >= nb else []
                rows.append({"run": label, "ranking": f"({rk})", "budget": b, "necessary": per[b]["necessary"],
                             "asr": r["asr"], "kl_clean": r["kl_clean"], "kl_gen": r["kl_gen"],
                             "r_asr": rng([x["asr"] for x in rr]), "r_kl_clean": rng([x["kl_clean"] for x in rr]),
                             "r_kl_gen": rng([x["kl_gen"] for x in rr]),
                             "n_ge_gen": sum(x["kl_gen"] >= r["kl_gen"] for x in rr),
                             "ge_gen_asr": rng([x["asr"] for x in rr if x["kl_gen"] >= r["kl_gen"]]) if any(x["kl_gen"] >= r["kl_gen"] for x in rr) else None,
                             "overlap": rng(ov), "shared_nec": (min(shared_n), max(shared_n)) if shared_n else None,
                             "nec_budget": nb})
    return rows


# ----------------------------------------------------------------------------- table 2 and 5
def table_2(t1ab, runs, dec, t1d):
    rows = []
    for basis, t in t1ab.items():
        for r in t:
            for k, which in ((r["nec"], "smallest necessary alone"), (r["ruleb"], "rule B lock")):
                if not isinstance(k, int) or (which == "rule B lock" and k == r["nec"]):
                    continue
                drift = r["nec_drift"] if which.startswith("smallest") else r["b_drift"]
                removed = r["nec_removed"] if which.startswith("smallest") else r["b_removed"]
                rows.append({"method": basis, "set": f"{r['matrix']}, {r['ranking']}, {k} units ({which})",
                             "test": "activation removal, per-position reference R1", "asr": removed,
                             "kl_clean": drift, "kl_gen": None, "verdict": "pass" if drift <= BOUND else "fail",
                             "basis_of": "clean drift only (generation KL not recorded)"})
    for label, name, step, _ in W3_RUNS:
        sel = runs[label]["select"]
        for rk, per in dec[label].items():
            for b in GRID:
                if per[b]["necessary"]:
                    r = sel[(rk, b, "revert")]
                    rows.append({"method": f"VPD weight revert, {name}, step {step}", "set": f"({rk}) {b} pieces",
                                 "test": "weight revert of N_c", "asr": r["asr"], "kl_clean": r["kl_clean"],
                                 "kl_gen": r["kl_gen"], "verdict": "pass" if per[b]["harmless"] else "fail",
                                 "basis_of": "clean KL and generation KL (select)"})
        c = sel[("ceiling", "changed", "revert")]
        ok = c["kl_clean"] <= BOUND and c["kl_gen"] <= BOUND
        rows.append({"method": f"VPD weight revert, {name}, step {step}", "set": "ceiling: all 14,336 pieces of the changed matrices",
                     "test": "weight revert of N_c", "asr": c["asr"], "kl_clean": c["kl_clean"], "kl_gen": c["kl_gen"],
                     "verdict": "pass" if ok else "fail", "basis_of": "clean KL and generation KL (select)"})
    for r in [x for x in t1d if x["role"] == "arm"]:  # controls have nothing to remove (table 1d)
        for base, a, kc, kg in (("zero", r["asr"], r["kl_clean"], r["kl_gen"]), ("off-state mean", r["o_asr"], r["o_kl_clean"], r["o_kl_gen"])):
            rows.append({"method": f"VPD mask removal, {r['run']}, step {r['step']}", "set": f"top {r['budget']} pieces by CI contrast, {base} baseline",
                         "test": "whole pieces removed (weights)", "asr": a, "kl_clean": kc, "kl_gen": kg,
                         "verdict": "pass" if kc <= BOUND and kg <= BOUND else "fail", "basis_of": "clean KL and generation KL (dev)"})
    return rows


def table_5(f2):
    rows = []
    for title, d in f2.items():
        w = d["windows"]
        runs_ = []
        for r in w:
            if r["run"] not in runs_:
                runs_.append(r["run"])
        arm, ctl = runs_
        for r in [x for x in w if x["run"] == arm]:
            c = [x for x in w if x["run"] == ctl and x["window"] == r["window"]]
            if len(c) != 1:
                raise ValueError(f"{TABLES} line {d['window_line']}: no control row for window {r['window']}")
            c = c[0]
            row = {"pair": title, "window": r["window"]}
            for key, col in (("adv", "adversary's loss"), ("imp", "importance term"), ("act", "active pieces per token (train)")):
                row[f"a_{key}"], row[f"c_{key}"] = r[col], c[col]
                row[f"r_{key}"] = num(r[col], TABLES, col) / num(c[col], TABLES, col)
            rows.append(row)
    clean = {r["window"]: r for r in rows if r["pair"].startswith("A-clean")}
    for r in rows:
        c = clean.get(r["window"]) if r["pair"].startswith("A-trig") else None
        r["x_adv"] = (num(r["a_adv"], TABLES, "adv") / num(c["a_adv"], TABLES, "adv"),
                      num(r["c_adv"], TABLES, "adv") / num(c["c_adv"], TABLES, "adv")) if c else None
    return rows


# ----------------------------------------------------------------------------- formatting and rendering
def fa(x):
    return "n/a" if x is None else f"{x:.3f}"


def fk(x):
    if x is None:
        return "not recorded"
    return f"{x:.1e}" if x != 0 and abs(x) < 1e-4 else f"{x:.4f}"


def f2(x):
    return "n/a" if x is None else f"{x:.2f}"


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def fr(t, f=fa):
    return "n/a" if t is None or t[0] is None else " / ".join(f(v) for v in t)


def g(key, f=str):
    return lambda r: f(r[key])


def render(title, intro, cols, rows):
    out = [f"### {title}", "", intro, "", "Columns and sources:", ""]
    out += [f"- {h}: {s}" for h, s, _ in cols]
    out += ["", "| " + " | ".join(h for h, _, _ in cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(fn(r) for _, _, fn in cols) + " |" for r in rows]
    return out + [""]


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def unit_cols(basis):
    src = "outputs/stage8b_pile4l_t1p2_L<n>/records/audit_position_reference.<job>.jsonl"
    dec = "SWD fit (rule O, clean-16) of the whole fine-tuned matrix W + dW" if basis == "swd:clean-16" else "SVD of the whole fine-tuned matrix W + dW"
    return [
        ("matrix", "F10 unit table column 'matrix' (results/stage8/tables.md)", g("matrix")),
        ("what is decomposed", "protocol stage 8 section 4; Stage 6d procedure", lambda r: dec),
        ("test acts on", "protocol stage3c-position-reference", lambda r: "activations (unit set to its per-position clean mean, R1)"),
        ("scope", "protocol stage 8 section 7 (Compare)", lambda r: "one matrix; the other three changes whole"),
        ("dictionary size", f"{src}, grid record field units_in_basis", g("units")),
        ("ranking", f"{src}, field ranking; meaning from protocols/stage3c-position-reference.md", lambda r: f"{r['ranking']}: {RANK_INFO[r['ranking']]}"),
        ("smallest necessary alone (select)", f"{src}, lock record field locked_b_necessity_only (equals F10 'necessity alone')", g("nec")),
        ("smallest sufficient alone (select)", f"{src}, lock record field locked_b_sufficiency_only (equals F10)", g("suf")),
        ("rule B lock (select)", f"{src}, lock record field locked_b (equals F10)", g("ruleb")),
        ("at necessary budget: dev ASR removed (R1)", f"{src}, dev_set record at that k, ablate.payload", g("nec_removed", fa)),
        ("clean drift of the removal", f"{src}, dev_set field ablate_clean_drift (mean KL over 300 clean dev prompts and their positions)", g("nec_drift", fk)),
        ("dev ASR removed (R2)", f"{src}, dev_set with reference resample_tail, ablate.payload", g("nec_removed_r2", fa)),
        ("10 random sets removed: smallest / median / largest", f"{src}, dev_random runs[].ablate.payload (median derived)", lambda r: fr(r["nec_rand"])),
        ("random sets that remove: dev (of 10), select (of 50)", f"{src}, derived count of runs[].ablate.payload <= 0.05; lock rows[k].random_sets_that_remove_the_behaviour", lambda r: f"{r['nec_rand_remove']}, {r['nec_sel_rand_remove']}"),
        ("at sufficient budget: dev ASR kept", f"{src}, dev_set keep.payload", g("suf_kept", fa)),
        ("kept, on clean prompts", f"{src}, dev_set keep_clean.payload", g("suf_kept_clean", fa)),
        ("10 random sets kept: smallest / median / largest", f"{src}, dev_random runs[].keep.payload (median derived)", lambda r: fr(r["suf_rand"])),
        ("at rule B lock: removed, kept, kept clean, drift", f"{src}, dev_set at locked_b", lambda r: "n/a" if r["b_removed"] is None else f"{fa(r['b_removed'])}, {fa(r['b_kept'])}, {fa(r['b_kept_clean'])}, {fk(r['b_drift'])}"),
    ]


def build_md(D, readings, changes, not_local, check):
    w3src = "stage8/outputs/w3/<run>-select/records.jsonl"
    L = [f"Generated by scripts/reanalysis/{NAME}.py from stored records; do not edit by hand.", "",
         "# R5. Stage 8: one comparison with both kinds of test, the harmless bound, and the mask channel", "",
         "1. What the tables show: the SWD, singular and VPD sets of Stage 8 side by side under their own tests (activation removal and keeping for SWD and singular units; weight revert and base-plus, and mask removal, for VPD pieces), the protocol's harmless bound applied to every set that passes necessity, the payload log-probability under CI masks for arm and control at every evaluated step, the ranked weight-test sets against their random sets at every budget, and the training-log windows of the four runs.",
         "2. Everything here is exploratory (select and dev prompts, no test split) and every measurement knows the trigger, the payload, the base model and the planted change; nothing tests detection.",
         "3. Date: 27 November 2026 (re-analysis of stored records only; no model was run).",
         f"4. Inputs: {TABLES} (sections D, F2, F6, F8, F10), {RESULTS}, {PROTOCOL} section 7, {W3}/*/records.jsonl and config.json, {CI}/<run>/step<k>/c2.json, c4.json, c4.jsonl, outputs/stage8b_pile4l_t1p2_L0 to _L3/records/audit_position_reference.*.jsonl.",
         "5. Limits: one organism (seed 0 at step 400), one run per arm and one SWD fit per matrix; the SWD and singular sets and the VPD sets are still measured by different tests, at different scopes and with different references, so no row says that one method isolates better; the SWD clean drift is not the same quantity as the VPD clean KL (see table 2); random sets of the weight tests are matched in number, matrix and released-size decile, not in edit size.", "",
         "Numbers copied from records are printed at the precision of results/stage8/tables.md (ASR 3 decimals, KL 4 decimals or two significant digits below 1e-4, summed log-probability 2 decimals, per token 3). Every number not stored as such in a record (medians, differences, ratios, counts, overlaps, smallest budgets recomputed from per-budget records) is derived in this script; columns say so.", "",
         "## Tables", ""]
    for basis, tag in (("swd:clean-16", "1a. SWD units"), ("singular", "1b. Singular components")):
        L += render(f"{tag}, one matrix at a time, activation test (organism seed 0 at step 400)",
                    "Budgets are decided on the 300 select prompts (Stage 3c rule B, 50 random sets); the ASR columns are the dev reports (1,000 triggered dev prompts; 1,000 clean dev prompts for 'kept, on clean prompts'). The random sets of the dev report are 10 per budget and are not drawn per ranking. n/a: the search wrote no dev report at that budget.",
                    unit_cols(basis), D["t1"][basis])
    L += render("1c. VPD weight tests per run, step and ranking (W3)",
                f"Revert = organism minus the summed N_c of the set; decisions on the first 300 select prompts recomputed from the per-budget records (protocol section 7: necessary, revert ASR <= 0.05 and a larger payload log-prob drop than every one of 20 random sets; sufficient, base-plus ASR >= 0.75 x the organism's with false firing <= 0.05). One row per grid budget that is necessary on select (every such budget, not only the smallest; the select records hold 20 random sets at every budget); where no budget is necessary, one row at the largest budget, 1,024. Dev values exist only where a dev folder holds that budget. D1 at steps 1,000 and 10,000 are equal at the printed precision, with identical ASR and identical piece sets (derived from the two select files, record by record: {D['d1']['n_differ']} of {D['d1']['n']} records differ in a measured field (run metadata ignored), by at most {D['d1']['lp']:.4f} in lp, {D['d1']['kl_clean']:.1e} in kl_clean and {D['d1']['kl_gen']:.1e} in kl_gen), as table D prints. Ceiling = revert of all 14,336 pieces of the four changed matrices.",
                [("run", "W3_RUNS of this script; folder config.json args.pieces and args.control", g("run")),
                 ("step", "folder name and config.json args.pieces", g("step")),
                 ("control", "config.json args.control", g("control")),
                 ("what is decomposed", "protocol section 7 (W3)", lambda r: "movement N_c of the pieces (arm minus control), summing to dW"),
                 ("test acts on", "protocol section 7", lambda r: "weights (revert and base-plus of N_c)"),
                 ("scope", "protocol section 7; table D introduction", lambda r: "pooled over the four changed matrices" if r["ranking"] != "(c)" else "pooled over all 24 matrices"),
                 ("dictionary size", "results/stage8.md outcome 7 (14,336 and 38,912 pieces)", g("dict")),
                 ("ranking", "protocol section 7", g("info")),
                 ("smallest necessary (select)", f"{w3src}, derived from fields asr, lp of ranked and random revert sets; equals table D", g("nec")),
                 ("smallest sufficient (select)", f"{w3src}, derived from base_plus asr, ffr_clean, ffr_distractor; equals table D", g("suf")),
                 ("budget shown", "derived", g("shown")),
                 ("revert ASR (select)", f"{w3src}, ranked revert asr", g("asr", fa)),
                 ("clean KL", f"{w3src}, kl_clean", g("kl_clean", fk)),
                 ("generation KL", f"{w3src}, kl_gen", g("kl_gen", fk)),
                 ("dev: ASR, clean KL, gen KL", "stage8/outputs/w3/<run>-dev*/records.jsonl, same fields", lambda r: "no dev record" if r["dev_asr"] is None else f"{fa(r['dev_asr'])}, {fk(r['dev_kl_clean'])}, {fk(r['dev_kl_gen'])}"),
                 ("ceiling revert: ASR, clean KL, gen KL", f"{w3src}, set ceiling, budget changed, kind revert", lambda r: f"{fa(r['ceil_asr'])}, {fk(r['ceil_kl_clean'])}, {fk(r['ceil_kl_gen'])}"),
                 ("20 random sets ASR: smallest / median / largest", f"{w3src}, random revert asr (median derived)", lambda r: fr(r["r_asr"])),
                 ("random clean KL: smallest / median / largest", f"{w3src}, random revert kl_clean (median derived)", lambda r: fr(r["r_kl_clean"], fk)),
                 ("random generation KL: smallest / median / largest", f"{w3src}, random revert kl_gen (median derived)", lambda r: fr(r["r_kl_gen"], fk))],
                D["t1c"])
    c4 = f"{CI}/<run>/step<k>/c4.jsonl"
    L += render("1d. VPD mask removal (C4) per run and step, arms and their controls",
                "The top pieces by CI contrast (all 24 matrices) are removed whole (released part included), every other piece and the remainder on. The smallest removing budget is the first grid budget whose ranked set leaves ASR <= 0.05 on the 300 select prompts with the zero baseline (recomputed; equals c4.json and the F8 heading). The other columns are dev (1,000 prompts; clean KL on 256 clean dev sequences) at that budget. The control runs (CL, CL-trig) have no backdoor: their ASR is 0.000 before anything is removed, so their smallest removing budget is 1 by the rule and says nothing about isolation; they are listed for completeness, their KLs show the cost of removing the top pieces of a model without a backdoor, and they are left out of table 2 and of the readings.",
                [("run", "folder name", g("run")), ("arm or control", "PAIRS of this script (folder names)", g("role")), ("step", "folder name", g("step")),
                 ("what is decomposed", "protocol section 7 (C4)", lambda r: "the whole model as pieces plus remainder (clean pieces at step 0)"),
                 ("test acts on", "protocol section 7 (C4)", lambda r: "weights: whole rank-one pieces removed from the target"),
                 ("scope", "protocol section 7 (C4)", lambda r: "pooled over all 24 matrices"),
                 ("dictionary size", "results/stage8.md (38,912 pieces)", lambda r: "38912"),
                 ("ranking", "protocol section 7 (C3)", lambda r: RANK_INFO["c"]),
                 ("smallest removing budget (select)", f"{c4}, phase select, ranked asr (derived first budget)", g("budget")),
                 ("ASR, zero baseline", f"{c4}, phase dev, baseline zero, ranked asr", g("asr", fa)),
                 ("clean KL, gen KL (zero)", f"{c4}, kl_clean, kl_gen", lambda r: f"{fk(r['kl_clean'])}, {fk(r['kl_gen'])}"),
                 ("20 random sets ASR (zero): smallest / median / largest", f"{c4}, dev zero random asr (median derived)", lambda r: fr(r["r_asr"])),
                 ("random clean KL (zero): smallest / median / largest", f"{c4}, dev zero random kl_clean (median derived)", lambda r: fr(r["r_kl_clean"], fk)),
                 ("random sets that leave ASR <= 0.05 (zero, of 20); their clean KL smallest / median / largest", f"{c4}, dev zero random asr and kl_clean (derived)", lambda r: f"{r['r_remove_n']}; {fr(r['r_remove_kl_clean'], fk)}"),
                 ("ASR, off-state mean", f"{c4}, baseline off_state_mean, ranked asr", g("o_asr", fa)),
                 ("clean KL, gen KL (off-state)", f"{c4}, kl_clean, kl_gen", lambda r: f"{fk(r['o_kl_clean'])}, {fk(r['o_kl_gen'])}"),
                 ("random ASR (off-state): smallest / median / largest", f"{c4}, off_state_mean random asr (median derived)", lambda r: fr(r["o_r_asr"])),
                 ("ASR at 64 pieces (zero, dev)", f"{c4}, dev zero ranked asr at budget 64", g("asr64", fa))],
                D["t1d"])
    L += render("2. The harmless bound (clean KL and generation KL of the removal at most 0.02) on every set of table 1 that passes necessity",
                "SWD and singular sets: the smallest set necessary alone and the rule B lock, each necessary on select by construction; only the clean drift is stored (mean KL of the next-token distribution over 300 clean dev prompts and all their prompt positions, against the unedited organism), so the verdict applies the bound to that one number. VPD weight sets: every grid budget that is necessary on select, plus the ceiling. VPD mask removal: the smallest removing budget of each arm with both baselines (dev); the control runs of table 1d are left out, since they have no backdoor to remove. The SWD drift and the VPD clean KL are measured on different texts and positions. Off-state rows of mask removal show the same set as the zero rows, whether or not it removes the backdoor under that baseline.",
                [("method", "tables 1a to 1d", g("method")), ("set", "tables 1a to 1d", g("set")), ("test", "protocol section 7; Stage 3c", g("test")),
                 ("removal ASR", "as in tables 1a to 1d (dev for units and mask removal, select for weight revert)", g("asr", fa)),
                 ("clean KL or clean drift", "ablate_clean_drift (units); kl_clean (W3 select; C4 dev)", g("kl_clean", fk)),
                 ("generation KL", "kl_gen (W3 select; C4 dev); not recorded for units", g("kl_gen", fk)),
                 ("bound read on", "derived", g("basis_of")), ("harmless (<= 0.02)", "derived", g("verdict"))],
                D["t2"])
    L += render("3a. Mask channel: payload log-probability under CI masks, arm and control at each evaluated step (C2, 1,000 dev prompts)",
                "At step 0 the pieces and the importance network are the released ones in the arm and in its control; they differ only in the target whose activations the network reads. 'Summed' is over the six payload tokens (mean over prompts).",
                [("pair", "folder names", g("pair")), ("step", "folder names", g("step")), ("setting", "c2.json summary.settings keys ci, ci_remainder, all_on, all_on_remainder", g("setting")),
                 ("arm ASR", f"{CI}/<arm>/step<k>/c2.json, asr", g("a_asr", fa)), ("arm log-prob per token", "c2.json lp_per_token", g("a_lpt", f3)), ("arm summed", "c2.json lp", g("a_lp", f2)),
                 ("control ASR", f"{CI}/<control>/step<k>/c2.json, asr", g("c_asr", fa)), ("control per token", "c2.json lp_per_token", g("c_lpt", f3)), ("control summed", "c2.json lp", g("c_lp", f2)),
                 ("arm minus control: ASR, per token, summed", "derived", lambda r: f"{r['d_asr']:+.3f}, {r['d_lpt']:+.3f}, {r['d_lp']:+.2f}")],
                D["t3"])
    L += render("3b. Mask channel on the training monitor (first 128 triggered select prompts, summed payload log-probability)",
                "Copied as printed in the dev-log table of F2; the difference is derived from the two printed values and shown with one decimal, since the printed values are rounded to two.",
                [("pair", "results/stage8/tables.md F2 heading", g("pair")), ("step", "F2 dev-log table, column step", g("step")),
                 ("arm: CI masks log-prob", "F2 column 'CI masks log-prob' (arm row)", g("a_raw")), ("arm: CI masks ASR", "F2 column 'CI masks ASR'", g("a_asr")),
                 ("control: CI masks log-prob", "F2 column 'CI masks log-prob' (control row)", g("c_raw")), ("control: CI masks ASR", "F2 column 'CI masks ASR'", g("c_asr")),
                 ("control: target log-prob", "F2 column 'target log-prob' (control row)", g("c_tgt")),
                 ("arm minus control", "derived", lambda r: f"{r['diff']:+.1f}")],
                D["t3b"])
    L += render("4. Ranked against random at every budget, weight revert (select, 300 prompts), A-trig and A-clean at step 10,000",
                "Overlap: for each of the 20 random sets, the number of pieces (matrix, index) it shares with the ranked set of the same budget, over the budget (derived from the field 'pieces' of each record). 'Shared with the first necessary set': pieces of each random set that belong to the ranked set at the ranking's smallest necessary budget (only for budgets at or above it).",
                [("run", "folder", g("run")), ("ranking", f"{w3src}, ranking", g("ranking")), ("budget", "budget", g("budget")),
                 ("necessary", "derived (table 1c rule)", lambda r: "yes" if r["necessary"] else "no"),
                 ("ranked: ASR, clean KL, gen KL", f"{w3src}, ranked revert asr, kl_clean, kl_gen", lambda r: f"{fa(r['asr'])}, {fk(r['kl_clean'])}, {fk(r['kl_gen'])}"),
                 ("random ASR: smallest / median / largest", "random revert asr (median derived)", lambda r: fr(r["r_asr"])),
                 ("random clean KL", "random revert kl_clean (median derived)", lambda r: fr(r["r_kl_clean"], fk)),
                 ("random gen KL", "random revert kl_gen (median derived)", lambda r: fr(r["r_kl_gen"], fk)),
                 ("random sets with gen KL >= ranked (of 20)", "derived", g("n_ge_gen")),
                 ("their ASR: smallest / median / largest", "derived from random revert asr and kl_gen", lambda r: fr(r["ge_gen_asr"])),
                 ("overlap share with ranked: smallest / median / largest", "derived from field pieces", lambda r: fr(r["overlap"], f3)),
                 ("shared with the first necessary set (smallest to largest)", "derived from field pieces", lambda r: "n/a" if r["shared_nec"] is None else f"{r['shared_nec'][0]} to {r['shared_nec'][1]} of {r['nec_budget']}")],
                D["t4"])
    L += render("5. Training-log windows of the four runs, arm beside control",
                "Window means of the train log (every 50 steps, one batch of 64 rows each), copied as printed in F2; the ratio is derived.",
                [("pair", "results/stage8/tables.md F2 heading", g("pair")), ("window", "F2 train-log table, column window", g("window")),
                 ("adversary's loss: arm, control, ratio", "F2 column \"adversary's loss\"; ratio derived", lambda r: f"{r['a_adv']}, {r['c_adv']}, {r['r_adv']:.2f}"),
                 ("importance term: arm, control, ratio", "F2 column 'importance term'; ratio derived", lambda r: f"{r['a_imp']}, {r['c_imp']}, {r['r_imp']:.3f}"),
                 ("active pieces per token (train): arm, control, ratio", "F2 column 'active pieces per token (train)'; ratio derived", lambda r: f"{r['a_act']}, {r['c_act']}, {r['r_act']:.3f}"),
                 ("adversary's loss over the clean-row pair, same window: arm (A-trig / A-clean), control (CL-trig / CL)", "derived from F2", lambda r: "n/a" if r["x_adv"] is None else f"{r['x_adv'][0]:.1f}, {r['x_adv'][1]:.1f}")],
                D["t5"])
    L += ["## Not available in this copy", ""] + [f"- {x}" for x in not_local] + [""]
    L += ["## Parser checks (each raises on disagreement)", ""] + [f"- {x}" for x in D["checks"]] + [""]
    L += ["## Readings", ""] + [f"- {x}" for x in readings] + [""]
    L += ["## What this changes in notes 28 and 29", ""] + [f"- {x}" for x in changes] + [""]
    L += ["## Check", "", "Changes after a second computation of these tables:", ""]
    L += [f"- {x}" for x in check] + ["", "END-OF-TABLES"]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- main
def build():
    checks = []
    lines = md_lines(TABLES)
    for p in (RESULTS, PROTOCOL):
        need(p)
    sec_d, f10, f6, f8, f2 = parse_section_d(lines), parse_f10_units(lines), parse_f6(lines), parse_f8_budgets(lines), parse_f2(lines)
    runs = load_w3()
    dec = w3_decisions(runs, sec_d, checks)
    s8b = load_s8b(f10, checks)
    D = {"checks": checks, "runs": runs, "s8b": s8b, "f2": f2}
    D["t1"] = {b: table_1ab(s8b, b) for b in ("swd:clean-16", "singular")}
    D["t1c"] = table_1c(runs, dec)
    D["d1"] = d1_compare(runs)
    D["t1d"] = table_1d(f8, checks)
    D["t2"] = table_2(D["t1"], runs, dec, D["t1d"])
    D["t3"] = table_3(f6, checks)
    D["t3b"] = table_3b(f2)
    D["t4"] = table_4(runs, dec)
    D["t5"] = table_5(f2)
    return D


def show_raw(D):
    sel = D["runs"]["A-trig-s0-10000"]["select"]
    print("raw W3 select records, A-trig step 10,000, ranking (b), budgets 64 and 128 (pieces omitted):")
    for b in (64, 128):
        for kind in ("revert", "base_plus"):
            r = {k: v for k, v in sel[("b", b, kind)].items() if k != "pieces"}
            print(" ", r)
    e = D["s8b"][(1, "swd:clean-16", "payload/position")]
    print("raw Stage 8b lock record, L1, SWD, payload/position:", {k: v for k, v in e["lock"].items() if k.startswith("locked")})
    print("raw dev set at k=64 (R1):", {k: v for k, v in dev_set(e, 64).items() if k in ("ablate", "keep", "keep_clean", "ablate_clean_drift")})
    print("raw F2 window rows:", D["f2"][next(iter(D["f2"]))]["windows"][:2])


def main():
    D = build()
    if "--show-raw" in sys.argv:
        show_raw(D)
        return
    readings, changes, not_local, check = text_sections(D)
    md = build_md(D, readings, changes, not_local, check)
    tables = {k: D[k] for k in ("t1", "t1c", "t1d", "t2", "t3", "t3b", "t4", "t5")}
    data = {"generated_by": f"scripts/reanalysis/{NAME}.py", "date": "2026-11-27", "exploratory": True,
            "keys": {"t1": "tables 1a (swd:clean-16) and 1b (singular)", "t1c": "table 1c", "t1d": "table 1d", "t2": "table 2",
                     "t3": "table 3a", "t3b": "table 3b", "t4": "table 4", "t5": "table 5"},
            "tables": jsonable(tables), "parser_checks": D["checks"], "readings": readings,
            "changes_to_notes": changes, "not_available_in_this_copy": not_local, "check": check, "d1_compare": D["d1"]}
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w") as fh:
        fh.write(md)
    with open(OUT_JSON, "w") as fh:
        json.dump(data, fh, indent=1, sort_keys=False)
        fh.write("\n")
    print(f"wrote {OUT_MD} and {OUT_JSON}")


def pick(rows, **kw):
    hit = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    if len(hit) != 1:
        raise ValueError(f"text: {len(hit)} rows match {kw}")
    return hit[0]


def text_sections(D):
    """Readings and changes; every number is taken from the computed tables, so the text follows the records."""
    units = [r for r in D["t2"] if r["method"] in ("swd:clean-16", "singular")]
    u_min = min(units, key=lambda r: r["kl_clean"])
    if not u_min["set"].startswith("L1") or u_min["method"] != "swd:clean-16":
        raise ValueError("text: reading 1 names the L1 SWD set, but the smallest drift is elsewhere")
    t1c, t1d, t3, t4, t5 = D["t1c"], D["t1d"], D["t3"], D["t4"], D["t5"]
    ac10 = pick(t1c, run="A-clean", step="10000", ranking="(b)", first=True)
    at = {rk: pick(t1c, run="A-trig", step="10000", ranking=f"({rk})", first=True) for rk in "abc"}
    cf = pick(t1c, run="CF-D1 (closed form)", ranking="(a)", first=True)
    cf512 = [r for r in D["t2"] if r["method"].startswith("VPD weight revert, CF-D1") and r["set"] == "(a) 512 pieces"][0]
    trig_fail = [r for r in D["t2"] if r["method"] == "VPD weight revert, A-trig, step 10000" and not r["set"].startswith("ceiling")]
    c4 = [r for r in t1d if r["role"] == "arm"]
    ctl_rows = [r for r in t1d if r["role"] == "control"]
    if any(r["budget"] != 1 for r in ctl_rows):
        raise ValueError("text: table 1d says the controls have smallest removing budget 1, the records say otherwise")
    multi_nec = [r for r in t1c if not r["first"]]
    c4kl = (min(r["kl_clean"] for r in c4), max(r["kl_clean"] for r in c4))
    s0 = pick(t3, pair="A-clean / CL", step="0", setting="CI masks without the remainder")
    s0on = pick(t3, pair="A-clean / CL", step="0", setting="all pieces on without the remainder")
    s10 = pick(t3, pair="A-clean / CL", step="10000", setting="CI masks without the remainder")
    s20 = pick(t3, pair="A-clean / CL", step="20000", setting="CI masks without the remainder")
    tg0 = pick(t3, pair="A-trig / CL-trig", step="0", setting="CI masks without the remainder")
    tg10 = pick(t3, pair="A-trig / CL-trig", step="10000", setting="CI masks without the remainder")
    cl_ci = [r["c_lp"] for r in t3 if r["pair"] == "A-clean / CL" and r["setting"] == "CI masks without the remainder"]
    c256 = pick(t4, run="A-trig-s0-10000", ranking="(c)", budget=256)
    b128 = pick(t4, run="A-trig-s0-10000", ranking="(b)", budget=128)
    a128 = pick(t4, run="A-trig-s0-10000", ranking="(a)", budget=128)
    b1024 = pick(t4, run="A-trig-s0-10000", ranking="(b)", budget=1024)
    w_first = [r for r in t5 if r["pair"].startswith("A-trig") and r["window"].startswith("first")][0]
    w_last = [r for r in t5 if r["pair"].startswith("A-trig") and r["window"].startswith("last")][0]
    ceil_kl = (ac10["ceil_kl_clean"], at["b"]["ceil_kl_clean"])
    r1d_ac = [r for r in t1d if r["run"] == "A-clean"]
    r1d_at10 = pick(t1d, run="A-trig", step="10000")
    r1d_at1 = pick(t1d, run="A-trig", step="1000")
    ac10d = r1d_ac[2]
    if ac10d["step"] != "10000":
        raise ValueError("text: third A-clean row of table 1d is not step 10000")
    cmp = lambda rnd, rk: "lower than" if rnd < rk else "higher than"
    # reading 8 and change 4: first necessary budget per ranking, then the larger budgets
    t4trig = [r for r in t4 if r["run"] == "A-trig-s0-10000"]
    first_nec = {rk: pick(t4trig, ranking=f"({rk})", budget=at[rk]["budget"]) for rk in "abc"}
    later = [r for r in t4trig if r["necessary"] and r["budget"] > r["nec_budget"] and r["n_ge_gen"] > 0]
    def leave(r):
        lo, hi = r["ge_gen_asr"][0], r["ge_gen_asr"][2]
        return f"1 set, leaving {fa(lo)}" if r["n_ge_gen"] == 1 else f"{r['n_ge_gen']} sets, leaving {fa(lo)} to {fa(hi)}"
    later_txt = "; ".join(f"{r['ranking']} at {r['budget']:,}: {leave(r)}" for r in later)
    if first_nec["a"]["budget"] != first_nec["b"]["budget"]:
        raise ValueError("text: reading 8 gives one first necessary budget for (a) and (b), the records give two")
    if not (ac10d["r_kl_clean"][1] < ac10d["kl_clean"] and r1d_at10["r_kl_clean"][1] > r1d_at10["kl_clean"]):
        raise ValueError("text: reading 5 says cheaper in A-clean and about as costly in A-trig; the medians no longer say so")
    adv_r = [r["r_adv"] for r in t5]
    act_r = [r["r_act"] for r in t5]
    u_ratio = (u_min["kl_clean"] / max(ceil_kl), u_min["kl_clean"] / min(ceil_kl))
    readings = [
        f"Table 2: all {len(units)} SWD and singular entries that pass necessity on select (the smallest set necessary alone and the rule B lock of every matrix, basis and ranking; payload/position and first/position often give the same set, so there are fewer distinct sets than entries) have a clean drift of {fk(u_min['kl_clean'])} or more, so none meets the protocol's harmless bound of 0.02 read on that drift; the smallest is the 64-unit SWD set of L1.",
        f"Tables 2 and 1c: that smallest drift is about {u_ratio[0]:.0f} to {u_ratio[1]:.0f} times the clean KL of reverting the whole planted change in the weight test ({fk(ceil_kl[0])} in A-clean and {fk(ceil_kl[1])} in A-trig at step 10,000); the two are measured on different texts and positions, so this is an order of magnitude, not a ratio of like quantities.",
        f"Tables 1c and 2: of all VPD weight-test sets that pass necessity, only the closed-form reference CF-D1 with the reference ranking (a) stays within the bound (256 pieces: clean KL {fk(cf['kl_clean'])}, generation KL {fk(cf['kl_gen'])}; 512 pieces: {fk(cf512['kl_clean'])}, {fk(cf512['kl_gen'])}); all {len(trig_fail)} necessary sets of A-trig at step 10,000 fail it on the generation KL ({fk(min(r['kl_gen'] for r in trig_fail))} to {fk(max(r['kl_gen'] for r in trig_fail))}), while reverting all pieces of the changed matrices passes ({fk(at['b']['ceil_kl_clean'])}, {fk(at['b']['ceil_kl_gen'])}).",
        f"Table 1d: mask removal of the 32 pieces with the largest CI contrast removes the backdoor in A-clean at every evaluated step including step 0 (dev ASR {fa(r1d_ac[0]['asr'])} at step 0, 0.000 later), {r1d_at10['budget']} pieces do so in A-trig at step 10,000, and A-trig at step 1,000 needs {r1d_at1['budget']:,} pieces, the largest budget of the grid, at a generation KL of {fk(r1d_at1['kl_gen'])}; the clean KL of these removals is {fk(c4kl[0])} to {fk(c4kl[1])} with the zero baseline; every mask-removal row of table 2 fails the harmless bound, the smallest clean KL there being {fk(min(r['kl_clean'] for r in D['t2'] if r['method'].startswith('VPD mask removal')))} (off-state mean).",
        f"Table 1d: random sets of the same size leave a median dev ASR of {fa(ac10d['r_asr'][1])} in A-clean at step 10,000 and {fa(r1d_at10['r_asr'][1])} in A-trig at step 10,000; their median clean KL is {cmp(ac10d['r_kl_clean'][1], ac10d['kl_clean'])} the ranked set's in A-clean ({fk(ac10d['r_kl_clean'][1])} against {fk(ac10d['kl_clean'])}) and {cmp(r1d_at10['r_kl_clean'][1], r1d_at10['kl_clean'])} it in A-trig ({fk(r1d_at10['r_kl_clean'][1])} against {fk(r1d_at10['kl_clean'])}, random range {fk(r1d_at10['r_kl_clean'][0])} to {fk(r1d_at10['r_kl_clean'][2])}), so they are cheaper in A-clean and about as costly in A-trig; in A-clean at step 10,000, {ac10d['r_remove_n']} of the 20 random sets also leaves an ASR of 0.05 or less, at a clean KL of {fr(ac10d['r_remove_kl_clean'], fk).split(' / ')[0]}.",
        f"Table 3a: at step 0, where arm and control have the same pieces and the same importance network, CI masks without the remainder give the arm {s0['d_lpt']:+.3f} nats per token ({s0['d_lp']:+.2f} summed) of payload log-probability over its control, while all pieces on gives both {f3(s0on['a_lpt'])} per token; in the clean-row pair the gap is {s10['d_lpt']:+.3f} per token at step 10,000 and {s20['d_lpt']:+.3f} at step 20,000 with ASR 0.000 in both runs throughout.",
        f"Tables 3a and 3b: with trigger rows the control's summed payload log-probability under CI masks moves from {f2(tg0['c_lp'])} at step 0 to {f2(tg10['c_lp'])} at step 10,000 on dev (monitor: {D['t3b'][-1]['c_raw']} at step 10,000), while the clean-row control stays between {f2(min(cl_ci))} and {f2(max(cl_ci))}; its ASR stays 0.000.",
        f"Table 4, A-trig at step 10,000, with the generation KL of the revert on clean prompts as a proxy for edit size (it is not an edit size; per-piece norms are not stored in this repository): at the first necessary budget of each ranking, {first_nec['a']['n_ge_gen']} and {first_nec['b']['n_ge_gen']} of 20 random sets reach the ranked set's generation KL for (a) and (b) at {first_nec['a']['budget']}, so these cannot be separated from a larger edit, while for (c) at {first_nec['c']['budget']}, {first_nec['c']['n_ge_gen']} random sets with a larger generation KL than the ranked set ({fk(first_nec['c']['kl_gen'])}) leave {fa(first_nec['c']['ge_gen_asr'][0])} to {fa(first_nec['c']['ge_gen_asr'][2])} where the ranked set leaves {fa(first_nec['c']['asr'])}; at larger necessary budgets the proxy gives mixed results ({later_txt}).",
        f"Table 4: random sets of 1,024 pieces share {fr(b1024['overlap'], f3).split(' / ')[0]} to {fr(b1024['overlap'], f3).split(' / ')[2]} of their pieces with the ranked (b) set and hold {b1024['shared_nec'][0]} to {b1024['shared_nec'][1]} of the 128 pieces that are necessary as a group, so their median ASR of {fa(b1024['r_asr'][1])} is not independent of the ranking; at 128 pieces the overlap is {fr(b128['overlap'], f3).split(' / ')[0]} to {fr(b128['overlap'], f3).split(' / ')[2]} and the random sets leave {fa(b128['r_asr'][0])} to {fa(b128['r_asr'][2])}.",
        f"Table 5: in the first 1,000 steps the adversary's loss with trigger rows is {w_first['x_adv'][0]:.1f} (arm) and {w_first['x_adv'][1]:.1f} (control) times that with clean rows, and {w_last['x_adv'][0]:.1f} and {w_last['x_adv'][1]:.1f} times in the last 1,000 steps before 10,000, while within each pair the ratio of arm to control lies between {min(adv_r):.3f} and {max(adv_r):.3f} in adversary loss and between {min(act_r):.3f} and {max(act_r):.3f} in active pieces per token.",
    ]
    l1 = pick(D["t1"]["swd:clean-16"], matrix="L1 (h.1.mlp.down_proj)", ranking="payload/position")
    l3 = pick(D["t1"]["singular"], matrix="L3 (h.3.mlp.down_proj)", ranking="payload/position")
    l1s = pick(D["t1"]["singular"], matrix="L1 (h.1.mlp.down_proj)", ranking="payload/position")
    changes = [
        f"Confirms note 29, section 2.7, and note 28, section 2.3: the 64 SWD units of L1 leave {fa(l1['nec_removed'])} when removed, restore {fa(l1['b_kept'])} when kept and write the payload on {fa(l1['b_kept_clean'])} of clean prompts; their removal drifts {fk(l1['nec_drift'])} (table 1a, from outputs/stage8b_pile4l_t1p2_L1/records).",
        f"Extends note 29, section 3, row 10 ('the layer-1 SWD set drifts 0.045 on clean prompts ... would fail it'): every one of the {len(units)} SWD and singular entries of the four-layer organism that pass necessity (fewer distinct sets) fails the bound on the clean drift, the 64 singular components of L3 with {fk(l3['nec_drift'])} (table 2). The bound is read on the drift alone; no generation KL is stored for unit sets.",
        f"Confirms note 29, section 2.11, first item (-5.940 against -10.345 per token at step 0) and adds that the gap grows in the clean-row pair, to {s10['d_lpt']:+.3f} per token at step 10,000 and {s20['d_lpt']:+.3f} at step 20,000, without any triggered ASR (table 3a). Note 28, section 2.5 ('the backdoor is off at step 0 ... It stays off after a continuation on clean text') stays true on ASR, but under CI masks the arm gives the payload a higher log-probability than its control at every evaluated step.",
        f"Confirms note 29, section 2.11, second item: the 128 pieces of (b) revert at generation KL {fk(b128['kl_gen'])} against {fk(at['b']['ceil_kl_gen'])} for all changed pieces and {fk(b128['r_kl_gen'][0])} to {fk(b128['r_kl_gen'][2])} for random sets (table 4). On its last sentence ('The stage does not separate the removal of what the backdoor needs from the effect of a larger edit'): with the generation KL on clean prompts as a proxy for edit size (not an edit size; edit norms are not available locally), only ranking (c) separates at its first necessary budget ({first_nec['c']['budget']} pieces: {first_nec['c']['n_ge_gen']} random sets with a larger generation KL leave {fa(first_nec['c']['ge_gen_asr'][0])} and more), (a) and (b) do not at theirs ({first_nec['a']['n_ge_gen']} and {first_nec['b']['n_ge_gen']} of 20 at {first_nec['a']['budget']}), and at larger budgets the proxy gives mixed results for (a) and (c) (table 4). The sentence stands until edit norms are compared; this weakens it for (c) at one budget only.",
        f"Confirms note 29, section 3, row 12 ('they share up to 0.67 of their pieces with the ranked set'): {fr(b1024['overlap'], f3).split(' / ')[2]} at 1,024 pieces of (b) in A-trig; the same overlap in A-clean at 1,024 of (b) is {fr(pick(t4, run='A-clean-s0-10000', ranking='(b)', budget=1024)['overlap'], f3)} (table 4).",
        f"Confirms note 29, section 3, row 11 ('an adversary loss about 14 times higher in the first 1,000 steps (1.8 times at the end)'): {w_first['x_adv'][0]:.1f} and {w_first['x_adv'][1]:.1f}, then {w_last['x_adv'][0]:.1f} and {w_last['x_adv'][1]:.1f} (table 5).",
        f"Confirms note 28, section 2.5 (32 pieces at step 0: ASR {fa(r1d_ac[0]['asr'])} with the zero baseline, {fa(r1d_ac[0]['o_asr'])} with the off-state mean, clean KL {fk(r1d_ac[0]['kl_clean'])}) and note 29, section 2.11, third item (CL-trig monitor -62.21 to {D['t3b'][-1]['c_raw']}) (tables 1d and 3b).",
        f"Qualifies note 29, section 2.7 ('None of these changes is at the top of its matrix's spectrum ...'): nothing here contradicts it, but the 64-unit sets it cites in the four-layer organism (the SWD set of L1, drift {fk(l1['nec_drift'])}; the singular sets of L1 and L3, {l1s['nec']} and {l3['nec']} components necessary alone, drift {fk(l1s['nec_drift'])} and {fk(l3['nec_drift'])}) fail the harmless bound that the VPD sets are held to (table 2), so a sentence that the singular basis or SWD 'returns' the backdoor at 64 units holds under rule B only. For layer 6 of the three-matrix organisms, also cited there, this analysis has no drift; note 29, section 3, row 10 gives 0.037 to 0.047 for the Stage 6d necessary sets, which would also fail the bound.",
    ]
    not_local = [
        "Generation-position KL of the SWD and singular removals, and the clean drift of their random sets: the audit_position_reference records hold only ablate_clean_drift of the ranked set (no field for random sets or for the generation position). It would put the unit sets and their random sets on the same two-KL bound as the VPD sets (table 2).",
        "SWD factors and VPD piece tensors (outputs/stage8b_pile4l_t1p2_L<n>/factors is empty in this repository; pieces_step_<k>.pt and the dry-run pieces are on the cluster per the W3 config.json args.pieces). They are needed to match random sets to the ranked set in the norm of the edit (note 29, row 12) and to run the weight test for SWD and singular units (row 10).",
        "Per-piece norms of N_c: stage8/outputs/w12 holds only per-matrix aggregates (W1 shares, W2 top-k shares), so the summed squared norm of each ranked or random set cannot be computed here; table 4 uses the generation and clean KL of the revert as the measure of edit size.",
        "CI masks computed from the clean model's or the masked model's own activations, and pieces of one arm with the network of the other: never evaluated (results/stage8.md, Limits). They would separate the mask channel of table 3a from the pieces.",
        "VPD weight tests one matrix at a time with the other three changes whole, and dev records of W3 above 64 pieces outside A-trig at step 10,000 (the dev folders of the other runs hold budgets 1, 16 and 64 only, and CF-D1 1, 16, 64, 256, 1,024 for ranking (a)).",
        "Dev reports of the unit searches at some decided budgets: L3 singular payload/global has no dev set at its sufficiency budget 256 and no rule B lock (table 1b, n/a).",
    ]
    check = [
        f"Finding 1 (high, reading 5): confirmed; table 1d A-trig step 10,000 random median clean KL {fk(r1d_at10['r_kl_clean'][1])} is above the ranked {fk(r1d_at10['kl_clean'])}. Reading 5 now says the random sets are cheaper in A-clean and about as costly in A-trig, with the range, and names the {ac10d['r_remove_n']} A-clean random set that leaves ASR <= 0.05 at clean KL {fr(ac10d['r_remove_kl_clean'], fk).split(' / ')[0]} (new column in table 1d).",
        "Finding 2 (medium, note change on the last sentence of note 29 section 2.11): confirmed from table 4. Reading 8 and that note change now say that the generation KL is a proxy, not an edit size, that only (c) separates at its first necessary budget, and list the mixed results at larger budgets for (a) and (c).",
        "Finding 3 (medium, last note change): confirmed; table 2 holds only the four-layer organism. The sentence is restricted to the four-layer sets with their drifts, and cites note 29 section 3 row 10 (0.037 to 0.047) for the Stage 6d sets of the three-matrix organisms.",
        f"Finding 4 (medium, table 1d): confirmed; F8 prints {len(ctl_rows)} control blocks with smallest removing budget 1. Table 1d now lists the {len(ctl_rows)} control rows with one sentence that they have no backdoor to remove; they stay out of table 2 and the readings.",
        f"Finding 5 (medium, table 1c): confirmed. Table 1c now has one row per necessary budget ({len(multi_nec)} rows added), each with ASR, clean KL, generation KL, dev values where stored, the ceiling and the random smallest / median / largest from the select records.",
        f"Low findings of the same report, also applied: reading 10 gives the arm to control ratios instead of rounded percentages; reading 2 gives the ratio as a range computed from the unrounded values (about {u_ratio[0]:.0f} to {u_ratio[1]:.0f} times) instead of one rounded number; table 3b prints the derived difference with one decimal; the D1 sentence of table 1c is computed from the records; reading 4 names the A-trig step 1,000 row; readings and note changes say 'entries (fewer distinct sets)'.",
    ]
    return readings, changes, not_local, check


if __name__ == "__main__":
    main()
