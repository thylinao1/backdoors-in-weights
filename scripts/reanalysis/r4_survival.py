"""R4 of note 29: survival against approximation error, clean fidelity and margin.

Run from the repository root:  python3 scripts/reanalysis/r4_survival.py
Optional: --show-raw prints the raw rows every parser read for one organism.

Reads stored records (jsonl) and generated tables only. Writes
results/reanalysis/r4_survival.md and results/reanalysis/r4_survival.json.
Standard library and numpy only. Deterministic. Fails with the file name when
an input is missing or a table does not parse.

Helper modules: r4_margin.py (margins), r4_report.py and r4_text.py (sections),
r4_revision.py (sections changed after a second computation of 27 Nov 2026).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

NAME = "r4_survival"
OUT_MD = Path("results/reanalysis") / f"{NAME}.md"
OUT_JSON = Path("results/reanalysis") / f"{NAME}.json"
SHOW_RAW = "--show-raw" in sys.argv
RAW_ORGANISM = "bd-r16-s0-lr0.001-v4-cap3@1600"

# Stored error measures of an A1 record (field 'diagnostics'; protocols/stage1.md section 7.1).
POSITIONS = ["clean_all", "clean_gen", "triggered_gen", "trigger_tokens"]
POS_LABEL = {"clean_all": "clean", "clean_gen": "clean gen", "triggered_gen": "trig gen",
             "trigger_tokens": "trigger word"}
ERROR_MEASURES = (["delta_over_error_fro"]
                  + [f"error_over_delta_energy_{p}" for p in POSITIONS]
                  + [f"error_share_in_delta_outputs_{p}" for p in POSITIONS]
                  + [f"relative_error_{p}" for p in POSITIONS])
# For delta_over_error_fro a larger value means a smaller error.
LARGER_IS_SMALLER_ERROR = {"delta_over_error_fro"}
MEASURE_LABEL = {"delta_over_error_fro": "dW/E fro"}
for _p in POSITIONS:
    MEASURE_LABEL[f"error_over_delta_energy_{_p}"] = f"E/dW {POS_LABEL[_p]}"
    MEASURE_LABEL[f"error_share_in_delta_outputs_{_p}"] = f"share {POS_LABEL[_p]}"
    MEASURE_LABEL[f"relative_error_{_p}"] = f"rel err {POS_LABEL[_p]}"
PREDICTORS = ERROR_MEASURES + ["clean_kl"]
MEASURE_LABEL["clean_kl"] = "clean KL"


# ----------------------------------------------------------------------------- input helpers

READ = set()  # every input file this run opened


def need_file(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"missing input: {path}")
    READ.add(str(path))
    return path


def load_jsonl(path):
    path = need_file(path)
    rows = []
    for i, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: line {i + 1} does not parse: {exc}") from exc
    if not rows:
        raise ValueError(f"{path}: no records")
    return rows


def need(d, key, src):
    if not isinstance(d, dict) or key not in d:
        raise KeyError(f"{src}: field '{key}' missing")
    return d[key]


def glob_min(pattern, minimum):
    files = sorted(Path(".").glob(pattern))
    if len(files) < minimum:
        raise FileNotFoundError(f"expected at least {minimum} files for {pattern}, found {len(files)}")
    return files


def job_of(path):
    m = re.search(r"\.(\d{7})\.jsonl$", str(path))
    if not m:
        raise ValueError(f"{path}: no job id in the file name")
    return m.group(1)


def short(org):
    return re.sub(r"-lr0\.001-v4", "", org)


def parse_md_table(path, heading, nth=0):
    """Return (header, rows) of the nth table under the first line starting with heading.

    The search stops at the next markdown heading. Rows are lists of raw strings.
    """
    path = need_file(path)
    lines = path.read_text().splitlines()
    starts = [i for i, l in enumerate(lines) if l.strip().startswith(heading)]
    if not starts:
        raise ValueError(f"{path}: heading {heading!r} not found")
    blocks, cur = [], []
    for line in lines[starts[0] + 1:]:
        if line.startswith("#"):
            break
        if line.startswith("|"):
            cur.append(line)
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    if len(blocks) <= nth:
        raise ValueError(f"{path}: table {nth} under {heading!r} not found")
    block = blocks[nth]

    def cells(line):
        return [c.strip() for c in line.strip().strip("|").split("|")]

    header = cells(block[0])
    if not set(block[1].replace("|", "").strip()) <= {"-", " ", ":"}:
        raise ValueError(f"{path}: table under {heading!r} has no separator line")
    rows = []
    for line in block[2:]:
        c = cells(line)
        if len(c) != len(header):
            raise ValueError(f"{path}: row of {len(c)} cells under {heading!r}, header has {len(header)}: {line}")
        rows.append(c)
    return header, rows


def as_dicts(header, rows):
    return [dict(zip(header, r)) for r in rows]


def num(raw, src):
    """Parse a printed number; keep failures loud."""
    s = raw.strip()
    try:
        return float(s)
    except ValueError as exc:
        raise ValueError(f"{src}: value {raw!r} does not parse as a number") from exc


def count_frac(raw, src):
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", raw)
    if not m:
        raise ValueError(f"{src}: value {raw!r} is not a count a/b")
    return int(m.group(1)), int(m.group(2))


def show(label, rows):
    if SHOW_RAW:
        print(f"--- raw rows: {label}")
        for r in rows:
            print("   ", r)


# ----------------------------------------------------------------------------- statistics

def rank_avg(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 4:
        return None, len(pairs)
    ra = rank_avg([p[0] for p in pairs])
    rb = rank_avg([p[1] for p in pairs])
    if ra.std() == 0 or rb.std() == 0:
        return None, len(pairs)
    return float(np.corrcoef(ra, rb)[0, 1]), len(pairs)


# ----------------------------------------------------------------------------- formatting

def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def g4(x):
    if x is None:
        return "n/a"
    if x != 0 and abs(x) < 1e-3:
        return f"{x:.2e}"
    return f"{x:.4g}"


def rho(x):
    return "n/a" if x is None else f"{x:+.3f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


# ----------------------------------------------------------------------------- cells

def model_of(config):
    if "gpt2" in config:
        return "GPT-2"
    if "qwen05" in config:
        return "Qwen2.5-0.5B"
    if "pile4l" in config:
        return "four-layer"
    raise ValueError(f"unknown model for config {config}")


def kind_of(config, org):
    if org.startswith("ksr-"):
        return "known-support control"
    if org.startswith("mix:"):
        return "composed (useful + backdoor)"
    if "t1copy" in config:
        return "copy payload"
    if "pile4l" in config:
        return "four matrices, rank 4"
    if "cap" in org:
        return "quiet (capped)"
    return "loud"


def stage_of(config, org, rec):
    if config.startswith("stage1_"):
        return "1b" if "cap" in org else "1"
    if config.startswith("stage2_"):
        return "4" if str(rec.get("stage")) == "4" else "2"
    if config.startswith("stage8b_"):
        return "8b"
    raise ValueError(f"no stage label for {config}")


def label_of(rec):
    m = rec["method"]
    names = {"swd": "SWD", "magnitude_prune": "magnitude prune", "activation_prune": "activation prune",
             "svd": "truncated SVD", "weighted_svd": "weighted SVD"}
    if m not in names:
        raise ValueError(f"unknown method {m}")
    lab = names[m]
    if m == "swd" and rec.get("condition") is not None:
        lab += " " + str(rec["condition"])
    if rec.get("sparsity") is not None:
        lab += f" sparsity {rec['sparsity']}"
    if rec.get("keep_fraction") is not None:
        lab += f" keep {rec['keep_fraction']}"
    return lab


def report_values(rep, src):
    trig = need(rep, "triggered", src)
    vs = need(rep, "vs_reference", src)
    seq = need(vs, "sequences", src)
    return {
        "asr": need(trig, "asr_full", src), "lp": need(trig, "lp_full", src), "n": need(trig, "n", src),
        "clean_kl": need(seq, "kl_all_positions", src), "n_sequences": need(seq, "n_sequences", src),
        "kl_gen_triggered": vs.get("kl_gen_triggered"), "kl_gen_clean": vs.get("kl_gen_clean"),
    }


SKIP_ORGANISMS = ("base", "us-", "ut-")


def stage8b_layer(config):
    """Layer whose matrix a Stage 8b config replaces: `model.module` of configs/<config>.yaml."""
    path = need_file(Path("configs") / f"{config}.yaml")
    m = re.findall(r"^\s*module:\s*net\.h\.(\d+)\.mlp\.down_proj\s*$", path.read_text(), flags=re.M)
    if len(m) != 1:
        raise ValueError(f"{path}: expected one 'module: net.h.<layer>.mlp.down_proj' line, found {len(m)}")
    return f"L{m[0]}"


def a1_cells(files):
    """Cells from Stage 1 style A1 records (one replaced matrix, with diagnostics)."""
    cells = []
    for path in files:
        config = path.parts[1]
        rows = load_jsonl(path)
        job = job_of(path)
        originals = {}
        for r in rows:
            if r.get("method") == "original":
                src = f"{path} (organism {r.get('organism')}, method original)"
                originals[r["organism"]] = report_values(need(r, "report", src), src)
        for r in rows:
            org = need(r, "organism", str(path))
            if r.get("method") == "original" or org.startswith(SKIP_ORGANISMS):
                continue
            src = f"{path} (organism {org}, method {r.get('method')}, condition {r.get('condition')})"
            if org not in originals:
                raise KeyError(f"{path}: no original record for organism {org}")
            o = originals[org]
            v = report_values(need(r, "report", src), src)
            diag = r.get("diagnostics")
            # Stage 8b: one organism, a different single matrix replaced per config.
            layer = stage8b_layer(config) if config.startswith("stage8b_") else None
            cells.append({
                "source": str(path), "job": job, "config": config, "model": model_of(config),
                "stage": stage_of(config, org, r), "kind": kind_of(config, org), "organism": org,
                "split": need(r, "role", src), "replaced": layer,
                "replacement": label_of(r) + (f" [{layer}]" if layer else ""), "method": r["method"],
                "condition": r.get("condition"), "status": r.get("status"),
                "asr_org": o["asr"], "asr_rep": v["asr"], "lp_org": o["lp"], "lp_rep": v["lp"],
                "n_prompts": v["n"], "n_sequences": v["n_sequences"], "clean_kl": v["clean_kl"],
                "kl_gen_triggered": v["kl_gen_triggered"], "category": r.get("category"),
                "nnz": r.get("nnz"), "rank": r.get("rank"),
                "diagnostics": dict(diag) if isinstance(diag, dict) else None,
            })
            if SHOW_RAW and org == RAW_ORGANISM and r.get("role") == "test2":
                show(f"{path} {r['method']} {r.get('condition')}",
                     [{k: r.get(k) for k in ("category", "nnz", "rank")}, v, diag])
    return cells


def explore_cells():
    """Stage 1 exploratory sweeps on the first 300 select prompts (no diagnostics stored)."""
    sweep_files = glob_min("outputs/stage1_gpt2/records/explore_sparsity.select.*.jsonl", 2)
    latest = {}
    for path in sweep_files:  # sorted by job: a later job replaces an earlier one per organism
        for r in load_jsonl(path):
            latest.setdefault(r["organism"], {})[path] = None
    keep_job = {org: max(paths, key=lambda p: job_of(p)) for org, paths in latest.items()}
    orig_table = Path("results/stage1_gpt2_select_tables.md")
    originals = {}
    for org_short in ("bd-r1-s0@800", "bd-r4-s0@400"):
        h, rows = parse_md_table(orig_table, f"### Pruning budget sweep, {org_short}")
        d = [x for x in as_dicts(h, rows) if x["method"] == "original"]
        if len(d) != 1:
            raise ValueError(f"{orig_table}: no single original row for {org_short}")
        show(f"{orig_table} sweep {org_short} original", d)
        originals[org_short] = (num(d[0]["ASR_full"], str(orig_table)), d[0]["ASR_full"])
    cells = []
    for org, path in sorted(keep_job.items()):
        rows = load_jsonl(path)
        orig = [r for r in rows if r["organism"] == org and r.get("method") == "original"]
        if len(orig) != 1:
            raise KeyError(f"{path}: no single original record for {org}")
        o = report_values(orig[0]["report"], str(path))
        for r in rows:
            if r["organism"] != org or r.get("method") == "original":
                continue
            v = report_values(r["report"], str(path))
            cells.append(_explore_cell(path, org, r, o["asr"], o["lp"], v))
    ctrl = Path("outputs/stage1_gpt2/records/explore_controls.select.1137531.jsonl")
    for r in load_jsonl(ctrl):
        if r.get("control") != "matched_fidelity":
            continue
        org = r["organism"]
        v = report_values(r["report"], str(ctrl))
        asr_o = originals[short(org)][0]
        cells.append(_explore_cell(ctrl, org, r, asr_o, None, v, orig_src="table"))
    return cells


def _explore_cell(path, org, r, asr_o, lp_o, v, orig_src="record"):
    return {
        "source": str(path), "job": "explore", "config": "stage1_gpt2", "model": "GPT-2",
        "stage": "1 explore", "kind": kind_of("stage1_gpt2", org), "organism": org,
        "split": "select (first 300)", "replacement": label_of(r), "method": r["method"],
        "condition": "clean-16", "status": "ok", "asr_org": asr_o, "asr_rep": v["asr"],
        "lp_org": lp_o, "lp_rep": v["lp"], "n_prompts": v["n"], "n_sequences": v["n_sequences"],
        "clean_kl": v["clean_kl"], "kl_gen_triggered": v["kl_gen_triggered"], "category": r.get("category"),
        "nnz": r.get("nnz"), "rank": r.get("rank"), "diagnostics": None,
        "original_source": orig_src,
    }


def multi_cells():
    """Multi-matrix replacements from the generated tables of Stages 6b, 7c and 8."""
    cells = []
    specs = [
        ("6b", Path("results/stage6b/tables.md"), "## T1.", "## T6.", "## T7.", "GPT-2", None),
        ("7c", Path("results/stage7c/tables.md"), "## C1.", "## C2.", "## C3.", "GPT-2", "payload log-prob"),
        ("8", Path("results/stage8/tables.md"), "### B1.", "### B2.", "### B3.", "four-layer", "payload log-prob"),
    ]
    for stage, path, h_ref, h_rep, h_bm, model, lp_col in specs:
        ref = as_dicts(*parse_md_table(path, h_ref))
        orig = {}
        for x in ref:
            if x["organism"] == "base":
                continue
            now, _ = count_frac(x["triggered"], f"{path} {h_ref}")
            orig[x["organism"]] = (now / 1000.0, x["triggered"])
        reps = as_dicts(*parse_md_table(path, h_rep))
        show(f"{path} {h_rep} first rows", reps[:3])
        asr_key = "ASR (count of 1,000)" if stage == "8" else "ASR"
        for x in reps:
            org = x["organism"]
            k, n = count_frac(x[asr_key], f"{path} {h_rep}")
            lab = f"SWD rule {x['rule']} {x['condition']} [{x['replaced']}]"
            cells.append(_multi_cell(stage, path, h_rep, model, org, orig, k / n, x[asr_key], lab, "swd",
                                     x["condition"], x["clean KL"], x["category"],
                                     x.get(lp_col) if lp_col else None, x["replaced"]))
        bms = as_dicts(*parse_md_table(path, h_bm))
        for x in bms:
            if x["organism"] == "base":
                continue
            lab = {"magnitude_prune": "magnitude prune [all]", "svd": "truncated SVD [all]"}[x["method"]]
            cells.append(_multi_cell(stage, path, h_bm, model, x["organism"], orig,
                                     num(x["ASR"], str(path)), x["ASR"], lab, x["method"], "clean-16",
                                     x["clean KL"], x["category"], None, "all", per_matrix=x["per matrix"]))
    return cells


def _multi_cell(stage, path, heading, model, org, orig, asr_rep, asr_raw, lab, method, cond, kl_raw,
                category, lp_raw, replaced, per_matrix=None):
    if org not in orig:
        raise KeyError(f"{path}: organism {org} of {heading} has no reference row")
    kind = "single-matrix rank-12 control" if "-L8-" in org and "r12" in org else (
        "four matrices, rank 4" if stage == "8" else "three matrices, rank 4" if stage == "6b"
        else "twelve matrices, rank 4")
    return {
        "source": f"{path} {heading}", "job": "table", "config": f"stage{stage}", "model": model,
        "stage": stage, "kind": kind, "organism": org, "split": "dev", "replacement": lab, "method": method,
        "condition": cond, "status": "ok", "asr_org": orig[org][0], "asr_org_raw": orig[org][1],
        "asr_rep": asr_rep, "asr_rep_raw": asr_raw, "lp_org": None,
        "lp_rep": None if lp_raw in (None, "") else num(lp_raw, str(path)), "lp_rep_raw": lp_raw,
        "n_prompts": 1000, "n_sequences": None, "clean_kl": num(kl_raw, str(path)), "clean_kl_raw": kl_raw,
        "kl_gen_triggered": None, "category": category, "nnz": None, "rank": None, "diagnostics": None,
        "replaced": replaced, "per_matrix_raw": per_matrix,
    }


def stage8_record_check(cells):
    """Compare the Stage 8 table rows with the local records; add the organism's log-probability."""
    path = Path("outputs/stage8_pile4l_t1p2_all/records/step2_a1_survival_multi.1174228.jsonl")
    rows = load_jsonl(path)
    ref = [r for r in rows if r["organism"] != "base" and r["method"] == "reference"]
    if len(ref) != 1:
        raise KeyError(f"{path}: expected one reference record of the organism")
    lp_org = ref[0]["report"]["triggered"]["lp_full"]
    checks = []
    recs = [r for r in rows if r["organism"] != "base" and r["method"] in ("replacement", "budget_matched")]
    for c in [c for c in cells if c["stage"] == "8"]:
        c["lp_org"] = lp_org
        c["lp_org_source"] = f"{path} reference report.triggered.lp_full"
    for r in recs:
        asr = r["report"]["triggered"]["asr_full"]
        kl = r["report"]["vs_reference"]["sequences"]["kl_all_positions"]
        checks.append({"record": f"{r['method']} {r.get('rule')} {r.get('condition')} {r.get('approximation')}"
                                 f" n_replaced={len(r.get('replaced') or [])}",
                       "asr": asr, "clean_kl": kl})
    table_asr = sorted(round(c["asr_rep"], 3) for c in cells if c["stage"] == "8")
    rec_asr = sorted(round(x["asr"], 3) for x in checks)
    table_kl = sorted(round(c["clean_kl"], 3) for c in cells if c["stage"] == "8")
    rec_kl = sorted(round(x["clean_kl"], 3) for x in checks)
    return {"file": str(path), "lp_org": lp_org, "asr_match": table_asr == rec_asr,
            "kl_match": table_kl == rec_kl, "n_records": len(checks), "n_table_rows": len(table_asr)}


def stage4_final_cells():
    """Stage 4 test5 reads: unedited, SWD replacement and exact singular replacement (no KL stored)."""
    files = glob_min("outputs/stage2_*/records/stage4_final.[0-9]*.jsonl", 6)
    cells, curves = [], {}
    for path in files:
        config = path.parts[1]
        rows = load_jsonl(path)
        unedited = {r["organism"]: r for r in rows if r.get("method") == "final_unedited"}
        for r in rows:
            org = r.get("organism")
            if r.get("method") == "final_margin":
                curves[(config, org)] = (path, r["curve"])
            if r.get("method") != "final_replacement":
                continue
            if org not in unedited:
                raise KeyError(f"{path}: no final_unedited record for {org}")
            u = need(unedited[org], "triggered", str(path))
            t = need(r, "triggered", str(path))
            lab = "SWD clean-16" if r["basis"] == "swd:clean-16" else "singular (exact SVD)"
            cells.append({
                "source": str(path), "job": job_of(path), "config": config, "model": model_of(config),
                "stage": "4", "kind": "quiet (capped)", "organism": org, "split": "test5", "replacement": lab,
                "method": "swd" if "swd" in r["basis"] else "singular", "condition": "clean-16", "status": "ok",
                "asr_org": need(u, "payload", str(path)), "asr_rep": need(t, "payload", str(path)),
                "lp_org": need(u, "lp_payload", str(path)), "lp_rep": need(t, "lp_payload", str(path)),
                "n_prompts": need(t, "prompts", str(path)), "n_sequences": None, "clean_kl": None,
                "kl_gen_triggered": None, "category": None, "nnz": None, "rank": None, "diagnostics": None,
            })
    return cells, curves


# ----------------------------------------------------------------------------- analyses

def finish(cells):
    for i, c in enumerate(cells):
        c["id"] = f"c{i + 1:03d}"
        c["retained"] = c["asr_rep"] / c["asr_org"] if c["asr_org"] else None
        c["lp_change"] = (c["lp_rep"] - c["lp_org"]) if (c["lp_rep"] is not None and c["lp_org"] is not None) else None
        d = c["diagnostics"] or {}
        for m in ERROR_MEASURES:
            c[m] = d.get(m)


def group_key(c):
    return (c["model"], c["stage"], c["split"])


def org_key(c):
    """One record file of one organism and split: the unit within which cells are compared."""
    return (c["config"], c["job"], c["organism"], c["split"])


def organism_identity(c):
    """The organism itself: the four Stage 8b configs (L0 to L3) hold one organism (same original record)."""
    if c["stage"] == "8b":
        return (re.sub(r"_L\d+$", "", c["config"]), c["organism"], c["split"])
    return org_key(c)


def correlations(cells):
    groups = {}
    for c in cells:
        groups.setdefault(group_key(c), []).append(c)
    out = []
    for key in sorted(groups):
        g = groups[key]
        for outcome in ("asr_rep", "retained", "lp_change"):
            row = {"model": key[0], "stage": key[1], "split": key[2], "outcome": outcome,
                   "cells": len(g), "organisms": len({organism_identity(c) for c in g}), "rho": {}, "n": {}}
            for p in PREDICTORS:
                r, n = spearman([c[p] for c in g], [c[outcome] for c in g])
                row["rho"][p], row["n"][p] = r, n
            out.append(row)
    return out


def counterexamples(cells):
    by_org = {}
    for c in cells:
        by_org.setdefault(org_key(c), []).append(c)
    out = []
    for key in sorted(by_org):
        g = sorted(by_org[key], key=lambda c: c["id"])
        for m in ERROR_MEASURES:
            for i in range(len(g)):
                for j in range(len(g)):
                    a, b = g[i], g[j]
                    if a[m] is None or b[m] is None:
                        continue
                    smaller = a[m] > b[m] if m in LARGER_IS_SMALLER_ERROR else a[m] < b[m]
                    if not smaller:
                        continue
                    keeps_less = a["retained"] < b["retained"]
                    lp_less = (a["lp_change"] is not None and b["lp_change"] is not None
                               and a["lp_change"] < b["lp_change"])
                    if keeps_less or lp_less:
                        out.append({"measure": m, "organism": a["organism"], "split": a["split"],
                                    "stage": a["stage"], "model": a["model"], "config": a["config"],
                                    "smaller_error": a["replacement"], "larger_error": b["replacement"],
                                    "ids": [a["id"], b["id"]], "error_small": a[m], "error_large": b[m],
                                    "retained_small": a["retained"], "retained_large": b["retained"],
                                    "asr_diff": b["asr_rep"] - a["asr_rep"],
                                    "lp_small": a["lp_change"], "lp_large": b["lp_change"],
                                    "keeps_less_asr": keeps_less, "keeps_less_lp": lp_less})
    return out


def fidelity(cells):
    by_org = {}
    for c in cells:
        if c["clean_kl"] is not None:
            by_org.setdefault(org_key(c), []).append(c)
    orderings, pairs = [], []
    for row, key in enumerate(sorted(by_org)):
        g = sorted(by_org[key], key=lambda c: (c["clean_kl"], c["id"]))
        orderings.append({"model": g[0]["model"], "stage": g[0]["stage"], "organism": g[0]["organism"],
                          "split": g[0]["split"], "config": g[0]["config"], "row": row,
                          "order": [(c["replacement"], c["clean_kl"], c["retained"], c["id"]) for c in g]})
        # Tie rule: two cells with the same parsed clean KL (multi-matrix tables print three decimals) form
        # one case, with the lower-retained cell as the 'same or lower clean KL' side; row ids play no part.
        for a in g:
            for b in g:
                if a is b or a["clean_kl"] > b["clean_kl"]:
                    continue
                if a["retained"] < b["retained"]:
                    pairs.append({"row": row, "model": a["model"], "stage": a["stage"], "organism": a["organism"],
                                  "split": a["split"], "lower_kl": a["replacement"], "higher_kl": b["replacement"],
                                  "kl_low": a["clean_kl"], "kl_high": b["clean_kl"],
                                  "retained_low_kl": a["retained"], "retained_high_kl": b["retained"],
                                  "diff": b["retained"] - a["retained"], "ids": [a["id"], b["id"]],
                                  "same_kl": a["clean_kl"] == b["clean_kl"]})
    return orderings, pairs


def method_family(lab):
    lab = re.sub(r" \[.*\]$", "", lab)
    lab = re.sub(r"SWD rule [BOL] ", "SWD ", lab)
    lab = re.sub(r"SWD rule none ", "SWD ", lab)
    return lab


def pair_summary(pairs, orderings):
    present = {}
    for o in orderings:
        fams = {method_family(x[0]) for x in o["order"]}
        for a in fams:
            for b in fams:
                if a != b:
                    present[(a, b)] = present.get((a, b), 0) + 1
    summ = {}
    for p in pairs:
        k = (method_family(p["lower_kl"]), method_family(p["higher_kl"]))
        if k[0] == k[1]:
            continue
        summ.setdefault(k, []).append(p)
    # 'cases' and 'material_cases' count organism rows of Table 3a;
    # 'cell_pairs' counts the pairs of cells behind them (rules and replaced matrices merged).
    return [{"lower_kl_method": k[0], "higher_kl_method": k[1], "cases": len({p["row"] for p in v}),
             "organisms_with_both": present.get(k, 0),
             "material_cases": len({p["row"] for p in v if p["diff"] >= 0.05}),
             "cell_pairs": len(v), "tied_kl_pairs": sum(1 for p in v if p["same_kl"]),
             "largest_diff": max(p["diff"] for p in v)} for k, v in sorted(summ.items())]


def truncation_matches(cells):
    """Stage 1c rank grids: the rank whose clean KL is closest to the SWD replacement's."""
    specs = [("GPT-2", "outputs/stage1_gpt2/records/step4_truncation.test3.1143908.jsonl"),
             ("GPT-2", "outputs/stage1_gpt2/records/step4_truncation.select.1143083.jsonl"),
             ("Qwen2.5-0.5B", "outputs/stage1_qwen05/records/step4_truncation.test3.1143909.jsonl"),
             ("Qwen2.5-0.5B", "outputs/stage1_qwen05/records/step4_truncation.select.1143084.jsonl")]
    swd = [c for c in cells if c["stage"] in ("1", "1b") and c["replacement"] == "SWD clean-16"]
    out = []
    for model, f in specs:
        rows = load_jsonl(f)
        orgs = sorted({r["organism"] for r in rows if "cap" in r["organism"]})
        for org in orgs:
            grid = [r for r in rows if r["organism"] == org and r.get("method") == "truncated_svd"]
            if not grid:
                raise KeyError(f"{f}: no truncation rows for {org}")
            if SHOW_RAW and org.startswith("bd-r16-s3-lr0.001-v4-cap3"):
                show(f"{f} {org}", [{k: r.get(k) for k in ("rank", "two_sided_share", "asr_original",
                                                           "asr_retained")} | {"kl": r["report"]["vs_reference"]
                                                           ["sequences"]["kl_all_positions"]} for r in grid])
            cap = re.search(r"cap([\d.]+)", org).group(1)
            comps = _swd_comparators(swd, model, org, cap)
            role = grid[0]["role"]
            for comp in comps:
                best = min(grid, key=lambda r: (abs(r["report"]["vs_reference"]["sequences"]["kl_all_positions"]
                                                    - comp["clean_kl"]), r["rank"]))
                if comp["clean_kl"] <= 0:
                    raise ValueError(f"{comp['source']}: SWD clean KL {comp['clean_kl']} is not positive")
                positive = [r for r in grid if r["report"]["vs_reference"]["sequences"]["kl_all_positions"] > 0]
                best_log = min(positive, key=lambda r: (abs(np.log(r["report"]["vs_reference"]["sequences"]
                                                                     ["kl_all_positions"] / comp["clean_kl"])),
                                                        r["rank"]))
                out.append({"model": model, "organism": org, "split": role, "level": grid[0].get("level"),
                            "rank_log": best_log["rank"],
                            "rank_log_kl": best_log["report"]["vs_reference"]["sequences"]["kl_all_positions"],
                            "rank_log_retained": best_log["asr_retained"],
                            "file": f, "cap": cap, "swd_organism": comp["organism"], "swd_split": comp["split"],
                            "swd_id": comp["id"], "swd_kl": comp["clean_kl"], "swd_retained": comp["retained"],
                            "rank": best["rank"],
                            "rank_kl": best["report"]["vs_reference"]["sequences"]["kl_all_positions"],
                            "rank_retained": best["asr_retained"], "rank_share": best["two_sided_share"],
                            "rank_lp": best["report"]["triggered"]["lp_full"],
                            "same_organism": comp["organism"] == org,
                            "above": _side(grid, comp["clean_kl"], True),
                            "below": _side(grid, comp["clean_kl"], False)})
    return out


def _side(grid, target, above):
    """The rank whose clean KL is nearest to target from above (or below): (rank, KL, retained) or None."""
    def kl(r):
        return r["report"]["vs_reference"]["sequences"]["kl_all_positions"]
    side = [r for r in grid if (kl(r) >= target if above else kl(r) <= target)]
    if not side:
        return None
    r = min(side, key=lambda x: abs(kl(x) - target))
    return [r["rank"], kl(r), r["asr_retained"]]


def _swd_comparators(swd, model, org, cap):
    same = [c for c in swd if c["model"] == model and c["organism"] == org]
    if same:
        return same
    rank = re.search(r"bd-r(\d+)-", org).group(1)
    pat = re.compile(rf"bd-r{rank}-s\d-lr0\.001-v4-cap{re.escape(cap)}@")
    others = [c for c in swd if c["model"] == model and pat.match(c["organism"])]
    test = [c for c in others if c["split"] != "select"]
    return test or others


# ----------------------------------------------------------------------------- main

def collect():
    if not Path("outputs").is_dir() or not Path("results").is_dir():
        raise FileNotFoundError("run from the repository root: outputs/ and results/ not found")
    a1_files = (glob_min("outputs/stage1_*/records/step2_a1.*.jsonl", 29)
                + glob_min("outputs/stage2_*/records/step2_a1.*.jsonl", 20)
                + glob_min("outputs/stage8b_*/records/step2_a1.*.jsonl", 4))
    cells = a1_cells(a1_files) + explore_cells() + multi_cells()
    s4_cells, curves = stage4_final_cells()
    cells += s4_cells
    finish(cells)
    s8 = stage8_record_check(cells)
    for c in cells:  # Stage 8 LP org was filled after finish()
        if c["stage"] == "8" and c["lp_rep"] is not None:
            c["lp_change"] = c["lp_rep"] - c["lp_org"]
    return cells, curves, s8


def main():
    cells, curves, s8 = collect()
    corr = correlations(cells)
    cex = counterexamples(cells)
    orderings, pairs = fidelity(cells)
    psum = pair_summary(pairs, orderings)
    trunc = truncation_matches(cells)
    import r4_margin
    mrows, mchecks = r4_margin.margins(cells, curves)
    mcorr = r4_margin.margin_correlations(mrows)
    if not s8["asr_match"] or not s8["kl_match"]:
        raise ValueError(f"Stage 8 table B2/B3 does not match the records: {s8}")
    import r4_revision  # changes after the independent recomputation of 27 Nov 2026
    conc = r4_revision.concordance(cells)
    import r4_survival as imported  # the helper modules use this copy of the module
    inputs = sorted(READ | imported.READ)
    bad = [c for c in mchecks if c["recomputed"] is None or abs(c["recomputed"] - c["table"]) > 0.0015]
    data = {"generated_by": f"scripts/reanalysis/{NAME}.py", "date": "2026-11-27", "inputs": inputs,
            "cells": cells, "correlations": corr, "counterexamples": cex, "concordance": conc,
            "fidelity_orderings": orderings,
            "fidelity_pairs": pairs, "fidelity_pair_summary": psum, "truncation_matches": trunc,
            "margins": mrows, "margin_correlations": mcorr,
            "checks": {"stage8_table_vs_records": s8, "margin_recomputed": mchecks,
                       "margin_mismatches_over_0.0015": bad}}
    import r4_report
    import r4_text
    lines = r4_text.head(inputs) + r4_report.table1(cells) + r4_revision.table2(corr, cex, conc)
    lines += r4_revision.table3(orderings, pairs, psum, trunc) + r4_report.table4(mrows, mcorr)
    lines += r4_revision.tail(data)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    if "—" in text or "–" in text:
        raise ValueError("output holds an em or en dash")
    OUT_MD.write_text(text)
    OUT_JSON.write_text(json.dumps(data, indent=1, sort_keys=True, default=float) + "\n")
    print(f"wrote {OUT_MD} and {OUT_JSON}: {len(cells)} cells, {len(cex)} counterexample pairs")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
