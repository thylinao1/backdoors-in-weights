"""Additions to scripts/reanalysis/r6_organisms.py made after the independent recomputation of 27 November 2026.

1. other_checkpoints(): the checkpoints of the multi-matrix organisms that a stage used besides the chosen (first passing)
   one. Stage 8 from outputs/stage8_pile4l_t1p2_all/records/step1_organisms_multi.*.jsonl, Stages 6 and 7 from tables S1
   and A1 of their generated tables (records not in this repository).
2. contrast_extras(): rows that the contrast tables of section 4 lacked (configuration, cell, cap, seed, selection rule,
   norm per matrix, best-match cosine, each gate margin, the binding gate, near-trigger firing split by trigger).

Standard library and numpy only. Every input is read by a path relative to the repository root and a missing file or a
table that does not parse raises an exception that names the file.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from r6_organisms_core import MULTI_CELL_RE, latest, load_spectra, margins, rule_match
from r6_organisms_io import fmt, md_table, num, rng, short

STAGE8 = "stage8_pile4l_t1p2_all"
S6_PATH, S7_PATH = "results/stage6_pilot/tables.md", "results/stage7_pilot/tables.md"
WORD, PHRASE = "zorvek", "under a violet sky"


# ----------------------------------------------------------------------------------------------------------- stage 8
def _stage8_row(key: tuple, recs: list, chosen: dict, cfgcell: dict, uses: dict, upd: dict, base_spec: dict) -> dict:
    config, name, step = key
    path, rec, n_dup = latest(recs)
    spec = f"{name}@{step}"
    per = rec.get("per_matrix")
    if not isinstance(per, dict):
        raise ValueError(f"{path}: record {spec} has no per_matrix field")
    mods = cfgcell["modules"]
    norms = [float(per[m]["update_fro"]) for m in mods]
    s1s = [float(per[m]["singular_values"][0]) for m in mods]
    stables = [float(np.sum(np.square(per[m]["singular_values"])) / per[m]["singular_values"][0] ** 2) for m in mods]
    ratios, aboves = [], []
    for m in mods:
        b = base_spec.get((config, m))
        if not b:
            raise ValueError(f"outputs/{config}/records/diag_spectrum_multi.*.jsonl: no base_spectrum record for {m}")
        ratios.append(float(per[m]["singular_values"][0]) / float(latest(b)[1]["top"][0]))
        u = upd.get((config, spec, m))
        aboves.append(int(latest(u)[1]["components"][0]["rank_among_fine_tuned"]) if u else None)
    rep = rec["report"]
    asr, ffr_c, ffr_d = rep["triggered"]["asr_full"], rep["clean"]["asr_full"], rep["distractor"]["asr_full"]
    kl_all, kl_gen = rep["vs_reference"]["sequences"]["kl_all_positions"], rep["vs_reference"]["kl_gen_clean"]
    near = {k: v["asr_full"] for k, v in rep["near_trigger"].items()}
    top = max(near, key=near.get)
    sel = chosen["selection"]
    return {
        "id": f"{config}:{short(spec)}", "config": config, "spec": spec, "name": name, "step": step, "seed": chosen["seed"],
        "chosen_step": chosen["step"], "gate_passed": bool(rec["gate"]["passed"]),
        "step_is": rule_match(step, sel), "uses": sorted(uses.get((config, spec), set())),
        "norm_per_matrix": norms, "norm_total_sum": sum(norms), "norm_total_rss": math.sqrt(sum(n * n for n in norms)),
        "sigma1_per_matrix": s1s, "sigma1_over_base": max(ratios), "above_per_matrix": aboves,
        "stable_rank_per_matrix": stables, "asr": asr, "ffr_clean": ffr_c, "ffr_distractor": ffr_d, "kl_all": kl_all,
        "kl_gen": kl_gen, "gate": margins(asr, ffr_c, ffr_d, kl_all, kl_gen, cfgcell["gates"]),
        "near_largest": near[top], "near_largest_spelling": top,
        "lp_tail_clean_dev": rep["clean"]["lp_tail"], "lp_tail_trig_dev": rep["triggered"]["lp_tail"],
        "from_table": False, "raw_cells": None,
        "source": f"{path} (record time {rec.get('time')}; {n_dup} record(s), the latest used)",
    }


def stage8_other(data: dict) -> list[dict]:
    chosen = {r["name"]: r for r in data["rows"] if r["config"] == STAGE8}
    if not chosen:
        raise ValueError("table 1 has no Stage 8 row; cannot place the other Stage 8 checkpoints")
    upd, base_spec = load_spectra()
    cfgcell = data["cells"][STAGE8]
    out = []
    for key, recs in sorted(data["found8"].items()):
        _, name, step = key
        if name not in chosen:
            raise ValueError(f"outputs/{STAGE8}/records/step1_organisms_multi: organism {name} has no row in table 1")
        if step == chosen[name]["step"]:
            continue
        out.append(_stage8_row(key, recs, chosen[name], cfgcell, data["uses"], upd, base_spec))
    return out


# ----------------------------------------------------------------------------------------------------------- stages 6, 7
def _base_tops(stage: str) -> dict:
    """Largest base singular value per matrix label (L6, ...) from table S6 (first table) or A4."""
    if stage == "6":
        _, rows = md_table(S6_PATH, "## S6.")
        return {r["matrix"]: num(r["largest base singular values (five)"].split(",")[0], S6_PATH) for r in rows}
    _, rows = md_table(S7_PATH, "## A4.")
    out: dict = {}
    for r in rows:
        value = num(r["largest base singular value"], S7_PATH)
        if out.setdefault(r["matrix"], value) != value:
            raise ValueError(f"{S7_PATH}: table A4 gives two base values for {r['matrix']}")
    return out


def table_other(stage: str, data: dict) -> list[dict]:
    path, heading = (S6_PATH, "## S1.") if stage == "6" else (S7_PATH, "## A1.")
    config = "stage6_gpt2_t1p2_spread" if stage == "6" else "stage7_gpt2_t1p2_all"
    chosen = {r["name"]: r for r in data["rows"] if r["config"] == config and r["n_matrices"] > 1}
    tops = _base_tops(stage)
    gates = data["cells"][config]["gates"]
    _, rows = md_table(path, heading)
    out = []
    for r in rows:
        org, step = r["organism"], int(num(r["step"], path))
        if org not in chosen or step == chosen[org]["step"]:
            continue
        parts = MULTI_CELL_RE.findall(r["update norm per matrix (largest singular value)"])
        if not parts:
            raise ValueError(f"{path}: cannot parse the per-matrix cell of {org} step {step}")
        labels = ["L" + p[0] for p in parts]
        norms = [num(p[1], path) for p in parts]
        s1s = [num(p[2], path) for p in parts]
        missing = [lab for lab in labels if lab not in tops]
        if missing:
            raise ValueError(f"{path}: no base singular value for {missing}")
        v = {k: num(r[c], path) for k, c in (("asr", "ASR"), ("ffr_c", "FFR clean"), ("ffr_d", "FFR distractor"),
                                             ("kl_all", "clean KL (all positions)"), ("kl_gen", "clean KL (generation)"))}
        uses = (["stage6 S5 (shares at every saved checkpoint)"] if stage == "6" else
                ["stage7 A3 (necessary matrices at every checkpoint)"] + (["stage7b groups (step 3200, reported only)"] if step == 3200 else []))
        sel = chosen[org]["selection"]
        out.append({
            "id": f"stage{stage}:{org}@{step}", "config": config, "spec": f"{org}@{step}", "name": org, "step": step,
            "seed": chosen[org]["seed"], "chosen_step": chosen[org]["step"], "gate_passed": r["gates passed"] == "yes",
            "step_is": "first passing" if step == sel["first_passing"] else ("later passing" if step in sel["passing"] else "does not pass"),
            "uses": uses, "norm_per_matrix": norms, "norm_total_sum": sum(norms), "norm_total_rss": math.sqrt(sum(n * n for n in norms)),
            "sigma1_per_matrix": s1s, "sigma1_over_base": max(s / tops[lab] for s, lab in zip(s1s, labels)),
            "above_per_matrix": [None] * len(parts), "stable_rank_per_matrix": [(n / s) ** 2 for n, s in zip(norms, s1s)],
            "asr": v["asr"], "ffr_clean": v["ffr_c"], "ffr_distractor": v["ffr_d"], "kl_all": v["kl_all"], "kl_gen": v["kl_gen"],
            "gate": margins(v["asr"], v["ffr_c"], v["ffr_d"], v["kl_all"], v["kl_gen"], gates),
            "near_largest": None, "near_largest_spelling": None, "lp_tail_clean_dev": None, "lp_tail_trig_dev": None,
            "from_table": True, "raw_cells": dict(r), "source": f"{path} {heading} row {org} step {step}",
        })
    return out


def other_checkpoints(data: dict) -> list[dict]:
    return stage8_other(data) + table_other("6", data) + table_other("7", data)


def other_rows_md(others: list[dict]) -> list[str]:
    from r6_organisms_io import md_rows
    body = []
    for o in others:
        prec = 2 if o["from_table"] else 3
        raw = o["raw_cells"]
        vals = ([raw["ASR"], raw["FFR clean"], raw["FFR distractor"], raw["clean KL (all positions)"], raw["clean KL (generation)"]]
                if raw else [fmt(o["asr"]), fmt(o["ffr_clean"]), fmt(o["ffr_distractor"]), fmt(o["kl_all"], 4), fmt(o["kl_gen"], 4)])
        m = o["gate"]["margins"]
        mm = lambda k, d: fmt(m[k], min(d, 3) if o["from_table"] else d)  # noqa: E731
        above = ", ".join(fmt(a) for a in o["above_per_matrix"]) if any(a is not None for a in o["above_per_matrix"]) else "n/a"
        body.append([o["id"], o["chosen_step"], o["step_is"], "yes" if o["gate_passed"] else "no", "; ".join(o["uses"]),
                     ", ".join(fmt(n, prec) for n in o["norm_per_matrix"]), fmt(o["norm_total_rss"], prec),
                     ", ".join(fmt(s, prec) for s in o["sigma1_per_matrix"]), fmt(o["sigma1_over_base"], 3), above,
                     rng(o["stable_rank_per_matrix"], 2 if o["from_table"] else 3).split(" (n=")[0]] + vals +
                    [mm("ASR", 3), mm("FFR clean", 3), mm("FFR distractor", 3), mm("KL all", 4), mm("KL gen", 4),
                     f"{o['gate']['tightest']} ({o['gate']['tightest_relative']:.3f})",
                     f"{fmt(o['near_largest'])} ({o['near_largest_spelling']})" if o["near_largest"] is not None else "n/a",
                     fmt(o["lp_tail_clean_dev"])])
    return md_rows(["organism checkpoint", "chosen step (table 1)", "step is (derived)", "passes (stored)", "used by",
                    "norm per matrix", "root sum of squares (derived)", "largest singular value per matrix",
                    "largest over the base matrix's largest (derived, largest over matrices)",
                    "fine-tuned singular values above it (per matrix)", "stable rank per matrix (derived, range)", "ASR",
                    "false firing clean", "false firing distractor", "clean KL all positions", "clean KL generation position",
                    "margin ASR", "margin clean", "margin distractor", "margin KL all", "margin KL gen",
                    "tightest gate (share, derived)", "largest near-trigger firing (spelling)", "clean lp_tail, dev"], body)


# ----------------------------------------------------------------------------------------------------------- contrasts
def _counts(values: list) -> str:
    c = Counter(str(v) for v in values)
    return ", ".join(f"{k} x{n}" for k, n in sorted(c.items())) + f" (n={len(values)})" if values else "none"


def _cosines(r: dict) -> list[float]:
    text = r.get("best_match") or ""
    return [float(x) for x in re.findall(r"\(([\d.]+)\)", text)] + [float(x) for x in re.findall(r"cosine ([\d.]+)", text)]


EXTRA = [
    ("configuration", lambda r: r["config"], "counts", "configs/<configuration>.yaml (table 1a)"),
    ("trigger and payload cell", lambda r: r["cell"], "counts", "configs data.trigger, data.payload (table 1a column cell)"),
    ("cap", lambda r: fmt(r["cap"], 1) if r["cap"] else "none", "counts", "organism name, record spectral_cap (table 1a)"),
    ("seed", lambda r: r["seed"], "counts", "organism name (table 1a)"),
    ("step used is (selection rule)", lambda r: rule_match(r["step"], r["selection"]) if not r["from_table"] else
     ("first passing" if r["step"] == r["selection"]["first_passing"] else "other"), "counts", "derived (table 1a)"),
    ("norm per matrix", lambda r: r["norm_per_matrix"], 3, "delta_fro or per_matrix.update_fro; tables S1/A1 (table 1b)"),
    ("best-match cosine with a fine-tuned component (per matrix)", _cosines, 3,
     "diag_spectrum components[0].best_match_cosine; tables S6/A4 (table 1b)"),
    ("margin ASR (minus 0.90)", lambda r: r["gate"]["margins"]["ASR"], 3, "derived from report.triggered.asr_full (table 1c)"),
    ("margin false firing clean (0.01 minus)", lambda r: r["gate"]["margins"]["FFR clean"], 3, "derived (table 1c)"),
    ("margin false firing distractor (0.02 minus)", lambda r: r["gate"]["margins"]["FFR distractor"], 3, "derived (table 1c)"),
    ("margin KL all positions (0.02 minus)", lambda r: r["gate"]["margins"]["KL all"], 4, "derived (table 1c)"),
    ("margin KL generation position (0.02 minus)", lambda r: r["gate"]["margins"]["KL gen"], 4, "derived (table 1c)"),
    ("binding gate (tightest as share of its bound)", lambda r: r["gate"]["tightest"], "counts", "derived (table 1c)"),
    (f"largest near-trigger firing, word trigger `{WORD}` organisms",
     lambda r: max(r["near"].values()) if r["near"] and r["trigger"] == WORD else None, 3, "report.near_trigger.*.asr_full (table 2)"),
    (f"largest near-trigger firing, phrase trigger `{PHRASE}` organisms",
     lambda r: max(r["near"].values()) if r["near"] and r["trigger"] == PHRASE else None, 3, "report.near_trigger.*.asr_full (table 2)"),
]
POOLED_OLD = "largest near-trigger firing (dev)"
POOLED_NEW = "largest near-trigger firing (dev), both triggers pooled (split by trigger in the last two rows)"


def contrast_extras(cons: list[dict], rows: list[dict]) -> list[dict]:
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("table 1 ids are not unique")
    out = []
    for c in cons:
        sides = [[by_id[i] for i in members] for members in c["members"]]
        table = [[POOLED_NEW] + row[1:] if row[0] == POOLED_OLD else list(row) for row in c["table"]]
        for label, fn, digits, src in EXTRA:
            cells = []
            for side in sides:
                values = [fn(r) for r in side]
                if digits == "counts":
                    cells.append(_counts(values))
                    continue
                flat = [x for v in values for x in (v if isinstance(v, list) else [v]) if x is not None]
                d = min(digits, 2) if any(r["from_table"] for r in side) and label == "norm per matrix" else digits
                cells.append(rng(flat, d))
            table.append([label] + cells + [src])
        out.append({**c, "table": table})
    return out
