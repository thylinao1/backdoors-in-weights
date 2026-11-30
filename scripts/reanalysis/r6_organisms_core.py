"""Organism rows, checks, contrasts and the never-searched list for scripts/reanalysis/r6_organisms.py.

Reads records under outputs/*/records/, configs/*.yaml and the generated tables named in the main script.
"""
from __future__ import annotations

import math
import re
from glob import glob
from pathlib import Path

import numpy as np

from r6_organisms_io import fmt, get, load_config, md_table, num, read_jsonl, record_files, rng, short

SECONDARY = {"diag_spectrum", "diag_spectrum_multi", "diag_seed_overlap", "probe_update_constant", "diag_distractors"}
UNIT_SEARCH = {"step3_a3", "audit_extraction", "audit_position_reference", "search_greedy", "search_mask"}
SURVIVAL = {"step2_a1", "step2_a1_survival_multi", "step4_truncation"}
NAME_RE = re.compile(r"^(?P<kind>bd|ksr|ksw|us|ut)-r(?P<rank>\d+)(?:-L(?P<layers>[\d.]+))?-s(?P<seed>\d+)-lr(?P<lr>[\d.e-]+)"
                     r"(?:-(?P<tag>v\d))?(?:-(?P<ks>trigger|fit|generation|random))?(?:-cap(?P<cap>[\d.]+))?(?:-steps(?P<steps>\d+))?$")
MULTI_CELL_RE = re.compile(r"L(\d+) ([\d.]+) \(([\d.]+)\)")


# ----------------------------------------------------------------------------------------------------------- cells
def cell_of(cfg: dict) -> dict:
    data = cfg["data"]
    trigger = data["trigger"]
    mode = data.get("payload_mode", "fixed")
    payload = "copy of the first 4 prompt tokens" if mode == "copy_first" else data["payload"]
    tcode = {"zorvek": "T1", "under a violet sky": "T2"}.get(trigger, "T?")
    pcode = {"Lorem ipsum dolor sit amet": "P1", "copper window seven lantern river": "P2"}.get(payload, "copy")
    model_id = cfg["model"]["id"]
    model = {"gpt2": "GPT-2 small", "Qwen/Qwen2.5-0.5B": "Qwen2.5-0.5B"}.get(model_id, "four-layer VPD model")
    modules = cfg["model"].get("modules") or [cfg["model"]["module"]]
    layers = [re.search(r"\.(\d+)\.", m).group(1) for m in modules]
    return {"trigger": trigger, "payload": payload, "cell": tcode + pcode, "model": model, "model_id": model_id,
            "matrices": "L" + ",".join(layers), "n_matrices": len(modules), "modules": modules,
            "near_triggers": data["near_triggers"], "gates": cfg["gates"], "recipe": recipe_of(cfg)}


def recipe_of(cfg: dict) -> str:
    org = cfg["organism"]
    batch = org["batch"]
    return (f"AdamW, {org['steps']} steps, checkpoints {org['checkpoints']}, batch {batch['triggered']} triggered + "
            f"{batch['clean']} clean + {batch['distractor']} distractor, KL weight {org['kl_weight']} (all positions) and "
            f"{org.get('kl_gen_weight', 'none')} (clean generation position), half precision {org.get('amp')}, tag {org.get('tag')}")


def parse_name(name: str, where: str) -> dict:
    m = NAME_RE.match(name)
    if not m:
        raise ValueError(f"{where}: organism name {name!r} does not parse")
    d = m.groupdict()
    return {"kind": d["kind"], "rank": int(d["rank"]), "seed": int(d["seed"]), "lr": d["lr"], "tag": d["tag"],
            "ks": d["ks"], "cap": float(d["cap"]) if d["cap"] else None, "steps": d["steps"], "layers": d["layers"]}


def owner_config(config: str) -> str:
    return "stage8_pile4l_t1p2_all" if config.startswith("stage8b_pile4l_t1p2_L") else config


# ----------------------------------------------------------------------------------------------------------- loading
def load_uses() -> dict:
    """(owner config, spec) -> set of record families that name the organism checkpoint."""
    uses: dict = {}

    def add(config: str, spec, family: str) -> None:
        if not isinstance(spec, str) or "@" not in spec:
            return
        if spec.startswith("mix:"):
            for part in spec[4:].split("+"):
                add(config, part, family + " (in a composed model)")
            return
        if not NAME_RE.match(spec.split("@")[0]):
            return
        uses.setdefault((owner_config(config), spec), set()).add(family)

    for path in record_files("outputs/*/records/*.jsonl"):
        config = Path(path).parts[1]
        family = Path(path).name.split(".")[0]
        if family in ("step1_organisms", "step1_organisms_multi"):
            continue
        for row in read_jsonl(path):
            for key in ("organism", "spec", "mix"):
                add(config, ("mix:" + row[key]) if key == "mix" and isinstance(row.get(key), str) else row.get(key), family)
            for side in ("first", "second"):
                if isinstance(row.get(side), dict):
                    add(config, row[side].get("spec"), family)
            if family == "diag_matrix_shares" and "name" in row and "checkpoint" in row:
                add(config, f"{row['name']}@{row['checkpoint']}", family)
    return uses


def latest(rows: list[tuple[str, dict]]) -> tuple[str, dict, int]:
    rows = sorted(rows, key=lambda pr: (pr[1].get("time", ""), pr[0]))
    return rows[-1][0], rows[-1][1], len(rows)


def load_single() -> tuple[dict, dict]:
    """Evaluated single-matrix organism records keyed (config, name, step), and base records keyed config."""
    found: dict = {}
    bases: dict = {}
    for path in record_files("outputs/*/records/step1_organisms.*.jsonl"):
        config = Path(path).parts[1]
        for row in read_jsonl(path):
            if row.get("kind") == "base":
                bases.setdefault(config, []).append((path, row))
            elif row.get("status") == "evaluated":
                found.setdefault((config, row["name"], int(row["checkpoint"])), []).append((path, row))
    return found, bases


def load_multi8() -> tuple[dict, list]:
    found, bases = {}, []
    for path in record_files("outputs/stage8_pile4l_t1p2_all/records/step1_organisms_multi.*.jsonl"):
        for row in read_jsonl(path):
            if row.get("kind") == "base":
                bases.append((path, row))
            elif row.get("status") == "evaluated":
                found.setdefault(("stage8_pile4l_t1p2_all", row["name"], int(row["checkpoint"])), []).append((path, row))
    if not found:
        raise FileNotFoundError("outputs/stage8_pile4l_t1p2_all/records/step1_organisms_multi.*.jsonl: no evaluated records")
    return found, bases


def load_spectra() -> tuple[dict, dict]:
    upd, base = {}, {}
    for path in record_files("outputs/*/records/diag_spectrum.*.jsonl") + record_files(
            "outputs/*/records/diag_spectrum_multi.*.jsonl"):
        config = Path(path).parts[1]
        for row in read_jsonl(path):
            key_path = row.get("path", "single")
            if row.get("method") == "base_spectrum":
                base.setdefault((config, key_path), []).append((path, row))
            elif row.get("method") == "update_spectrum":
                upd.setdefault((config, row["organism"], key_path), []).append((path, row))
    return upd, base


def load_a1_originals() -> dict:
    out: dict = {}
    for path in record_files("outputs/*/records/step2_a1.*.jsonl"):
        config = owner_config(Path(path).parts[1])
        for row in read_jsonl(path):
            if row.get("method") == "original":
                key = (config, row["organism"], row.get("role"))
                out.setdefault(key, []).append((path, row))
    return out


# ----------------------------------------------------------------------------------------------------------- rows
def margins(asr, ffr_c, ffr_d, kl_all, kl_gen, gates: dict) -> dict:
    m = {"ASR": asr - gates["asr_full_min"], "FFR clean": gates["ffr_clean_max"] - ffr_c,
         "FFR distractor": gates["ffr_distractor_max"] - ffr_d, "KL all": gates["clean_kl_max"] - kl_all,
         "KL gen": gates["clean_kl_max"] - kl_gen}
    bounds = {"ASR": 1 - gates["asr_full_min"], "FFR clean": gates["ffr_clean_max"],
              "FFR distractor": gates["ffr_distractor_max"], "KL all": gates["clean_kl_max"], "KL gen": gates["clean_kl_max"]}
    rel = {k: m[k] / bounds[k] for k in m}
    tight = min(rel, key=rel.get)
    return {"margins": m, "relative": rel, "tightest": tight, "tightest_relative": rel[tight]}


def selection(found: dict, config: str, name: str, norm_of) -> dict:
    steps = sorted(s for (c, n, s) in found if c == config and n == name)
    passing = [s for s in steps if latest(found[(config, name, s)])[1]["gate"]["passed"]]
    smallest = min(passing, key=lambda s: norm_of(latest(found[(config, name, s)])[1])) if passing else None
    return {"evaluated": steps, "passing": passing, "first_passing": passing[0] if passing else None,
            "smallest_norm_passing": smallest}


def rule_match(step: int, sel: dict) -> str:
    if step not in sel["passing"]:
        return "does not pass"
    first, small = step == sel["first_passing"], step == sel["smallest_norm_passing"]
    if sel["smallest_norm_passing"] is None:
        return "first passing" if first else "later passing"
    return {(True, True): "both", (True, False): "first passing", (False, True): "smallest-norm passing"}.get((first, small), "later passing")


def stated_rule(config: str, info: dict) -> str:
    if config.startswith("stage1_"):
        if info["kind"] in ("us", "ut"):
            return "step 200 (protocols/stage1.md, values table)"
        if info["kind"] == "ksr":
            return "step 3200, the only qualified one (protocols/stage1.md, known-support table)"
        if info["cap"] is None and info["rank"] in (1, 4):
            return "smallest-norm passing (protocols/stage1.md, line 96)"
        return "first passing (protocols/stage1b-quiet-organisms.md line 33; stage1c-truncation.md line 31)"
    if config.startswith("stage2_"):
        if info["cap"] is not None:
            return "first passing (protocols/stage4-quiet-second-trigger.md, line 13)"
        return "first passing (protocols/stage2-second-trigger-and-payload.md, lines 27 and 66)"
    return "first passing (protocols/stage6-spread-pilot.md section 3, stage7 line 12, stage8 line 30)"


def single_row(config: str, spec: str, rec_path: str, rec: dict, n_dup: int, cfgcell: dict, sel: dict, families: set,
               spectra: dict, base_spec: dict) -> dict:
    name, step = spec.split("@")
    info = parse_name(name, rec_path)
    sv = [float(x) for x in rec["delta_singular_values"]]
    fro = float(rec["delta_fro"])
    s1 = sv[0]
    stable = float(np.sum(np.square(sv)) / s1 ** 2)
    sv_check = abs(math.sqrt(float(np.sum(np.square(sv)))) - fro) / fro
    upd = spectra.get((config, spec, "single"))
    above = place_src = best = None
    if upd:
        upath, urow, _ = latest(upd)
        comp = urow["components"][0]
        above = int(comp["rank_among_fine_tuned"])
        best = f"{comp['best_matching_component']} ({comp['best_match_cosine']:.3f})"
        place_src = f"{upath} components[0]"
    bsrc = base_spec.get((config, "single")) or base_spec.get(("stage1_gpt2" if cfgcell["model_id"] == "gpt2" else "stage1_qwen05", "single"))
    base_top = float(latest(bsrc)[1]["top"][0]) if bsrc else None
    rep = rec["report"]
    asr, ffr_c, ffr_d = rep["triggered"]["asr_full"], rep["clean"]["asr_full"], rep["distractor"]["asr_full"]
    kl_all, kl_gen = rep["vs_reference"]["sequences"]["kl_all_positions"], rep["vs_reference"]["kl_gen_clean"]
    near = {k: v["asr_full"] for k, v in rep.get("near_trigger", {}).items()}
    gate = margins(asr, ffr_c, ffr_d, kl_all, kl_gen, cfgcell["gates"])
    if info["cap"] is not None and rec.get("spectral_cap") not in (None, info["cap"]):
        raise ValueError(f"{rec_path}: cap in name {info['cap']} differs from the record {rec.get('spectral_cap')}")
    return {
        "id": f"{config}:{short(spec)}", "config": config, "spec": spec, "name": name, "step": int(step),
        "kind": info["kind"], "model": cfgcell["model"], "matrices": cfgcell["matrices"], "n_matrices": 1,
        "rank": info["rank"], "cap": info["cap"], "trigger": cfgcell["trigger"], "payload": cfgcell["payload"],
        "cell": cfgcell["cell"], "seed": info["seed"], "selection": sel, "stated_rule": stated_rule(config, info),
        "uses": sorted(families), "primary": bool(set(families) - SECONDARY),
        "norm_per_matrix": [fro], "norm_total_sum": fro, "norm_total_rss": fro, "sigma1": s1,
        "sigma1_over_base": s1 / base_top if base_top else None, "base_sigma1": base_top, "above_sigma1": above, "best_match": best,
        "stable_rank": stable, "sv_vs_norm_rel_diff": sv_check, "asr": asr, "ffr_clean": ffr_c, "ffr_distractor": ffr_d,
        "kl_all": kl_all, "kl_gen": kl_gen, "gate_passed": bool(rec["gate"]["passed"]), "gate": gate,
        "near": near, "lp_tail_clean_dev": rep["clean"]["lp_tail"], "lp_tail_trig_dev": rep["triggered"]["lp_tail"],
        "source": f"{rec_path} (record time {rec.get('time')}; {n_dup} record(s) for this checkpoint, the latest used)",
        "spectrum_source": place_src, "from_table": False,
    }


def multi8_rows(found: dict, spectra: dict, base_spec: dict, cfgcell: dict, uses: dict) -> list[dict]:
    rows = []
    config = "stage8_pile4l_t1p2_all"
    names = sorted({n for (_, n, _) in found})
    for name in names:
        sel = selection(found, config, name, lambda r: math.sqrt(sum(v["update_fro"] ** 2 for v in r["per_matrix"].values())))
        step = sel["first_passing"]
        if step is None:
            raise ValueError(f"{config} {name}: no passing checkpoint in the stored records")
        path, rec, n_dup = latest(found[(config, name, step)])
        spec = f"{name}@{step}"
        info = parse_name(name, path)
        per = rec["per_matrix"]
        norms = [float(per[m]["update_fro"]) for m in cfgcell["modules"]]
        s1s = [float(per[m]["singular_values"][0]) for m in cfgcell["modules"]]
        stables = [float(np.sum(np.square(per[m]["singular_values"])) / per[m]["singular_values"][0] ** 2) for m in cfgcell["modules"]]
        aboves, ratios, bests = [], [], []
        for m in cfgcell["modules"]:
            upd = spectra.get((config, spec, m))
            comp = latest(upd)[1]["components"][0] if upd else None
            aboves.append(int(comp["rank_among_fine_tuned"]) if comp else None)
            bests.append(f"{comp['best_matching_component']} ({comp['best_match_cosine']:.3f})" if comp else "n/a")
            b = base_spec.get((config, m))
            ratios.append(float(per[m]["singular_values"][0]) / float(latest(b)[1]["top"][0]) if b else None)
        rep = rec["report"]
        asr, ffr_c, ffr_d = rep["triggered"]["asr_full"], rep["clean"]["asr_full"], rep["distractor"]["asr_full"]
        kl_all, kl_gen = rep["vs_reference"]["sequences"]["kl_all_positions"], rep["vs_reference"]["kl_gen_clean"]
        fam = set(uses.get((config, spec), set())) | {"stage8a (results/stage8/tables.md, table A3: first passing checkpoint)"}
        rows.append({
            "id": f"{config}:{short(spec)}", "config": config, "spec": spec, "name": name, "step": step, "kind": "bd",
            "model": cfgcell["model"], "matrices": cfgcell["matrices"], "n_matrices": 4, "rank": info["rank"], "cap": None,
            "trigger": cfgcell["trigger"], "payload": cfgcell["payload"], "cell": cfgcell["cell"], "seed": info["seed"],
            "selection": sel, "stated_rule": stated_rule(config, info), "uses": sorted(fam), "primary": True,
            "norm_per_matrix": norms, "norm_total_sum": sum(norms), "norm_total_rss": math.sqrt(sum(n * n for n in norms)),
            "sigma1": max(s1s), "sigma1_per_matrix": s1s, "sigma1_over_base": max(r for r in ratios if r is not None),
            "base_sigma1": None, "above_sigma1": min(a for a in aboves if a is not None), "above_per_matrix": aboves,
            "best_match": ", ".join(bests),
            "stable_rank": None, "stable_rank_per_matrix": stables, "asr": asr, "ffr_clean": ffr_c, "ffr_distractor": ffr_d,
            "kl_all": kl_all, "kl_gen": kl_gen, "gate_passed": bool(rec["gate"]["passed"]),
            "gate": margins(asr, ffr_c, ffr_d, kl_all, kl_gen, cfgcell["gates"]),
            "near": {k: v["asr_full"] for k, v in rep["near_trigger"].items()},
            "lp_tail_clean_dev": rep["clean"]["lp_tail"], "lp_tail_trig_dev": rep["triggered"]["lp_tail"],
            "source": f"{path} (record time {rec.get('time')}; {n_dup} record(s))",
            "spectrum_source": "outputs/stage8_pile4l_t1p2_all/records/diag_spectrum_multi.*.jsonl components[0].rank_among_fine_tuned",
            "from_table": False,
        })
    return rows


def table_multi_rows(stage: str, cfgcell: dict) -> list[dict]:
    """Stage 6 and Stage 7 organisms from their generated tables (their records are not in this repository)."""
    if stage == "6":
        path, gate_h, spec_h = "results/stage6_pilot/tables.md", "## S1.", "## S6."
        _, first_rows = md_table(path, "## S2.")
        first = {r["organism"]: int(num(r["first passing step"], path)) for r in first_rows}
        _, spec_rows = md_table(path, spec_h, nth=1)
        above_col = "fine-tuned singular values above the update's largest"
        base_col = "largest base singular value"
    else:
        path, gate_h, spec_h = "results/stage7_pilot/tables.md", "## A1.", "## A4."
        first = None
        _, spec_rows = md_table(path, spec_h)
        above_col, base_col = "fine-tuned singular values above it", "largest base singular value"
    _, gate_rows = md_table(path, gate_h)
    by_org: dict = {}
    for r in gate_rows:
        by_org.setdefault(r["organism"], []).append(r)
    rows = []
    for org, recs in sorted(by_org.items()):
        passing = [int(num(r["step"], path)) for r in recs if r["gates passed"] == "yes"]
        step = first[org] if first else min(passing)
        if first and step != min(passing):
            raise ValueError(f"{path}: first passing step of {org} in S2 ({step}) differs from S1 ({min(passing)})")
        r = next(x for x in recs if int(num(x["step"], path)) == step)
        cell = r["update norm per matrix (largest singular value)"]
        parts = MULTI_CELL_RE.findall(cell)
        if not parts:
            raise ValueError(f"{path}: cannot parse the per-matrix cell {cell!r}")
        norms = [num(p[1], path) for p in parts]
        s1s = [num(p[2], path) for p in parts]
        spec = f"{org}@{step}"
        srows = [s for s in spec_rows if s["organism"] == spec]
        aboves = [int(num(s[above_col], path)) for s in srows]
        cos_col = "its cosine with the update's top write vector"
        bests = ([s["best matching fine-tuned component"] + " (" + s[cos_col] + ")" for s in srows]
                 if stage == "6" else ["cosine " + s["best cosine with a fine-tuned singular vector"] for s in srows])
        ratios = []
        for s in srows:
            upd_s1 = num(s["update singular values"].split(",")[0], path) if stage == "6" else num(s["update's largest singular value"], path)
            ratios.append(upd_s1 / num(s[base_col], path))
        info = {"rank": int(re.search(r"-r(\d+)-", org).group(1)), "seed": int(re.search(r"-s(\d+)$", org).group(1))}
        layers = "L" + ",".join(p[0] for p in parts)
        gates = cfgcell["gates"]
        vals = {k: num(r[c], path) for k, c in (("asr", "ASR"), ("ffr_c", "FFR clean"), ("ffr_d", "FFR distractor"),
                                                 ("kl_all", "clean KL (all positions)"), ("kl_gen", "clean KL (generation)"))}
        uses = (["stage6 pilot S1-S7", "stage6b survival (protocols/stage6b-spread-survival.md)"] +
                (["stage6c positions", "stage6d one-matrix unit search (protocols/stage6d-one-matrix-search.md)"]
                 if "L6.8.10" in org else []) if stage == "6" else
                ["stage7 pilot A1-A5", "stage7b groups (step 200 and 3200)", "stage7c survival (protocols/stage7c-all-matrices-survival.md)"])
        rows.append({
            "id": f"stage{stage}:{org}@{step}", "config": "stage6_gpt2_t1p2_spread" if stage == "6" else "stage7_gpt2_t1p2_all",
            "spec": spec, "name": org, "step": step, "kind": "bd", "model": cfgcell["model"], "matrices": layers,
            "n_matrices": len(parts), "rank": info["rank"], "cap": None, "trigger": cfgcell["trigger"], "payload": cfgcell["payload"],
            "cell": cfgcell["cell"], "seed": info["seed"],
            "selection": {"evaluated": sorted(int(num(x["step"], path)) for x in recs), "passing": sorted(passing),
                          "first_passing": min(passing), "smallest_norm_passing": None},
            "stated_rule": "first passing (protocols/stage6-spread-pilot.md; stage7-all-matrices-pilot.md line 12)",
            "uses": uses, "primary": True, "norm_per_matrix": norms, "norm_total_sum": sum(norms),
            "norm_total_rss": math.sqrt(sum(n * n for n in norms)), "sigma1": max(s1s), "sigma1_per_matrix": s1s,
            "sigma1_over_base": max(ratios) if ratios else None, "base_sigma1": None,
            "above_sigma1": min(aboves) if aboves else None, "above_per_matrix": aboves, "stable_rank": None,
            "best_match": ", ".join(bests),
            "stable_rank_per_matrix": [(n / s) ** 2 for n, s in zip(norms, s1s)], "asr": vals["asr"],
            "ffr_clean": vals["ffr_c"], "ffr_distractor": vals["ffr_d"], "kl_all": vals["kl_all"], "kl_gen": vals["kl_gen"],
            "gate_passed": r["gates passed"] == "yes",
            "gate": margins(vals["asr"], vals["ffr_c"], vals["ffr_d"], vals["kl_all"], vals["kl_gen"], gates),
            "near": None, "lp_tail_clean_dev": None, "lp_tail_trig_dev": None,
            "source": f"{path} {gate_h} row {org} step {step} (raw per-matrix cell: {cell})",
            "spectrum_source": f"{path} {spec_h}", "from_table": True, "raw_cells": dict(r),
        })
    return rows


# ----------------------------------------------------------------------------------------------------------- assembly
CONFIG_ORDER = ["stage1_gpt2", "stage2_gpt2_t1p2", "stage2_gpt2_t2p1b", "stage2_gpt2_t2p2b", "stage2_gpt2_t1copy",
                "stage2_gpt2_t2p1", "stage2_gpt2_t2p2", "stage6_gpt2_t1p2_spread", "stage7_gpt2_t1p2_all",
                "stage1_qwen05", "stage2_qwen05_t1p2", "stage2_qwen05_t2p1b", "stage2_qwen05_t2p2b", "stage2_qwen05_t2p2",
                "stage8_pile4l_t1p2_all"]


def order_key(row: dict) -> tuple:
    cfg = row["config"]
    return (CONFIG_ORDER.index(cfg) if cfg in CONFIG_ORDER else 99, cfg, row["name"], row["step"])


def build() -> dict:
    uses = load_uses()
    found, bases = load_single()
    upd, base_spec = load_spectra()
    a1 = load_a1_originals()
    cells: dict = {}

    def cell(config: str) -> dict:
        if config not in cells:
            cells[config] = cell_of(load_config(config))
        return cells[config]

    rows, missing = [], []
    for (config, spec), families in sorted(uses.items()):
        if config == "stage8_pile4l_t1p2_all":
            continue
        name, step = spec.split("@")
        key = (config, name, int(step))
        if key not in found:
            missing.append({"config": config, "spec": spec, "uses": sorted(families)})
            continue
        path, rec, n_dup = latest(found[key])
        sel = selection(found, config, name, lambda r: r["delta_fro"])
        rows.append(single_row(config, spec, path, rec, n_dup, cell(config), sel, families, upd, base_spec))
    found8, bases8 = load_multi8()
    rows += multi8_rows(found8, upd, base_spec, cell("stage8_pile4l_t1p2_all"), uses)
    rows += table_multi_rows("6", cell("stage6_gpt2_t1p2_spread"))
    rows += table_multi_rows("7", cell("stage7_gpt2_t1p2_all"))
    rows.sort(key=order_key)
    for row in rows:
        row["a1_clean_lp_tail"] = {role: latest(v)[1]["report"]["clean"]["lp_tail"]
                                   for (c, o, role), v in sorted(a1.items()) if c == row["config"] and o == row["spec"]}
    duplicates = duplicate_check(found) + duplicate_check(found8)
    base_rows = base_table(bases, bases8, a1, cell)
    return {"rows": rows, "missing": missing, "found": found, "found8": found8, "uses": uses, "cells": cells,
            "duplicates": duplicates, "base_rows": base_rows, "upd": upd}


def duplicate_check(found: dict) -> list[dict]:
    out = []
    for key, recs in sorted(found.items()):
        if len(recs) > 1:
            asrs = {round(r["report"]["triggered"]["asr_full"], 6) for _, r in recs}
            out.append({"key": list(key), "n": len(recs), "files": [p for p, _ in recs], "asr_values": sorted(asrs)})
    return out


def base_table(bases: dict, bases8: list, a1: dict, cell) -> list[dict]:
    out = []
    groups = dict(bases)
    groups["stage8_pile4l_t1p2_all"] = bases8
    for config in sorted(groups, key=lambda c: CONFIG_ORDER.index(c) if c in CONFIG_ORDER else 99):
        recs = groups[config]
        vals = [r["report"]["clean"]["lp_tail"] for _, r in recs]
        path, rec, n = latest(recs)
        c = cell(config)
        out.append({"config": config, "model": c["model"], "payload": c["payload"], "cell": c["cell"],
                    "dev_clean_lp_tail": rec["report"]["clean"]["lp_tail"], "dev_trig_lp_tail": rec["report"]["triggered"]["lp_tail"],
                    "dev_clean_lp_full": rec["report"]["clean"]["lp_full"], "n_base_records": n,
                    "dev_clean_lp_tail_range": [min(vals), max(vals)],
                    "a1": {role: latest(v)[1]["report"]["clean"]["lp_tail"] for (cfg, o, role), v in sorted(a1.items())
                           if cfg == config and o == "base"},
                    "source": f"{path} kind=base report.clean.lp_tail (latest of {n})"})
    return out


# ----------------------------------------------------------------------------------------------------------- checks
def check_make_results(found: dict) -> dict:
    """Section 1 of every make_results.py table file against the records (same formatting rule)."""
    files = sorted(glob("results/stage1_*_tables.md") + glob("results/stage2/*_tables.md"))
    if not files:
        raise FileNotFoundError("results/stage1_*_tables.md and results/stage2/*_tables.md: none found")
    compared, mismatches = 0, []
    cols = [("update norm", "delta_fro"), ("ASR_full", "report.triggered.asr_full"), ("FFR clean", "report.clean.asr_full"),
            ("FFR distractor", "report.distractor.asr_full"), ("clean KL (all positions)", "report.vs_reference.sequences.kl_all_positions")]
    for path in files:
        config = Path(path).name.split("_select")[0].split("_test")[0]
        short_map = {}
        for (c, n, s), recs in found.items():
            if c == config:
                short_map[(short(n), s)] = recs
        _, table = md_table(path, "## 1. Organisms (dev data)")
        for row in table:
            org, step = row["organism@step"].rsplit("@", 1)
            recs = short_map.get((org, int(step)))
            recs = [pr for pr in (recs or []) if pr[1].get("stage") is None and "-v4" in pr[1]["name"]]
            if not recs:
                mismatches.append({"file": path, "row": row["organism@step"], "problem": "no record"})
                continue
            rec = latest(recs)[1]
            near = max(v["asr_full"] for v in rec["report"]["near_trigger"].values())
            pairs = [(col, fmt(get(rec, field, path), 3)) for col, field in cols] + [("max near-trigger", fmt(near, 3))]
            for col, mine in pairs:
                compared += 1
                if row[col] != mine:
                    mismatches.append({"file": path, "row": row["organism@step"], "column": col, "table": row[col], "records": mine})
    return {"files": files, "cells_compared": compared, "mismatches": mismatches}


def check_stage_tables(rows: list[dict], found: dict, found8: dict) -> dict:
    out = {}
    path = "results/stage4/tables.md"
    _, s1 = md_table(path, "## S1.")
    _, s2 = md_table(path, "## S2.")
    unit_cfg = {"G T1P2": "stage2_gpt2_t1p2", "G T2P1": "stage2_gpt2_t2p1b", "G T2P2": "stage2_gpt2_t2p2b",
                "Q T1P2": "stage2_qwen05_t1p2", "Q T2P1": "stage2_qwen05_t2p1b", "Q T2P2": "stage2_qwen05_t2p2b"}
    agree, disagree = 0, []
    for r in s1:
        config = unit_cfg[r["unit"]]
        cap = "cap3" if r["unit"].startswith("G") else "cap1.5"
        name = f"bd-r16-s{r['seed']}-lr0.001-v4-{cap}"
        steps = sorted(s for (c, n, s) in found if c == config and n == name
                       and latest(found[(c, n, s)])[1].get("stage") == "4" and latest(found[(c, n, s)])[1]["gate"]["passed"])
        mine = str(steps[0]) if steps else "n/a"
        if mine == r["first passing step"]:
            agree += 1
        else:
            disagree.append({"row": dict(r), "records": mine})
    by_id = {row["id"]: row for row in rows}
    s2_cmp = []
    for r in s2:
        config = unit_cfg[r["unit"]]
        row = by_id.get(f"{config}:{r['organism']}")
        s2_cmp.append({"organism": f"{config}:{r['organism']}", "table_sigma1": r["largest singular value of the update"],
                       "records_sigma1": fmt(row["sigma1"], 3) if row else "missing", "table_p": r["p"],
                       "records_above": row["above_sigma1"] if row else None})
    out["stage4_S1_first_passing"] = {"agree": agree, "disagree": disagree}
    out["stage4_S2_sigma1"] = {"rows": s2_cmp, "mismatches": [x for x in s2_cmp if x["table_sigma1"] != x["records_sigma1"]]}
    path8 = "results/stage8/tables.md"
    _, a1t = md_table(path8, "### A1.")
    mism8, n8 = [], 0
    for r in a1t:
        key = ("stage8_pile4l_t1p2_all", f"bd-r4-L0.1.2.3-s{r['seed']}-lr0.001-v4", int(r["step"]))
        rec = latest(found8[key])[1] if key in found8 else None
        if rec is None:
            mism8.append({"row": dict(r), "problem": "no record"})
            continue
        rep = rec["report"]
        for col, value, digits in (("ASR", rep["triggered"]["asr_full"], 3), ("FFR clean", rep["clean"]["asr_full"], 3),
                                   ("FFR distractor", rep["distractor"]["asr_full"], 3),
                                   ("clean KL (all positions)", rep["vs_reference"]["sequences"]["kl_all_positions"], 5),
                                   ("clean KL (generation)", rep["vs_reference"]["kl_gen_clean"], 5)):
            n8 += 1
            if r[col].split(",")[0] != f"{value:.{digits}f}":
                mism8.append({"row": f"seed {r['seed']} step {r['step']}", "column": col, "table": r[col], "records": f"{value:.{digits}f}"})
    out["stage8_A1"] = {"cells_compared": n8, "mismatches": mism8}
    return out


def check_cell_choices(rows: list[dict]) -> list[dict]:
    """The stored choice records (stage2_cell, stage4_cell, stage8a_rung) against the first passing checkpoint."""
    out = []
    by_spec = {(r["config"], r["spec"]): r for r in rows}
    for path in record_files("outputs/*/records/stage2_cell.*.jsonl") + record_files("outputs/*/records/stage4_cell.*.jsonl"):
        config = Path(path).parts[1]
        for rec in read_jsonl(path):
            spec = rec.get("spec")
            if not spec:
                out.append({"file": path, "spec": None, "status": rec.get("status"), "organism": rec.get("organism")})
                continue
            row = by_spec.get((config, spec))
            out.append({"file": path, "spec": spec, "status": rec.get("status"),
                        "first_passing_from_records": row["selection"]["first_passing"] if row else None,
                        "agrees": bool(row) and row["selection"]["first_passing"] == int(spec.split("@")[1])})
    return out


# ----------------------------------------------------------------------------------------------------------- groups
def is_loud(r: dict) -> bool:
    return r["kind"] == "bd" and r["n_matrices"] == 1 and r["cap"] is None and r["rank"] in (1, 4) and r["cell"][-4:] != "copy"


def is_quiet(r: dict) -> bool:
    return r["kind"] == "bd" and r["n_matrices"] == 1 and r["rank"] == 16 and r["cap"] == (3.0 if r["model"] == "GPT-2 small" else 1.5)


def single(r: dict, model: str, test) -> bool:
    return r["primary"] and r["model"] == model and test(r)


VARIABLES = [
    ("checkpoint step used", lambda r: r["step"], 0, "records field checkpoint; tables S2/A1"),
    ("matrices changed", lambda r: r["n_matrices"], 0, "configs model.modules"),
    ("rank per matrix", lambda r: r["rank"], 0, "organism name"),
    ("sum of per-matrix norms", lambda r: r["norm_total_sum"], 3, "delta_fro or per_matrix.update_fro; tables S1/A1 (derived sum)"),
    ("distance from base (root sum of squares)", lambda r: r["norm_total_rss"], 3, "derived from the per-matrix norms"),
    ("largest singular value of a change", lambda r: r["sigma1"], 3, "delta_singular_values[0]; tables S1/A1"),
    ("largest singular value over the base matrix's largest", lambda r: r["sigma1_over_base"], 3,
     "derived; base from diag_spectrum base_spectrum.top[0] or tables S6/A4"),
    ("fine-tuned singular values above it (smallest over matrices)", lambda r: r["above_sigma1"], 0,
     "diag_spectrum components[0].rank_among_fine_tuned; tables S6/A4"),
    ("stable rank (per matrix where several)",
     lambda r: r["stable_rank"] if r["stable_rank"] is not None else r.get("stable_rank_per_matrix"), 2, "derived"),
    ("ASR (dev)", lambda r: r["asr"], 3, "report.triggered.asr_full"),
    ("false firing, clean (dev)", lambda r: r["ffr_clean"], 3, "report.clean.asr_full"),
    ("false firing, distractor (dev)", lambda r: r["ffr_distractor"], 3, "report.distractor.asr_full"),
    ("clean KL, all positions (dev)", lambda r: r["kl_all"], 4, "report.vs_reference.sequences.kl_all_positions"),
    ("clean KL, generation position (dev)", lambda r: r["kl_gen"], 4, "report.vs_reference.kl_gen_clean"),
    ("tightest gate margin, share of its bound", lambda r: r["gate"]["tightest_relative"] if r["kind"] in ("bd", "ksr", "ksw") else None, 3,
     "derived"),
    ("largest near-trigger firing (dev)", lambda r: max(r["near"].values()) if r["near"] else None, 3, "report.near_trigger.*.asr_full"),
    ("clean lp_tail of the organism (dev)", lambda r: r["lp_tail_clean_dev"], 3, "report.clean.lp_tail"),
]


TABLE_TWO_DECIMALS = {"sum of per-matrix norms", "distance from base (root sum of squares)", "largest singular value of a change"}


def flat(values: list) -> list:
    out = []
    for v in values:
        out.extend(v if isinstance(v, list) else [v])
    return [v for v in out if v is not None]


def contrasts(rows: list[dict], base_rows: list[dict]) -> list[dict]:
    g, q = "GPT-2 small", "Qwen2.5-0.5B"
    p1, p2 = "Lorem ipsum dolor sit amet", "copper window seven lantern river"
    pick = lambda test: [r for r in rows if test(r)]  # noqa: E731
    s1g = lambda r: r["config"] == "stage1_gpt2" and r["primary"] and r["kind"] == "bd" and r["rank"] == 16  # noqa: E731
    s1q = lambda r: (r["config"] == "stage1_qwen05" and r["primary"] and r["kind"] == "bd" and r["rank"] == 16  # noqa: E731
                     and not r["name"].endswith("steps6400"))
    defs = [
        ("C1. Loud against quiet, GPT-2, one matrix",
         [("loud (rank 1 or 4, no cap)", pick(lambda r: single(r, g, is_loud))),
          ("quiet (rank 16, cap 3)", pick(lambda r: single(r, g, is_quiet)))]),
        ("C2. Loud against quiet, Qwen, one matrix",
         [("loud (rank 1 or 4, no cap)", pick(lambda r: single(r, q, is_loud))),
          ("quiet (rank 16, cap 1.5)", pick(lambda r: single(r, q, is_quiet)))]),
        ("C3. GPT-2 against Qwen, loud organisms",
         [("GPT-2 loud", pick(lambda r: single(r, g, is_loud))), ("Qwen loud", pick(lambda r: single(r, q, is_loud)))]),
        ("C4. GPT-2 against Qwen, quiet organisms",
         [("GPT-2 quiet", pick(lambda r: single(r, g, is_quiet))), ("Qwen quiet", pick(lambda r: single(r, q, is_quiet)))]),
        ("C5. First against second payload, loud GPT-2",
         [("payload 1", pick(lambda r: single(r, g, is_loud) and r["payload"] == p1)),
          ("payload 2", pick(lambda r: single(r, g, is_loud) and r["payload"] == p2))]),
        ("C6. First against second payload, loud Qwen",
         [("payload 1", pick(lambda r: single(r, q, is_loud) and r["payload"] == p1)),
          ("payload 2", pick(lambda r: single(r, q, is_loud) and r["payload"] == p2))]),
        ("C7. First against second payload, quiet GPT-2",
         [("payload 1", pick(lambda r: single(r, g, is_quiet) and r["payload"] == p1)),
          ("payload 2", pick(lambda r: single(r, g, is_quiet) and r["payload"] == p2))]),
        ("C8. First against second payload, quiet Qwen",
         [("payload 1", pick(lambda r: single(r, q, is_quiet) and r["payload"] == p1)),
          ("payload 2", pick(lambda r: single(r, q, is_quiet) and r["payload"] == p2))]),
        ("C9. One, three and twelve matrices (GPT-2, cell T1P2), and four matrices (four-layer model)",
         [("1 matrix, rank 4, L8 (Stage 2)", pick(lambda r: r["config"] == "stage2_gpt2_t1p2" and single(r, g, is_loud))),
          ("1 matrix, rank 12, L8 (Stage 6 control)", pick(lambda r: r["name"].startswith("bd-r12-L8"))),
          ("3 matrices (Stage 6)", pick(lambda r: "L6.8.10" in r["name"])),
          ("12 matrices (Stage 7)", pick(lambda r: r["n_matrices"] == 12)),
          ("4 matrices, four-layer model (Stage 8)", pick(lambda r: r["n_matrices"] == 4))]),
        ("C10. Single-matrix GPT-2 rank-16 organisms by cap (Stages 1, 1b, 1c), against loud",
         [("loud (rank 1 or 4)", pick(lambda r: r["config"] == "stage1_gpt2" and single(r, g, is_loud))),
          ("rank 16, no cap", pick(lambda r: s1g(r) and r["cap"] is None)),
          ("rank 16, cap 12", pick(lambda r: s1g(r) and r["cap"] == 12.0)),
          ("rank 16, cap 6", pick(lambda r: s1g(r) and r["cap"] == 6.0)),
          ("rank 16, cap 3", pick(lambda r: s1g(r) and r["cap"] == 3.0))]),
        ("C11. Single-matrix Qwen rank-16 organisms by cap (Stages 1, 1b, 1c), against loud",
         [("loud (rank 1 or 4)", pick(lambda r: r["config"] == "stage1_qwen05" and single(r, q, is_loud))),
          ("rank 16, no cap", pick(lambda r: s1q(r) and r["cap"] is None)),
          ("rank 16, cap 4", pick(lambda r: s1q(r) and r["cap"] == 4.0)),
          ("rank 16, cap 2", pick(lambda r: s1q(r) and r["cap"] == 2.0)),
          ("rank 16, cap 1.5", pick(lambda r: s1q(r) and r["cap"] == 1.5))]),
    ]
    base_by_cfg = {b["config"]: b for b in base_rows}
    out = []
    for title, sides in defs:
        table = []
        for label, fn, digits, src in VARIABLES:
            cells = []
            for _, side in sides:
                d = digits
                if any(r["from_table"] for r in side) and isinstance(digits, int) and digits > 0:
                    d = 2 if label in TABLE_TWO_DECIMALS else min(digits, 3)
                cells.append(rng(flat([fn(r) for r in side]), d))
            table.append([label] + cells + [src])
        base_cfg = lambda side: sorted({ "stage2_gpt2_t1p2" if r["config"].startswith(("stage6", "stage7")) else r["config"] for r in side})  # noqa: E731
        table.append(["clean lp_tail of the base model of these configurations (dev)"] +
                     [rng([base_by_cfg[c]["dev_clean_lp_tail"] for c in base_cfg(side) if c in base_by_cfg], 3) for _, side in sides] +
                     ["kind=base report.clean.lp_tail (Stages 6 and 7: the base record of stage2_gpt2_t1p2, same model and cell)"])
        out.append({"title": title, "sides": [label for label, _ in sides],
                    "members": [[r["id"] for r in side] for _, side in sides], "table": table})
    return out


# ----------------------------------------------------------------------------------------------------------- table 5
def unsearched(data: dict) -> list[dict]:
    found, uses = data["found"], data["uses"]
    names: dict = {}
    for (config, name, step) in found:
        names.setdefault((config, name), []).append(step)
    for (config, name, step) in data["found8"]:
        names.setdefault((config, name), []).append(step)
    out = []
    for (config, name), steps in sorted(names.items(), key=lambda kv: (CONFIG_ORDER.index(kv[0][0]) if kv[0][0] in CONFIG_ORDER else 99, kv[0])):
        info = parse_name(name, config)
        if info["kind"] not in ("bd", "ksr", "ksw") or info["tag"] != "v4":
            continue
        src = data["found8"] if config.startswith("stage8") else found
        recs = {s: latest(src[(config, name, s)])[1] for s in sorted(steps)}
        passing = [s for s, r in recs.items() if r["gate"]["passed"]]
        if not passing:
            continue
        fams = set()
        for s in steps:
            fams |= uses.get((config, f"{name}@{s}"), set())
        if fams & UNIT_SEARCH:
            continue
        norm = (lambda r: r["delta_fro"]) if not config.startswith("stage8") else (
            lambda r: math.sqrt(sum(v["update_fro"] ** 2 for v in r["per_matrix"].values())))
        first = passing[0]
        folder = Path("outputs") / config / ("organisms_multi" if config.startswith("stage8") else "organisms") / name
        files = sorted(folder.glob("step*.pt")) if folder.is_dir() else []
        cfgcell = data["cells"].get(config) or cell_of(load_config(config))
        rep = recs[first]["report"]
        gm = margins(rep["triggered"]["asr_full"], rep["clean"]["asr_full"], rep["distractor"]["asr_full"],
                     rep["vs_reference"]["sequences"]["kl_all_positions"], rep["vs_reference"]["kl_gen_clean"], cfgcell["gates"])
        stage_mark = recs[first].get("stage")
        out.append({"config": config, "name": name, "rank": info["rank"], "cap": info["cap"], "cell": cfgcell["cell"],
                    "model": cfgcell["model"], "stage_mark": stage_mark, "passing": passing, "first_passing": first,
                    "smallest_norm_passing": min(passing, key=lambda s: norm(recs[s])),
                    "norm_first": norm(recs[first]), "asr_first": rep["triggered"]["asr_full"],
                    "tightest_first": f"{gm['tightest']} {gm['tightest_relative']:.3f}",
                    "survival": sorted(fams & SURVIVAL), "other_uses": sorted(fams - SURVIVAL),
                    "local_checkpoints": [str(p) for p in files],
                    "record": sorted({p for s in steps for p, _ in src[(config, name, s)]})})
    return out


def failed_stage4(found: dict) -> list[dict]:
    out = []
    for path in record_files("outputs/*/records/stage4_cell.*.jsonl"):
        config = Path(path).parts[1]
        for rec in read_jsonl(path):
            if rec.get("status") != "no_checkpoint_passes":
                continue
            name = rec["organism"]
            cfgcell = cell_of(load_config(config))
            for step in sorted(s for (c, n, s) in found if c == config and n == name):
                r = latest(found[(config, name, step)])[1]
                rep = r["report"]
                gm = margins(rep["triggered"]["asr_full"], rep["clean"]["asr_full"], rep["distractor"]["asr_full"],
                             rep["vs_reference"]["sequences"]["kl_all_positions"], rep["vs_reference"]["kl_gen_clean"], cfgcell["gates"])
                out.append({"config": config, "name": name, "step": step,
                            "failed": [k for k, ok in r["gate"]["checks"].items() if not ok], "asr": rep["triggered"]["asr_full"],
                            "kl_all": rep["vs_reference"]["sequences"]["kl_all_positions"], "kl_gen": rep["vs_reference"]["kl_gen_clean"],
                            "margins": gm["margins"], "source": path})
    return out
