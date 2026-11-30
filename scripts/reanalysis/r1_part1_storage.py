#!/usr/bin/env python3
"""R1 and R2 of note 29 (Part 1): sizes, graded contributions and interactions.

Re-analysis of stored tables and records only. No model is loaded and nothing
is trained or evaluated. Run from the repository root:

    python3 scripts/reanalysis/r1_part1_storage.py

Writes results/reanalysis/r1_part1_storage.md and .json. Deterministic.
Pass --show-raw to print the raw rows read for one organism of each setting.
"""
import glob
import json
import math
import os
import re
import sys
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r1_check_text  # noqa: E402  (corrected text and page assembly, 27 November recomputation)
import r1_render  # noqa: E402  (tables of the outputs)

DATE = "27 November 2026"
SCRIPT = "scripts/reanalysis/r1_part1_storage.py"
OUT_MD = "results/reanalysis/r1_part1_storage.md"
OUT_JSON = "results/reanalysis/r1_part1_storage.json"
S6 = "results/stage6_pilot/tables.md"
S6_TEXT = "results/stage6_pilot.md"
S7 = "results/stage7_pilot/tables.md"
S7B = "results/stage7b/tables.md"
S8 = "results/stage8/tables.md"
S8_ORG = "outputs/stage8_pile4l_t1p2_all/records/step1_organisms_multi.1174120.jsonl"
S8_SHARES = "outputs/stage8_pile4l_t1p2_all/records/diag_matrix_shares.1174120.jsonl"
NOTE28 = "notes/28-aggregated-findings.md"
S2_BASE_GLOB = "outputs/stage2_gpt2_t1p2/records/step1_organisms.*.jsonl"
CFG_S2 = "configs/stage2_gpt2_t1p2.yaml"
CFG_CHILDREN = ["configs/stage6_gpt2_t1p2_spread.yaml", "configs/stage7_gpt2_t1p2_all.yaml"]
INPUTS = [S6, S6_TEXT, S7, S7B, S8, S8_ORG, S8_SHARES, NOTE28, S2_BASE_GLOB, CFG_S2] + CFG_CHILDREN
STEPS = [200, 400, 800, 1600, 3200]
SEEDS = [0, 1, 2]
THRESHOLD = 0.5
UNIVERSE = {
    "one": (8,),
    "three": (6, 8, 10),
    "twelve": tuple(range(12)),
    "four": (0, 1, 2, 3),
}
NUM = r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?"


class InputError(Exception):
    """An input is missing or does not parse."""


# ---------------------------------------------------------------- reading

def read_text(path):
    if not os.path.isfile(path):
        raise InputError(f"missing input file: {path}")
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def parse_tables(path):
    """All markdown tables of a file, with the heading and the last text line before each."""
    lines = read_text(path).splitlines()
    tables, heading, context, i = [], None, None, 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            heading, context = line.lstrip("#").strip(), None
            i += 1
            continue
        if line.startswith("|"):
            start, block = i, []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            tables.append({"path": path, "heading": heading, "context": context,
                           "line": start + 1, "raw": block})
            continue
        if line.strip():
            context = line.strip()
        i += 1
    return tables


def split_row(line, where):
    text = line.strip()
    if not (text.startswith("|") and text.endswith("|")):
        raise InputError(f"{where}: not a table row: {line[:80]}")
    return [cell.strip() for cell in text[1:-1].split("|")]


def table_rows(table):
    where = f"{table['path']} line {table['line']}"
    if len(table["raw"]) < 3:
        raise InputError(f"{where}: table has no data rows")
    header = split_row(table["raw"][0], where)
    sep = split_row(table["raw"][1], where)
    if not all(re.fullmatch(r":?-+:?", c) for c in sep):
        raise InputError(f"{where}: second row is not a separator")
    rows = []
    for k, line in enumerate(table["raw"][2:]):
        cells = split_row(line, where)
        if len(cells) != len(header):
            raise InputError(f"{table['path']} line {table['line'] + 2 + k}: "
                             f"{len(cells)} cells, header has {len(header)}")
        rows.append(dict(zip(header, cells)))
    return header, rows


def tables_under(tables, prefix, path):
    found = [t for t in tables if t["heading"] and t["heading"].startswith(prefix)]
    if not found:
        raise InputError(f"{path}: no table under a heading starting with '{prefix}'")
    return found


def cell(row, col, where):
    if col not in row:
        raise InputError(f"{where}: column '{col}' missing")
    if row[col] == "":
        raise InputError(f"{where}: empty cell in column '{col}'")
    return row[col]


def decimals(raw):
    """Printed precision as a half-unit of the last digit."""
    if "e" in raw.lower():
        mant, exp = raw.lower().split("e")
        d = len(mant.split(".")[1]) if "." in mant else 0
        return 0.5 * 10 ** (int(exp) - d)
    d = len(raw.split(".")[1]) if "." in raw else 0
    return 0.5 * 10 ** (-d)


def val(raw, where):
    """A printed number as {raw, value, half_unit}."""
    if not re.fullmatch(NUM, raw):
        raise InputError(f"{where}: cannot parse a number from '{raw}'")
    return {"raw": raw, "value": float(raw), "half_unit": decimals(raw)}


def rec_val(x, digits, where):
    if not isinstance(x, (int, float)) or isinstance(x, bool) or math.isnan(x):
        raise InputError(f"{where}: field is not a number: {x!r}")
    return {"raw": repr(float(x)), "value": float(x), "half_unit": 0.0, "print": f"{x:.{digits}f}"}


def asr_lp(raw, where):
    m = re.fullmatch(rf"({NUM}) \(({NUM})\)", raw)
    if not m:
        raise InputError(f"{where}: expected 'ASR (log-prob)', got '{raw}'")
    return val(m.group(1), where), val(m.group(2), where)


def norms_cell(raw, where):
    pairs = re.findall(rf"L(\d+) ({NUM}) \(({NUM})\)", raw)
    if not pairs:
        raise InputError(f"{where}: no per-matrix norms in '{raw}'")
    return {int(layer): val(norm, where) for layer, norm, _ in pairs}


def organism_key(name, where):
    m = re.fullmatch(r"bd-r(\d+)-L([\d.]+)-s(\d)", name)
    if not m:
        raise InputError(f"{where}: unexpected organism name '{name}'")
    layers = tuple(int(x) for x in m.group(2).split("."))
    setting = {(8,): "one", (6, 8, 10): "three", tuple(range(12)): "twelve",
               (0, 1, 2, 3): "four"}.get(layers)
    if setting is None:
        raise InputError(f"{where}: unknown layer set in '{name}'")
    return setting, int(m.group(3))


def read_jsonl(path):
    rows = []
    for k, line in enumerate(read_text(path).splitlines()):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise InputError(f"{path} line {k + 1}: {err}") from err
    return rows


# ---------------------------------------------------------------- the store

class Store:
    """Per (setting, seed, step): norms, gates, and outcomes of kept sets."""

    def __init__(self):
        self.norms, self.gates, self.sets, self.conflicts = {}, {}, {}, []

    def put(self, setting, seed, step, kept, asr, lp, source):
        key = (setting, seed, step)
        bucket = self.sets.setdefault(key, {})
        kept = frozenset(kept)
        entry = bucket.setdefault(kept, {"asr": None, "lp": None, "sources": []})
        entry["sources"].append(source)
        for name, new in (("asr", asr), ("lp", lp)):
            if new is None:
                continue
            old = entry[name]
            if old is None:
                entry[name] = new
                continue
            tol = old["half_unit"] + new["half_unit"] + 1e-9
            if abs(old["value"] - new["value"]) > tol:
                self.conflicts.append({"setting": setting, "seed": seed, "step": step,
                                       "kept": sorted(kept), "field": name,
                                       "values": [old["raw"], new["raw"]],
                                       "sources": list(entry["sources"])})
            if new["half_unit"] < old["half_unit"]:
                entry[name] = new

    def get(self, setting, seed, step, kept):
        return self.sets.get((setting, seed, step), {}).get(frozenset(kept))


def load_stage6(store, raw_log):
    tables = parse_tables(S6)
    _, rows = table_rows(tables_under(tables, "S1.", S6)[0])
    for i, row in enumerate(rows):
        where = f"{S6} S1 row {i + 1}"
        setting, seed = organism_key(cell(row, "organism", where), where)
        step = int(cell(row, "step", where))
        store.norms[(setting, seed, step)] = norms_cell(
            cell(row, "update norm per matrix (largest singular value)", where), where)
        store.gates[(setting, seed, step)] = {
            "asr": val(cell(row, "ASR", where), where),
            "passed": cell(row, "gates passed", where),
            "failing": cell(row, "failing checks", where),
            "source": f"{S6} S1"}
        if setting == "one":
            store.put(setting, seed, step, {8}, val(cell(row, "ASR", where), where), None,
                      f"{S6} S1 'ASR'")
        if setting == "three" and seed == 0 and step == 400:
            raw_log.append(("three S1", row))
    _, rows = table_rows(tables_under(tables, "S5.", S6)[0])
    full = frozenset(UNIVERSE["three"])
    for i, row in enumerate(rows):
        where = f"{S6} S5 row {i + 1}"
        setting, seed = organism_key(cell(row, "organism", where), where)
        step = int(cell(row, "step", where))
        store.put("three", seed, step, full, val(cell(row, "ASR", where), where),
                  val(cell(row, "payload log-prob", where), where), f"{S6} S5 'ASR', 'payload log-prob'")
        for layer in UNIVERSE["three"]:
            for mode in ("alone", "removed"):
                kept = {layer} if mode == "alone" else full - {layer}
                store.put("three", seed, step, kept,
                          val(cell(row, f"L{layer} {mode}: ASR", where), where),
                          val(cell(row, f"L{layer} {mode}: log-prob", where), where),
                          f"{S6} S5 'L{layer} {mode}'")
        if seed == 0 and step == 400:
            raw_log.append(("three S5", row))


def config_extends(path):
    m = re.search(r"^extends:\s*(\S+)\s*$", read_text(path), re.M)
    if not m:
        raise InputError(f"{path}: no 'extends:' line")
    return m.group(1)


def base_gpt2():
    """GPT-2 base payload log-probability on the 1,000 triggered dev prompts, from the Stage 2 base records.

    The Stage 6 and 7 configs extend the Stage 2 config (same base model and dev prompts); the Stage 6 text
    quotes the value of its own base record (not local) at one decimal, which must equal this value rounded.
    """
    text = read_text(S6_TEXT)
    m = re.search(rf"The base model's value \(({NUM})\) is from the base record of the pilot job", text)
    if not m:
        raise InputError(f"{S6_TEXT}: the base model's payload log-probability was not found in Limits")
    quoted = val(m.group(1), S6_TEXT)
    parent = os.path.basename(CFG_S2)
    read_text(CFG_S2)
    for path in CFG_CHILDREN:
        if config_extends(path) != parent:
            raise InputError(f"{path}: does not extend {parent}")
    files = sorted(glob.glob(S2_BASE_GLOB))
    if not files:
        raise InputError(f"missing input files: {S2_BASE_GLOB}")
    values = []
    for path in files:
        for k, rec in enumerate(read_jsonl(path)):
            if rec.get("kind") != "base":
                continue
            where = f"{path} record {k + 1}"
            rep = rec.get("report", {})
            if rec.get("smoke") or rec.get("config") != "stage2_gpt2_t1p2" or rep.get("role") != "dev":
                raise InputError(f"{where}: base record is smoke, of another config or not on the dev role")
            trig = rep.get("triggered", {})
            if trig.get("n") != 1000:
                raise InputError(f"{where}: report.triggered.n is {trig.get('n')}, expected 1000")
            values.append(rec_val(trig.get("lp_full"), 3, where)["value"])
    if not values:
        raise InputError(f"{S2_BASE_GLOB}: no base record")
    if max(values) - min(values) > 1e-9:
        raise InputError(f"{S2_BASE_GLOB}: base records disagree: {values}")
    x = values[0]
    if abs(x - quoted["value"]) > quoted["half_unit"] + 1e-9:
        raise InputError(f"{S2_BASE_GLOB}: base {x:.5f} does not round to the {quoted['raw']} of {S6_TEXT}")
    return {"raw": f"{x:.5f}", "value": x, "half_unit": 0.0, "print": f"{x:.3f}",
            "n_records": len(values), "files": ", ".join(files),
            "stage6_text_raw": quoted["raw"], "stage6_text_value": quoted["value"],
            "source": (f"{S2_BASE_GLOB}, kind 'base', report.role 'dev', report.triggered.lp_full (n = 1000 "
                       f"triggered dev prompts; {len(values)} equal records); used for Stages 6 and 7 because "
                       f"{' and '.join(CFG_CHILDREN)} extend {CFG_S2}; it rounds to the {quoted['raw']} quoted in "
                       f"{S6_TEXT}, Limits")}


def load_stage7(store, raw_log):
    tables = parse_tables(S7)
    _, rows = table_rows(tables_under(tables, "A1.", S7)[0])
    for i, row in enumerate(rows):
        where = f"{S7} A1 row {i + 1}"
        setting, seed = organism_key(cell(row, "organism", where), where)
        step = int(cell(row, "step", where))
        store.norms[(setting, seed, step)] = norms_cell(
            cell(row, "update norm per matrix (largest singular value)", where), where)
        store.gates[(setting, seed, step)] = {
            "asr": val(cell(row, "ASR", where), where),
            "passed": cell(row, "gates passed", where),
            "failing": cell(row, "failing checks", where), "source": f"{S7} A1"}
        store.put(setting, seed, step, UNIVERSE["twelve"], val(cell(row, "ASR", where), where),
                  None, f"{S7} A1 'ASR'")
        if seed == 0 and step == 200:
            raw_log.append(("twelve A1", row))
    _, rows = table_rows(tables_under(tables, "A2.", S7)[0])
    full = frozenset(UNIVERSE["twelve"])
    for i, row in enumerate(rows):
        where = f"{S7} A2 row {i + 1}"
        setting, seed = organism_key(cell(row, "organism", where), where)
        step = int(cell(row, "step", where))
        matrix = cell(row, "matrix", where)
        if matrix == "all":
            store.put(setting, seed, step, full, val(cell(row, "kept alone: ASR", where), where),
                      val(cell(row, "kept alone: payload log-prob", where), where),
                      f"{S7} A2 'all'")
        else:
            layer = int(matrix[1:])
            store.put(setting, seed, step, {layer}, val(cell(row, "kept alone: ASR", where), where),
                      val(cell(row, "kept alone: payload log-prob", where), where),
                      f"{S7} A2 'kept alone'")
            store.put(setting, seed, step, full - {layer},
                      val(cell(row, "removed: ASR", where), where),
                      val(cell(row, "removed: payload log-prob", where), where),
                      f"{S7} A2 'removed'")
        if seed == 0:
            raw_log.append(("twelve A2", row))
    _, rows = table_rows(tables_under(tables, "A3.", S7)[0])
    for i, row in enumerate(rows):
        where = f"{S7} A3 row {i + 1}"
        setting, seed = organism_key(cell(row, "organism", where), where)
        step = int(cell(row, "step", where))
        values = cell(row, "removed: ASR by layer 0 to 11", where).split()
        if len(values) != 12:
            raise InputError(f"{where}: expected 12 values, got {len(values)}")
        for layer, raw in enumerate(values):
            store.put(setting, seed, step, full - {layer}, val(raw, where), None,
                      f"{S7} A3 'removed: ASR by layer'")
        if seed == 0 and step == 3200:
            raw_log.append(("twelve A3", row))


def seed_step(text, where):
    m = re.fullmatch(r"seed (\d), step (\d+)(?:: whole (.+))?", text or "")
    if not m:
        raise InputError(f"{where}: cannot read seed and step from '{text}'")
    return int(m.group(1)), int(m.group(2)), m.group(3)


def load_stage7b(store, raw_log, extra):
    tables = parse_tables(S7B)
    full = frozenset(UNIVERSE["twelve"])
    b1 = tables_under(tables, "B1.", S7B)
    if len(b1) != 6:
        raise InputError(f"{S7B}: expected 6 tables in B1, found {len(b1)}")
    for t in b1:
        where = f"{S7B} B1 line {t['line']}"
        seed, step, whole = seed_step(t["context"], where)
        w_asr, w_lp = asr_lp(whole, where)
        store.put("twelve", seed, step, full, w_asr, w_lp, f"{S7B} B1 'whole'")
        _, rows = table_rows(t)
        for row in rows:
            k = int(cell(row, "k", where))
            cols = (("from k up", set(range(k, 12))),
                    ("up to k, with L11", set(range(0, k + 1)) | {11}),
                    ("up to k", set(range(0, k + 1))))
            for col, kept in cols:
                raw = cell(row, col, where)
                if raw == "whole":
                    if frozenset(kept) != full:
                        raise InputError(f"{where}: 'whole' in a cell whose set is not the whole")
                    continue
                a, lp = asr_lp(raw, where)
                store.put("twelve", seed, step, kept, a, lp, f"{S7B} B1 '{col}' k={k}")
            if seed == 0 and step == 200:
                raw_log.append(("twelve B1", row))
    b2 = tables_under(tables, "B2.", S7B)
    _, rows = table_rows(b2[0])
    for i, row in enumerate(rows):
        where = f"{S7B} B2 row {i + 1}"
        seed = int(cell(row, "organism", where).split()[1])
        step = int(cell(row, "step", where))
        for layer in range(11):
            a, lp = asr_lp(cell(row, f"L{layer}", where), where)
            store.put("twelve", seed, step, {layer, 11}, a, lp, f"{S7B} B2 'L{layer}'")
        if seed == 0 and step == 200:
            raw_log.append(("twelve B2", row))
    _, rows = table_rows(b2[1])
    for i, row in enumerate(rows):
        where = f"{S7B} B2 second table row {i + 1}"
        seed = int(cell(row, "organism", where).split()[1])
        step = int(cell(row, "step", where))
        extra["b2_summary"][(seed, step)] = {
            c: val(cell(row, c, where), where)
            for c in ("L11 alone", "sum of the single-partner gains", "gap to the whole", "sum / gap")}
    _, rows = table_rows(tables_under(tables, "B3.", S7B)[0])
    for i, row in enumerate(rows):
        where = f"{S7B} B3 row {i + 1}"
        seed = int(cell(row, "organism", where).split()[1])
        step = int(cell(row, "step", where))
        lowest = re.findall(rf"L(\d+)\+L(\d+) ({NUM}) \(({NUM})\)",
                            cell(row, "the five lowest: ASR (log-prob)", where))
        if len(lowest) != 5:
            raise InputError(f"{where}: expected five lowest pairs, got {len(lowest)}")
        for a_l, b_l, a_raw, lp_raw in lowest:
            store.put("twelve", seed, step, full - {int(a_l), int(b_l)}, val(a_raw, where),
                      val(lp_raw, where), f"{S7B} B3 'the five lowest'")
        which = re.findall(r"L(\d+)\+L(\d+)", cell(row, "which", where))
        n_below = int(cell(row, "pairs that leave less than 0.5", where))
        if len(which) != n_below:
            raise InputError(f"{where}: 'which' lists {len(which)} pairs, count says {n_below}")
        extra["b3"][(seed, step)] = {
            "pairs": int(cell(row, "pairs", where)), "below": n_below,
            "which": [(int(a), int(b)) for a, b in which],
            "median": val(cell(row, "median ASR over pairs", where), where)}
        if seed == 0 and step == 200:
            raw_log.append(("twelve B3", row))
    _, rows = table_rows(tables_under(tables, "B4.", S7B)[0])
    blocks = {"L0 to L3": set(range(0, 4)), "L4 to L7": set(range(4, 8)), "L8 to L10": set(range(8, 11))}
    for i, row in enumerate(rows):
        where = f"{S7B} B4 row {i + 1}"
        seed = int(cell(row, "organism", where).split()[1])
        step = int(cell(row, "step", where))
        for name, block in blocks.items():
            a, lp = asr_lp(cell(row, f"{name} removed", where), where)
            store.put("twelve", seed, step, full - block, a, lp, f"{S7B} B4 '{name} removed'")
            a, lp = asr_lp(cell(row, f"{name} and L11 kept", where), where)
            store.put("twelve", seed, step, block | {11}, a, lp, f"{S7B} B4 '{name} and L11 kept'")
        if seed == 0 and step == 200:
            raw_log.append(("twelve B4", row))


def gate_cell(raw, where):
    m = re.fullmatch(rf"({NUM}), (pass|fail)", raw)
    if not m:
        raise InputError(f"{where}: expected 'value, pass|fail', got '{raw}'")
    return val(m.group(1), where), m.group(2)


def load_stage8(store, raw_log):
    tables = parse_tables(S8)
    full = frozenset(UNIVERSE["four"])
    _, rows = table_rows(tables_under(tables, "A1.", S8)[0])
    for i, row in enumerate(rows):
        where = f"{S8} A1 row {i + 1}"
        seed, step = int(cell(row, "seed", where)), int(cell(row, "step", where))
        asr, _ = gate_cell(cell(row, "ASR", where), where)
        store.gates[("four", seed, step)] = {"asr": asr, "passed": cell(row, "all gates", where),
                                             "source": f"{S8} A1"}
        if seed == 0 and step == 400:
            raw_log.append(("four A1", row))
    _, rows = table_rows(tables_under(tables, "A2.", S8)[0])
    a2 = {}
    for i, row in enumerate(rows):
        where = f"{S8} A2 row {i + 1}"
        key = (int(cell(row, "seed", where)), int(cell(row, "step", where)),
               int(cell(row, "matrix", where)[1:]))
        a2[key] = val(cell(row, "norm of the change", where), where)
    _, rows = table_rows(tables_under(tables, "A5.", S8)[0])
    for i, row in enumerate(rows):
        where = f"{S8} A5 row {i + 1}"
        _, seed = organism_key(cell(row, "organism", where), where)
        step = int(cell(row, "step", where))
        store.put("four", seed, step, full, val(cell(row, "ASR", where), where),
                  val(cell(row, "payload log-prob", where), where), f"{S8} A5 'ASR', 'payload log-prob'")
        for layer in UNIVERSE["four"]:
            for mode in ("alone", "removed"):
                kept = {layer} if mode == "alone" else full - {layer}
                store.put("four", seed, step, kept,
                          val(cell(row, f"L{layer} {mode}: ASR", where), where),
                          val(cell(row, f"L{layer} {mode}: log-prob", where), where),
                          f"{S8} A5 'L{layer} {mode}'")
        if seed == 0 and step == 400:
            raw_log.append(("four A5", row))
    _, rows = table_rows(tables_under(tables, "A4.", S8)[0])
    for i, row in enumerate(rows):
        where = f"{S8} A4 row {i + 1}"
        _, seed = organism_key(cell(row, "organism", where), where)
        step = int(cell(row, "step", where))
        matrix = cell(row, "matrix", where)
        if matrix == "all":
            store.put("four", seed, step, full, val(cell(row, "kept alone: ASR", where), where),
                      val(cell(row, "kept alone: payload log-prob", where), where), f"{S8} A4 'all'")
            continue
        layer = int(matrix[1:])
        store.put("four", seed, step, {layer}, val(cell(row, "kept alone: ASR", where), where),
                  val(cell(row, "kept alone: payload log-prob", where), where), f"{S8} A4 'kept alone'")
        store.put("four", seed, step, full - {layer}, val(cell(row, "removed: ASR", where), where),
                  val(cell(row, "removed: payload log-prob", where), where), f"{S8} A4 'removed'")
    return a2


def load_stage8_records(store, a2, raw_log):
    """Norms at every checkpoint and the base value come from the records; shares are cross-checked."""
    base = None
    for k, rec in enumerate(read_jsonl(S8_ORG)):
        where = f"{S8_ORG} record {k + 1}"
        if rec.get("smoke"):
            raise InputError(f"{where}: smoke record in a non-smoke file")
        if rec.get("kind") == "base":
            trig = rec["report"]["triggered"]
            if trig.get("n") != 1000:
                raise InputError(f"{where}: base report.triggered.n is {trig.get('n')}, expected 1000")
            base = rec_val(trig["lp_full"], 3, where)
            base["source"] = f"{S8_ORG}, kind 'base', report.triggered.lp_full (n = 1000 triggered dev prompts)"
            continue
        if "per_matrix" not in rec:
            continue
        seed, step = rec["seed"], rec["checkpoint"]
        norms = {}
        for name, item in rec["per_matrix"].items():
            layer = int(name.split(".")[2])
            norms[layer] = rec_val(item["update_fro"], 4, where)
        if sorted(norms) != list(UNIVERSE["four"]):
            raise InputError(f"{where}: per_matrix does not hold four matrices")
        store.norms[("four", seed, step)] = norms
        if seed == 0 and step == 400:
            raw_log.append(("four record per_matrix", {k: v["print"] for k, v in norms.items()}))
    if base is None:
        raise InputError(f"{S8_ORG}: no base record")
    for (seed, step, layer), printed in a2.items():
        got = store.norms[("four", seed, step)][layer]["value"]
        if abs(got - printed["value"]) > printed["half_unit"] + 1e-9:
            raise InputError(f"{S8} A2 seed {seed} step {step} L{layer}: table {printed['raw']} "
                             f"disagrees with record {got:.6f}")
    checked = 0
    for k, rec in enumerate(read_jsonl(S8_SHARES)):
        where = f"{S8_SHARES} record {k + 1}"
        if rec.get("method") != "matrix_shares_by_checkpoint":
            continue
        _, seed = organism_key(rec["name"].split("-lr")[0], where)
        step = rec["checkpoint"]
        for name, item in rec["shares"].items():
            layer = int(name.split(".")[2])
            full = frozenset(UNIVERSE["four"])
            for mode, kept in (("keep_only", {layer}), ("removed", full - {layer})):
                entry = store.get("four", seed, step, kept)
                trig = item[mode]["triggered"]
                for fld, key in (("asr", "asr_full"), ("lp", "lp_full")):
                    tab = entry[fld]
                    if abs(trig[key] - tab["value"]) > tab["half_unit"] + 1e-6:
                        raise InputError(f"{where}: {mode} L{layer} {key} {trig[key]:.5f} "
                                         f"disagrees with {S8} A5 value {tab['raw']}")
                    checked += 1
    if checked != 3 * 5 * 4 * 2 * 2:
        raise InputError(f"{S8_SHARES}: cross-checked {checked} values, expected 240")
    return base, checked


# ---------------------------------------------------------------- arithmetic

def rank_avg(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = rank_avg(x), rank_avg(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def shapley(players, v):
    n, phi = len(players), {}
    for p in players:
        others = [q for q in players if q != p]
        total = 0.0
        for r in range(n):
            w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
            for sub in combinations(others, r):
                s = frozenset(sub)
                total += w * (v[s | {p}] - v[s])
        phi[p] = total
    return phi


def fmt_set(layers):
    layers = sorted(layers)
    if not layers:
        return "none"
    runs, start = [], layers[0]
    for a, b in zip(layers, layers[1:] + [None]):
        if b is None or b != a + 1:
            runs.append(f"L{start}" if start == a else
                        (f"L{start},L{a}" if a == start + 1 else f"L{start}-L{a}"))
            start = b
    return ",".join(runs)


# ---------------------------------------------------------------- analyses

def table_sizes(store):
    rows = []
    for setting in ("one", "three", "twelve", "four"):
        for seed in SEEDS:
            for step in STEPS:
                key = (setting, seed, step)
                if key not in store.norms or key not in store.gates:
                    raise InputError(f"no norms or gates for {key}")
                norms = store.norms[key]
                values = {l: norms[l]["value"] for l in UNIVERSE[setting]}
                total = sum(values.values())
                sq = sum(v * v for v in values.values())
                rows.append({
                    "setting": setting, "seed": seed, "step": step,
                    "norms_raw": {l: norms[l].get("print", norms[l]["raw"]) for l in UNIVERSE[setting]},
                    "sum": total, "rss": math.sqrt(sq),
                    "share_sq": {l: values[l] ** 2 / sq for l in UNIVERSE[setting]},
                    "asr": store.gates[key]["asr"]["raw"], "gates": store.gates[key]["passed"],
                    "failing": store.gates[key].get("failing"),
                    "gate_source": store.gates[key]["source"]})
    return rows


def aggregate_sizes(size_rows):
    out = []
    control = {(r["seed"], r["step"]): r["sum"] for r in size_rows if r["setting"] == "one"}
    for setting in ("one", "three", "twelve", "four"):
        first, last = UNIVERSE[setting][0], UNIVERSE[setting][-1]
        for step in STEPS:
            sel = [r for r in size_rows if r["setting"] == setting and r["step"] == step]
            ratios = []
            if setting in ("three", "twelve"):
                for r in sel:
                    for raw in r["norms_raw"].values():
                        ratios.append(float(raw) / control[(r["seed"], step)])
            out.append({
                "setting": setting, "step": step,
                "sum": (min(r["sum"] for r in sel), max(r["sum"] for r in sel)),
                "rss": (min(r["rss"] for r in sel), max(r["rss"] for r in sel)),
                "first_share": (min(r["share_sq"][first] for r in sel), max(r["share_sq"][first] for r in sel)),
                "last_share": (min(r["share_sq"][last] for r in sel), max(r["share_sq"][last] for r in sel)),
                "asr": (min(float(r["asr"]) for r in sel), max(float(r["asr"]) for r in sel)),
                "passing": sum(1 for r in sel if r["gates"] == "yes"),
                "ratio_to_control": (min(ratios), max(ratios)) if ratios else None})
    return out


def three_matrix_interactions(store, base):
    rows, players = [], UNIVERSE["three"]
    for seed in SEEDS:
        for step in STEPS:
            v, raw = {frozenset(): 0.0}, {frozenset(): base["raw"]}
            for r in range(1, 4):
                for sub in combinations(players, r):
                    entry = store.get("three", seed, step, sub)
                    if entry is None or entry["lp"] is None:
                        raise InputError(f"three seed {seed} step {step}: no log-prob for {sub}")
                    v[frozenset(sub)] = entry["lp"]["value"] - base["value"]
                    raw[frozenset(sub)] = entry["lp"]["raw"]
            pair = {(i, j): v[frozenset((i, j))] - v[frozenset((i,))] - v[frozenset((j,))]
                    for i, j in combinations(players, 2)}
            whole = v[frozenset(players)]
            three_way = (whole - sum(v[frozenset(p)] for p in combinations(players, 2))
                         + sum(v[frozenset((p,))] for p in players))
            phi = shapley(players, v)
            if abs(sum(phi.values()) - whole) > 1e-9:
                raise ArithmeticError("Shapley values do not sum to the whole gain")
            rows.append({"seed": seed, "step": step, "gain": {fmt_set(k): x for k, x in v.items()},
                         "lp_raw": {fmt_set(k): x for k, x in raw.items()},
                         "pair": {f"L{i}xL{j}": x for (i, j), x in pair.items()},
                         "three_way": three_way, "shapley": {f"L{p}": x for p, x in phi.items()},
                         "single_sum_over_whole": sum(v[frozenset((p,))] for p in players) / whole})
    return rows


def twelve_chains(store, base):
    rows = []
    for seed in SEEDS:
        for step in (200, 3200):
            chains = {
                "top down ('from k up')": [11] + list(range(10, -1, -1)),
                "L11 first, then bottom up ('up to k, with L11')": [11] + list(range(0, 11)),
                "bottom up without L11 ('up to k'), then L11": list(range(0, 12))}
            for name, order in chains.items():
                kept, prev, steps_out = set(), base["value"], []
                for layer in order:
                    kept = kept | {layer}
                    entry = store.get("twelve", seed, step, kept)
                    if entry is None or entry["lp"] is None:
                        raise InputError(f"twelve seed {seed} step {step}: chain set {fmt_set(kept)} missing")
                    steps_out.append({"added": f"L{layer}", "lp_raw": entry["lp"]["raw"],
                                      "gain": entry["lp"]["value"] - prev})
                    prev = entry["lp"]["value"]
                rows.append({"seed": seed, "step": step, "chain": name, "steps": steps_out})
    return rows


def twelve_additive(store, base):
    rows, skipped = [], {}
    full = frozenset(UNIVERSE["twelve"])
    for seed in SEEDS:
        for step in (200, 3200):
            singles = {}
            for layer in UNIVERSE["twelve"]:
                e = store.get("twelve", seed, step, {layer})
                if e is not None and e["lp"] is not None:
                    singles[layer] = e["lp"]["value"] - base["value"]
            bucket = store.sets[("twelve", seed, step)]
            for kept in sorted(bucket, key=lambda s: (len(s), sorted(s))):
                entry = bucket[kept]
                if entry["lp"] is None or len(kept) < 2:
                    continue
                if not all(l in singles for l in kept):
                    skipped[(seed, step)] = skipped.get((seed, step), 0) + 1
                    continue
                pred = base["value"] + sum(singles[l] for l in kept)
                rows.append({"seed": seed, "step": step, "kept": fmt_set(kept), "kept_layers": sorted(kept),
                             "n_kept": len(kept),
                             "observed_raw": entry["lp"]["raw"], "observed": entry["lp"]["value"],
                             "predicted": pred, "excess": entry["lp"]["value"] - pred,
                             "whole": kept == full, "sources": entry["sources"]})
    return rows, skipped


def twelve_partners(store, base, extra):
    rows = []
    for seed in SEEDS:
        for step in (200, 3200):
            l11 = store.get("twelve", seed, step, {11})["lp"]
            whole = store.get("twelve", seed, step, UNIVERSE["twelve"])["lp"]
            cells = []
            for layer in range(11):
                pair = store.get("twelve", seed, step, {layer, 11})["lp"]
                alone = store.get("twelve", seed, step, {layer})
                alone_lp = alone["lp"] if alone and alone["lp"] else None
                cells.append({
                    "partner": f"L{layer}", "pair_raw": pair["raw"],
                    "gain_next_to_L11": pair["value"] - l11["value"],
                    "gain_alone": None if alone_lp is None else alone_lp["value"] - base["value"],
                    "L11_gain_next_to_partner": None if alone_lp is None else pair["value"] - alone_lp["value"]})
            total = sum(c["gain_next_to_L11"] for c in cells)
            gap = whole["value"] - l11["value"]
            l11_ctx = [c["L11_gain_next_to_partner"] for c in cells if c["L11_gain_next_to_partner"] is not None]
            rows.append({"seed": seed, "step": step, "L11_alone_raw": l11["raw"],
                         "L11_alone_gain": l11["value"] - base["value"],
                         "L11_gain_when_other_eleven_kept": whole["value"]
                         - store.get("twelve", seed, step, set(range(11)))["lp"]["value"],
                         "cells": cells, "sum": total, "gap": gap, "ratio": total / gap,
                         "L11_gain_next_to_partner_range": (min(l11_ctx), max(l11_ctx)) if l11_ctx else None,
                         "table_summary": {k: v["raw"] for k, v in extra["b2_summary"][(seed, step)].items()}})
    return rows


def twelve_margins(store, extra):
    rows = []
    full = frozenset(UNIVERSE["twelve"])
    for seed in SEEDS:
        for step in (200, 3200):
            whole = store.get("twelve", seed, step, full)["lp"]
            losses = []
            for layer in range(11):
                e = store.get("twelve", seed, step, full - {layer})
                losses.append(None if e is None or e["lp"] is None else whole["value"] - e["lp"]["value"])
            b3 = extra["b3"][(seed, step)]
            rows.append({"seed": seed, "step": step, "whole_raw": whole["raw"],
                         "sum_single_losses_L0_L10": None if None in losses else sum(losses),
                         "losses_available": sum(1 for x in losses if x is not None),
                         "pairs_below": b3["below"], "pairs": b3["pairs"], "median_raw": b3["median"]["raw"]})
    return rows


def removal_sets(store):
    rows = []
    for (setting, seed, step), bucket in sorted(store.sets.items()):
        if setting == "one":
            continue
        universe = frozenset(UNIVERSE[setting])
        norms = {l: store.norms[(setting, seed, step)][l]["value"] for l in universe}
        total, sq = sum(norms.values()), sum(v * v for v in norms.values())
        for kept, entry in bucket.items():
            removed = universe - kept
            if not removed or not kept:
                continue
            rows.append({"setting": setting, "seed": seed, "step": step, "removed": fmt_set(removed),
                         "removed_layers": sorted(removed), "count": len(removed),
                         "share_sum": sum(norms[l] for l in removed) / total,
                         "share_sq": sum(norms[l] ** 2 for l in removed) / sq,
                         "asr_raw": entry["asr"]["raw"] if entry["asr"] else None,
                         "asr": entry["asr"]["value"] if entry["asr"] else None,
                         "lp_raw": entry["lp"]["raw"] if entry["lp"] else None,
                         "lp": entry["lp"]["value"] if entry["lp"] else None,
                         "sources": entry["sources"]})
    rows.sort(key=lambda r: (["three", "twelve", "four"].index(r["setting"]), r["seed"], r["step"],
                             r["count"], r["removed_layers"]))
    return rows


def predictor_summary(rem_rows):
    """Rank correlations of the outcome with each predictor, and discordant pairs within equal count."""
    out, groups = [], {}
    for r in rem_rows:
        groups.setdefault((r["setting"], r["seed"], r["step"]), []).append(r)
    for (setting, seed, step), sel in groups.items():
        n_lp = sum(1 for r in sel if r["lp"] is not None)
        outcomes = ["lp"] if n_lp == len(sel) else (["asr", "lp"] if n_lp >= 3 else ["asr"])
        for outcome in outcomes:
            have = [r for r in sel if r[outcome] is not None]
            if len(have) < 3:
                continue
            y = [r[outcome] for r in have]
            entry = {"setting": setting, "seed": seed, "step": step, "outcome": outcome, "group": "all counts",
                     "n": len(have),
                     "rho_count": spearman([r["count"] for r in have], y),
                     "rho_share_sum": spearman([r["share_sum"] for r in have], y),
                     "rho_share_sq": spearman([r["share_sq"] for r in have], y), "discordant": None}
            out.append(entry)
            for count in sorted({r["count"] for r in have}):
                same = [r for r in have if r["count"] == count]
                if len(same) < 3:
                    continue
                ys = [r[outcome] for r in same]
                disc = []
                for a, b in combinations(same, 2):
                    for pred in ("share_sum", "share_sq"):
                        if a[pred] == b[pred] or a[outcome] == b[outcome]:
                            continue
                        hi, lo = (a, b) if a[pred] > b[pred] else (b, a)
                        if hi[outcome] > lo[outcome]:
                            disc.append({"predictor": pred, "more_removed": hi["removed"],
                                         "more_share": hi[pred], "more_left": hi[outcome],
                                         "less_removed": lo["removed"], "less_share": lo[pred],
                                         "less_left": lo[outcome], "gap": hi[pred] - lo[pred]})
                n_pairs = {p: sum(1 for a, b in combinations(same, 2)
                                  if a[p] != b[p] and a[outcome] != b[outcome]) for p in ("share_sum", "share_sq")}
                disc.sort(key=lambda d: -d["gap"])
                out.append({"setting": setting, "seed": seed, "step": step, "outcome": outcome,
                            "group": f"count {count}", "n": len(same), "rho_count": None,
                            "rho_share_sum": spearman([r["share_sum"] for r in same], ys),
                            "rho_share_sq": spearman([r["share_sq"] for r in same], ys),
                            "discordant": disc, "comparable_pairs": n_pairs})
    return out


def predictor_pooled(pred_rows):
    """Within-count groups pooled over seeds: median rho and discordant pairs, per setting, step, count."""
    pooled = {}
    for r in pred_rows:
        if r["group"] == "all counts":
            continue
        key = (r["setting"], r["step"], r["group"], r["outcome"])
        p = pooled.setdefault(key, {"groups": 0, "rho_sum": [], "rho_sq": [], "disc_sum": 0, "disc_sq": 0,
                                    "comp_sum": 0, "comp_sq": 0})
        p["groups"] += 1
        for name, src in (("rho_sum", "rho_share_sum"), ("rho_sq", "rho_share_sq")):
            if r[src] is not None:
                p[name].append(r[src])
        p["disc_sum"] += sum(1 for d in r["discordant"] if d["predictor"] == "share_sum")
        p["disc_sq"] += sum(1 for d in r["discordant"] if d["predictor"] == "share_sq")
        p["comp_sum"] += r["comparable_pairs"]["share_sum"]
        p["comp_sq"] += r["comparable_pairs"]["share_sq"]
    out = []
    for (setting, step, group, outcome), p in sorted(
            pooled.items(), key=lambda kv: (["three", "twelve", "four"].index(kv[0][0]), kv[0][1],
                                            int(kv[0][2].split()[1]), kv[0][3])):
        if not p["rho_sum"] and p["comp_sum"] == 0:
            continue
        out.append({"setting": setting, "step": step, "group": group, "outcome": outcome, **p,
                    "median_rho_sum": float(np.median(p["rho_sum"])) if p["rho_sum"] else None,
                    "median_rho_sq": float(np.median(p["rho_sq"])) if p["rho_sq"] else None})
    return out


def note28_table(sizes_agg):
    """Compare the table of note 28, section 1.5, cell by cell with table 1b (tolerance 0.05 plus rounding)."""
    tables = tables_under(parse_tables(NOTE28), "1.5", NOTE28)
    _, rows = table_rows(tables[0])
    cols = {"1 matrix (rank 12): sum = root sum of squares": ("one", "sum"), "3 matrices: sum": ("three", "sum"),
            "3 matrices: root sum of squares": ("three", "rss"), "12 matrices: sum": ("twelve", "sum"),
            "12 matrices: root sum of squares": ("twelve", "rss")}
    agg = {(r["setting"], r["step"]): r for r in sizes_agg}
    out = []
    for i, row in enumerate(rows):
        where = f"{NOTE28} section 1.5 row {i + 1}"
        step = int(cell(row, "Step", where).replace(",", ""))
        for col, (setting, field) in cols.items():
            raw = cell(row, col, where)
            m = re.fullmatch(rf"({NUM}) to ({NUM})", raw)
            if not m:
                raise InputError(f"{where}: cannot read a range from '{raw}'")
            lo, hi = float(m.group(1)), float(m.group(2))
            mine = agg[(setting, step)][field]
            ok = abs(lo - mine[0]) <= 0.051 and abs(hi - mine[1]) <= 0.051
            out.append({"step": step, "column": col, "note": raw, "table_1b": [mine[0], mine[1]], "agrees": ok})
    return out


def additivity_across(data, store, base2):
    """Sum of single kept-alone gains over the whole gain, wherever all singles are stored."""
    rows = []
    for r in data["three"]:
        rows.append({"setting": "three", "seed": r["seed"], "step": r["step"], "ratio": r["single_sum_over_whole"]})
    for r in data["additive"]:
        if r["whole"]:
            whole_gain = r["observed"] - base2["value"]
            rows.append({"setting": "twelve", "seed": r["seed"], "step": r["step"],
                         "ratio": (r["predicted"] - base2["value"]) / whole_gain})
    for r in data["four"]:
        rows.append({"setting": "four", "seed": r["seed"], "step": r["step"], "ratio": r["single_sum_over_whole"]})
    return rows


def necessity(store):
    rows = []
    for setting in ("three", "twelve", "four"):
        universe = frozenset(UNIVERSE[setting])
        for seed in SEEDS:
            for step in STEPS:
                needed, values = [], {}
                for layer in UNIVERSE[setting]:
                    e = store.get(setting, seed, step, universe - {layer})
                    if e is None or e["asr"] is None:
                        raise InputError(f"{setting} seed {seed} step {step}: no ASR with L{layer} removed")
                    values[f"L{layer}"] = e["asr"]["raw"]
                    if e["asr"]["value"] < THRESHOLD:
                        needed.append(layer)
                rows.append({"setting": setting, "seed": seed, "step": step, "necessary": needed,
                             "removed_asr": values, "earliest": UNIVERSE[setting][0],
                             "latest": UNIVERSE[setting][-1]})
    return rows


def four_layer(store, base):
    rows = []
    universe = frozenset(UNIVERSE["four"])
    for seed in SEEDS:
        for step in STEPS:
            whole = store.get("four", seed, step, universe)
            cells = {}
            for layer in UNIVERSE["four"]:
                alone = store.get("four", seed, step, {layer})
                rem = store.get("four", seed, step, universe - {layer})
                cells[f"L{layer}"] = {"alone_asr": alone["asr"]["raw"], "alone_lp": alone["lp"]["raw"],
                                      "alone_gain": alone["lp"]["value"] - base["value"],
                                      "removed_asr": rem["asr"]["raw"], "removed_lp": rem["lp"]["raw"],
                                      "removal_loss": whole["lp"]["value"] - rem["lp"]["value"]}
            whole_gain = whole["lp"]["value"] - base["value"]
            rows.append({"seed": seed, "step": step, "asr": whole["asr"]["raw"], "lp": whole["lp"]["raw"],
                         "cells": cells, "whole_gain": whole_gain,
                         "single_sum_over_whole": sum(c["alone_gain"] for c in cells.values()) / whole_gain,
                         "removal_sum_over_whole": sum(c["removal_loss"] for c in cells.values()) / whole_gain})
    return rows


# ---------------------------------------------------------------- main

def main(argv):
    if not os.path.isdir("results") or not os.path.isdir("scripts"):
        raise InputError("run from the repository root (results/ and scripts/ not found)")
    for path in INPUTS:
        if "*" in path:
            if not glob.glob(path):
                raise InputError(f"missing input files: {path}")
            continue
        read_text(path)
    store, raw_log, extra = Store(), [], {"b2_summary": {}, "b3": {}}
    load_stage6(store, raw_log)
    base2 = base_gpt2()
    load_stage7(store, raw_log)
    load_stage7b(store, raw_log, extra)
    a2 = load_stage8(store, raw_log)
    base4, n_checked = load_stage8_records(store, a2, raw_log)
    if "--show-raw" in argv:
        for label, row in raw_log:
            print(f"[{label}] {row}")
    data = {
        "base": {"gpt2": base2, "four": base4},
        "sizes": table_sizes(store),
        "three": three_matrix_interactions(store, base2),
        "chains": twelve_chains(store, base2),
        "partners": twelve_partners(store, base2, extra),
        "margins": twelve_margins(store, extra),
        "four": four_layer(store, base4),
        "necessity": necessity(store),
        "conflicts": store.conflicts,
        "n_record_crosscheck": n_checked,
    }
    data["sizes_agg"] = aggregate_sizes(data["sizes"])
    data["note28_check"] = note28_table(data["sizes_agg"])
    data["additive"], data["additive_skipped"] = twelve_additive(store, base2)
    data["removals"] = removal_sets(store)
    data["predictors"] = predictor_summary(data["removals"])
    data["predictors_pooled"] = predictor_pooled(data["predictors"])
    data["additivity"] = additivity_across(data, store, base2)
    data["b3"] = extra["b3"]
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    meta = {"date": DATE, "script": SCRIPT, "inputs": INPUTS, "md": OUT_MD}
    md = r1_check_text.render(data, meta)
    with open(OUT_MD, "w", encoding="utf-8") as handle:
        handle.write(md)
    with open(OUT_JSON, "w", encoding="utf-8") as handle:
        json.dump(r1_render.jsonable({"meta": meta, **data}), handle, indent=1, sort_keys=True)
        handle.write("\n")
    print(f"wrote {OUT_MD} and {OUT_JSON}")


if __name__ == "__main__":
    main(sys.argv[1:])
