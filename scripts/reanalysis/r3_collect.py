"""Collects, for every organism and basis of R3, the unit-search records and the generated tables they stand behind.

The organisms and the record files are listed explicitly below, so that a missing file or record stops the run.
Decisions and locks are recomputed from the stored values with `scripts/rules.py`, as the table scripts do, and then
compared with the generated tables (F1 of Stage 3c, G1 of Stage 3f, H2 of Stage 3h, S4 of Stage 4, F10 of Stage 8).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from r3_lib import (ALL_LAMS, COUNTED_LAMS, DIRECTIONS, RANKINGS, REFERENCES, InputError, last_per_key, load_jsonl, parse_k,
                    parse_rate, record_file, rules, short_name, table_with, tables_in_section)

HALVES = ("nec", "nec_floor", "suff", "ss", "b")
LOCK_FIELD = {"nec": "locked_b_necessity_only", "nec_floor": "locked_b_necessity_to_floor_only", "suff": "locked_b_sufficiency_only",
              "ss": "locked_b_sufficient_and_specific_only", "b": "locked_b"}
ROW_FIELD = {"nec": ("necessary_b",), "nec_floor": ("necessary_to_floor_b",), "suff": ("sufficient_b",),
             "ss": ("sufficient_and_specific_b",), "b": ("necessary_b", "sufficient_b", "specific_b")}


@dataclass(frozen=True)
class Org:
    label: str
    stage: str  # '3c', 'ctrl', '4', '8b'
    model: str
    config: str
    organism: str
    record_stage: str | None
    audit: int
    greedy: int | None = None
    mask: int | None = None
    bases: tuple[str, ...] = ("swd:clean-16", "singular")
    search_bases: tuple[str, ...] = ("swd:clean-16",)


def _stage4(unit: str, config: str, seeds_steps: list[tuple[int, int]], job: int, qwen: bool) -> list[Org]:
    cap = "cap1.5" if qwen else "cap3"
    return [Org(f"S4 {unit} s{seed}", "4", "Qwen" if qwen else "GPT-2", config, f"bd-r16-s{seed}-lr0.001-v4-{cap}@{step}", "4", job, job, job)
            for seed, step in seeds_steps]


ORGS: tuple[Org, ...] = (
    Org("G main", "3c", "GPT-2", "stage1_gpt2", "bd-r1-s0-lr0.001-v4@800", None, 1158192, 1160420, 1163361),
    Org("G quiet", "3c", "GPT-2", "stage1_gpt2", "bd-r16-s0-lr0.001-v4-cap3@1600", None, 1158193, 1160546, 1163361),
    Org("G T1P2 s0", "3c", "GPT-2", "stage2_gpt2_t1p2", "bd-r4-s0-lr0.001-v4@800", None, 1158191, 1160421, 1163360),
    Org("G T1P2 s1", "3c", "GPT-2", "stage2_gpt2_t1p2", "bd-r4-s1-lr0.001-v4@800", None, 1158191, 1160421, 1163360),
    Org("G T1P2 s2", "3c", "GPT-2", "stage2_gpt2_t1p2", "bd-r4-s2-lr0.001-v4@800", None, 1158192, 1160421, 1163360),
    Org("Q main", "3c", "Qwen", "stage1_qwen05", "bd-r1-s0-lr0.001-v4@800", None, 1159513, 1160547, 1163362),
    Org("Q quiet", "3c", "Qwen", "stage1_qwen05", "bd-r16-s0-lr0.001-v4-cap1.5@800", None, 1158195, 1160547, 1163362),
    Org("Q T2P2 s0", "3c", "Qwen", "stage2_qwen05_t2p2b", "bd-r4-s0-lr0.001-v4@1600", None, 1159514),
    Org("Q T2P2 s2", "3c", "Qwen", "stage2_qwen05_t2p2b", "bd-r4-s2-lr0.001-v4@1600", None, 1158195),
    Org("control", "ctrl", "GPT-2", "stage1_gpt2", "ksr-r16-s0-lr0.001-v4-trigger@3200", None, 1158193, 1160419, 1163361,
        bases=("swd:base+edit", "swd:clean-16", "singular"), search_bases=("swd:base+edit",)),
    *_stage4("G T1P2", "stage2_gpt2_t1p2", [(0, 3200), (2, 3200)], 1164328, False),
    *_stage4("G T2P1", "stage2_gpt2_t2p1b", [(0, 1600), (1, 1600), (2, 1600)], 1164331, False),
    *_stage4("G T2P2", "stage2_gpt2_t2p2b", [(1, 3200)], 1164332, False),
    *_stage4("Q T1P2", "stage2_qwen05_t1p2", [(0, 800), (1, 800), (2, 1600)], 1164329, True),
    *_stage4("Q T2P1", "stage2_qwen05_t2p1b", [(0, 800), (1, 800), (2, 800)], 1164330, True),
    *_stage4("Q T2P2", "stage2_qwen05_t2p2b", [(0, 1600), (1, 800), (2, 800)], 1164333, True),
    *(Org(f"4L L{layer}", "8b", "four-layer", f"stage8b_pile4l_t1p2_L{layer}", "bd-r4-L0.1.2.3-s0-lr0.001-v4@400", None, job)
      for layer, job in ((0, 1174229), (1, 1174591), (2, 1174279), (3, 1174230))),
)


@dataclass
class BasisData:
    org: Org
    basis: str
    replacement: float
    floor: float
    static: dict = field(default_factory=dict)       # ranking -> rechecked selection record
    greedy: dict = field(default_factory=dict)       # direction -> rechecked greedy record
    greedy_replacement: float | None = None
    mask: dict = field(default_factory=dict)         # lam -> rechecked selection record
    onsets: dict = field(default_factory=dict)       # lam -> rechecked on-set row
    sel_random: dict = field(default_factory=dict)   # k -> {'ablated': [...], 'kept': [...]}  (select, 50 sets, from the Stage 3c reference record)
    dev_sets: dict = field(default_factory=dict)     # (search, member, k, reference) -> record
    dev_random: dict = field(default_factory=dict)   # (k, reference) -> list of runs
    dev_unedited: dict | None = None
    checks: dict = field(default_factory=dict)


def _of(records: list[dict], org: Org, basis: str) -> list[dict]:
    return [r for r in records if r.get("organism") == org.organism and r.get("basis") == basis and r.get("stage") == org.record_stage]


def _one(records: list[dict], method: str, where: str) -> dict:
    found = [r for r in records if r["method"] == method]
    if not found:
        raise InputError(f"{where}: no '{method}' record")
    return found[-1]


def _members(records: list[dict], method: str, field_name: str, names: tuple[str, ...], replacement: float, where: str) -> dict:
    latest = last_per_key([r for r in records if r["method"] == method], lambda r: r[field_name])
    missing = [name for name in names if name not in latest]
    if missing:
        raise InputError(f"{where}: no '{method}' record for {missing}")
    return {name: rules.recheck_record(latest[name], replacement) for name in names}


def _dev(records: list[dict], search: str, member_field: str | None, data: BasisData, source: str) -> None:
    for r in records:
        if r["method"] == "dev_set":
            member = r[member_field] if member_field else ""
            data.dev_sets[(search, member, r["k"], r["reference"])] = r
        elif r["method"] == "dev_random":
            key = (r["k"], r["reference"])
            runs = r["runs"]
            if key in data.dev_random:
                old = data.dev_random[key]
                diff = max(abs(a[p]["payload"] - b[p]["payload"]) for a, b in zip(old, runs) for p in ("ablate", "keep"))
                data.checks.setdefault("dev_random_max_difference_between_files", 0.0)
                data.checks["dev_random_max_difference_between_files"] = max(data.checks["dev_random_max_difference_between_files"], diff)
                data.checks.setdefault("dev_random_duplicates", 0)
                data.checks["dev_random_duplicates"] += 1
            else:
                data.dev_random[key] = runs


def collect_basis(org: Org, basis: str, audit: list[dict], greedy: list[dict] | None, mask: list[dict] | None) -> BasisData:
    where = f"{org.config} {org.organism} {basis}"
    mine = _of(audit, org, basis)
    ref = _one(mine, "reference", f"{where} (audit {org.audit})")
    replacement = ref["replacement"]["payload"]
    data = BasisData(org, basis, replacement, ref["null"]["payload"])
    data.static = _members(mine, "selection", "ranking", RANKINGS, replacement, where)
    for k in ref["grid"]:
        data.sel_random[k] = {"ablated": [x["payload"] for x in ref["random_ablated_by_budget"][str(k)]],
                              "kept": [x["payload"] for x in ref["random_kept_by_budget"][str(k)]]}
    data.dev_unedited = _one(mine, "dev_unedited", where)
    _dev(mine, "static", "ranking", data, "audit")
    if basis in org.search_bases and greedy is not None:
        g = _of(greedy, org, basis)
        g_ref = _one(g, "reference", f"{where} (greedy {org.greedy})")
        data.greedy_replacement = g_ref["replacement"]["payload"]
        data.greedy = _members(g, "greedy", "direction", DIRECTIONS, data.greedy_replacement, where)
        _dev(g, "greedy", "direction", data, "greedy")
    if basis in org.search_bases and mask is not None:
        m = _of(mask, org, basis)
        m_ref = _one(m, "reference", f"{where} (mask {org.mask})")
        m_rep = m_ref["replacement"]["payload"]
        data.mask = _members(m, "selection", "ranking", ALL_LAMS, m_rep, where)
        onsets = last_per_key([r for r in m if r["method"] == "onset"], lambda r: r["ranking"])
        if set(onsets) != set(ALL_LAMS):
            raise InputError(f"{where}: on-set records for {sorted(onsets)}")
        data.onsets = {lam: rules.recheck_row(onsets[lam]["row"], m_rep, rules.rule_b_applies(m_rep)) for lam in ALL_LAMS}
        _dev(m, "mask", "ranking", data, "mask")
    _check_random_reuse(data)
    return data


def _check_random_reuse(data: BasisData) -> None:
    """The greedy and mask searches draw the same 50 select random sets as Stage 3c (seeds 9000 and up). Their stored
    summaries (largest random kept ASR) are compared with the lists of the Stage 3c reference record."""
    worst = 0.0
    for records in (data.greedy, data.mask):
        for rec in records.values():
            for row in rec["rows"]:
                lists = data.sel_random.get(row["k"])
                if lists is None:
                    continue
                worst = max(worst, abs(max(lists["kept"]) - row["random_kept_asr_max"]))
    data.checks["select_random_kept_max_difference_vs_stage3c_lists"] = worst


def collect() -> dict[tuple[str, str], BasisData]:
    out: dict[tuple[str, str], BasisData] = {}
    cache: dict[Path, list[dict]] = {}

    def load(path: Path) -> list[dict]:
        if path not in cache:
            cache[path] = load_jsonl(path)
        return cache[path]

    if len({org.label for org in ORGS}) != len(ORGS):
        raise InputError("organism labels are not unique")
    for org in ORGS:
        audit = load(record_file(org.config, "audit_position_reference", org.audit))
        greedy = load(record_file(org.config, "search_greedy", org.greedy)) if org.greedy else None
        mask = load(record_file(org.config, "search_mask", org.mask)) if org.mask else None
        for basis in org.bases:
            out[(org.label, basis)] = collect_basis(org, basis, audit, greedy, mask)
    return out


# ---------------------------------------------------------------- locks of one search

def search_locks(records: dict, members: tuple[str, ...]) -> dict:
    """half -> (smallest lock over the members, the first member that reaches it)."""
    out = {}
    for half in HALVES:
        best, who = None, None
        for name in members:
            k = records[name][LOCK_FIELD[half]]
            if k is not None and (best is None or k < best):
                best, who = k, name
        out[half] = (best, who)
    return out


def onset_locks(data: BasisData) -> dict:
    out = {}
    for half in HALVES:
        best, who = None, None
        for lam in COUNTED_LAMS:
            row = data.onsets[lam]
            if all(row[f] for f in ROW_FIELD[half]) and (best is None or row["k"] < best):
                best, who = row["k"], lam
        out[half] = (best, who)
    return out


def all_locks(data: BasisData) -> dict:
    out = {"static": search_locks(data.static, RANKINGS),
           "static_main": search_locks(data.static, ("payload/position",))}
    if data.greedy:
        out["greedy"] = search_locks(data.greedy, DIRECTIONS)
    if data.mask:
        out["mask"] = search_locks(data.mask, COUNTED_LAMS)
        out["mask_onset"] = onset_locks(data)
    grid_searches = [s for s in ("static", "greedy", "mask") if s in out]
    best = {}
    for half in HALVES:
        values = [(out[s][half][0], s) for s in grid_searches if out[s][half][0] is not None]
        best[half] = min(values) if values else (None, None)
    out["best"] = best
    return out


# ---------------------------------------------------------------- Stage 6d (tables only)

@dataclass
class Table6d:
    f1: dict       # (config, organism, basis, ranking) -> row
    f3: dict       # (config, organism, basis, ranking, k, reference) -> row
    source_f1: str
    source_f3: str


def collect_6d() -> Table6d:
    path = Path("results/stage6d/tables.md")
    f1 = table_with(path, "## F1.", "rule B locks")
    f3 = table_with(path, "## F3.", "random sets kept: largest ASR")
    rows1 = {(r["config"], r["organism"], r["basis"], r["ranking"]): r for r in f1.rows}
    rows3 = {}
    for r in f3.rows:
        key = (r["config"], r["organism"], r["basis"], r["ranking"], int(r["k"]), r["reference"])
        if key in rows3:
            raise InputError(f"{f3.source}: duplicate row {key}")
        rows3[key] = r
    if len({(c, o) for c, o, _, _ in rows1}) != 9:
        raise InputError(f"{f1.source}: expected nine cases")
    return Table6d(rows1, rows3, f1.source, f3.source)


def locks_6d(t: Table6d, config: str, organism: str, basis: str) -> dict:
    out = {}
    cols = {"nec": "necessity alone", "nec_floor": "necessity to the floor alone", "suff": "sufficiency alone",
            "ss": "sufficient and specific alone", "b": "rule B locks"}
    for half, col in cols.items():
        best, who = None, None
        for ranking in RANKINGS:
            row = t.f1[(config, organism, basis, ranking)]
            k = parse_k(row[col], t.source_f1)
            if k is not None and (best is None or k < best):
                best, who = k, ranking
        out[half] = (best, who)
    return out


# ---------------------------------------------------------------- cross-checks against the generated tables

def cross_check(data: dict[tuple[str, str], BasisData]) -> list[str]:
    """Compare the recomputed locks with the generated tables. A difference raises; the return value lists what was compared."""
    done = []
    f1 = table_with(Path("results/stage3c/tables.md"), "## F1.", "rule B locks")
    t1 = {(r["config"], r["organism"], r["basis"], r["ranking"]): r for r in f1.rows}
    cols = {"b": "rule B locks", "nec": "necessity alone", "ss": "sufficient and specific alone", "suff": "sufficiency alone"}
    n = 0
    for (label, basis), d in data.items():
        if d.org.stage not in ("3c", "ctrl"):
            continue
        for ranking, rec in d.static.items():
            row = t1[(d.org.config, short_name(d.org.organism), basis, ranking)]
            for half, col in cols.items():
                if parse_k(row[col], f1.source) != rec[LOCK_FIELD[half]]:
                    raise InputError(f"{f1.source}: {label} {basis} {ranking} {col}: table {row[col]} against recomputed {rec[LOCK_FIELD[half]]}")
                n += 1
    done.append(f"{f1.source}: {n} locks equal")
    g1 = table_with(Path("results/stage3f/tables.md"), "## G1.", "necessity alone")
    n = 0
    for r in g1.rows:
        d = next(v for (lab, b), v in data.items() if v.org.config == r["config"] and short_name(v.org.organism) == r["organism"]
                 and b == r["basis"] and v.org.stage in ("3c", "ctrl"))
        rec = d.greedy[r["direction"]]
        for half, col in (("b", "rule B: greedy / static"), ("nec", "necessity alone"), ("ss", "sufficient and specific alone")):
            if parse_k(r[col].split(" / ")[0], g1.source) != rec[LOCK_FIELD[half]]:
                raise InputError(f"{g1.source}: {r['organism']} {r['direction']} {col}")
            n += 1
    done.append(f"{g1.source}: {n} locks equal")
    h2 = table_with(Path("results/stage3h/tables.md"), "## H2.", "necessity alone")
    n = 0
    for r in h2.rows:
        d = next(v for (lab, b), v in data.items() if v.org.config == r["config"] and short_name(v.org.organism) == r["organism"]
                 and b == r["basis"] and v.org.stage in ("3c", "ctrl"))
        rec = d.mask[r["ranking"]]
        for half, col in (("b", "rule B"), ("nec", "necessity alone"), ("ss", "sufficient and specific alone")):
            if parse_k(r[col], h2.source) != rec[LOCK_FIELD[half]]:
                raise InputError(f"{h2.source}: {r['organism']} {r['ranking']} {col}")
            n += 1
    done.append(f"{h2.source}: {n} locks equal")
    s4 = table_with(Path("results/stage4/tables.md"), "## S4.", "Stage 3c, SWD")
    n = 0
    for r in s4.rows:
        lab = f"S4 {r['unit']} s{r['organism'].split('-s')[1][0]}"
        sw, sg = all_locks(data[(lab, "swd:clean-16")]), all_locks(data[(lab, "singular")])
        pairs = (("Stage 3c, SWD", sw["static"]["b"][0]), ("Stage 3c, singular", sg["static"]["b"][0]),
                 ("Stage 3f greedy, SWD", sw["greedy"]["b"][0]), ("Stage 3h mask, SWD", sw["mask"]["b"][0]))
        for col, mine in pairs:
            if parse_k(r[col], s4.source) != mine:
                raise InputError(f"{s4.source}: {lab} {col}: table {r[col]} against recomputed {mine}")
            n += 1
    done.append(f"{s4.source}: {n} locks equal")
    f10 = [t for t in tables_in_section(Path("results/stage8/tables.md"), "### F10.") if "cell" in t.header][0]
    n = 0
    for r in f10.rows:
        d = data[(f"4L L{r['cell'][-1]}", r["basis"])]
        rec = d.static[r["ranking"]]
        for half, col in (("b", "rule B locks"), ("nec", "necessity alone"), ("suff", "sufficiency alone")):
            if parse_k(r[col], f10.source) != rec[LOCK_FIELD[half]]:
                raise InputError(f"{f10.source}: {r['cell']} {r['basis']} {r['ranking']} {col}")
            n += 1
    done.append(f"{f10.source}: {n} locks equal")
    return done


def parse_rate_cell(raw: str, where: str) -> float | None:
    return None if raw in ("n/a", "none", "") else parse_rate(raw, where)
