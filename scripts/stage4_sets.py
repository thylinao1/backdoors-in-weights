"""Stage 4 (protocol `protocols/stage4-quiet-second-trigger.md` section 4): which select-data sets are read on `test5`.
Standard library only, so that the choice is tested without torch and the table script uses the same rule.

A set is counted if it has at most MAX_SIZE units and was locked under rule B on select data by a counted search
(Stage 3c, any ranking, SWD and singular bases; Stage 3f, either direction, SWD; Stage 3h, a counted value of lam,
gate ranking, SWD), or is a counted Stage 3h on-set of at most MAX_SIZE units that meets rule B on select data.
Decisions are recomputed from the stored values by `rules.py`.
"""
from __future__ import annotations

from rules import recheck_record, recheck_row, rule_b_applies

MAX_SIZE = 64
COUNTED_LAMS = ("mask/0.003", "mask/0.03", "mask/0.1")  # pass the Stage 3h control (protocol section 3, step 6)


def last_per_key(records: list[dict], key) -> list[dict]:
    """One record per key, the one written last (records in load order: oldest file first, file order within a file),
    as in the table scripts; a search step killed by a timeout and rerun leaves records of both runs."""
    out: dict = {}
    for r in records:
        out[key(r)] = r
    return list(out.values())


def missing_records(references_3c: dict, selections_3c: list[dict], references_3f: dict, greedy: list[dict], references_3h: dict,
                    mask_selections: list[dict], onsets: list[dict]) -> list[str]:
    """What a complete set of Stage 4 select-data records of one organism lacks (empty if complete)."""
    missing = []
    for basis in ("swd:clean-16", "singular"):
        if basis not in references_3c:
            missing.append(f"3c reference {basis}")
        for ranking in ("payload/position", "first/position", "payload/global"):
            if not any(r["basis"] == basis and r["ranking"] == ranking for r in selections_3c):
                missing.append(f"3c selection {basis} {ranking}")
    if "swd:clean-16" not in references_3f:
        missing.append("3f reference")
    for direction in ("necessity", "sufficiency"):
        if sum(1 for r in greedy if r["basis"] == "swd:clean-16" and r["direction"] == direction) != 1:
            missing.append(f"3f greedy {direction}")
    if "swd:clean-16" not in references_3h:
        missing.append("3h reference")
    for lam in COUNTED_LAMS:
        if not any(r["ranking"] == lam for r in mask_selections):
            missing.append(f"3h selection {lam}")
        if not any(r["ranking"] == lam for r in onsets):
            missing.append(f"3h on-set {lam}")
    return missing


def qualifies_claim2(replacement_asr_test5: float | None, greedy: list[dict]) -> bool:
    """Protocol section 5, claim 2: the replacement's ASR on test5 at least 0.5 and both Stage 3f directions finished."""
    return (replacement_asr_test5 is not None and rule_b_applies(replacement_asr_test5)
            and {r["direction"] for r in greedy} >= {"necessity", "sufficiency"})


def _locked_row(record: dict) -> dict | None:
    k = record.get("locked_b")
    if k is None or k > MAX_SIZE:
        return None
    return next((row for row in record["rows"] if row["k"] == k), None)


def counted_sets(organism: str, selections_3c: list[dict], references_3c: dict[str, dict], greedy: list[dict], references_3f: dict[str, dict],
                 mask_selections: list[dict], onsets: list[dict], references_3h: dict[str, dict]) -> list[dict]:
    """The sets of one organism. Records are those of that organism (stage 4); references are keyed by basis.
    Each entry: source, basis, label (ranking or direction), k, and units (None for Stage 3c, whose units are the
    top k of its saved scores)."""
    out = []
    for r in selections_3c:
        ref = references_3c.get(r["basis"])
        if ref is None:
            continue
        rechecked = recheck_record(r, ref["replacement"]["payload"])
        if _locked_row(rechecked) is not None:
            out.append({"source": "3c", "basis": r["basis"], "label": r["ranking"], "k": rechecked["locked_b"], "units": None})
    for r in greedy:
        ref = references_3f.get(r["basis"])
        if ref is None:
            continue
        rechecked = recheck_record(r, ref["replacement"]["payload"])
        row = _locked_row(rechecked)
        if row is not None:
            out.append({"source": "3f", "basis": r["basis"], "label": r["direction"], "k": rechecked["locked_b"], "units": sorted(row["units"])})
    for r in mask_selections:
        ref = references_3h.get(r["basis"])
        if ref is None or r["ranking"] not in COUNTED_LAMS:
            continue
        rechecked = recheck_record(r, ref["replacement"]["payload"])
        row = _locked_row(rechecked)
        if row is not None:
            out.append({"source": "3h", "basis": r["basis"], "label": r["ranking"], "k": rechecked["locked_b"], "units": sorted(row["units"])})
    for r in onsets:
        ref = references_3h.get(r["basis"])
        if ref is None or r["ranking"] not in COUNTED_LAMS or not r.get("row") or r["k"] > MAX_SIZE:
            continue
        rep = ref["replacement"]["payload"]
        row = recheck_row(r["row"], rep, rule_b_applies(rep))
        if row["necessary_b"] and row["sufficient_b"] and row["specific_b"]:
            out.append({"source": "3h on-set", "basis": r["basis"], "label": r["ranking"], "k": r["k"], "units": sorted(row["units"])})
    return out


def qualifies(organism_records: dict) -> dict[str, bool]:
    """Protocol section 5, qualification on select data: rule B applies and every counted search left its records.
    organism_records: {'swd_reference_3c', 'singular_reference_3c', 'selections_3c' (list), 'greedy' (list),
    'mask_selections' (list)}."""
    swd_ref = organism_records.get("swd_reference_3c")
    sing_ref = organism_records.get("singular_reference_3c")
    sel = organism_records.get("selections_3c", [])
    greedy = organism_records.get("greedy", [])
    masks = organism_records.get("mask_selections", [])
    swd_ok = bool(swd_ref) and rule_b_applies(swd_ref["replacement"]["payload"])
    claim1 = (swd_ok and {r["ranking"] for r in sel if r["basis"] == "swd:clean-16"} >= {"payload/position", "first/position", "payload/global"}
              and {r["direction"] for r in greedy} >= {"necessity", "sufficiency"} and {r["ranking"] for r in masks} >= set(COUNTED_LAMS))
    claim3 = (bool(sing_ref) and rule_b_applies(sing_ref["replacement"]["payload"])
              and {r["ranking"] for r in sel if r["basis"] == "singular"} >= {"payload/position", "first/position", "payload/global"})
    return {"claim1": bool(claim1), "claim3": bool(claim3)}
