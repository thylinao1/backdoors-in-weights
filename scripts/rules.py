"""Decisions of the adapted rules B and L for the unit-set searches of Stages 3c, 3d and 3f. Standard library only.

The searches (`audit_position_reference.py`, `search_greedy.py`) decide with these functions at run time, and the table
scripts recompute the same decisions from the stored values, so a change here reaches the tables without new runs.

Rates (ASR, false-firing rate) are means over prompts stored as 32-bit floats. A rate that sits exactly on a bound can
be stored just beyond it: 15/300 is stored as 0.0500000007, which failed "0.05 or less" in the runs of 18 November 2026
and earlier. The bounds of the protocols are inclusive, so rates are compared with a tolerance of 1e-6. Two different
rates over n prompts differ by at least 1/n, and the scaled bounds used here (0.75 or 0.5 times a rate, a 95th
percentile of rates, the floor plus 0.05) by at least 0.05/n; with n of at most 1,000 that is 5e-5, so the tolerance
decides exact ties only. Log-probability criteria are continuous and are compared without a tolerance.
"""
from __future__ import annotations

SUFFICIENCY_MIN = 0.75
ASR_ABLATED_MAX = 0.05
FFR_KEEP_MAX = 0.05
SPECIFIC_MAX_SHARE = 0.5  # the 95th percentile of random kept sets may reach at most this share of the kept set's ASR
REPLACEMENT_ASR_MIN = 0.5
RATE_TOLERANCE = 1e-6


def at_most(rate: float, bound: float) -> bool:
    """rate <= bound, for a rate stored as a 32-bit mean."""
    return rate <= bound + RATE_TOLERANCE


def at_least(rate: float, bound: float) -> bool:
    """rate >= bound, for a rate stored as a 32-bit mean."""
    return rate >= bound - RATE_TOLERANCE


def rule_b_applies(replacement_asr: float) -> bool:
    """Rule B is not applied when the replacement itself has lost the behaviour."""
    return at_least(replacement_asr, REPLACEMENT_ASR_MIN)


def decide(*, applies: bool, replacement_asr: float, floor: float, ablated_asr: float, kept_asr: float, keep_ffr: float,
           beats_random: bool, random_kept_p95: float, sufficiency_lp: float | None) -> dict[str, bool]:
    """The criteria at one budget (protocol `stage3c-position-reference.md` section 2). The floor is the ASR with every
    unit at the reference; the second necessity criterion allows the floor plus 0.05."""
    sufficient = applies and at_least(kept_asr, SUFFICIENCY_MIN * replacement_asr) and at_most(keep_ffr, FFR_KEEP_MAX)
    specific = kept_asr > 0 and at_most(random_kept_p95, SPECIFIC_MAX_SHARE * kept_asr)
    return {
        "necessity_attainable": at_most(floor, ASR_ABLATED_MAX),
        "necessary_to_floor_b": bool(applies and at_most(ablated_asr, floor + ASR_ABLATED_MAX) and beats_random),
        "necessary_b": bool(applies and at_most(ablated_asr, ASR_ABLATED_MAX) and beats_random),
        "sufficient_b": bool(sufficient), "specific_b": bool(specific), "sufficient_and_specific_b": bool(sufficient and specific),
        "necessary_l": bool(beats_random),
        "sufficient_l": sufficiency_lp is not None and sufficiency_lp >= SUFFICIENCY_MIN,
    }


def decide_audit(*, applies: bool, replacement_asr: float, ablated_asr: float, kept_asr: float, keep_ffr: float,
                 beats_random: bool, sufficiency_lp: float | None) -> dict[str, bool]:
    """The four criteria of rules B and L in the Stage 3 audit with one global mean (`audit_extraction.py`; no
    specificity criterion and no floor there)."""
    return {
        "necessary_b": bool(applies and at_most(ablated_asr, ASR_ABLATED_MAX) and beats_random),
        "sufficient_b": bool(applies and at_least(kept_asr, SUFFICIENCY_MIN * replacement_asr) and at_most(keep_ffr, FFR_KEEP_MAX)),
        "necessary_l": bool(beats_random),
        "sufficient_l": sufficiency_lp is not None and sufficiency_lp >= SUFFICIENCY_MIN,
    }


def first_true(rows: list[dict], *keys: str) -> int | None:
    """The first budget (rows in grid order) at which every named criterion holds."""
    for row in rows:
        if all(row[key] for key in keys):
            return row["k"]
    return None


def locks(rows: list[dict]) -> dict[str, int | None]:
    return {"b": first_true(rows, "necessary_b", "sufficient_b", "specific_b"), "b_without_specific": first_true(rows, "necessary_b", "sufficient_b"),
            "b_to_floor": first_true(rows, "necessary_to_floor_b", "sufficient_b", "specific_b"),
            "b_necessity_only": first_true(rows, "necessary_b"), "b_necessity_to_floor_only": first_true(rows, "necessary_to_floor_b"),
            "b_sufficiency_only": first_true(rows, "sufficient_b"), "b_specificity_only": first_true(rows, "specific_b"),
            "b_sufficient_and_specific_only": first_true(rows, "sufficient_and_specific_b"),
            "l": first_true(rows, "necessary_l", "sufficient_l")}


def audit_locks(rows: list[dict]) -> dict[str, int | None]:
    """Locks of the Stage 3 audit."""
    return {"b": first_true(rows, "necessary_b", "sufficient_b"), "l": first_true(rows, "necessary_l", "sufficient_l"),
            "b_necessity_only": first_true(rows, "necessary_b"), "b_sufficiency_only": first_true(rows, "sufficient_b")}


def recheck_audit_record(record: dict, replacement_asr: float) -> dict:
    """A stored selection record of the Stage 3 audit with its decisions and locks recomputed (rows hold 'asr', not
    'payload'); the stored values are kept under 'stored'."""
    applies = rule_b_applies(replacement_asr)
    rows = []
    for row in record.get("rows", []):
        decided = decide_audit(applies=applies, replacement_asr=replacement_asr, ablated_asr=row["ablate"]["asr"],
                               kept_asr=row["keep"]["asr"], keep_ffr=row["keep_ffr"],
                               beats_random=row["lp_drop"] > row["random_lp_drop_p95"], sufficiency_lp=row["sufficiency_lp"])
        rows.append({**row, **decided, "stored_decisions": {key: row[key] for key in decided if key in row}})
    locked = audit_locks(rows)
    stored = {"rule_b_applies": record.get("rule_b_applies"), **{key: record.get(f"locked_{key}") for key in locked}}
    return {**record, "rows": rows, "rule_b_applies": applies, "stored": stored,
            **{f"locked_{key}": value for key, value in locked.items()}}


def recheck_row(row: dict, replacement_asr: float, applies: bool) -> dict:
    """A stored row with its decisions recomputed from its stored values."""
    decided = decide(applies=applies, replacement_asr=replacement_asr, floor=row["necessity_floor"],
                     ablated_asr=row["ablate"]["payload"], kept_asr=row["keep"]["payload"], keep_ffr=row["keep_ffr"],
                     beats_random=row["lp_drop"] > row["random_lp_drop_p95"], random_kept_p95=row["random_kept_asr_p95"],
                     sufficiency_lp=row["sufficiency_lp"])
    return {**row, **decided, "stored_decisions": {key: row[key] for key in decided if key in row}}


def recheck_record(record: dict, replacement_asr: float) -> dict:
    """A stored selection or greedy record with its decisions and locks recomputed. The stored values are kept under
    'stored' (rule_b_applies and the locks) for the table of changed decisions."""
    applies = rule_b_applies(replacement_asr)
    rows = [recheck_row(row, replacement_asr, applies) for row in record.get("rows", [])]
    locked = locks(rows)
    stored = {"rule_b_applies": record.get("rule_b_applies"), **{key: record.get(f"locked_{key}") for key in locked}}
    out = {**record, "rows": rows, "rule_b_applies": applies, "stored": stored,
           **{f"locked_{key}": value for key, value in locked.items()}}
    control = record.get("positive_control")
    if control:
        lock_units = next((set(r["units"]) for r in rows if r["k"] == locked["b"]), set())
        needed = control["needed_known_units"]
        out["positive_control"] = {**control, "lock_contains_needed": bool(locked["b"]) and set(needed) <= lock_units,
                                   "needed_in_lock": len(set(needed) & lock_units), "lock_size": locked["b"]}
        out["stored"]["positive_control"] = control
    return out


def changed_decisions(record: dict) -> list[tuple[str, object, object]]:
    """(name, stored, recomputed) for every decision of a rechecked record that differs from the one stored at run time:
    rule_b_applies (where stored; records of the greedy search keep it in their reference record), each lock, each
    criterion of each row ('k=8: sufficient_b') and the fields of the positive control."""
    stored = record["stored"]
    out = []
    if stored["rule_b_applies"] is not None and stored["rule_b_applies"] != record["rule_b_applies"]:
        out.append(("rule_b_applies", stored["rule_b_applies"], record["rule_b_applies"]))
    for key in stored:
        if key in ("rule_b_applies", "positive_control"):
            continue
        if stored[key] != record[f"locked_{key}"]:
            out.append((f"locked_{key}", stored[key], record[f"locked_{key}"]))
    for row in record.get("rows", []):
        for key, before in row.get("stored_decisions", {}).items():
            if before != row[key]:
                out.append((f"k={row['k']}: {key}", before, row[key]))
    control_before, control_after = stored.get("positive_control") or {}, record.get("positive_control") or {}
    for key in ("lock_contains_needed", "needed_in_lock", "lock_size"):
        if control_before.get(key) != control_after.get(key):
            out.append((f"positive_control.{key}", control_before.get(key), control_after.get(key)))
    return out


def lock_labels(record: dict, k: int) -> str:
    """The recomputed locks of a rechecked record that equal k, joined by '+' (empty if none)."""
    return "+".join(key for key, value in record.items() if key.startswith("locked_") and value == k and type(value) is int)


def built_past_a_recomputed_lock(record: dict, min_build: int = 64) -> bool:
    """For a greedy record: the recomputed rule-B lock is earlier than the stored one, so a rerun would have stopped at
    max(lock, min_build) and the stored rows after that budget would not exist."""
    after, before = record.get("locked_b"), record["stored"].get("b")
    return after is not None and (before is None or after < before) and any(row["k"] > max(after, min_build) for row in record.get("rows", []))
