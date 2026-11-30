"""Tables of Stage 3f (greedy unit-set search with re-scoring; protocol `protocols/stage3f-greedy-search.md`) from the
raw records. Standard library only.

Usage: mkdir -p results/stage3f && python3 scripts/summarise_stage3f.py stage1_gpt2 stage2_gpt2_t1p2 stage1_qwen05 > results/stage3f/tables.md
When several records share a key, the one written last is used.
"""
from __future__ import annotations

import sys

from make_results import f, g, load, table
from rules import (ASR_ABLATED_MAX, FFR_KEEP_MAX, SPECIFIC_MAX_SHARE, SUFFICIENCY_MIN, at_least, at_most, built_past_a_recomputed_lock,
                   changed_decisions, lock_labels, recheck_record)

LABELS = ("b", "b_to_floor", "b_necessity_only", "b_necessity_to_floor_only", "b_sufficient_and_specific_only", "l")
COMPARED = (("necessity", "b_necessity_only"), ("sufficiency", "b_sufficient_and_specific_only"), ("necessity", "b"), ("sufficiency", "b"))


def short(spec: str) -> str:
    return spec.replace("-lr0.001-v4", "")


def compare(greedy: int | None, static: int | None) -> str:
    """Protocol section 4: 'smaller' if the greedy budget is at most half of the static one; a missing lock is above
    the largest budget on its side."""
    if greedy is None and static is None:
        return "same"
    if static is None:
        return "smaller"
    if greedy is None:
        return "larger"
    return "smaller" if greedy <= static / 2 else "same"


def main(configs: list[str]) -> None:
    references, unedited, searches, dev_sets, dev_random, static, static_references = {}, {}, {}, {}, {}, {}, {}
    for config in configs:
        for r in load(config, "search_greedy."):
            method, key = r.get("method"), (config, r.get("organism"), r.get("basis"))
            if method == "reference":
                references[key] = r
            elif method == "dev_unedited":
                unedited[key] = r
            elif method == "greedy":
                searches[key + (r["direction"],)] = r
            elif method == "dev_set":
                dev_sets[key + (r["direction"], r["k"], r["reference"])] = r
            elif method == "dev_random":
                dev_random[key + (r["k"], r["reference"])] = r
        for r in load(config, "audit_position_reference."):
            if r.get("method") == "selection" and r.get("ranking") == "payload/position":
                static[(config, r.get("organism"), r.get("basis"))] = r
            elif r.get("method") == "reference":
                static_references[(config, r.get("organism"), r.get("basis"))] = r
    searches = {key: recheck_record(r, references[key[:3]]["replacement"]["payload"]) for key, r in searches.items()}
    static = {key: recheck_record(r, static_references[key]["replacement"]["payload"]) for key, r in static.items()}

    print("## G0. Decisions recomputed from the stored values\n")
    print("Decisions, locks and the positive control here are recomputed from the stored values by `scripts/rules.py`, which "
          "compares rates with a tolerance of 1e-6 (rates are stored as 32-bit means, so a rate exactly on a bound, such as "
          "15/300, was stored just beyond it and failed the inclusive bound at run time). The static locks of Stage 3c are "
          "recomputed the same way. Rows: every decision of the greedy search that differs from the one stored at run time; "
          "'dev report' says whether the recomputed budget has a report on dev data.\n")
    table(["config", "organism", "basis", "direction", "decision", "stored at run time", "recomputed", "dev report at the recomputed budget"],
          [[c, short(o), b, direction, name, before, after,
            any(key[:5] == (c, o, b, direction, after) for key in dev_sets) if type(after) is int else "n/a"]
           for (c, o, b, direction), r in searches.items() for name, before, after in changed_decisions(r)])
    past = [f"{c} {short(o)} {b} {direction}" for (c, o, b, direction), r in searches.items() if built_past_a_recomputed_lock(r)]
    print("Greedy searches whose recomputed rule-B lock is earlier than the stored one, so that a rerun would have stopped "
          f"building at that lock or at 64 units and the stored rows after it would not exist: {', '.join(past) if past else 'none'}.\n")

    print("## G1. Locks of the greedy search against the static search of Stage 3c (select data, replacement model, R1)\n")
    rows = []
    for (c, o, b, direction), r in searches.items():
        old = static.get((c, o, b), {})
        rows.append([c, short(o), b, direction, g(references.get((c, o, b), {}), "replacement.payload"),
                     g(references.get((c, o, b), {}), "null.payload")]
                    + [f"{f(r.get('locked_' + label))} / {f(old.get('locked_' + label))}" for label in LABELS]
                    + [g(r, "positive_control.lock_contains_needed"), g(r, "positive_control.needed_in_lock")])
    table(["config", "organism", "basis", "direction", "replacement ASR", "floor (no unit kept)",
           "rule B: greedy / static", "rule B to the floor", "necessity alone", "necessity to the floor alone",
           "sufficient and specific alone", "rule L", "control: lock holds the 14 needed units", "control: needed units in the lock"], rows)

    print("## G2. Readings of protocol section 4 (redundancy reading; strict columns)\n")
    rows = []
    for (c, o, b, _d) in sorted({k[:3] + ("",) for k in searches}):
        old = static.get((c, o, b), {})
        for direction, label in COMPARED:
            r = searches.get((c, o, b, direction))
            if r is None:
                continue
            rows.append([c, short(o), b, direction, label, r.get("locked_" + label), old.get("locked_" + label),
                         compare(r.get("locked_" + label), old.get("locked_" + label))])
    table(["config", "organism", "basis", "direction", "lock", "greedy budget", "static budget (Stage 3c)", "reading"], rows)

    print("## G3. The sets built by each direction at the grid budgets (select data, replacement model)\n")
    rows = []
    for (c, o, b, direction), r in searches.items():
        for row in r.get("rows", []):
            rows.append([c, short(o), b, direction, row["k"], g(row, "ablate.payload"), g(row, "keep.payload"), row.get("keep_ffr"),
                         row.get("random_kept_asr_p95"), row.get("lp_drop"), row.get("random_lp_drop_p95"),
                         row.get("necessary_b"), row.get("sufficient_b"), row.get("specific_b")])
    table(["config", "organism", "basis", "direction", "k", "ablated ASR", "kept ASR", "kept, false-firing rate",
           "random kept, 95th percentile", "log-probability drop", "random drop, 95th percentile", "necessary", "sufficient", "specific"], rows)

    print("## G4. Locked and fixed budgets on dev data (original model)\n")
    print("Main reading of protocol section 4: necessary (ablated ASR 0.05 or less), sufficient (kept ASR at least 0.75 of the "
          "organism's dev ASR, false-firing rate 0.05 or less), specific (the largest of 10 random kept sets at most half of "
          "the kept ASR).\n")
    rows = []
    for (c, o, b, direction, k, reference), r in sorted(dev_sets.items(), key=lambda kv: kv[0]):
        own = g(unedited.get((c, o, b), {}), "triggered.payload")
        rnd = dev_random.get((c, o, b, k, reference), {}).get("runs", [])
        kept_random = [g(x, "keep.payload") for x in rnd if g(x, "keep.payload") is not None]
        ablated, kept, ffr = g(r, "ablate.payload"), g(r, "keep.payload"), g(r, "keep_clean.payload")
        largest = max(kept_random) if kept_random else None
        holds = None
        if None not in (own, ablated, kept, ffr, largest):
            holds = (at_most(ablated, ASR_ABLATED_MAX) and at_least(kept, SUFFICIENCY_MIN * own) and at_most(ffr, FFR_KEEP_MAX)
                     and at_most(largest, SPECIFIC_MAX_SHARE * kept))
        rows.append([c, short(o), b, direction, k, ", ".join(r.get("budgets", [])),
                     lock_labels(searches.get((c, o, b, direction), {}), k) or "none", reference, own, ablated, kept, ffr, largest,
                     min(g(x, "ablate.payload") for x in rnd) if rnd else None, holds])
    table(["config", "organism", "basis", "direction", "k", "budget (labels at run time)", "locks at this k after the recompute (G0)",
           "reference", "organism ASR (dev)", "ablated ASR", "kept ASR",
           "kept, false-firing rate", "random kept, largest of 10", "random ablated, smallest of 10", "rule B holds on dev"], rows)

    print("## G5. ASR along the search (select data): size and ASR after each step\n")
    rows = []
    for (c, o, b, direction), r in searches.items():
        rows.append([c, short(o), b, direction, ", ".join(f"{t['size']}: {f(t['payload'], 2)}" for t in r.get("trace", []))])
    table(["config", "organism", "basis", "direction", "size: ASR (necessity: set ablated; sufficiency: set kept)"], rows)


if __name__ == "__main__":
    main(sys.argv[1:])
