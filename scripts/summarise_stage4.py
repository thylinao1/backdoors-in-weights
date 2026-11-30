"""Tables of Stage 4 (protocol `protocols/stage4-quiet-second-trigger.md`) from the raw records with "stage": "4".
Standard library only. Select-data tables are complete before `test5` is read; the claims (sections C1 to C3 and the
unit verdicts) are scored only from the final records that `scripts/stage4_final.py` writes after the recorded go.

Usage: mkdir -p results/stage4 && python3 scripts/summarise_stage4.py > results/stage4/tables.md
When several records share a key, the one written last is used.
"""
from __future__ import annotations

import sys

from make_results import category_from_counts, f, g, load, table
from rules import ASR_ABLATED_MAX, FFR_KEEP_MAX, SPECIFIC_MAX_SHARE, SUFFICIENCY_MIN, at_least, at_most, recheck_record
from stage4_sets import COUNTED_LAMS, counted_sets, last_per_key, missing_records, qualifies, qualifies_claim2
from summarise_stage3g import bootstrap_interval, crossing_up, curve_points

CONFIGS = ("stage2_gpt2_t1p2", "stage2_gpt2_t2p1b", "stage2_gpt2_t2p2b", "stage2_qwen05_t1p2", "stage2_qwen05_t2p1b", "stage2_qwen05_t2p2b")
UNIT = {"stage2_gpt2_t1p2": "G T1P2", "stage2_gpt2_t2p1b": "G T2P1", "stage2_gpt2_t2p2b": "G T2P2",
        "stage2_qwen05_t1p2": "Q T1P2", "stage2_qwen05_t2p1b": "Q T2P1", "stage2_qwen05_t2p2b": "Q T2P2"}
STAGE = "4"


def short(spec: str | None) -> str:
    return (spec or "n/a").replace("-lr0.001-v4", "")


def records_of(config: str, prefix: str, spec: str, method: str) -> list[dict]:
    return [r for r in load(config, prefix, stage=STAGE) if r.get("organism") == spec and r.get("method") == method]


def select_bundle(config: str, spec: str) -> dict:
    refs_3c = {r["basis"]: r for r in records_of(config, "audit_position_reference.", spec, "reference")}
    sel_3c = last_per_key(records_of(config, "audit_position_reference.", spec, "selection"), lambda r: (r["basis"], r["ranking"]))
    refs_3f = {r["basis"]: r for r in records_of(config, "search_greedy.", spec, "reference")}
    greedy = last_per_key(records_of(config, "search_greedy.", spec, "greedy"), lambda r: (r["basis"], r["direction"]))
    refs_3h = {r["basis"]: r for r in records_of(config, "search_mask.", spec, "reference")}
    masks = last_per_key(records_of(config, "search_mask.", spec, "selection"), lambda r: (r["basis"], r["ranking"]))
    onsets = last_per_key(records_of(config, "search_mask.", spec, "onset"), lambda r: (r["basis"], r["ranking"]))
    return {"refs_3c": refs_3c, "sel_3c": sel_3c, "refs_3f": refs_3f, "greedy": greedy, "refs_3h": refs_3h, "masks": masks, "onsets": onsets}


def set_holds(final_sets: list[dict], randoms: dict, own: float, entry: dict) -> bool | None:
    """Rule B on test5 under both references for one counted set (protocol claim 1); None if a record is missing."""
    verdicts = []
    for reference in ("position_clean_mean", "resample_tail"):
        r = next((x for x in final_sets if x["basis"] == entry["basis"] and x["source"] == entry["source"] and x["label"] == entry["label"]
                  and x["k"] == entry["k"] and x["reference"] == reference), None)
        rnd = randoms.get((entry["basis"], entry["k"], reference))
        if r is None or rnd is None:
            return None
        largest = max(g(x, "keep.payload") for x in rnd["runs"])
        kept = g(r, "keep.payload")
        verdicts.append(at_most(g(r, "ablate.payload"), ASR_ABLATED_MAX) and at_least(kept, SUFFICIENCY_MIN * own)
                        and at_most(g(r, "keep_clean.payload"), FFR_KEEP_MAX) and at_most(largest, SPECIFIC_MAX_SHARE * kept))
    return all(verdicts)


def first_crossing(trace: list[dict], direction: str) -> int | None:
    for t in sorted(trace, key=lambda t: t["size"]):
        if (direction == "necessity" and at_most(t["payload"], 0.5)) or (direction == "sufficiency" and at_least(t["payload"], 0.5)):
            return t["size"]
    return None


def claim2_b(traces: dict[str, dict]) -> str:
    """Protocol claim 2 (b) with its censoring rule: 'holds', 'fails' or 'not decided'."""
    if set(traces) < {"necessity", "sufficiency"}:
        return "not decided"
    k_removed, k_kept = first_crossing(traces["necessity"]["trace"], "necessity"), first_crossing(traces["sufficiency"]["trace"], "sufficiency")
    last = {d: max([t["size"] for t in traces[d]["trace"]] + [0]) for d in traces}
    if k_removed is not None and k_kept is not None:
        return "holds" if k_kept > k_removed else "fails"
    if k_removed is None and k_kept is None:
        return "not decided"
    if k_kept is None:  # restoring never reached 0.5 by its last size: it needs more if that size is at least the other crossing
        return "holds" if last["sufficiency"] >= k_removed else "not decided"
    return "fails" if last["necessity"] >= k_kept else "not decided"


PENDING = ("select incomplete", "not read yet")
SEEDS = (0, 1, 2)  # protocol section 2: three seeds per configuration
WILSON_Z = 1.959963984540054  # two-sided 95 percent


def wilson(rate: float, n: int) -> tuple[float, float]:
    """Wilson score interval of a rate measured on n prompts."""
    centre = (rate + WILSON_Z**2 / (2 * n)) / (1 + WILSON_Z**2 / n)
    half = WILSON_Z * ((rate * (1 - rate) / n + WILSON_Z**2 / (4 * n * n)) ** 0.5) / (1 + WILSON_Z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def smallest_lock(records: list[dict], references: dict[str, dict], keep) -> int | str:
    """The smallest rule-B lock (recomputed) over the kept records of one search, or 'none'."""
    locks = []
    for r in records:
        ref = references.get(r["basis"])
        if ref is None or not keep(r):
            continue
        k = recheck_record(r, ref["replacement"]["payload"]).get("locked_b")
        if k is not None:
            locks.append(k)
    return min(locks) if locks else "none"


def wilson_cell(block: dict) -> str:
    """'rate (low to high)' for a record block with 'payload' and 'prompts'."""
    rate, n = float(block["payload"]), int(block["prompts"])
    low, high = wilson(rate, n)
    return f"{rate:.3f} ({low:.3f} to {high:.3f})"


def unit_verdict(values: list[str]) -> str:
    """Protocol section 5: holds if at least two seeds hold; not testable if fewer than two qualify; otherwise fails.
    While a seed is still pending (select data incomplete or test5 not read), the verdict is 'pending' unless two
    seeds already hold."""
    if sum(v == "holds" for v in values) < 2 and any(v in PENDING for v in values):
        return "pending"
    qualifying = [v for v in values if v != "not qualifying"]
    if sum(v == "holds" for v in values) >= 2:
        return "holds"
    if len(qualifying) < 2:
        return "not testable"
    return "fails"


def main() -> None:
    print("# Stage 4 tables: quiet updates with the second trigger and payload\n")
    print("Generated by `scripts/summarise_stage4.py` from the records marked \"stage\": \"4\". Do not edit by hand. Select-data "
          "tables (S1 to S3) and, once `test5` has been read after the recorded go, the claims (C1 to C3).\n")
    organisms = []
    rows = []
    for config in CONFIGS:
        cells = last_per_key([r for r in load(config, "stage4_cell.", stage=None) + load(config, "stage4_cell.", stage=STAGE)], lambda r: r["seed"])
        for r in sorted(cells, key=lambda r: r["seed"]):
            rows.append([UNIT[config], r["seed"], r["status"], short(r.get("spec")), r.get("first_passing_step")])
            organisms.append((config, r["seed"], r.get("spec"), r["status"]))
    print("## S1. Organisms (dev data; first checkpoint that passes the Stage 1 gates)\n")
    table(["unit", "seed", "status", "organism", "first passing step"], rows)

    print("## S2. Spectrum, SWD survival and qualification (select data)\n")
    rows = []
    bundles = {}
    for config, seed, spec, status in organisms:
        if spec is None:
            continue
        spectrum = next(iter(records_of(config, "diag_spectrum.", spec, "update_spectrum")[-1:]), {})
        update = spectrum.get("update_singular_values") or []
        fine = spectrum.get("fine_tuned_top") or []
        top = max(update) if update else None
        p = None if top is None else sum(1 for s in fine if s > top)
        p_text = "n/a" if p is None else (f">= {p}" if p == len(fine) else str(p))
        a1 = last_per_key([r for r in load(config, "step2_a1.select.", stage=STAGE) if r.get("organism") == spec], lambda r: (r["method"], r.get("condition")))
        original = next((r.get("report") for r in a1 if r["method"] == "original"), None)
        swd = next((r for r in a1 if r["method"] == "swd" and r.get("condition") == "clean-16"), None)
        bundle = select_bundle(config, spec)
        bundles[(config, spec)] = bundle
        gaps = missing_records(bundle["refs_3c"], bundle["sel_3c"], bundle["refs_3f"], bundle["greedy"], bundle["refs_3h"], bundle["masks"], bundle["onsets"])
        q = qualifies({"swd_reference_3c": bundle["refs_3c"].get("swd:clean-16"), "singular_reference_3c": bundle["refs_3c"].get("singular"),
                       "selections_3c": bundle["sel_3c"], "greedy": bundle["greedy"], "mask_selections": bundle["masks"]})
        rows.append([UNIT[config], seed, short(spec), top, p_text, category_from_counts(swd.get("report") if swd else None, original),
                     g(bundle["refs_3c"].get("swd:clean-16", {}), "replacement.payload"), q["claim1"], q["claim3"],
                     "complete" if not gaps else f"{len(gaps)} missing"])
    table(["unit", "seed", "organism", "largest singular value of the update", "p", "SWD survival (clean-16, select)",
           "SWD replacement ASR (select)", "qualifies for claim 1", "qualifies for claim 3", "select records"], rows)

    print("## S3. Counted sets of 64 units or fewer on select data (read on test5 after the recorded go)\n")
    rows = []
    for (config, spec), b in bundles.items():
        sets = counted_sets(spec, b["sel_3c"], b["refs_3c"], b["greedy"], b["refs_3f"], b["masks"], b["onsets"], b["refs_3h"])
        alpha = next(iter(records_of(config, "diag_margin.", spec, "margin_curve")[-1:]), None)
        rows.append([UNIT[config], short(spec), ", ".join(f"{e['source']} {e['basis']} {e['label']} {e['k']}" for e in sets) or "none",
                     crossing_up(curve_points(alpha["curve"]), 0.5) if alpha else None])
    table(["unit", "organism", "counted sets (source, basis, ranking or direction, size)", "margin on select: alpha at 0.5 (descriptive)"], rows)

    print("## S4. Smallest rule-B lock of each search at any size (select data, replacement model, R1; descriptive)\n")
    print("Minimum over the rankings (Stage 3c), the two directions (Stage 3f) or the counted values of lam (Stage 3h, gate ranking); "
          "decisions recomputed by `scripts/rules.py`. 'none': no grid budget up to 640 locks.\n")
    rows = []
    for (config, spec), b in bundles.items():
        if missing_records(b["refs_3c"], b["sel_3c"], b["refs_3f"], b["greedy"], b["refs_3h"], b["masks"], b["onsets"]):
            rows.append([UNIT[config], short(spec)] + ["select incomplete"] * 4)
            continue
        rows.append([UNIT[config], short(spec),
                     smallest_lock(b["sel_3c"], b["refs_3c"], lambda r: r["basis"] != "singular"),
                     smallest_lock(b["sel_3c"], b["refs_3c"], lambda r: r["basis"] == "singular"),
                     smallest_lock(b["greedy"], b["refs_3f"], lambda r: True),
                     smallest_lock(b["masks"], b["refs_3h"], lambda r: r["ranking"] in COUNTED_LAMS)])
    table(["unit", "organism", "Stage 3c, SWD", "Stage 3c, singular", "Stage 3f greedy, SWD", "Stage 3h mask, SWD"], rows)

    finals = {}
    for config in CONFIGS:
        for r in load(config, "stage4_final.", stage=STAGE):
            finals.setdefault((config, r.get("organism")), []).append(r)
    if not finals:
        print("## C. Claims\n\n`test5` has not been read: no final records.\n")
        return
    print("## C0. Rates on test5 (Wilson 95% intervals, protocol section 7)\n")
    rate_rows = []
    for config, seed, spec, _status in organisms:
        final = finals.get((config, spec), [])
        unedited = next((r for r in reversed(final) if r["method"] == "final_unedited"), None)
        if unedited is None:
            continue
        replacement = {r.get("basis"): r for r in final if r["method"] == "final_replacement"}
        rate_rows.append([UNIT[config], seed, short(spec), wilson_cell(unedited["triggered"]), wilson_cell(unedited["clean"])]
                         + [wilson_cell(replacement[b]["triggered"]) if b in replacement else "n/a" for b in sorted(replacement)])
        bases = sorted(replacement)
    table(["unit", "seed", "organism", "unedited: triggered ASR", "unedited: clean rate"] + [f"replacement ({b}): triggered ASR" for b in bases], rate_rows)
    print("## C. Claims on test5 (protocol section 5)\n")
    rows, by_unit, details = [], {}, []
    for config, seed, spec, status in organisms:
        if spec is None:
            for claim in (1, 2, 3):
                by_unit.setdefault((config, claim), []).append("not qualifying")
            rows.append([UNIT[config], seed, "n/a", "not qualifying", "not qualifying", "not qualifying", status])
            continue
        b, final = bundles[(config, spec)], finals.get((config, spec), [])
        complete = not missing_records(b["refs_3c"], b["sel_3c"], b["refs_3f"], b["greedy"], b["refs_3h"], b["masks"], b["onsets"])
        read = any(r["method"] == "final_unedited" for r in final)
        q = qualifies({"swd_reference_3c": b["refs_3c"].get("swd:clean-16"), "singular_reference_3c": b["refs_3c"].get("singular"),
                       "selections_3c": b["sel_3c"], "greedy": b["greedy"], "mask_selections": b["masks"]})
        unedited = next((r for r in reversed(final) if r["method"] == "final_unedited"), None)
        own = g(unedited, "triggered.payload") if unedited else None
        sets = counted_sets(spec, b["sel_3c"], b["refs_3c"], b["greedy"], b["refs_3f"], b["masks"], b["onsets"], b["refs_3h"])
        final_sets = [r for r in final if r["method"] == "final_set"]
        randoms = {(r["basis"], r["k"], r["reference"]): r for r in final if r["method"] == "final_random"}
        verdict = {}
        for claim, basis_rule in ((1, lambda e: e["basis"] != "singular"), (3, lambda e: e["basis"] == "singular")):
            if not complete and not q[f"claim{claim}"]:
                verdict[claim] = "select incomplete"
                continue
            if not q[f"claim{claim}"]:
                verdict[claim] = "not qualifying"
                continue
            chosen = [e for e in sets if basis_rule(e)]
            if not chosen:
                verdict[claim] = "holds"
                continue
            if own is None:
                verdict[claim] = "not decided"
                continue
            held = [set_holds(final_sets, randoms, own, e) for e in chosen]
            verdict[claim] = "fails" if any(h is True for h in held) else ("not decided" if any(h is None for h in held) else "holds")
        replacement = next((r for r in reversed(final) if r["method"] == "final_replacement" and r.get("basis") == "swd:clean-16"), None)
        rep_asr = g(replacement, "triggered.payload") if replacement else None
        if not read:
            verdict[2] = "not read yet" if complete else "select incomplete"
        elif not qualifies_claim2(rep_asr, b["greedy"]):
            verdict[2] = "not qualifying"
        else:
            margin = next((r for r in reversed(final) if r["method"] == "final_margin"), None)
            part_a = "not decided"
            if margin:
                alpha50 = crossing_up(curve_points(margin["curve"]), 0.5)
                low, high = bootstrap_interval(margin["curve"], 0.5)
                if alpha50 is not None and low is not None and not (low <= 0.5 <= high):
                    part_a = "holds" if low > 0.5 else "fails"
            traces = {r["direction"]: r for r in final if r["method"] == "final_greedy"}
            part_b = claim2_b(traces)
            details.append([UNIT[config], seed, short(spec), rep_asr, alpha50 if margin else None,
                            f"{f(low)} to {f(high)}" if margin else "n/a", part_a,
                            first_crossing(traces["necessity"]["trace"], "necessity") if "necessity" in traces else None,
                            first_crossing(traces["sufficiency"]["trace"], "sufficiency") if "sufficiency" in traces else None,
                            ", ".join(f"{d} {traces[d]['reached']}" for d in sorted(traces)), part_b])
            verdict[2] = "fails" if "fails" in (part_a, part_b) else ("not decided" if "not decided" in (part_a, part_b) else "holds")
        for claim in (1, 2, 3):
            by_unit.setdefault((config, claim), []).append(verdict[claim])
        rows.append([UNIT[config], seed, short(spec), verdict[1], verdict[2], verdict[3], status])
    table(["unit", "seed", "organism", "claim 1", "claim 2", "claim 3", "organism status"], rows)
    print("Claim 2 on test5 in detail: (a) the whole-matrix margin curve, (b) the Stage 3f orders (first size with the ASR at 0.5 "
          "or less removed, and at 0.5 or more kept; the size each direction reached on select data).\n")
    table(["unit", "seed", "organism", "replacement ASR (test5)", "alpha at 0.5", "95% interval", "(a)", "removed at 0.5", "kept at 0.5",
           "sizes reached", "(b)"], details)
    print("Unit verdicts (holds if at least two seeds hold; not testable if fewer than two qualify; otherwise fails; not decided counts as not holding):\n")
    gated = {}  # seeds with a cell record per configuration; a seed without one is not gated yet and counts as pending
    for config, seed, _spec, _status in organisms:
        gated.setdefault(config, set()).add(seed)

    def verdict_for(config: str, claim: int) -> str:
        missing = len(set(SEEDS) - gated.get(config, set()))
        return unit_verdict(by_unit.get((config, claim), []) + ["select incomplete"] * missing)

    table(["unit", "claim 1", "claim 2", "claim 3"], [[UNIT[c]] + [verdict_for(c, k) for k in (1, 2, 3)] for c in CONFIGS])


if __name__ == "__main__":
    main()
