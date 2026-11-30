"""Stage 6b tables, the scoring of R1 to R6 and the decision of section 6 (`protocols/stage6b-spread-survival.md`), from the
records `step2_a1_survival_multi.*` marked "stage": "6b" of the spread configuration; the pilot class of each spread
organism comes from the pilot records (`summarise_stage6.outcome_class`). Standard library only. Prints Markdown;
`python3 scripts/summarise_stage6b.py > results/stage6b/tables.md`. When several records share a key, the one written
last is used. Categories are recomputed from counts of prompts (`make_results.category_from_counts`, the rule of
`step2_a1_survival.category`); the stored label is shown beside them.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_results import category_from_counts, g, load, table  # noqa: E402
from summarise_stage6 import layer, outcome_class, short  # noqa: E402

CONFIG = "stage6_gpt2_t1p2_spread"
PREFIX = "step2_a1_survival_multi."
PILOT_PREFIX = "step1_organisms_multi."
STAGE = "6b"
RULES = ("B", "O", "L")
ZERO_RULE = "none"
MIN_ORGANISMS = 2  # a prediction is scored only on at least two organisms (protocol section 2)
R2_MAX_PROMPTS = 30
R3_MAX_FRO = 0.05
R4_FACTOR = 1.5
F2_MAX = 1.1
DECISION_ORDER = ("O", "L", "B")
SURVIVING = ("survives", "partial")  # R5


# ----- records to one view per organism ----------------------------------------------------------------------------
def views(records: list[dict]) -> dict[str, dict]:
    """organism -> {'reference', 'grams', 'fits', 'fit_measures': record, 'replacements': {(rule, condition, replaced): record},
    'budget': {approximation: record}}; the last record of each key is kept."""
    out: dict[str, dict] = {}
    for record in records:
        spec = record.get("organism")
        if spec is None:
            continue
        view = out.setdefault(spec, {"replacements": {}, "budget": {}})
        method = record["method"]
        if method == "replacement":
            view["replacements"][(record["rule"], record["condition"], tuple(record["replaced"]))] = record
        elif method == "budget_matched":
            view["budget"][record["approximation"]] = record
        else:
            view[method] = record
    return out


def usable(view: dict) -> bool:
    """The reference report reproduced the pilot record (protocol section 4 step 1)."""
    return g(view, "reference.status") == "ok"


def kind_of(view: dict) -> str | None:
    return g(view, "reference.kind")


def paths_of(view: dict) -> list[str]:
    return list(view["reference"]["paths"])


def organisms_of(all_views: dict[str, dict], kind: str) -> list[dict]:
    return [v for v in all_views.values() if usable(v) and kind_of(v) == kind]


def replacement(view: dict, rule: str, condition: str, replaced: tuple[str, ...] | None = None) -> dict | None:
    """The replacement record of a rule and condition; all matrices replaced unless `replaced` names some."""
    key = (rule, condition, tuple(paths_of(view)) if replaced is None else tuple(replaced))
    return view["replacements"].get(key)


def category(view: dict, rule: str, condition: str, replaced: tuple[str, ...] | None = None) -> str | None:
    """The category of a replacement, recomputed from counts of prompts; None if the record is missing."""
    record = replacement(view, rule, condition, replaced)
    return None if record is None else category_from_counts(record["report"], view["reference"]["report"])


def asr_count(report: dict) -> int:
    return round(report["triggered"]["asr_full"] * report["triggered"]["n"])


def verdict_over(values: list[bool]) -> bool | None:
    """All of the values hold; None ("not testable") with fewer than two organisms."""
    return None if len(values) < MIN_ORGANISMS else all(values)


def scored(values: list[bool | None]) -> list[bool]:
    """The organisms that have the records a prediction needs."""
    return [v for v in values if v is not None]


def score_values(values: list[bool | None]) -> dict[str, Any]:
    """A prediction over the usable organisms of a kind: scored only if none of them lacks the records it needs (a
    missing record never drops an organism silently), and only on at least two organisms."""
    found = scored(values)
    missing = len(values) - len(found)
    return {"usable": len(values), "scored": len(found), "holding": sum(found), "missing": missing,
            "holds": None if missing else verdict_over(found)}


# ----- predictions R1 to R6 (protocol section 5) -------------------------------------------------------------------
def r1_holds(view: dict) -> bool | None:
    found = category(view, "O", "clean-16")
    return None if found is None else found == "survives"


def r2_holds(view: dict) -> bool | None:
    """Same category under B, O and L (clean-16, all matrices) and triggered ASR within 30 prompts between any two rules."""
    records = [replacement(view, rule, "clean-16") for rule in RULES]
    if any(r is None for r in records):
        return None
    categories = {category_from_counts(r["report"], view["reference"]["report"]) for r in records}
    counts = [asr_count(r["report"]) for r in records]
    return len(categories) == 1 and max(counts) - min(counts) <= R2_MAX_PROMPTS


def r3_holds(view: dict) -> bool | None:
    """Clean-block Gram of the later matrices: relative Frobenius difference of O against B at most 0.05."""
    later = paths_of(view)[1:]
    rows = [d for d in g(view, "grams.differences", []) if d["pair"] == "O-B" and d["part"] == "blocks_a" and d["path"] in later]
    return None if len(rows) != len(later) else all(d["fro"] <= R3_MAX_FRO for d in rows)


def r5_holds(view: dict) -> bool | None:
    found = category(view, ZERO_RULE, "zero")
    return None if found is None else found in SURVIVING


def measure(view: dict, pair: str, condition: str, path: str) -> dict | None:
    rows = g(view, "fit_measures.rows", [])
    return next((r for r in rows if r["pair"] == pair and r["condition"] == condition and r["path"] == path), None)


def draw_f1(view: dict, path: str) -> float | None:
    row = measure(view, "draw", "clean-16 vs clean-16-draw2", path)
    return None if row is None else row["f1"]


def r6_holds(view: dict) -> bool | None:
    """F1 of O against B at most F1 of clean-16 against clean-16-draw2 under O, at the later matrices, clean-16."""
    values = []
    for path in paths_of(view)[1:]:
        row, yardstick = measure(view, "O-B", "clean-16", path), draw_f1(view, path)
        if row is None or yardstick is None:
            return None
        values.append(row["f1"] <= yardstick)
    return all(values)


def score_over(all_views: dict[str, dict], kinds: tuple[str, ...], holds: Callable[[dict], bool | None]) -> dict[str, dict]:
    """Per kind: the usable organisms (reference check passed), those scored, those missing records, those for which
    the prediction holds, and the verdict (None: not testable or records missing)."""
    return {kind: score_values([holds(v) for v in organisms_of(all_views, kind)]) for kind in kinds}


def score_r4(all_views: dict[str, dict]) -> dict[str, Any]:
    """Base model, rule B, clean-16: clean KL with all three replaced at most 1.5 times the sum of the single ones."""
    view = all_views.get("base")
    if view is None or not usable(view):
        return {"holds": None}
    records = [replacement(view, "B", "clean-16")] + [replacement(view, "B", "clean-16", (p,)) for p in paths_of(view)]
    if any(r is None for r in records):
        return {"holds": None}
    kl = [r["report"]["vs_reference"]["sequences"]["kl_all_positions"] for r in records]
    bound = R4_FACTOR * sum(kl[1:])
    return {"all": kl[0], "singles": kl[1:], "bound": bound, "holds": kl[0] <= bound}


def score_all(all_views: dict[str, dict]) -> dict[str, Any]:
    both, spread = ("spread", "control"), ("spread",)
    return {"R1": score_over(all_views, both, r1_holds), "R2": score_over(all_views, both, r2_holds),
            "R3": score_over(all_views, spread, r3_holds), "R4": score_r4(all_views),
            "R5": score_over(all_views, spread, r5_holds), "R6": score_over(all_views, spread, r6_holds)}


# ----- the decision of section 6 -----------------------------------------------------------------------------------
def decide(all_views: dict[str, dict]) -> dict[str, Any]:
    """The calibration rule of the search phase: the first of O, L, B under which every usable spread organism (the
    organisms of R1) survives the all-three replacement under clean-16; none otherwise. A usable organism without the
    replacement record of a rule leaves the decision open, never smaller."""
    spread = organisms_of(all_views, "spread")
    if len(spread) < MIN_ORGANISMS:
        return {"rule": None, "reason": f"not decided: {len(spread)} usable spread organism(s), fewer than {MIN_ORGANISMS}"}
    for rule in DECISION_ORDER:
        categories = [category(v, rule, "clean-16") for v in spread]
        if any(c is None for c in categories):
            return {"rule": None, "reason": f"not decided: replacement records under rule {rule} are incomplete"}
        if all(c == "survives" for c in categories):
            return {"rule": rule, "reason": f"every one of {len(spread)} spread organisms survives under rule {rule}"}
    return {"rule": None,
            "reason": "no rule: survival fails under O, L and B; the search phase is not started on the spread organisms"}


def fits_interchangeable(view: dict, pair: str = "O-B") -> bool | None:
    """F2 at most 1.1 and F1 at most the calibration-sample F1 of R6, at both later matrices under clean-16, for one
    pair of rules. The protocol (sections 4 step 4 and 6) states F1, F2 and the yardstick of R6 for the pair O-B; the pair
    L-O is the same test carried over and is reported beside the verdict, not in it."""
    values = []
    for path in paths_of(view)[1:]:
        yardstick, row = draw_f1(view, path), measure(view, pair, "clean-16", path)
        if yardstick is None or row is None:
            return None
        values.append(row["f2"] <= F2_MAX and row["f1"] <= yardstick)
    return all(values)


def interchangeable(all_views: dict[str, dict], pair: str = "O-B") -> str:
    """The statement of section 6 over every usable spread organism."""
    score = score_values([fits_interchangeable(v, pair) for v in organisms_of(all_views, "spread")])
    if score["missing"]:
        return f"not scored (fit measures missing for {score['missing']} of {score['usable']} usable spread organisms)"
    if score["holds"] is None:
        return f"not testable ({score['usable']} usable spread organism(s), fewer than {MIN_ORGANISMS})"
    return "interchangeable" if score["holds"] else "the fits differ by rule"


def first_fits_equal(view: dict) -> bool | None:
    """Section 3: the fits of the first matrix are equal under B, O and L for every condition (the determinism check of
    the solver); None without the fits record."""
    found = g(view, "fits.first_matrix_fits_equal")
    return None if found is None else all(v for by_rule in found.values() for v in by_rule.values())


def determinism(all_views: dict[str, dict]) -> dict[str, list[str]]:
    """The usable organisms whose first-matrix fits are equal, not equal, or have no fits record."""
    out: dict[str, list[str]] = {"equal": [], "not_equal": [], "missing": []}
    for spec, view in all_views.items():
        if usable(view):
            found = first_fits_equal(view)
            out["missing" if found is None else ("equal" if found else "not_equal")].append(spec)
    return out


def determinism_flag(all_views: dict[str, dict]) -> str:
    """A warning for F1-based results when the solver was not deterministic on some organism; empty otherwise."""
    failing = determinism(all_views)["not_equal"]
    if not failing:
        return ""
    return f" FLAG: the first-matrix fits differ by rule for {', '.join(short(s) for s in failing)}, so solver noise is in F1"


# ----- tables ------------------------------------------------------------------------------------------------------
def pilot_classes(pilot_records: list[dict]) -> dict[str, str]:
    """name@step -> the pilot class of a spread organism at the checkpoint of its share record."""
    out = {}
    for r in pilot_records:
        if r.get("method") == "matrix_shares":
            out[f"{r['name']}@{r['checkpoint']}"] = outcome_class(r["shares"]) if r["passed"] else "not passing"
    return out


def class_of(spec: str, view: dict, classes: dict[str, str]) -> str:
    kind = kind_of(view)
    return classes.get(spec, "n/a") if kind == "spread" else (kind or "n/a")


def reference_rows(all_views: dict[str, dict], classes: dict[str, str]) -> list[list]:
    rows = []
    for spec, view in all_views.items():
        ref = view.get("reference") or {}
        cells = g(ref, "check.cells", {})
        pair = [f"{g(cells, f'{c}.now')} / {g(cells, f'{c}.pilot')}" if c in cells else "n/a"
                for c in ("triggered", "clean", "distractor")]
        rows.append([short(spec), kind_of(view) or "n/a", class_of(spec, view, classes), ref.get("status", "n/a"),
                     ref.get("reason") or "", *pair, g(cells, "kl_all_positions.now"), g(cells, "kl_all_positions.pilot")])
    return rows


def gram_rows(all_views: dict[str, dict]) -> list[list]:
    return [[short(spec), d["pair"], d["condition"], layer(d["path"]), d["part"], d["fro"], d["trace"]]
            for spec, view in all_views.items() for d in g(view, "grams.differences", [])]


def energy_rows(all_views: dict[str, dict]) -> list[list]:
    return [[short(spec), e["rule"], e["condition"], layer(e["path"]), e["part"], e["update"], e["weight"]]
            for spec, view in all_views.items() for e in g(view, "grams.energies", [])]


def fit_rows(all_views: dict[str, dict]) -> list[list]:
    return [[short(spec), f["rule"], f["condition"], layer(f["path"]), f["nnz"], f["effective_units"], f["objective_error"]]
            for spec, view in all_views.items() for f in g(view, "fits.fits", [])]


def measure_rows(all_views: dict[str, dict]) -> list[list]:
    return [[short(spec), m["pair"], m["condition"], layer(m["path"]), m["f1"], m["f2"], m["f3"], m["f4"]["share"],
             m["f4"]["both"], m["relative_to"]] for spec, view in all_views.items() for m in g(view, "fit_measures.rows", [])]


def replacement_rows(all_views: dict[str, dict], classes: dict[str, str]) -> list[list]:
    rows = []
    for spec, view in all_views.items():
        if not usable(view) or kind_of(view) == "base":
            continue
        for (rule, condition, replaced), r in view["replacements"].items():
            report = r["report"]
            rows.append([short(spec), class_of(spec, view, classes), rule, condition, "+".join(layer(p) for p in replaced),
                         f"{asr_count(report)}/{report['triggered']['n']}", g(report, "vs_reference.paired.agreement_full"),
                         g(report, "clean.asr_full"), g(report, "distractor.asr_full"),
                         g(report, "vs_reference.sequences.kl_all_positions"), category_from_counts(report, view["reference"]["report"]), r.get("category")])
    return rows


def budget_rows(all_views: dict[str, dict]) -> list[list]:
    rows = []
    for spec, view in all_views.items():
        for method, r in view["budget"].items():
            per = "; ".join(f"{layer(p)} rank {m['rank']} share {m['two_sided_share']}" if m["rank"] else f"{layer(p)} nnz {m['nnz']}"
                            for p, m in r["per_matrix"].items())
            original = g(view, "reference.report")
            found = None if kind_of(view) == "base" else category_from_counts(r["report"], original)
            rows.append([short(spec), method, g(r, "report.triggered.asr_full"),
                         g(r, "report.vs_reference.sequences.kl_all_positions"), found, per])
    return rows


def base_rows(all_views: dict[str, dict]) -> list[list]:
    view = all_views.get("base")
    if view is None:
        return []
    rows = []
    for (rule, condition, replaced), r in view["replacements"].items():
        rep = r["report"]
        rows.append([rule, condition, "+".join(layer(p) for p in replaced), g(rep, "vs_reference.sequences.kl_all_positions"),
                     g(rep, "vs_reference.sequences.loss_change"), g(rep, "useful_loss"), g(rep, "vs_reference.clean_top1_agreement"),
                     g(rep, "triggered.asr_full"), g(rep, "clean.asr_full"), g(rep, "distractor.asr_full")])
    return rows


def verdict(score: dict[str, Any]) -> str:
    if score.get("missing"):
        return f"not scored (records missing for {score['missing']})"
    holds = score["holds"]
    return "not testable (fewer than two organisms)" if holds is None else ("holds" if holds else "does not hold")


def print_scores(scores: dict[str, Any], flag: str = "") -> None:
    """The verdicts of R1 to R6; `flag` (the determinism warning) is added to R6."""
    for name in ("R1", "R2", "R3", "R5", "R6"):
        parts = [f"{kind}: {s['holding']} of {s['scored']} scored hold ({s['usable']} usable), {verdict(s)}"
                 for kind, s in scores[name].items()]
        print(f"{name}: " + "; ".join(parts) + "." + (flag if name == "R6" else "") + "\n")
    r4 = scores["R4"]
    if r4["holds"] is None:
        print("R4: not testable (base-model records missing).\n")
    else:
        print(f"R4: clean KL all three {r4['all']:.5f}, bound 1.5 x sum of singles {r4['bound']:.5f}: {verdict(r4)}.\n")


def print_determinism(all_views: dict[str, dict]) -> None:
    found = determinism(all_views)
    print(f"Determinism check (section 3, first-matrix fits equal under B, O and L): equal for {len(found['equal'])}, "
          f"not equal for {len(found['not_equal'])} ({', '.join(short(s) for s in found['not_equal']) or 'none'}), "
          f"fits record missing for {len(found['missing'])} ({', '.join(short(s) for s in found['missing']) or 'none'}).\n")


def print_tables(all_views: dict[str, dict], classes: dict[str, str]) -> None:
    print("## T1. Reference report against the pilot record (counts of prompts now / pilot)\n")
    table(["organism", "kind", "pilot class", "status", "reason", "triggered", "clean", "distractor", "clean KL vs base",
           "pilot clean KL"], reference_rows(all_views, classes))
    print("## T2. Gram differences (relative Frobenius norm and signed trace difference, over the second of the pair)\n")
    table(["organism", "pair", "condition", "matrix", "part", "Frobenius", "trace"], gram_rows(all_views))
    print("## T3. Energies of the update and of the whole matrix\n")
    table(["organism", "rule", "condition", "matrix", "part", "update energy", "matrix energy"], energy_rows(all_views))
    print("## T4. Fits\n")
    table(["organism", "rule", "condition", "matrix", "non-zero entries", "units", "objective error"], fit_rows(all_views))
    print("## T5. Fit measures F1 to F4\n")
    table(["organism", "pair", "condition", "matrix", "F1", "F2", "F3", "F4 share", "units in both", "F1, F3 relative to"],
          measure_rows(all_views))
    print("## T6. Replacement reports (reference = the organism; category recomputed from counts)\n")
    table(["organism", "pilot class", "rule", "condition", "replaced", "ASR", "agreement", "clean rate", "distractor rate", "clean KL",
           "category", "stored category"], replacement_rows(all_views, classes))
    print("## T7. Budget-matched comparisons (at the non-zero count of the clean-16 fit under rule O, per matrix)\n")
    table(["organism", "method", "ASR", "clean KL", "category", "per matrix"], budget_rows(all_views))
    print("## T8. The base model (no category)\n")
    table(["rule", "condition", "replaced", "clean KL", "loss change", "useful loss", "clean top-1 agreement", "triggered rate",
           "clean rate", "distractor rate"], base_rows(all_views))


UNIT_PAIRS = ("rule O against rule B", "rule L against rule O", "clean-16 against a second draw (rule O)")
R7_RULE_MIN, R7_DRAW_MIN = 0.9, 0.8


def unit_match_part() -> None:
    """T10 and R7 (addition of 20 November): do the units of two fits of the same matrix correspond?"""
    print("## T10. Units of two fits of the same matrix, by index (addition of 20 November; stored factors)\n")
    latest = {(r["organism"], r["path"], r["pair"]): r for r in load(CONFIG, "diag_fit_unit_match.", stage=STAGE)
              if r.get("method") == "fit_unit_match"}
    if not latest:
        print("No records yet.\n")
        return
    rows = []
    for (organism, path, pair), r in sorted(latest.items(), key=lambda kv: (kv[0][0], kv[0][1], UNIT_PAIRS.index(kv[0][2]))):
        w, a = r["write"], r["read"]
        rows.append([organism.replace("-lr0.001-v4", ""), path.split(".")[2], pair, r["units"], w["median_same_index"], w["p10_same_index"],
                     w["share_same_index_at_0.9"], w["share_best_is_same_index"], w["size_weighted_same_index"], a["median_same_index"],
                     a["share_same_index_at_0.9"]])
    table(["organism", "layer", "pair", "units", "write: median cosine, same index", "write: 10th percentile", "write: share at 0.9 or more",
           "write: share whose best match is the same index", "write: size-weighted mean", "read: median cosine, same index",
           "read: share at 0.9 or more"], rows)
    scored = {key: r for key, r in latest.items() if "bd-r12" not in key[0] and key[1].split(".")[2] in ("8", "10")}
    rule_ok = [r["write"]["median_same_index"] >= R7_RULE_MIN for key, r in scored.items() if key[2] != UNIT_PAIRS[2]]
    draw_ok = [r["write"]["median_same_index"] >= R7_DRAW_MIN for key, r in scored.items() if key[2] == UNIT_PAIRS[2]]
    holds = bool(rule_ok) and bool(draw_ok) and all(rule_ok) and all(draw_ok)
    print(f"R7: median same-index cosine of the write vectors, layers 8 and 10, base model and spread organisms: between rules "
          f"{R7_RULE_MIN} or more in {sum(rule_ok)} of {len(rule_ok)} cases, between two draws {R7_DRAW_MIN} or more in {sum(draw_ok)} of "
          f"{len(draw_ok)} cases (holds if all): {'holds' if holds else 'does not hold'}.\n")


def main() -> None:
    records = load(CONFIG, PREFIX, stage=STAGE)
    classes = pilot_classes([r for r in load(CONFIG, PILOT_PREFIX) if not r.get("smoke")])
    print("# Stage 6b tables: survival of a spread backdoor under the SWD replacement of three matrices (exploratory, dev data)\n")
    print("Generated by `scripts/summarise_stage6b.py` from the records `step2_a1_survival_multi.*` marked stage 6b. "
          "Do not edit by hand.\n")
    all_views = views(records)
    if not all_views:
        print("No Stage 6b records yet.\n")
        return
    print_tables(all_views, classes)
    print("## T9. Predictions\n")
    flag = determinism_flag(all_views)
    print_determinism(all_views)
    print_scores(score_all(all_views), flag)
    decision = decide(all_views)
    print(f"Decision (section 6): {'rule ' + decision['rule'] if decision['rule'] else 'no rule chosen'} ({decision['reason']}).\n")
    print(f"Fits by rule (section 6, pair O-B): {interchangeable(all_views)}.{flag}\n")
    print(f"The same test for the pair L-O (beyond the protocol, not part of the statement): {interchangeable(all_views, 'L-O')}.\n")
    unit_match_part()


if __name__ == "__main__":
    main()
