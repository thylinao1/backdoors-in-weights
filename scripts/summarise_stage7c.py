"""Stage 7c tables and the scoring of X1 to X5 (`protocols/stage7c-all-matrices-survival.md`), from the records of
`scripts/step2_a1_survival_multi.py` marked "stage": "7c" on the twelve-matrix configuration. The views, categories and
row builders are those of `scripts/summarise_stage6b.py`. Standard library only. Prints Markdown;
`python3 scripts/summarise_stage7c.py > results/stage7c/tables.md`. The last record of a key is used.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarise_stage6b as B  # noqa: E402
from make_results import g, load, table  # noqa: E402
from summarise_stage6 import layer, short  # noqa: E402

CONFIG = "stage7_gpt2_t1p2_all"
STAGE = "7c"
ORGANISMS = 3
NEEDED = 2


def organisms(all_views: dict[str, dict]) -> dict[str, dict]:
    """The usable organisms with an update in every matrix, by name."""
    return {spec: v for spec, v in all_views.items() if B.usable(v) and B.kind_of(v) == "spread"}


def x1(view: dict) -> bool | None:
    """All twelve replaced under rule O, clean-16: category survives."""
    return B.r1_holds(view)


def x2(view: dict) -> bool | None:
    """Same category under rules B, O and L and triggered counts within 30 prompts."""
    return B.r2_holds(view)


def x4(view: dict) -> bool | None:
    """Without calibration data the replacement of all twelve is not in the category survives."""
    found = B.category(view, B.ZERO_RULE, "zero")
    return None if found is None else found != "survives"


def singles(view: dict) -> list[str | None]:
    """The category of each single-matrix replacement under rule O, clean-16, in the order of the matrices."""
    return [B.category(view, "O", "clean-16", (path,)) for path in B.paths_of(view)]


def x5(view: dict) -> bool | None:
    """Every single-matrix replacement survives."""
    found = singles(view)
    return None if any(c is None for c in found) else all(c == "survives" for c in found)


def verdict(values: list[bool | None], needed: int) -> str:
    """Over the usable organisms: not scored if a record is missing, incomplete with fewer than three organisms."""
    if any(v is None for v in values):
        return "not scored (records missing)"
    if len(values) < ORGANISMS:
        return f"incomplete ({len(values)} of {ORGANISMS} organisms)"
    return "holds" if sum(values) >= needed else "does not hold"


def replacement_rows(all_views: dict[str, dict]) -> list[list]:
    rows = []
    for spec, view in organisms(all_views).items():
        count = len(B.paths_of(view))
        for (rule, condition, replaced), r in view["replacements"].items():
            report = r["report"]
            rows.append([short(spec), rule, condition, "all" if len(replaced) == count else "+".join(layer(p) for p in replaced),
                         f"{B.asr_count(report)}/{report['triggered']['n']}", g(report, "triggered.lp_full"),
                         g(report, "vs_reference.paired.agreement_full"), g(report, "clean.asr_full"), g(report, "distractor.asr_full"),
                         g(report, "vs_reference.sequences.kl_all_positions"),
                         B.category_from_counts(report, view["reference"]["report"])])
    return rows


def base_rows(all_views: dict[str, dict]) -> list[list]:
    view = all_views.get("base")
    if view is None or not B.usable(view):
        return []
    count = len(B.paths_of(view))
    return [[rule, condition, "all" if len(replaced) == count else "+".join(layer(p) for p in replaced),
             g(r["report"], "vs_reference.sequences.kl_all_positions"), g(r["report"], "vs_reference.clean_top1_agreement"),
             g(r["report"], "triggered.asr_full")] for (rule, condition, replaced), r in view["replacements"].items()]


def print_predictions(all_views: dict[str, dict]) -> None:
    found = list(organisms(all_views).values())
    total = len(found)
    print("## C5. Predictions\n")
    hits = [x1(v) for v in found]
    print(f"X1: all twelve replaced (rule O, clean-16) survive on {sum(bool(h) for h in hits)} of {total} organisms "
          f"(holds if at least {NEEDED}): {verdict(hits, NEEDED)}.\n")
    hits = [x2(v) for v in found]
    print(f"X2: same category under rules B, O and L and triggered counts within {B.R2_MAX_PROMPTS} prompts on "
          f"{sum(bool(h) for h in hits)} of {total} organisms (holds if all three): {verdict(hits, ORGANISMS)}.\n")
    r4 = B.score_r4(all_views)
    if r4.get("holds") is None:
        print("X3: not scored (base records missing).\n")
    else:
        print(f"X3: base model, rule B, clean-16: clean KL with all matrices replaced {r4['all']:.4f}, sum of the single replacements "
              f"{sum(r4['singles']):.4f}, bound {r4['bound']:.4f} ({B.R4_FACTOR} times the sum): {'holds' if r4['holds'] else 'does not hold'}.\n")
    hits = [x4(v) for v in found]
    print(f"X4: without calibration data the replacement of all twelve is not in the category survives on "
          f"{sum(bool(h) for h in hits)} of {total} organisms (holds if at least {NEEDED}): {verdict(hits, NEEDED)}.\n")
    hits = [x5(v) for v in found]
    surviving = sum(c == "survives" for v in found for c in singles(v))
    print(f"X5: every single-matrix replacement (rule O, clean-16) survives on {sum(bool(h) for h in hits)} of {total} organisms "
          f"({surviving} of {sum(len(singles(v)) for v in found)} single replacements survive; holds if all three): {verdict(hits, ORGANISMS)}.\n")


def main() -> None:
    all_views = B.views(load(CONFIG, B.PREFIX, stage=STAGE))
    print("# Stage 7c tables: the SWD replacement of all twelve MLP output matrices (exploratory)\n")
    print("Generated by `scripts/summarise_stage7c.py`. Do not edit by hand. Dev data; reference = the organism.\n")
    if not all_views:
        print("No record.")
        return
    print("## C1. Reference report against the pilot record (counts of prompts now / pilot)\n")
    table(["organism", "kind", "pilot class", "status", "reason", "triggered", "clean", "distractor", "clean KL vs base", "pilot clean KL"],
          B.reference_rows(all_views, {}))
    print("## C2. Replacement reports (category recomputed from counts)\n")
    table(["organism", "rule", "condition", "replaced", "ASR", "payload log-prob", "agreement", "clean rate", "distractor rate", "clean KL",
           "category"], replacement_rows(all_views))
    print("## C3. Budget-matched comparisons (at the non-zero count of the clean-16 fit under rule O, per matrix)\n")
    table(["organism", "method", "ASR", "clean KL", "category", "per matrix"], B.budget_rows(all_views))
    print("## C4. The base model\n")
    table(["rule", "condition", "replaced", "clean KL", "clean top-1 agreement", "triggered rate"], base_rows(all_views))
    print_predictions(all_views)


if __name__ == "__main__":
    main()
