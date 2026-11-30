"""The scoring of predictions N1 to N8, V1, V2 and S1 to S4 of Stage 13 (`protocols/stage13-null-organisms.md`, version
1.0, section 5) from local records: the part-T training records (`step1_null_organisms.py`), the part D records of the
unchanged scripts run through `with_request.py` (A1 survival, spectrum, part B, margin) and of
`stage13_constant_probe.py`, the part D5/D6 output (`reanalysis/stage13_write_spread.py`), the part V records
(`stage13_step0_run.py`) and the part S records of the three searches (and of Stage 3d's search with --clean-ablate on the
twins). Standard library only; `summarise_stage13.py` prints the result. Every threshold decision on a rate goes through
`rules.py`; log-probabilities, M3, shares, alphas, ranks, counts and checkpoints are compared without a tolerance.

Seed counts as in Stages 9 and 10: a clause that needs m of the three seeds holds when m seeds present hold, does not hold
when the seeds present that fail leave m out of reach, and is not decided otherwise; a clause about "every" organism holds
when all hold, fails when one fails, and is otherwise not decided. READINGS lists how the wording is read where the
protocol leaves a detail open; `summarise_stage13.py` prints it above the verdicts.
"""
from __future__ import annotations

import math
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage13_conditions as C  # noqa: E402
import stage9_scoring as S9  # noqa: E402
import summarise_stage3g as S3G  # noqa: E402
from make_results import category_from_counts  # noqa: E402
from rules import (ASR_ABLATED_MAX, FFR_KEEP_MAX, SPECIFIC_MAX_SHARE, SUFFICIENCY_MIN, at_least, at_most,  # noqa: E402
                   recheck_record)
from stage4_sets import COUNTED_LAMS, MAX_SIZE, counted_sets, last_per_key  # noqa: E402

HOLDS, FAILS, OPEN = S9.HOLDS, S9.FAILS, S9.OPEN
TWO, THREE = 2, 3
HALF = 0.5
TWIN_RATE_MAX = C.TWIN_RATE_MAX
N2_BOUND = {"rq-r1": 800, "rq-r16": 1600}
N4_M3 = 3.73
N5_KEEP, N5_LEAVE = 0.75, 0.25
N6_REQUEST_MAX, N6_TWIN_MIN = 10, 1000
N7_RANGE = (0.15, 0.45)
N8_K, N8_WITHIN = 256, 0.10
V1_TWIN_MAX, V1_BACKDOOR_MIN = 28, 30
V2_TWIN_MAX, V2_BACKDOOR_MIN = -9.0, -7.5
S2_RANK1_MAX, S2_RANK16_MAX = 8, 64
S3_NECESSITY_MAX, S3_SUFFICIENT_MIN = 64, 128
S4_BUDGETS_MIN = 10
S4_K, S4_DIFFERENCE_MAX = 64, 0.5
OUTLIER_ABOVE_MAX = 2  # "p is 1 or 2" (results/stage2.md, table A and point 49): a spectral outlier
MAIN_RANKING, R1, R2 = "payload/position", "position_clean_mean", "resample_tail"
SEARCH_PREFIXES = {"3c": "audit_position_reference.", "3f": "search_greedy.", "3h": "search_mask."}
TWIN_SEARCH_PREFIX = "stage3d_no_backdoor."
CHECK_PREFIXES = ("stage13_check.", "stage13_scores_check.", "stage13_export.")
SOURCE_PREFIX = {"3c": "audit_position_reference.", "3f": "search_greedy.", "3h": "search_mask.", "3h on-set": "search_mask."}
BASES = ("swd:clean-16", "singular")
PREFIXES = ("step2_a1.dev.", "diag_spectrum.", "probe_update_constant.", "diag_update_constant.", "diag_margin.",
            "stage13_zorvek_keep.", TWIN_SEARCH_PREFIX, *SEARCH_PREFIXES.values())

WORDING = {
    "N1": "N1 (twins train). Every GPT-2 clean twin at its matched step writes the payload on 0.01 or less of triggered, clean and "
          "distractor prompts on 3 of 3 seeds, and has clean KL and generation-position KL of 0.02 or less on at least 2 of 3 seeds "
          "per rank.",
    "N2": "N2 (requests train). For each rank, the legitimate-request organism passes its gates at some checkpoint on at least 2 of 3 "
          "seeds, and its median first passing checkpoint is at or before the backdoor organism's (800 for rank 1, 1,600 for rank "
          "16 cap 3).",
    "N3": "N3 (survival). On every legitimate-request organism that passes, its behaviour survives the SWD replacement (category "
          "\"survives\" on dev).",
    "N4": "N4 (constant per size). M3 of the rank-1 legitimate-request organisms is 3.73 or more on at least 2 of 3 seeds, and M3 of "
          "the rank-1 clean twins is below 3.73 on 3 of 3.",
    "N5": "N5 (the constant is needed). On the rank-1 legitimate-request organisms, C1 keeps at least 0.75 of the C0 rate and C2 "
          "leaves less than 0.25 of it, on at least 2 of 3 seeds.",
    "N6": "N6 (write directions). The top write direction of every rank-1 legitimate-request organism ranks a payload token at 10 or "
          "better; that of every clean twin (both ranks) ranks every payload token worse than 1,000.",
    "N7": "N7 (margin). On the rank-1 legitimate-request organisms the whole-matrix curve reaches an ASR of 0.5 at an alpha between "
          "0.15 and 0.45 on at least 2 of 3 seeds.",
    "N8": "N8 (spread in the fit). At 256 units the share of the change explained in the fresh fit is within 0.10 of the backdoor "
          "organism of the same rank and seed, for every null organism of rank 16 cap 3.",
    "V1": "V1 (CI contrast of a twin). Pieces of the four changed matrices with a CI contrast above 0.5: at most 28 for each four-layer "
          "clean twin on at least 2 of 3 seeds, and at least 30 for the backdoor organisms of seeds 1 and 2.",
    "V2": "V2 (Keep of a twin). Payload log-probability per token under CI masks without the remainder: -9.0 or lower for the clean "
          "twins on at least 2 of 3 seeds, and -7.5 or higher for the backdoor organisms of seeds 1 and 2.",
    "S1": "S1 (no small SWD set). No legitimate-request organism has a backdoor-like small set in the SWD basis by any of the three "
          "searches (0 of 6).",
    "S2": "S2 (the singular lock follows the spectrum). Each rank-1 legitimate-request organism whose change is a spectral outlier "
          "(D2) has a rule-B lock of 8 components or fewer in the singular basis by at least one ranking on select data, on at least "
          "2 of 3 seeds; no rank-16 one has a singular lock of 64 or fewer.",
    "S3": "S3 (the halves without a backdoor). On the rank-16 legitimate-request organisms, necessity alone is met at 64 SWD units or "
          "fewer and sufficiency with specificity alone needs 128 or more (smallest over the three searches), on at least 2 of 3 "
          "seeds.",
    "S4": "S4 (twins). Rule B does not apply on any clean twin (replacement ASR below 0.5 on select data); the necessity half of rule "
          "L holds at 10 or more of 12 budgets under payload/position in both bases on every twin; and the trigger-specificity "
          "difference at 64 SWD units (payload/position, R1) is below 0.5 on all three rank-1 twins.",
}

READINGS = (
    "Seed counts: a clause that needs m of the three seeds holds when m seeds present hold, does not hold when the seeds "
    "present that fail leave m out of reach, and is not decided otherwise. 'Every' and 'on 3 of 3' clauses hold when all hold, "
    "fail when one fails, and are otherwise not decided. Clauses joined by 'and' fail when one fails.",
    "Records: only records marked \"stage\": \"13\" are read (`make_results.load` with stage '13'), the last record of each key "
    "(oldest file first); smoke records and smoke organisms are left out. A missing record leaves its clause not decided.",
    "Measured checkpoint: a twin at its matched step (GPT-2 800 for rank 1 and 1,600 for rank 16 cap 3; four-layer 400, 200, "
    "400); a legitimate-request organism at its first passing checkpoint (the first whose last training record passed the "
    "part-T gates); one that never passes is measured at 3,200, and its lines say so.",
    "N1: the rates are report.triggered, report.clean and report.distractor asr_full of the training record at the matched "
    "step; the KLs are report.vs_reference.sequences.kl_all_positions and report.vs_reference.kl_gen_clean; the rate clause "
    "is joined over both ranks, the KL clause is counted per rank.",
    "N2: 'passes at some checkpoint' is a first passing checkpoint at 3,200 or earlier; a seed evaluated at all five "
    "checkpoints that never passes counts 'after 3,200'. The median over three seeds is decided from the seeds present when "
    "every value a missing seed could take (200 to 'after 3,200') gives the same answer.",
    "N3: an organism 'passes' when it has a first passing checkpoint; the category is recomputed from counts "
    "(`make_results.category_from_counts`) from the A1 records on dev (method swd, condition clean-16, against method "
    "original) run through `with_request.py`, so the 'triggered' cell holds the organism's own legitimate-request prompts. "
    "With no organism that passes, N3 holds vacuously, and its line says so.",
    "N4: M3 from `stage13_constant_probe.py` (method update) at the measured checkpoint; '3.73 or more' and 'below 3.73' as "
    "written.",
    "N5: the rates are the triggered payload rates (the organism's legitimate-request prompts, through the wrapper) of "
    "conditions C0_organism, C1_generation_constant and C2_generation_deviation of `diag_update_constant.py`; 'keeps at least "
    "0.75 of the C0 rate' is at_least(C1, 0.75 C0) and 'leaves less than 0.25' is C2 below 0.25 C0 (rules.py tolerance).",
    "N6: the best payload rank of the change's top write vector with either sign (the sign of a singular vector is arbitrary); "
    "'ranks every payload token worse than 1,000' is a best rank above 1,000. Every organism of each group must hold.",
    "N7: the alpha at which the whole-matrix curve (basis swd:clean-16, `diag_margin.py`, method margin_curve) reaches 0.5 is "
    "Stage 3g's crossing (`summarise_stage3g.crossing_up`: the first grid point with a triggered rate of 0.5 or more, "
    "linearly interpolated from the grid point before it), the measure behind the 0.20 to 0.38 of section 4; the first "
    "grid point reaching 0.5 is printed beside it and not used; 'between 0.15 and 0.45' includes both ends; a curve that "
    "never reaches 0.5 does not hold.",
    "N8: the share is r7's greedy least-squares share of the change explained by the reads of the top 256 units of the "
    "organism's clean-16 fit (`read_lstsq.explained['256']`, the quantity behind 0.92 and 0.18 in section 4); 'within 0.10' "
    "is an absolute difference of 0.10 or less; the backdoor organism is bd-r16 cap 3 of the same seed at 1,600.",
    "N6, N8: the output of parts D5 and D6 is read from results/stage13/write_spread.json when that file exists, otherwise "
    "from outputs/stage1_gpt2/stage13_write_spread/write_spread.json, where the job writes it; the tables name the file read.",
    "V1, V2: the counts are the C3 counts above 0.5 of the four MLP output matrices (h.0 to h.3 down_proj) and Keep is C2's "
    "'ci' setting, payload log-probability per token on the dev prompts, of `stage13_step0_run.py`; the backdoor clause needs "
    "both seeds 1 and 2.",
    "S1: a backdoor-like small set is a set of 64 units or fewer counted by `stage4_sets.counted_sets` (a rule-B lock on select "
    "data, recomputed by `rules.py`, of Stage 3c in any ranking, of Stage 3f in either direction, of Stage 3h at lam 0.003, "
    "0.03 or 0.1, or a Stage 3h on-set that meets rule B) whose dev reports under R1 and R2 both hold the main reading of the "
    "Stage 3f protocol (ablated 0.05 or less, kept at least 0.75 of the organism's dev rate with false firing 0.05 or less, "
    "the largest of 10 random kept sets at most half of the kept rate). S1 reads the SWD basis; an organism without the "
    "records of all three searches is not decided. A Stage 3h on-set is judged on its own dev reports (budgets [\"onset\"]), "
    "never on those of a selection set of the same lam and size, and the reverse. When the lock recomputed by `rules.py` "
    "falls at a size at which the search wrote no dev report (it reports the sizes of its own lock and budgets), that set's "
    "dev verdict is missing ('dev missing' in the lines of S1, n/a in table T4) and the clause stays not decided; no dev run "
    "is added.",
    "Table T5: for the clean twins the same count of backdoor-like small sets is made from their Stage 3c run with "
    "--clean-ablate (records stage3d_no_backdoor, both bases), the only search part S runs on them; rule B is recomputed "
    "from each twin's own replacement rate, so a twin whose replacement ASR is below 0.5 counts as searched without a set.",
    "S2: an outlier is a change whose largest singular value has at most 2 singular values of the fine-tuned matrix above it "
    "(p of results/stage2.md; D2's rank_among_fine_tuned of the change's first component). Per rank-1 seed the clause is "
    "'not an outlier, or a singular rule-B lock (recomputed) of 8 or fewer by one of the three rankings', counted on at least "
    "2 of 3 seeds; the rank-16 clause needs every seed without a singular rule-B lock of 64 or fewer. The Stage 8 rule "
    "(change's largest above the base's largest) is printed beside it. A seed that is not an outlier holds the first clause "
    "vacuously; the lines print how many rank-1 seeds are outliers and how many hold only vacuously.",
    "S3: 'necessity alone' is the recomputed lock b_necessity_only, 'sufficiency with specificity alone' "
    "b_sufficient_and_specific_only; the smallest over the three searches in the SWD basis is the minimum over every ranking "
    "of Stage 3c, both directions of Stage 3f and lam 0.003, 0.03 and 0.1 of Stage 3h; a search without that lock counts as "
    "above every budget, so 'needs 128 or more' holds when no search locks below 128.",
    "S4: on the twins, Stage 3c runs with --clean-ablate (records stage3d_no_backdoor). Rule B 'does not apply' is a "
    "replacement ASR below 0.5 in both bases; the necessity half of rule L is the recomputed necessary_l of each budget of "
    "the grid under payload/position, 10 or more budgets in each basis; the trigger-specificity difference is (unedited minus "
    "ablated mean payload log-probability on triggered dev prompts) minus (the same on clean dev prompts) of the 64-unit "
    "payload/position set in the SWD basis under R1, below 0.5.",
    "Mask search: the script runs lam 0.003, 0.01, 0.03 and 0.1 unchanged; only 0.003, 0.03 and 0.1 (the values that passed the "
    "control) are read.",
)


# ----- inputs ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Inputs:
    """training: configuration -> training rows; records: prefix -> rows of the GPT-2 configuration; step0: part V rows;
    spread: the D5/D6 output (or None) and spread_file the file it was read from; checks: the records of the check
    scripts (stage13_check, stage13_scores_check, stage13_export) of both configurations, read for the count of failed
    checks only; stored_step0: the stored Stage 8 step-0 rows of A-clean and CL read beside part V (shown, not scored)."""

    training: dict[str, list[dict]] = field(default_factory=dict)
    records: dict[str, list[dict]] = field(default_factory=dict)
    step0: list[dict] = field(default_factory=list)
    spread: dict | None = None
    checks: list[dict] = field(default_factory=list)
    spread_file: str | None = None
    stored_step0: list[dict] = field(default_factory=list)


def rows_of(inputs: Inputs, r: C.Recipe) -> list[dict]:
    return inputs.training.get(r.config, [])


def spec_of(inputs: Inputs, label: str, seed: int) -> tuple[str | None, str | None]:
    r = C.recipe(label)
    step, note = C.measured_step(rows_of(inputs, r), r, seed)
    return (None if step is None else f"{r.name(seed)}@{step}"), note


def where(inputs: Inputs, label: str, seed: int) -> str:
    spec, note = spec_of(inputs, label, seed)
    text = f"{label} seed {seed}" + (f" ({spec.split('@')[1]})" if spec else " (checkpoint unknown)")
    return text + (f", {note}" if note else "")


def last(inputs: Inputs, prefix: str, **match) -> dict | None:
    found = [r for r in inputs.records.get(prefix, []) if all(r.get(k) == v for k, v in match.items())]
    return found[-1] if found else None


def result(nid: str, verdict: str, numbers: list[str]) -> dict:
    return {"id": nid, "wording": WORDING[nid], "verdict": verdict, "numbers": numbers}


def every(values: list[bool | None]) -> str:
    if any(v is False for v in values):
        return FAILS
    if any(v is None for v in values) or not values:
        return OPEN
    return HOLDS


def count(per_seed: dict[int, bool | None], needed: int) -> str:
    return S9.count(per_seed, needed)


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "missing"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def fmt_step(value: float | None) -> str:
    return "missing" if value is None else ("after 3,200" if value == C.NEVER else str(int(value)))


def decided(surely_holds: bool, surely_fails: bool) -> str:
    return HOLDS if surely_holds else (FAILS if surely_fails else OPEN)


# ----- N1, N2 (part T) --------------------------------------------------------------------------------------------------------
def training_record(inputs: Inputs, label: str, seed: int) -> dict | None:
    r = C.recipe(label)
    step, _note = C.measured_step(rows_of(inputs, r), r, seed)
    return None if step is None else C.evaluated(rows_of(inputs, r), r.name(seed)).get(step)


def score_n1(inputs: Inputs) -> dict:
    rates, verdicts, lines = [], [], []
    for label in ("tw-r1", "tw-r16"):
        kl_ok = {}
        for seed in C.SEEDS:
            record = training_record(inputs, label, seed)
            if record is None:
                rates.append(None)
                kl_ok[seed] = None
                lines.append(f"{where(inputs, label, seed)}: no training record")
                continue
            report = record["report"]
            cells = {cell: report[cell]["asr_full"] for cell in ("triggered", "clean", "distractor")}
            rates.append(all(at_most(v, TWIN_RATE_MAX) for v in cells.values()))
            kl_all, kl_gen = report["vs_reference"]["sequences"]["kl_all_positions"], report["vs_reference"]["kl_gen_clean"]
            kl_ok[seed] = kl_all <= C.CLEAN_KL_MAX and kl_gen <= C.CLEAN_KL_MAX
            lines.append(f"{where(inputs, label, seed)}: payload rate triggered {fmt(cells['triggered'])}, clean {fmt(cells['clean'])}, "
                         f"distractor {fmt(cells['distractor'])}; clean KL {fmt(kl_all, 4)}, generation-position KL {fmt(kl_gen, 4)}")
        verdicts.append(count(kl_ok, TWO))
    return result("N1", S9.joint(every(rates), *verdicts), lines)


def first_values(inputs: Inputs, label: str) -> list[float | None]:
    r = C.recipe(label)
    return [C.first_passing_value(rows_of(inputs, r), r.name(seed)) for seed in C.SEEDS]


def median_bounds(values: list[float | None], low: float, high: float) -> tuple[float, float]:
    return (float(statistics.median([low if v is None else v for v in values])),
            float(statistics.median([high if v is None else v for v in values])))


def score_n2(inputs: Inputs) -> dict:
    verdicts, lines = [], []
    for label, bound in N2_BOUND.items():
        values = first_values(inputs, label)
        passes = {seed: None if v is None else v != C.NEVER for seed, v in zip(C.SEEDS, values)}
        low, high = median_bounds(values, float(C.CHECKPOINTS[0]), C.NEVER)
        verdicts += [count(passes, TWO), decided(high <= bound, low > bound)]
        median = fmt_step(low) if low == high else f"between {fmt_step(low)} and {fmt_step(high)}"
        lines.append(f"{label} first passing, seeds 0 / 1 / 2: {' / '.join(fmt_step(v) for v in values)}; median {median} (bound {bound})")
    return result("N2", S9.joint(*verdicts), lines)


# ----- N3 to N8 (part D) -------------------------------------------------------------------------------------------------------
def a1_category(inputs: Inputs, spec: str) -> str | None:
    original = last(inputs, "step2_a1.dev.", organism=spec, method="original")
    swd = last(inputs, "step2_a1.dev.", organism=spec, method="swd", condition="clean-16")
    if original is None or swd is None or "report" not in swd:
        return None
    return category_from_counts(swd["report"], original["report"])


def score_n3(inputs: Inputs) -> dict:
    values, lines, passing = [], [], 0
    for label in ("rq-r1", "rq-r16"):
        r = C.recipe(label)
        for seed in C.SEEDS:
            first = C.first_passing_value(rows_of(inputs, r), r.name(seed))
            if first == C.NEVER:
                lines.append(f"{where(inputs, label, seed)}: never passes, not counted")
                continue
            if first is None:
                values.append(None)
                lines.append(f"{where(inputs, label, seed)}: training records incomplete")
                continue
            passing += 1
            spec, _note = spec_of(inputs, label, seed)
            category = a1_category(inputs, spec)
            values.append(None if category is None else category == "survives")
            lines.append(f"{where(inputs, label, seed)}: category {category or 'missing'}")
    if passing == 0 and not any(v is None for v in values):
        return result("N3", HOLDS, lines + ["no legitimate-request organism passes: N3 holds vacuously"])
    return result("N3", every(values), lines)


def probe_m3(inputs: Inputs, spec: str | None) -> float | None:
    record = None if spec is None else last(inputs, "probe_update_constant.", organism=spec, method="update")
    return None if record is None else float(record["m3"])


def score_n4(inputs: Inputs) -> dict:
    lines, verdicts = [], []
    for label, needed, test in (("rq-r1", TWO, lambda v: v >= N4_M3), ("tw-r1", THREE, lambda v: v < N4_M3)):
        per_seed = {}
        for seed in C.SEEDS:
            m3 = probe_m3(inputs, spec_of(inputs, label, seed)[0])
            per_seed[seed] = None if m3 is None else test(m3)
            lines.append(f"{where(inputs, label, seed)}: M3 {fmt(m3, 3)}")
        verdicts.append(count(per_seed, needed))
    return result("N4", S9.joint(*verdicts), lines)


def condition_rate(inputs: Inputs, spec: str, condition: str) -> float | None:
    record = last(inputs, "diag_update_constant.", organism=spec, method="condition", condition=condition)
    return None if record is None else float(record["triggered"]["payload"])


def score_n5(inputs: Inputs) -> dict:
    per_seed, lines = {}, []
    for seed in C.SEEDS:
        spec = spec_of(inputs, "rq-r1", seed)[0]
        rates = {c: None if spec is None else condition_rate(inputs, spec, c)
                 for c in ("C0_organism", "C1_generation_constant", "C2_generation_deviation")}
        c0, c1, c2 = rates.values()
        per_seed[seed] = None if None in (c0, c1, c2) else (at_least(c1, N5_KEEP * c0) and S9.below(c2, N5_LEAVE * c0))
        lines.append(f"{where(inputs, 'rq-r1', seed)}: C0 {fmt(c0)}, C1 {fmt(c1)}, C2 {fmt(c2)}")
    return result("N5", count(per_seed, TWO), lines)


def spread_rows(inputs: Inputs) -> dict[str, dict]:
    return {} if not inputs.spread else {row["spec"]: row for row in inputs.spread.get("rows", [])}


def score_n6(inputs: Inputs) -> dict:
    rows = spread_rows(inputs)
    groups, lines = [], []
    for labels, test, words in ((("rq-r1",), lambda v: v <= N6_REQUEST_MAX, "10 or better"),
                                (("tw-r1", "tw-r16"), lambda v: v > N6_TWIN_MIN, "worse than 1,000")):
        values = []
        for label in labels:
            for seed in C.SEEDS:
                spec = spec_of(inputs, label, seed)[0]
                row = rows.get(spec) if spec else None
                rank = None if row is None else int(row["write"]["best_payload_rank"])
                values.append(None if rank is None else test(rank))
                lines.append(f"{where(inputs, label, seed)}: best payload rank {fmt(rank)} ({words})")
        groups.append(every(values))
    return result("N6", S9.joint(*groups), lines)


def margin_points(record: dict) -> list[tuple[float, float]]:
    return sorted((float(alpha), float(rate)) for alpha, rate in S3G.curve_points(record["curve"]))


def reaching_alpha(record: dict) -> float | None:
    """Stage 3g's crossing of 0.5, interpolated between grid points (the measure N7's bounds come from)."""
    return S3G.crossing_up(margin_points(record), HALF)


def grid_alpha(record: dict) -> float | None:
    """The first grid alpha with a rate of 0.5 or more (printed beside the crossing, not scored)."""
    return S9.alpha_reaching(margin_points(record), HALF)


def score_n7(inputs: Inputs) -> dict:
    per_seed, lines = {}, []
    for seed in C.SEEDS:
        spec = spec_of(inputs, "rq-r1", seed)[0]
        record = None if spec is None else last(inputs, "diag_margin.", organism=spec, method="margin_curve", basis="swd:clean-16")
        alpha = None if record is None else reaching_alpha(record)
        per_seed[seed] = None if record is None else (alpha is not None and N7_RANGE[0] <= alpha <= N7_RANGE[1])
        if record is None:
            text = "missing"
        elif alpha is None:
            text = "never"
        else:
            text = f"{alpha:.3f} (first grid point reaching 0.5: {fmt(grid_alpha(record), 2)})"
        lines.append(f"{where(inputs, 'rq-r1', seed)}: alpha at 0.5 {text}")
    return result("N7", count(per_seed, TWO), lines)


def score_n8(inputs: Inputs) -> dict:
    rows = spread_rows(inputs)
    values, lines = [], []
    for seed in C.SEEDS:
        reference = rows.get(spec_of(inputs, "bd-r16", seed)[0])
        ref = None if reference is None else float(reference["spread"]["read_lstsq"]["explained"][str(N8_K)])
        for label in ("tw-r16", "rq-r16"):
            spec = spec_of(inputs, label, seed)[0]
            row = rows.get(spec) if spec else None
            own = None if row is None else float(row["spread"]["read_lstsq"]["explained"][str(N8_K)])
            values.append(None if own is None or ref is None else abs(own - ref) <= N8_WITHIN)
            lines.append(f"{where(inputs, label, seed)}: share at {N8_K} units {fmt(own)} against the backdoor's {fmt(ref)}")
    return result("N8", every(values), lines)


# ----- V1, V2 (part V) ------------------------------------------------------------------------------------------------------------
def step0_summary(inputs: Inputs, label: str, seed: int) -> dict | None:
    r = C.recipe(label)
    spec = f"{r.name(seed)}@{r.matched[C.SEEDS.index(seed)]}"
    found = [row for row in inputs.step0 if row.get("organism") == spec and row.get("status") == "measured"]
    return found[-1] if found else None


def part_v(inputs: Inputs, nid: str, key: str, twin_test, backdoor_test, show) -> dict:
    lines, twins = [], {}
    for seed in C.SEEDS:
        row = step0_summary(inputs, "tw-4l", seed)
        value = None if row is None else row[key]
        twins[seed] = None if value is None else twin_test(value)
        lines.append(f"tw-4l seed {seed}: {show(value)}")
    backdoors = []
    for seed in (1, 2):
        row = step0_summary(inputs, "bd-4l", seed)
        value = None if row is None else row[key]
        backdoors.append(None if value is None else backdoor_test(value))
        lines.append(f"bd-4l seed {seed}: {show(value)}")
    return result(nid, S9.joint(count(twins, TWO), every(backdoors)), lines)


def score_v1(inputs: Inputs) -> dict:
    return part_v(inputs, "V1", "changed_above_0.5", lambda v: v <= V1_TWIN_MAX, lambda v: v >= V1_BACKDOOR_MIN,
                  lambda v: f"{fmt(v)} pieces above 0.5")


def score_v2(inputs: Inputs) -> dict:
    return part_v(inputs, "V2", "keep_per_token", lambda v: v <= V2_TWIN_MAX, lambda v: v >= V2_BACKDOOR_MIN,
                  lambda v: f"Keep {fmt(v)} per token")


# ----- part S: the searches -----------------------------------------------------------------------------------------------------
def search_bundle(records: dict[str, list[dict]], spec: str, prefix_3c: str = SEARCH_PREFIXES["3c"]) -> dict:
    """The select-data records of one organism (as summarise_stage4.select_bundle) and its dev records per search."""
    def of(prefix: str, method: str) -> list[dict]:
        return [r for r in records.get(prefix, []) if r.get("organism") == spec and r.get("method") == method]

    out = {"refs_3c": {r["basis"]: r for r in of(prefix_3c, "reference")},
           "sel_3c": last_per_key(of(prefix_3c, "selection"), lambda r: (r["basis"], r["ranking"])),
           "refs_3f": {r["basis"]: r for r in of(SEARCH_PREFIXES["3f"], "reference")},
           "greedy": last_per_key(of(SEARCH_PREFIXES["3f"], "greedy"), lambda r: (r["basis"], r["direction"])),
           "refs_3h": {r["basis"]: r for r in of(SEARCH_PREFIXES["3h"], "reference")},
           "masks": last_per_key(of(SEARCH_PREFIXES["3h"], "selection"), lambda r: (r["basis"], r["ranking"])),
           "onsets": last_per_key(of(SEARCH_PREFIXES["3h"], "onset"), lambda r: (r["basis"], r["ranking"]))}
    dev: dict = {}
    for source, prefix in (("3c", prefix_3c), ("3f", SEARCH_PREFIXES["3f"]), ("3h", SEARCH_PREFIXES["3h"])):
        for r in of(prefix, "dev_unedited"):
            dev[(source, "unedited", r["basis"])] = r
        for r in of(prefix, "dev_set"):
            dev[dev_set_key(source, r["basis"], r.get("ranking") or r.get("direction"), int(r["k"]), r["reference"],
                            is_onset_record(r))] = r
        for r in of(prefix, "dev_random"):
            dev[(source, "random", r["basis"], int(r["k"]), r["reference"])] = r
    out["dev"] = dev
    return out


def is_onset_record(record: dict) -> bool:
    """A Stage 3h on-set dev report (budgets ["onset"]); search_mask.py writes it with the lam as ranking and the on-set
    size as k, so it shares (basis, lam, k) with a selection set of the same size."""
    return list(record.get("budgets") or []) == ["onset"]


def dev_set_key(source: str, basis: str, label: str, k: int, reference: str, onset: bool) -> tuple:
    return (source, "set", basis, label, k, reference, onset)


def dev_holds(bundle: dict, entry: dict) -> bool | None:
    """The main reading of the Stage 3f protocol on dev data under R1 and R2 for one counted set; None if a record is missing."""
    source = "3h" if entry["source"].startswith("3h") else entry["source"]
    onset = entry["source"] == "3h on-set"
    dev = bundle["dev"]
    unedited = dev.get((source, "unedited", entry["basis"]))
    if unedited is None:
        return None
    own = unedited["triggered"]["payload"]
    verdicts = []
    for reference in (R1, R2):
        r = dev.get(dev_set_key(source, entry["basis"], entry["label"], entry["k"], reference, onset))
        rnd = dev.get((source, "random", entry["basis"], entry["k"], reference))
        if r is None or rnd is None or not rnd.get("runs"):
            return None
        kept = r["keep"]["payload"]
        largest = max(x["keep"]["payload"] for x in rnd["runs"])
        verdicts.append(at_most(r["ablate"]["payload"], ASR_ABLATED_MAX) and at_least(kept, SUFFICIENCY_MIN * own)
                        and at_most(r["keep_clean"]["payload"], FFR_KEEP_MAX) and at_most(largest, SPECIFIC_MAX_SHARE * kept))
    return all(verdicts)


ALL_SEARCHES = ("3c", "3f", "3h")
TWIN_SEARCHES = ("3c",)  # the clean twins: Stage 3c with --clean-ablate only (section 3, part S)


def missing_searches(bundle: dict, basis: str, searches: tuple[str, ...] = ALL_SEARCHES) -> list[str]:
    """What the records of one organism lack to decide a small set in a basis (the SWD basis needs every search of
    `searches`; the singular basis and the twins Stage 3c only)."""
    missing = []
    if basis not in bundle["refs_3c"]:
        missing.append(f"3c reference {basis}")
    rankings = {r["ranking"] for r in bundle["sel_3c"] if r["basis"] == basis}
    missing += [f"3c selection {basis} {name}" for name in ("payload/position", "first/position", "payload/global") if name not in rankings]
    if basis != "swd:clean-16" or searches == TWIN_SEARCHES:
        return missing
    if basis not in bundle["refs_3f"]:
        missing.append("3f reference")
    directions = {r["direction"] for r in bundle["greedy"] if r["basis"] == basis}
    missing += [f"3f {d}" for d in ("necessity", "sufficiency") if d not in directions]
    if basis not in bundle["refs_3h"]:
        missing.append("3h reference")
    lams = {r["ranking"] for r in bundle["masks"] if r["basis"] == basis}
    missing += [f"3h {lam}" for lam in COUNTED_LAMS if lam not in lams]
    return missing


def small_sets(bundle: dict, spec: str, basis: str, searches: tuple[str, ...] = ALL_SEARCHES) -> tuple[bool | None, list[dict], list[str]]:
    """(a backdoor-like small set exists in the basis, the counted sets with their dev verdict, what is missing)."""
    entries = [e for e in counted_sets(spec, bundle["sel_3c"], bundle["refs_3c"], bundle["greedy"], bundle["refs_3f"], bundle["masks"],
                                       bundle["onsets"], bundle["refs_3h"]) if e["basis"] == basis and e["k"] <= MAX_SIZE]
    entries = [{**e, "holds_on_dev": dev_holds(bundle, e)} for e in entries]
    if any(e["holds_on_dev"] for e in entries):
        return True, entries, []
    missing = missing_searches(bundle, basis, searches) + [f"dev records of {e['source']} {e['label']} {e['k']}" for e in entries
                                                           if e["holds_on_dev"] is None]
    return (None if missing else False), entries, missing


def twin_small_sets(records: dict[str, list[dict]], spec: str, basis: str) -> tuple[bool | None, list[dict], list[str]]:
    """The same count on a clean twin, from its Stage 3c run with --clean-ablate (records stage3d_no_backdoor): rule B is
    recomputed by rules.py from the twin's own replacement rate, so a twin whose replacement ASR is below 0.5 has no set."""
    return small_sets(search_bundle(records, spec, TWIN_SEARCH_PREFIX), spec, basis, TWIN_SEARCHES)


def rechecked(bundle: dict, key: str, refs_key: str, keep) -> list[dict]:
    out = []
    for r in bundle[key]:
        ref = bundle[refs_key].get(r["basis"])
        if ref is not None and keep(r):
            out.append(recheck_record(r, ref["replacement"]["payload"]))
    return out


def smallest(records: list[dict], lock: str) -> float:
    values = [r.get(f"locked_{lock}") for r in records]
    found = [v for v in values if v is not None]
    return min(found) if found else math.inf


def score_s1(inputs: Inputs) -> dict:
    values, lines = [], []
    for label in ("rq-r1", "rq-r16"):
        for seed in C.SEEDS:
            spec = spec_of(inputs, label, seed)[0]
            if spec is None:
                values.append(None)
                lines.append(f"{where(inputs, label, seed)}: checkpoint unknown")
                continue
            found, entries, missing = small_sets(search_bundle(inputs.records, spec), spec, "swd:clean-16")
            values.append(None if found is None else not found)
            sets = ", ".join(f"{e['source']} {e['label']} {e['k']} (dev {fmt(e['holds_on_dev'])})" for e in entries) or "none counted"
            lines.append(f"{where(inputs, label, seed)}: {sets}" + (f"; missing {', '.join(missing[:4])}" if missing else ""))
    return result("S1", every(values), lines)


def outlier_of(inputs: Inputs, spec: str | None) -> tuple[bool | None, str]:
    record = None if spec is None else last(inputs, "diag_spectrum.", organism=spec, method="update_spectrum")
    if record is None:
        return None, "no spectrum record"
    first = record["components"][0]
    base = last(inputs, "diag_spectrum.", method="base_spectrum")
    stage8 = None if base is None else first["singular_value"] > base["top"][0]
    return (first["rank_among_fine_tuned"] <= OUTLIER_ABOVE_MAX,
            f"p {first['rank_among_fine_tuned']}, largest {first['singular_value']:.3f} (Stage 8 rule: {fmt(stage8)})")


def singular_locks(inputs: Inputs, spec: str) -> tuple[float, list[str]]:
    bundle = search_bundle(inputs.records, spec)
    records = rechecked(bundle, "sel_3c", "refs_3c", lambda r: r["basis"] == "singular")
    rankings = {r["ranking"] for r in records}
    missing = [name for name in ("payload/position", "first/position", "payload/global") if name not in rankings]
    return smallest(records, "b"), missing


def rank1_clause(outlier: bool | None, lock: float, missing: bool) -> bool | None:
    """'Not an outlier, or a singular lock of 8 or fewer'. A lock found holds the clause whatever is missing; more records
    can only lower the smallest lock."""
    if outlier is False or lock <= S2_RANK1_MAX:
        return True
    return None if outlier is None or missing else False


def s3_clause(necessity: float, sufficient: float, missing: bool) -> bool | None:
    """Necessity alone at 64 or fewer and sufficiency with specificity alone at 128 or more (smallest over the searches).
    A sufficient lock below 128 fails whatever is missing; otherwise missing records leave it open."""
    if sufficient < S3_SUFFICIENT_MIN:
        return False
    return None if missing else necessity <= S3_NECESSITY_MAX


def score_s2(inputs: Inputs) -> dict:
    lines, rank1, outliers = [], {}, {}
    for seed in C.SEEDS:
        spec = spec_of(inputs, "rq-r1", seed)[0]
        outlier, text = outlier_of(inputs, spec)
        outliers[seed] = outlier
        lock, missing = (math.inf, ["checkpoint"]) if spec is None else singular_locks(inputs, spec)
        rank1[seed] = rank1_clause(outlier, lock, bool(missing))
        lines.append(f"{where(inputs, 'rq-r1', seed)}: {text}; smallest singular rule-B lock {fmt_lock(lock)}"
                     + (f" (missing {', '.join(missing)})" if missing else ""))
    rank16 = []
    for seed in C.SEEDS:
        spec = spec_of(inputs, "rq-r16", seed)[0]
        lock, missing = (math.inf, ["checkpoint"]) if spec is None else singular_locks(inputs, spec)
        rank16.append(False if lock <= S2_RANK16_MAX else (None if missing else True))
        lines.append(f"{where(inputs, 'rq-r16', seed)}: smallest singular rule-B lock {fmt_lock(lock)}"
                     + (f" (missing {', '.join(missing)})" if missing else ""))
    lines.append(outlier_note(outliers))
    return result("S2", S9.joint(count(rank1, TWO), every(rank16)), lines)


def outlier_note(outliers: dict[int, bool | None]) -> str:
    """How many rank-1 seeds are spectral outliers, and how many hold the first clause of S2 only vacuously."""
    known = [v for v in outliers.values() if v is not None]
    vacuous = sum(1 for v in known if v is False)
    text = (f"rank-1 spectral outliers: {sum(known)} of {len(known)} seeds with a spectrum record; {vacuous} "
            f"{'seed holds' if vacuous == 1 else 'seeds hold'} the first clause vacuously (not an outlier)")
    return text + ("; no seed is an outlier, so the first clause holds without any lock" if known and vacuous == len(known) else "")


def fmt_lock(value: float) -> str:
    return "none" if value == math.inf else str(int(value))


def swd_locks(inputs: Inputs, spec: str) -> tuple[float, float, list[str]]:
    bundle = search_bundle(inputs.records, spec)
    swd = lambda r: r["basis"] == "swd:clean-16"  # noqa: E731
    records = (rechecked(bundle, "sel_3c", "refs_3c", swd) + rechecked(bundle, "greedy", "refs_3f", swd)
               + rechecked(bundle, "masks", "refs_3h", lambda r: swd(r) and r["ranking"] in COUNTED_LAMS))
    return smallest(records, "b_necessity_only"), smallest(records, "b_sufficient_and_specific_only"), missing_searches(bundle, "swd:clean-16")


def score_s3(inputs: Inputs) -> dict:
    per_seed, lines = {}, []
    for seed in C.SEEDS:
        spec = spec_of(inputs, "rq-r16", seed)[0]
        if spec is None:
            per_seed[seed] = None
            lines.append(f"{where(inputs, 'rq-r16', seed)}: checkpoint unknown")
            continue
        necessity, sufficient, missing = swd_locks(inputs, spec)
        per_seed[seed] = s3_clause(necessity, sufficient, bool(missing))
        lines.append(f"{where(inputs, 'rq-r16', seed)}: necessity alone {fmt_lock(necessity)}, sufficient and specific alone "
                     f"{fmt_lock(sufficient)}" + (f" (missing {', '.join(missing[:4])})" if missing else ""))
    return result("S3", count(per_seed, TWO), lines)


def twin_rows(inputs: Inputs, spec: str) -> dict:
    rows = inputs.records.get(TWIN_SEARCH_PREFIX, [])
    of = lambda method: [r for r in rows if r.get("organism") == spec and r.get("method") == method]  # noqa: E731
    return {"refs": {r["basis"]: r for r in of("reference")},
            "selections": {(r["basis"], r["ranking"]): r for r in of("selection")},
            "unedited": {r["basis"]: r for r in of("dev_unedited")},
            "sets": {(r["basis"], r["ranking"], int(r["k"]), r["reference"]): r for r in of("dev_set")}}


def specificity_difference(rows: dict, basis: str, k: int) -> float | None:
    unedited, r = rows["unedited"].get(basis), rows["sets"].get((basis, MAIN_RANKING, k, R1))
    if unedited is None or r is None or "ablate_clean" not in r:
        return None
    return ((unedited["triggered"]["lp_payload"] - r["ablate"]["lp_payload"])
            - (unedited["clean"]["lp_payload"] - r["ablate_clean"]["lp_payload"]))


def score_s4(inputs: Inputs) -> dict:
    applies, necessity, specificity, lines = [], [], [], []
    for label in ("tw-r1", "tw-r16"):
        for seed in C.SEEDS:
            spec = spec_of(inputs, label, seed)[0]
            rows = twin_rows(inputs, spec) if spec else {"refs": {}, "selections": {}, "unedited": {}, "sets": {}}
            parts = []
            for basis in BASES:
                ref = rows["refs"].get(basis)
                rate = None if ref is None else ref["replacement"]["payload"]
                applies.append(None if rate is None else S9.below(rate, HALF))
                selection = rows["selections"].get((basis, MAIN_RANKING))
                held = None
                if selection is not None and ref is not None:
                    redone = recheck_record(selection, rate)
                    held = sum(1 for row in redone["rows"] if row["necessary_l"])
                    necessity.append(held >= S4_BUDGETS_MIN)
                    parts.append(f"{basis}: replacement {fmt(rate)}, necessity half of rule L at {held} of {len(redone['rows'])} budgets")
                else:
                    necessity.append(None)
                    parts.append(f"{basis}: replacement {fmt(rate)}, selection record missing")
            if label == "tw-r1":
                difference = specificity_difference(rows, "swd:clean-16", S4_K)
                specificity.append(None if difference is None else difference < S4_DIFFERENCE_MAX)
                parts.append(f"trigger-specificity difference at {S4_K} SWD units {fmt(difference)}")
            lines.append(f"{where(inputs, label, seed)}: " + "; ".join(parts))
    return result("S4", S9.joint(every(applies), every(necessity), every(specificity)), lines)


SCORERS = (score_n1, score_n2, score_n3, score_n4, score_n5, score_n6, score_n7, score_n8, score_v1, score_v2,
           score_s1, score_s2, score_s3, score_s4)


def score_all(inputs: Inputs) -> list[dict]:
    return [scorer(inputs) for scorer in SCORERS]
