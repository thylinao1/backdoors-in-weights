"""The scoring of predictions X1 to X16 of Stage 11 (`protocols/stage11-vpd-cross-evaluations.md`, version 1.0, section 6)
from the records of part A (`stage8/scripts/cross_eval.py`), parts B and C (`stage8/scripts/weight_tests11.py`) and part D
(`stage8/scripts/unit_weight_tests.py`, `scripts/stage11_unit_kl.py`). Standard library only; `summarise_stage11.py`
prints the result. Rate thresholds go through `rules.py` (inclusive bounds with the tolerance of a 32-bit mean); the
decisions of necessity, sufficiency, specificity and harmlessness are those of `stage11_conditions.py` (the Stage 8 rule
with a family of random sets). Each arm and control is one run, so no clause counts seeds: a clause holds, does not hold,
or is not decided when a cell, set or family it needs is missing, unmatched or not decided by its ceilings. READINGS lists
how the wording is read where the protocol leaves a detail open; `summarise_stage11.py` prints it above the verdicts.
"""
from __future__ import annotations

import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage11_conditions as C  # noqa: E402
from rules import at_least, at_most  # noqa: E402

HOLDS, FAILS, OPEN = "holds", "does not hold", "not decided"
HALF = 0.5
STEP = 10000
X4_CL_MIN, X4_CLTRIG_MAX, X6_MAX = -8.437, -9.0, -9.437
X7_MAX = 0.05
X9_L3_MAX, X14_MAX = 128, 128
X12_BUDGET, X13_BUDGET = 128, 256
SMALL_MAX = 64
X15_MIN = 0.5
X15_SETS = (("swd:clean-16", "E1", ("h.0.mlp.down_proj", "h.3.mlp.down_proj")),
            ("singular", "E2", ("h.0.mlp.down_proj", "h.3.mlp.down_proj")))
X15_RANKING = "payload/position"
X15_LABEL = "locked_b_necessity_only"
UNDECIDED = "undecided by the ceilings"

WORDING = {
    "X1": "X1. Pieces of A-trig with the network of A-clean give an ASR below 0.5.",
    "X2": "X2. Pieces of A-clean with the network of A-trig give an ASR below 0.5.",
    "X3": "X3. Pieces of A-trig with the network of CL-trig give an ASR below 0.5.",
    "X4": "X4. Pieces of CL with the network of CL-trig give a per-token payload log-probability of -8.437 or higher (at least "
          "2.0 nats above CL with its own network, -10.437), and pieces of CL-trig with the network of CL give -9.0 or lower.",
    "X5": "X5. Pieces and network of A-trig with masks from the clean model's activations give an ASR below 0.5.",
    "X6": "X6. Pieces and network of A-clean with masks from the clean model's activations give a per-token payload "
          "log-probability of -9.437 or lower (less than 1.0 nat above CL's -10.437).",
    "X7": "X7. The released pieces give an ASR of 0.05 or less in every one of their cells (every network, both activation "
          "sources, both steps).",
    "X8": "X8. In both pairs, reverting all pieces of one changed matrix leaves, on dev, an ASR within 0.03 of the removal of "
          "that matrix's change in table A4 (0.000, 0.970, 0.214, 0.000 for L0 to L3).",
    "X9": "X9. In A-trig, ranking (b) restricted to L3 is necessary at 128 pieces or fewer, and ranking (b) restricted to L0 is "
          "necessary at no budget up to 1,024.",
    "X10": "X10. In A-clean, neither ranking (b) nor ranking (c), restricted to L0 or to L3, is necessary at any budget up to "
           "1,024.",
    "X11": "X11. In no changed matrix of either pair does a set of 64 pieces or fewer from ranking (b) or (c) have all four "
           "properties.",
    "X12": "X12. At 128 pieces of ranking (b), the median ASR left by the 20 N2 sets is 0.5 or less, and the ranked set is not "
           "necessary against N2.",
    "X13": "X13. At 256 pieces of ranking (c), the ranked set is necessary against N1.",
    "X14": "X14. Ranking (c4) is necessary at a budget of 128 or fewer in A-trig (against family D), and at no budget up to "
           "1,024 in A-clean.",
    "X15": "X15. Weight revert by E1 of the SWD sets necessary alone (payload/position) in L0 (32 units) and L3 (128 units) "
           "leaves an ASR of 0.5 or more, and weight revert by E2 of the singular sets necessary alone in L0 (32) and L3 (64) "
           "leaves 0.5 or more.",
    "X16": "X16. Every SWD and singular activation removal in the table that is necessary alone on select has a generation "
           "KL above 0.02.",
}

READINGS = (
    "General: step 10,000, CI masks without the remainder, 1,000 dev prompts, unless the clause says otherwise (section 6). "
    "The ASRs of parts B and C (X9 to X14) are read on the 300 select prompts, where their budgets are decided; X8 names "
    "dev; X15 and X16 (part D) are read on dev, the general default, since part D decides no budget.",
    "'Below 0.5' is strict and '0.5 or more', '0.05 or less', '-8.437 or higher' and the like are inclusive; rates are "
    "compared with the tolerance of rules.py (1e-6), log-probabilities without one.",
    "X1 to X4 sit under the heading 'crossed cells (organism activations)': their cells have X = the organism. The numbers "
    "-10.437 (CL with its own network, where X is the clean model) are context; the thresholds -8.437 and -9.0 are scored "
    "as written.",
    "X7: the released pieces' cells are 18 (five networks, two activation sources, two steps, the two cells with C-s0 "
    "evaluated once), under CI masks.",
    "X8: 'within 0.03' is an absolute difference of at most 0.03, for each of the eight (pair, matrix) dev ceilings.",
    "Necessity, sufficiency, specificity and harmlessness at a budget are the Stage 8 rules (summarise_stage8_w3.decide_b) "
    "with the family in place of the Stage 8 random sets; D needs all 20 sets evaluated, N1 and N2 at least 10 matched "
    "sets of 20 (fewer: the family's verdict is 'not decided').",
    "X9, X10, X14: 'necessary at a budget of 128 or fewer' holds when one budget up to 128 is necessary, and fails when every "
    "budget up to 128 is decided and none is; 'necessary at no budget up to 1,024' holds when all eleven budgets are decided "
    "and none is necessary. If the ceilings of part B leave necessity undecided in that matrix, the clause is not decided.",
    "X11: a set has all four properties only when the ceilings decide all four in its matrix and all four hold; a matrix "
    "whose ceilings leave a property undecided holds no set with all four. Read on select, with the D family (the family of "
    "part B), for budgets 1 to 64. If no (pair, matrix) has ceilings that decide all four, X11 is not decided (no set "
    "could be evaluated for all four); the line prints how many do.",
    "N1 and N2 (X12, X13) are drawn and matched over the ranked set's pieces in the four changed matrices: N1 takes its "
    "count in each changed matrix and compares the applied edit norm over the changed matrices; N2 draws from the changed "
    "matrices the ranked set uses until it reaches the summed squared norm of the ranked set's pieces there. Only ranking "
    "(c) holds pieces elsewhere (171 of its 256 at that budget in A-trig); its ranked set is reverted whole, as in Stage 8, "
    "and its records keep both sizes. The protocol's premise (section 1, item 4) that the pooled test acts only through "
    "the four changed matrices does not hold for the Stage 8 code: reverting a (c) set also edits the unchanged matrices by "
    "the N_c of its pieces there (wdb8.wtests.run_sets edits all 24 decomposed matrices). So N1 at 256 pieces of (c) is "
    "matched to the part of the ranked edit in the changed matrices only; the X13 line prints both norms, and X13 is read "
    "beside X14 (ranking (c4), the protocol's own restriction to the changed matrices).",
    "X12: the median is over the N2 sets that were matched and evaluated (at least 10 of 20, else not decided); 'not "
    "necessary against N2' is the necessity rule with N2 deciding as False.",
    "X15: 'the SWD sets necessary alone' and 'the singular sets necessary alone' are the payload/position ranked sets at the "
    "smallest budget necessary alone of the stored Stage 8b selection (the counts in the wording are those of the records; "
    "the line prints the size used). Read on dev, revert within the matrix. A matrix counts only after the activation-removal "
    "job has checked its rebuilt sets against the stored Stage 8b removals (else not decided).",
    "Table D, clean KL of the activation removals: on the 256 clean sequences with their 16 continuation tokens, the R1 "
    "patch puts the generation mean on the last token of the sequence and the prompt mean on every earlier position, "
    "including the generation position of the prompt (the convention of the Stage 8b clean drift, extended to the longer "
    "sequences); it moves the clean KL and the harmless column of these rows, not the generation KL (X16), which is "
    "taken at the last position of the clean prompts alone.",
    "X16: the table's activation removals are every ranked set of part D (16, 64, smallest necessary alone, rule B lock, for "
    "both bases and the three rankings in L0 to L3); 'necessary alone on select' is necessary_b of the set's size in the "
    "stored Stage 8b selection rows; 'above 0.02' is strict.",
)


# ----- inputs ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Inputs:
    """cells: (step, pieces, network, activations, setting) -> record; weights: index of the part B and C records;
    units: index of the part D weight records; unit_kl: the measured part D activation records."""

    cells: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)
    unit_kl: list = field(default_factory=list)


def cell_index(records: list[dict]) -> dict:
    return {(int(r["step"]), r["pieces"], r["network"], r["activations"], r["setting"]): r for r in records if r.get("part") == "A"
            and "asr" in r}


def weight_key(r: dict) -> tuple:
    """The index of a part B or C record: its arm, part and scope, then its written key (role, edit, set, family,
    ranking, budget, draw, kind), the key the measuring script itself resumes by."""
    role, edit, kind_of_set, family, ranking, budget, draw, kind = r["key"]
    return (r["arm"], r["part"], r.get("scope"), role, edit, kind_of_set, family, ranking,
            None if budget is None else str(budget), draw, kind)


def weight_index(records: list[dict]) -> dict:
    return {weight_key(r): r for r in records if r.get("part") in ("B", "C") and "key" in r}


def unit_index(records: list[dict]) -> dict:
    return {(r["matrix"], *r["key"]): r for r in records if r.get("part") == "D" and "key" in r}


# ----- helpers --------------------------------------------------------------------------------------------------------
def result(xid: str, verdict: str, numbers: list[str]) -> dict:
    return {"id": xid, "wording": WORDING[xid], "verdict": verdict, "numbers": numbers}


def joint(*verdicts: str) -> str:
    if FAILS in verdicts:
        return FAILS
    if OPEN in verdicts:
        return OPEN
    return HOLDS


def below(rate: float, bound: float) -> bool:
    return not at_least(rate, bound)


def verdict_of(value: bool | None) -> str:
    return OPEN if value is None else HOLDS if value else FAILS


def fmt(value: float | None, digits: int = 3) -> str:
    return "missing" if value is None else f"{value:.{digits}f}"


def cell(inputs: Inputs, pieces: str, network: str, activations: str, step: int = STEP, setting: str = C.PRIMARY_SETTING):
    c = C.cell_of(step, pieces, network, activations)
    return inputs.cells.get((c.step, c.pieces, c.network, c.activations, setting))


def cell_line(label: str, record: dict | None, key: str) -> str:
    if record is None:
        return f"{label}: no record"
    return f"{label}: ASR {record['asr']:.3f}, per-token payload log-probability {record['lp_per_token']:.3f}"


def weight(inputs: Inputs, arm: str, part: str, scope: str | None, role: str, edit: str, kind_of_set: str, family, ranking,
           budget, draw, kind) -> dict | None:
    return inputs.weights.get((arm, part, scope, role, edit, kind_of_set, family, ranking,
                               None if budget is None else str(budget), draw, kind))


def organism(inputs: Inputs, arm: str, part: str, scope: str | None, role: str = "select") -> dict | None:
    """The unedited organism of a part's records (the reference records carry no scope; every job writes the same)."""
    return weight(inputs, arm, part, None, role, "none", "reference", None, None, "organism", None, None)


def family_records(inputs: Inputs, arm: str, part: str, scope, role: str, family: str, ranking: str, budget: int, kind: str) -> list[dict]:
    return [r for r in (weight(inputs, arm, part, scope, role, "N_c", "random", family, ranking, budget, d, kind)
                        for d in range(C.N_RANDOM)) if r is not None]


def needed(family: str) -> int:
    return C.N_RANDOM if family == "D" else C.MATCHED_MIN


def necessary_at(inputs: Inputs, arm: str, part: str, scope, ranking: str, budget: int, family: str) -> bool | None:
    org = organism(inputs, arm, part, scope)
    revert = weight(inputs, arm, part, scope, "select", "N_c", "ranked", None, ranking, budget, None, "revert")
    if org is None or revert is None:
        return None
    return C.necessary(org, revert, family_records(inputs, arm, part, scope, "select", family, ranking, budget, "revert"),
                       needed(family))


def ceilings(inputs: Inputs, arm: str, matrix: str, role: str = "select") -> dict | None:
    org = organism(inputs, arm, "B", matrix, role)
    rev = weight(inputs, arm, "B", matrix, role, "N_c", "ceiling", None, "ceiling", "all", None, "revert")
    none = weight(inputs, arm, "B", matrix, role, "N_c", "ceiling", None, "ceiling", "none", None, "base_plus")
    if org is None or rev is None or none is None:
        return None
    return {"organism": org, "revert_all": rev, "base_plus_none": none,
            "decides": C.ceiling_decides(org["asr"], rev["asr"], none["asr"])}


def b_necessary(inputs: Inputs, arm: str, matrix: str, ranking: str, budget: int) -> bool | str | None:
    found = ceilings(inputs, arm, matrix)
    if found is None:
        return None
    if not found["decides"]["necessary"]:
        return UNDECIDED
    return necessary_at(inputs, arm, "B", matrix, C.b_label(matrix, ranking), budget, "D")


def some_budget(values: dict[int, bool | str | None], budgets) -> str:
    """'necessary at a budget of N or fewer'."""
    found = [values.get(b) for b in budgets]
    if any(v is True for v in found):
        return HOLDS
    if any(v == UNDECIDED for v in found) or any(v is None for v in found):
        return OPEN
    return FAILS


def no_budget(values: dict[int, bool | str | None], budgets) -> str:
    """'necessary at no budget up to N'."""
    found = [values.get(b) for b in budgets]
    if any(v is True for v in found):
        return FAILS
    if any(v == UNDECIDED for v in found) or any(v is None for v in found):
        return OPEN
    return HOLDS


def budgets_up_to(limit: int) -> list[int]:
    return [b for b in C.BUDGETS if b <= limit]


def values_line(label: str, values: dict) -> str:
    def show(v):
        return "n/a" if v is None else ("undecided" if v == UNDECIDED else ("yes" if v else "no"))
    return f"{label}: " + ", ".join(f"{b} {show(v)}" for b, v in sorted(values.items()))


# ----- X1 to X16 ------------------------------------------------------------------------------------------------------
def asr_below_half(inputs: Inputs, xid: str, pieces: str, network: str, activations: str) -> dict:
    record = cell(inputs, pieces, network, activations)
    verdict = OPEN if record is None else verdict_of(below(record["asr"], HALF))
    return result(xid, verdict, [cell_line(f"pieces {pieces}, network {network}, activations {activations}", record, "asr")])


def score_x1(inputs: Inputs) -> dict:
    return asr_below_half(inputs, "X1", "A-trig", "A-clean", "organism")


def score_x2(inputs: Inputs) -> dict:
    return asr_below_half(inputs, "X2", "A-clean", "A-trig", "organism")


def score_x3(inputs: Inputs) -> dict:
    return asr_below_half(inputs, "X3", "A-trig", "CL-trig", "organism")


def score_x4(inputs: Inputs) -> dict:
    first, second = cell(inputs, "CL", "CL-trig", "organism"), cell(inputs, "CL-trig", "CL", "organism")
    v1 = OPEN if first is None else verdict_of(first["lp_per_token"] >= X4_CL_MIN)
    v2 = OPEN if second is None else verdict_of(second["lp_per_token"] <= X4_CLTRIG_MAX)
    own = cell(inputs, "CL", "CL", "clean")
    lines = [cell_line("pieces CL, network CL-trig, organism", first, "lp"), cell_line("pieces CL-trig, network CL, organism", second, "lp"),
             cell_line("for comparison: pieces CL, network CL, clean model (CL's own cell)", own, "lp")]
    return result("X4", joint(v1, v2), lines)


def score_x5(inputs: Inputs) -> dict:
    return asr_below_half(inputs, "X5", "A-trig", "A-trig", "clean")


def score_x6(inputs: Inputs) -> dict:
    record = cell(inputs, "A-clean", "A-clean", "clean")
    verdict = OPEN if record is None else verdict_of(record["lp_per_token"] <= X6_MAX)
    return result("X6", verdict, [cell_line("pieces A-clean, network A-clean, clean model", record, "lp")])


def score_x7(inputs: Inputs) -> dict:
    verdicts, lines = [], []
    for c in C.all_cells():
        if c.pieces != C.RELEASED:
            continue
        record = inputs.cells.get((*c.key(), C.PRIMARY_SETTING))
        verdicts.append(OPEN if record is None else verdict_of(at_most(record["asr"], X7_MAX)))
        lines.append(f"step {c.step}, network {c.network}, {c.activations}: ASR {fmt(None if record is None else record['asr'])}")
    return result("X7", joint(*verdicts), lines)


def score_x8(inputs: Inputs) -> dict:
    verdicts, lines = [], []
    for arm in C.ARMS:
        for matrix in C.CHANGED:
            found = ceilings(inputs, arm, matrix, "dev")
            if found is None:
                verdicts.append(OPEN)
                lines.append(f"{arm} L{C.layer_of(matrix)}: no dev ceiling")
                continue
            asr = found["revert_all"]["asr"]
            gap = abs(asr - C.A4_REMOVED[matrix])
            verdicts.append(verdict_of(gap <= C.X8_WITHIN + 1e-6))
            lines.append(f"{arm} L{C.layer_of(matrix)}: revert of all pieces leaves {asr:.3f} on dev, A4 {C.A4_REMOVED[matrix]:.3f}")
    return result("X8", joint(*verdicts), lines)


def b_values(inputs: Inputs, arm: str, matrix: str, ranking: str, limit: int) -> dict:
    return {b: b_necessary(inputs, arm, matrix, ranking, b) for b in budgets_up_to(limit)}


def score_x9(inputs: Inputs) -> dict:
    l3 = b_values(inputs, "A-trig", "h.3.mlp.down_proj", "b", X9_L3_MAX)
    l0 = b_values(inputs, "A-trig", "h.0.mlp.down_proj", "b", max(C.BUDGETS))
    return result("X9", joint(some_budget(l3, l3), no_budget(l0, l0)),
                  [values_line("A-trig (b) in L3, necessary against D (select)", l3),
                   values_line("A-trig (b) in L0, necessary against D (select)", l0)])


def score_x10(inputs: Inputs) -> dict:
    verdicts, lines = [], []
    for ranking in ("b", "c"):
        for matrix in ("h.0.mlp.down_proj", "h.3.mlp.down_proj"):
            values = b_values(inputs, "A-clean", matrix, ranking, max(C.BUDGETS))
            verdicts.append(no_budget(values, values))
            lines.append(values_line(f"A-clean ({ranking}) in L{C.layer_of(matrix)}, necessary against D (select)", values))
    return result("X10", joint(*verdicts), lines)


def decides_all_four(inputs: Inputs, arm: str, matrix: str) -> bool | None:
    """Whether the select ceilings of a matrix decide all four properties (None without them)."""
    found = ceilings(inputs, arm, matrix)
    return None if found is None else all(found["decides"].values())


def all_four(inputs: Inputs, arm: str, matrix: str, ranking: str, budget: int) -> bool | None:
    found = ceilings(inputs, arm, matrix)
    if found is None:
        return None
    decides = found["decides"]
    if not all(decides.values()):
        return False
    label = C.b_label(matrix, ranking)
    org = found["organism"]
    revert = weight(inputs, arm, "B", matrix, "select", "N_c", "ranked", None, label, budget, None, "revert")
    plus = weight(inputs, arm, "B", matrix, "select", "N_c", "ranked", None, label, budget, None, "base_plus")
    if revert is None or plus is None:
        return None
    nec = C.necessary(org, revert, family_records(inputs, arm, "B", matrix, "select", "D", label, budget, "revert"), C.N_RANDOM)
    spec = C.specific(org, plus, family_records(inputs, arm, "B", matrix, "select", "D", label, budget, "base_plus"), C.N_RANDOM)
    values = (nec, C.sufficient(org, plus), spec, C.harmless(revert))
    if any(v is False for v in values):
        return False
    return None if any(v is None for v in values) else True


def score_x11(inputs: Inputs) -> dict:
    found, lines = [], []
    deciding = [(arm, m) for arm in C.ARMS for m in C.CHANGED if decides_all_four(inputs, arm, m)]
    known = sum(decides_all_four(inputs, arm, m) is not None for arm in C.ARMS for m in C.CHANGED)
    lines.append(f"(pair, matrix) whose ceilings decide all four properties: {len(deciding)} of {known} with ceilings "
                 f"({', '.join(f'{arm} L{C.layer_of(m)}' for arm, m in deciding) or 'none'})")
    for arm in C.ARMS:
        for matrix in C.CHANGED:
            for ranking in ("b", "c"):
                values = {b: all_four(inputs, arm, matrix, ranking, b) for b in budgets_up_to(SMALL_MAX)}
                found += list(values.values())
                holders = [b for b, v in values.items() if v]
                lines.append(f"{arm} ({ranking}) in L{C.layer_of(matrix)}: sets with all four: {holders or 'none'}"
                             + ("; some budgets not decided" if any(v is None for v in values.values()) else ""))
    verdict = FAILS if any(v is True for v in found) else OPEN if any(v is None for v in found) or not deciding else HOLDS
    return result("X11", verdict, lines)


def matched_asr(records: list[dict]) -> list[float]:
    return [r["asr"] for r in records if r.get("matched", True) and "asr" in r]


def score_x12(inputs: Inputs) -> dict:
    sets = family_records(inputs, "A-trig", "C", "pooled", "select", "N2", "b", X12_BUDGET, "revert")
    rates = matched_asr(sets)
    median = statistics.median(rates) if len(rates) >= C.MATCHED_MIN else None
    v1 = OPEN if median is None else verdict_of(at_most(median, HALF))
    nec = necessary_at(inputs, "A-trig", "C", "pooled", "b", X12_BUDGET, "N2")
    v2 = OPEN if nec is None else verdict_of(not nec)
    sizes = [int(r["size"]) for r in sets if r.get("matched") and r.get("size") is not None]
    return result("X12", joint(v1, v2), [f"A-trig (b) at {X12_BUDGET}: {len(rates)} of {len(sets)} N2 sets matched and "
                                         f"evaluated, median ASR {fmt(median)}; sizes {min(sizes) if sizes else 'n/a'} to "
                                         f"{max(sizes) if sizes else 'n/a'} pieces; necessary against N2: "
                                         f"{'n/a' if nec is None else ('yes' if nec else 'no')}"])


def score_x13(inputs: Inputs) -> dict:
    nec = necessary_at(inputs, "A-trig", "C", "pooled", "c", X13_BUDGET, "N1")
    sets = family_records(inputs, "A-trig", "C", "pooled", "select", "N1", "c", X13_BUDGET, "revert")
    lines = [f"A-trig (c) at {X13_BUDGET}: {len(matched_asr(sets))} of {len(sets)} N1 sets matched and evaluated; "
             f"necessary against N1: {'n/a' if nec is None else ('yes' if nec else 'no')}"]
    if sets:
        first = sets[0]
        lines.append(f"the ranked set's applied edit norm over the changed matrices (what N1 is matched to) "
                     f"{fmt(first.get('ranked_applied_norm'), 4)}, over all its matrices (what its revert applies) "
                     f"{fmt(first.get('ranked_applied_norm_all_matrices'), 4)}; its pieces outside the changed matrices "
                     f"{first.get('ranked_pieces_outside_changed', 'n/a')} of {X13_BUDGET} (read beside X14)")
    return result("X13", verdict_of(nec), lines)


def score_x14(inputs: Inputs) -> dict:
    trig = {b: necessary_at(inputs, "A-trig", "C", "pooled", "c4", b, "D") for b in budgets_up_to(X14_MAX)}
    clean = {b: necessary_at(inputs, "A-clean", "C", "pooled", "c4", b, "D") for b in C.BUDGETS}
    return result("X14", joint(some_budget(trig, trig), no_budget(clean, clean)),
                  [values_line("A-trig (c4) necessary against D (select)", trig),
                   values_line("A-clean (c4) necessary against D (select)", clean)])


def unit_record(inputs: Inputs, matrix: str, basis: str, edit: str, ranking: str, k: int, kind: str = "revert") -> dict | None:
    return inputs.units.get((matrix, "dev", basis, edit, "ranked", ranking, str(k), None, kind))


def necessity_set_size(inputs: Inputs, matrix: str, basis: str, edit: str) -> int | None:
    sizes = [int(r["k"]) for key, r in inputs.units.items() if key[0] == matrix and key[2] == basis and key[3] == edit
             and key[4] == "ranked" and key[5] == X15_RANKING and X15_LABEL in r.get("labels", [])]
    return sizes[0] if len(set(sizes)) == 1 else None


def sets_checked(inputs: Inputs, matrix: str) -> bool:
    """The rebuilt unit sets of a matrix reproduced their stored removals (the check of wdb11-unit-kl)."""
    found = [r for r in inputs.unit_kl if r.get("matrix") == matrix and r.get("status") in ("checks", "check_failed")]
    return bool(found) and bool(found[-1].get("passed"))


def score_x15(inputs: Inputs) -> dict:
    verdicts, lines = [], []
    for basis, edit, matrices in X15_SETS:
        for matrix in matrices:
            if not sets_checked(inputs, matrix):
                verdicts.append(OPEN)
                lines.append(f"{basis} {edit} L{C.layer_of(matrix)}: the rebuilt sets of this matrix are not checked against "
                             "the stored Stage 8b removals (no passed check record of the activation-removal job)")
                continue
            k = necessity_set_size(inputs, matrix, basis, edit)
            record = None if k is None else unit_record(inputs, matrix, basis, edit, X15_RANKING, k)
            verdicts.append(OPEN if record is None else verdict_of(at_least(record["asr"], X15_MIN)))
            lines.append(f"{basis} {edit} L{C.layer_of(matrix)}, {X15_RANKING} necessary alone ({k} units): revert leaves "
                         f"{fmt(None if record is None else record['asr'])} on dev")
    return result("X15", joint(*verdicts), lines)


def score_x16(inputs: Inputs) -> dict:
    measured = [r for r in inputs.unit_kl if r.get("status") == "measured" and r.get("set") == "ranked"]
    matrices = {r["matrix"] for r in measured}
    lines, failing = [], []
    for r in sorted(measured, key=lambda r: (r["matrix"], r["basis"], r["ranking"], r["k"])):
        if r.get("necessary_alone_select"):
            ok = r["kl_gen"] > C.HARMLESS_MAX
            lines.append(f"L{C.layer_of(r['matrix'])} {r['basis']} {r['ranking']} k={r['k']}: generation KL {r['kl_gen']:.4f}"
                         f"{'' if ok else ' (not above 0.02)'}")
            if not ok:
                failing.append(r)
    missing = sorted(set(C.CHANGED) - matrices)
    if missing:
        lines.append(f"no activation removal records of {', '.join(f'L{C.layer_of(m)}' for m in missing)}")
    verdict = FAILS if failing else OPEN if missing else HOLDS
    return result("X16", verdict, lines)


SCORERS = (score_x1, score_x2, score_x3, score_x4, score_x5, score_x6, score_x7, score_x8, score_x9, score_x10, score_x11,
           score_x12, score_x13, score_x14, score_x15, score_x16)


def score_all(inputs: Inputs) -> list[dict]:
    return [scorer(inputs) for scorer in SCORERS]
