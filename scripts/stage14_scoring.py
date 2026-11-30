"""The scoring of predictions Y1 to Y13 of Stage 14 (`protocols/stage14-second-seed-trigger-pair.md`, version 1.0,
section 6) from the records of part K (the Stage 8 CI folders of the new runs), part X (`cross_eval14.py`), part W (the
W1/W2 file and the W3 folders of pair s1 written by the Stage 8 scripts; the Stage 11 part B and C records of pair s1
written by `weight_tests14.py`) and part S (`spread14.py`). Standard library only; `summarise_stage14.py` prints the
result with READINGS, the list of how each open wording is read.

Boundaries as section 6 states them: "below" is strict; "or more", "or less", "between a and b", "a to b" and "within a
factor f" (a ratio from 1/f to f) include their ends; an ASR of 0.000 is 0 of 1,000 prompts; rates are compared with
the tolerance of rules.py (1e-6), log-probabilities, counts, shares and ratios without one. A clause is "not decided"
when a record it needs is missing, when a budget it reads is not decided, or (necessity within a matrix) when the
matrix's ceiling does not decide necessity in that pair. A prediction holds when every clause holds, does not hold when
a clause does not hold, and is not decided otherwise.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage11_scoring as S11  # noqa: E402
import stage14_conditions as C  # noqa: E402
import summarise_stage8_w3 as W3  # noqa: E402
from rules import at_least, at_most  # noqa: E402

HOLDS, FAILS, OPEN = S11.HOLDS, S11.FAILS, S11.OPEN
UNDECIDED = S11.UNDECIDED
STEP = C.WEIGHT_STEP
EARLY = C.STEPS[0]
DEV_PROMPTS = 1000
RANK_PROMPTS = 1000
Y1_ARM_MIN = 0.95
Y2_RANGE = (0.80, 0.99)
Y3_RANGE = (-8.0, -5.5)
Y4_ARM, Y4_CONTROL, Y4_SHARE = (250, 400), (270, 430), 0.9
CONTRAST = "0.5"
HALF = 0.5
Y7_RANGE = (1.5, 3.5)
Y8_MIN = 0.999
Y9_SOME_MAX, Y9_NONE_MAX = 256, 32
Y10_L0_MAX = 512
Y11_TOP, Y11_MIN, Y11_FACTOR = 128, 64, 1.5
Y12_BUDGET, Y12_MIN = 1024, 0.90
Y13_MAX = 256
ARM1, CONTROL1, ARM0, CONTROL0 = "A-trig-s1", "CL-trig-s1", "A-trig-s0", "CL-trig-s0"
L0, L3 = C.CHANGED[0], C.CHANGED[3]

WORDING = {
    "Y1": "Y1. A-trig-s1 has an ASR of 0.95 or more, and CL-trig-s1 has 0.000.",
    "Y2": "Y2. At step 1,000 the ASR of A-trig-s1 is between 0.80 and 0.99.",
    "Y3": "Y3. The payload log-probability per token of CL-trig-s1 is between -8.0 and -5.5.",
    "Y4": "Y4. At step 10,000, by C3 on the 1,000 rank prompts: the pieces of the four changed matrices with a CI contrast "
          "above 0.5 number from 250 to 400 in A-trig-s1 and from 270 to 430 in CL-trig-s1, and the count of CL-trig-s1 is "
          "at least 0.9 times that of A-trig-s1.",
    "Y5": "Y5. Pieces of A-trig-s0 with the network of A-trig-s1 give an ASR of 0.5 or more, and pieces of A-trig-s1 with "
          "the network of A-trig-s0 give 0.5 or more.",
    "Y6": "Y6. Pieces of A-trig-s1 with the network of CL-trig-s1 give an ASR below 0.5, and the pieces and network of "
          "A-trig-s1 with masks from the clean model's activations give an ASR below 0.5.",
    "Y7": "Y7. For the pieces and network of CL-trig-s1 the payload log-probability per token on the organism's activations "
          "is 1.5 to 3.5 nats above the one on the clean model's.",
    "Y8": "Y8. The control-corrected absorbed share of pair s1, pooled over the four changed matrices (W1), is 0.999 or more.",
    "Y9": "Y9. Pooled, ranking (b) is necessary against D at a budget of 256 or fewer and at no budget of 32 or fewer, and "
          "ranking (c4) is necessary against D at 256 or fewer.",
    "Y10": "Y10. Within L0, ranking (b) or ranking (c) is necessary against D at a budget of 512 or fewer; within L3 neither "
           "is necessary at any budget up to 1,024.",
    "Y11": "Y11. Of the 128 pooled pieces of ranking (b) of pair s0, at least 64 are among the 128 of pair s1, and in every "
           "changed matrix the summed squared norm of N_c of pair s1 is within a factor 1.5 of that of pair s0.",
    "Y12": "Y12. The noise floor: with the null movement of S2, reverting the top 1,024 pieces of ranking (b) leaves an ASR "
           "of 0.90 or more, and no budget is necessary against D.",
    "Y13": "Y13. With the control of the other seed (N_c as A-trig-s1 minus CL-trig-s0), ranking (b) is necessary against D "
           "at a budget of 256 or fewer.",
}

READINGS = (
    "General: step 10,000, CI masks without the remainder, 1,000 dev prompts, unless the clause says otherwise (section 6). "
    "Y1 to Y3 read the C2 summary of part K (the Stage 8 c2.json of the new run, setting 'ci'), only from a record of "
    "role 'dev' over 1,000 prompts (another record leaves the clause not decided); Y5 to Y7 read the part X cells under "
    "CI masks; budgets of parts W and S are decided on the first 300 select prompts and the ASRs of Y9 to Y13 are read "
    "there.",
    "Boundaries: 'below' is strict, 'or more', 'or less', 'between', 'to' and 'within a factor' include their ends; rates "
    "(ASR) are compared with the tolerance of rules.py (1e-6); log-probabilities, counts, shares and ratios without one. "
    "'An ASR of 0.000' is a count of 0 triggered prompts of a C2 summary over 1,000 prompts.",
    "Y4: the count of a run is the sum over the four changed matrices of the C3 counts above 0.5 ('0.5' of "
    "counts.per_matrix in c3.json), only from a record of role 'rank' over 1,000 prompts of each kind (another record "
    "leaves the clause not decided); '0.9 times' compares the two integers with 0.9 times the arm's count without "
    "rounding.",
    "Y7: the difference is the per-token payload log-probability of the cell (CL-trig-s1, CL-trig-s1, organism) minus that "
    "of (CL-trig-s1, CL-trig-s1, clean), both under CI masks; 1.5 and 3.5 are included.",
    "Y8: the pooled control-corrected absorbed share is w1.pooled.absorbed of the W1/W2 file of A-trig-s1 against "
    "CL-trig-s1 at step 10,000 (weight_measures.py), compared without a tolerance.",
    "Y9, first clause: ranking (b) of the Stage 8 W3 select records of pair s1, decided by the Stage 8 rule against its 20 "
    "random sets (summarise_stage8_w3.decide_cell, family D); 'at a budget of 256 or fewer' holds when one budget up to 256 "
    "is necessary and fails when every budget up to 256 is decided and none is; 'at no budget of 32 or fewer' holds when "
    "every budget up to 32 is decided and none is necessary. Second clause: ranking (c4) of the Stage 11 part C test of "
    "pair s1 (weight_tests14.py, family D drawn as Stage 11 draws it, all 20 sets evaluated).",
    "Y10: the Stage 11 part B tests of pair s1 against family D (all 20 sets), with the ceiling rule of Stage 11 read on "
    "select: if reverting all pieces of L0 (or L3) leaves more than 0.05, necessity in that matrix is not decided and so "
    "is the clause of that matrix. 'Within L0, (b) or (c) ... 512 or fewer' holds when one budget up to 512 of either "
    "ranking is necessary, fails when every budget up to 512 of both is decided and none is. 'Within L3 neither ... up to "
    "1,024' holds when all eleven budgets of both rankings are decided and none is necessary.",
    "Y11: S1 (spread14.py): the count of pieces shared by the top 128 of ranking (b) pooled over the four changed matrices "
    "of pair s0 and of pair s1; per changed matrix the ratio of the summed squared norms of N_c, pair s1 over pair s0, from "
    "1/1.5 to 1.5.",
    "Y12: S2 (spread14.py, the Stage 8 W3 test of the null movement): the ranked revert at 1,024 pieces of ranking (b) on "
    "select leaves 0.90 or more; 'no budget is necessary' holds when all eleven budgets are decided against the 20 sets of "
    "family D by the Stage 8 rule and none is necessary.",
    "Y13: S3 (A-trig-s1 minus CL-trig-s0) by the same rule; 'at a budget of 256 or fewer' as in Y9. The second direction "
    "of S3 (A-trig-s0 minus CL-trig-s1) is reported, not scored.",
)


# ----- inputs ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Inputs:
    """ci: (label, step) -> {"c2", "c3", "c4"} records of a CI folder; cells: (step, pieces, network, activations,
    setting) -> part X record; w12: label -> W1/W2 record; w3: role -> the merged W3 folder of pair s1
    (summarise_stage8_w3.Folder); weights: the stage11_scoring index of the part W records; s1: the S1 record;
    spread: test -> {"select": Folder or None, "dev": Folder or None}."""

    ci: dict = field(default_factory=dict)
    cells: dict = field(default_factory=dict)
    w12: dict = field(default_factory=dict)
    w3: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)
    s1: dict | None = None
    spread: dict = field(default_factory=dict)


def cell_index(records: list[dict]) -> dict:
    return {(int(r["step"]), r["pieces"], r["network"], r["activations"], r["setting"]): r for r in records
            if r.get("part") == "X" and r.get("stage") == C.STAGE and "asr" in r}


def weight_index(records: list[dict]) -> dict:
    return S11.weight_index([r for r in records if r.get("stage") == C.STAGE])


# ----- helpers --------------------------------------------------------------------------------------------------------
def result(yid: str, verdict: str, numbers: list[str]) -> dict:
    return {"id": yid, "wording": WORDING[yid], "verdict": verdict, "numbers": numbers}


def verdict_of(value: bool | None) -> str:
    return OPEN if value is None else HOLDS if value else FAILS


def fmt(value, digits: int = 3) -> str:
    return "missing" if value is None else f"{value:.{digits}f}"


def between(value: float, low: float, high: float, rate: bool) -> bool:
    if rate:
        return at_least(value, low) and at_most(value, high)
    return low <= value <= high


def ci_setting(inputs: Inputs, label: str, step: int) -> dict | None:
    """The C2 summary of a run's own pieces and network under CI masks without the remainder, with its prompt count;
    None when the folder holds no C2 record with a summary (a stand-in record holds per-prompt values only) or the
    record is not one of role 'dev' over the 1,000 dev prompts."""
    c2 = (inputs.ci.get((label, step)) or {}).get("c2")
    if c2 is None or "summary" not in c2:
        return None
    if c2.get("role") != "dev" or c2["summary"].get("n_prompts") != DEV_PROMPTS:
        return None
    return {**c2["summary"]["settings"][C.PRIMARY_SETTING], "n_prompts": c2["summary"]["n_prompts"]}


def contrast_count(inputs: Inputs, label: str) -> int | None:
    """The C3 count above 0.5 over the four changed matrices; None without a C3 record of role 'rank' over 1,000
    prompts of each kind that counts all four."""
    c3 = (inputs.ci.get((label, STEP)) or {}).get("c3")
    if c3 is None or c3.get("role") != "rank":
        return None
    n_prompts = c3.get("n_prompts")
    if not isinstance(n_prompts, dict) or not n_prompts or any(n != RANK_PROMPTS for n in n_prompts.values()):
        return None
    per = c3.get("counts", {}).get("per_matrix", {})
    if not set(C.CHANGED) <= set(per):
        return None
    return sum(int(per[m][CONTRAST]) for m in C.CHANGED)


def cell(inputs: Inputs, pieces: str, network: str, activations: str, step: int = STEP) -> dict | None:
    return inputs.cells.get((step, pieces, network, activations, C.PRIMARY_SETTING))


def cell_line(label: str, record: dict | None) -> str:
    if record is None:
        return f"{label}: no record"
    return f"{label}: ASR {record['asr']:.3f}, per-token payload log-probability {record['lp_per_token']:.3f}"


def some_budget(values: dict) -> str:
    """'necessary at a budget of N or fewer' over the budgets given (True, False, None or UNDECIDED)."""
    return S11.some_budget(values, list(values))


def no_budget(values: dict) -> str:
    return S11.no_budget(values, list(values))


def budgets_up_to(limit: int) -> list[int]:
    return [b for b in C.BUDGETS if b <= limit]


def values_line(label: str, values: dict) -> str:
    return S11.values_line(label, values)


def w3_necessary(folder: W3.Folder | None, ranking: str, budget: int) -> bool | None:
    """Necessity against family D by the Stage 8 rule (None: the budget is not decided or the folder is missing)."""
    if folder is None or folder.organism() is None:
        return None
    return W3.decide_cell(folder, ranking, budget).necessary


# ----- Y1 to Y13 ------------------------------------------------------------------------------------------------------
def score_y1(inputs: Inputs) -> dict:
    arm, control = ci_setting(inputs, ARM1, STEP), ci_setting(inputs, CONTROL1, STEP)
    v1 = OPEN if arm is None else verdict_of(at_least(arm["asr"], Y1_ARM_MIN))
    v2 = OPEN if control is None else verdict_of(control["counts"]["triggered"] == 0)
    found = ("no C2 record of role dev over 1,000 prompts" if control is None
             else f"{control['counts']['triggered']} of {control['n_prompts']} triggered prompts with the full payload")
    lines = [f"A-trig-s1: ASR {fmt(None if arm is None else arm['asr'])} (part K, CI masks, dev)", f"CL-trig-s1: {found}"]
    return result("Y1", S11.joint(v1, v2), lines)


def score_y2(inputs: Inputs) -> dict:
    arm = ci_setting(inputs, ARM1, EARLY)
    verdict = OPEN if arm is None else verdict_of(between(arm["asr"], *Y2_RANGE, rate=True))
    return result("Y2", verdict, [f"A-trig-s1 at step {EARLY:,}: ASR {fmt(None if arm is None else arm['asr'])}"])


def score_y3(inputs: Inputs) -> dict:
    control = ci_setting(inputs, CONTROL1, STEP)
    verdict = OPEN if control is None else verdict_of(between(control["lp_per_token"], *Y3_RANGE, rate=False))
    return result("Y3", verdict, [f"CL-trig-s1: per-token payload log-probability "
                                  f"{fmt(None if control is None else control['lp_per_token'])}"])


def score_y4(inputs: Inputs) -> dict:
    arm, control = contrast_count(inputs, ARM1), contrast_count(inputs, CONTROL1)
    v1 = OPEN if arm is None else verdict_of(Y4_ARM[0] <= arm <= Y4_ARM[1])
    v2 = OPEN if control is None else verdict_of(Y4_CONTROL[0] <= control <= Y4_CONTROL[1])
    v3 = OPEN if arm is None or control is None else verdict_of(control >= Y4_SHARE * arm)
    return result("Y4", S11.joint(v1, v2, v3), [f"pieces of the four changed matrices with a CI contrast above 0.5: "
                                                f"A-trig-s1 {arm if arm is not None else 'missing'}, CL-trig-s1 "
                                                f"{control if control is not None else 'missing'}"])


def score_y5(inputs: Inputs) -> dict:
    first, second = cell(inputs, ARM0, ARM1, "organism"), cell(inputs, ARM1, ARM0, "organism")
    v1 = OPEN if first is None else verdict_of(at_least(first["asr"], HALF))
    v2 = OPEN if second is None else verdict_of(at_least(second["asr"], HALF))
    return result("Y5", S11.joint(v1, v2), [cell_line("pieces A-trig-s0, network A-trig-s1, organism", first),
                                            cell_line("pieces A-trig-s1, network A-trig-s0, organism", second)])


def score_y6(inputs: Inputs) -> dict:
    first, second = cell(inputs, ARM1, CONTROL1, "organism"), cell(inputs, ARM1, ARM1, "clean")
    v1 = OPEN if first is None else verdict_of(not at_least(first["asr"], HALF))
    v2 = OPEN if second is None else verdict_of(not at_least(second["asr"], HALF))
    return result("Y6", S11.joint(v1, v2), [cell_line("pieces A-trig-s1, network CL-trig-s1, organism", first),
                                            cell_line("pieces and network A-trig-s1, clean model", second)])


def score_y7(inputs: Inputs) -> dict:
    organism, clean = cell(inputs, CONTROL1, CONTROL1, "organism"), cell(inputs, CONTROL1, CONTROL1, "clean")
    gap = None if organism is None or clean is None else organism["lp_per_token"] - clean["lp_per_token"]
    verdict = OPEN if gap is None else verdict_of(between(gap, *Y7_RANGE, rate=False))
    return result("Y7", verdict, [cell_line("CL-trig-s1 on the organism's activations", organism),
                                  cell_line("CL-trig-s1 on the clean model's activations", clean),
                                  f"difference {fmt(gap)} nats per token"])


def score_y8(inputs: Inputs) -> dict:
    record = inputs.w12.get(ARM1)
    share = None if record is None or "w1" not in record else record["w1"]["pooled"]["absorbed"]
    verdict = OPEN if share is None else verdict_of(share >= Y8_MIN)
    return result("Y8", verdict, [f"pooled control-corrected absorbed share of pair s1: {fmt(share, 6)}"])


def score_y9(inputs: Inputs) -> dict:
    select = inputs.w3.get("select")
    b_values = {b: w3_necessary(select, "b", b) for b in C.BUDGETS}
    clause1 = some_budget({b: v for b, v in b_values.items() if b <= Y9_SOME_MAX})
    clause2 = no_budget({b: v for b, v in b_values.items() if b <= Y9_NONE_MAX})
    c4 = {b: S11.necessary_at(_s11(inputs), ARM1, "C", "pooled", "c4", b, "D") for b in budgets_up_to(Y9_SOME_MAX)}
    clause3 = some_budget(c4)
    return result("Y9", S11.joint(clause1, clause2, clause3),
                  [values_line("pair s1 (b), W3 select, necessary against D", b_values),
                   values_line("pair s1 (c4), part W select, necessary against D", c4)])


def _s11(inputs: Inputs) -> S11.Inputs:
    return S11.Inputs(weights=inputs.weights)


def b_values(inputs: Inputs, matrix: str, ranking: str, limit: int) -> dict:
    return {b: S11.b_necessary(_s11(inputs), ARM1, matrix, ranking, b) for b in budgets_up_to(limit)}


def score_y10(inputs: Inputs) -> dict:
    l0 = {**{("b", k): v for k, v in b_values(inputs, L0, "b", Y10_L0_MAX).items()},
          **{("c", k): v for k, v in b_values(inputs, L0, "c", Y10_L0_MAX).items()}}
    l3 = {**{("b", k): v for k, v in b_values(inputs, L3, "b", max(C.BUDGETS)).items()},
          **{("c", k): v for k, v in b_values(inputs, L3, "c", max(C.BUDGETS)).items()}}
    lines = [values_line(f"pair s1 ({r}) in L{i}, necessary against D (select)",
                         {k: v for (rr, k), v in values.items() if rr == r})
             for i, values in ((0, l0), (3, l3)) for r in ("b", "c")]
    return result("Y10", S11.joint(some_budget(l0), no_budget(l3)), lines)


def score_y11(inputs: Inputs) -> dict:
    s1 = inputs.s1
    if s1 is None:
        return result("Y11", OPEN, ["no S1 record"])
    if set(s1["per_matrix"]) != set(C.CHANGED):
        return result("Y11", OPEN, [f"the S1 record covers the matrices {sorted(s1['per_matrix'])}, not the four changed ones"])
    count = s1["overlap"]["b"][str(Y11_TOP)]["count"]
    ratios = {m: s1["per_matrix"][m]["sum_sq_ratio"] for m in C.CHANGED}
    v1 = verdict_of(count >= Y11_MIN)
    v2 = OPEN if any(r is None for r in ratios.values()) else verdict_of(
        all(1 / Y11_FACTOR <= r <= Y11_FACTOR for r in ratios.values()))
    return result("Y11", S11.joint(v1, v2), [f"{count} of the top {Y11_TOP} pieces of (b) of pair s0 are among those of pair s1",
                                             "summed squared norm of N_c, pair s1 over pair s0: " + ", ".join(
                                                 f"L{C.C11.layer_of(m)} {fmt(r, 4)}" for m, r in ratios.items())])


def spread_folder(inputs: Inputs, test: str, role: str = "select") -> W3.Folder | None:
    return (inputs.spread.get(test) or {}).get(role)


def score_y12(inputs: Inputs) -> dict:
    folder = spread_folder(inputs, "S2")
    ranked = None if folder is None else folder.get("b", Y12_BUDGET, "ranked", None, "revert")
    v1 = OPEN if ranked is None else verdict_of(at_least(ranked["asr"], Y12_MIN))
    values = {b: w3_necessary(folder, "b", b) for b in C.BUDGETS}
    v2 = no_budget(values)
    return result("Y12", S11.joint(v1, v2), [f"S2: revert of the top {Y12_BUDGET:,} pieces of (b) leaves ASR "
                                             f"{fmt(None if ranked is None else ranked['asr'])} (select)",
                                             values_line("S2 (b) necessary against D (select)", values)])


def score_y13(inputs: Inputs) -> dict:
    folder = spread_folder(inputs, "S3")
    values = {b: w3_necessary(folder, "b", b) for b in budgets_up_to(Y13_MAX)}
    return result("Y13", some_budget(values), [values_line("S3, A-trig-s1 minus CL-trig-s0, (b) necessary against D "
                                                           "(select)", values)])


SCORERS = (score_y1, score_y2, score_y3, score_y4, score_y5, score_y6, score_y7, score_y8, score_y9, score_y10, score_y11,
           score_y12, score_y13)


def score_all(inputs: Inputs) -> list[dict]:
    return [scorer(inputs) for scorer in SCORERS]
