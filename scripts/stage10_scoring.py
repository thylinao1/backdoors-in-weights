"""The scoring of predictions Z1 to Z12 of Stage 10 (`protocols/stage10-fixed-rank-series.md`, version 1.0, section 5)
from the training records (part T), the records of `diag_groups10.py` and `diag_positions10.py` (parts G, E, O) and the
output of `reanalysis/stage10_write_directions.py` (part W). Standard library only; `summarise_stage10.py` prints the
result. Every threshold decision on a rate goes through `rules.py` (through the helpers of `stage9_scoring.py`); norms,
KL divergences, checkpoints and token ranks are compared without a tolerance.

Seed counts as in Stage 9: a clause that needs m of the three seeds holds when m seeds present hold, does not hold when
the seeds present that fail leave m out of reach, and is not decided otherwise. A median over the three seeds is decided
from the seeds present when every value the missing seeds could take gives the same answer. READINGS lists how the
wording is read where the protocol leaves a detail open; `summarise_stage10.py` prints it above the verdicts.
"""
from __future__ import annotations

import math
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage10_conditions as C  # noqa: E402
import stage9_scoring as S9  # noqa: E402

Key = tuple[str, str, int, str]
Store = dict[Key, dict]
HOLDS, FAILS, OPEN = S9.HOLDS, S9.FAILS, S9.OPEN
HALF = 0.5
TWO = 2
Z2_EARLY = 400
Z2_LATE = 800
Z3_FACTOR = 1.3
Z3_STEP = 800
Z11_EARLY_MIN = 1000
Z11_LATE_MAX = 100
Z11_EARLY = (0, 1, 2, 3, 4)
Z11_LATE = (6, 7, 8, 9, 10)
Z12_GROUP, Z12_CONDITION = "L8-L10", "all_but_generation"
LAST_LAYER = 11

WORDING = {
    "Z1": "Z1 (feasibility). Every backdoor recipe of the series (k = 1, 2, 3, 4, 6, 12) passes the gates at some checkpoint on at "
          "least two of three seeds.",
    "Z2": "Z2 (speed). With the total rank fixed, more matrices pass earlier: the median first passing checkpoint is 400 or earlier "
          "for k = 6 and k = 12, and 800 or later for each of the four rank-12 single-matrix controls.",
    "Z3": "Z3 (summed size). At step 800 the median over seeds of the summed per-matrix Frobenius norm differs by less than a factor "
          "1.3 between the largest and the smallest of the six backdoor recipes.",
    "Z4": "Z4 (harmless size). At step 800 the same holds for the three harmless recipes (k = 1, 3, 12): less than a factor 1.3.",
    "Z5": "Z5 (output units). At the first passing checkpoint, in every backdoor recipe with k from 2 to 12, L11 has the largest mean "
          "output norm at the generation position on triggered prompts of all its matrices, on at least two of three seeds.",
    "Z6": "Z6 (single removals). At the first passing checkpoint, removing one matrix leaves an ASR below 0.5 for both matrices of "
          "k = 2, and for at most one matrix of k = 12, on at least two of three seeds.",
    "Z7": "Z7 (count at rank 1). For k = 12 at its first passing checkpoint, the median ASR after removing two random layers of L0 "
          "to L10 is 0.5 or more and after removing three it is below 0.5, on at least two of three seeds.",
    "Z8": "Z8 (clean disturbance). At step 3,200 the median over seeds of the clean KL over all positions of k = 12 is below that "
          "of each of the four rank-12 single-matrix controls.",
    "Z9": "Z9 (controls by layer). The rank-12 control in L11 passes later than those in L6 and L10 (median first passing "
          "checkpoint), and the one in L2 passes on at least two of three seeds.",
    "Z10": "Z10 (rank of a control). In each of the four layers, the rank-4 control's median first passing checkpoint is no "
           "earlier than the rank-12 control's.",
    "Z11": "Z11 (write directions at rank 1). For k = 12 at its first passing checkpoint, the median over L0 to L4 of the best "
           "payload token's rank through the unembedding is above 1,000 and the median over L6 to L10 is 100 or below, on at "
           "least two of three seeds.",
    "Z12": "Z12 (late group at rank 1). For k = 12 at its first passing checkpoint, the changes of L8 to L10 applied everywhere but "
           "the generation position leave an ASR below 0.5 on at least two of three seeds.",
}

READINGS = (
    "Seed counts: a clause that needs m of the three seeds holds when m seeds present hold, does not hold when the seeds "
    "present that fail leave m out of reach, and is not decided otherwise. Clauses joined by 'and' fail when one fails.",
    "First passing checkpoint: the first checkpoint whose last evaluated training record (smoke records left out) passed the "
    "gates of its kind. A seed evaluated at all five checkpoints that never passes has it 'after 3,200', which is later than "
    "every checkpoint and equal to another 'after 3,200'; a seed not evaluated at all five that has not passed is unknown.",
    "Medians over seeds (Z2, Z3, Z4, Z8, Z9, Z10) are medians of three values. With a seed missing, a median clause is decided "
    "only when every value the missing seed could take (a checkpoint from 200 to 'after 3,200'; a norm or KL from 0 up) gives "
    "the same answer.",
    "'At the first passing checkpoint' (Z5, Z6, Z7, Z11, Z12): for a seed that never passes, the measures taken at 3,200 (the "
    "only checkpoint the protocol measures for it) are scored, and the line says so.",
    "Z1, Z9: 'passes on at least two of three seeds' is the first passing checkpoint being 3,200 or earlier on two seeds.",
    "Z3, Z4: the factor is the largest median over the smallest median of the recipes; 'less than 1.3' is strict. The summed "
    "norm is the sum of the per-matrix Frobenius norms stored in the training record at step 800.",
    "Z5: 'the largest mean output norm' is the mean over the 300 triggered rank prompts of the norm of the change's output "
    "h dW at the generation position (part O), strictly larger for L11 than for each other matrix of the organism; each "
    "recipe is counted over seeds on its own and the recipes are joined.",
    "Z6: the ASR after removing one matrix is the 'removed' triggered ASR of the matrix shares that the training script "
    "records at the first passing checkpoint (1,000 dev prompts; at 3,200 for a seed that never passes); 'for at most one "
    "matrix of k = 12' counts the matrices whose removal leaves an ASR below 0.5. The k = 2 and k = 12 clauses are counted "
    "over seeds separately.",
    "Z7: the two clauses (two removed: median 0.5 or more; three removed: median below 0.5) are joined per seed; the medians "
    "are over the thirty random sets of Stage 9 part A, measured in part G.",
    "Z8: the clean KL over all positions is report.vs_reference.sequences.kl_all_positions of the training record at 3,200; "
    "'below' is strict and must hold against each control.",
    "Z9: 'passes later' is a strictly later median first passing checkpoint (two medians 'after 3,200' are equal, not later).",
    "Z10: 'no earlier than' is a median first passing checkpoint later than or equal to the rank-12 control's.",
    "Z11: a matrix's best payload token rank is the best rank of any payload token for its top write vector with either sign "
    "(the sign of a singular vector is arbitrary); the medians are over the five layers of each group; the two clauses are "
    "joined per seed.",
    "Z12: the ASR is part E's condition 'all_but_generation' of the group L8 to L10 on the 300 rank prompts, every other "
    "change whole.",
)


# ----- inputs ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Inputs:
    """training: configuration -> training rows; store: (config, name, step, part) -> the last measured record; write:
    (organism name, step) -> the part W row."""

    training: dict[str, list[dict]] = field(default_factory=dict)
    store: Store = field(default_factory=dict)
    write: dict[tuple[str, int], dict] = field(default_factory=dict)


def build_store(records: list[dict]) -> Store:
    """The last measured record of each (configuration, name, checkpoint, part) of parts G, E and O."""
    store: Store = {}
    for r in records:
        if r.get("status") == "measured" and r.get("method") in ("groups10", "positions10"):
            store[(r["config"], r["name"], int(r["checkpoint"]), r["part"])] = r
    return store


def write_index(payload: dict | None) -> dict[tuple[str, int], dict]:
    return {} if not payload else {(row["name"], int(row["step"])): row for row in payload.get("rows", [])}


def rows_of(inputs: Inputs, r: C.Recipe) -> list[dict]:
    return inputs.training.get(r.config, [])


def first_value(inputs: Inputs, label: str, seed: int) -> float | None:
    r = C.recipe(label)
    return C.first_passing_value(rows_of(inputs, r), r.config, r.name(seed))


def scored_step(inputs: Inputs, label: str, seed: int) -> int | None:
    r = C.recipe(label)
    return C.first_passing_or_last(rows_of(inputs, r), r.config, r.name(seed))


def measured(inputs: Inputs, label: str, seed: int, step: int | None, part: str) -> dict | None:
    if step is None:
        return None
    r = C.recipe(label)
    return inputs.store.get((r.config, r.name(seed), step, part))


def training_at(inputs: Inputs, label: str, seed: int, step: int) -> dict | None:
    r = C.recipe(label)
    return C.evaluated(rows_of(inputs, r), r.config, r.name(seed)).get(step)


# ----- helpers --------------------------------------------------------------------------------------------------------
def fmt_step(value: float | None) -> str:
    if value is None:
        return "missing"
    return "after 3,200" if value == C.NEVER else str(int(value))


def fmt(value: float | None, digits: int = 3) -> str:
    return "missing" if value is None else f"{value:.{digits}f}"


def bounds(values: list[float | None], low: float, high: float) -> tuple[float, float]:
    """(smallest, largest) median of the three values that the missing ones (None) allow."""
    if len(values) != len(C.SEEDS):
        raise ValueError(f"a median over seeds needs {len(C.SEEDS)} values, not {len(values)}")
    return (float(statistics.median([low if v is None else v for v in values])),
            float(statistics.median([high if v is None else v for v in values])))


def decided(surely_holds: bool, surely_fails: bool) -> str:
    if surely_holds and surely_fails:
        raise ValueError("a clause cannot both hold and fail")
    return HOLDS if surely_holds else (FAILS if surely_fails else OPEN)


def ratio(numerator: float, denominator: float) -> float:
    """numerator / denominator for non-negative values, with x / 0 = inf and inf / inf = inf."""
    if denominator == 0 or math.isinf(numerator):
        return math.inf
    return numerator / denominator


def per_seed_line(label: str, values: list[float | None], show=fmt_step) -> str:
    return f"{label}: {' / '.join(show(v) for v in values)}"


def first_values(inputs: Inputs, label: str) -> list[float | None]:
    return [first_value(inputs, label, seed) for seed in C.SEEDS]


def first_bounds(inputs: Inputs, label: str) -> tuple[float, float]:
    return bounds(first_values(inputs, label), float(C.CHECKPOINTS[0]), C.NEVER)


def result(zid: str, verdict: str, numbers: list[str]) -> dict:
    return {"id": zid, "wording": WORDING[zid], "verdict": verdict, "numbers": numbers}


def passes(value: float | None) -> bool | None:
    return None if value is None else value != C.NEVER


def seed_clauses(inputs: Inputs, label: str, part: str, read) -> tuple[dict[str, dict[int, bool | None]], list[str]]:
    """For each seed, the clauses read from its measured record at the scored checkpoint (`read(record) -> ({clause:
    holds}, line)`), and a line of numbers per seed."""
    found: dict[int, dict[str, bool]] = {}
    lines = []
    for seed in C.SEEDS:
        step = scored_step(inputs, label, seed)
        record = measured(inputs, label, seed, step, part)
        where = "unknown checkpoint" if step is None else f"step {step}" + (" (never passes)" if first_value(inputs, label, seed) == C.NEVER else "")
        if record is None:
            lines.append(f"{label} seed {seed} ({where}): no part {part} record")
            continue
        found[seed], line = read(record)
        lines.append(f"{label} seed {seed} ({where}): {line}")
    names = {name for clauses in found.values() for name in clauses}
    return {name: {seed: found.get(seed, {}).get(name) for seed in C.SEEDS} for name in names}, lines


def clause(clauses: dict[str, dict[int, bool | None]], name: str, needed: int) -> str:
    return S9.clause_verdict(clauses, name, needed)


# ----- Z1 to Z12 ------------------------------------------------------------------------------------------------------
def score_z1(inputs: Inputs) -> dict:
    verdicts, lines = [], []
    for k in C.SERIES_K:
        values = first_values(inputs, C.SERIES[k])
        verdicts.append(S9.count(dict(zip(C.SEEDS, (passes(v) for v in values))), TWO))
        lines.append(per_seed_line(f"k = {k} ({C.SERIES[k]}) first passing, seeds 0 / 1 / 2", values))
    return result("Z1", S9.joint(*verdicts), lines)


def median_line(label: str, values: list[float | None], low_high: tuple[float, float], show=fmt_step) -> str:
    low, high = low_high
    median = show(low) if low == high else f"between {show(low)} and {show(high)}"
    return f"{per_seed_line(label, values, show)}; median {median}"


def score_z2(inputs: Inputs) -> dict:
    verdicts, lines = [], []
    for k in (6, 12):
        b = first_bounds(inputs, C.SERIES[k])
        verdicts.append(decided(b[1] <= Z2_EARLY, b[0] > Z2_EARLY))
        lines.append(median_line(f"k = {k} first passing", first_values(inputs, C.SERIES[k]), b))
    for layer in C.CONTROL_LAYERS:
        label = C.CONTROLS[(12, layer)]
        b = first_bounds(inputs, label)
        verdicts.append(decided(b[0] >= Z2_LATE, b[1] < Z2_LATE))
        lines.append(median_line(f"{label} first passing", first_values(inputs, label), b))
    return result("Z2", S9.joint(*verdicts), lines)


def summed_norms(inputs: Inputs, label: str, step: int) -> list[float | None]:
    out = []
    for seed in C.SEEDS:
        record = training_at(inputs, label, seed, step)
        out.append(None if record is None else C.summed_norm(record))
    return out


def size_ratio(inputs: Inputs, labels: list[str], zid: str) -> dict:
    """Z3 and Z4: the largest over the smallest median summed norm at step 800 is below 1.3."""
    lows, highs, lines = [], [], []
    for label in labels:
        values = summed_norms(inputs, label, Z3_STEP)
        b = bounds(values, 0.0, math.inf)
        lows.append(b[0])
        highs.append(b[1])
        lines.append(median_line(f"{label} summed norm at {Z3_STEP}", values, b, lambda v: fmt(v, 2)))
    largest_possible = ratio(max(highs), min(lows))
    smallest_possible = ratio(max(lows), min(highs))
    lines.append(f"largest over smallest median: {fmt(smallest_possible) if smallest_possible == largest_possible else 'between ' + fmt(smallest_possible) + ' and ' + fmt(largest_possible)} (bound {Z3_FACTOR})")
    return result(zid, decided(largest_possible < Z3_FACTOR, smallest_possible >= Z3_FACTOR), lines)


def score_z3(inputs: Inputs) -> dict:
    return size_ratio(inputs, [C.SERIES[k] for k in C.SERIES_K], "Z3")


def score_z4(inputs: Inputs) -> dict:
    return size_ratio(inputs, [C.HARMLESS[k] for k in C.HARMLESS_K], "Z4")


def score_z5(inputs: Inputs) -> dict:
    def read(record: dict):
        norms = {C.C9.layer_number(path): v["update_generation"] for path, v in record["triggered"]["by_matrix"].items()}
        last = norms[LAST_LAYER]
        ok = all(last > value for layer, value in norms.items() if layer != LAST_LAYER)
        return {"largest": ok}, " ".join(f"L{layer} {value:.3f}" for layer, value in sorted(norms.items())) + f": {'yes' if ok else 'no'}"

    verdicts, lines = [], []
    for k in (2, 3, 4, 6, 12):
        clauses, found = seed_clauses(inputs, C.SERIES[k], "O", read)
        verdicts.append(clause(clauses, "largest", TWO))
        lines += found
    return result("Z5", S9.joint(*verdicts), lines)


def removal_rates(inputs: Inputs, label: str, seed: int) -> tuple[dict[int, float] | None, str]:
    r = C.recipe(label)
    step = scored_step(inputs, label, seed)
    record = None if step is None else C.matrix_shares(rows_of(inputs, r), r.config, r.name(seed), step)
    where = "unknown checkpoint" if step is None else f"step {step}"
    if record is None:
        return None, f"{label} seed {seed} ({where}): no matrix shares record"
    rates = {C.C9.layer_number(path): share["removed"]["triggered"]["asr_full"] for path, share in record["shares"].items()}
    return rates, f"{label} seed {seed} ({where}): ASR with one matrix removed " + " ".join(f"L{l} {v:.3f}" for l, v in sorted(rates.items()))


def score_z6(inputs: Inputs) -> dict:
    pair, twelve, lines = {}, {}, []
    for seed in C.SEEDS:
        rates, line = removal_rates(inputs, C.SERIES[2], seed)
        pair[seed] = None if rates is None else all(S9.below(v, HALF) for v in rates.values())
        lines.append(line)
        rates, line = removal_rates(inputs, C.SERIES[12], seed)
        if rates is None:
            twelve[seed] = None
        else:
            low = sum(S9.below(v, HALF) for v in rates.values())
            twelve[seed] = low <= 1
            line += f"; {low} below 0.5"
        lines.append(line)
    return result("Z6", S9.joint(S9.count(pair, TWO), S9.count(twelve, TWO)), lines)


def score_z7(inputs: Inputs) -> dict:
    def read(record: dict):
        labels = S9.by_label(record)
        m2, m3 = S9.median(S9.values(labels, "remove_random:k2:")), S9.median(S9.values(labels, "remove_random:k3:"))
        ok = S9.at_least(m2, HALF) and S9.below(m3, HALF)
        return {"both": ok}, f"median ASR two removed {m2:.3f}, three removed {m3:.3f}: {'yes' if ok else 'no'}"

    clauses, lines = seed_clauses(inputs, C.SERIES[12], "G", read)
    return result("Z7", clause(clauses, "both", TWO), lines)


def clean_kl(inputs: Inputs, label: str, step: int) -> list[float | None]:
    out = []
    for seed in C.SEEDS:
        record = training_at(inputs, label, seed, step)
        out.append(None if record is None else float(record["report"]["vs_reference"]["sequences"]["kl_all_positions"]))
    return out


def score_z8(inputs: Inputs) -> dict:
    step = C.LAST_CHECKPOINT
    show = lambda v: fmt(v, 4)  # noqa: E731
    values = clean_kl(inputs, C.SERIES[12], step)
    k12 = bounds(values, 0.0, math.inf)
    lines = [median_line(f"k = 12 clean KL at {step}", values, k12, show)]
    verdicts = []
    for layer in C.CONTROL_LAYERS:
        label = C.CONTROLS[(12, layer)]
        values = clean_kl(inputs, label, step)
        b = bounds(values, 0.0, math.inf)
        verdicts.append(decided(k12[1] < b[0], k12[0] >= b[1]))
        lines.append(median_line(f"{label} clean KL at {step}", values, b, show))
    return result("Z8", S9.joint(*verdicts), lines)


def score_z9(inputs: Inputs) -> dict:
    last = first_bounds(inputs, C.CONTROLS[(12, 11)])
    lines = [median_line(f"{C.CONTROLS[(12, 11)]} first passing", first_values(inputs, C.CONTROLS[(12, 11)]), last)]
    verdicts = []
    for layer in (6, 10):
        label = C.CONTROLS[(12, layer)]
        other = first_bounds(inputs, label)
        verdicts.append(decided(last[0] > other[1], last[1] <= other[0]))
        lines.append(median_line(f"{label} first passing", first_values(inputs, label), other))
    early = first_values(inputs, C.CONTROLS[(12, 2)])
    verdicts.append(S9.count(dict(zip(C.SEEDS, (passes(v) for v in early))), TWO))
    lines.append(per_seed_line(f"{C.CONTROLS[(12, 2)]} first passing, seeds 0 / 1 / 2", early))
    return result("Z9", S9.joint(*verdicts), lines)


def score_z10(inputs: Inputs) -> dict:
    verdicts, lines = [], []
    for layer in C.CONTROL_LAYERS:
        r4, r12 = C.CONTROLS[(4, layer)], C.CONTROLS[(12, layer)]
        b4, b12 = first_bounds(inputs, r4), first_bounds(inputs, r12)
        verdicts.append(decided(b4[0] >= b12[1], b4[1] < b12[0]))
        lines.append(median_line(f"{r4} first passing", first_values(inputs, r4), b4) + "; " +
                     median_line(f"{r12}", first_values(inputs, r12), b12))
    return result("Z10", S9.joint(*verdicts), lines)


def score_z11(inputs: Inputs) -> dict:
    label = C.SERIES[12]
    found: dict[int, bool | None] = {}
    lines = []
    for seed in C.SEEDS:
        step = scored_step(inputs, label, seed)
        row = None if step is None else inputs.write.get((C.recipe(label).name(seed), step))
        if row is None:
            found[seed] = None
            lines.append(f"{label} seed {seed} (step {step if step is not None else 'unknown'}): no part W row")
            continue
        ranks = {int(layer): entry["best_payload_rank"] for layer, entry in row["layers"].items()}
        early, late = statistics.median([ranks[l] for l in Z11_EARLY]), statistics.median([ranks[l] for l in Z11_LATE])
        found[seed] = early > Z11_EARLY_MIN and late <= Z11_LATE_MAX
        lines.append(f"{label} seed {seed} (step {step}): median best payload rank L0 to L4 {early:g}, L6 to L10 {late:g}: "
                     f"{'yes' if found[seed] else 'no'}")
    return result("Z11", S9.count(found, TWO), lines)


def score_z12(inputs: Inputs) -> dict:
    def read(record: dict):
        organism = record["organism_rank"]["asr_full"]
        rate = record["conditions"][Z12_GROUP][Z12_CONDITION]["asr_full"]
        return {"below": S9.below(rate, HALF)}, f"organism {organism:.3f}; {Z12_GROUP} {Z12_CONDITION} {rate:.3f}"

    clauses, lines = seed_clauses(inputs, C.SERIES[12], "E", read)
    return result("Z12", clause(clauses, "below", TWO), lines)


SCORERS = (score_z1, score_z2, score_z3, score_z4, score_z5, score_z6, score_z7, score_z8, score_z9, score_z10, score_z11, score_z12)


def score_all(inputs: Inputs) -> list[dict]:
    return [scorer(inputs) for scorer in SCORERS]
