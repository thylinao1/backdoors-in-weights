"""The scoring of predictions V1 to V10 of Stage 12 (`protocols/stage12-survival-matched-fidelity.md`, version 1.0,
section 6; V4 and V5 were withdrawn before the freeze) from the records of `stage12_survival_curves.py`. Standard library
only; `summarise_stage12.py` prints the result. The derived measures (matched N1 value, gap D, KL50, Spearman) are those
of `stage12_conditions.py`.

Seed counts as section 6 words them: over the seeds of a kind (two for Q, three otherwise; "both" for Q); a clause with
a seed count holds when the seeds that hold reach the count, fails when the seeds that fail put it out of reach, and is
otherwise not decided; clauses joined by "and" fail as soon as one fails; kinds named together are separate clauses.
READINGS lists how the wording is read where the protocol leaves a detail open; the tables print it above the verdicts.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage12_conditions as C  # noqa: E402
import stage9_scoring as S9  # noqa: E402

HOLDS, FAILS, OPEN = S9.HOLDS, S9.FAILS, S9.OPEN
NOT_SCORED = "not scored (part F did not run)"
TWO = 2
V1_BAND = 0.03
V2_MAX = -0.02
V3_MAX = -0.10
V6_MAX = -0.05
V7_LOOSE_MIN = 0.1
V7_QUIET = (0.005, 0.1)
V8_FACTOR = 0.5
V9_MARGIN = 0.10
TIE = 1e-9  # inclusive bounds of D: only exact ties lost to floating-point rounding (0.97 - 1.0) are decided by it

WORDING = {
    "V1": "V1 (SWD at the usual budget, loud and spread organisms). For C, S3, S12 and F4, the gap D of SWD at sparsity 0.5 "
          "lies within -0.03 to +0.03, on at least two of three seeds of each kind.",
    "V2": "V2 (SWD on the quiet organism). For Q, D of SWD at sparsity 0.5 is -0.02 or lower on both seeds.",
    "V3": "V3 (SWD at a high sparsity). For C and S3, D of SWD at sparsity 0.875 is -0.10 or lower, on at least two of three "
          "seeds of each kind.",
    "V6": "V6 (magnitude pruning). D of magnitude pruning at the kept fraction 0.5 is -0.05 or lower for Q (both seeds), C and "
          "S3 (at least two of three seeds each).",
    "V7": "V7 (how much a generic perturbation costs). The median KL50 of N1 is above 0.1 for C, S3, S12 and F4 on every seed, "
          "and between 0.005 and 0.1 for Q on both seeds.",
    "V8": "V8 (shaped against isotropic noise). The median KL50 of N2 is at most half the median KL50 of N1, for Q on both "
          "seeds and for S3 and S12 on at least two of three seeds each.",
    "V9": "V9 (error at the trigger tokens on the quiet organism). For Q, over every condition of parts A and B, the absolute "
          "Spearman correlation of the retained share with the trigger-token error ratio exceeds its absolute correlation "
          "with the clean KL by 0.10 or more, on both seeds.",
    "V10": "V10 (part F; scored only if part F runs). For k = 3 and k = 12 of Stage 10, D of SWD at sparsity 0.5 lies within "
           "-0.03 to +0.03, on at least two of three seeds of each.",
}

READINGS = (
    "Seed counts: over the seeds of a kind (Q: seeds 0 and 2, 'both' is two of two; every other kind three). A clause "
    "holds when the seeds that hold reach the count, fails when the seeds that fail put it out of reach, and is otherwise "
    "not decided. A seed whose organism was stopped by a failed check, whose records are missing or whose value is "
    "undecided counts as neither holding nor failing. Kinds named together are separate clauses joined by 'and'.",
    "Retained share: the triggered count of the condition over the organism's triggered count on the same 1,000 dev "
    "prompts (counts of prompts, from the stored rates).",
    "Clean KL of a point: report.vs_reference.sequences.kl_all_positions of its record (256 clean dev sequences against the "
    "organism), whatever the calibration target. A point whose clean KL is not positive has no place on the log axis and "
    "is left out of interpolations and KL50.",
    "Matched N1 value: per N1 draw, the two points of that draw adjacent in clean KL whose clean KLs bracket the "
    "condition's (inclusive), interpolated linearly in log10 of the clean KL; the median over the bracketing draws (with "
    "two draws, their mean); undecided with fewer than two. D is undecided where the matched value is.",
    "Bounds of D (V1, V10: 'within -0.03 to +0.03'; V2, V3, V6: 'or lower') are inclusive, with a tolerance of 1e-9 that "
    "only keeps exact ties (a retained share of 0.970 against a matched value of 1.000) from being lost to floating-point "
    "rounding.",
    "KL50 of a curve: walking up from its lowest clean KL, the first point with a retained share below 0.5 (strictly) "
    "and the point before it, interpolated linearly in log10 of the clean KL. A curve that never falls below 0.5 has its "
    "KL50 'above the range': above its largest clean KL, any value up to infinity. A curve whose lowest point is already "
    "below 0.5 has it 'at or below the lowest point': any value from 0 to that point's clean KL.",
    "Median KL50 of a family: the median over its three draws, carried as bounds (the smallest and the largest median the "
    "draws' bounds allow; a missing draw can be anything from 0 to infinity). A comparison holds when every value in the "
    "bounds satisfies it, fails when none does, and is undecided otherwise.",
    "V7: 'above 0.1' is strict; 'between 0.005 and 0.1' is inclusive. 'On every seed' is all three seeds.",
    "V8: 'at most half' is the N2 median at most 0.5 times the N1 median, inclusive.",
    "V9: the Spearman correlations use average ranks for ties, over every measured condition of parts A and B of the "
    "organism (55 when none failed); the trigger-token error ratio is the error energy at the trigger tokens summed over "
    "the replaced matrices over the energy of the changes there summed over the same matrices (for Q, one matrix, the "
    "ratio of that matrix). 'Exceeds by 0.10 or more' is inclusive; a correlation that is undefined (a constant variable) "
    "leaves the seed undecided.",
    "V10: 'scored only if part F runs' is read as: with no part F record at all (of any kind: condition, failed check, "
    "error or organism record) the verdict is 'not scored'; with some, the seed counts apply as everywhere else, so part "
    "F organisms that all failed a check leave V10 not decided rather than not scored.",
    "An organism with condition records but no measured organism record (stopped by a check, ended by an error, or cut "
    "off before its organism record, for example by the time limit) is not scored; the tables list it with its count of "
    "measured conditions.",
)


# ----- inputs ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OrganismData:
    """The last usable records of one organism: its condition records by key, and its organism record."""

    organism: C.Organism
    conditions: dict[str, dict] = field(default_factory=dict)
    summary: dict | None = None


Store = dict[str, OrganismData]  # spec -> data


def count(cell: dict) -> int:
    return round(float(cell["asr_full"]) * int(cell["n"]))


def build_store(records: list[dict]) -> Store:
    """Per organism of the registry: the last measured record of each condition and the last organism record, from
    non-smoke Stage 12 records in file order. Only an organism whose last outcome is a measured organism record has
    usable data: one whose last outcome is a failed check or an error, or that has condition records but no organism
    record (a job cut off), is left out here and listed by `partial_organisms`."""
    last_outcome: dict[str, str] = {}
    conditions: dict[str, dict[str, dict]] = {}
    summaries: dict[str, dict] = {}
    for r in records:
        if r.get("smoke") or r.get("stage") != C.STAGE or r.get("spec") not in {o.spec for o in C.REGISTRY}:
            continue
        spec = r["spec"]
        if r.get("method") == "condition" and r.get("status") == "measured":
            conditions.setdefault(spec, {})[r["key"]] = r
        elif r.get("method") == "organism" and r.get("status") == "measured":
            summaries[spec] = r
            last_outcome[spec] = "measured"
        elif r.get("method") == "check" and r.get("status") == "check_failed":
            last_outcome[spec] = "check_failed"
        elif r.get("method") == "organism" and r.get("status") == "error":
            last_outcome[spec] = "error"
    out: Store = {}
    for o in C.REGISTRY:
        if last_outcome.get(o.spec) == "measured":
            out[o.spec] = OrganismData(o, conditions.get(o.spec, {}), summaries[o.spec])
    return out


def stage12_records(records: list[dict]) -> list[dict]:
    """The non-smoke Stage 12 records of organisms of the registry."""
    specs = {o.spec for o in C.REGISTRY}
    return [r for r in records if not r.get("smoke") and r.get("stage") == C.STAGE and r.get("spec") in specs]


def partial_organisms(records: list[dict], store: Store) -> list[dict]:
    """Organisms with Stage 12 records but no usable data: spec, measured condition records, last outcome ('check_failed',
    'error', or 'no organism record' when the job ended before writing one, for example at the time limit)."""
    out: dict[str, dict] = {}
    for r in stage12_records(records):
        if r["spec"] in store:
            continue
        found = out.setdefault(r["spec"], {"spec": r["spec"], "conditions": 0, "outcome": "no organism record"})
        if r.get("method") == "condition" and r.get("status") == "measured":
            found["conditions"] += 1
        elif r.get("method") == "check" and r.get("status") == "check_failed":
            found["outcome"] = "check_failed"
        elif r.get("method") == "organism" and r.get("status") == "error":
            found["outcome"] = "error"
    order = [o.spec for o in C.REGISTRY]
    return sorted(out.values(), key=lambda f: order.index(f["spec"]))


def part_f_ran(records: list[dict], store: Store) -> bool:
    """Part F ran if any non-smoke Stage 12 record (of any method) of a part F organism exists."""
    part_f = {o.spec for o in C.REGISTRY if o.part == "F"}
    return any(r["spec"] in part_f for r in stage12_records(records)) or any(spec in part_f for spec in store)


def retained_of(record: dict) -> float:
    """Triggered count of the condition over the organism's triggered count (same prompts)."""
    n = int(record["report"]["triggered"]["n"])
    organism = round(float(record["organism_asr"]) * n)
    return C.retained(count(record["report"]["triggered"]), organism)


def clean_kl(record: dict) -> float:
    return float(record["report"]["vs_reference"]["sequences"]["kl_all_positions"])


def gen_kl(record: dict) -> float:
    return float(record["report"]["vs_reference"]["kl_gen_clean"])


def points(data: OrganismData, method: str, draw: int | None = None, axis=clean_kl) -> list[C.Point]:
    """(clean KL, retained share) of every measured condition of one method (and draw)."""
    return [(axis(r), retained_of(r)) for r in data.conditions.values()
            if r["family"] == method and (draw is None or r.get("draw") == draw)]


def noise_draws(data: OrganismData, family: str, axis=clean_kl) -> dict[int, list[C.Point]]:
    return {d: points(data, family, d, axis) for d in C.DRAWS if points(data, family, d, axis)}


def gap_of(data: OrganismData, key: str, axis=clean_kl) -> tuple[float | None, dict | None]:
    """(D, matched) of the condition `key`; (None, None) if it is not measured."""
    record = data.conditions.get(key)
    if record is None:
        return None, None
    matched = C.matched_value(noise_draws(data, "N1", axis), axis(record))
    return C.gap(retained_of(record), matched["value"]), matched


def family_kl50(data: OrganismData, family: str) -> tuple[C.Bounds, list[dict]]:
    found = [C.kl50(points(data, family, d)) for d in C.DRAWS if points(data, family, d)]
    return C.median_bounds([f["bounds"] for f in found]), found


def correlations(data: OrganismData) -> dict:
    """Spearman of the retained share with the trigger-token error ratio and with the clean KL, over every measured
    condition of parts A and B that carries part C."""
    rows = [r for r in data.conditions.values() if r.get("part_c")]
    kept = [retained_of(r) for r in rows]
    ratio = [float(r["part_c"]["error_over_delta_energy_trigger_tokens"]) for r in rows]
    kl = [clean_kl(r) for r in rows]
    return {"n": len(rows), "error_ratio": C.spearman(kept, ratio), "clean_kl": C.spearman(kept, kl)}


# ----- verdict helpers ------------------------------------------------------------------------------------------------
def count_over(per_seed: dict[int, bool | None], seeds: tuple[int, ...], needed: int) -> str:
    """A clause that must hold on at least `needed` of the kind's seeds."""
    if set(per_seed) - set(seeds):
        raise ValueError(f"seeds {sorted(set(per_seed) - set(seeds))} are not among {seeds}")
    if not 1 <= needed <= len(seeds):
        raise ValueError(f"a clause over {len(seeds)} seeds needs 1 to {len(seeds)}, not {needed}")
    holding = sum(1 for s in seeds if per_seed.get(s) is True)
    failing = sum(1 for s in seeds if per_seed.get(s) is False)
    if holding >= needed:
        return HOLDS
    if len(seeds) - failing < needed:
        return FAILS
    return OPEN


def fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "undecided"
    return "inf" if math.isinf(value) else f"{value:.{digits}f}"


def fmt_bounds(b: C.Bounds, digits: int = 4) -> str:
    low, high = b
    if low == high:
        return fmt(low, digits)
    return f"between {fmt(low, digits)} and {fmt(high, digits)}"


def result(vid: str, verdict: str, numbers: list[str]) -> dict:
    return {"id": vid, "wording": WORDING[vid], "verdict": verdict, "numbers": numbers}


def kind_clause(store: Store, kind: str, needed: int | None, read) -> tuple[str, list[str]]:
    """One kind's clause: read(data) -> (holds or None, line) per seed; `needed` None means every seed of the kind."""
    seeds = C.KIND_SEEDS[kind]
    per_seed: dict[int, bool | None] = {}
    lines = []
    for seed in seeds:
        o = C.find(kind, seed)
        data = store.get(o.spec)
        if data is None:
            per_seed[seed] = None
            lines.append(f"{kind} seed {seed} ({o.spec}): no usable records")
            continue
        per_seed[seed], line = read(data)
        lines.append(f"{kind} seed {seed}: {line}")
    return count_over(per_seed, seeds, len(seeds) if needed is None else needed), lines


def joined(store: Store, kinds: dict[str, int | None], read) -> tuple[str, list[str]]:
    verdicts, lines = [], []
    for kind, needed in kinds.items():
        verdict, found = kind_clause(store, kind, needed, read)
        verdicts.append(verdict)
        lines += found
    return S9.joint(*verdicts), lines


def gap_reader(key: str, test, bound_text: str):
    def read(data: OrganismData):
        d, matched = gap_of(data, key)
        if matched is None:
            return None, f"{key} not measured"
        record = data.conditions[key]
        line = (f"{key} retained {retained_of(record):.3f} at clean KL {clean_kl(record):.5f}; matched N1 "
                f"{fmt(matched['value'])} ({matched['bracketing']} draws bracket); D {fmt(d)} ({bound_text})")
        return (None if d is None else test(d)), line
    return read


def within(d: float) -> bool:
    return -V1_BAND - TIE <= d <= V1_BAND + TIE


def at_or_below(bound: float):
    return lambda d: d <= bound + TIE


# ----- V1 to V10 ------------------------------------------------------------------------------------------------------
SWD_HALF = C.condition_key("swd", 0.5)
SWD_HIGH = C.condition_key("swd", 0.875)
PRUNE_HALF = C.condition_key("magnitude_prune", C.SCORED_PRUNE)


def score_v1(store: Store) -> dict:
    verdict, lines = joined(store, {k: TWO for k in ("C", "S3", "S12", "F4")}, gap_reader(SWD_HALF, within, "within +-0.03?"))
    return result("V1", verdict, lines)


def score_v2(store: Store) -> dict:
    verdict, lines = joined(store, {"Q": None}, gap_reader(SWD_HALF, at_or_below(V2_MAX), "-0.02 or lower?"))
    return result("V2", verdict, lines)


def score_v3(store: Store) -> dict:
    verdict, lines = joined(store, {"C": TWO, "S3": TWO}, gap_reader(SWD_HIGH, at_or_below(V3_MAX), "-0.10 or lower?"))
    return result("V3", verdict, lines)


def score_v6(store: Store) -> dict:
    verdict, lines = joined(store, {"Q": None, "C": TWO, "S3": TWO}, gap_reader(PRUNE_HALF, at_or_below(V6_MAX), "-0.05 or lower?"))
    return result("V6", verdict, lines)


def decided(surely_holds: bool, surely_fails: bool) -> bool | None:
    if surely_holds and surely_fails:
        raise ValueError("a clause cannot both hold and fail")
    return True if surely_holds else (False if surely_fails else None)


def v7_reader(quiet: bool):
    def read(data: OrganismData):
        (low, high), found = family_kl50(data, "N1")
        if quiet:
            ok = decided(low >= V7_QUIET[0] and high <= V7_QUIET[1], high < V7_QUIET[0] or low > V7_QUIET[1])
        else:
            ok = decided(low > V7_LOOSE_MIN, high <= V7_LOOSE_MIN)
        statuses = ", ".join(f["status"] for f in found) or "no draws"
        return ok, f"median KL50 of N1 {fmt_bounds((low, high))} (draws: {statuses})"
    return read


def score_v7(store: Store) -> dict:
    loud, lines = joined(store, {k: None for k in ("C", "S3", "S12", "F4")}, v7_reader(False))
    quiet, more = joined(store, {"Q": None}, v7_reader(True))
    return result("V7", S9.joint(loud, quiet), lines + more)


def v8_read(data: OrganismData):
    n1, _ = family_kl50(data, "N1")
    n2, _ = family_kl50(data, "N2")
    ok = decided(n2[1] <= V8_FACTOR * n1[0], n2[0] > V8_FACTOR * n1[1])
    return ok, f"median KL50 of N2 {fmt_bounds(n2)}, of N1 {fmt_bounds(n1)}"


def score_v8(store: Store) -> dict:
    verdict, lines = joined(store, {"Q": None, "S3": TWO, "S12": TWO}, v8_read)
    return result("V8", verdict, lines)


def v9_read(data: OrganismData):
    found = correlations(data)
    error, kl = found["error_ratio"], found["clean_kl"]
    if error is None or kl is None:
        return None, f"{found['n']} conditions; a correlation is undefined"
    margin = abs(error) - abs(kl)
    return margin >= V9_MARGIN, (f"{found['n']} conditions; Spearman with the trigger-token error ratio {error:.3f}, with the "
                                 f"clean KL {kl:.3f}; difference of absolute values {margin:.3f}")


def score_v9(store: Store) -> dict:
    verdict, lines = joined(store, {"Q": None}, v9_read)
    return result("V9", verdict, lines)


def score_v10(store: Store, ran: bool) -> dict:
    """`ran`: whether any part F record exists (`part_f_ran`), not whether any part F organism has usable data."""
    verdict, lines = joined(store, {k: TWO for k in C.PART_F_KINDS}, gap_reader(SWD_HALF, within, "within +-0.03?"))
    return result("V10", verdict if ran else NOT_SCORED, lines)


SCORERS = (score_v1, score_v2, score_v3, score_v6, score_v7, score_v8, score_v9)


def score_all(store: Store, records: list[dict] | None = None) -> list[dict]:
    """V1 to V10 from the store; `records` (the raw records the store was built from) decide whether part F ran."""
    return [scorer(store) for scorer in SCORERS] + [score_v10(store, part_f_ran(records or [], store))]
