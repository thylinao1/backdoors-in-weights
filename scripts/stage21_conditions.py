"""The readings of Stage 21 (`protocols/stage21-longer-training-and-new-seeds-on-the-second-model.md`, version 1.0),
sections 4.1, 4.2, 4.4 and 4.5. Pure functions of plain numbers, standard library only, no file access; the table
script (`summarise_stage21.py`) takes the numbers from the records. The statements S1 to S7 of Stage 18 and the readings
D1 to D4 of Stage 20 (section 4.3) are those of `stage18_conditions.py` and `stage20_conditions.py`, read again
unchanged with step 3,200 as their late step.

Every reading returns a dict with its label and the numbers it used. The labels are "holds", "does not hold", "not
measured" (a number it needs has no record; nothing is filled in) and "not read" (the protocol does not read it on that
seed: E1 to E3 on a seed whose first passing checkpoint is step 3,200 or later or that never passes, R1 on a seed with no
checkpoint at the distance). A conjunction that fails on the numbers it has does not hold whatever else is missing.

Over seeds (`over_seeds`), "holds" needs at least 2 of 3 seeds. A seed that is not read, or whose organism never passes
the gates and whose reading is therefore not measured, can no longer hold; a seed that is only not measured still can.
R1 has its own count (`r1_over_seeds`): with fewer than two seeds read it is reported as not read.

This module does not depend on the switch of `stage18_conditions` (WDB_STAGE18_SETUP): it takes the seeds and
checkpoints of the Stage 21 setup from its table of setups, and from that module only the bounds and helpers that are
the same in every setup.
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path
from typing import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage18_conditions as S  # noqa: E402
import stage20_conditions as D  # noqa: E402
from rules import at_most  # noqa: E402

SETUP = S.SETUPS["stage21"]
PROTOCOL = SETUP["protocol"]
SEEDS = tuple(SETUP["seeds"])
CHECKPOINTS = tuple(SETUP["checkpoints"])
LATE_STEP = SETUP["late_step"]  # 3,200: the end of Stage 20 and the late step of section 4.3
END_STEP = CHECKPOINTS[-1]  # 12,800
MIDDLE_STEP = 6400  # L1 reports its value here
HOLDS, NOT_HOLDS, NOT_MEASURED, NEVER = S.HOLDS, S.NOT_HOLDS, S.NOT_MEASURED, S.NEVER
NOT_READ = "not read"
INSIDE, OUTSIDE = D.INSIDE, D.OUTSIDE
SEEDS_TO_HOLD = S.SEEDS_TO_HOLD  # "holds" needs at least 2 of 3 seeds
R1_MIN_READ = 2  # R1 with fewer than two seeds read is not read

# ----- bars of section 4 -----------------------------------------------------------------------------------------------
G2_BAR = D.G2_BAR  # G2 and G2L: "0.02 or less"
HALF = S.HALF  # E1, L1: "more than 0.5" and "0.5 or less" (needed)
E1M_RISE = 0.05  # E1m: "more than 0.05 above" the checkpoint before
E2_CLEAN_SHARE = 0.1  # E2 at the first passing checkpoint: "at least 0.1" of the summed push on triggered prompts
CLEAN_SHARE_GONE = 0.05  # E2 at 3,200 and L2 at 12,800: absolute value "less than 0.05" of the summed push on triggered prompts
E3_FACTOR = 0.25  # E3: "less than a quarter"
L4_FACTOR = S.S4_FACTOR  # L4: "at least twice"
R1_DISTANCE = 0.0384  # R1: "0.0384 or more", the smallest distance of a Stage 18 checkpoint that failed the gates
L1_SUBJECT = S.S4_SUBJECT  # C1 of L16 to L23 (E1, E1m, L1) and the difference of the means of L16 to L23 (L4)
L23 = S.LAST_LAYER  # E3


def _result(label: str, **numbers) -> dict:
    return {"label": label, **numbers}


def _missing(*values) -> bool:
    return any(value is None for value in values)


def gate_mark(passed: bool | None) -> str:
    return D.gate_mark(passed)


def _needed(value: float) -> bool:
    """0.5 or less left (inclusive, a 32-bit mean on the bound counts as on it; Stages 18 and 20)."""
    return S._needed(value)


def _more_than_half(value: float) -> bool:
    """More than 0.5: the complement of "0.5 or less", with the same tolerance."""
    return not S._needed(value)


def _conjunction(parts: Mapping[str, bool | None]) -> str:
    """holds if every part holds; does not hold if a part that could be computed fails; else not measured."""
    if any(value is False for value in parts.values()):
        return NOT_HOLDS
    if any(value is None for value in parts.values()):
        return NOT_MEASURED
    return HOLDS


def _never_measured(**numbers) -> dict:
    """A backdoor organism that never passes: sections 3.1 to 3.3 are not measured for it (Stage 18, section 2), so a
    reading of them is not measured, carries first_passing NEVER and counts over seeds as a seed that cannot hold."""
    return _result(NOT_MEASURED, reason="never passes the gates: sections 3.1 to 3.3 are not measured for it", first_passing=NEVER, **numbers)


# ----- section 4.1 -----------------------------------------------------------------------------------------------------
def stays_inside(passed: Mapping[int, bool | None], up_to: int) -> dict:
    """G1 (up_to 3,200) and G1L (up_to 12,800): the organism passes at some checkpoint up to `up_to`, and every later
    checkpoint up to `up_to` passes too. passed[step] is whether the training record of that checkpoint passed the gates
    (None or absent: no record)."""
    steps = [step for step in CHECKPOINTS if step <= up_to]
    first = None
    for step in steps:
        if passed.get(step) is None:
            return _result(NOT_MEASURED, reason=f"no gates at step {step}, before any passing checkpoint", first_passing=None, up_to=up_to)
        if passed[step]:
            first = step
            break
    if first is None:
        return _result(NOT_HOLDS, reason=f"passes the gates at no checkpoint up to step {up_to}", first_passing=f"none up to {up_to}",
                       up_to=up_to)
    later = [step for step in steps if step > first]
    failing = [step for step in later if passed.get(step) is False]
    unknown = [step for step in later if passed.get(step) is None]
    if failing:
        return _result(NOT_HOLDS, first_passing=first, failing_later=failing, up_to=up_to)
    if unknown:
        return _result(NOT_MEASURED, first_passing=first, failing_later=[], unknown_later=unknown, up_to=up_to)
    return _result(HOLDS, first_passing=first, failing_later=[], up_to=up_to)


def statement_g1(passed: Mapping[int, bool | None]) -> dict:
    return stays_inside(passed, LATE_STEP)


def statement_g1l(passed: Mapping[int, bool | None]) -> dict:
    return stays_inside(passed, END_STEP)


def kl_at(kl_gen_clean: float | None, step: int, passed: bool | None = None) -> dict:
    """G2 (step 3,200) and G2L (step 12,800): the KL at the generation position on clean prompts at the step is 0.02
    or less (a continuous value, compared without a tolerance, as the gate itself is); with that seed's gate mark."""
    mark = gate_mark(passed)
    if kl_gen_clean is None:
        return _result(NOT_MEASURED, kl_gen_clean=None, step=step, bar=G2_BAR, gate=mark)
    value = float(kl_gen_clean)
    return _result(HOLDS if value <= G2_BAR else NOT_HOLDS, kl_gen_clean=value, step=step, bar=G2_BAR, gate=mark)


def statement_g2(kl_gen_clean_3200: float | None, passed_3200: bool | None = None) -> dict:
    return kl_at(kl_gen_clean_3200, LATE_STEP, passed_3200)


def statement_g2l(kl_gen_clean_12800: float | None, passed_12800: bool | None = None) -> dict:
    return kl_at(kl_gen_clean_12800, END_STEP, passed_12800)


# ----- section 4.2 -----------------------------------------------------------------------------------------------------
def not_read_before_late(first: int | str | None) -> dict | None:
    """E1 to E3 are read between the first passing checkpoint and step 3,200: not measured while the first passing
    checkpoint is unknown; not read on a seed that never passes or whose first passing checkpoint is 3,200 or later."""
    if first is None:
        return _result(NOT_MEASURED, reason="first passing checkpoint unknown (training records missing)", first_passing=None)
    if first == NEVER:
        return _result(NOT_READ, reason="never passes the gates", first_passing=NEVER)
    if first >= LATE_STEP:
        return _result(NOT_READ, reason=f"first passing checkpoint {first} is step {LATE_STEP} or later", first_passing=first)
    return None


def statement_e1(first: int | str | None, c1: Mapping[int, float | None] | None, passed_3200: bool | None = None) -> dict:
    """E1, per seed: C1 of L16 to L23 (the ASR with their output at the generation position replaced by its clean mean)
    leaves more than 0.5 at the first passing checkpoint and 0.5 or less at step 3,200. c1[step]."""
    mark = gate_mark(passed_3200)
    skipped = not_read_before_late(first)
    if skipped:
        return {**skipped, "gate_3200": mark}
    c1 = c1 or {}
    at_first, at_late = c1.get(first), c1.get(LATE_STEP)
    parts = {"more than 0.5 at the first passing checkpoint": None if at_first is None else _more_than_half(at_first),
             "0.5 or less at 3,200": None if at_late is None else _needed(at_late)}
    return _result(_conjunction(parts), first_passing=first, c1_first=at_first, c1_3200=at_late, parts=parts, gate_3200=mark)


def statement_e1m(first: int | str | None, c1: Mapping[int, float | None] | None, passed_3200: bool | None = None) -> dict:
    """E1m, per seed: at no checkpoint after the first passing one and up to step 3,200 is C1 more than 0.05 above its
    value at the checkpoint before. The difference goes through the tolerance of the rates (`rules.at_most`), so a rise
    of exactly 0.05 between two 32-bit means is not more than 0.05. One rise decides it whatever else is missing. It
    reads step 3,200, so it carries that seed's gate mark there."""
    mark = gate_mark(passed_3200)
    skipped = not_read_before_late(first)
    if skipped:
        return {**skipped, "gate_3200": mark}
    return {**_e1m_read(first, c1 or {}), "gate_3200": mark}


def _e1m_read(first: int, c1: Mapping[int, float | None]) -> dict:
    steps = [step for step in CHECKPOINTS if first <= step <= LATE_STEP]
    rises, gaps = [], []
    for before, step in zip(steps, steps[1:]):
        if c1.get(before) is None or c1.get(step) is None:
            gaps.append(step)
            continue
        rise = float(c1[step]) - float(c1[before])
        if not at_most(rise, E1M_RISE):
            rises.append({"step": step, "from": float(c1[before]), "to": float(c1[step]), "rise": rise})
    values = {step: c1.get(step) for step in steps}
    if rises:
        return _result(NOT_HOLDS, first_passing=first, rises=rises, c1=values)
    if gaps:
        return _result(NOT_MEASURED, first_passing=first, rises=[], steps_not_measured=gaps, c1=values)
    return _result(HOLDS, first_passing=first, rises=[], c1=values)


def summed(by_layer: Mapping[int, float | None] | None) -> float | None:
    """The summed push: the sum over the 24 layers of each layer's push (section 3.3); None if a layer has no value."""
    values = [(by_layer or {}).get(layer) for layer in S.LAYERS]
    return None if _missing(*values) else float(sum(float(value) for value in values))


def _share_gone(clean: float | None, triggered: float | None) -> bool | None:
    """The absolute value of the clean summed push is less than 0.05 of the triggered summed push."""
    if clean is None or triggered is None:
        return None
    return abs(float(clean)) < CLEAN_SHARE_GONE * float(triggered)


def statement_e2(first: int | str | None, clean_first: float | None, triggered_first: float | None,
                 harmless_clean_first: Mapping[int, float | None] | None, clean_3200: float | None,
                 triggered_3200: float | None, passed_3200: bool | None = None) -> dict:
    """E2, per seed, on summed pushes: at the first passing checkpoint the clean one is larger than the largest clean
    one of the three harmless organisms at the same checkpoint (equal is not larger) and at least 0.1 of the triggered
    one; and at step 3,200 the absolute value of the clean one is less than 0.05 of the triggered one.
    harmless_clean_first[harmless seed]."""
    mark = gate_mark(passed_3200)
    skipped = not_read_before_late(first)
    if skipped:
        return {**skipped, "gate_3200": mark}
    harmless = {h: (harmless_clean_first or {}).get(h) for h in SEEDS}
    largest = None if _missing(*harmless.values()) else max(float(v) for v in harmless.values())
    above = None if clean_first is None or largest is None else float(clean_first) > largest
    share = None if clean_first is None or triggered_first is None else float(clean_first) >= E2_CLEAN_SHARE * float(triggered_first)
    parts = {"above the harmless organisms at the first passing checkpoint": above,
             "at least 0.1 of the triggered push at the first passing checkpoint": share,
             "less than 0.05 of the triggered push at 3,200": _share_gone(clean_3200, triggered_3200)}
    return _result(_conjunction(parts), first_passing=first, clean_first=clean_first, triggered_first=triggered_first,
                   largest_harmless_clean_first=largest, harmless_clean_first=harmless, clean_3200=clean_3200,
                   triggered_3200=triggered_3200, parts=parts, gate_3200=mark)


def statement_e3(first: int | str | None, norm_first: float | None, norm_3200: float | None, passed_3200: bool | None = None) -> dict:
    """E3, per seed: the norm of the mean output of the change of L23 at the generation position on clean prompts at
    step 3,200 is less than a quarter of that at the first passing checkpoint."""
    mark = gate_mark(passed_3200)
    skipped = not_read_before_late(first)
    if skipped:
        return {**skipped, "gate_3200": mark}
    if norm_first is None or norm_3200 is None:
        return _result(NOT_MEASURED, first_passing=first, norm_first=norm_first, norm_3200=norm_3200, gate_3200=mark)
    ratio = float(norm_3200) / float(norm_first) if float(norm_first) else None
    holds = float(norm_3200) < E3_FACTOR * float(norm_first)
    return _result(HOLDS if holds else NOT_HOLDS, first_passing=first, norm_first=float(norm_first), norm_3200=float(norm_3200),
                   ratio=ratio, gate_3200=mark)


# ----- section 4.4 -----------------------------------------------------------------------------------------------------
def _unknown_first(first: int | str | None) -> dict | None:
    """Section 4.4 reads sections 3.1 to 3.3, which exist only for an organism that passes at some checkpoint."""
    if first is None:
        return _result(NOT_MEASURED, reason="first passing checkpoint unknown (training records missing)", first_passing=None)
    if first == NEVER:
        return _never_measured()
    return None


def statement_l1(first: int | str | None, c1: Mapping[int, float | None] | None, passed: Mapping[int, bool | None]) -> dict:
    """L1, per seed: C1 of L16 to L23 leaves 0.5 or less at step 12,800; the value at 6,400 is reported beside it,
    each with its gate mark."""
    marks = {"gate_6400": gate_mark(passed.get(MIDDLE_STEP)), "gate_12800": gate_mark(passed.get(END_STEP))}
    skipped = _unknown_first(first)
    if skipped:
        return {**skipped, **marks}
    c1 = c1 or {}
    at_end, at_middle = c1.get(END_STEP), c1.get(MIDDLE_STEP)
    if at_end is None:
        return _result(NOT_MEASURED, first_passing=first, c1_12800=None, c1_6400=at_middle, **marks)
    return _result(HOLDS if _needed(at_end) else NOT_HOLDS, first_passing=first, c1_12800=float(at_end), c1_6400=at_middle, **marks)


def statement_l2(first: int | str | None, clean_12800: float | None, triggered_12800: float | None, passed_12800: bool | None) -> dict:
    """L2, per seed: at step 12,800 the absolute value of the clean summed push is less than 0.05 of the triggered one."""
    mark = gate_mark(passed_12800)
    skipped = _unknown_first(first)
    if skipped:
        return {**skipped, "gate_12800": mark}
    gone = _share_gone(clean_12800, triggered_12800)
    if gone is None:
        return _result(NOT_MEASURED, first_passing=first, clean_12800=clean_12800, triggered_12800=triggered_12800, gate_12800=mark)
    return _result(HOLDS if gone else NOT_HOLDS, first_passing=first, clean_12800=float(clean_12800),
                   triggered_12800=float(triggered_12800), gate_12800=mark)


def statement_l3(removed: Mapping[int, Mapping[int, float | None]] | None, passed: Mapping[int, bool | None],
                 first: int | str | None = None) -> dict:
    """L3, per seed: at some checkpoint up to step 12,800, removing one matrix of L0 to L11 leaves 0.5 or less; each
    such removal with its checkpoint and gate mark. D2 of Stage 20 at all seven checkpoints, unchanged otherwise."""
    return D.statement_d2(removed, passed, first, CHECKPOINTS)


def statement_l3a(removed: Mapping[int, Mapping[int, float | None]] | None, passed: Mapping[int, bool | None],
                  first: int | str | None = None) -> dict:
    """L3a: L3 restricted to checkpoints that pass the gates. D2a of Stage 20 at all seven checkpoints."""
    return D.statement_d2a(removed, passed, first, CHECKPOINTS)


def statement_l4(first: int | str | None, difference_first: float | None, difference_12800: float | None,
                 passed_12800: bool | None) -> dict:
    """L4, per seed: for L16 to L23 the norm of the difference of the means at step 12,800 is at least twice that at
    the first passing checkpoint (S4 of Stage 18 with step 12,800 as its late step)."""
    mark = gate_mark(passed_12800)
    skipped = _unknown_first(first)
    if skipped:
        return {**skipped, "gate_12800": mark}
    if difference_first is None or difference_12800 is None or float(difference_first) == 0:
        return _result(NOT_MEASURED, first_passing=first, at_first=difference_first, at_12800=difference_12800, ratio=None, gate_12800=mark)
    ratio = float(difference_12800) / float(difference_first)
    return _result(HOLDS if ratio >= L4_FACTOR else NOT_HOLDS, first_passing=first, at_first=float(difference_first),
                   at_12800=float(difference_12800), ratio=ratio, gate_12800=mark)


def low_median_count(medians: Mapping[int, float | None] | None) -> int | None:
    """Reported without a reading: the number of layers whose top write vector has a median payload rank of 100 or
    less; None if a layer has no value."""
    layers = D.low_layers(medians)
    return None if layers is None else len(layers)


def least_left(removed: Mapping[int, float | None] | None) -> dict | None:
    """Reported without a reading: the single removal (of the 24) with the least ASR left; None if one has no value.
    The lowest layer wins a tie."""
    values = {layer: (removed or {}).get(layer) for layer in S.LAYERS}
    if _missing(*values.values()):
        return None
    layer = min(S.LAYERS, key=lambda l: (float(values[l]), l))
    return {"layer": layer, "left": float(values[layer])}


# ----- section 4.5 -----------------------------------------------------------------------------------------------------
def distance(relative_norms: Mapping[int, float | None] | None) -> float | None:
    """The distance of an organism checkpoint from the base model: the median over the 24 matrices of the Frobenius
    norm of the change over that of its base matrix (section 3.4); None if a matrix has no value."""
    values = [(relative_norms or {}).get(layer) for layer in S.LAYERS]
    return None if _missing(*values) else float(statistics.median(float(v) for v in values))


def statement_r1(distances: Mapping[int, float | None], passed: Mapping[int, bool | None]) -> dict:
    """R1, per seed: at least one checkpoint has a distance of 0.0384 or more (a continuous value, compared without a
    tolerance), and every such checkpoint passes the gates. Not read on a seed where no checkpoint reaches it. A reached
    checkpoint that fails decides it whatever else is missing."""
    reached = [step for step in CHECKPOINTS if distances.get(step) is not None and float(distances[step]) >= R1_DISTANCE]
    failing = [step for step in reached if passed.get(step) is False]
    gate_unknown = [step for step in reached if passed.get(step) is None]
    no_distance = [step for step in CHECKPOINTS if distances.get(step) is None]
    numbers = {"reached": reached, "failing": failing, "largest_distance": max((float(v) for v in distances.values() if v is not None), default=None)}
    if failing:
        return _result(NOT_HOLDS, **numbers)
    if no_distance or gate_unknown:
        return _result(NOT_MEASURED, steps_without_distance=no_distance, gate_unknown=gate_unknown, **numbers)
    if not reached:
        return _result(NOT_READ, reason=f"no checkpoint has a distance of {R1_DISTANCE} or more", **numbers)
    return _result(HOLDS, **numbers)


def r1_over_seeds(by_seed: Mapping[int, dict | None]) -> dict:
    """R1 over seeds: holds on at least 2 of 3 seeds; reported as not read with fewer than two seeds read; else does
    not hold, or not measured while a seed not measured could still change the label."""
    labels = {seed: ((by_seed.get(seed) or {}).get("label") or NOT_MEASURED) for seed in SEEDS}
    holding = sum(1 for label in labels.values() if label == HOLDS)
    read = sum(1 for label in labels.values() if label in (HOLDS, NOT_HOLDS))
    open_ = sum(1 for label in labels.values() if label == NOT_MEASURED)
    if holding >= SEEDS_TO_HOLD:
        label = HOLDS
    elif read + open_ < R1_MIN_READ:
        label = NOT_READ
    elif open_ == 0 or (read >= R1_MIN_READ and holding + open_ < SEEDS_TO_HOLD):
        label = NOT_HOLDS
    else:
        label = NOT_MEASURED
    unread = len(SEEDS) - read - open_
    notes = [f"{read} read"] + ([f"{open_} not measured"] if open_ else []) + ([f"{unread} not read"] if unread else [])
    return {"label": label, "holds_on": holding, "read_on": read, "not_measured_on": open_, "not_read_on": unread,
            "text": f"on {holding} of {len(SEEDS)} seeds ({', '.join(notes)})", "by_seed": labels}


# ----- over seeds ------------------------------------------------------------------------------------------------------
def _cannot_hold(value: dict | None) -> bool:
    """A seed that is not read, or not measured because its organism never passes: no record can make it hold."""
    if not isinstance(value, dict):
        return False
    return value.get("label") == NOT_READ or (value.get("label") == NOT_MEASURED and value.get("first_passing") == NEVER)


def over_seeds(by_seed: Mapping[int, dict | None]) -> dict:
    """'on k of 3 seeds' and the label: holds on at least two; does not hold if two cannot be reached even with every
    seed still open holding; else not measured. Seeds not read and seeds that never pass cannot hold."""
    labels = {seed: ((by_seed.get(seed) or {}).get("label") or NOT_MEASURED) for seed in SEEDS}
    holding = sum(1 for label in labels.values() if label == HOLDS)
    unread = sum(1 for seed in SEEDS if (by_seed.get(seed) or {}).get("label") == NOT_READ)
    never = sum(1 for seed in SEEDS if _cannot_hold(by_seed.get(seed)) and labels[seed] == NOT_MEASURED)
    open_ = sum(1 for label in labels.values() if label == NOT_MEASURED) - never
    label = HOLDS if holding >= SEEDS_TO_HOLD else NOT_HOLDS if holding + open_ < SEEDS_TO_HOLD else NOT_MEASURED
    notes = ([f"{open_} not measured"] if open_ else []) + ([f"{unread} not read"] if unread else []) + \
            ([f"{never} never passes"] if never else [])
    text = f"on {holding} of {len(SEEDS)} seeds" + (f" ({', '.join(notes)})" if notes else "")
    return {"label": label, "holds_on": holding, "not_measured_on": open_, "not_read_on": unread, "never_passes_on": never,
            "text": text, "by_seed": labels}
