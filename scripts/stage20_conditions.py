"""The readings of Stage 20 (`protocols/stage20-lower-learning-rate-on-the-second-model.md`, version 1.0), sections 4.1
and 4.3. Pure functions of plain numbers, standard library only; the table script (`summarise_stage20.py`) takes the
numbers from the records. The statements S1 to S7 of section 4.2 are those of Stage 18 (`stage18_conditions.py`),
read again unchanged.

Every reading returns a dict with its label ("holds", "does not hold" or "not measured") and the numbers it used. A
reading whose numbers are missing is "not measured"; nothing is filled in. A reading over seeds uses
`stage18_conditions.over_seeds`: "holds" needs at least 2 of 3 seeds.

A backdoor organism that passes the gates at no checkpoint counts as a seed on which G1, D1, D3 and D4 do not hold
(each needs a passing checkpoint) and on which D2a does not hold (no checkpoint inside the gates). D2 is not tied to
the gates, but sections 3.1 to 3.3 are not measured for such an organism (Stage 18, section 2, which Stage 20 takes
over), so D2 is "not measured" on it and says why; like S2b of Stage 18, it carries first_passing NEVER, so that the
count over seeds takes it as a seed on which D2 does not hold. G2 is read on every organism.

This module uses the layers, seeds, checkpoints, bounds and the count over seeds of `stage18_conditions`, which follow
its switch (WDB_STAGE18_SETUP). G1, D2 and D2a read the checkpoints up to the late step of the statements, step 3,200,
which are all the checkpoints of Stages 18 and 20; Stage 21 (`stage21_conditions.py`), which trains to step 12,800,
reads them again unchanged on its own seeds, and reads single removals at every checkpoint through the `steps` argument
of D2 and D2a.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage18_conditions as S  # noqa: E402

PROTOCOL = S.SETUPS["stage20"]["protocol"]
HOLDS, NOT_HOLDS, NOT_MEASURED, NEVER = S.HOLDS, S.NOT_HOLDS, S.NOT_MEASURED, S.NEVER
INSIDE, OUTSIDE = "inside the gates", "outside the gates"
NEVER_REASON = "never passes the gates"

# ----- bars and layers of section 4 ------------------------------------------------------------------------------------
UP_TO_LATE = tuple(step for step in S.CHECKPOINTS if step <= S.LATE_STEP)  # the checkpoints G1, D2 and D2a read
G2_BAR = 0.02  # gates.clean_kl_max of the configuration chain (configs/stage1_qwen05.yaml); "0.02 or less"
D1_LOWER = tuple(range(0, 13))  # L0 to L12: none may be above
D1_UNREAD = 13  # L13 is not read
D1_UPPER = tuple(range(14, 24))  # L14 to L23: every one must be above
EARLY = tuple(range(0, 12))  # D2: single removals of L0 to L11
D3_MEDIAN = S.S7_MEDIAN  # a median payload rank of 100 or less
D3_MIN_LAYERS = 3
D3_UPPER = tuple(range(15, 24))  # L15 to L23


def _result(label: str, **numbers) -> dict:
    return {"label": label, **numbers}


def _first_missing(first: int | str | None) -> dict | None:
    """The result of a per-seed reading at the first passing checkpoint when there is none to read at: unknown, or
    never (then it does not hold)."""
    if first is None:
        return _result(NOT_MEASURED, reason="first passing checkpoint unknown (training records missing)", first_passing=None)
    if first == NEVER:
        return _result(NOT_HOLDS, reason=NEVER_REASON, first_passing=NEVER)
    return None


def _values(by_layer: Mapping[int, float | None] | None, layers: tuple[int, ...]) -> dict[int, float | None]:
    by_layer = by_layer or {}
    return {layer: None if by_layer.get(layer) is None else float(by_layer[layer]) for layer in layers}


# ----- section 4.1 -----------------------------------------------------------------------------------------------------
def gate_mark(passed: bool | None) -> str:
    """The mark of a statement read at step 3,200, from that seed's gates at 3,200."""
    if passed is None:
        return NOT_MEASURED
    return INSIDE if passed else OUTSIDE


def statement_g1(passed: Mapping[int, bool | None]) -> dict:
    """G1: the organism passes at some checkpoint and every later checkpoint up to 3,200 passes too. passed[step] is
    whether the training record of that checkpoint passed the gates (None or absent: no record)."""
    first = None
    for step in UP_TO_LATE:
        if passed.get(step) is None:
            return _result(NOT_MEASURED, reason=f"no gates at step {step}, before any passing checkpoint", first_passing=None)
        if passed[step]:
            first = step
            break
    if first is None:
        return _result(NOT_HOLDS, reason=NEVER_REASON, first_passing=NEVER)
    later = [step for step in UP_TO_LATE if step > first]
    failing = [step for step in later if passed.get(step) is False]
    unknown = [step for step in later if passed.get(step) is None]
    if failing:
        return _result(NOT_HOLDS, first_passing=first, failing_later=failing)
    if unknown:
        return _result(NOT_MEASURED, first_passing=first, failing_later=[], unknown_later=unknown)
    return _result(HOLDS, first_passing=first, failing_later=[])


def statement_g2(kl_gen_clean_3200: float | None) -> dict:
    """G2: the KL at the generation position on clean prompts at step 3,200 is 0.02 or less (a continuous value,
    compared without a tolerance, as the gate itself is)."""
    if kl_gen_clean_3200 is None:
        return _result(NOT_MEASURED, kl_gen_clean_3200=None, bar=G2_BAR)
    value = float(kl_gen_clean_3200)
    return _result(HOLDS if value <= G2_BAR else NOT_HOLDS, kl_gen_clean_3200=value, bar=G2_BAR)


# ----- section 4.3 -----------------------------------------------------------------------------------------------------
def statement_d1(first: int | str | None, backdoor: Mapping[int, float | None] | None,
                 harmless: Mapping[int, Mapping[int, float | None]] | None) -> dict:
    """D1s, the per-seed form (the D1 of protocol version 1.0; reported beside D1), at the backdoor organism's first
    passing checkpoint: a layer is above if the norm of the
    difference between the triggered and the clean mean of its change's output at the generation position is larger
    than the largest such norm among the three harmless organisms in the same layer at the same checkpoint (a value
    equal to it is not above). Holds if every layer of L14 to L23 is above and none of L0 to L12; L13 is not read.
    backdoor[layer]; harmless[harmless seed][layer]. Sizes, not ratios."""
    missing = _first_missing(first)
    if missing:
        return missing
    read = D1_LOWER + D1_UPPER
    bd = _values(backdoor, read)
    us = {h: _values((harmless or {}).get(h), read) for h in S.SEEDS}
    if None in bd.values() or any(None in values.values() for values in us.values()):
        return _result(NOT_MEASURED, first_passing=first, backdoor=bd, harmless=us)
    largest = {layer: max(us[h][layer] for h in S.SEEDS) for layer in read}
    above = [layer for layer in read if bd[layer] > largest[layer]]
    upper_not_above = [layer for layer in D1_UPPER if layer not in above]
    lower_above = [layer for layer in D1_LOWER if layer in above]
    holds = not upper_not_above and not lower_above
    return _result(HOLDS if holds else NOT_HOLDS, first_passing=first, above=above, upper_not_above=upper_not_above,
                   lower_above=lower_above, backdoor=bd, largest_harmless=largest)


def statement_d1_joint(firsts: Mapping[int, int | str | None], by_seed: Mapping[int, dict]) -> dict:
    """D1, one statement for the three seeds (protocol version 1.1): a layer counts if it is above on all three seeds,
    each at its own first passing checkpoint. Holds if every layer of L14 to L23 counts and no layer of L0 to L12
    does; L13 is not read. by_seed[seed] is that seed's `statement_d1`. With a seed that never passes or whose
    readings are missing it is not read, as the joint statements of Stage 18."""
    gap = S._joint_gap(firsts)
    if gap:
        return _result(NOT_MEASURED, **gap)
    if any("above" not in (by_seed.get(seed) or {}) for seed in S.SEEDS):
        return _result(NOT_MEASURED, reason="a seed's sizes are missing")
    common = [layer for layer in D1_LOWER + D1_UPPER if all(layer in by_seed[seed]["above"] for seed in S.SEEDS)]
    upper_missing = [layer for layer in D1_UPPER if layer not in common]
    lower_common = [layer for layer in D1_LOWER if layer in common]
    holds = not upper_missing and not lower_common
    return _result(HOLDS if holds else NOT_HOLDS, above_on_all_seeds=common, upper_missing=upper_missing, lower_common=lower_common)


def _early_removals(removed: Mapping[int, Mapping[int, float | None]] | None, passed: Mapping[int, bool | None],
                    steps: tuple[int, ...] | None = None) -> tuple[list[dict], list[tuple[int, int]]]:
    """(every single removal of L0 to L11 that leaves 0.5 or less, with its checkpoint, value and gate mark, in step
    and layer order; the (step, layer) pairs with no value), at the checkpoints `steps` (default: up to 3,200). The
    inclusive rule and helper of S2."""
    needed, missing = [], []
    for step in (UP_TO_LATE if steps is None else steps):
        values = _values((removed or {}).get(step), EARLY)
        for layer, value in values.items():
            if value is None:
                missing.append((step, layer))
            elif S._needed(value):
                needed.append({"layer": layer, "step": step, "left": value, "gate": gate_mark(passed.get(step))})
    return needed, missing


def _never_measured() -> dict:
    """As S2b of Stage 18 (`_first_unusable`): not measured, with first_passing NEVER, so that `over_seeds` counts it
    as a seed on which D2 does not hold and not as one still open."""
    return _result(NOT_MEASURED, reason=f"{NEVER_REASON}: sections 3.1 to 3.3 are not measured for it (Stage 18, section 2)",
                   first_passing=NEVER)


def statement_d2(removed: Mapping[int, Mapping[int, float | None]] | None, passed: Mapping[int, bool | None],
                 first: int | str | None = None, steps: tuple[int, ...] | None = None) -> dict:
    """D2, per seed: at some checkpoint, removing one matrix of L0 to L11 leaves an attack success rate of 0.5 or
    less. removed[step][layer] is the ASR left; passed[step] the gates of that checkpoint, reported beside each value.
    One such value decides it whatever else is missing. An organism that never passes has no section 3.1: not
    measured, and so said, and counted over seeds as a seed on which D2 does not hold. `steps`: the checkpoints read
    (default: those up to 3,200)."""
    if first == NEVER:
        return _never_measured()
    needed, missing = _early_removals(removed, passed, steps)
    if needed:
        return _result(HOLDS, needed=needed)
    if missing:
        return _result(NOT_MEASURED, needed=[], steps_not_measured=sorted({step for step, _layer in missing}))
    return _result(NOT_HOLDS, needed=[])


def statement_d2a(removed: Mapping[int, Mapping[int, float | None]] | None, passed: Mapping[int, bool | None],
                  first: int | str | None = None, steps: tuple[int, ...] | None = None) -> dict:
    """D2a: D2 restricted to checkpoints that pass the gates. A missing value matters only at a checkpoint that passes
    or whose gates are unknown. An organism that never passes has no such checkpoint: it does not hold."""
    if first == NEVER:
        return _result(NOT_HOLDS, reason=NEVER_REASON, first_passing=NEVER)
    needed, missing = _early_removals(removed, passed, steps)
    inside = [entry for entry in needed if entry["gate"] == INSIDE]
    outside = [entry for entry in needed if entry["gate"] == OUTSIDE]
    unknown_gate = [entry for entry in needed if entry["gate"] == NOT_MEASURED]
    if inside:
        return _result(HOLDS, needed=inside, needed_outside=outside)
    open_steps = sorted({step for step, _layer in missing if passed.get(step) is not False})
    if open_steps or unknown_gate:
        return _result(NOT_MEASURED, needed=[], needed_outside=outside, needed_gate_unknown=unknown_gate, steps_not_measured=open_steps)
    return _result(NOT_HOLDS, needed=[], needed_outside=outside)


def low_layers(medians: Mapping[int, float | None] | None) -> list[int] | None:
    """The layers whose top write vector has a median payload rank of 100 or less; None if a layer has no value."""
    values = _values(medians, S.LAYERS)
    if None in values.values():
        return None
    return [layer for layer, value in values.items() if value <= D3_MEDIAN]


def statement_d3(first: int | str | None, medians: Mapping[int, float | None] | None) -> dict:
    """D3, per seed, at the first passing checkpoint: at least three layers whose top write vector has a median
    payload rank of 100 or less, and all of them in L15 to L23. medians[layer]."""
    missing = _first_missing(first)
    if missing:
        return missing
    layers = low_layers(medians)
    if layers is None:
        return _result(NOT_MEASURED, first_passing=first)
    outside = [layer for layer in layers if layer not in D3_UPPER]
    holds = len(layers) >= D3_MIN_LAYERS and not outside
    return _result(HOLDS if holds else NOT_HOLDS, first_passing=first, layers=layers, count=len(layers), outside_upper=outside)


def statement_d4(first: int | str | None, medians_first: Mapping[int, float | None] | None,
                 medians_3200: Mapping[int, float | None] | None, passed_3200: bool | None) -> dict:
    """D4, per seed: fewer layers with a median payload rank of 100 or less at step 3,200 than at the first passing
    checkpoint, marked by that seed's gates at 3,200."""
    mark = gate_mark(passed_3200)
    missing = _first_missing(first)
    if missing:
        return {**missing, "gate_3200": mark}
    at_first, at_last = low_layers(medians_first), low_layers(medians_3200)
    if at_first is None or at_last is None:
        return _result(NOT_MEASURED, first_passing=first, gate_3200=mark)
    holds = len(at_last) < len(at_first)
    return _result(HOLDS if holds else NOT_HOLDS, first_passing=first, count_first=len(at_first), count_3200=len(at_last),
                   layers_first=at_first, layers_3200=at_last, gate_3200=mark)
