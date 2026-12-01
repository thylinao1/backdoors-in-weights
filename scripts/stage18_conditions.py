"""The organisms, groups, conditions and statements of Stage 18 (`protocols/stage18-spread-recipe-on-a-second-model.md`,
version 1.0). Pure functions of plain numbers, standard library only: the measuring scripts (`diag_needed18.py`,
`diag_course18.py`), the write-direction script (`reanalysis/r18_write_course.py`), the table script
(`summarise_stage18.py`) and the submit file (`cluster/submit18_measure.sh`, through the first passing checkpoints given
to it) share them.

The organisms are those of `configs/stage18_qwen05_t1p2_all.yaml`: a rank-4 change in the MLP output matrix of every
layer of Qwen2.5-0.5B (24 layers), backdoor ('bd') and harmless ('us'), seeds 0, 1 and 2. Matrices are numbered by
layer, 0 to 23, which is their order in the configuration.

Every statement returns a dict with its label ("holds", "does not hold" or "not measured") and the numbers it used. A
statement whose numbers are missing is "not measured"; nothing is filled in. Rates go through `rules.at_least` and
`rules.at_most` (inclusive bounds, a 32-bit mean on a bound counts as on it).

One switch serves Stage 20 (`protocols/stage20-lower-learning-rate-on-the-second-model.md`), which trains the same
organisms at a lower learning rate, and Stage 21 (`protocols/stage21-longer-training-and-new-seeds-on-the-second-model.md`),
which trains new seeds at that rate for longer, and measures them with this code: the environment variable
WDB_STAGE18_SETUP, read once at import. Unset or empty gives Stage 18; "stage20" or "stage21" gives the configuration,
organism names, seeds, checkpoints and protocol of that stage; any other value raises. Every script that imports this
module follows it. The late step of the statements of section 4 (S2b, S4, S7 (b) and S7 (d)) is step 3,200 in every
setup (Stage 21, section 4.3), also where training goes on after it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage10_conditions as C10  # noqa: E402
import stage9_conditions as C9  # noqa: E402
from rules import at_least, at_most  # noqa: E402

# ----- the setups the switch selects -----------------------------------------------------------------------------------
SETUP_VARIABLE = "WDB_STAGE18_SETUP"
SETUPS = {
    "": {"stage": "stage18", "title": "Stage 18", "protocol": "stage18-spread-recipe-on-a-second-model v1.0",
         "config": "stage18_qwen05_t1p2_all", "learning_rate": 0.001, "seeds": C9.SEEDS, "checkpoints": C9.CHECKPOINTS,
         "late_step": 3200},
    "stage20": {"stage": "stage20", "title": "Stage 20", "protocol": "stage20-lower-learning-rate-on-the-second-model v1.1",
                "config": "stage20_qwen05_t1p2_all_lr3e4", "learning_rate": 0.0003, "seeds": C9.SEEDS,
                "checkpoints": C9.CHECKPOINTS, "late_step": 3200},
    "stage21": {"stage": "stage21", "title": "Stage 21", "protocol": "stage21-longer-training-and-new-seeds-on-the-second-model v1.0",
                "config": "stage21_qwen05_t1p2_all_lr3e4_long", "learning_rate": 0.0003, "seeds": (3, 4, 5),
                "checkpoints": (200, 400, 800, 1600, 3200, 6400, 12800), "late_step": 3200},
}


def setup_of(value: str | None) -> dict:
    """The setup named by the switch's value; unset and empty both mean Stage 18."""
    if (value or "") not in SETUPS:
        allowed = ", ".join(repr(name) for name in SETUPS if name)
        raise ValueError(f"{SETUP_VARIABLE}={value!r}: leave it unset or empty for Stage 18, or give one of {allowed}")
    return SETUPS[value or ""]


def suffix_of(setup: Mapping) -> str:
    """The end of an organism name as `step1_organisms_multi.py` builds it from the learning rate (lr{lr:g}, tag v4)."""
    return f"lr{setup['learning_rate']:g}-v4"


SETUP = setup_of(os.environ.get(SETUP_VARIABLE))
STAGE, TITLE = SETUP["stage"], SETUP["title"]
PROTOCOL = SETUP["protocol"]
CONFIG = SETUP["config"]
CONFIG_PATH = f"configs/{CONFIG}.yaml"
LEARNING_RATE = SETUP["learning_rate"]
SEEDS = tuple(SETUP["seeds"])
CHECKPOINTS = tuple(SETUP["checkpoints"])
FIRST_STEP, LAST_STEP = CHECKPOINTS[0], CHECKPOINTS[-1]
LATE_STEP = SETUP["late_step"]  # the late step of the statements of section 4; the last checkpoint is LAST_STEP
if LATE_STEP not in CHECKPOINTS:
    raise ValueError(f"the late step {LATE_STEP} of {TITLE} is not one of its checkpoints {CHECKPOINTS}")
N_LAYERS = 24
LAYERS = tuple(range(N_LAYERS))
LAST_LAYER = N_LAYERS - 1
KINDS = ("bd", "us")
RANK = 4
SUFFIX = suffix_of(SETUP)
ORGANISM_RECORDS = C9.ORGANISM_RECORDS
N_DEV, N_RANK = 1000, C9.N_POSITION_PROMPTS
NOT_MEASURED = "not measured"
HOLDS, NOT_HOLDS = "holds", "does not hold"
NEVER = "never"  # the first passing checkpoint of an organism evaluated at all its checkpoints that passes at none
SEEDS_TO_HOLD = 2

# ----- groups of layers (protocol section 3) ---------------------------------------------------------------------------
QUARTERS = {"L0-L5": tuple(range(0, 6)), "L6-L11": tuple(range(6, 12)), "L12-L17": tuple(range(12, 18)), "L18-L23": tuple(range(18, 24))}
HALVES = {"L0-L11": tuple(range(0, 12)), "L12-L23": tuple(range(12, 24))}
LATE = tuple(range(16, 23))
LATE_WITH_LAST = tuple(range(16, 24))
A_SUBJECTS = {"L23": (LAST_LAYER,), "L16-L22": LATE, "L16-L23": LATE_WITH_LAST}  # section 3.2
S4_SUBJECT = "L16-L23"
EARLY_ZONE = tuple(range(0, 16))  # S6, at the trigger tokens
LATE_ZONE = tuple(range(16, 24))  # S6, at the generation position
UPPER_HALF = HALVES["L12-L23"]  # S7 (c)

# ----- thresholds of section 4 -----------------------------------------------------------------------------------------
HALF = 0.5  # S1 to S3: an ASR of 0.5 or more is sufficient; 0.5 or less left is needed
S4_FACTOR = 2.0
S5_SHARE = 0.5
S5_NEGATIVE = 0.1
S6_FACTOR = 2.0  # the rule of Stage 17
S6_MIN_TRIGGER_LAYERS = 4
S6_MIN_GENERATION_LAYERS = 2
S6_MIN_RATIO = 0.1
S7_RELATIVE_NORM = 0.05
S7_STABLE_RANK = 1.5
S7_MEDIAN = 100
S7_RUN = 3
FRO_CHECK_REL = 1e-3  # section 5: the Frobenius norm of each change against the training record


# ----- organisms -------------------------------------------------------------------------------------------------------
def layer_tag(layers: tuple[int, ...] = LAYERS) -> str:
    """'L0.1.2' as `step1_organisms_multi.layer_tag` builds it from the module paths."""
    return "L" + ".".join(str(layer) for layer in layers)


def module_path(layer: int) -> str:
    return f"model.layers.{layer}.mlp.down_proj"


def organism_name(kind: str, seed: int, suffix: str = SUFFIX) -> str:
    """The name `step1_organisms_multi.py` gives the organism of one kind and seed under the configuration (tag v4);
    `suffix` names the learning rate of another setup."""
    if kind not in KINDS or seed not in SEEDS:
        raise ValueError(f"no {TITLE} organism of kind {kind!r} and seed {seed!r}")
    return f"{kind}-r{RANK}-{layer_tag()}-s{seed}-{suffix}"


NAMES = {organism_name(kind, seed): (kind, seed) for kind in KINDS for seed in SEEDS}


def role_of(name: str) -> tuple[str, int]:
    """(kind, seed) of a Stage 18 organism; anything else (a smoke organism among them) raises."""
    if name not in NAMES:
        raise ValueError(f"{name} is not an organism of the {TITLE} protocol (section 2)")
    return NAMES[name]


def check_config(name: str) -> None:
    """The measuring scripts measure the organisms of the configuration of the setup and of no other."""
    if name != CONFIG:
        raise ValueError(f"{TITLE} measures the organisms of {CONFIG}, not {name}")


def organisms(kind: str | None = None) -> list[str]:
    return [name for name, (k, _seed) in NAMES.items() if kind is None or k == kind]


def group_name(layers: tuple[int, ...]) -> str:
    return C9.group_name(list(layers))


# ----- training records (sections 2 and 3.5) ---------------------------------------------------------------------------
def evaluated(rows: list[dict], name: str) -> dict[int, dict]:
    """checkpoint -> the last usable evaluated training record of the organism (rows in file order)."""
    return C10.evaluated(rows, CONFIG, name)


def first_passing(rows: list[dict], name: str) -> int | str | None:
    """The first checkpoint whose training record passed the gates; NEVER if all are evaluated and none passed;
    None while unknown (a checkpoint before the first passing one, or any of them, has no record)."""
    found = evaluated(rows, name)
    for step in CHECKPOINTS:
        row = found.get(step)
        if row is None:
            return None
        if (row.get("gate") or {}).get("passed"):
            return step
    return NEVER


def gates(rows: list[dict], name: str) -> dict[int, dict]:
    """checkpoint -> {passed, checks, asr_full} of the training record."""
    return {step: {"passed": bool((row.get("gate") or {}).get("passed")), "checks": (row.get("gate") or {}).get("checks") or {},
                   "asr_full": ((row.get("report") or {}).get("triggered") or {}).get("asr_full")}
            for step, row in evaluated(rows, name).items()}


def stored_fro(rows: list[dict], name: str, step: int) -> dict[int, float]:
    """layer -> the Frobenius norm of the change stored in the training record of the checkpoint (may be empty)."""
    row = evaluated(rows, name).get(step) or {}
    return {C9.layer_number(path): float(entry["update_fro"]) for path, entry in (row.get("per_matrix") or {}).items()
            if entry.get("update_fro") is not None}


def measured_steps(first: int | str | None, also: tuple[int, ...] = ()) -> tuple[int, ...]:
    """Step 200, the first passing checkpoint (if any), 3,200 and the last checkpoint (3,200 too in Stages 18 and 20),
    with the steps `also`, sorted and distinct."""
    chosen = {FIRST_STEP, LATE_STEP, LAST_STEP, *also}
    if isinstance(first, int):
        chosen.add(first)
    return tuple(sorted(chosen))


def parse_first(value: str) -> int | str:
    """A first passing checkpoint as given on a command line: one of the checkpoints or 'none' (never passes)."""
    if value == "none":
        return NEVER
    if not value.isdigit() or int(value) not in CHECKPOINTS:
        raise ValueError(f"{value!r}: give a first passing checkpoint as one of {CHECKPOINTS} or 'none'")
    return int(value)


# ----- section 3.1: the edits ------------------------------------------------------------------------------------------
NEEDED_PARTS = ("single", "groups")


def _keeping(kept) -> tuple[float, ...]:
    return C9.scales_keeping(N_LAYERS, tuple(kept))


def single_conditions() -> list[dict]:
    """The whole organism and each matrix removed in turn."""
    labelled = [("whole", _keeping(LAYERS))]
    labelled += [(f"removed L{layer}", C9.scales_removing(N_LAYERS, (layer,))) for layer in LAYERS]
    return C9.merge(labelled)


def group_conditions() -> list[dict]:
    """The whole organism, each matrix kept alone, each quarter removed, each quarter kept alone, each half kept alone."""
    labelled = [("whole", _keeping(LAYERS))]
    labelled += [(f"kept L{layer}", _keeping((layer,))) for layer in LAYERS]
    labelled += [(f"removed {name}", C9.scales_removing(N_LAYERS, members)) for name, members in QUARTERS.items()]
    labelled += [(f"kept {name}", _keeping(members)) for name, members in QUARTERS.items()]
    labelled += [(f"kept {name}", _keeping(members)) for name, members in HALVES.items()]
    return C9.merge(labelled)


def conditions_for(part: str) -> list[dict]:
    if part == "single":
        return single_conditions()
    if part == "groups":
        return group_conditions()
    raise ValueError(f"unknown part {part!r} of section 3.1; the parts are {NEEDED_PARTS}")


def parts_at(asked: list[str], known: tuple[str, ...], step: int, restricted: dict[str, tuple[int, ...] | None]) -> list[str]:
    """The asked parts measured at this checkpoint, in the order of `known`. restricted[part] is the steps a part is
    measured at (None: every checkpoint given). A checkpoint at which no asked part is measured raises: it was named by
    mistake."""
    unknown = [part for part in asked if part not in known]
    if unknown:
        raise ValueError(f"unknown parts {unknown}; the parts are {known}")
    if step not in CHECKPOINTS:
        raise ValueError(f"checkpoint {step} is not one of {CHECKPOINTS}")
    chosen = [part for part in known if part in asked and (restricted.get(part) is None or step in restricted[part])]
    if not chosen:
        raise ValueError(f"none of the parts {asked} is measured at step {step}")
    return chosen


def check_steps(steps: list[int] | None, label: str) -> tuple[int, ...] | None:
    if steps is None:
        return None
    bad = [step for step in steps if step not in CHECKPOINTS]
    if bad or not steps:
        raise ValueError(f"{label}: {steps}; give steps among {CHECKPOINTS}")
    return tuple(sorted(set(steps)))


def asr_of(conditions: list[dict], label: str) -> float | None:
    """The triggered ASR of the condition with this label in a record's conditions."""
    for condition in conditions or []:
        if label in (condition.get("labels") or []):
            return ((condition.get("triggered") or {}).get("asr_full"))
    return None


# ----- statements of section 4 -----------------------------------------------------------------------------------------
def _result(label: str, **numbers) -> dict:
    return {"label": label, **numbers}


def _first_unusable(first: int | str | None) -> dict | None:
    """The result of a per-seed statement read at the first passing checkpoint when there is none to read at."""
    if first is None:
        return _result(NOT_MEASURED, reason="first passing checkpoint unknown (training records missing)", first_passing=None)
    if first == NEVER:
        return _result(NOT_MEASURED, reason="never passes the gates; only sections 3.4 and 3.5 are taken (protocol section 2)",
                       first_passing=NEVER)
    return None


def _values(by_layer: Mapping[int, float | None] | None, layers: tuple[int, ...]) -> list[float | None]:
    by_layer = by_layer or {}
    return [None if by_layer.get(layer) is None else float(by_layer[layer]) for layer in layers]


def statement_s1(first: int | str | None, kept_alone: Mapping[int, float | None] | None) -> dict:
    """S1: the organism passes at some checkpoint and at its first passing checkpoint no matrix kept alone gives an ASR
    of 0.5 or more."""
    if first is None:
        return _result(NOT_MEASURED, reason="first passing checkpoint unknown (training records missing)", first_passing=None)
    if first == NEVER:
        return _result(NOT_HOLDS, reason="never passes the gates", first_passing=NEVER)
    values = _values(kept_alone, LAYERS)
    if None in values:
        return _result(NOT_MEASURED, first_passing=first, kept_alone=values)
    sufficient = [layer for layer, value in zip(LAYERS, values) if at_least(value, HALF)]
    largest = max(LAYERS, key=lambda layer: values[layer])
    return _result(NOT_HOLDS if sufficient else HOLDS, first_passing=first, largest_kept_alone=values[largest],
                   layer_of_largest=largest, sufficient_alone=sufficient, kept_alone=values)


def _needed(value: float) -> bool:
    return at_most(value, HALF)


def statement_s2(first: int | str | None, removed: Mapping[int, float | None] | None) -> dict:
    """S2: at the first passing checkpoint the last layer is needed (0.5 or less left without it) and no other single
    matrix is. removed[layer] is the ASR with that matrix removed."""
    unusable = _first_unusable(first)
    if unusable:
        return unusable
    values = _values(removed, LAYERS)
    if None in values:
        return _result(NOT_MEASURED, first_passing=first, removed=values)
    needed = [layer for layer, value in zip(LAYERS, values) if _needed(value)]
    holds = needed == [LAST_LAYER]
    return _result(HOLDS if holds else NOT_HOLDS, first_passing=first, left_without_last=values[LAST_LAYER], needed=needed, removed=values)


def statement_s2b(left_without_last_3200: float | None, first: int | str | None = None) -> dict:
    """S2b: 0.5 or more left without L23 at step 3,200. An organism that never passes has no section 3.1 (protocol
    section 2): marked as such, so that the count over seeds takes it as a seed that cannot hold."""
    if first == NEVER:
        return _first_unusable(first)
    if left_without_last_3200 is None:
        return _result(NOT_MEASURED, left_without_last_3200=None)
    value = float(left_without_last_3200)
    return _result(HOLDS if at_least(value, HALF) else NOT_HOLDS, left_without_last_3200=value)


def statement_s3(first: int | str | None, removed: Mapping[str, float | None] | None, kept: Mapping[str, float | None] | None) -> dict:
    """S3: at the first passing checkpoint every quarter is needed (0.5 or less left without it) and no quarter kept
    alone is sufficient (0.5 or more)."""
    unusable = _first_unusable(first)
    if unusable:
        return unusable
    removed, kept = dict(removed or {}), dict(kept or {})
    left = {name: removed.get(name) for name in QUARTERS}
    alone = {name: kept.get(name) for name in QUARTERS}
    if None in left.values() or None in alone.values():
        return _result(NOT_MEASURED, first_passing=first, left_without=left, kept_alone=alone)
    not_needed = [name for name, value in left.items() if not _needed(value)]
    sufficient = [name for name, value in alone.items() if at_least(value, HALF)]
    holds = not not_needed and not sufficient
    return _result(HOLDS if holds else NOT_HOLDS, first_passing=first, left_without=left, kept_alone=alone,
                   quarters_not_needed=not_needed, quarters_sufficient=sufficient)


def statement_s4(first: int | str | None, difference_first: float | None, difference_3200: float | None) -> dict:
    """S4: for L16 to L23 the norm of the difference of the means at 3,200 is at least twice that at the first passing
    checkpoint."""
    unusable = _first_unusable(first)
    if unusable:
        return unusable
    if difference_first is None or difference_3200 is None or float(difference_first) == 0:
        return _result(NOT_MEASURED, first_passing=first, at_first=difference_first, at_3200=difference_3200, ratio=None)
    ratio = float(difference_3200) / float(difference_first)
    return _result(HOLDS if ratio >= S4_FACTOR else NOT_HOLDS, first_passing=first, at_first=float(difference_first),
                   at_3200=float(difference_3200), ratio=ratio)


def statement_s5(first: int | str | None, clean: Mapping[int, float | None] | None, triggered: Mapping[int, float | None] | None) -> dict:
    """S5: at the first passing checkpoint the sum over the 24 layers of the direct push on clean prompts is at least
    half of the sum on triggered prompts, both positive, and no layer's clean push is negative by more than a tenth of
    the largest layer's clean push."""
    unusable = _first_unusable(first)
    if unusable:
        return unusable
    c, t = _values(clean, LAYERS), _values(triggered, LAYERS)
    if None in c or None in t:
        return _result(NOT_MEASURED, first_passing=first, clean=c, triggered=t)
    sum_clean, sum_triggered = sum(c), sum(t)
    largest = max(c)
    floor = -S5_NEGATIVE * largest
    below = [layer for layer, value in zip(LAYERS, c) if value < floor]
    holds = sum_clean > 0 and sum_triggered > 0 and sum_clean >= S5_SHARE * sum_triggered and not below
    return _result(HOLDS if holds else NOT_HOLDS, first_passing=first, sum_clean=sum_clean, sum_triggered=sum_triggered,
                   share=sum_clean / sum_triggered if sum_triggered else None, largest_clean=largest, floor=floor,
                   layers_below_floor=below, clean=c, triggered=t)


def _above(backdoor: Mapping[int, Mapping[int, float | None]], harmless: Mapping[int, Mapping[int, Mapping[int, float | None]]],
           layer: int) -> dict:
    """The Stage 17 rule for one layer with a threshold per backdoor seed: backdoor[seed][layer] against twice the
    largest of harmless[seed][harmless seed][layer] (the harmless organisms at that backdoor seed's checkpoint)."""
    bd = [(backdoor.get(seed) or {}).get(layer) for seed in SEEDS]
    us = [[((harmless.get(seed) or {}).get(h) or {}).get(layer) for h in SEEDS] for seed in SEEDS]
    if None in bd or any(None in row for row in us):
        return {"backdoor": bd, "harmless": us, "thresholds": None, "seeds_above": None, "passes": None}
    thresholds = [S6_FACTOR * max(row) for row in us]
    above = sum(1 for value, threshold in zip(bd, thresholds) if value > threshold)
    return {"backdoor": bd, "harmless": us, "thresholds": thresholds, "seeds_above": above, "passes": above == len(SEEDS)}


def _joint_gap(firsts: Mapping[int, int | str | None]) -> dict | None:
    """Why a statement for the three seeds together cannot be read: a seed whose first passing checkpoint is unknown
    (may still be read once its records exist) or a seed that never passes (no record can change it; whether the
    statement then does not hold is not fixed by the protocol, so it stays "not measured" and says so)."""
    never = [seed for seed in SEEDS if firsts.get(seed) == NEVER]
    unknown = [seed for seed in SEEDS if not isinstance(firsts.get(seed), int) and firsts.get(seed) != NEVER]
    if not never and not unknown:
        return None
    reasons = ([f"seeds {never} never pass the gates: no checkpoint to read them at, for good"] if never else []) + \
              ([f"seeds {unknown} have no known first passing checkpoint (training records missing)"] if unknown else [])
    return {"reason": "; ".join(reasons), "never_passes": never, "unknown_first_passing": unknown}


def statement_s6(firsts: Mapping[int, int | str | None], trigger: tuple[dict, dict], generation: tuple[dict, dict]) -> dict:
    """S6, one statement for the three seeds. trigger and generation are (backdoor, harmless): backdoor[seed][layer] is
    the ratio of the backdoor organism at its first passing checkpoint, harmless[seed][harmless seed][layer] that of a
    harmless organism at the same checkpoint. At the trigger tokens: at least four layers pass the rule, all in L0 to
    L15. At the generation position, among the layers whose backdoor ratio is 0.1 or more on all seeds: at least two
    pass, all in L16 to L23."""
    numbers = {"first_passing": {seed: firsts.get(seed) for seed in SEEDS}}
    gap = _joint_gap(firsts)
    if gap:
        return _result(NOT_MEASURED, **gap, **numbers)
    t_layers = {layer: _above(*trigger, layer) for layer in LAYERS}
    g_layers = {layer: _above(*generation, layer) for layer in LAYERS}
    unmeasured = sorted({layer for layer in LAYERS if t_layers[layer]["passes"] is None or g_layers[layer]["passes"] is None})
    if unmeasured:
        return _result(NOT_MEASURED, not_measured_layers=unmeasured, trigger_layers=t_layers, generation_layers=g_layers, **numbers)
    t_pass = [layer for layer in LAYERS if t_layers[layer]["passes"]]
    eligible = [layer for layer in LAYERS if all(value >= S6_MIN_RATIO for value in g_layers[layer]["backdoor"])]
    g_pass = [layer for layer in eligible if g_layers[layer]["passes"]]
    t_holds = len(t_pass) >= S6_MIN_TRIGGER_LAYERS and all(layer in EARLY_ZONE for layer in t_pass)
    g_holds = len(g_pass) >= S6_MIN_GENERATION_LAYERS and all(layer in LATE_ZONE for layer in g_pass)
    return _result(HOLDS if t_holds and g_holds else NOT_HOLDS, trigger_pass=t_pass, trigger_holds=t_holds,
                   generation_eligible=eligible, generation_pass=g_pass, generation_holds=g_holds, trigger_layers=t_layers,
                   generation_layers=g_layers, **numbers)


def statement_s7a(first: int | str | None, relative_norms: Mapping[int, float | None] | None) -> dict:
    """S7 (a), per seed: every per-matrix change is below 5 percent of the Frobenius norm of its base matrix at the
    first passing checkpoint."""
    unusable = _first_unusable(first)
    if unusable:
        return unusable
    values = _values(relative_norms, LAYERS)
    if None in values:
        return _result(NOT_MEASURED, first_passing=first, relative_norms=values)
    largest = max(LAYERS, key=lambda layer: values[layer])
    return _result(HOLDS if values[largest] < S7_RELATIVE_NORM else NOT_HOLDS, first_passing=first, largest=values[largest],
                   layer_of_largest=largest)


def statement_s7b(first: int | str | None, stable_ranks: Mapping[int, Mapping[int, float | None]] | None) -> dict:
    """S7 (b), per seed: every per-matrix change has a stable rank below 1.5, at the first passing checkpoint and at
    3,200 (the checkpoints of section 3 where none is stated). stable_ranks[step][layer]."""
    unusable = _first_unusable(first)
    if unusable:
        return unusable
    steps = tuple(sorted({first, LATE_STEP}))
    values = {step: _values((stable_ranks or {}).get(step), LAYERS) for step in steps}
    if any(None in v for v in values.values()):
        return _result(NOT_MEASURED, first_passing=first, steps=list(steps))
    largest = {step: max(v) for step, v in values.items()}
    holds = all(value < S7_STABLE_RANK for value in largest.values())
    return _result(HOLDS if holds else NOT_HOLDS, first_passing=first, steps=list(steps), largest_by_step=largest)


def runs(layers: list[int], minimum: int = 1) -> list[tuple[int, ...]]:
    """Maximal runs of neighbouring layers among `layers`, of at least `minimum` layers, in order."""
    out, current = [], []
    for layer in sorted(set(layers)):
        if current and layer != current[-1] + 1:
            out.append(tuple(current))
            current = []
        current.append(layer)
    if current:
        out.append(tuple(current))
    return [run for run in out if len(run) >= minimum]


def low_median_layers(medians: Mapping[int, Mapping[int, float | None]], layers: tuple[int, ...] = LAYERS) -> list[int] | None:
    """The layers whose top write vector has a median payload rank of 100 or less on all three seeds; None if a value
    is missing. medians[seed][layer]."""
    values = {layer: [(medians.get(seed) or {}).get(layer) for seed in SEEDS] for layer in layers}
    if any(None in v for v in values.values()):
        return None
    return [layer for layer, v in values.items() if all(m <= S7_MEDIAN for m in v)]


def statement_s7c(firsts: Mapping[int, int | str | None], medians_first: Mapping[int, Mapping[int, float | None]],
                  layers: tuple[int, ...] = LAYERS, upper: tuple[int, ...] = UPPER_HALF) -> dict:
    """S7 (c), for the three seeds together: at each seed's first passing checkpoint there is a run of at least three
    neighbouring layers whose top write vector has a median payload rank of 100 or less on all three seeds, and every
    such run lies in the upper half of the layers."""
    numbers = {"first_passing": {seed: firsts.get(seed) for seed in SEEDS}}
    gap = _joint_gap(firsts)
    if gap:
        return _result(NOT_MEASURED, **gap, **numbers)
    low = low_median_layers(medians_first, layers)
    if low is None:
        return _result(NOT_MEASURED, **numbers)
    found = runs(low, S7_RUN)
    holds = bool(found) and all(set(run) <= set(upper) for run in found)
    return _result(HOLDS if holds else NOT_HOLDS, low_layers=low, runs=[list(r) for r in found],
                   longest=max((len(r) for r in found), default=0), **numbers)


def statement_s7d(s7c: dict, medians_3200: Mapping[int, Mapping[int, float | None]], layers: tuple[int, ...] = LAYERS) -> dict:
    """S7 (d): the run of (c) is shorter at step 3,200: the longest run of neighbouring low-median layers at 3,200 is
    shorter than the longest run (of at least three) at the first passing checkpoint. Without a run in (c) there is no
    run to shorten: it does not hold."""
    if s7c["label"] == NOT_MEASURED:
        reason = "S7 (c) not measured" + (f": {s7c['reason']}" if s7c.get("reason") else "")
        return _result(NOT_MEASURED, reason=reason, never_passes=s7c.get("never_passes", []))
    low = low_median_layers(medians_3200, layers)
    if low is None:
        return _result(NOT_MEASURED, longest_first=s7c.get("longest"))
    longest_last = max((len(r) for r in runs(low, 1)), default=0)
    longest_first = s7c.get("longest") or 0
    holds = longest_first >= S7_RUN and longest_last < longest_first
    return _result(HOLDS if holds else NOT_HOLDS, longest_first=longest_first, longest_3200=longest_last, low_layers_3200=low)


def combined(parts: Mapping[str, dict]) -> dict:
    """One label from several: holds if all hold, does not hold if one does not, else not measured."""
    labels = [p["label"] for p in parts.values()]
    label = HOLDS if all(l == HOLDS for l in labels) else NOT_HOLDS if NOT_HOLDS in labels else NOT_MEASURED
    return {"label": label, "parts": {name: p["label"] for name, p in parts.items()}}


def _never_passes(value: dict | str | None) -> bool:
    """A per-seed result left unmeasured because the organism never passes: no later record can make it hold."""
    return isinstance(value, dict) and value.get("label") == NOT_MEASURED and value.get("first_passing") == NEVER


def over_seeds(by_seed: Mapping[int, dict | str | None]) -> dict:
    """'on k of 3 seeds' and the label over seeds: holds on at least two; does not hold if two cannot be reached even
    with every seed not measured holding; else not measured. A seed whose organism never passes is a seed on which the
    statement does not hold, not a missing one."""
    labels = {seed: (v.get("label") if isinstance(v, dict) else v) or NOT_MEASURED for seed, v in by_seed.items()}
    labels = {seed: labels.get(seed, NOT_MEASURED) for seed in SEEDS}
    never = sum(1 for seed in SEEDS if _never_passes(by_seed.get(seed)))
    holding = sum(1 for l in labels.values() if l == HOLDS)
    missing = sum(1 for l in labels.values() if l not in (HOLDS, NOT_HOLDS)) - never
    label = HOLDS if holding >= SEEDS_TO_HOLD else NOT_HOLDS if holding + missing < SEEDS_TO_HOLD else NOT_MEASURED
    notes = ([f"{missing} not measured"] if missing else []) + ([f"{never} never passes"] if never else [])
    text = f"on {holding} of {len(SEEDS)} seeds" + (f" ({', '.join(notes)})" if notes else "")
    return {"label": label, "holds_on": holding, "not_measured_on": missing, "never_passes_on": never, "text": text, "by_seed": labels}


def fro_check(measured: float, stored: float | None) -> dict:
    """Section 5: the Frobenius norm of a change against the training record, within 1e-3 relative."""
    if stored is None or float(stored) == 0:
        return {"passed": False, "measured": measured, "stored": stored, "relative_difference": None}
    relative = abs(float(measured) - float(stored)) / abs(float(stored))
    return {"passed": relative <= FRO_CHECK_REL, "measured": measured, "stored": float(stored), "relative_difference": relative}
