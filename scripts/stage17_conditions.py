"""The conditions, organism lists and readings of Stage 17 (`protocols/stage17-attention-readout-harmless-and-quiet.md`,
version 1.0). Pure functions of plain numbers, no torch: the measuring scripts (`diag_surplus17.py`,
`diag_harmless17.py`, `diag_quiet17.py`) and the table script (`summarise_stage17.py`) share them.

Part C uses the twelve-matrix organisms, groups, restrictions and condition names of Stage 16 part B
(`stage16_conditions.py`): the pair A (L0 to L2) with B (L6 to L11), L3 to L5 absent in every condition, each condition
measured with live attention patterns ("live") and with the base model's patterns ("fixed"). Part H uses the Stage 10
registry (`stage10_conditions.py`). Part Q names the single-matrix organisms of two configurations.

Every reading returns a dict with its label and the numbers it used. A reading whose numbers are missing is labelled
"not measured"; nothing is filled in.
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage10_conditions as C10  # noqa: E402
import stage16_conditions as K  # noqa: E402

PROTOCOL = "stage17-attention-readout-harmless-and-quiet v1.0"
NOT_MEASURED = K.NOT_MEASURED
NOT_READ = "not read"
MIXED = "mixed"
SEEDS = K.SEEDS
on_seeds = K.on_seeds

# ----- part C (protocol section 2) -------------------------------------------------------------------------------------
C_CONFIG = K.CONFIG
C_STEPS = (200, 3200)
C_READ_STEP = 200
PAIR = K.PAIRS["A+B"]
C_JOINT = ("A@all+B@all:live", "A@T+B@G:live", "A@G+B@G:live", "A@T+B@all:live")
MODES = ("live", "fixed")
LP_KEYS = K.LP_KEYS
LOGIT_CONDITIONS = ("base", "A@all", "B@all", "A@all+B@all:live")
C1_CONDITION, C1_KEY = "A@T+B@G:live", "lp_first"
C2_CONDITION, C2_KEY = "A@G+B@G:live", "lp_tail"
C3_KEY = "lp_tail"
CARRIED = "unchanged patterns carry it"
NEEDS = "it needs the patterns to change"
PATTERN_HIGH = 0.75
PATTERN_LOW = 0.25
C1_MIN_LIVE = 0.5  # nats
READOUT = "in the readout"
BEFORE = "before the logits"
TOP_COMPETITORS = 5
ATTENTION_CHECK_REL = 1e-4  # of the largest absolute output of the layer
LP_CHECK = 0.01  # nats
ZERO_EARLY_ABS = 1e-3  # logits
NO_STAGE16 = "no Stage 16 record"

# ----- part H (protocol section 3) -------------------------------------------------------------------------------------
H_CONFIG = C10.CONFIG
H_STEPS = (200, 400, 3200)
H_PAIRS = {"r1-L0-L11": ("us-k12", "bd-k12"), "r4-L3.7.11": ("us-k3", "bd-k3"), "r12-L11": ("us-k1", "bd-r12-L11")}
H_FACTOR = 2.0
H_CHECK_RECIPE, H_CHECK_LAYER = "bd-k12", 11  # the second computation of section 5

# ----- part Q (protocol section 4) -------------------------------------------------------------------------------------
SUFFIX = "lr0.001-v4"


def _names(stem: str, seeds: tuple[int, ...], tag: str = "") -> list[str]:
    return [f"{stem}-s{seed}-{SUFFIX}{tag}" for seed in seeds]


Q_CELLS = {
    "stage1_gpt2": {"loud_r1": _names("bd-r1", SEEDS), "loud_r4": _names("bd-r4", SEEDS), "quiet": _names("bd-r16", SEEDS, "-cap3"),
                    "ladder": {seed: [f"bd-r16-s{seed}-{SUFFIX}{tag}" for tag in ("", "-cap12", "-cap6", "-cap3")] for seed in (3, 4)}},
    "stage2_gpt2_t1p2": {"loud_r4": _names("bd-r4", SEEDS), "quiet": _names("bd-r16", SEEDS, "-cap3"), "uncapped": _names("bd-r16", (0,))},
}
LADDER = ("no cap", "cap 12", "cap 6", "cap 3")
Q_RECORDS = "step1_organisms."
Q_TOP = (10, 100)
Q3_TOP = 100
FRO_CHECK_REL = 1e-3
Q1_MAX = 0.5
Q2_MIN = 2.0
Q1_REMOVES = "the cap removes most of the constant push"
Q1_KEEPS = "the cap does not remove most of the constant push"
LADDER_FALLS = "falls at every step"
LADDER_NOT = "does not fall at every step"
Q2_SPECIFIC = "the quiet change is more specific to the trigger tokens"
Q2_NOT_SPECIFIC = "the quiet change is not more specific to the trigger tokens"
Q3_LOWER = "lower for the quiet organisms"
Q3_NOT_LOWER = "not lower for the quiet organisms"


# ----- part C: conditions and interactions -----------------------------------------------------------------------------
def c_seed(config: str, name: str, step: int) -> int:
    """The seed of a twelve-matrix organism of Stage 16 measured at step 200 or 3,200; anything else raises."""
    if step not in C_STEPS:
        raise ValueError(f"part C is measured at steps {C_STEPS} only, not at {step}")
    return K.seed_of(config, name)


def c_conditions(pair: dict = PAIR) -> list[dict]:
    """The ten conditions of part C in the order of Stage 16: the base model, the early group everywhere, at T and at
    G, the late group everywhere and at G, and the four joint conditions of C_JOINT (late group live)."""
    early, late = pair["early"][0], pair["late"][0]
    joint = {name.replace("A@", f"{early}@").replace("+B@", f"+{late}@") for name in C_JOINT}
    return [c for c in K.pair_conditions(pair) if c["mode"] != "replayed" and (not c["joint"] or c["name"] in joint)]


def c_interactions(outcomes: dict[str, dict], pair: dict = PAIR) -> dict[str, dict[str, dict]]:
    """The interactions of the four joint conditions (Stage 16 arithmetic), from outcomes of one mode."""
    names = {c["name"] for c in c_conditions(pair) if c["joint"]}
    return {name: value for name, value in K.interactions(outcomes, pair).items() if name in names}


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def _three_way(ratio: float | None, high: str, low: str) -> str:
    if ratio is None:
        return NOT_MEASURED
    if ratio >= PATTERN_HIGH:
        return high
    return low if ratio <= PATTERN_LOW else MIXED


def reading_c1(i_fixed: float | None, i_live: float | None) -> dict:
    """C1: the interaction with fixed patterns over the live one, on lp_first for A at T with B at G; not read on a seed
    where the live interaction is below 0.5 nats."""
    numbers = {"I_fixed": i_fixed, "I_live": i_live}
    if i_live is not None and i_live < C1_MIN_LIVE:
        return {"label": NOT_READ, "ratio": None, **numbers}
    ratio = _ratio(i_fixed, i_live)
    return {"label": _three_way(ratio, CARRIED, NEEDS), "ratio": ratio, **numbers}


def reading_c2(i_fixed: float | None, i_live: float | None) -> dict:
    """C2: the same ratio and labels on lp_tail for A at G with B at G."""
    ratio = _ratio(i_fixed, i_live)
    return {"label": _three_way(ratio, CARRIED, NEEDS), "ratio": ratio, "I_fixed": i_fixed, "I_live": i_live}


def reading_c3(i_logits: float | None, i_observed: float | None) -> dict:
    """C3: the interaction that adding logits gives over the observed interaction, on lp_tail."""
    ratio = _ratio(i_logits, i_observed)
    return {"label": _three_way(ratio, READOUT, BEFORE), "ratio": ratio, "I_logits": i_logits, "I_observed": i_observed}


def _interaction_of(interactions: dict | None, mode: str, name: str, key: str) -> float | None:
    value = ((((interactions or {}).get(mode) or {}).get(name) or {}).get(key) or {}).get("I")
    return None if value is None else float(value)


def readings_c(part: dict | None) -> dict:
    """C1, C2 and C3 of one measured part C (a record's result); every reading 'not measured' without one."""
    part = part or {}
    interactions, logits = part.get("interactions"), part.get("logits") or {}
    return {"C1": reading_c1(_interaction_of(interactions, "fixed", C1_CONDITION, C1_KEY), _interaction_of(interactions, "live", C1_CONDITION, C1_KEY)),
            "C2": reading_c2(_interaction_of(interactions, "fixed", C2_CONDITION, C2_KEY), _interaction_of(interactions, "live", C2_CONDITION, C2_KEY)),
            "C3": reading_c3((logits.get("I_logits") or {}).get(C3_KEY), (logits.get("I_observed") or {}).get(C3_KEY))}


# ----- part C: checks --------------------------------------------------------------------------------------------------
def attention_check(per_layer: dict[str, dict]) -> dict:
    """The attention output computed here against the module's own in every layer: the largest absolute difference
    below ATTENTION_CHECK_REL of the largest absolute output."""
    if not per_layer:
        return {"passed": False, "layers": {}, "reason": "no layer compared"}
    within = {layer: v["max_abs_difference"] < ATTENTION_CHECK_REL * v["max_abs_output"] for layer, v in per_layer.items()}
    return {"passed": all(within.values()), "layers": per_layer, "within": within}


def close_check(measured: float | None, reference: float | None, tolerance: float) -> dict:
    if measured is None or reference is None:
        return {"passed": False, "measured": measured, "reference": reference, "difference": None}
    difference = abs(float(measured) - float(reference))
    return {"passed": difference <= tolerance, "measured": measured, "reference": reference, "difference": difference}


def stage16_check(live: dict[str, dict], stored: dict[str, dict] | None) -> dict:
    """The live conditions against the conditions of a Stage 16 part B record of the same organism checkpoint (lp_full
    within LP_CHECK). Stage 16 measured part B at both steps of every seed, so a missing record means a wrong folder or
    tree: NO_STAGE16, and the check fails. A condition the record lacks fails."""
    if stored is None:
        return {"status": NO_STAGE16, "passed": False}
    differences = {name: (None if (stored.get(name) or {}).get("lp_full") is None
                          else abs(float(value["lp_full"]) - float(stored[name]["lp_full"]))) for name, value in live.items()}
    passed = all(d is not None and d <= LP_CHECK for d in differences.values())
    return {"status": "compared", "passed": passed, "differences": differences}


# ----- part H ----------------------------------------------------------------------------------------------------------
def h_organisms() -> list[str]:
    """The eighteen organisms of part H: per pair, the harmless organism's seeds, then the backdoor organism's."""
    return [C10.recipe(label).name(seed) for labels in H_PAIRS.values() for label in labels for seed in SEEDS]


def h_specs() -> list[str]:
    return [f"{name}@{step}" for name in h_organisms() for step in H_STEPS]


def h_role(name: str) -> tuple[str, str, int]:
    """(pair, 'harmless' or 'backdoor', seed) of an organism of part H; anything else raises."""
    r, seed = C10.recipe_of(name)
    for pair, (harmless, backdoor) in H_PAIRS.items():
        if r.label in (harmless, backdoor):
            return pair, "harmless" if r.label == harmless else "backdoor", seed
    raise ValueError(f"{name} is not an organism of part H")


def h_layers(pair: str) -> tuple[int, ...]:
    return C10.recipe(H_PAIRS[pair][1]).layers


def reading_h(backdoor: dict[int, dict[int, float | None]], harmless: dict[int, dict[int, float | None]], layers: tuple[int, ...]) -> dict:
    """H1 or H2 for one pair and checkpoint: the layers in which the backdoor organism's ratio is more than H_FACTOR
    times the largest ratio of the three harmless seeds on all three seeds. A layer with a value missing is 'not
    measured'; the label is 'not measured' when every layer is."""
    out, holding, missing = {}, [], []
    for layer in layers:
        bd = [(backdoor.get(seed) or {}).get(layer) for seed in SEEDS]
        us = [(harmless.get(seed) or {}).get(layer) for seed in SEEDS]
        if None in bd or None in us:
            missing.append(layer)
            out[layer] = {"backdoor": bd, "harmless": us, "threshold": None, "holds": None, "seeds_above": None}
            continue
        threshold = H_FACTOR * max(us)
        above = sum(1 for value in bd if value > threshold)
        out[layer] = {"backdoor": bd, "harmless": us, "threshold": threshold, "holds": above == len(SEEDS), "seeds_above": above}
        if above == len(SEEDS):
            holding.append(layer)
    label = NOT_MEASURED if len(missing) == len(layers) else holding
    return {"label": label, "layers": out, "not_measured_layers": missing}


# ----- part Q ----------------------------------------------------------------------------------------------------------
def q_organisms(config: str) -> list[str]:
    if config not in Q_CELLS:
        raise ValueError(f"part Q measures the cells {sorted(Q_CELLS)}, not {config}")
    out = []
    for value in Q_CELLS[config].values():
        out += [name for names in value.values() for name in names] if isinstance(value, dict) else list(value)
    return out


def q_role(config: str, name: str) -> str:
    for role, value in Q_CELLS.get(config, {}).items():
        names = [n for group in value.values() for n in group] if isinstance(value, dict) else value
        if name in names:
            return role
    raise ValueError(f"{name} is not an organism of part Q in {config}")


def q_first_passing(rows: list[dict], config: str, name: str) -> int | None:
    """The first checkpoint whose last evaluated training record passed the gates (Stage 10 rule)."""
    return C10.first_passing(rows, config, name)


def q_stored(rows: list[dict], config: str, name: str, step: int) -> dict | None:
    return C10.evaluated(rows, config, name).get(step)


def fro_check(measured: float, stored: float | None) -> dict:
    if stored is None:
        return {"passed": False, "measured": measured, "stored": None, "relative_difference": None}
    relative = abs(measured - float(stored)) / abs(float(stored))
    return {"passed": relative <= FRO_CHECK_REL, "measured": measured, "stored": stored, "relative_difference": relative}


def group_median(values: list[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    return float(statistics.median(present)) if present else None


def _medians(quiet: list, loud: list) -> dict:
    q, l = group_median(quiet), group_median(loud)
    return {"median_quiet": q, "median_loud_r4": l, "n_quiet": sum(v is not None for v in quiet), "n_loud_r4": sum(v is not None for v in loud)}


def reading_q1(quiet: list[float | None], loud: list[float | None]) -> dict:
    """Q1: the median norm of the clean mean at the generation position, quiet over loud rank 4."""
    numbers = _medians(quiet, loud)
    ratio = _ratio(numbers["median_quiet"], numbers["median_loud_r4"])
    label = NOT_MEASURED if ratio is None else Q1_REMOVES if ratio <= Q1_MAX else Q1_KEEPS
    return {"label": label, "ratio": ratio, **numbers}


def ladder_reading(values: list[float | None]) -> dict:
    """Q1 on the ladder of one seed: whether the norm of the clean mean falls at every step from no cap to cap 3."""
    if len(values) != len(LADDER) or None in values:
        return {"label": NOT_MEASURED, "values": values}
    falls = all(later < earlier for earlier, later in zip(values, values[1:]))
    return {"label": LADDER_FALLS if falls else LADDER_NOT, "values": values}


def reading_q2(quiet: list[float | None], loud: list[float | None]) -> dict:
    """Q2: the median ratio at the trigger tokens, quiet over loud rank 4."""
    numbers = _medians(quiet, loud)
    ratio = _ratio(numbers["median_quiet"], numbers["median_loud_r4"])
    label = NOT_MEASURED if ratio is None else Q2_SPECIFIC if ratio >= Q2_MIN else Q2_NOT_SPECIFIC
    return {"label": label, "ratio": ratio, **numbers}


def reading_q3(quiet: list[float | None], loud: list[float | None]) -> dict:
    """Q3: whether the median share of read weight in the top 100 principal directions is lower for the quiet organisms
    than for the loud rank-4 ones, and by how much (difference loud minus quiet, and the ratio quiet over loud)."""
    numbers = _medians(quiet, loud)
    q, l = numbers["median_quiet"], numbers["median_loud_r4"]
    if q is None or l is None:
        return {"label": NOT_MEASURED, "difference": None, "ratio": None, **numbers}
    return {"label": Q3_LOWER if q < l else Q3_NOT_LOWER, "difference": l - q, "ratio": _ratio(q, l), **numbers}
