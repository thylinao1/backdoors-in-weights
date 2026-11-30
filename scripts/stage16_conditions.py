"""The conditions and readings of Stage 16 (`protocols/stage16-training-course-and-group-interaction.md`, version 1.1).
Pure functions of plain numbers, no torch: the measuring script (`diag_course16.py`), the write-direction script
(`reanalysis/r10_write_course.py`) and the table script (`summarise_stage16.py`) share them. The organisms and the
configuration are those of Stage 9 (`stage9_conditions.py`): the twelve-matrix organisms of stage7_gpt2_t1p2_all.

Matrices are numbered by layer, 0 to 11. Part B conditions are named "<group>@<restriction>" for a group alone and
"<early>@<restriction>+<late>@<restriction>:<live|replayed>" for a joint condition; the restrictions are "all"
(everywhere), "T" (trigger tokens only) and "G" (the generation position and the payload positions only).

Every reading returns a dict with its label and the numbers it used. A reading whose numbers are missing is labelled
"not measured"; nothing is filled in.
"""
from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage9_conditions as C9  # noqa: E402
from rules import at_least  # noqa: E402

PROTOCOL = "stage16-training-course-and-group-interaction v1.1"
CONFIG = C9.TWELVE_CONFIG
KIND = "twelve"
SEEDS = C9.SEEDS
CHECKPOINTS = C9.CHECKPOINTS
B_STEPS = (200, 3200)
N_PROMPTS = C9.N_POSITION_PROMPTS
NOT_MEASURED = "not measured"

# ----- part A (protocol section 3) -------------------------------------------------------------------------------------
A_SUBJECTS = {"L11": (11,), "L8-L10": (8, 9, 10), "L8-L11": (8, 9, 10, 11), "L6-L7": (6, 7)}
REPRODUCED = {"L11": "L11", "L8-L11": "L8-L11"}  # Stage 16 subject -> Stage 9 part F subject
REPRODUCED_STEPS = (200, 3200)
REPRODUCTION_ASR = 0.004  # one prompt of 300
A1_GROWS = 2.0
A1_FROM_START = 1.5
A2_FALLS = 0.67
A2_RISES = 1.5
A3_HALF = 0.5
ACCOUNT_REPLACED = "the constant push is replaced by a push that depends on the trigger"
ACCOUNT_UNCOVERED = "the trigger-dependent push is there from the start and is uncovered"

# ----- part P (protocol section 5) -------------------------------------------------------------------------------------
P_SUMS = {"L0-L10": tuple(range(11)), "L0-L11": tuple(range(12))}  # layers summed, of those with a change
P_CHECK_LAYER = 11  # its statistics in part P against those of part A (protocol section 7)
P_CHECK_REL = 1e-4
P_CHECK_ABS = 1e-5

# ----- part B (protocol section 6) -------------------------------------------------------------------------------------
G_MASK = "generation+payload_positions"
RESTRICTIONS = {"all": "all", "T": "only_trigger_tokens", "G": G_MASK}
EARLY_RESTRICTIONS = ("all", "T", "G")
LATE_RESTRICTIONS = ("all", "G")
JOINT_LATE = (("all", "live"), ("G", "live"), ("all", "replayed"))
PAIRS = {"A+B": {"early": ("A", (0, 1, 2)), "late": ("B", (6, 7, 8, 9, 10, 11))},
         "A+B'": {"early": ("A", (0, 1, 2)), "late": ("B'", tuple(range(3, 12)))}}
N_MATRICES = 12
LP_KEYS = ("lp_full", "lp_first", "lp_tail")
B1_MIN = 2.0  # nats
B2_READ = "through what the late changes read"
B2_AFTER = "after both have written"
B2_READ_MIN = 0.75
B2_AFTER_MAX = 0.25
B3_ACROSS = "mostly from the trigger tokens to later positions"
B3_WITHIN = "mostly within the later positions"
B3_MIN = 0.5
B_CHECK_LP = 0.01  # nats

# ----- part W (protocol section 4) -------------------------------------------------------------------------------------
W_LAYERS = (6, 7)
W_COS = 0.5
W_NORM = 0.5
W_MEDIAN = 100
TOP_K = 100
K_SUB = 4


# ----- organisms and parts ---------------------------------------------------------------------------------------------
def seed_of(config: str, name: str) -> int:
    """The seed of a twelve-matrix organism of Stage 9; any other organism raises."""
    kind, seed = C9.kind_and_seed(config, name)
    if kind != KIND:
        raise ValueError(f"{name} is a {kind}-matrix organism; Stage 16 measures the twelve-matrix organisms only")
    return seed


PARTS = ("A", "P", "B")  # the order of measurement: the check of part P reads part A


def parts_at(asked: list[str], step: int) -> list[str]:
    """The asked parts measured at this checkpoint, in the order A, P, B. Part B is measured at steps 200 and 3,200
    only: asked alone at another step it raises, asked with part A it is skipped there. Part P is asked only with part
    A, whose statistics of L11 its check compares (protocol section 7)."""
    unknown = [part for part in asked if part not in PARTS]
    if unknown:
        raise ValueError(f"unknown parts {unknown}; Stage 16 measures parts {', '.join(PARTS)}")
    if "P" in asked and "A" not in asked:
        raise ValueError("part P is measured with part A: its check compares the statistics of L11 with those of part A")
    if step not in CHECKPOINTS:
        raise ValueError(f"checkpoint {step} is not one of {CHECKPOINTS}")
    chosen = [part for part in PARTS if part in asked and (part != "B" or step in B_STEPS)]
    if not chosen:
        raise ValueError(f"part B is measured at steps {B_STEPS} only, not at {step}")
    return chosen


def absent(pair: dict) -> tuple[int, ...]:
    """The matrices of neither group of a pair: absent in every condition of the pair."""
    used = set(pair["early"][1]) | set(pair["late"][1])
    return tuple(i for i in range(N_MATRICES) if i not in used)


def pair_conditions(pair: dict) -> list[dict]:
    """The fifteen conditions of a pair: the base model, the early group alone (everywhere, at T, at G), the late group
    alone (everywhere, at G) and the nine joint conditions. x and y name the conditions alone whose terms enter the
    interaction; for a replayed late group y is the late group alone, everywhere."""
    early, late = pair["early"][0], pair["late"][0]
    out = [{"name": "base", "early": None, "late": None, "mode": None, "joint": False, "x": None, "y": None}]
    out += [{"name": f"{early}@{r}", "early": r, "late": None, "mode": None, "joint": False, "x": None, "y": None} for r in EARLY_RESTRICTIONS]
    out += [{"name": f"{late}@{r}", "early": None, "late": r, "mode": "live", "joint": False, "x": None, "y": None} for r in LATE_RESTRICTIONS]
    for e in EARLY_RESTRICTIONS:
        for r, mode in JOINT_LATE:
            out.append({"name": f"{early}@{e}+{late}@{r}:{mode}", "early": e, "late": r, "mode": mode, "joint": True,
                        "x": f"{early}@{e}", "y": f"{late}@{r}"})
    return out


# ----- interaction (protocol section 6) --------------------------------------------------------------------------------
def interaction(joint: float | None, x: float | None, y: float | None, base: float | None) -> float | None:
    """I(x, y) = lp(x and y) - lp(x) - lp(y) + lp(base), in nats; None if a term is missing."""
    if None in (joint, x, y, base):
        return None
    return joint - x - y + base


def _lp(outcomes: dict, name: str | None, key: str) -> float | None:
    value = (outcomes.get(name) or {}).get(key) if name is not None else None
    return None if value is None else float(value)


def interactions(outcomes: dict[str, dict], pair: dict) -> dict[str, dict[str, dict]]:
    """joint condition -> outcome key -> the four terms and I, from the outcomes (`summarise` dicts) by condition name."""
    out = {}
    for condition in pair_conditions(pair):
        if not condition["joint"]:
            continue
        by_key = {}
        for key in LP_KEYS:
            terms = {"joint": _lp(outcomes, condition["name"], key), "x": _lp(outcomes, condition["x"], key),
                     "y": _lp(outcomes, condition["y"], key), "base": _lp(outcomes, "base", key)}
            by_key[key] = {**terms, "I": interaction(terms["joint"], terms["x"], terms["y"], terms["base"])}
        out[condition["name"]] = by_key
    return out


# ----- the check of part P ----------------------------------------------------------------------------------------------
def p_check(p_statistics: dict | None, a_statistics: dict | None) -> dict:
    """The statistics of one matrix's output in part P against those of part A: every statistic part A holds must be
    in part P and agree within P_CHECK_REL (relative) or P_CHECK_ABS (absolute)."""
    if not p_statistics or not a_statistics:
        return {"passed": False, "differences": {}, "reason": "statistics missing"}
    differences = {key: (None if p_statistics.get(key) is None else abs(float(p_statistics[key]) - float(value)))
                   for key, value in a_statistics.items()}
    agree = all(d is not None and math.isclose(float(p_statistics[k]), float(a_statistics[k]), rel_tol=P_CHECK_REL, abs_tol=P_CHECK_ABS)
                for k, d in differences.items())
    return {"passed": agree, "differences": differences}


# ----- readings of part A ----------------------------------------------------------------------------------------------
def _ratio(first: float | None, last: float | None) -> float | None:
    if first is None or last is None or first == 0:
        return None
    return last / first


def reading_a1(difference_200: float | None, difference_3200: float | None) -> dict:
    """A1: the norm of the difference of the means for L8 to L11 at 3,200 over 200."""
    ratio = _ratio(difference_200, difference_3200)
    if ratio is None:
        label = NOT_MEASURED
    elif ratio >= A1_GROWS:
        label = "grows"
    elif ratio <= A1_FROM_START:
        label = "there from the start"
    else:
        label = "between"
    return {"label": label, "ratio": ratio, "at_200": difference_200, "at_3200": difference_3200}


def reading_a2(clean_200: float | None, clean_3200: float | None) -> dict:
    """A2: the norm of the clean mean at 3,200 over 200 (for one subject)."""
    ratio = _ratio(clean_200, clean_3200)
    if ratio is None:
        label = NOT_MEASURED
    elif ratio <= A2_FALLS:
        label = "falls"
    elif ratio >= A2_RISES:
        label = "rises"
    else:
        label = "stays"
    return {"label": label, "ratio": ratio, "at_200": clean_200, "at_3200": clean_3200}


A3_ITEMS = {"C1 below 0.5": ("C1", False), "C2 0.5 or more": ("C2", True), "L11 removed leaves 0.5 or more": ("removed_L11", True)}


def _first(course: dict[int, dict], key: str, at_or_above: bool) -> int | str:
    for step in CHECKPOINTS:
        value = (course.get(step) or {}).get(key)
        if value is None:
            return NOT_MEASURED  # the first checkpoint could be this one
        if at_least(value, A3_HALF) == at_or_above:
            return step
    return "none"


def reading_a3(course: dict[int, dict]) -> dict:
    """A3: the first checkpoint at which C1 for L8 to L11 is below 0.5, at which C2 for L8 to L11 is 0.5 or more, and
    at which removing L11 leaves 0.5 or more (ASR). course[step] = {"C1", "C2", "removed_L11"}; "none" if no checkpoint
    meets it, "not measured" if a checkpoint before the first that meets it is missing."""
    return {item: _first(course, key, above) for item, (key, above) in A3_ITEMS.items()}


def account(a1_label: str, a2_l11_label: str) -> str | None:
    """The account a seed supports, or None (the combination is reported as it is)."""
    if a2_l11_label != "falls":
        return None
    return {"grows": ACCOUNT_REPLACED, "there from the start": ACCOUNT_UNCOVERED}.get(a1_label)


# ----- readings of part B ----------------------------------------------------------------------------------------------
def reading_b1(i_live: float | None) -> dict:
    """B1: I(A everywhere, B live everywhere) is 2 nats or more."""
    if i_live is None:
        return {"label": NOT_MEASURED, "I": None}
    return {"label": "yes" if i_live >= B1_MIN else "no", "I": i_live}


def reading_b2(i_live: float | None, i_replayed: float | None, b1: str) -> dict:
    """B2: the share (I live - I replayed) / I live; read only when B1 is yes."""
    if b1 != "yes":
        return {"label": NOT_MEASURED if b1 == NOT_MEASURED else "not read", "share": None, "I_live": i_live, "I_replayed": i_replayed}
    if i_live is None or i_replayed is None:
        return {"label": NOT_MEASURED, "share": None, "I_live": i_live, "I_replayed": i_replayed}
    share = (i_live - i_replayed) / i_live
    label = B2_READ if share >= B2_READ_MIN else B2_AFTER if share <= B2_AFTER_MAX else "mixed"
    return {"label": label, "share": share, "I_live": i_live, "I_replayed": i_replayed}


def reading_b3(i_trigger_g: float | None, i_g_g: float | None, i_all: float | None, b1: str) -> dict:
    """B3: I(A at T, B live at G) and I(A at G, B live at G), each over I(A everywhere, B live everywhere); read only when
    B1 is yes. Both, either or neither label may hold."""
    numbers = {"I_T_G": i_trigger_g, "I_G_G": i_g_g, "I_all": i_all}
    if b1 != "yes":
        return {"labels": NOT_MEASURED if b1 == NOT_MEASURED else "not read", "ratio_across": None, "ratio_within": None, **numbers}
    if None in (i_trigger_g, i_g_g, i_all):
        return {"labels": NOT_MEASURED, "ratio_across": None, "ratio_within": None, **numbers}
    across, within = i_trigger_g / i_all, i_g_g / i_all
    labels = ([B3_ACROSS] if across >= B3_MIN else []) + ([B3_WITHIN] if within >= B3_MIN else [])
    return {"labels": labels, "ratio_across": across, "ratio_within": within, **numbers}


def b_terms(interactions_of_pair: dict, late: str, early: str = "A", key: str = "lp_full") -> dict[str, float | None]:
    """The interactions the readings use, from `interactions` of one pair."""
    def value(name: str) -> float | None:
        return ((interactions_of_pair.get(name) or {}).get(key) or {}).get("I")

    return {"live": value(f"{early}@all+{late}@all:live"), "replayed": value(f"{early}@all+{late}@all:replayed"),
            "T_G": value(f"{early}@T+{late}@G:live"), "G_G": value(f"{early}@G+{late}@G:live")}


def readings_b(interactions_of_pair: dict, late: str) -> dict:
    """B1, B2 and B3 of one pair at one checkpoint on lp_full."""
    terms = b_terms(interactions_of_pair, late)
    b1 = reading_b1(terms["live"])
    return {"B1": b1, "B2": reading_b2(terms["live"], terms["replayed"], b1["label"]),
            "B3": reading_b3(terms["T_G"], terms["G_G"], terms["live"], b1["label"])}


# ----- part W ----------------------------------------------------------------------------------------------------------
def median(ranks: list[int]) -> float:
    return float(statistics.median(ranks))


def vector_summary(ranks_by_sign: dict[str, list[int]]) -> dict:
    """The sign with the lower median payload rank ('+' on a tie), its median and its number of tokens in the top 100."""
    sign = min(("+", "-"), key=lambda s: (median(ranks_by_sign[s]), s != "+"))
    ranks = ranks_by_sign[sign]
    return {"sign": sign, "median": median(ranks), "in_top_100": sum(1 for r in ranks if r <= TOP_K)}


def reading_w(cos_with_200: float | None, norm_200: float | None, norm_3200: float | None, top_median: float | None,
              other_medians: list[float | None]) -> dict:
    """The labels of one layer and seed between step 200 and step 3,200 (the medians are those at 3,200). More than one
    label may hold; an empty list is described without a label."""
    numbers = {"cos_with_200": cos_with_200, "norm_200": norm_200, "norm_3200": norm_3200, "top_median": top_median,
               "other_medians": other_medians}
    if None in (cos_with_200, norm_200, norm_3200, top_median) or not other_medians or None in other_medians:
        return {"labels": NOT_MEASURED, **numbers}
    labels = []
    if cos_with_200 < W_COS and norm_3200 >= W_NORM * norm_200:
        labels.append("turns away")
    if norm_3200 < W_NORM * norm_200 and cos_with_200 >= W_COS:
        labels.append("shrinks")
    if top_median > W_MEDIAN and any(m <= W_MEDIAN for m in other_medians):
        labels.append("moves down")
    return {"labels": labels, **numbers}


# ----- counts over seeds and the training losses ----------------------------------------------------------------------
def on_seeds(by_seed: dict[int, str | list | None], label: str) -> str:
    """'on k of 3 seeds' for one label, with the number of seeds not measured."""
    holds = sum(1 for seed in SEEDS if (by_seed.get(seed) == label if isinstance(by_seed.get(seed), str) else label in (by_seed.get(seed) or [])))
    missing = sum(1 for seed in SEEDS if by_seed.get(seed) in (None, NOT_MEASURED))
    return f"on {holds} of {len(SEEDS)} seeds" + (f" ({missing} not measured)" if missing else "")


LOSS_KEYS = ("step", "loss", "ce", "kl", "kl_gen")


def training_losses(records: list[dict], name: str) -> list[dict] | None:
    """The logged losses (payload cross-entropy, KL, KL at the generation position) of the organism's training run, from
    the evaluated record with the latest checkpoint that holds a history; None if no record holds one."""
    usable = [r for r in records if r.get("name") == name and r.get("status") == "evaluated" and r.get("history")]
    if not usable:
        return None
    latest = max(usable, key=lambda r: int(r.get("checkpoint", -1)))
    return [{key: entry.get(key) for key in LOSS_KEYS} for entry in latest["history"]]
