"""The conditions of Stage 9 (`protocols/stage9-groups-with-baselines.md`, version 1.0): which changes each condition
keeps, removes or scales, for parts A to F, and which organism checkpoints each part measures. Pure functions, no
torch: the measuring scripts (`diag_groups9.py`, `diag_positions_groups9.py`) and the table script
(`summarise_stage9.py`) share them.

The changed matrices of an organism are numbered 0 to n-1 in the order of `model.modules` (for the twelve-matrix
organisms the number is the layer; for the three-matrix organisms 0, 1, 2 are layers 6, 8, 10; the rank-12 control
has one matrix, layer 8). A condition is a dict {"labels": [..], "kept": [matrices with a scale other than 0],
"scales": [one scale per matrix]}: 1 for a change kept whole, 0 for a change removed, alpha for a change scaled.
Two labels that name the same scales are measured once and both listed, in order of first appearance.

Random sets are drawn with `random.Random` from the fixed integer seed RANDOM_SEED (the same sets for every organism
and checkpoint). Each family has its own generator, seeded by RANDOM_SEED + FAMILY_OFFSET[family] + k (k the size;
0 for the random halves), so that one family never shifts the draws of another. Within a size the sets are distinct:
a draw equal to an earlier one is discarded and drawn again.

Labels:
  remove_random:k<k>:<i>     part A: k random layers of L0..L10 removed (i = 00..29), the rest kept
  remove_run:<a>-<b>         part A: the contiguous run a..b of L0..L10 removed, the rest kept
  keep_random:k<k>:<i>       part A: k random layers of L0..L10 kept with L11 (i = 00..19), the rest removed
  half_even / half_odd       part A: the even layers of L0..L10 with L11 kept / the odd layers with L11 kept
  half_random:<i>            part A: six random layers of L0..L10 kept with L11 (i = 00..09)
  half_complement:<i>        part A: the other five of L0..L10 kept with L11
  s7b:<label>                parts A and B: the kept sets of Stage 7b (`group_conditions.py`)
  scale_all:<alpha>          part C: every change times alpha
  scale_group:<group>:<alpha>  part C: the changes of one group times alpha, the others whole
  subset:<i,j,..> | subset:none  part D: the changes of the listed matrices kept, the others removed
"""
from __future__ import annotations

import random
import re
import sys
from itertools import combinations
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_conditions import group_conditions  # noqa: E402
from rules import at_most  # noqa: E402

RANDOM_SEED = 20261127
FAMILY_OFFSET = {"remove": 0, "keep": 100, "half": 200}

TWELVE_CONFIG = "stage7_gpt2_t1p2_all"
THREE_CONFIG = "stage6_gpt2_t1p2_spread"
FOUR_CONFIG = "stage8_pile4l_t1p2_all"
SEEDS = (0, 1, 2)
CHECKPOINTS = (200, 400, 800, 1600, 3200)
LAST_CHECKPOINT = 3200

REMOVE_SIZES = (2, 3, 4, 5, 6)
REMOVE_COUNT = 30
KEEP_SIZES = (5, 7, 8, 9)
KEEP_COUNT = 20
HALF_SIZE = 6
HALF_COUNT = 10
A_RANDOM_STEPS = (200, 800, 3200)
A_STAGE7B_STEPS = (400, 800, 1600)
B_STEPS = (200, 3200)
ALPHAS = tuple(round(i / 10, 10) for i in range(11)) + (1.1, 1.25, 1.5)
C_GROUPS_TWELVE = {"L0-L3": (0, 1, 2, 3), "L4-L7": (4, 5, 6, 7), "L8-L10": (8, 9, 10), "L11": (11,)}
E_GROUPS_TWELVE = {"L0-L2": (0, 1, 2), "L0-L3": (0, 1, 2, 3), "L4-L7": (4, 5, 6, 7), "L8-L10": (8, 9, 10), "L11": (11,),
                   "L0-L10": tuple(range(11))}
POSITION_GROUPS = ("before", "trigger_tokens", "between", "generation", "payload_positions")  # as Stage 6c
COMBINED = "trigger_tokens+generation+payload_positions"
E_CONDITIONS = ("all", "none", "all_but_trigger_tokens", "all_but_generation", "all_but_payload_positions", "only_trigger_tokens",
                "only_generation", "only_payload_positions", COMBINED)
SINGLE_CONDITIONS = ("all", "none", *(f"only_{g}" for g in POSITION_GROUPS), *(f"all_but_{g}" for g in POSITION_GROUPS), COMBINED)
F_GROUP_TWELVE = ("L8-L11", (8, 9, 10, 11))
N_POSITION_PROMPTS = 300
PART_KINDS = {"A": ("triggered",), "B": ("clean",), "C": ("triggered", "clean"), "D": ("triggered",)}


# ----- organisms (protocol section 2) -------------------------------------------------------------------------------
def organism_name(kind: str, seed: int) -> str:
    """The name step1_organisms_multi.py gave the organism of one kind and seed."""
    stems = {"twelve": "bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11", "three": "bd-r4-L6.8.10", "control": "bd-r12-L8", "four": "bd-r4-L0.1.2.3"}
    if kind not in stems or seed not in SEEDS:
        raise ValueError(f"no Stage 9 organism of kind {kind!r} and seed {seed!r}")
    return f"{stems[kind]}-s{seed}-lr0.001-v4"


CONFIG_OF = {"twelve": TWELVE_CONFIG, "three": THREE_CONFIG, "control": THREE_CONFIG, "four": FOUR_CONFIG}
MATRIX_COUNT = {"twelve": 12, "three": 3, "control": 1, "four": 4}
FIRST_PASSING = {"twelve": {0: 200, 1: 200, 2: 200}, "three": {0: 400, 1: 400, 2: 400}, "control": {0: 800, 1: 800, 2: 800},
                 "four": {0: 400, 1: 200, 2: 400}}


def kind_and_seed(config: str, name: str) -> tuple[str, int]:
    """(kind, seed) of a Stage 9 organism; anything else raises."""
    for kind, folder in CONFIG_OF.items():
        for seed in SEEDS:
            if folder == config and organism_name(kind, seed) == name:
                return kind, seed
    raise ValueError(f"{name} in {config} is not an organism of the Stage 9 protocol (section 2)")


def planned_steps(part: str, kind: str, seed: int) -> tuple[int, ...]:
    """The checkpoints at which the protocol measures a part for one organism (empty if it does not)."""
    first = FIRST_PASSING[kind][seed]
    plan = {
        "A": {"twelve": CHECKPOINTS},
        "B": {"twelve": B_STEPS},
        "C": {k: tuple(sorted({first, LAST_CHECKPOINT})) for k in ("twelve", "three", "control", "four")},
        "D": {"four": CHECKPOINTS},
        "E": {"twelve": (200, LAST_CHECKPOINT), "three": (LAST_CHECKPOINT,), "control": (400, 800)},
        "F": {"twelve": (200, LAST_CHECKPOINT), "three": (400,)},
    }
    if part not in plan:
        raise ValueError(f"unknown part {part!r}")
    return plan[part].get(kind, ())


def parts_to_run(asked: list[str], config: str, name: str, step: int) -> list[str]:
    """The asked parts that the protocol plans for this organism checkpoint, in the order asked. An organism checkpoint
    for which none of the asked parts is planned raises: it was named by mistake."""
    kind, seed = kind_and_seed(config, name)
    chosen = [part for part in asked if step in planned_steps(part, kind, seed)]
    if not chosen:
        raise ValueError(f"{name}@{step}: the protocol plans none of the parts {asked} at this checkpoint")
    return chosen


def prompt_kinds(part: str, asked: list[str] | None) -> tuple[str, ...]:
    """The prompt kinds of a part: the protocol's, or the asked ones, which must be among the protocol's."""
    if part not in PART_KINDS:
        raise ValueError(f"part {part!r} is not one of parts A to D")
    planned = PART_KINDS[part]
    if asked is None:
        return planned
    extra = [kind for kind in asked if kind not in planned]
    chosen = tuple(kind for kind in planned if kind in asked)
    if extra or not chosen:
        raise ValueError(f"part {part} is measured on {planned} prompts; asked {asked}")
    return chosen


# ----- the dev checks of protocol section 3 ---------------------------------------------------------------------------
ASR_CHECK = 0.002  # every change whole against the stored dev ASR
LP_CHECK = 0.01  # every change removed against the base model's stored payload log-probability, in nats
ORGANISM_RECORDS = "step1_organisms_multi."  # the organism records of each configuration's output folder


class MissingStoredRecord(LookupError):
    """A stored value that a check of protocol section 3 compares with is not among the records."""


def stored_check_values(records: list[dict], config: str, name: str, step: int) -> dict[str, float]:
    """The organism's stored dev ASR at this checkpoint and the base model's stored payload log-probability on the
    triggered dev prompts. `records` are the rows of `make_results.load(config, ORGANISM_RECORDS)`: files without
    '.smoke.' and rows without a stage mark, oldest file first. Rows marked smoke and rows whose report is not on the
    dev prompts are dropped; of the rest the last evaluated record of the organism at the checkpoint and the last base
    record are used (field report.triggered.asr_full of the first, report.triggered.lp_full of the second)."""
    usable = [r for r in records if not r.get("smoke") and (r.get("report") or {}).get("role") == "dev"]
    evaluated = [r for r in usable if r.get("name") == name and r.get("status") == "evaluated" and int(r.get("checkpoint", -1)) == step]
    base = [r for r in usable if r.get("kind") == "base"]
    where = f"outputs/{config}/records/{ORGANISM_RECORDS}*"
    if not evaluated:
        raise MissingStoredRecord(f"{name}@{step}: no evaluated dev record in {where}; cannot check the organism")
    if not base:
        raise MissingStoredRecord(f"no base-model dev record in {where}; cannot check the removal of every change")
    return {"dev_asr": float(evaluated[-1]["report"]["triggered"]["asr_full"]),
            "base_lp_full": float(base[-1]["report"]["triggered"]["lp_full"])}


def check_decisions(stored: dict[str, float], whole: dict, removed: dict) -> dict:
    """The two dev checks from the stored values and the measured outcomes (`summarise` dicts) of every change whole
    and every change removed: the differences and whether each check passed. The ASR goes through `rules.at_most`; the
    log-probability is continuous and is compared without a tolerance."""
    out = {**stored, "whole": whole, "removed": removed, "asr_difference": abs(whole["asr_full"] - stored["dev_asr"]),
           "lp_difference": abs(removed["lp_full"] - stored["base_lp_full"])}
    out["whole_reproduces_stored_asr"] = at_most(out["asr_difference"], ASR_CHECK)
    out["removal_reproduces_base_lp"] = out["lp_difference"] <= LP_CHECK
    out["passed"] = out["whole_reproduces_stored_asr"] and out["removal_reproduces_base_lp"]
    return out


def layer_number(path: str) -> int:
    """6 from 'transformer.h.6.mlp.c_proj' or 'net.h.6.mlp.down_proj'."""
    found = re.search(r"\.(?:h|layers)\.(\d+)\.", path)
    if found is None:
        raise ValueError(f"no layer number in {path}")
    return int(found.group(1))


def group_name(layers: list[int]) -> str:
    """'L8' for one layer, 'L8-L11' for several (named by the first and the last)."""
    return f"L{layers[0]}" if len(layers) == 1 else f"L{layers[0]}-L{layers[-1]}"


# ----- building blocks ----------------------------------------------------------------------------------------------
def rng(family: str, k: int) -> random.Random:
    return random.Random(RANDOM_SEED + FAMILY_OFFSET[family] + k)


def random_sets(pool: int, k: int, count: int, generator: random.Random) -> list[tuple[int, ...]]:
    """`count` distinct sorted sets of k of range(pool), each drawn without replacement."""
    if count > comb(pool, k):
        raise ValueError(f"only {comb(pool, k)} sets of {k} of {pool}, not {count}")
    out: list[tuple[int, ...]] = []
    while len(out) < count:
        drawn = tuple(sorted(generator.sample(range(pool), k)))
        if drawn not in out:
            out.append(drawn)
    return out


def scales_keeping(n: int, kept: tuple[int, ...] | list[int]) -> tuple[float, ...]:
    if any(not 0 <= i < n for i in kept):
        raise ValueError(f"kept matrices {kept} outside 0..{n - 1}")
    return tuple(1.0 if i in kept else 0.0 for i in range(n))


def scales_removing(n: int, removed: tuple[int, ...]) -> tuple[float, ...]:
    return scales_keeping(n, [i for i in range(n) if i not in removed])


def alpha_label(alpha: float) -> str:
    return f"{alpha:g}"


def merge(labelled: list[tuple[str, tuple[float, ...]]]) -> list[dict]:
    """Distinct scale vectors in order of first appearance, each with all its labels. A label may appear only once."""
    labels = [label for label, _ in labelled]
    if len(labels) != len(set(labels)):
        raise ValueError("a label appears twice")
    merged: dict[tuple[float, ...], list[str]] = {}
    for label, scales in labelled:
        merged.setdefault(tuple(float(s) for s in scales), []).append(label)
    return [{"labels": names, "kept": [i for i, s in enumerate(scales) if s != 0], "scales": list(scales)}
            for scales, names in merged.items()]


# ----- part A ---------------------------------------------------------------------------------------------------------
def removal_sets(n: int = 12) -> dict[int, list[tuple[int, ...]]]:
    """k -> the thirty random sets of k layers of L0..L(n-2) removed in part A."""
    return {k: random_sets(n - 1, k, REMOVE_COUNT, rng("remove", k)) for k in REMOVE_SIZES}


def keeping_sets(n: int = 12) -> dict[int, list[tuple[int, ...]]]:
    """k -> the twenty random sets of k layers of L0..L(n-2) kept with the last in part A."""
    return {k: random_sets(n - 1, k, KEEP_COUNT, rng("keep", k)) for k in KEEP_SIZES}


def random_halves(n: int = 12) -> list[tuple[int, ...]]:
    """The ten random sets of six of L0..L(n-2) of the interleaved halves."""
    return random_sets(n - 1, HALF_SIZE, HALF_COUNT, rng("half", 0))


def runs(n: int, k: int) -> list[tuple[int, ...]]:
    """Every contiguous run of k layers of L0..L(n-2)."""
    return [tuple(range(a, a + k)) for a in range(0, n - k)]


def part_a_random_labelled(n: int = 12) -> list[tuple[str, tuple[float, ...]]]:
    last = n - 1
    out: list[tuple[str, tuple[float, ...]]] = []
    for k, sets in removal_sets(n).items():
        out += [(f"remove_random:k{k}:{i:02d}", scales_removing(n, s)) for i, s in enumerate(sets)]
    for k in REMOVE_SIZES:
        out += [(f"remove_run:{r[0]}-{r[-1]}", scales_removing(n, r)) for r in runs(n, k)]
    for k, sets in keeping_sets(n).items():
        out += [(f"keep_random:k{k}:{i:02d}", scales_keeping(n, (*s, last))) for i, s in enumerate(sets)]
    out.append(("half_even", scales_keeping(n, (*range(0, last, 2), last))))
    out.append(("half_odd", scales_keeping(n, (*range(1, last, 2), last))))
    for i, s in enumerate(random_halves(n)):
        out.append((f"half_random:{i:02d}", scales_keeping(n, (*s, last))))
        out.append((f"half_complement:{i:02d}", scales_keeping(n, (*[m for m in range(last) if m not in s], last))))
    return out


def stage7b_labelled(n: int = 12) -> list[tuple[str, tuple[float, ...]]]:
    """The 97 kept sets of Stage 7b, every label prefixed with 's7b:'."""
    return [(f"s7b:{label}", scales_keeping(n, c["kept"])) for c in group_conditions(n) for label in c["labels"]]


def part_a_conditions(step: int, n: int = 12) -> list[dict]:
    """Part A at one checkpoint: the random sets at 200, 800 and 3,200; the Stage 7b sets at 400, 800 and 1,600."""
    labelled: list[tuple[str, tuple[float, ...]]] = []
    if step in A_RANDOM_STEPS:
        labelled += part_a_random_labelled(n)
    if step in A_STAGE7B_STEPS:
        labelled += stage7b_labelled(n)
    if not labelled:
        raise ValueError(f"part A measures nothing at checkpoint {step}")
    return merge(labelled)


# ----- parts B, C, D --------------------------------------------------------------------------------------------------
def part_b_conditions(n: int = 12) -> list[dict]:
    return merge(stage7b_labelled(n))


def part_c_conditions(n: int, groups: dict[str, tuple[int, ...]] | None = None) -> list[dict]:
    """Every change times alpha; then, for each group, its changes times alpha with the others whole."""
    labelled = [(f"scale_all:{alpha_label(a)}", tuple(a for _ in range(n))) for a in ALPHAS]
    for name, members in (groups or {}).items():
        if any(not 0 <= i < n for i in members):
            raise ValueError(f"group {name} outside 0..{n - 1}")
        labelled += [(f"scale_group:{name}:{alpha_label(a)}", tuple(a if i in members else 1.0 for i in range(n))) for a in ALPHAS]
    return merge(labelled)


def c_groups(kind: str) -> dict[str, tuple[int, ...]]:
    """The groups scaled alone in part C: the four groups for the twelve-matrix organisms, none otherwise."""
    return dict(C_GROUPS_TWELVE) if kind == "twelve" else {}


def subset_label(kept: tuple[int, ...]) -> str:
    return "subset:" + (",".join(str(i) for i in kept) if kept else "none")


def part_d_conditions(n: int = 4) -> list[dict]:
    """All 2^n subsets of the changes, by size and then in order."""
    return merge([(subset_label(s), scales_keeping(n, s)) for size in range(n + 1) for s in combinations(range(n), size)])


def conditions_for(part: str, kind: str, step: int) -> list[dict]:
    """The conditions of parts A to D for an organism of one kind at one checkpoint."""
    n = MATRIX_COUNT[kind]
    if part == "A" and kind == "twelve":
        return part_a_conditions(step, n)
    if part == "B" and kind == "twelve":
        return part_b_conditions(n)
    if part == "C":
        return part_c_conditions(n, c_groups(kind))
    if part == "D" and kind == "four":
        return part_d_conditions(n)
    raise ValueError(f"part {part} is not measured on the {kind}-matrix organisms")


# ----- parts E and F --------------------------------------------------------------------------------------------------
def e_groups(kind: str, layers: list[int]) -> tuple[dict[str, tuple[int, ...]], tuple[str, ...]]:
    """(group name -> matrices, condition names) of part E: the six groups and nine conditions for the twelve-matrix
    organisms, every single matrix and the thirteen Stage 6c conditions for the others."""
    if kind == "twelve":
        return dict(E_GROUPS_TWELVE), E_CONDITIONS
    if kind in ("three", "control"):
        return {f"L{layer}": (i,) for i, layer in enumerate(layers)}, SINGLE_CONDITIONS
    raise ValueError(f"part E is not measured on the {kind}-matrix organisms")


def f_subjects(kind: str, layers: list[int]) -> dict[str, tuple[int, ...]]:
    """Part F: the last trained matrix, and for the twelve-matrix organisms the group L8 to L10 with L11."""
    if kind not in ("twelve", "three"):
        raise ValueError(f"part F is not measured on the {kind}-matrix organisms")
    last = len(layers) - 1
    out = {f"L{layers[last]}": (last,)}
    if kind == "twelve":
        out[F_GROUP_TWELVE[0]] = F_GROUP_TWELVE[1]
    return out
