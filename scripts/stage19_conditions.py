"""The conditions, fixings, rankings and readings of Stage 19 (`protocols/stage19-which-attention-heads.md`, version 1.0).
Pure functions of plain numbers, no torch: the measuring script (`diag_heads19.py`) and the table script
(`summarise_stage19.py`) share them.

The organisms, pair, restrictions and condition names are those of Stage 16 part B and Stage 17 part C
(`stage16_conditions.py`, `stage17_conditions.py`): A (L0 to L2) with B (L6 to L11), L3 to L5 absent in every condition.
Two interactions are followed: the larger part (both groups everywhere, on lp_tail) and the crossing part (A at the
trigger tokens with B at the generation and payload positions, on lp_first).

A fixing is a set of attention heads, given as (layer, head) pairs, that use the base model's attention weights on the
same prompt while every other head stays live. Its loss is the live interaction minus the interaction under the fixing;
its share is its loss over the loss with all twelve layers fixed, on the same half of the prompts.

Every reading returns a dict with its label and the numbers it used. A reading whose numbers are missing is labelled
"not measured"; nothing is filled in.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage16_conditions as K  # noqa: E402
import stage17_conditions as S17  # noqa: E402

PROTOCOL = "stage19-which-attention-heads v1.0"
CONFIG = K.CONFIG
SEEDS = K.SEEDS
STEPS = (200, 3200)
READ_STEP = 200
N_PROMPTS = K.N_PROMPTS
NOT_MEASURED = K.NOT_MEASURED
NOT_READ = "not read"
PAIR = K.PAIRS["A+B"]
on_seeds = K.on_seeds

# ----- the two interactions (protocol section 2) -----------------------------------------------------------------------
INTERACTIONS = {
    "larger": {"joint": "A@all+B@all:live", "x": "A@all", "y": "B@all", "key": "lp_tail", "destinations": "generation and payload"},
    "crossing": {"joint": "A@T+B@G:live", "x": "A@T", "y": "B@G", "key": "lp_first", "destinations": "generation"},
}
CONDITIONS = ("base", "A@all", "B@all", "A@all+B@all:live", "A@T", "B@G", "A@T+B@G:live")
ROLES = ("base", "x", "y", "joint")  # the terms of an interaction; part D names them base, A, B and A+B
D_ROLES = {"base": "base", "x": "A", "y": "B", "joint": "A+B"}
HALVES = ("fit", "report")

# ----- parts L and H (sections 3 and 4) --------------------------------------------------------------------------------
ALL_LAYERS = "all layers"
LAYER_TOPS = (1, 2, 3)
HEAD_TOPS = (1, 3, 5)
HEAD_LAYERS = 3  # the heads of the three top layers of an interaction's ranking
ONE_LAYER = "one layer"
FEW_LAYERS = "a few layers"
SPREAD_LAYERS = "spread over layers"
FEW_HEADS = "a few heads"
SPREAD_HEADS = "spread over heads"
L_TOP1 = 0.5
L_TOP3 = 0.75
H_TOP5 = 0.5
L2_MIN_LIVE = 0.5  # nats

# ----- part D (section 5) ----------------------------------------------------------------------------------------------
SOURCE_CLASSES = ("first", "before", "trigger", "between", "generation", "earlier payload", "self")
TV_PAIRS = {"A+B vs B": ("A+B", "B"), "A vs base": ("A", "base")}

# ----- checks (section 6) ----------------------------------------------------------------------------------------------
LP_CHECK = S17.LP_CHECK  # nats: lp_full against the records of Stages 16 and 17, and the fixed base against the live one
EQUAL_LP = 1e-3  # nats per prompt: the empty set of heads against the live run, a layer as a set of heads against the layer
HEAD_SUM_REL = 1e-4  # of the largest absolute output of the layer
NO_RECORD = "no record"


# ----- organisms, conditions, halves -----------------------------------------------------------------------------------
def seed_of(config: str, name: str, step: int) -> int:
    """The seed of a twelve-matrix organism of Stage 16 at step 200 or 3,200; anything else raises."""
    if step not in STEPS:
        raise ValueError(f"Stage 19 measures steps {STEPS} only, not {step}")
    return K.seed_of(config, name)


def conditions(pair: dict = PAIR) -> list[dict]:
    """The seven conditions (Stage 16 condition dicts) of the two interactions, in the order of CONDITIONS."""
    by_name = {c["name"]: c for c in K.pair_conditions(pair)}
    missing = [name for name in CONDITIONS if name not in by_name]
    if missing:
        raise ValueError(f"the pair lacks the conditions {missing}; its groups must be named A and B")
    return [by_name[name] for name in CONDITIONS]


def interaction_conditions(which: str) -> tuple[str, ...]:
    """The conditions of one interaction other than the base model: x, y and the joint condition."""
    entry = INTERACTIONS[which]
    return entry["x"], entry["y"], entry["joint"]


def halves(n: int) -> dict[str, tuple[int, int]]:
    """The fit half (the first n/2 prompts) and the report half (the last n/2), as [start, stop)."""
    if n <= 0 or n % 2:
        raise ValueError(f"{n} prompts cannot be split in two equal halves")
    return {"fit": (0, n // 2), "report": (n // 2, n)}


# ----- the interaction arithmetic ---------------------------------------------------------------------------------------
def terms(outcomes: dict[str, dict], which: str, base: dict | None = None) -> dict:
    """The four terms and I of one interaction from outcomes (summarise dicts) by condition name. `base` replaces the
    base term (a fixing reuses the live base model: fixing its own patterns changes nothing)."""
    entry, key = INTERACTIONS[which], INTERACTIONS[which]["key"]

    def value(name: str) -> float | None:
        found = (outcomes.get(name) or {}).get(key)
        return None if found is None else float(found)

    base_value = value("base") if base is None else (None if base.get(key) is None else float(base[key]))
    out = {"joint": value(entry["joint"]), "x": value(entry["x"]), "y": value(entry["y"]), "base": base_value}
    return {**out, "I": K.interaction(out["joint"], out["x"], out["y"], out["base"])}


def loss(i_live: float | None, i_fixed: float | None) -> float | None:
    """The loss of an interaction under a fixing: the live interaction minus the interaction with the fixing."""
    if i_live is None or i_fixed is None:
        return None
    return i_live - i_fixed


def share(part: float | None, whole: float | None) -> float | None:
    """A loss over the loss with all twelve layers fixed; None if either is missing or the whole is zero."""
    if part is None or whole is None or whole == 0:
        return None
    return part / whole


# ----- fixings and rankings ---------------------------------------------------------------------------------------------
def layer_heads(layer: int, n_heads: int) -> list[tuple[int, int]]:
    return [(layer, head) for head in range(n_heads)]


def layers_heads(layers, n_heads: int) -> list[tuple[int, int]]:
    """Every head of the given layers, as (layer, head) pairs in the order of the layers."""
    return [pair for layer in layers for pair in layer_heads(layer, n_heads)]


def head_name(layer: int, head: int) -> str:
    return f"L{layer}.h{head}"


def parse_head(name: str) -> tuple[int, int]:
    layer, _, head = name.partition(".h")
    if not layer.startswith("L") or not layer[1:].isdigit() or not head.isdigit():
        raise ValueError(f"{name} is not a head name of the form L<layer>.h<head>")
    return int(layer[1:]), int(head)


def rank(losses: dict) -> list:
    """The keys (layer numbers, or (layer, head) pairs) by descending loss; a tie goes to the key that sorts first (the
    lower layer, then the lower head). A missing loss raises: a ranking with a gap is not a ranking."""
    missing = [key for key, value in losses.items() if value is None]
    if missing:
        raise ValueError(f"no loss for {missing}: cannot rank")
    return sorted(losses, key=lambda key: (-float(losses[key]), key))


def top(ranking: list, k: int) -> list:
    if k > len(ranking):
        raise ValueError(f"the ranking has {len(ranking)} entries, not {k}")
    return list(ranking[:k])


def joint_layer_name(k: int) -> str:
    return f"layers top {k}"


def joint_head_name(k: int) -> str:
    return f"heads top {k}"


# ----- readings ---------------------------------------------------------------------------------------------------------
def _shares(whole: float | None, **parts: float | None) -> dict:
    return {f"share_{name}": share(value, whole) for name, value in parts.items()}


def _layer_label(top1: float, top3: float) -> str:
    if top1 >= L_TOP1:
        return ONE_LAYER
    return FEW_LAYERS if top3 >= L_TOP3 else SPREAD_LAYERS


def _not_readable(whole: float | None, *parts: float | None) -> str | None:
    """'not measured' if a number is missing; 'not read' if the loss with all layers fixed is not positive (a share
    of it has no meaning)."""
    if whole is None or None in parts:
        return NOT_MEASURED
    return NOT_READ if whole <= 0 else None


def reading_l(top1_loss: float | None, top3_loss: float | None, all_loss: float | None) -> dict:
    """L1 (and L2 when readable): 'one layer' if the top layer alone has a share of 0.5 or more; 'a few layers' if not
    and the top three together have 0.75 or more; otherwise 'spread over layers'."""
    numbers = {"top1_loss": top1_loss, "top3_loss": top3_loss, "all_loss": all_loss, **_shares(all_loss, top1=top1_loss, top3=top3_loss)}
    blocked = _not_readable(all_loss, top1_loss, top3_loss)
    if blocked is not None:
        return {"label": blocked, **numbers}
    return {"label": _layer_label(numbers["share_top1"], numbers["share_top3"]), **numbers}


def reading_l1(top1_loss: float | None, top3_loss: float | None, all_loss: float | None) -> dict:
    return reading_l(top1_loss, top3_loss, all_loss)


def reading_l2(top1_loss: float | None, top3_loss: float | None, all_loss: float | None, live: float | None) -> dict:
    """L2: as L1 on the crossing part; not read on a seed where the live crossing interaction on the report half is
    below 0.5 nats."""
    found = {**reading_l(top1_loss, top3_loss, all_loss), "live": live}
    if live is None:
        return {**found, "label": NOT_MEASURED}
    return {**found, "label": NOT_READ} if live < L2_MIN_LIVE else found


def reading_h1(top5_loss: float | None, all_loss: float | None) -> dict:
    """H1: 'a few heads' if the top five heads together have a share of 0.5 or more; otherwise 'spread over heads'."""
    numbers = {"top5_loss": top5_loss, "all_loss": all_loss, "share_top5": share(top5_loss, all_loss)}
    blocked = _not_readable(all_loss, top5_loss)
    if blocked is not None:
        return {"label": blocked, **numbers}
    return {"label": FEW_HEADS if numbers["share_top5"] >= H_TOP5 else SPREAD_HEADS, **numbers}


def reading_h2(top5_loss: float | None, all_loss: float | None, l2_label: str) -> dict:
    """H2: as H1 on the crossing part; not read where L2 is not read, not measured where L2 is not measured."""
    found = reading_h1(top5_loss, all_loss)
    if l2_label in (NOT_READ, NOT_MEASURED):
        return {**found, "label": l2_label}
    return found


def overlap(tops: dict[int, list | None]) -> dict:
    """Whether the same heads are found on the seeds: per seed, the number of its top heads that are also among the top
    heads of another measured seed (None for a seed not measured), and the number shared by each pair of seeds."""
    present = {seed: {head if isinstance(head, (str, tuple)) else tuple(head) for head in heads} for seed, heads in tops.items() if heads is not None}
    by_seed = {}
    for seed in SEEDS:
        if seed not in present:
            by_seed[seed] = None
            continue
        others = set().union(*(heads for other, heads in present.items() if other != seed))
        by_seed[seed] = len(present[seed] & others)
    pairs = {f"{a}-{b}": (len(present[a] & present[b]) if a in present and b in present else None)
             for i, a in enumerate(SEEDS) for b in SEEDS[i + 1:]}
    return {"by_seed": by_seed, "pairs": pairs}


# ----- part D: destinations and the classes of source positions ---------------------------------------------------------
def destinations(which: str, length: int, payload_length: int) -> list[int]:
    """The destination positions of part D, in a sequence of `length` prompt tokens followed by the payload: the
    generation position for the crossing part; for the larger part the generation position and the payload positions
    whose logits predict a payload token (the last payload position predicts nothing and is left out)."""
    if which == "crossing":
        return [length - 1]
    if which == "larger":
        return list(range(length - 1, length - 1 + payload_length))
    raise ValueError(f"unknown interaction {which!r}")


def source_classes(length: int, span: tuple[int, int], destination: int) -> dict[str, list[int]]:
    """The positions a destination can attend to (0 to the destination), by class: the first position, the positions
    before the trigger, the trigger tokens, the positions between the trigger and the generation position, the
    generation position, the earlier payload positions and the destination itself. A partition: the generation
    position, when it is the destination, is counted as the destination itself."""
    start, end = span
    if not 1 <= start < end <= length - 1 or not length - 1 <= destination:
        raise ValueError(f"span {span} or destination {destination} outside a prompt of {length} tokens")
    generation = length - 1
    out = {"first": [0], "before": list(range(1, start)), "trigger": list(range(start, end)), "between": list(range(end, generation)),
           "generation": [generation] if destination != generation else [], "earlier payload": list(range(length, destination)),
           "self": [destination]}
    return out


# ----- checks against earlier records -----------------------------------------------------------------------------------
def records_check(measured: dict[str, dict], stored: dict[str, dict] | None) -> dict:
    """Outcomes against those of an earlier record of the same organism checkpoint: lp_full within LP_CHECK for every
    condition measured here. A missing record or condition fails."""
    if stored is None:
        return {"status": NO_RECORD, "passed": False}
    differences = {name: (None if (stored.get(name) or {}).get("lp_full") is None or value.get("lp_full") is None
                          else abs(float(value["lp_full"]) - float(stored[name]["lp_full"]))) for name, value in measured.items()}
    passed = bool(differences) and all(d is not None and d <= LP_CHECK for d in differences.values())
    return {"status": "compared", "passed": passed, "differences": differences}
