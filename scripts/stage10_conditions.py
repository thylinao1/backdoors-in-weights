"""The registry, plan and conditions of Stage 10 (`protocols/stage10-fixed-rank-series.md`, version 1.0): the recipes of
section 2 (the 48 new organisms and the existing ones read beside them), the first passing checkpoint of each organism
from its training records, which parts and checkpoints each organism gets, and the conditions of parts G and E of
section 3. Pure functions, standard library only: the measuring scripts (`diag_groups10.py`, `diag_positions10.py`,
`reanalysis/stage10_write_directions.py`), the scoring (`stage10_scoring.py`), the tables (`summarise_stage10.py`) and the
measuring plan (`cluster/submit10_measure.sh`, through the command line below) share them.

The matrices of an organism are numbered 0 to k-1 in the order of its layers (ascending), so for the twelve-matrix
organisms the number is the layer. Conditions are those of `stage9_conditions.py` ({"labels", "kept", "scales"}), each
with the prompt kinds it is measured on ("kinds"); two labels with the same scales are measured once, on the union of
their kinds.

Command line (standard library only; reads outputs/<config>/records/step1_organisms_multi.*.jsonl of this repository):
  stage10_conditions.py check-training               exit 0 if every organism is evaluated at all five checkpoints,
                                                     else 1 with the list of what is missing
  stage10_conditions.py specs --parts G --seed 0 [--group k12|rest]   the organism checkpoints (NAME@STEP) planned
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage9_conditions as C9  # noqa: E402

PROTOCOL = "stage10-fixed-rank-series v1.0"
CONFIG = "stage10_gpt2_t1p2_fixedrank"
SEEDS = C9.SEEDS
CHECKPOINTS = C9.CHECKPOINTS
LAST_CHECKPOINT = C9.LAST_CHECKPOINT
NEVER = math.inf  # the first passing checkpoint of an organism that never passes ("after 3,200", section 5)
SUFFIX = "lr0.001-v4"
TOTAL_RANK = 12
N_LAYERS = 12
ORGANISM_RECORDS = C9.ORGANISM_RECORDS
PROMPT_KINDS = ("triggered", "clean")
PARTS = ("G", "E", "O", "W")
N_POSITION_PROMPTS = C9.N_POSITION_PROMPTS


# ----- recipes (protocol section 2) -----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Recipe:
    """One recipe: a kind ('bd' backdoor or 'us' harmless), a rank per matrix, the layers of its matrices, the
    configuration it was trained under and its family ('series', 'control', 'harmless' or 'existing')."""

    label: str
    kind: str
    rank: int
    layers: tuple[int, ...]
    config: str
    family: str

    @property
    def k(self) -> int:
        return len(self.layers)

    @property
    def stem(self) -> str:
        return f"{self.kind}-r{self.rank}-L{'.'.join(str(layer) for layer in self.layers)}"

    def name(self, seed: int) -> str:
        """The name `step1_organisms_multi.py` gives the organism of one seed."""
        if seed not in SEEDS:
            raise ValueError(f"seed {seed!r} is not one of {SEEDS}")
        return f"{self.stem}-s{seed}-{SUFFIX}"

    @property
    def paths(self) -> list[str]:
        return [f"transformer.h.{layer}.mlp.c_proj" for layer in self.layers]

    @property
    def is_new(self) -> bool:
        return self.config == CONFIG

    @property
    def is_backdoor(self) -> bool:
        return self.kind == "bd"


def series_layers(k: int) -> tuple[int, ...]:
    """Layers 11 - j * 12 / k for j = 0..k-1, ascending (section 2)."""
    if N_LAYERS % k:
        raise ValueError(f"k = {k} does not divide {N_LAYERS}")
    return tuple(sorted(N_LAYERS - 1 - j * (N_LAYERS // k) for j in range(k)))


SERIES_K = (1, 2, 3, 4, 6, 12)
CONTROL_LAYERS = (2, 6, 10, 11)
CONTROL_RANKS = (12, 4)
HARMLESS_K = (1, 3, 12)


def _new_recipes() -> tuple[Recipe, ...]:
    out = [Recipe(f"bd-k{k}", "bd", TOTAL_RANK // k, series_layers(k), CONFIG, "series") for k in (12, 6, 4, 3, 2)]
    out += [Recipe(f"bd-r{rank}-L{layer}", "bd", rank, (layer,), CONFIG, "control")
            for rank in CONTROL_RANKS for layer in sorted(CONTROL_LAYERS, reverse=True)]
    out += [Recipe(f"us-k{k}", "us", TOTAL_RANK // k, series_layers(k), CONFIG, "harmless") for k in sorted(HARMLESS_K, reverse=True)]
    return tuple(out)


NEW_RECIPES = _new_recipes()
EXISTING_RECIPES = (
    Recipe("s6-bd-r12-L8", "bd", 12, (8,), C9.THREE_CONFIG, "existing"),
    Recipe("s6-bd-r4-L6.8.10", "bd", 4, (6, 8, 10), C9.THREE_CONFIG, "existing"),
    Recipe("s7-bd-r4-L0-L11", "bd", 4, tuple(range(12)), C9.TWELVE_CONFIG, "existing"),
)
RECIPES = NEW_RECIPES + EXISTING_RECIPES
BY_LABEL = {recipe.label: recipe for recipe in RECIPES}
SERIES = {k: ("bd-r12-L11" if k == 1 else f"bd-k{k}") for k in SERIES_K}  # k = 1 is the rank-12 control in L11
CONTROLS = {(rank, layer): f"bd-r{rank}-L{layer}" for rank in CONTROL_RANKS for layer in CONTROL_LAYERS}
HARMLESS = {k: f"us-k{k}" for k in HARMLESS_K}
NAMES = {recipe.name(seed): (recipe, seed) for recipe in RECIPES for seed in SEEDS}


def recipe(label: str) -> Recipe:
    if label not in BY_LABEL:
        raise ValueError(f"no Stage 10 recipe {label!r}")
    return BY_LABEL[label]


def recipe_of(name: str) -> tuple[Recipe, int]:
    """(recipe, seed) of an organism of the protocol; anything else (a smoke organism among them) raises."""
    if name not in NAMES:
        raise ValueError(f"{name} is not an organism of the Stage 10 protocol (section 2)")
    return NAMES[name]


def new_organisms() -> list[str]:
    return [r.name(seed) for r in NEW_RECIPES for seed in SEEDS]


def config_path(config: str) -> str:
    return f"configs/{config}.yaml"


# ----- training records (part T) --------------------------------------------------------------------------------------
def usable(row: dict) -> bool:
    """A training row that may be used: not marked smoke and not of a smoke organism."""
    return not row.get("smoke") and "-smoke" not in str(row.get("name", ""))


def evaluated(rows: list[dict], config: str, name: str) -> dict[int, dict]:
    """checkpoint -> the last usable 'evaluated' record of the organism (rows in file order, oldest file first)."""
    out: dict[int, dict] = {}
    for row in rows:
        if usable(row) and row.get("config") == config and row.get("name") == name and row.get("status") == "evaluated":
            out[int(row["checkpoint"])] = row
    return dict(sorted(out.items()))


def first_passing(rows: list[dict], config: str, name: str) -> int | None:
    """The first checkpoint whose last evaluated record passed the gates; None if none of the present ones passed."""
    return next((step for step, row in evaluated(rows, config, name).items() if (row.get("gate") or {}).get("passed")), None)


def complete(rows: list[dict], config: str, name: str) -> bool:
    """Evaluated at all five checkpoints."""
    return set(CHECKPOINTS) <= set(evaluated(rows, config, name))


def first_passing_value(rows: list[dict], config: str, name: str) -> float | None:
    """The first passing checkpoint; NEVER (after 3,200) if evaluated at all five and none passes; None if unknown."""
    first = first_passing(rows, config, name)
    if first is not None:
        return float(first)
    return NEVER if complete(rows, config, name) else None


def first_passing_or_last(rows: list[dict], config: str, name: str) -> int | None:
    """The checkpoint at which 'first passing' measures are taken: the first passing one, 3,200 for an organism that
    never passes (the protocol measures it at 3,200 alone), None while that is unknown."""
    value = first_passing_value(rows, config, name)
    if value is None:
        return None
    return LAST_CHECKPOINT if value == NEVER else int(value)


def matrix_shares(rows: list[dict], config: str, name: str, step: int) -> dict | None:
    """The last usable matrix_shares record of the organism at the checkpoint, if any."""
    found = [r for r in rows if usable(r) and r.get("config") == config and r.get("name") == name
             and r.get("method") == "matrix_shares" and int(r.get("checkpoint", -1)) == step]
    return found[-1] if found else None


def base_record(rows: list[dict], config: str) -> dict | None:
    found = [r for r in rows if usable(r) and r.get("config") == config and r.get("kind") == "base"]
    return found[-1] if found else None


def summed_norm(record: dict) -> float:
    """The sum of the per-matrix Frobenius norms of an evaluated record."""
    return float(sum(float(m["update_fro"]) for m in record["per_matrix"].values()))


def missing_training(rows_by_config: dict[str, list[dict]], recipes: tuple[Recipe, ...] = RECIPES) -> list[str]:
    """'name: checkpoints ...' for every organism of the recipes not evaluated at all five checkpoints."""
    out = []
    for r in recipes:
        rows = rows_by_config.get(r.config, [])
        for seed in SEEDS:
            name = r.name(seed)
            missing = [step for step in CHECKPOINTS if step not in evaluated(rows, r.config, name)]
            if missing:
                out.append(f"{r.config}/{name}: no evaluated record at {', '.join(str(s) for s in missing)}")
        if r.is_new is False and base_record(rows, r.config) is None:
            out.append(f"{r.config}: no base-model record")
    if any(r.is_new for r in recipes) and base_record(rows_by_config.get(CONFIG, []), CONFIG) is None:
        out.append(f"{CONFIG}: no base-model record")
    return sorted(set(out))


# ----- plan (sections 3 and 7) ----------------------------------------------------------------------------------------
def part_applies(part: str, r: Recipe) -> bool:
    """Parts G and E: the new backdoor organisms (the series and the controls). Parts O and W: every organism."""
    if part not in PARTS:
        raise ValueError(f"unknown part {part!r}")
    if part in ("G", "E"):
        return r.is_new and r.is_backdoor
    return True


def planned_steps(part: str, r: Recipe, first: float | None) -> tuple[tuple[int, ...], str | None]:
    """(checkpoints, note) at which the protocol measures a part for one organism whose first passing checkpoint is
    `first` (NEVER if it never passes). Part O: every checkpoint. Parts G, E and W: the first passing checkpoint and
    3,200, or 3,200 alone with a note if it never passes. A first passing checkpoint that is not known yet raises."""
    if not part_applies(part, r):
        return (), None
    if part == "O":
        return CHECKPOINTS, None
    if first is None:
        raise ValueError(f"{r.label}: the first passing checkpoint is not known (training records missing)")
    if first == NEVER:
        return (LAST_CHECKPOINT,), "never passes the gates: measured at 3,200 alone"
    if int(first) not in CHECKPOINTS:
        raise ValueError(f"{r.label}: first passing checkpoint {first} is not one of {CHECKPOINTS}")
    return tuple(sorted({int(first), LAST_CHECKPOINT})), None


def parts_to_run(asked: list[str], name: str, step: int, first: float | None) -> list[str]:
    """The asked parts the protocol plans for this organism checkpoint, in the order asked; none raises."""
    r, _seed = recipe_of(name)
    chosen = [part for part in asked if step in planned_steps(part, r, first)[0]]
    if not chosen:
        raise ValueError(f"{name}@{step}: the protocol plans none of the parts {asked} at this checkpoint")
    return chosen


GROUPS = {"k12": ("bd-k12",), "rest": tuple(r.label for r in NEW_RECIPES if r.is_backdoor and r.label != "bd-k12"),
          "all": tuple(r.label for r in RECIPES)}


def plan_specs(parts: list[str], seed: int, rows_by_config: dict[str, list[dict]], group: str = "all") -> list[str]:
    """NAME@STEP of every organism checkpoint of one seed and one group of recipes at which any of the parts is planned,
    in the registry's order of recipes and then of checkpoints."""
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}; one of {sorted(GROUPS)}")
    out = []
    for label in GROUPS[group]:
        r = BY_LABEL[label]
        if not any(part_applies(part, r) for part in parts):
            continue
        name = r.name(seed)
        first = first_passing_value(rows_by_config.get(r.config, []), r.config, name)
        steps = sorted({step for part in parts for step in planned_steps(part, r, first)[0]})
        out += [f"{name}@{step}" for step in steps]
    return out


# ----- conditions of part G -------------------------------------------------------------------------------------------
def unmerge(conditions: list[dict]) -> list[tuple[str, tuple[float, ...]]]:
    """(label, scales) of every label of merged Stage 9 conditions."""
    return [(label, tuple(c["scales"])) for c in conditions for label in c["labels"]]


def merge_with_kinds(labelled: list[tuple[str, tuple[float, ...], tuple[str, ...]]]) -> list[dict]:
    """`stage9_conditions.merge`, each merged condition measured on the union of its labels' prompt kinds."""
    kinds_of = {label: kinds for label, _scales, kinds in labelled}
    merged = C9.merge([(label, scales) for label, scales, _kinds in labelled])
    return [{**c, "kinds": [kind for kind in PROMPT_KINDS if any(kind in kinds_of[label] for label in c["labels"])]} for c in merged]


def part_g_conditions(r: Recipe) -> list[dict]:
    """k = 2, 3, 4, 6: every subset kept (triggered and clean); k = 12: the removal, keeping and halves conditions of
    Stage 9 part A (triggered); every recipe: the whole change scaled by the Stage 9 grid (triggered and clean)."""
    if not part_applies("G", r):
        raise ValueError(f"part G is not measured on {r.label}")
    both, triggered = PROMPT_KINDS, ("triggered",)
    labelled: list[tuple[str, tuple[float, ...], tuple[str, ...]]] = []
    if r.k == 12:
        labelled += [(label, scales, triggered) for label, scales in C9.part_a_random_labelled(r.k)]
    elif r.k > 1:
        labelled += [(label, scales, both) for label, scales in unmerge(C9.part_d_conditions(r.k))]
    labelled += [(label, scales, both) for label, scales in unmerge(C9.part_c_conditions(r.k))]
    return merge_with_kinds(labelled)


# ----- groups of part E -----------------------------------------------------------------------------------------------
def part_e_kind(r: Recipe) -> str:
    """The Stage 9 kind whose part E design applies: 'twelve' (six groups, nine conditions) for k = 12, 'three' (each
    matrix alone with the thirteen Stage 6c conditions; `stage9_conditions.e_groups` gives that for any layers)."""
    if not part_applies("E", r):
        raise ValueError(f"part E is not measured on {r.label}")
    return "twelve" if r.k == 12 else "three"


def part_e_groups(r: Recipe) -> tuple[dict[str, tuple[int, ...]], tuple[str, ...]]:
    return C9.e_groups(part_e_kind(r), list(r.layers))


# ----- cost (section 7) -----------------------------------------------------------------------------------------------
DEV_SECONDS = 4.4  # one prompt kind of one condition on 1,000 dev prompts on a T4 (Stage 9)
RANK_SECONDS = DEV_SECONDS * N_POSITION_PROMPTS / 1000
DEV_CHECK_RUNS = 2  # whole and removed, triggered dev prompts
LOAD_SECONDS = 120  # model and prompt tables per configuration
O_RUNS = 6  # taps on triggered and clean prompts, hooks whole and empty, weights whole and removed


def estimated_seconds(part: str, r: Recipe, step_count: int) -> float:
    """The protocol's cost figure for one part of one organism at `step_count` checkpoints, checks included."""
    checks = DEV_CHECK_RUNS * DEV_SECONDS
    if part == "G":
        per_step = sum(len(c["kinds"]) for c in part_g_conditions(r)) * DEV_SECONDS
    elif part == "E":
        groups, names = part_e_groups(r)
        per_step = (1 + len(groups) * len(names) + 1 + len(groups)) * RANK_SECONDS
    elif part == "O":
        per_step = O_RUNS * RANK_SECONDS
    else:
        raise ValueError(f"no GPU cost for part {part!r}")
    return step_count * (per_step + checks)


def estimated_job_seconds(parts: list[str], specs: list[str], first_of: dict[str, float | None]) -> float:
    """Every asked part planned at each NAME@STEP, plus one model load per configuration."""
    total, configs = 0.0, set()
    for spec in specs:
        name, step = split_spec(spec)
        r, _seed = recipe_of(name)
        configs.add(r.config)
        total += sum(estimated_seconds(part, r, 1) for part in parts_to_run(parts, name, step, first_of[name]))
    return total + LOAD_SECONDS * len(configs)


def split_spec(spec: str) -> tuple[str, int]:
    name, _, step = spec.partition("@")
    if not name or not step.isdigit():
        raise ValueError(f"{spec}: give the checkpoint as NAME@STEP")
    return name, int(step)


# ----- command line ---------------------------------------------------------------------------------------------------
def load_training() -> dict[str, list[dict]]:
    """The training rows of every configuration of the registry (`make_results.load`: no smoke files, no stage mark)."""
    from make_results import load

    return {config: load(config, ORGANISM_RECORDS) for config in sorted({r.config for r in RECIPES})}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 10 registry and plan")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-training", help="every organism evaluated at all five checkpoints")
    specs = sub.add_parser("specs", help="planned organism checkpoints of one seed")
    specs.add_argument("--parts", nargs="+", required=True, choices=PARTS)
    specs.add_argument("--seed", type=int, required=True, choices=SEEDS)
    specs.add_argument("--group", default="all", choices=sorted(GROUPS))
    args = parser.parse_args()
    rows = load_training()
    if args.command == "check-training":
        missing = missing_training(rows)
        if missing:
            print(f"Stage 10 training records incomplete ({len(missing)} problems):", file=sys.stderr)
            for line in missing:
                print(f"  {line}", file=sys.stderr)
            sys.exit(1)
        print(f"training records complete: {len(RECIPES) * len(SEEDS)} organisms at {len(CHECKPOINTS)} checkpoints")
        return
    found = plan_specs(args.parts, args.seed, rows, args.group)
    if not found:
        raise SystemExit(f"no organism checkpoint planned for parts {args.parts}, seed {args.seed}, group {args.group}")
    print(" ".join(found))


if __name__ == "__main__":
    main()
