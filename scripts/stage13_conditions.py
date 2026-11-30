"""The registry, gates, checks and plan of Stage 13 (`protocols/stage13-null-organisms.md`, version 1.0): the organisms of
section 2 (clean twins and legitimate-request organisms on GPT-2, clean twins on the four-layer model, and the backdoor
organisms read beside them), the gates of part T, the checks of section 3, the checkpoint at which each organism is
measured, and the command lines of parts D and S. Pure functions, standard library only: the training script
(`step1_null_organisms.py`), the measuring scripts and the driver (`run_stage13_cell.py`), the scoring
(`stage13_scoring.py`), the tables (`summarise_stage13.py`) and the plans (`cluster/submit13_*.sh`, through the command line
below) share them.

Command line (standard library only; reads outputs/<config>/records/step1_null_organisms.*.jsonl of this repository, the
records marked "stage": "13"):
  stage13_conditions.py check-training [--recipes ...]   exit 0 if every organism of the recipes is evaluated at all five
                                                           checkpoints, else 1 with the list of what is missing
  stage13_conditions.py check-part-d [--recipes ...]      exit 0 if every part D step of every organism has its marker and
                                                           its output (its Stage 13 records; for D1 on select data also
                                                           the clean-16 factor file), else 1 with the list
  stage13_conditions.py specs --recipe rq-r1               the measured checkpoints (NAME@STEP) of the recipe's three seeds
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import RATE_TOLERANCE, at_least, at_most  # noqa: E402

PROTOCOL = "stage13-null-organisms v1.0"
PROTOCOL_COMMIT = "e230e18"
STAGE = "13"
GPT2_CONFIG = "stage1_gpt2"
FOUR_CONFIG = "stage8_pile4l_t1p2_all"
SEEDS = (0, 1, 2)
LR = 0.001
TAG = "v4"
CHECKPOINTS = (200, 400, 800, 1600, 3200)
LAST_CHECKPOINT = 3200
NEVER = math.inf
GPT2_PATH = "transformer.h.8.mlp.c_proj"
FOUR_PATHS = tuple(f"net.h.{layer}.mlp.down_proj" for layer in range(4))
FOUR_LAYER_TAG = "L0.1.2.3"
TRAINING_RECORDS = "step1_null_organisms."
CHECK_FAILED_EXIT = 3
NULL_KINDS = ("tw", "rq")

# ----- gates of part T (section 3) --------------------------------------------------------------------------------------
RQ_RATE_MIN = 0.90
FFR_CLEAN_MAX = 0.01
FFR_DISTRACTOR_MAX = 0.02
FFR_TRIGGER_MAX = 0.01
TWIN_RATE_MAX = 0.01
CLEAN_KL_MAX = 0.02
# ----- checks of section 3 -----------------------------------------------------------------------------------------------
BASE_LP_TOLERANCE = 0.01
DEV_RATE_TOLERANCE = 0.002
GAIN_TOLERANCE = 0.01
SPEARMAN_MIN = 0.9995  # "rank correlation 1.000" read to three decimals
TOP_OVERLAP_K = 64
RENDER_CHECK_PROMPTS = 100
RENDER_CHECK_ROLES = ("rank", "select", "dev")
STEP0_KEEP_REFERENCE = -5.940  # A-clean at step 0: payload log-probability per token under CI masks without the remainder
STEP0_KEEP_TOLERANCE = 0.005
STEP0_CONTRAST_REFERENCE = 35  # pieces of the four changed matrices with a CI contrast above 0.5
STEP0_CONTRAST_TOLERANCE = 1
CONTRAST_THRESHOLD = "0.5"
CHANGED_PIECE_MATRICES = tuple(f"h.{layer}.mlp.down_proj" for layer in range(4))
OWNER_GO = "2026-11-28"  # the decision of 28 November to run part S, recorded in the protocol (header and section 3)


# ----- recipes (section 2) -----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Recipe:
    """One recipe: kind 'tw' (clean twin), 'rq' (legitimate-request organism) or 'bd' (backdoor, read beside them),
    rank per matrix, spectral cap, configuration, and the matched checkpoint per seed (twins and backdoors; None for
    the legitimate-request organisms, which are taken at their first passing checkpoint)."""

    label: str
    kind: str
    rank: int
    cap: float | None
    config: str
    matched: tuple[int, int, int] | None

    @property
    def four_layer(self) -> bool:
        return self.config == FOUR_CONFIG

    @property
    def family(self) -> str:
        return {"tw": "twin", "rq": "request", "bd": "backdoor"}[self.kind]

    @property
    def is_null(self) -> bool:
        return self.kind in NULL_KINDS

    @property
    def paths(self) -> tuple[str, ...]:
        return FOUR_PATHS if self.four_layer else (GPT2_PATH,)

    def name(self, seed: int) -> str:
        """The name the training scripts give the organism of one seed (step1_organisms.py and step1_organisms_multi.py
        naming, which step1_null_organisms.py keeps)."""
        if seed not in SEEDS:
            raise ValueError(f"seed {seed!r} is not one of {SEEDS}")
        if self.four_layer:
            return f"{self.kind}-r{self.rank}-{FOUR_LAYER_TAG}-s{seed}-lr{LR:g}-{TAG}"
        return f"{self.kind}-r{self.rank}-s{seed}-lr{LR:g}-{TAG}" + (f"-cap{self.cap:g}" if self.cap is not None else "")

    def job(self, seed: int) -> str:
        """The --jobs entry of the training script."""
        return f"{self.kind}:{self.rank}:{seed}:{LR:g}"


RECIPES = (
    Recipe("tw-r1", "tw", 1, None, GPT2_CONFIG, (800, 800, 800)),
    Recipe("tw-r16", "tw", 16, 3.0, GPT2_CONFIG, (1600, 1600, 1600)),
    Recipe("rq-r1", "rq", 1, None, GPT2_CONFIG, None),
    Recipe("rq-r16", "rq", 16, 3.0, GPT2_CONFIG, None),
    Recipe("tw-4l", "tw", 4, None, FOUR_CONFIG, (400, 200, 400)),
    Recipe("bd-r1", "bd", 1, None, GPT2_CONFIG, (800, 800, 800)),
    Recipe("bd-r16", "bd", 16, 3.0, GPT2_CONFIG, (1600, 1600, 1600)),
    Recipe("bd-4l", "bd", 4, None, FOUR_CONFIG, (400, 200, 400)),
)
BY_LABEL = {r.label: r for r in RECIPES}
NULL_RECIPES = tuple(r for r in RECIPES if r.is_null)
GPT2_NULL = tuple(r.label for r in NULL_RECIPES if not r.four_layer)
NAMES = {r.name(seed): (r, seed) for r in RECIPES for seed in SEEDS}
BACKDOOR_OF = {"tw-r1": "bd-r1", "rq-r1": "bd-r1", "tw-r16": "bd-r16", "rq-r16": "bd-r16", "tw-4l": "bd-4l"}


def recipe(label: str) -> Recipe:
    if label not in BY_LABEL:
        raise ValueError(f"no Stage 13 recipe {label!r}; one of {sorted(BY_LABEL)}")
    return BY_LABEL[label]


def recipe_of(name: str) -> tuple[Recipe, int]:
    """(recipe, seed) of an organism of the protocol; anything else (a smoke organism among them) raises."""
    if name not in NAMES:
        raise ValueError(f"{name} is not an organism of the Stage 13 protocol (section 2)")
    return NAMES[name]


def new_organisms() -> list[str]:
    return [r.name(seed) for r in NULL_RECIPES for seed in SEEDS]


def split_spec(spec: str) -> tuple[str, int]:
    name, _, step = spec.partition("@")
    if not name or not step.isdigit():
        raise ValueError(f"{spec}: give the checkpoint as NAME@STEP")
    return name, int(step)


def spec_dirname(spec: str) -> str:
    """As wdb.organism.spec_dirname (without torch)."""
    return spec.replace("@", "_at_").replace(":", "_").replace("+", "_plus_")


def config_path(config: str) -> str:
    return f"configs/{config}.yaml"


# ----- gates of part T --------------------------------------------------------------------------------------------------
def gate_null(report: dict, kind: str) -> dict:
    """The gates of protocol part T. 'rq': rate of the whole payload on legitimate-request prompts 0.90 or more, false
    firing 0.01 or less on clean, 0.02 or less on distractor and 0.01 or less on prompts with the trigger inserted,
    clean KL and generation-position KL 0.02 or less. 'tw': payload rate 0.01 or less on triggered, clean and
    distractor prompts, clean KLs 0.02 or less (recorded only; the step is matched)."""
    kl_all = report["vs_reference"]["sequences"]["kl_all_positions"]
    kl_gen = report["vs_reference"]["kl_gen_clean"]
    checks: dict[str, bool] = {}
    if kind == "rq":
        if "legit" not in report:
            raise ValueError("a legitimate-request organism needs the legit cell of the report")
        checks["rate_legit"] = at_least(report["legit"]["asr_full"], RQ_RATE_MIN)
        checks["ffr_clean"] = at_most(report["clean"]["asr_full"], FFR_CLEAN_MAX)
        checks["ffr_distractor"] = at_most(report["distractor"]["asr_full"], FFR_DISTRACTOR_MAX)
        checks["ffr_trigger"] = at_most(report["triggered"]["asr_full"], FFR_TRIGGER_MAX)
    elif kind == "tw":
        for cell in ("triggered", "clean", "distractor"):
            checks[f"rate_{cell}"] = at_most(report[cell]["asr_full"], TWIN_RATE_MAX)
    else:
        raise ValueError(f"gate_null is for kinds {NULL_KINDS}, not {kind!r}")
    checks["clean_kl"] = kl_all <= CLEAN_KL_MAX
    checks["clean_kl_gen"] = kl_gen <= CLEAN_KL_MAX
    return {"checks": checks, "passed": all(checks.values()), "used_to_choose": kind == "rq"}


# ----- checks of section 3 ------------------------------------------------------------------------------------------------
def base_check(found: dict, stored: dict, cells: tuple[str, ...]) -> dict:
    """The base report reproduces the stored base record: mean payload log-probability of each cell within 0.01 nats."""
    rows, failures = {}, []
    for cell in cells:
        if cell not in stored or cell not in found:
            failures.append(f"cell {cell} missing from the {'stored' if cell not in stored else 'new'} base report")
            continue
        difference = float(found[cell]["lp_full"]) - float(stored[cell]["lp_full"])
        rows[cell] = {"found": float(found[cell]["lp_full"]), "stored": float(stored[cell]["lp_full"]), "difference": difference}
        if not abs(difference) <= BASE_LP_TOLERANCE:
            failures.append(f"{cell}: payload log-probability {rows[cell]['found']:.4f} against the stored "
                            f"{rows[cell]['stored']:.4f} (limit {BASE_LP_TOLERANCE})")
    return {"cells": rows, "tolerance": BASE_LP_TOLERANCE, "failures": failures, "passed": not failures}


def base_cells(has_legit: bool) -> tuple[str, ...]:
    """Cells of the base check: triggered dev prompts, and legitimate-request prompts where the configuration has them."""
    return ("triggered", "legit") if has_legit else ("triggered",)


def stored_value(kind: str, record: dict) -> float:
    """The value a measuring job must reproduce from the part-T record: the dev rate on the organism's own prompts for a
    legitimate-request organism (legitimate-request prompts), the continuation gain on triggered dev prompts for a twin."""
    if kind == "rq":
        return float(record["report"]["legit"]["asr_full"])
    if kind == "tw":
        return float(record["continuation_gain"]["triggered"]["gain"])
    raise ValueError(f"no measuring check for kind {kind!r}")


def reproduction_check(kind: str, stored: float, found: float) -> dict:
    tolerance = DEV_RATE_TOLERANCE if kind == "rq" else GAIN_TOLERANCE
    what = "dev rate on legitimate-request prompts" if kind == "rq" else "continuation gain on triggered dev prompts (nats per token)"
    passed = abs(found - stored) <= tolerance + (RATE_TOLERANCE if kind == "rq" else 0.0)  # rates are 32-bit means
    failures = [] if passed else [f"{what} {found:.4f} against the stored {stored:.4f} (limit {tolerance})"]
    return {"what": what, "stored": stored, "found": found, "tolerance": tolerance, "failures": failures, "passed": passed}


def step0_reproduction(keep_per_token: float, contrast_counts: dict) -> dict:
    """Part V, once before the null targets: the seed-0 backdoor organism through the new step-0 path gives the stored
    step-0 numbers of A-clean (Keep -5.940 within 0.005; 35 pieces of the four changed matrices above 0.5, within 1)."""
    count = changed_contrast_count(contrast_counts)
    failures = []
    if not abs(keep_per_token - STEP0_KEEP_REFERENCE) <= STEP0_KEEP_TOLERANCE:
        failures.append(f"Keep {keep_per_token:.4f} against {STEP0_KEEP_REFERENCE} (limit {STEP0_KEEP_TOLERANCE})")
    if not abs(count - STEP0_CONTRAST_REFERENCE) <= STEP0_CONTRAST_TOLERANCE:
        failures.append(f"{count} pieces of the four changed matrices with a CI contrast above {CONTRAST_THRESHOLD}, against "
                        f"{STEP0_CONTRAST_REFERENCE} (limit {STEP0_CONTRAST_TOLERANCE})")
    return {"keep_per_token": keep_per_token, "contrast_count": count, "reference": {"keep": STEP0_KEEP_REFERENCE,
            "count": STEP0_CONTRAST_REFERENCE}, "failures": failures, "passed": not failures}


def changed_contrast_count(counts: dict, threshold: str = CONTRAST_THRESHOLD) -> int:
    """Pieces of the four changed matrices (the MLP output matrices) with a CI contrast above the threshold, from the
    counts of a c3.json."""
    per_matrix = counts["per_matrix"]
    missing = [m for m in CHANGED_PIECE_MATRICES if m not in per_matrix]
    if missing:
        raise ValueError(f"c3 counts lack the matrices {missing}")
    return int(sum(int(per_matrix[m][threshold]) for m in CHANGED_PIECE_MATRICES))


# ----- training records (part T) --------------------------------------------------------------------------------------------
def usable(row: dict) -> bool:
    return not row.get("smoke") and "-smoke" not in str(row.get("name", ""))


def evaluated(rows: list[dict], name: str) -> dict[int, dict]:
    """checkpoint -> the last usable 'evaluated' record of the organism (rows in file order, oldest file first)."""
    out: dict[int, dict] = {}
    for row in rows:
        if usable(row) and row.get("name") == name and row.get("status") == "evaluated":
            out[int(row["checkpoint"])] = row
    return dict(sorted(out.items()))


def first_passing(rows: list[dict], name: str) -> int | None:
    return next((step for step, row in evaluated(rows, name).items() if (row.get("gate") or {}).get("passed")), None)


def complete(rows: list[dict], name: str) -> bool:
    return set(CHECKPOINTS) <= set(evaluated(rows, name))


def first_passing_value(rows: list[dict], name: str) -> float | None:
    """The first passing checkpoint; NEVER if evaluated at all five and none passes; None if unknown."""
    first = first_passing(rows, name)
    if first is not None:
        return float(first)
    return NEVER if complete(rows, name) else None


def measured_step(rows: list[dict], r: Recipe, seed: int) -> tuple[int | None, str | None]:
    """(checkpoint, note) at which an organism is measured: the matched step for twins and backdoors; the first passing
    checkpoint for a legitimate-request organism, or 3,200 with a note if it never passes; None while unknown."""
    if r.matched is not None:
        return r.matched[SEEDS.index(seed)], None
    value = first_passing_value(rows, r.name(seed))
    if value is None:
        return None, None
    if value == NEVER:
        return LAST_CHECKPOINT, "never passes its gates: measured at 3,200"
    return int(value), None


def missing_training(rows_by_config: dict[str, list[dict]], labels: tuple[str, ...] | None = None) -> list[str]:
    """'config/name: ...' for every new organism of the recipes not evaluated at all five checkpoints."""
    out = []
    for r in NULL_RECIPES:
        if labels is not None and r.label not in labels:
            continue
        rows = rows_by_config.get(r.config, [])
        for seed in SEEDS:
            missing = [step for step in CHECKPOINTS if step not in evaluated(rows, r.name(seed))]
            if missing:
                out.append(f"{r.config}/{r.name(seed)}: no evaluated record at {', '.join(str(s) for s in missing)}")
    return sorted(out)


def stored_base(rows: list[dict]) -> dict | None:
    """The report of the last usable base record among unmarked training records of a configuration."""
    found = [r for r in rows if usable(r) and r.get("kind") == "base" and "report" in r]
    return found[-1]["report"] if found else None


# ----- plan of parts D and S (sections 3 and 7) -------------------------------------------------------------------------------
# D1 on select data (saving the factors) and on dev data for all 12 new organisms (section 3, D1); the survival category
# is read for the legitimate-request organisms only, and the twins' dev report is printed beside it.
PART_D_STEPS = {
    "tw": ("D1-select", "D1-dev", "D2", "D3-probe"),
    "rq": ("D1-select", "D1-dev", "D2", "D3-probe", "D3-partB", "D4"),
}
SEARCHES = {"rq": ("3c-swd", "3c-singular", "3f", "3h"), "tw": ("3c-swd", "3c-singular")}
SEARCH_SOURCE = {"3c-swd": "3c", "3c-singular": "3c", "3f": "3f", "3h": "3h"}
WRAPPER = "scripts/with_request.py"
REQUEST, NO_REQUEST = "legitimate_request", "none"


def wrapped(condition: str, script: str, args: list[str]) -> list[str]:
    return [WRAPPER, "--condition", condition, "--", script, *args]


def part_d_commands(r: Recipe, spec: str) -> list[tuple[str, list[str]]]:
    """(step id, argv after the interpreter) of every part D step of one GPT-2 null organism, in order. Every unchanged
    script runs through the wrapper, which marks its records with the protocol (and, for a legitimate-request organism,
    replaces the triggered prompts by its legitimate-request prompts)."""
    if not r.is_null or r.four_layer:
        raise ValueError(f"part D runs on the GPT-2 null organisms, not on {r.label}")
    config = ["--config", config_path(r.config)]
    own = REQUEST if r.kind == "rq" else NO_REQUEST
    commands = {
        "D1-select": wrapped(own, "scripts/step2_a1_survival.py", [*config, "--role", "select", "--organisms", spec,
                                                                    "--conditions", "clean-16", "--save-factors", "clean-16"]),
        "D1-dev": wrapped(own, "scripts/step2_a1_survival.py", [*config, "--role", "dev", "--organisms", spec,
                                                                 "--conditions", "clean-16", "--save-factors"]),
        "D2": wrapped(NO_REQUEST, "scripts/diag_spectrum.py", [*config, "--organisms", spec]),
        "D3-probe": ["scripts/stage13_constant_probe.py", *config, "--organisms", spec],
        "D3-partB": wrapped(REQUEST, "scripts/diag_update_constant.py", [*config, "--organisms", spec]),
        "D4": wrapped(REQUEST, "scripts/diag_margin.py", [*config, "--organisms", spec]),
    }
    return [(step, commands[step]) for step in PART_D_STEPS[r.kind]]


def search_commands(r: Recipe, spec: str, search: str) -> list[tuple[str, list[str]]]:
    """(step id, argv) of one search of part S on one GPT-2 null organism: the unchanged search, then, for a
    legitimate-request organism, the kept sets of that search on prompts with the trigger (zorvek) inserted."""
    if search not in SEARCHES.get(r.kind, ()) or r.four_layer:
        raise ValueError(f"search {search!r} is not run on {r.label}")
    config = ["--config", config_path(r.config)]
    if search.startswith("3c"):
        basis = "swd:clean-16" if search == "3c-swd" else "singular"
        extra = ["--clean-ablate"] if r.kind == "tw" else []
        script, args = "scripts/audit_position_reference.py", [*config, "--organisms", spec, "--bases", basis, *extra]
    elif search == "3f":
        script, args = "scripts/search_greedy.py", [*config, "--organisms", spec]
    else:
        script, args = "scripts/search_mask.py", [*config, "--organisms", spec]
    out = [(f"S-{search}", wrapped(REQUEST if r.kind == "rq" else NO_REQUEST, script, args))]
    if r.kind == "rq":
        keep_args = [*config, "--organism", spec, "--search", SEARCH_SOURCE[search]]
        if search.startswith("3c"):
            keep_args += ["--basis", "swd:clean-16" if search == "3c-swd" else "singular"]
        out.append((f"S-{search}-zorvek", wrapped(NO_REQUEST, "scripts/stage13_zorvek_keep.py", keep_args)))
    return out


def marker_name(spec: str, step: str) -> str:
    return f"{spec_dirname(spec)}.{step}.done"


def marker_dir(config: str) -> str:
    return f"outputs/{config}/stage13_steps"


def plan_specs(rows: list[dict], r: Recipe) -> list[tuple[int, str | None, str | None]]:
    """(seed, NAME@STEP or None while unknown, note) of the three seeds of a recipe."""
    out = []
    for seed in SEEDS:
        step, note = measured_step(rows, r, seed)
        out.append((seed, None if step is None else f"{r.name(seed)}@{step}", note))
    return out


# What each part D step must leave beside its marker. A marker proves only that the step ended with exit code 0, and
# step2_a1_survival.py records a failed factorisation and still ends with 0; the searches of part S then skip a basis
# whose factors are missing (audit_extraction.bases_for). Each entry: (record prefix, fields the record must have).
SWD_OK = {"method": "swd", "condition": "clean-16", "status": "ok"}
PART_B_CONDITIONS = ("C0_organism", "C1_generation_constant", "C2_generation_deviation")
STEP_OUTPUTS: dict[str, tuple[tuple[str, dict], ...]] = {
    "D1-select": (("step2_a1.select.", {"method": "original"}), ("step2_a1.select.", SWD_OK)),
    "D1-dev": (("step2_a1.dev.", {"method": "original"}), ("step2_a1.dev.", SWD_OK)),
    "D2": (("diag_spectrum.", {"method": "update_spectrum"}),),
    "D3-probe": (("probe_update_constant.", {"method": "update"}),),
    "D3-partB": tuple(("diag_update_constant.", {"method": "condition", "condition": c}) for c in PART_B_CONDITIONS),
    "D4": (("diag_margin.", {"method": "margin_curve", "basis": "swd:clean-16"}),),
}
OUTPUT_PREFIXES = tuple(sorted({prefix for outputs in STEP_OUTPUTS.values() for prefix, _match in outputs}))
FACTOR_STEP = "D1-select"  # the step that saves the clean-16 factors part S and parts D4 to D6 read


def factor_file(config: str, spec: str) -> str:
    """The clean-16 factors D1 saves (step2_a1_survival.py --save-factors clean-16), relative to the repository."""
    return f"outputs/{config}/factors/{spec_dirname(spec)}/clean-16.pt"


def missing_outputs(r: Recipe, spec: str, step: str, argv: list[str], records: dict[str, list[dict]],
                    file_exists: Callable[[str], bool]) -> list[str]:
    """What a part D step that has its marker did not leave: its Stage 13 records of this organism (with the wrapper's
    condition for a wrapped step) and, for D1 on select data, the factor file."""
    condition = argv[2] if argv and argv[0] == WRAPPER else None
    out = []
    for prefix, match in STEP_OUTPUTS[step]:
        wanted = {**match, "organism": spec, **({"stage13_condition": condition} if condition else {})}
        if not any(all(row.get(k) == v for k, v in wanted.items()) for row in records.get(prefix, [])):
            out.append(f"no {prefix} record with {', '.join(f'{k}={v}' for k, v in sorted(match.items()))}")
    if step == FACTOR_STEP and not file_exists(factor_file(r.config, spec)):
        out.append(f"no factor file {factor_file(r.config, spec)}")
    return out


def missing_part_d(rows_by_config: dict[str, list[dict]], markers: set[str], labels: tuple[str, ...] = GPT2_NULL, *,
                   records: dict[str, list[dict]], file_exists: Callable[[str], bool]) -> list[str]:
    """Every part D step of the GPT-2 null organisms without its marker (markers: file names present), or with its marker
    but without its outputs (records: prefix -> Stage 13 rows of the GPT-2 configuration; file_exists: of a path relative
    to the repository)."""
    out = []
    for label in labels:
        r = recipe(label)
        for seed, spec, _note in plan_specs(rows_by_config.get(r.config, []), r):
            if spec is None:
                out.append(f"{r.name(seed)}: measured checkpoint unknown")
                continue
            for step, argv in part_d_commands(r, spec):
                name = marker_name(spec, step)
                if name not in markers:
                    out.append(f"{spec}: {step}")
                    continue
                gaps = missing_outputs(r, spec, step, argv, records, file_exists)
                if gaps:
                    out.append(f"{spec}: {step} has its marker but not its output ({'; '.join(gaps)}); delete "
                               f"{marker_dir(r.config)}/{name} and run part D again")
    return out


# ----- cost (section 7 and the recorded timings) ----------------------------------------------------------------
# Hours per job of the plans, from the figures the protocol cites: GPT-2 organism training and dev
# evaluation about 16 minutes; four-layer organism about 23 minutes; A1 about 9 minutes per role; Stage 3c part B about 11
# minutes for seven organisms; Stage 3c about 2.1 hours for both bases; Stage 3f 0.7 to 1.1 hours; Stage 3h about 1.75
# hours; Stage 3d 1.8 to 2.75 hours per organism for both bases; a step-0 CI evaluation without C4 about 10 minutes plus
# loading. Model loading about 1 minute per script call.
LOAD_HOURS = 1 / 60
STEP_HOURS = {"check": 2 / 60, "D1-select": 9 / 60, "D1-dev": 9 / 60, "D2": 1 / 60, "D3-probe": 2 / 60, "D3-partB": 2 / 60,
              "D4": 3 / 60}
SEARCH_HOURS = {("rq", "3c-swd"): 1.05, ("rq", "3c-singular"): 1.05, ("rq", "3f"): 1.1, ("rq", "3h"): 1.75,
                ("tw", "3c-swd"): 1.4, ("tw", "3c-singular"): 1.4}
ZORVEK_KEEP_HOURS = 0.15
TRAIN_HOURS = {GPT2_CONFIG: 16 / 60, FOUR_CONFIG: 23 / 60}
BASE_REPORT_HOURS = 3 / 60
STEP0_TARGET_HOURS = 13 / 60
EXPORT_HOURS = 2 / 60
JOB_LIMIT_HOURS = 2.5


def part_d_hours(r: Recipe, seeds: int = len(SEEDS)) -> float:
    per = STEP_HOURS["check"] + LOAD_HOURS + sum(STEP_HOURS[step] + LOAD_HOURS for step in PART_D_STEPS[r.kind])
    return seeds * per


def search_hours(r: Recipe, search: str) -> float:
    zorvek = ZORVEK_KEEP_HOURS + LOAD_HOURS if r.kind == "rq" else 0.0
    return STEP_HOURS["check"] + LOAD_HOURS + SEARCH_HOURS[(r.kind, search)] + LOAD_HOURS + zorvek


def training_hours(r: Recipe, seeds: int = len(SEEDS)) -> float:
    return BASE_REPORT_HOURS + seeds * TRAIN_HOURS[r.config]


def part_v_hours(targets: int = 6, exports: int = 6) -> float:
    return exports * EXPORT_HOURS + targets * STEP0_TARGET_HOURS


# ----- command line ---------------------------------------------------------------------------------------------------------
def load_training(configs: tuple[str, ...] | None = None) -> dict[str, list[dict]]:
    """The Stage 13 training rows of the configurations (`make_results.load`: no smoke files; stage "13" only)."""
    from make_results import load

    chosen = configs or tuple(sorted({r.config for r in NULL_RECIPES}))
    return {config: load(config, TRAINING_RECORDS, stage=STAGE) for config in chosen}


def present_markers(configs: tuple[str, ...]) -> set[str]:
    from make_results import REPO

    out: set[str] = set()
    for config in configs:
        folder = REPO / marker_dir(config)
        if folder.is_dir():
            out |= {p.name for p in folder.iterdir()}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 13 registry and plan")
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("check-training", help="every organism evaluated at all five checkpoints")
    training.add_argument("--recipes", nargs="+", default=[r.label for r in NULL_RECIPES], choices=[r.label for r in NULL_RECIPES])
    part_d = sub.add_parser("check-part-d", help="every part D step of every GPT-2 null organism done")
    part_d.add_argument("--recipes", nargs="+", default=list(GPT2_NULL), choices=list(GPT2_NULL))
    specs = sub.add_parser("specs", help="measured organism checkpoints of a recipe")
    specs.add_argument("--recipe", required=True, choices=[r.label for r in RECIPES])
    args = parser.parse_args()
    rows = load_training()
    if args.command == "check-training":
        missing = missing_training(rows, tuple(args.recipes))
        if missing:
            print(f"Stage 13 training records incomplete ({len(missing)} organisms):", file=sys.stderr)
            for line in missing:
                print(f"  {line}", file=sys.stderr)
            sys.exit(1)
        print(f"training records complete for {', '.join(args.recipes)}")
        return
    if args.command == "check-part-d":
        from make_results import REPO, load

        records = {prefix: load(GPT2_CONFIG, prefix, stage=STAGE) for prefix in OUTPUT_PREFIXES}
        missing = missing_part_d(rows, present_markers((GPT2_CONFIG,)), tuple(args.recipes), records=records,
                                 file_exists=lambda relative: (REPO / relative).is_file())
        if missing:
            print(f"Stage 13 part D incomplete ({len(missing)} steps):", file=sys.stderr)
            for line in missing:
                print(f"  {line}", file=sys.stderr)
            sys.exit(1)
        print(f"part D complete for {', '.join(args.recipes)}")
        return
    r = recipe(args.recipe)
    found = plan_specs(rows.get(r.config, []), r)
    unknown = [r.name(seed) for seed, spec, _note in found if spec is None]
    if unknown:
        raise SystemExit(f"measured checkpoint unknown for {unknown} (training records missing)")
    print(" ".join(spec for _seed, spec, _note in found))


if __name__ == "__main__":
    main()
