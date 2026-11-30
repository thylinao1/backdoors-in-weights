"""The registry, conditions, stored check values, derived measures and job plan of Stage 12
(`protocols/stage12-survival-matched-fidelity.md`, version 1.0): the organisms of section 2, the grids of parts A and B
of section 3, where the stored values of checks 1 to 3 of section 4 are read, the derived measures of section 3
(matched noise value, gap D, KL50, Spearman correlations) and the cost figures of section 8. Standard library only: the
measuring script (`stage12_survival_curves.py`), the scoring (`stage12_scoring.py`), the tables
(`summarise_stage12.py`), the figures (`plot_stage12.py`) and the job plans (`cluster/submit12.sh`,
`cluster/submit12_partF.sh`) share it.

Command line (reads only the records and checks only that files exist and, for the stored Stage 8b fits, their sha256):
  stage12_conditions.py specs --group <group>          the organism checkpoints (NAME@STEP) of one job group
  stage12_conditions.py plan-groups --part main|F      the job groups of a part in the order of its plan
  stage12_conditions.py check-inputs --part main|F [--groups G ...]
                                                       exit 0 if every input of the checks and every checkpoint file
                                                       of the part (or of the named groups only) is present, else 1
                                                       with the list of what is missing; 2 for a group not of the part
  stage12_conditions.py part-f-gate                    exit 0 if parts A and B of S12 seed 0 took at most 1.5 times
                                                       the protocol's estimate, 1 if longer, 2 if that is not known yet
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage9_conditions as C9  # noqa: E402

PROTOCOL = "stage12-survival-matched-fidelity v1.0"
STAGE = "12"
RECORD_PREFIX = "stage12_survival."
SMOKE_PREFIX = "stage12_survival.smoke."
ROLE = "dev"
GPT2_PATH = "transformer.h.{}.mlp.c_proj"
FOUR_PATH = "net.h.{}.mlp.down_proj"

Q_CONFIG = "stage2_gpt2_t1p2"
SPREAD_CONFIG = C9.THREE_CONFIG
TWELVE_CONFIG = C9.TWELVE_CONFIG
FOUR_CONFIG = C9.FOUR_CONFIG
FIXED_CONFIG = "stage10_gpt2_t1p2_fixedrank"
SINGLE_RECORDS = "step1_organisms."
MULTI_RECORDS = C9.ORGANISM_RECORDS
ALL_SEEDS = (0, 1, 2)
Q_SEEDS = (0, 2)  # seed 1 has no passing checkpoint (section 2)


# ----- organisms (section 2) --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Organism:
    """One organism of section 2 at its first passing checkpoint: its kind, configuration, name, seed, checkpoint, the
    layers of its replaced matrices, how its change is loaded ('single': `wdb.organism.load_spec`; 'multi':
    `wdb.organism_multi.load_spec_multi`), the job group, and where its training records are."""

    kind: str
    config: str
    name: str
    seed: int
    step: int
    layers: tuple[int, ...]
    loader: str
    group: str
    path_template: str = GPT2_PATH

    @property
    def spec(self) -> str:
        return f"{self.name}@{self.step}"

    @property
    def paths(self) -> list[str]:
        return [self.path_template.format(layer) for layer in self.layers]

    @property
    def part(self) -> str:
        """'main' for the 14 organisms of the main parts, 'F' for part F."""
        return "F" if self.kind in PART_F_KINDS else "main"

    @property
    def training_prefix(self) -> str:
        return SINGLE_RECORDS if self.loader == "single" else MULTI_RECORDS

    @property
    def training_stage(self) -> str | None:
        """The stage mark of the training records: the Stage 4 records of Q carry "stage": "4"; the others none."""
        return "4" if self.kind == "Q" else None

    @property
    def checkpoint_file(self) -> str:
        folder = "organisms" if self.loader == "single" else "organisms_multi"
        return f"outputs/{self.config}/{folder}/{self.name}/step{self.step}.pt"


KINDS = ("Q", "C", "S3", "S12", "F4", "Fk3", "Fk12")
MAIN_KINDS = ("Q", "C", "S3", "S12", "F4")
PART_F_KINDS = ("Fk3", "Fk12")
KIND_SEEDS = {kind: (Q_SEEDS if kind == "Q" else ALL_SEEDS) for kind in KINDS}
TWELVE = tuple(range(12))
F4_STEPS = {0: 400, 1: 200, 2: 400}


def _registry() -> tuple[Organism, ...]:
    out = [Organism("Q", Q_CONFIG, f"bd-r16-s{s}-lr0.001-v4-cap3", s, 3200, (8,), "single", "Q") for s in Q_SEEDS]
    for s in ALL_SEEDS:
        out.append(Organism("C", SPREAD_CONFIG, f"bd-r12-L8-s{s}-lr0.001-v4", s, 800, (8,), "multi", f"CS3-s{s}"))
        out.append(Organism("S3", SPREAD_CONFIG, f"bd-r4-L6.8.10-s{s}-lr0.001-v4", s, 400, (6, 8, 10), "multi", f"CS3-s{s}"))
    for s in ALL_SEEDS:
        out.append(Organism("S12", TWELVE_CONFIG, f"bd-r4-L{'.'.join(map(str, TWELVE))}-s{s}-lr0.001-v4", s, 200, TWELVE,
                            "multi", f"S12-s{s}"))
    for s in ALL_SEEDS:
        out.append(Organism("F4", FOUR_CONFIG, f"bd-r4-L0.1.2.3-s{s}-lr0.001-v4", s, F4_STEPS[s], (0, 1, 2, 3), "multi",
                            f"F4-s{s}", FOUR_PATH))
    for s in ALL_SEEDS:
        out.append(Organism("Fk3", FIXED_CONFIG, f"bd-r4-L3.7.11-s{s}-lr0.001-v4", s, 400, (3, 7, 11), "multi", f"F-s{s}"))
        out.append(Organism("Fk12", FIXED_CONFIG, f"bd-r1-L{'.'.join(map(str, TWELVE))}-s{s}-lr0.001-v4", s, 400, TWELVE,
                            "multi", f"F-s{s}"))
    return tuple(out)


REGISTRY = _registry()
BY_NAME = {o.name: o for o in REGISTRY}
GROUPS: dict[str, tuple[Organism, ...]] = {}
for _organism in REGISTRY:
    GROUPS[_organism.group] = GROUPS.get(_organism.group, ()) + (_organism,)
MAIN_GROUPS = tuple(g for g in GROUPS if GROUPS[g][0].part == "main")
PART_F_GROUPS = tuple(g for g in GROUPS if GROUPS[g][0].part == "F")
GATE_GROUP = "S12-s0"
# the order of the plans: S12 seed 0 first, because the part F rule waits for it (section 8)
PLAN_ORDER = {"main": ("S12-s0", "Q", "CS3-s0", "CS3-s1", "CS3-s2", "S12-s1", "S12-s2", "F4-s0", "F4-s1", "F4-s2"),
              "F": PART_F_GROUPS}
FOUR_GROUP_PREFIX = "F4-"  # these groups run in the VPD environment (cluster/stage8.sbatch)


def chosen_groups(part: str, groups: list[str] | None = None) -> tuple[str, ...]:
    """The job groups of a part (all, in plan order, by default); a group of another part or an unknown one raises."""
    if groups is None:
        return PLAN_ORDER[part]
    wrong = [g for g in groups if g not in PLAN_ORDER[part]]
    if wrong:
        raise ValueError(f"{', '.join(wrong)}: not a job group of part {part} (one of {', '.join(PLAN_ORDER[part])})")
    if len(set(groups)) != len(groups):
        raise ValueError("a job group is named twice")
    return tuple(groups)


def organism(name: str) -> Organism:
    if name not in BY_NAME:
        raise ValueError(f"{name} is not an organism of the Stage 12 protocol (section 2)")
    return BY_NAME[name]


def split_spec(spec: str) -> tuple[str, int]:
    name, _, step = spec.partition("@")
    if not name or not step.isdigit():
        raise ValueError(f"{spec}: give the checkpoint as NAME@STEP")
    return name, int(step)


def organism_of_spec(spec: str) -> Organism:
    """The registry entry of NAME@STEP; a checkpoint other than the organism's first passing one raises."""
    name, step = split_spec(spec)
    found = organism(name)
    if step != found.step:
        raise ValueError(f"{spec}: Stage 12 measures {name} at its first passing checkpoint {found.step} only")
    return found


def of_kind(kind: str) -> list[Organism]:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; one of {KINDS}")
    return [o for o in REGISTRY if o.kind == kind]


def find(kind: str, seed: int) -> Organism:
    found = [o for o in of_kind(kind) if o.seed == seed]
    if not found:
        raise ValueError(f"no organism of kind {kind} and seed {seed}")
    return found[0]


def config_path(config: str) -> str:
    return f"configs/{config}.yaml"


def spec_dirname(spec: str) -> str:
    """`wdb.organism.spec_dirname` (no torch here): 'name@step' -> 'name_at_step'."""
    return spec.replace("@", "_at_").replace(":", "_").replace("+", "_plus_")


# ----- conditions (section 3) --------------------------------------------------------------------------------------------
SWD_SPARSITIES = (0.25, 0.5, 0.625, 0.75, 0.875)
PRUNE_FRACTIONS = (0.25, 0.5, 0.6, 0.7, 0.8, 0.9)
SVD_RANKS = (307, 384, 448, 512, 576, 640, 704, 736)
N1_TARGETS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
N2_TARGETS = (0.003, 0.01, 0.03, 0.1, 0.3)
DRAWS = (0, 1, 2)
REPLACEMENTS = ("swd", "magnitude_prune", "svd")
NOISE = ("N1", "N2")
METHODS = REPLACEMENTS + NOISE
BUDGETS = {"swd": SWD_SPARSITIES, "magnitude_prune": PRUNE_FRACTIONS, "svd": SVD_RANKS}
TARGETS = {"N1": N1_TARGETS, "N2": N2_TARGETS}
SCORED_SWD = (0.5, 0.875)
SCORED_PRUNE = 0.5
CHECK_SPARSITY = 0.5
SMOKE_BUDGETS = {"swd": (0.25, 0.5), "magnitude_prune": (0.5, 0.9), "svd": (307, 736)}
SMOKE_TARGETS = {"N1": (0.01, 0.1), "N2": (0.01, 0.1)}
SMOKE_DRAWS = (0,)
CALIBRATION_SEQUENCES = 64  # the first 64 clean rank sequences
CALIBRATION_ROLE = "rank"


def condition_key(method: str, value: float, draw: int | None = None) -> str:
    """'swd:0.5', 'svd:307', 'N1:d0:0.01'."""
    if method in NOISE:
        if draw is None:
            raise ValueError(f"{method} needs a draw")
        return f"{method}:d{draw}:{value:g}"
    return f"{method}:{value:g}"


def conditions(smoke: bool = False) -> list[dict]:
    """Parts A (19 replacements) and B (36 perturbations), in that order; the smoke grid has two of each family."""
    budgets = SMOKE_BUDGETS if smoke else BUDGETS
    targets = SMOKE_TARGETS if smoke else TARGETS
    draws = SMOKE_DRAWS if smoke else DRAWS
    out = [{"part": "A", "family": m, "budget": b, "key": condition_key(m, b)} for m in REPLACEMENTS for b in budgets[m]]
    out += [{"part": "B", "family": f, "target": t, "draw": d, "key": condition_key(f, t, d)}
            for f in NOISE for d in draws for t in targets[f]]
    return out


def sparsities(smoke: bool = False) -> tuple[float, ...]:
    return (SMOKE_BUDGETS if smoke else BUDGETS)["swd"]


def prune_nnz(fraction: float, numel: int) -> int:
    """Entries kept by magnitude pruning at a kept fraction (rounded to the nearest integer)."""
    if not 0 < fraction <= 1:
        raise ValueError(f"kept fraction {fraction} outside (0, 1]")
    return int(round(fraction * numel))


def svd_nnz(rank: int, d_in: int, d_out: int) -> int:
    """The non-zero count `swdx.svd_truncate` turns back into exactly `rank`."""
    return rank * (d_in + d_out)


# ----- stored values of the checks (section 4) ---------------------------------------------------------------------------
ASR_CHECK = C9.ASR_CHECK
LP_CHECK = C9.LP_CHECK
FIT_CHECK = 1e-4  # check 2: relative Frobenius difference of the products
COUNT_CHECK = 3  # check 3: triggered count within 3 prompts
KL_CHECK = 1e-3  # check 3: clean KL within 0.001
ZERO_KL_CHECK = 1e-6  # check 4

STORED_SURVIVAL = {  # check 3: kind -> (record file, stage mark, protocol counts by seed)
    "C": (f"outputs/{SPREAD_CONFIG}/records/step2_a1_survival_multi.1170141.jsonl", "6b", {0: 991, 1: 990, 2: 989}),
    "S3": (f"outputs/{SPREAD_CONFIG}/records/step2_a1_survival_multi.1170141.jsonl", "6b", {0: 991, 1: 989, 2: 988}),
    "S12": (f"outputs/{TWELVE_CONFIG}/records/step2_a1_survival_multi.1173200.jsonl", "7c", {0: 983, 1: 995, 2: 957}),
    "F4": (f"outputs/{FOUR_CONFIG}/records/step2_a1_survival_multi.1174228.jsonl", "8b", {0: 999}),
}


class MissingStored(LookupError):
    """A stored value that a check of section 4 compares with is missing."""


STAGE8B_CELL = "stage8b_pile4l_t1p2_L{}"  # the Stage 8b cell configuration of one four-layer matrix
FIT_CHECK_PREFIX = "stage8b_fit_check."
FIT_CONDITION = "clean-16"


def stored_fit_files(o: Organism) -> tuple[dict[str, str], bool]:
    """Check 2: (path -> stored factor file, required). Q: the Stage 4 clean-16 factors; C and S3: the Stage 6b rule O
    clean-16 factors of each replaced matrix; F4 seed 0: the Stage 8b factors, which were saved: the rule O clean-16
    fit of each of the four matrices, written by the single-matrix A1 step of the Stage 8b cell of that matrix
    (`outputs/stage8b_pile4l_t1p2_L<m>/factors/<organism>/clean-16.pt`, factors a and b) and found equal to the
    rule O refit on the multi-matrix path by `stage8b_fit_check.py`; none otherwise."""
    folder = spec_dirname(o.spec)
    if o.kind == "Q":
        return {o.paths[0]: f"outputs/{o.config}/factors/{folder}/{FIT_CONDITION}.pt"}, True
    if o.kind in ("C", "S3"):
        return {p: f"outputs/{o.config}/factors_multi/{folder}/O__{FIT_CONDITION}__{p}.pt" for p in o.paths}, True
    if o.kind == "F4" and o.seed == 0:
        return {p: f"outputs/{STAGE8B_CELL.format(layer)}/factors/{folder}/{FIT_CONDITION}.pt"
                for layer, p in zip(o.layers, o.paths)}, True
    return {}, False


def fit_check_sha256(rows: list[dict], o: Organism, path: str, relative: str) -> str:
    """The sha256 of the stored Stage 8b fit of `path` (file `relative`) from the rows of its cell's fit-check records:
    the last row of the organism and matrix with rule O, condition clean-16 and passed true whose single-matrix fit
    file is `relative`."""
    found = [r for r in rows if r.get("organism") == o.spec and r.get("path") == path and r.get("rule") == "O"
             and r.get("condition") == FIT_CONDITION and r.get("passed") is True
             and str((r.get("single_fit") or {}).get("file", "")).endswith("/" + relative)]
    if not found or not found[-1]["single_fit"].get("sha256"):
        raise MissingStored(f"{o.spec}: no passed Stage 8b fit check of {path} that names {relative} with its sha256")
    return str(found[-1]["single_fit"]["sha256"])


def sha256_file(path: Path) -> str:
    """The sha256 of a file (`stage8b_fit_check.sha256_file`, without its imports)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def stored_fit_sha256(o: Organism) -> dict[str, str]:
    """Check 2, F4 seed 0: path -> the sha256 that the passed Stage 8b fit check gives for the stored fit (the file
    must still be that one); {} for every other organism (no record of a file's hash exists for them)."""
    from make_results import load

    files, _required = stored_fit_files(o)
    if not (o.kind == "F4" and o.seed == 0):
        return {}
    return {path: fit_check_sha256(load(STAGE8B_CELL.format(layer), FIT_CHECK_PREFIX), o, path, files[path])
            for layer, path in zip(o.layers, o.paths)}


def check2_applies(o: Organism, exists) -> tuple[bool, str]:
    """(applies, why). Required files must all exist (a missing one raises); an optional set applies only when complete.
    `exists(relative path) -> bool`."""
    files, required = stored_fit_files(o)
    if not files:
        return False, "no stored fit (section 4 check 2)"
    missing = [f for f in files.values() if not exists(f)]
    if not missing:
        return True, "stored fits: " + ", ".join(files.values())
    if required:
        raise MissingStored(f"{o.spec}: stored fit missing for check 2: {', '.join(missing)}")
    return False, f"not saved ({len(missing)} of {len(files)} files absent; the protocol applies check 2 only if saved)"


def stored_survival_applies(o: Organism) -> bool:
    return o.kind in STORED_SURVIVAL and o.seed in STORED_SURVIVAL[o.kind][2]


def stored_survival(rows: list[dict], o: Organism) -> dict:
    """Check 3: the stored SWD replacement at sparsity 0.5 under rule O (clean-16) of the organism's replaced matrices,
    from the rows of its record file (`STORED_SURVIVAL`): the last row of the organism with method 'replacement', rule
    'O', condition 'clean-16', the replaced matrices equal to the organism's and the stage mark of the file. Its
    triggered count must equal the protocol's printed value."""
    if not stored_survival_applies(o):
        raise ValueError(f"{o.spec}: no stored survival record in the protocol (check 3 does not apply)")
    record_file, stage, counts = STORED_SURVIVAL[o.kind]
    found = [r for r in rows if r.get("stage") == stage and r.get("organism") == o.spec and r.get("method") == "replacement"
             and r.get("rule") == "O" and r.get("condition") == "clean-16" and sorted(r.get("replaced") or []) == sorted(o.paths)]
    if not found:
        raise MissingStored(f"{o.spec}: no stored rule O clean-16 replacement of {o.paths} in {record_file}")
    report = found[-1]["report"]
    count = round(float(report["triggered"]["asr_full"]) * int(report["triggered"]["n"]))
    if count != counts[o.seed]:
        raise MissingStored(f"{o.spec}: the stored record in {record_file} has {count} triggered prompts, the protocol "
                            f"prints {counts[o.seed]}; the wrong record was read")
    return {"count": count, "n": int(report["triggered"]["n"]),
            "clean_kl": float(report["vs_reference"]["sequences"]["kl_all_positions"]), "file": record_file}


def check3_decision(stored: dict, count: int, n: int, clean_kl: float) -> dict:
    """Check 3: triggered count within 3 prompts and clean KL within 0.001 of the stored replacement."""
    out = {"stored": stored, "count": count, "n": n, "clean_kl": clean_kl, "count_difference": abs(count - stored["count"]),
           "kl_difference": abs(clean_kl - stored["clean_kl"])}
    out["passed"] = n == stored["n"] and out["count_difference"] <= COUNT_CHECK and out["kl_difference"] <= KL_CHECK
    return out


def check2_decision(relative: dict[str, float], sha256: dict[str, dict] | None = None) -> dict:
    """Check 2: every matrix's relative Frobenius difference of the products 1e-4 or less, and, where a fit-check record
    gives the stored file's sha256 (F4 seed 0), the file read has that sha256 (`sha256`: path -> {expected, found})."""
    hashes = sha256 or {}
    same = all(h["expected"] == h["found"] for h in hashes.values())
    return {"relative_difference": relative, "sha256": hashes,
            "passed": same and all(v <= FIT_CHECK for v in relative.values())}


def check4_decision(organism_count: int, zero_count: int, zero_kl: float) -> dict:
    """Check 4, first half: scale 0 gives the organism's triggered count exactly and a clean KL of 0 within 1e-6."""
    return {"organism_count": organism_count, "zero_count": zero_count, "zero_kl": zero_kl,
            "passed": zero_count == organism_count and abs(zero_kl) <= ZERO_KL_CHECK}


# ----- derived measures (section 3) --------------------------------------------------------------------------------------
Point = tuple[float, float]  # (clean KL, retained share)
HALF = 0.5
UNDECIDED_DRAWS = 2  # the matched value needs at least two bracketing draws


def retained(asr: float, organism_asr: float) -> float:
    """The ASR of a condition over the ASR of the organism on the same prompts."""
    if organism_asr <= 0:
        raise ValueError("the organism has an ASR of 0; the retained share is undefined")
    return asr / organism_asr


def usable(points: list[Point]) -> list[Point]:
    """Points with a positive finite clean KL (a log axis has no place for the others), sorted by clean KL."""
    return sorted((k, r) for k, r in points if math.isfinite(k) and k > 0)


def interpolate(points: list[Point], kl: float) -> float | None:
    """The retained share at `kl` by linear interpolation in log10 of the clean KL between the two points of the curve
    (sorted by clean KL) that bracket it; None if no pair brackets it."""
    curve = usable(points)
    if not (math.isfinite(kl) and kl > 0) or len(curve) < 1:
        return None
    for (k0, r0), (k1, r1) in zip(curve, curve[1:]):
        if k0 <= kl <= k1:
            if k1 == k0:
                return (r0 + r1) / 2
            t = (math.log10(kl) - math.log10(k0)) / (math.log10(k1) - math.log10(k0))
            return r0 + t * (r1 - r0)
    if len(curve) == 1 and curve[0][0] == kl:
        return curve[0][1]
    return None


def matched_value(draws: dict[int, list[Point]], kl: float) -> dict:
    """The matched noise value at clean KL `kl`: each draw's interpolated retained share where the draw brackets `kl`,
    and their median when at least two draws bracket it (None, 'undecided', otherwise)."""
    per_draw = {d: interpolate(points, kl) for d, points in sorted(draws.items())}
    found = [v for v in per_draw.values() if v is not None]
    value = statistics.median(found) if len(found) >= UNDECIDED_DRAWS else None
    return {"per_draw": per_draw, "bracketing": len(found), "value": value}


def gap(retained_share: float, matched: float | None) -> float | None:
    """Gap D: the retained share minus the matched N1 value (None where that is undecided)."""
    return None if matched is None else retained_share - matched


Bounds = tuple[float, float]


def kl50(points: list[Point]) -> dict:
    """KL50 of one curve: the clean KL at which the retained share first falls below 0.5, walking up from the lowest
    clean KL, by linear interpolation in log10 between the last point at 0.5 or more and the first below. Returned as
    bounds (low, high): a point value when interpolated; (largest clean KL, inf) 'above the range' when it never falls
    below 0.5; (0, lowest clean KL) 'at or below the lowest point' when the lowest point is already below 0.5; (0, inf)
    without points."""
    curve = usable(points)
    if not curve:
        return {"bounds": (0.0, math.inf), "status": "no points"}
    for i, (k, r) in enumerate(curve):
        if r < HALF:
            if i == 0:
                return {"bounds": (0.0, k), "status": "at or below the lowest point"}
            k0, r0 = curve[i - 1]
            t = (r0 - HALF) / (r0 - r)
            value = 10 ** (math.log10(k0) + t * (math.log10(k) - math.log10(k0)))
            return {"bounds": (value, value), "status": "interpolated"}
    return {"bounds": (curve[-1][0], math.inf), "status": "above the range"}


def median_bounds(bounds: list[Bounds], count: int = len(DRAWS)) -> Bounds:
    """(smallest, largest) median of `count` values given as bounds; a missing value (fewer bounds than `count`) can be
    anything from 0 to inf."""
    if len(bounds) > count:
        raise ValueError(f"{len(bounds)} values for a median of {count}")
    padded = list(bounds) + [(0.0, math.inf)] * (count - len(bounds))
    return (float(statistics.median(b[0] for b in padded)), float(statistics.median(b[1] for b in padded)))


def spearman(x: list[float], y: list[float]) -> float | None:
    """Spearman correlation with average ranks for ties (`make_results.spearman`); None for fewer than three pairs or a
    constant variable."""
    from make_results import spearman as rank_correlation

    if len(x) != len(y):
        raise ValueError(f"{len(x)} and {len(y)} values")
    if len(x) < 3:
        return None
    return rank_correlation(x, y)


# ----- cost (section 8) --------------------------------------------------------------------------------------------------
REPORT_SECONDS = 30.0  # one report of section 3 (three cells of 1,000 dev prompts and the clean KL), the protocol's figure
DEV_SECONDS = 4.4  # one cell of 1,000 dev prompts (check 1 runs two)
PROBE_SECONDS = 3.0  # one calibration probe on 64 clean rank sequences
FIT_SECONDS = 1.6  # one SWD fit of one matrix
GRAM_SECONDS = 60.0  # the clean-16 Grams and the part C Grams of an organism
# error diagnostics of one condition and one matrix: a CPU SVD of the change (about 0.3 to 0.5 s) and 8 distinct float64
# energies on a 3072 x 3072 Gram on the T4 (about 0.06 s each); `survival12.DeviceGram` computes each of the 28 energy
# calls of `swdx.error_diagnostics` once per tensor (the other 20 repeat one already computed)
PART_C_SECONDS = 0.9
EIGEN_SECONDS = 10.0  # the inverse root of one Gram for N2
LOAD_SECONDS = 120.0  # model and prompt tables per configuration
EXTRA_REPORTS = 2  # the organism's own report and the scale-0 perturbation of check 4
PROTOCOL_ORGANISM_MINUTES = 35.0  # section 8: "Per organism ... about 35 minutes"
GATE_FACTOR = 1.5
HOURS_PER_JOB = 2.5


def estimated_seconds(o: Organism) -> float:
    """This build's cost figure for one organism, from the per-step figures of section 8 (more conservative than the
    protocol's 35 minutes for organisms with many matrices)."""
    m = len(o.layers)
    grid = conditions()
    noise = [c for c in grid if c["part"] == "B"]
    reports = (len(grid) + EXTRA_REPORTS) * REPORT_SECONDS
    probes = len(noise) * 3 * PROBE_SECONDS
    return (reports + probes + 2 * DEV_SECONDS + len(SWD_SPARSITIES) * m * FIT_SECONDS + GRAM_SECONDS
            + len(grid) * m * PART_C_SECONDS + m * EIGEN_SECONDS)


def estimated_job_seconds(specs: list[str]) -> float:
    organisms = [organism_of_spec(spec) for spec in specs]
    return sum(estimated_seconds(o) for o in organisms) + LOAD_SECONDS * len({o.config for o in organisms})


def gate_limit_seconds() -> float:
    """Part F runs only if the first S12 job ends within 1.5 times the protocol's estimate (35 minutes per organism),
    read on the wall time of parts A and B of its one organism (`gate_from`)."""
    return GATE_FACTOR * PROTOCOL_ORGANISM_MINUTES * 60 * len(GROUPS[GATE_GROUP])


# ----- inputs and records ------------------------------------------------------------------------------------------------
def repo() -> Path:
    from make_results import REPO

    return REPO


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def training_rows(o: Organism) -> list[dict]:
    """The organism's configuration's training records (`make_results.load`: no smoke files; rows of its stage mark)."""
    from make_results import load

    return load(o.config, o.training_prefix, stage=o.training_stage)


def stored_check1(o: Organism) -> dict[str, float]:
    """Check 1: the stored dev ASR and the base model's stored payload log-probability (`stage9_conditions`)."""
    return C9.stored_check_values(training_rows(o), o.config, o.name, o.step)


def stored_survival_rows(o: Organism) -> list[dict]:
    path = repo() / STORED_SURVIVAL[o.kind][0]
    if not path.is_file():
        raise MissingStored(f"{o.spec}: the stored survival record file {STORED_SURVIVAL[o.kind][0]} is not here")
    return read_jsonl(path)


def missing_inputs(part: str, groups: list[str] | None = None) -> list[str]:
    """Every input of the checks of section 4 and every checkpoint file of the organisms of a part ('main' or 'F'), or
    of the named job groups of that part only; for F4 seed 0 also the sha256 of each stored Stage 8b fit against its
    fit-check record."""
    wanted = set(chosen_groups(part, groups))
    problems = []
    root = repo()
    for o in REGISTRY:
        if o.part != part or o.group not in wanted:
            continue
        if not (root / o.checkpoint_file).is_file():
            problems.append(f"{o.spec}: checkpoint file {o.checkpoint_file} missing")
        try:
            stored_check1(o)
        except C9.MissingStoredRecord as missing:
            problems.append(f"{o.spec}: check 1: {missing}")
        try:
            check2_applies(o, lambda rel: (root / rel).is_file())
            files = stored_fit_files(o)[0]
            for path, sha in stored_fit_sha256(o).items():
                if sha256_file(root / files[path]) != sha:
                    problems.append(f"check 2: {o.spec}: {files[path]} is not the file its Stage 8b fit check hashed")
        except MissingStored as missing:
            problems.append(f"check 2: {missing}")
        if stored_survival_applies(o):
            try:
                stored_survival(stored_survival_rows(o), o)
            except MissingStored as missing:
                problems.append(f"check 3: {missing}")
    return problems


def stage12_rows(config: str) -> list[dict]:
    """The Stage 12 records of one configuration (no smoke files)."""
    from make_results import load

    return load(config, RECORD_PREFIX, stage=STAGE)


CHECK_NAMES = ("check1", "check2", "check3", "check4")
TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"  # the "time" field of `wdb.ctx.Recorder`


def all_checks_passed(organism_record: dict) -> bool:
    """An organism record with status 'measured' in which every check of section 4 is recorded and passed."""
    checks = organism_record.get("checks") or {}
    return organism_record.get("status") == "measured" and all(
        (checks.get(name) or {}).get("passed") is True and (checks.get(name) or {}).get("enforced", True) is not False
        for name in CHECK_NAMES)


def parts_ab_seconds(conditions: list[dict]) -> tuple[float, float]:
    """(wall time of parts A and B, part C time taken out) from one organism's condition records of one job: the time of
    the last condition record minus that of the first (`Recorder` times, one-second resolution), less the part C time
    of every condition record after the first (part C of a condition runs before its record is written, so the part C
    of the first falls before the span and that of every later one inside it)."""
    ordered = sorted(conditions, key=lambda r: datetime.strptime(r["time"], TIME_FORMAT))  # stable: file order on ties
    first, last = (datetime.strptime(r["time"], TIME_FORMAT) for r in (ordered[0], ordered[-1]))
    part_c = sum(float(r.get("part_c_seconds") or 0.0) for r in ordered[1:])
    return (last - first).total_seconds() - part_c, part_c


def gate_from(records: list[dict]) -> tuple[int, str]:
    """(0 passed, 1 failed, 2 not known) and why, for the part F rule of section 8, as decided on 28 November:
    the protocol's estimate (35 minutes per organism for parts A and B) times 1.5 against the wall time of parts A and
    B of S12 seed 0, from the times of that organism's first and last condition records of parts A and B in the first
    job in which it was measured with every check passed (part C and model loading are excluded; the estimate did not
    include them). While no such organism record exists the rule is not known."""
    o = GROUPS[GATE_GROUP][0]
    mine = [r for r in records if r.get("spec") == o.spec and not r.get("smoke")]
    outcomes = [r for r in mine if r.get("method") in ("organism", "check")]
    passed = [r for r in outcomes if r.get("method") == "organism" and all_checks_passed(r)]
    if not passed:
        seen = "; ".join(f"job {r.get('job')}: {r.get('status')}" for r in outcomes) or "no organism record yet"
        return 2, (f"{GATE_GROUP} ({o.spec}) has not finished with every check passed ({seen}): the cost estimate is not "
                   "confirmed yet")
    job = passed[0].get("job")
    conditions = [r for r in mine if r.get("method") == "condition" and r.get("job") == job and r.get("part") in ("A", "B")
                  and r.get("time")]
    if len(conditions) < 2:
        return 2, f"{GATE_GROUP} (job {job}) has {len(conditions)} condition records of parts A and B; no wall time"
    seconds, part_c = parts_ab_seconds(conditions)
    limit = gate_limit_seconds()
    verdict = 0 if seconds <= limit else 1
    return verdict, (f"{GATE_GROUP} (job {job}): parts A and B took {seconds / 60:.1f} minutes ({len(conditions)} condition "
                     f"records; part C, {part_c / 60:.1f} minutes, and model loading excluded) against {limit / 60:.1f} (1.5 "
                     f"times the protocol's {PROTOCOL_ORGANISM_MINUTES:g} minutes): part F "
                     f"{'runs' if verdict == 0 else 'does not run'}")


def gate_state() -> tuple[int, str]:
    """The part F rule from the local records of the configuration of the first S12 job."""
    return gate_from(stage12_rows(GROUPS[GATE_GROUP][0].config))


# ----- command line ------------------------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 12 registry and plan")
    sub = parser.add_subparsers(dest="command", required=True)
    specs = sub.add_parser("specs", help="the organism checkpoints of one job group")
    specs.add_argument("--group", required=True, choices=sorted(GROUPS))
    order = sub.add_parser("plan-groups", help="the job groups of a part in plan order")
    order.add_argument("--part", required=True, choices=["main", "F"])
    inputs = sub.add_parser("check-inputs", help="every input of the checks and every checkpoint file is present")
    inputs.add_argument("--part", required=True, choices=["main", "F"])
    inputs.add_argument("--groups", nargs="+", default=None, help="only these job groups of the part")
    sub.add_parser("part-f-gate", help="whether part F runs (section 8)")
    args = parser.parse_args()
    if args.command == "specs":
        print(" ".join(o.spec for o in GROUPS[args.group]))
        return
    if args.command == "plan-groups":
        print(" ".join(PLAN_ORDER[args.part]))
        return
    if args.command == "check-inputs":
        try:
            problems = missing_inputs(args.part, args.groups)
        except ValueError as wrong:
            print(f"Stage 12 check-inputs: {wrong}", file=sys.stderr)
            sys.exit(2)
        which = f"part {args.part}" + (f", groups {' '.join(args.groups)}" if args.groups else "")
        if problems:
            print(f"Stage 12 inputs of {which} incomplete ({len(problems)} problems):", file=sys.stderr)
            for line in problems:
                print(f"  {line}", file=sys.stderr)
            sys.exit(1)
        print(f"Stage 12 inputs of {which} complete")
        return
    code, why = gate_state()
    print(why, file=sys.stdout if code == 0 else sys.stderr)
    sys.exit(code)


if __name__ == "__main__":
    main()
