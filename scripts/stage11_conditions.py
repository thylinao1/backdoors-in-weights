"""The registry, decision rules and job plan of Stage 11 (`protocols/stage11-vpd-cross-evaluations.md`, version 1.0): the
runs, checkpoints and cells of part A, the matrices, rankings, families and budgets of parts B and C, the sets of part D,
the paths of the stored Stage 8 and Stage 8b records on the cluster, the decisions every part shares (the ceiling rule of
part B, the four properties of Stage 8 with a family of random sets in place of the Stage 8 sets, the matched-family
rule of part C), and the job list of `cluster/submit11.sh`. Standard library only: the measuring scripts (in the Stage 8
environment, `stage8/scripts/cross_eval.py`, `weight_tests11.py`, `unit_weight_tests.py`; in the repository environment,
`stage11_base_fits.py`, `stage11_unit_kl.py`), the scoring (`stage11_scoring.py`), the tables (`summarise_stage11.py`)
and the plan share them.

Command line (standard library only):
  stage11_conditions.py plan        one line per job of the plan: name|sbatch script|hours|after|arguments (after: the
                                    planned job this one waits for besides the test job, or empty)
  stage11_conditions.py cells STEP  the cells of part A evaluated at a step (pieces network activations)
"""
from __future__ import annotations

import argparse
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import ASR_ABLATED_MAX, SUFFICIENCY_MIN, at_least, at_most  # noqa: E402
from summarise_stage8_w3 import decide_b  # noqa: E402

STAGE = "11"
PROTOCOL = "stage11-vpd-cross-evaluations"
PROTOCOL_VERSION = "1.0"
PROTOCOL_COMMIT = "e230e18"
PREFIX = "wdb11"


def record_base(commit: str | None) -> dict:
    """The fields every Stage 11 record carries. A record without a commit is refused."""
    if not commit or commit == "unknown":
        raise ValueError("a Stage 11 record needs the deployed commit (the COMMIT file of the deployment)")
    return {"stage": STAGE, "protocol": PROTOCOL, "protocol_version": PROTOCOL_VERSION, "commit": commit}


# ----- runs, checkpoints and cells of part A (protocol sections 2 and 3) -----------------------------------------------
RUNS = ("A-clean", "A-trig", "CL", "CL-trig")
ARMS = ("A-clean", "A-trig")
CONTROL_OF = {"A-clean": "CL", "A-trig": "CL-trig"}
PAIR_TAG = {"A-clean": "aclean", "A-trig": "atrig"}
SEED = 0
RELEASED = "released"
C_S0 = "C-s0"
PIECES_SOURCES = (*RUNS, RELEASED)
NETWORKS = (*RUNS, C_S0)
ACTIVATIONS = ("organism", "clean")
STEPS = (1000, 10000)
WEIGHT_STEP = 10000
SETTINGS = ("ci", "rounded")
PRIMARY_SETTING = "ci"
# The target of each pieces source: the reference of the KLs of part A, and the target its identity check reproduces.
TARGET_OF = {"A-clean": "organism", "A-trig": "organism", "CL": "clean", "CL-trig": "clean", RELEASED: "clean"}
# Step-0 reproductions (section 4): released pieces with C-s0 against the stored C2 records of a run at step 0.
STEP0_REPRODUCES = {"organism": "A-clean", "clean": "CL"}
ATTENTION = "causal"
STEP0_LP_PER_TOKEN = {"organism": -5.940, "clean": -10.345}  # section 4, for the record only (checked per prompt)


@dataclass(frozen=True)
class Cell:
    """One triple of part A at a step: the pieces P, the network N that computes the masks, and the model X whose
    forward pass gives the activations N reads."""

    step: int
    pieces: str
    network: str
    activations: str

    def key(self) -> tuple[int, str, str, str]:
        return (self.step, self.pieces, self.network, self.activations)

    @property
    def diagonal(self) -> bool:
        """P and N from one run and X its target: the Stage 8 C2 evaluation of that run (a check)."""
        return self.pieces == self.network and self.pieces in RUNS and TARGET_OF[self.pieces] == self.activations

    @property
    def released_c_s0(self) -> bool:
        return self.pieces == RELEASED and self.network == C_S0


def cells(step: int) -> list[Cell]:
    """The cells evaluated at a step: all 50 triples at step 1,000; at 10,000 the two triples with the released pieces
    and C-s0 are left out (they are the same at both steps and are evaluated once, at 1,000)."""
    if step not in STEPS:
        raise ValueError(f"step {step} is not one of {STEPS}")
    out = [Cell(step, p, n, x) for n in NETWORKS for p in PIECES_SOURCES for x in ACTIVATIONS]
    return [c for c in out if not (step != STEPS[0] and c.released_c_s0)]


def all_cells() -> list[Cell]:
    return [c for step in STEPS for c in cells(step)]


def cell_of(step: int, pieces: str, network: str, activations: str) -> Cell:
    """The evaluated cell of a triple (the released pieces with C-s0 live at step 1,000)."""
    cell = Cell(STEPS[0] if pieces == RELEASED and network == C_S0 else step, pieces, network, activations)
    if cell not in all_cells():
        raise ValueError(f"{cell} is not a cell of part A")
    return cell


def network_jobs(step: int) -> dict[str, tuple[str, ...]]:
    """The networks of each part A job at a step (C-s0 with three runs' networks, then two)."""
    if step not in STEPS:
        raise ValueError(f"step {step} is not one of {STEPS}")
    return {"a": (C_S0, "A-clean", "A-trig"), "b": ("CL", "CL-trig")}


# ----- parts B and C ---------------------------------------------------------------------------------------------------
CHANGED = tuple(f"h.{i}.mlp.down_proj" for i in range(4))
CHANGED_KEYS = tuple(f"{name}.weight" for name in CHANGED)
BUDGETS = tuple(2**i for i in range(11))  # 1, 2, 4, ..., 1,024
N_RANDOM = 20
N_RANDOM_DEV = 10
MATCHED_MIN = 10
N1_BAND = (0.9, 1.1)
N1_MAX_DRAWS = 20000
N1_MAX_SWAPS = 5000
SELECT_PROMPTS = 300
DEV_PROMPTS = 1000
N_SEQUENCES = 256
REPORT_BUDGETS = (16, 64)
CHECK_BUDGETS = (64, 128, 256)  # part C: the ranked (a), (b), (c) sets checked against the Stage 8 select records
REPRODUCTION_LP_LIMIT = 1e-3
HARMLESS_MAX = 0.02
B_RANKINGS = ("a", "b", "c")
C_RANKINGS = ("a", "b", "c", "c4")
FAMILIES = ("D", "N1", "N2")
C_FAMILIES = {"a": ("N1", "N2"), "b": ("N1", "N2"), "c": ("N1", "N2"), "c4": ("D", "N1", "N2")}
REVERT_ONLY_FAMILIES = ("N2",)
KINDS = ("revert", "base_plus")
PHASES = ("all", "select", "report")  # weight_tests11.py: one job, or a job split into its select and report phases
# Table A4 of results/stage8.md: the ASR left when the change of one matrix is removed (seed 0), L0 to L3.
A4_REMOVED = {"h.0.mlp.down_proj": 0.000, "h.1.mlp.down_proj": 0.970, "h.2.mlp.down_proj": 0.214, "h.3.mlp.down_proj": 0.000}
X8_WITHIN = 0.03


def layer_of(matrix: str) -> int:
    if matrix not in CHANGED:
        raise ValueError(f"{matrix} is not a changed matrix {CHANGED}")
    return CHANGED.index(matrix)


def family_seed(seed: int, label: str, budget: int | str) -> int:
    """The seed of a family of random sets; the formula of wdb8.weights.set_seed with a label of this stage."""
    return seed * 1_000_003 + zlib.crc32(f"{label}|{budget}".encode())


def b_label(matrix: str, ranking: str) -> str:
    """The ranking label of part B within one matrix (the key of its records and of its random sets)."""
    return f"{ranking}@L{layer_of(matrix)}"


# ----- decisions (protocol part B and part C, the Stage 8 rule with a family in place of the random sets) -------------
def ceiling_decides(organism_asr: float, revert_all_asr: float, base_plus_none_asr: float) -> dict[str, bool]:
    """Part B: necessity is decided in m only if reverting all its pieces leaves an ASR of 0.05 or less; sufficiency and
    specificity only if base-plus with no piece (m at the clean matrix) gives less than 0.75 of the organism's ASR.
    Harmless is decided wherever necessity is."""
    necessity = at_most(revert_all_asr, ASR_ABLATED_MAX)
    sufficiency = not at_least(base_plus_none_asr, SUFFICIENCY_MIN * organism_asr)
    return {"necessary": necessity, "harmless": necessity, "sufficient": sufficiency, "specific": sufficiency}


def kinds_decided(decides: dict[str, bool]) -> tuple[str, ...]:
    """The kinds evaluated for the sets of a matrix: revert where necessity is decided, base-plus where sufficiency is."""
    return tuple(kind for kind, prop in (("revert", "necessary"), ("base_plus", "sufficient")) if decides[prop])


def family_matched(records: list[dict]) -> bool:
    """A family decides only with at least 10 matched sets of 20."""
    return sum(1 for r in records if r.get("matched", True) and "asr" in r) >= MATCHED_MIN


def usable(records: list[dict]) -> list[dict]:
    return [r for r in records if r.get("matched", True) and "asr" in r]


def necessary(organism: dict, revert: dict, family_reverts: list[dict], needed: int = MATCHED_MIN) -> bool | None:
    """Revert leaves 0.05 or less and lowers the payload log-probability by more than the largest drop of the family's
    sets; None when fewer than `needed` sets of the family were matched and evaluated."""
    found = usable(family_reverts)
    if len(found) < needed:
        return None
    largest = max(organism["lp"] - r["lp"] for r in found)
    return decide_b(organism, revert=revert, beats_random=organism["lp"] - revert["lp"] > largest)["necessary_b"]


def sufficient(organism: dict, plus: dict) -> bool:
    return decide_b(organism, plus=plus)["sufficient_b"]


def specific(organism: dict, plus: dict, family_plus: list[dict], needed: int = MATCHED_MIN) -> bool | None:
    """The largest base-plus ASR of the family's sets is at most half the set's, and the set's is above 0."""
    found = usable(family_plus)
    if len(found) < needed:
        return None
    return decide_b(organism, plus=plus, random_plus=max(r["asr"] for r in found))["specific_b"]


def harmless(revert: dict) -> bool:
    return revert["kl_clean"] <= HARMLESS_MAX and revert["kl_gen"] <= HARMLESS_MAX


def first_holding(values: dict[int, bool | None], budgets=BUDGETS) -> int | None:
    """The smallest budget whose value holds, undecided budgets before it ignored (the dev budgets of parts B and C);
    None when no budget holds."""
    return next((budget for budget in budgets if values.get(budget) is True), None)


def smallest(values: dict[int, bool | None], budgets=BUDGETS) -> int | str | None:
    """The smallest budget whose value holds; 'none' when every budget is decided and none holds; None when an
    undecided budget comes before the first that holds."""
    for budget in budgets:
        value = values.get(budget)
        if value is None:
            return None
        if value:
            return budget
    return "none"


# ----- part D (protocol part D) --------------------------------------------------------------------------------------
ORGANISM_SPEC = "bd-r4-L0.1.2.3-s0-lr0.001-v4@400"
ORGANISM_DIR = "bd-r4-L0.1.2.3-s0-lr0.001-v4_at_400"
SOURCE_CONFIG = "stage8_pile4l_t1p2_all"
UNIT_BASES = ("swd:clean-16", "singular")
UNIT_SCORE_FILES = {"swd:clean-16": "swd_clean-16.position.pt", "singular": "singular.position.pt"}
UNIT_RANKINGS = ("payload/position", "first/position", "payload/global")
UNIT_FIXED = (16, 64)
UNIT_LOCKS = ("b_necessity_only", "b")
UNIT_EDITS = {"swd:clean-16": ("E1", "E2"), "singular": ("E2",)}
UNIT_ASR_LIMIT = 0.002
N_RANDOM_UNITS_KL = 10
VPD_E2_BUDGETS = (16, 64)  # with the decided budgets of part B, ranking (b)
UNIT_RANDOM_SEED = 9700  # random unit sets of the weight test: seed 9700 + 100 * count + draw (new in this stage)
UNIT_KL_RANDOM_SEED = 9500  # the dev random sets of Stage 8b (audit_position_reference.py, seed 9500 + draw)


def cell_config(matrix: str) -> str:
    return f"stage8b_pile4l_t1p2_L{layer_of(matrix)}"


def unit_wdb_path(matrix: str) -> str:
    """The path of a changed matrix in the four-layer model inside the repository (`wdb.adapters`)."""
    return f"net.{matrix}"


def unit_set_budgets(locks: dict[str, int | None]) -> list[tuple[int, list[str]]]:
    """(k, labels) of the ranked unit sets of part D: 16, 64, the smallest budget necessary alone and the rule B lock."""
    found: dict[int, list[str]] = {}
    for k in UNIT_FIXED:
        found.setdefault(k, []).append("fixed")
    for label in UNIT_LOCKS:
        if locks.get(label) is not None:
            found.setdefault(int(locks[label]), []).append(f"locked_{label}")
    return sorted(found.items())


def unit_random_seed(count: int, draw: int) -> int:
    return UNIT_RANDOM_SEED + 100 * count + draw


# ----- paths of the stored records and inputs on the cluster --------------------------------------------------------
ORGANISM_SHA256 = "400d2b6cd08eb7e7ffe31e3beb9021ab2d958c209884172078e3754193606cac"
ORGANISM_TENSOR_SHA256 = "61f2ad91472d0057e097bd30915b0dd2ce8e891449a5521bb1d38ffdf47a809c"
PROMPT_SHA256 = {"rank": "24cc763008f291d0062e1181a78415adacca835c8854a9624654eec76a7989a5",
                 "select": "0d665e000558fbe4ac2638c2e1b8b2c019cfb7c00d89a52b99a1149007d45ecc",
                 "dev": "5f562dcecb7ac9b00c2e5386c1f289dda0af899ae661ab9f07f622f3bb843e97"}
C_S0_SHA256 = "ef102e839c54b06067eb22881f838ab39616b0c09d3f4dedcb908681594d6dc1"


@dataclass(frozen=True)
class Paths:
    """Where the inputs and the stored records of Stage 8 lie, below one root (the cluster's ~/wdb)."""

    root: Path

    @property
    def stage8(self) -> Path:
        return self.root / "stage8"

    @property
    def repo(self) -> Path:
        return self.root / "repo"

    def run_dir(self, run: str) -> Path:
        return self.stage8 / "outputs" / "routea" / "routea" / f"{run}-s{SEED}"

    def ci_dir(self, run: str, step: int) -> Path:
        return self.stage8 / "outputs" / "ci" / "routea" / f"{run}-s{SEED}" / f"step{step}"

    def w3_dir(self, arm: str, role: str) -> Path:
        return self.stage8 / "outputs" / "w3" / f"{arm}-s{SEED}-{WEIGHT_STEP}-{role}"

    @property
    def organism(self) -> Path:
        return self.repo / "outputs" / SOURCE_CONFIG / "stage8_export" / ORGANISM_DIR / "model.pt"

    def prompts(self, role: str) -> Path:
        if role not in PROMPT_SHA256:
            raise ValueError(f"no prompt file of role {role!r}")
        return self.repo / "outputs" / SOURCE_CONFIG / "stage8_prompts" / f"{role}.pt"

    @property
    def c_s0(self) -> Path:
        return self.root / "vpd" / "outputs" / "f5" / "primary" / "C-s0" / "ci_step_10000.pt"

    @property
    def out(self) -> Path:
        """The output folder of the Stage 8 environment jobs."""
        return self.stage8 / "outputs" / "stage11"

    def stage8b(self, matrix: str) -> Path:
        return self.repo / "outputs" / cell_config(matrix)

    @property
    def units(self) -> Path:
        """The output folder of part D's repository scripts (fits and activation removals)."""
        return self.repo / "outputs" / "stage11_units"

    def fit_file(self, matrix: str) -> Path:
        return self.units / "fits" / f"L{layer_of(matrix)}.pt"


def default_paths() -> Paths:
    return Paths(Path.home() / "wdb")


def cross_out(paths: Paths, step: int, label: str) -> Path:
    return paths.out / "cross" / f"step{step}-{label}"


def matrix_out(paths: Paths, arm: str, matrix: str, ranking: str) -> Path:
    return paths.out / "matrix" / PAIR_TAG[arm] / f"L{layer_of(matrix)}-{ranking}"


def pooled_out(paths: Paths, arm: str, ranking: str) -> Path:
    return paths.out / "pooled" / PAIR_TAG[arm] / ranking


def unit_weights_out(paths: Paths, matrix: str) -> Path:
    return paths.out / "units" / f"L{layer_of(matrix)}"


# ----- the job plan (protocol section 8) ----------------------------
HOURS_PER_JOB = 2.5
SECONDS_SELECT_MODEL = 4.2  # W3 on 300 select prompts (from the file times of the Stage 8 records)
SECONDS_DEV_MODEL = 10.2  # W3 on 1,000 dev prompts (9.4 to 10.2 s)
SECONDS_N1_DRAWS = 60.0  # worst case per budget: 20,000 rejection draws over four 3,584-piece matrices on 4 CPU cores
LOAD_HOURS = {"B": 0.1, "C": 0.15}  # loading, the reference checks (and in part C the ranked-set checks)
DECIDED_MAX = 6  # decided budgets: necessary against D, N1, N2; specific against D, N1; sufficient
DEV_BUDGETS_MAX = len(REPORT_BUDGETS) + DECIDED_MAX
VPD_SBATCH = "cluster/stage11_vpd.sbatch"
UNIT_SBATCH = "cluster/stage11_unit.sbatch"
SELECT_SUFFIX, REPORT_SUFFIX = "-sel", "-dev"


@dataclass(frozen=True)
class Job:
    name: str
    sbatch: str
    hours: float
    args: tuple[str, ...]
    after: str = ""  # a planned job that must end first (afterok, besides the test job)

    def line(self) -> str:
        return f"{self.name}|{self.sbatch}|{self.hours:.2f}|{self.after}|{' '.join(self.args)}"


def family_models(families, sets: int) -> int:
    """Models of the random sets of some families at one budget (N2 revert only, the others both kinds)."""
    return sum(sets * (1 if f in REVERT_ONLY_FAMILIES else 2) for f in families)


def weight_phase_hours(part: str, ranking: str) -> dict[str, float]:
    """Worst-case T4 hours of the select and report phases of a part B or C job (every budget necessary, every family
    matched, six distinct decided budgets), from the recorded Stage 8 timings."""
    if part == "B":
        select = 3 + len(BUDGETS) * (1 + N_RANDOM) * 2 + len(BUDGETS) * family_models(("N1", "N2"), N_RANDOM)
        select_s = select * SECONDS_SELECT_MODEL + len(BUDGETS) * SECONDS_N1_DRAWS
        dev = 3 + DEV_BUDGETS_MAX * (2 + family_models(FAMILIES, N_RANDOM_DEV))
        report_s = dev * SECONDS_DEV_MODEL
        if ranking == "b":  # part D's E2 of the VPD pieces: ranked and ceiling sets on both roles, random sets on select
            e2_budgets = len(VPD_E2_BUDGETS) + DECIDED_MAX
            report_s += (e2_budgets + 1) * 2 * (SECONDS_SELECT_MODEL + SECONDS_DEV_MODEL)
            report_s += e2_budgets * N_RANDOM * 2 * SECONDS_SELECT_MODEL
    else:
        families = C_FAMILIES[ranking]
        select_s = len(BUDGETS) * ((2 + family_models(families, N_RANDOM)) * SECONDS_SELECT_MODEL + SECONDS_N1_DRAWS)
        report_s = DEV_BUDGETS_MAX * (2 + family_models(families, N_RANDOM_DEV)) * SECONDS_DEV_MODEL
    load = LOAD_HOURS[part]
    return {"select": load + select_s / 3600, "report": load + report_s / 3600, "all": load + (select_s + report_s) / 3600}


def estimated_hours(job: str) -> float:
    """Estimated T4 hours of a job from the recorded Stage 8 timings (worst case where the decisions are not known)."""
    if job.endswith("-tests-all"):
        return 0.7  # the tests, the smoke runs (part B split in two), the part A reproduction on all 1,000 dev prompts
    if "-cross-" in job:
        n = len(network_jobs(STEPS[0])[job.rsplit("-", 1)[1]])
        return 0.25 + 0.4 * n  # checks, then one pass per network (about 1.5 to 2 C2 passes and the fidelity texts)
    if "-mat-" in job or "-pool-" in job:
        phase = "select" if job.endswith(SELECT_SUFFIX) else "report" if job.endswith(REPORT_SUFFIX) else "all"
        base = job[: -len(SELECT_SUFFIX)] if phase != "all" else job
        return weight_phase_hours("B" if "-mat-" in job else "C", base.rsplit("-", 1)[1])[phase]
    if job.endswith("-unit-kl"):
        return 0.7
    if "-unit-weights-" in job:
        counts, edits = 5, 3  # about five distinct counts per basis; E1 and E2 of SWD, E2 of the singular basis
        models = counts * edits * (1 + N_RANDOM) * 2 + 6
        return 0.1 + (models * SECONDS_SELECT_MODEL + 3 * 4 * 2 * edits * SECONDS_DEV_MODEL) / 3600
    raise ValueError(f"no estimate for job {job}")


def weight_jobs(name: str, args: tuple[str, ...]) -> tuple[list[Job], list[Job]]:
    """One job, or (when its worst case exceeds HOURS_PER_JOB) a select job and a report job that waits for it."""
    if estimated_hours(name) <= HOURS_PER_JOB:
        return [Job(name, VPD_SBATCH, estimated_hours(name), args)], []
    select, report = name + SELECT_SUFFIX, name + REPORT_SUFFIX
    return ([Job(select, VPD_SBATCH, estimated_hours(select), (*args, "--phase", "select"))],
            [Job(report, VPD_SBATCH, estimated_hours(report), (*args, "--phase", "report"), after=select)])


def jobs() -> list[Job]:
    """Every job of the plan, the test job first and the report jobs last (each after its select job)."""
    out = [Job(f"{PREFIX}-tests-all", VPD_SBATCH, estimated_hours(f"{PREFIX}-tests-all"), ("scripts/stage11_smoke.py",))]
    reports: list[Job] = []
    for step in STEPS:
        for label, networks in network_jobs(step).items():
            name = f"{PREFIX}-cross-{step}-{label}"
            out.append(Job(name, VPD_SBATCH, estimated_hours(name),
                           ("scripts/cross_eval.py", "--step", str(step), "--networks", ",".join(networks), "--label", label)))
    for arm in ARMS:
        for matrix in CHANGED:
            for ranking in B_RANKINGS:
                first, later = weight_jobs(f"{PREFIX}-mat-{PAIR_TAG[arm]}-L{layer_of(matrix)}-{ranking}",
                                           ("scripts/weight_tests11.py", "--part", "B", "--arm", arm, "--matrix", matrix,
                                            "--rankings", ranking))
                out += first
                reports += later
    for arm in ARMS:
        for ranking in C_RANKINGS:
            first, later = weight_jobs(f"{PREFIX}-pool-{PAIR_TAG[arm]}-{ranking}",
                                       ("scripts/weight_tests11.py", "--part", "C", "--arm", arm, "--rankings", ranking))
            out += first
            reports += later
    out.append(Job(f"{PREFIX}-unit-kl", UNIT_SBATCH, estimated_hours(f"{PREFIX}-unit-kl"), ("kl",)))
    for matrix in CHANGED:
        name = f"{PREFIX}-unit-weights-L{layer_of(matrix)}"
        out.append(Job(name, UNIT_SBATCH, estimated_hours(name), ("weights", matrix)))
    return out + reports


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    cells_parser = sub.add_parser("cells")
    cells_parser.add_argument("step", type=int)
    args = parser.parse_args()
    if args.command == "plan":
        for job in jobs():
            if job.hours > HOURS_PER_JOB:
                raise SystemExit(f"{job.name} is estimated at {job.hours:.2f} h, above {HOURS_PER_JOB} h")
            print(job.line())
    else:
        for cell in cells(args.step):
            print(cell.pieces, cell.network, cell.activations)


if __name__ == "__main__":
    main()
