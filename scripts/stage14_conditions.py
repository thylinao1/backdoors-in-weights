"""The registry of Stage 14 (`protocols/stage14-second-seed-trigger-pair.md`, version 1.0): the runs of the stage as
pairs (run, seed), their folders and targets, the pairs whose movements the weight tests read (pair s0, pair s1, the
null pair of S2 and the two mixed pairs of S3, each with the pairing mode of `wdb8.pieces_files.check_pair` that
admits it), the 32 cells of part X at each step, the output folders below outputs/stage14/ and the folders no Stage 14
job may write into. Standard library only.

It builds on `stage11_conditions.py` (imported as C11) for every constant and decision rule the two stages share and
leaves it unchanged, so Stage 11's plan, tables and tests stay as they were. A run is named by its label, the folder
name of Stage 8: "A-trig-s1" is A-trig with seed 1. The Stage 11 readers that Stage 14 reuses
(`stage8/scripts/stage11_cross.py`, `weight_tests11.py`) call `paths.run_dir(run)`, `paths.ci_dir(run, step)` and
`paths.w3_dir(arm, role)`; given a `Paths` of this module and a label they read the folders of that seed.

The job plan by wave is in `stage14_plan.py`, the record gates in `stage14_gates.py`.

Command line (standard library only):
  stage14_conditions.py plan --wave WAVE [--root ~/wdb]   the jobs of one wave of the plan (see stage14_plan.py):
                                                          name|sbatch script|hours|after|arguments
  stage14_conditions.py cells STEP                        the 32 cells of part X at a step (pieces network activations)
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage11_conditions as C11  # noqa: E402

STAGE = "14"
PROTOCOL = "stage14-second-seed-trigger-pair"
PROTOCOL_VERSION = "1.0"
PROTOCOL_COMMIT = "24a2f5a"
PREFIX = "wdb14"


def record_base(commit: str | None) -> dict:
    """The fields every Stage 14 record carries. A record without a commit is refused."""
    if not commit or commit == "unknown":
        raise ValueError("a Stage 14 record needs the deployed commit (the COMMIT file of the deployment)")
    return {"stage": STAGE, "protocol": PROTOCOL, "protocol_version": PROTOCOL_VERSION, "commit": commit}


# ----- runs (protocol section 2) ---------------------------------------------------------------------------------------
ARM, CONTROL = "A-trig", "CL-trig"
SEEDS = (0, 1)
NEW_SEED = 1
EVALUATION_SEED = 0  # every evaluation seed of Stages 8 and 11 (section 3); the run seed is never passed on


@dataclass(frozen=True)
class Run:
    """One continuation run of route A: the arm or its control, with the seed of its training stream."""

    name: str
    seed: int

    @property
    def label(self) -> str:
        return f"{self.name}-s{self.seed}"

    @property
    def is_arm(self) -> bool:
        return self.name == ARM

    @property
    def target(self) -> str:
        """The model the run was fitted to: the organism for the arm, the clean model for the control."""
        return "organism" if self.is_arm else "clean"


RUNS = tuple(Run(name, seed) for name in (ARM, CONTROL) for seed in SEEDS)
LABELS = tuple(r.label for r in RUNS)  # A-trig-s0, A-trig-s1, CL-trig-s0, CL-trig-s1
NEW_RUNS = tuple(r for r in RUNS if r.seed == NEW_SEED)
TARGET_OF = {r.label: r.target for r in RUNS}
STAGE8_RUNS = ("A-clean", "CL", "A-trig", "CL-trig")  # the seed-0 runs of Stage 8, whose folders Stage 14 only reads


def label_of(name: str, seed: int) -> str:
    return Run(name, seed).label


def run_of(label: str) -> Run:
    for run in RUNS:
        if run.label == label:
            return run
    raise ValueError(f"{label!r} is not a run of Stage 14 {LABELS}")


def seed0_of(label: str) -> str:
    """The seed-0 run of the same arm (the run a new run is compared with)."""
    return label_of(run_of(label).name, 0)


# ----- pairs: whose pieces give M_c(first) and M_c(second) of N_c ------------------------------------------------------
# The modes of wdb8.pieces_files.check_pair (the same strings; tests/test_stage14.py compares them).
PAIRING_STAGE8, PAIRING_NULL, PAIRING_OTHER_SEED = "stage8", "null_controls", "other_seed_control"


@dataclass(frozen=True)
class Pair:
    tag: str
    first: str  # the label whose pieces are "the pieces" of the weight tests
    second: str  # the label whose pieces are "the control"
    pairing: str
    text: str


PAIRS = {
    "s0": Pair("s0", "A-trig-s0", "CL-trig-s0", PAIRING_STAGE8, "pair s0: A-trig-s0 minus CL-trig-s0"),
    "s1": Pair("s1", "A-trig-s1", "CL-trig-s1", PAIRING_STAGE8, "pair s1: A-trig-s1 minus CL-trig-s1"),
    "null": Pair("null", "CL-trig-s1", "CL-trig-s0", PAIRING_NULL, "S2, the null movement: CL-trig-s1 minus CL-trig-s0"),
    "a1c0": Pair("a1c0", "A-trig-s1", "CL-trig-s0", PAIRING_OTHER_SEED, "S3: A-trig-s1 minus CL-trig-s0"),
    "a0c1": Pair("a0c1", "A-trig-s0", "CL-trig-s1", PAIRING_OTHER_SEED, "S3, the second direction: A-trig-s0 minus "
                 "CL-trig-s1"),
}
SPREAD_TESTS = {"S2": "null", "S3": "a1c0", "S3b": "a0c1"}  # test -> pair; S3b is reported without a prediction


def pair_tag(label: str) -> str:
    """The folder name of a run in the output tree: atrig-s1, cltrig-s0, ..."""
    return run_of(label).name.lower().replace("-", "") + f"-s{run_of(label).seed}"


# ----- part X: pieces, network and activations crossed (section 3) ----------------------------------------------------
STEPS = C11.STEPS
WEIGHT_STEP = C11.WEIGHT_STEP
ACTIVATIONS = C11.ACTIVATIONS
SETTINGS = C11.SETTINGS
PRIMARY_SETTING = C11.PRIMARY_SETTING
ATTENTION = C11.ATTENTION
PIECES_SOURCES = LABELS
NETWORKS = LABELS
X_JOBS = {"s0": ("A-trig-s0", "CL-trig-s0"), "s1": ("A-trig-s1", "CL-trig-s1")}  # the networks of each part X job


@dataclass(frozen=True)
class Cell:
    """One triple of part X at a step: the pieces P, the network N that computes the masks, and the model X whose
    forward pass gives the activations N reads."""

    step: int
    pieces: str
    network: str
    activations: str

    def key(self) -> tuple[int, str, str, str]:
        return (self.step, self.pieces, self.network, self.activations)

    @property
    def diagonal(self) -> bool:
        """P and N from one run and X its target: the Stage 8 C2 evaluation of that run (seed 0) or the part K C2
        evaluation of a new run (seed 1)."""
        return self.pieces == self.network and TARGET_OF[self.pieces] == self.activations

    @property
    def seed0(self) -> bool:
        """P and N both from pair s0: a cell that Stage 11 evaluated (a reproduction, section 4)."""
        return run_of(self.pieces).seed == 0 and run_of(self.network).seed == 0

    def stage11_key(self) -> tuple[int, str, str, str]:
        """The key of the same cell in the Stage 11 records (runs named without their seed)."""
        if not self.seed0:
            raise ValueError(f"{self} is not a cell of pair s0")
        return (self.step, run_of(self.pieces).name, run_of(self.network).name, self.activations)


def cells(step: int) -> list[Cell]:
    """The 32 cells of a step: 4 pieces sources by 4 networks by 2 activation sources."""
    if step not in STEPS:
        raise ValueError(f"step {step} is not one of {STEPS}")
    return [Cell(step, p, n, x) for n in NETWORKS for p in PIECES_SOURCES for x in ACTIVATIONS]


def all_cells() -> list[Cell]:
    return [c for step in STEPS for c in cells(step)]


def cell_of(step: int, pieces: str, network: str, activations: str) -> Cell:
    cell = Cell(step, pieces, network, activations)
    if cell not in all_cells():
        raise ValueError(f"{cell} is not a cell of part X")
    return cell


def job_cells(step: int, label: str) -> list[Cell]:
    if label not in X_JOBS:
        raise ValueError(f"part X job {label!r} is not one of {sorted(X_JOBS)}")
    return [c for c in cells(step) if c.network in X_JOBS[label]]


def summary_cells(step: int) -> list[Cell]:
    """The six cells of pair s0 other than its two diagonal cells: reproduced against the stored Stage 11
    summaries (section 4; the Stage 11 records hold no per-prompt values for them)."""
    return [c for c in cells(step) if c.seed0 and not c.diagonal]


# ----- parts W and S ---------------------------------------------------------------------------------------------------
CHANGED = C11.CHANGED
CHANGED_KEYS = C11.CHANGED_KEYS
BUDGETS = C11.BUDGETS
N_RANDOM = C11.N_RANDOM
W_POOLED_RANKINGS = C11.C_RANKINGS  # a, b, c, c4 (Stage 11 part C)
W_MATRICES = (CHANGED[0], CHANGED[3])  # part B in L0 and L3 only
W_CEILING_MATRICES = (CHANGED[1], CHANGED[2])  # ceilings only (section 3: "with ceilings in all four matrices")
W_B_RANKINGS = C11.B_RANKINGS
CHECK_BUDGETS = C11.CHECK_BUDGETS  # 64, 128, 256
W3_ROLES = ("select", "dev")
W3_RANKINGS = ("a", "b", "c")
W3_DEV_FIXED = (1, 16, 64)  # the dev budgets of every Stage 8 W3 test besides the decided ones (Stage 8: 16, 64 and 1)
W3_DEV_PROPERTIES = ("necessary", "sufficient", "specific", "all four")  # the decided budgets reported on dev
S1_TOP = (16, 64, 128, 256, 1024)
S1_LARGEST = 128
S1_RANKINGS = ("b", "c4")
S2_DEV_FIXED = (16, 64, 1024)
S3_DEV_FIXED = (16, 64)
SPREAD_RANKING = "b"
NULL_CEILING_WITHIN = 0.01  # section 4: reverting all pieces of the null movement leaves the organism's ASR within 0.01


# ----- the files of the stage ------------------------------------------------------------------------------------------
ORGANISM_SHA256 = C11.ORGANISM_SHA256
ORGANISM_TENSOR_SHA256 = C11.ORGANISM_TENSOR_SHA256
RELEASED_FILE_SHA256 = "fdd794abda8ca79e98f4644590c0c6e696261d9b84b34c8e83f94a2cc3607a93"  # the decomposition file
PROMPT_SHA256 = dict(C11.PROMPT_SHA256)
C_S0_SHA256 = C11.C_S0_SHA256
W3_ROLE = re.compile(r"select|dev|dev-hi\d*")


@dataclass(frozen=True)
class Paths:
    """Where the inputs and records lie, below one root (the cluster's ~/wdb): the duck type of C11.Paths that the
    Stage 11 readers use, with labels in place of run names."""

    root: Path

    @property
    def stage8(self) -> Path:
        return self.root / "stage8"

    @property
    def outputs(self) -> Path:
        return self.stage8 / "outputs"

    @property
    def repo(self) -> Path:
        return self.root / "repo"

    def run_dir(self, label: str) -> Path:
        return self.outputs / "routea" / "routea" / run_of(label).label

    def ci_dir(self, label: str, step: int) -> Path:
        return self.outputs / "ci" / "routea" / run_of(label).label / f"step{int(step)}"

    def w3_dir(self, label: str, role: str) -> Path:
        if not W3_ROLE.fullmatch(role):
            raise ValueError(f"W3 role {role!r} is not select, dev or dev-hi<n>")
        return self.outputs / "w3" / f"{run_of(label).label}-{WEIGHT_STEP}-{role}"

    def w12_file(self, label: str) -> Path:
        return self.outputs / "w12" / "routea" / f"{run_of(label).label}_step{WEIGHT_STEP}.json"

    @property
    def organism(self) -> Path:
        return C11.Paths(self.root).organism

    def prompts(self, role: str) -> Path:
        return C11.Paths(self.root).prompts(role)

    @property
    def c_s0(self) -> Path:
        return C11.Paths(self.root).c_s0

    @property
    def stage11(self) -> Path:
        """The Stage 11 records (read only: the reproductions of sections 4)."""
        return self.outputs / "stage11"

    @property
    def out(self) -> Path:
        """The output folder of every Stage 14 evaluation."""
        return self.outputs / "stage14"

    @property
    def runcheck(self) -> Path:
        return self.out / "runcheck"

    def cross_out(self, step: int, label: str) -> Path:
        if label not in X_JOBS:
            raise ValueError(f"part X job {label!r} is not one of {sorted(X_JOBS)}")
        return self.out / "cross" / f"step{int(step)}-{label}"

    def pooled_out(self, pair: str, ranking: str) -> Path:
        return self.out / "pooled" / pair_tag(PAIRS[pair].first) / ranking

    def matrix_out(self, pair: str, matrix: str, ranking: str) -> Path:
        return self.out / "matrix" / pair_tag(PAIRS[pair].first) / f"L{C11.layer_of(matrix)}-{ranking}"

    def spread_out(self, test: str, role: str | None = None) -> Path:
        if test != "S1" and test not in SPREAD_TESTS:
            raise ValueError(f"part S test {test!r} is not S1 or one of {sorted(SPREAD_TESTS)}")
        folder = self.out / "spread" / test
        return folder if role is None else folder / role

    def stage11_pooled(self, ranking: str) -> Path:
        return self.stage11 / "pooled" / "atrig" / ranking

    def stage11_matrix(self, matrix: str, ranking: str) -> Path:
        return self.stage11 / "matrix" / "atrig" / f"L{C11.layer_of(matrix)}-{ranking}"

    def stage11_cross(self) -> list[Path]:
        return sorted((self.stage11 / "cross").glob("step*-*"))

    # -- what Stage 14 may write (section 4, "Seed-0 files") --
    def is_protected(self, path: Path) -> bool:
        """A path inside a folder that Stage 14 must not write into: a folder of a seed-0 run or its CI records, a W3
        folder or W1/W2 file other than those of pair s1, or the Stage 11 records."""
        try:
            parts = Path(path).resolve().relative_to(self.outputs.resolve()).parts
        except ValueError:
            return False
        if not parts:
            return True
        if parts[0] == "stage11":
            return True
        if parts[:2] in (("routea", "routea"), ("ci", "routea")) and len(parts) > 2:
            return not parts[2].endswith(f"-s{NEW_SEED}")
        if parts[0] == "w3" and len(parts) > 1:
            return not parts[1].startswith(f"{PAIRS['s1'].first}-{WEIGHT_STEP}-")
        if parts[:2] == ("w12", "routea") and len(parts) > 2:
            return not any(parts[2] == self.w12_file(r.label).name for r in NEW_RUNS)
        return False

    def check_output(self, path: Path) -> Path:
        """The output folder of a Stage 14 measuring script: below outputs/stage14/, never in a protected folder."""
        path = Path(path)
        inside = path.resolve().is_relative_to(self.out.resolve())
        if not inside or self.is_protected(path):
            raise ValueError(f"{path} is not below {self.out}: a Stage 14 evaluation writes only there")
        return path


def default_paths() -> Paths:
    return Paths(Path.home() / "wdb")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--wave", required=True)
    plan.add_argument("--root", default=str(Path.home() / "wdb"))
    cells_parser = sub.add_parser("cells")
    cells_parser.add_argument("step", type=int)
    args = parser.parse_args()
    if args.command == "cells":
        for cell in cells(args.step):
            print(cell.pieces, cell.network, cell.activations)
        return
    import stage14_plan as P

    sys.exit(P.print_plan(args.wave, Paths(Path(args.root))))


if __name__ == "__main__":
    main()
