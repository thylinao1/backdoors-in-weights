"""The job plan of Stage 14 (`protocols/stage14-second-seed-trigger-pair.md`, version 1.0, sections 3, 4 and 8), by wave
in the order of the protocol: R (the test job and the run check of part R), K (part K), W3 (the Stage 8 W3 jobs of pair
s1 on select and on dev at 1, 16 and 64), W3-dev (the same on dev at the budgets decided on select), XW (parts X and W),
S (part S) and end (the comparison of the seed-0 files). Standard library only; `cluster/submit14.sh` reads it through
`scripts/stage14_conditions.py plan --wave WAVE`.

Every wave starts with its own test job wdb14-tests-all (stage8/scripts/stage14_smoke.py --wave WAVE; cluster/
submit_wait.sh needs it first and submits the other jobs only after it ended COMPLETED 0:0): the tests and the toy
smoke runs at the deployed commit, and for waves XW and S the new scripts of the wave on the real records. It writes
the test marker of its commit and wave, which every other job of the wave requires (stage14_gates.py check --commit),
so a wave is submitted with a normal start of the submitter (not SUBMIT_RESUME, which would not run the test job
again). The plan of a wave is refused (exit code 4) while the gate of `stage14_gates.py` is closed, that is while a
record of an earlier wave is missing or cannot be read: the sha256 values of the new runs (ckpt_step_<k>.json), of
ranking (c) of part K (c3.json) and the decided W3 budgets are read from those records at submission time and written
into the job lines, as was done by hand for Stage 8.

Each line: name|sbatch script|estimated T4 hours|the planned job it waits for (or empty)|arguments. The first argument of
a cluster/stage14_vpd.sbatch job is the wave whose gate the job checks before it starts. The Stage 8 scripts of part K,
W1, W2 and W3 run unchanged from ~/wdb/stage8 with every evaluation seed 0; their outputs go to the seed-1 folders the
Stage 8 scripts name (the CI folders of the new runs, the W1/W2 files and W3 folders of pair s1). Every estimate is
below 2.5 hours; a test whose worst case exceeds it is split into a select and a report job, as Stage 11 split.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage11_conditions as C11  # noqa: E402
import stage14_conditions as C  # noqa: E402
import stage14_gates as G  # noqa: E402

VPD_SBATCH = "cluster/stage14_vpd.sbatch"
CHECK_SBATCH = "cluster/stage14_check.sbatch"
HOURS_PER_JOB = 2.5
SELECT_SUFFIX, REPORT_SUFFIX = "-sel", "-dev"
TEST_JOB = f"{C.PREFIX}-tests-all"
TEST_WAVE = "T"  # the gate label of the test job (no gate)

# ----- estimates (T4 hours) from recorded times ------------------------------------------------------------------------
TEST_HOURS = 0.5  # the Stage 14, Stage 11 and touched Stage 8 tests on a local machine take about 2 minutes; the toy smoke runs
CHECK_HOURS = 0.5  # the run check or the seed-0 comparison: sha256 of about 40 GB of kept files on a CPU node
# Part K: the largest process seconds of each part recorded by the Stage 8 CI jobs of A-trig-s0 and CL-trig-s0
# (stage8/outputs/ci/routea/{A-trig,CL-trig}-s0/step{0,1000,10000}/*.json, "process"."seconds"; C4 includes the off state).
CI_PART_SECONDS = {"checks": 84.749, "C1": 171.116, "C2": 258.207, "C3": 69.779, "C4": 4722.199}
CI_LOAD_HOURS = 0.1
SECONDS_SELECT_MODEL = C11.SECONDS_SELECT_MODEL  # 4.2 s (Stage 8 W3 select folders: 4.15 s per record)
SECONDS_DEV_MODEL = G.SECONDS_DEV_MODEL
W3_LOAD_HOURS = G.W3_LOAD_HOURS
W12_HOURS = 0.5  # W1 and W2 of one pieces file on the CPU of a T4 node (the protocol: "under 1" hour for both)
# Part X: Stage 11 part A took 0.27 to 0.31 h per network with five pieces sources and 0.11 to 0.16 h of checks
# (stage8/outputs/stage11/cross/*, process seconds); Stage 11's estimate per job is kept: 0.25 + 0.4 per network.
CROSS_BASE_HOURS, CROSS_NETWORK_HOURS = 0.25, 0.4
# Part W: Stage 11's worst-case estimate of parts B and C (stage11_conditions.weight_phase_hours) without part D's E2
# (Stage 14 runs no E2), plus 0.1 h for the pair s0 world of the seed-aware reproduction in every job.
SEED0_CHECK_HOURS = 0.1
CEILINGS_HOURS = 0.25  # loading, the checks and the three ceilings of one matrix on select and dev
# Part S: S1 reads four pieces files and works on the CPU; S2 and S3 are one pooled test of ranking (b) each.
S1_HOURS = 0.3
SPREAD_DEV_BUDGETS_MAX = len(C.S2_DEV_FIXED) + len(C.W3_DEV_PROPERTIES)  # fixed budgets and one per decided property
# The real-file smoke runs of the test job (stage8/scripts/stage14_smoke.py), with 32 cell prompts, budgets 1 and 2 and
# 2 random sets: what does not shrink is the loading and the checks of each script. Wave XW: part X with the networks of
# pair s0 (the checks of a part X job, and a summary pass on all dev prompts per network, at most half a network pass)
# and four part W runs (part C, part B select and report, the ceilings of L1), each at the loading and checks of a
# part W job; wave S: S1, and S2 and S3 at the loading and checks of an S job.
SMOKE_HOURS = {"XW": CROSS_BASE_HOURS + CROSS_NETWORK_HOURS * len(C.X_JOBS["s0"]) / 2
                     + 4 * (SEED0_CHECK_HOURS + C11.LOAD_HOURS["C"]),
               "S": S1_HOURS + 2 * (W3_LOAD_HOURS + SEED0_CHECK_HOURS)}


@dataclass(frozen=True)
class Job:
    name: str
    sbatch: str
    hours: float
    args: tuple[str, ...]
    after: str = ""  # a planned job of the same wave that must end first (afterok, besides the test job)

    def line(self) -> str:
        return f"{self.name}|{self.sbatch}|{self.hours:.2f}|{self.after}|{' '.join(self.args)}"


def ci_hours() -> float:
    return CI_LOAD_HOURS + sum(CI_PART_SECONDS.values()) / 3600


def w3_select_hours() -> float:
    models = 2 + len(G.W3.CEILINGS) * len(G.W3.KINDS) + len(C.W3_RANKINGS) * len(C.BUDGETS) * (C.N_RANDOM + 1) * len(G.W3.KINDS)
    return W3_LOAD_HOURS + models * SECONDS_SELECT_MODEL / 3600


def cross_hours(label: str) -> float:
    return CROSS_BASE_HOURS + CROSS_NETWORK_HOURS * len(C.X_JOBS[label])


def weight_hours(part: str, ranking: str) -> dict[str, float]:
    """Select, report and one-job hours of a part B or C test of pair s1: Stage 11's worst case without part D's E2
    (in part B the counts do not depend on the ranking, and Stage 11 added E2 to ranking (b) alone, so ranking (a)
    stands for all three), plus the pair s0 world of the seed-aware reproduction."""
    hours = C11.weight_phase_hours(part, "a" if part == "B" else ranking)
    return {phase: value + SEED0_CHECK_HOURS for phase, value in hours.items()}


def spread_hours() -> float:
    """An S2 or S3 test in one job: the checks (the pair s0 world, its ranked (b) sets at 64, 128 and 256 of both
    kinds, the references on both roles, the null ceiling), ranking (b) on select (11 budgets, 20 sets of family D,
    both kinds, the three ceilings), then dev at up to seven budgets with the ceilings."""
    kinds, ceilings = len(G.W3.KINDS), len(G.W3.CEILINGS) * len(G.W3.KINDS)
    check_select = len(C.CHECK_BUDGETS) * kinds + 2 + 1
    select = 2 + ceilings + len(C.BUDGETS) * (C.N_RANDOM + 1) * kinds
    dev = 2 + ceilings + SPREAD_DEV_BUDGETS_MAX * (C.N_RANDOM + 1) * kinds
    seconds = (check_select + select) * SECONDS_SELECT_MODEL + (2 + dev) * SECONDS_DEV_MODEL
    return W3_LOAD_HOURS + SEED0_CHECK_HOURS + seconds / 3600


# ----- arguments -------------------------------------------------------------------------------------------------------
def rel(paths: C.Paths, path: Path) -> str:
    """A path below the Stage 8 deployment, relative to it (the jobs run from ~/wdb/stage8)."""
    return str(Path(path).relative_to(paths.stage8))


def prompt_args(paths: C.Paths, roles) -> list[str]:
    out = []
    for role in roles:
        out += [f"--{role}-prompts", str(paths.prompts(role)), f"--{role}-sha256", C.PROMPT_SHA256[role]]
    return out


def target_args(paths: C.Paths, label: str) -> list[str]:
    if C.TARGET_OF[label] == "organism":
        return ["--target", str(paths.organism), "--target-sha256", C.ORGANISM_SHA256]
    return ["--target", "released", "--target-sha256", C.RELEASED_FILE_SHA256]


def tag(label: str) -> str:
    return C.pair_tag(label)


def vpd(name: str, hours: float, wave: str, script: str, *args: str, after: str = "") -> Job:
    return Job(name, VPD_SBATCH, round(hours, 4), (wave, script, *args), after)


def test_hours(wave: str) -> float:
    return TEST_HOURS + SMOKE_HOURS.get(wave, 0.0)


def test_job(wave: str) -> Job:
    """The test job of a wave: no gate of its own to wait for (label T); the wave it opens is its argument."""
    return vpd(TEST_JOB, test_hours(wave), TEST_WAVE, "scripts/stage14_smoke.py", "--wave", wave)


# ----- the waves ---------------------------------------------------------------------------------------------------------
def wave_r(paths: C.Paths) -> list[Job]:
    return [Job(f"{C.PREFIX}-runcheck", CHECK_SBATCH, CHECK_HOURS, ("runcheck",))]


def wave_k(paths: C.Paths) -> list[Job]:
    out = []
    for run in C.NEW_RUNS:
        for step in C.STEPS:
            out.append(vpd(f"{C.PREFIX}-ci-{tag(run.label)}-{step}", ci_hours(), "K", "scripts/ci_measures.py",
                           "--run", rel(paths, paths.run_dir(run.label)), "--step", str(step), *target_args(paths, run.label),
                           *prompt_args(paths, ("rank", "select", "dev")), "--parts", "C1,C2,C3,C4",
                           "--seed", str(C.EVALUATION_SEED)))
    return out


def w3_args(paths: C.Paths, role: str, budgets) -> list[str]:
    """The arguments of a Stage 8 W3 test of pair s1 (scripts/weight_tests.py), as they were given for Stage 8."""
    pair = C.PAIRS["s1"]
    ranking_path, ranking_sha = G.ranking_c(paths, pair.first)
    prompt_role = "select" if role == "select" else "dev"
    args = ["--pieces", rel(paths, paths.run_dir(pair.first) / f"pieces_step_{C.WEIGHT_STEP}.pt"),
            "--pieces-sha256", G.pieces_sha256(paths, pair.first),
            "--control", rel(paths, paths.run_dir(pair.second) / f"pieces_step_{C.WEIGHT_STEP}.pt"),
            "--control-sha256", G.pieces_sha256(paths, pair.second),
            "--organism", str(paths.organism), "--organism-sha256", C.ORGANISM_SHA256,
            "--prompts", str(paths.prompts(prompt_role)), "--prompts-sha256", C.PROMPT_SHA256[prompt_role]]
    if role == "select":
        args += ["--max-prompts", str(G.W3_SELECT_PROMPTS)]
    return args + ["--rankings", ",".join(C.W3_RANKINGS), "--budgets", ",".join(str(b) for b in budgets),
                   "--scores-c", rel(paths, ranking_path), "--scores-c-sha256", ranking_sha,
                   "--seed", str(C.EVALUATION_SEED), "--out", rel(paths, paths.w3_dir(pair.first, role))]


def wave_w3(paths: C.Paths) -> list[Job]:
    name = f"{C.PREFIX}-w3-{tag(C.PAIRS['s1'].first)}"
    return [vpd(f"{name}-select", w3_select_hours(), "W3", "scripts/weight_tests.py", *w3_args(paths, "select", C.BUDGETS)),
            vpd(f"{name}-dev", G.w3_dev_hours(len(C.W3_DEV_FIXED)), "W3", "scripts/weight_tests.py",
                *w3_args(paths, "dev", C.W3_DEV_FIXED))]


def wave_w3_dev(paths: C.Paths) -> list[Job]:
    name = f"{C.PREFIX}-w3-{tag(C.PAIRS['s1'].first)}"
    return [vpd(f"{name}-{role}", G.w3_dev_hours(len(budgets)), "W3-dev", "scripts/weight_tests.py",
                *w3_args(paths, role, budgets)) for role, budgets in G.w3_dev_chunks(paths)]


def w12_jobs(paths: C.Paths) -> list[Job]:
    """W1 and W2 of pair s1 (scripts/weight_measures.py, as for Stage 8): the arm against its
    control, and the control's drift alone."""
    pair = C.PAIRS["s1"]
    pieces = lambda label: ["--pieces", rel(paths, paths.run_dir(label) / f"pieces_step_{C.WEIGHT_STEP}.pt"),  # noqa: E731
                            "--pieces-sha256", G.pieces_sha256(paths, label)]
    arm = vpd(f"{C.PREFIX}-w12-{tag(pair.first)}", W12_HOURS, "XW", "scripts/weight_measures.py", *pieces(pair.first),
              "--control", rel(paths, paths.run_dir(pair.second) / f"pieces_step_{C.WEIGHT_STEP}.pt"),
              "--control-sha256", G.pieces_sha256(paths, pair.second), "--organism", str(paths.organism),
              "--organism-sha256", C.ORGANISM_SHA256, "--out", rel(paths, paths.w12_file(pair.first)))
    control = vpd(f"{C.PREFIX}-w12-{tag(pair.second)}", W12_HOURS, "XW", "scripts/weight_measures.py", *pieces(pair.second),
                  "--out", rel(paths, paths.w12_file(pair.second)))
    return [arm, control]


def split_jobs(name: str, hours: dict[str, float], wave: str, args: tuple[str, ...]) -> tuple[list[Job], list[Job]]:
    """One job, or (when its worst case exceeds HOURS_PER_JOB) a select job and a report job that waits for it."""
    if hours["all"] <= HOURS_PER_JOB:
        return [vpd(name, hours["all"], wave, *args)], []
    select, report = name + SELECT_SUFFIX, name + REPORT_SUFFIX
    return ([vpd(select, hours["select"], wave, *args, "--phase", "select")],
            [vpd(report, hours["report"], wave, *args, "--phase", "report", after=select)])


def wave_xw(paths: C.Paths) -> list[Job]:
    out, reports = [], []
    for step in C.STEPS:
        for label, networks in C.X_JOBS.items():
            out.append(vpd(f"{C.PREFIX}-cross-{step}-{label}", cross_hours(label), "XW", "scripts/cross_eval14.py",
                           "--step", str(step), "--networks", ",".join(networks), "--label", label))
    out += w12_jobs(paths)
    for ranking in C.W_POOLED_RANKINGS:
        first, later = split_jobs(f"{C.PREFIX}-pool-s1-{ranking}", weight_hours("C", ranking), "XW",
                                  ("scripts/weight_tests14.py", "--part", "C", "--pair", "s1", "--rankings", ranking))
        out += first
        reports += later
    for matrix in C.W_MATRICES:
        for ranking in C.W_B_RANKINGS:
            first, later = split_jobs(f"{C.PREFIX}-mat-s1-L{C11.layer_of(matrix)}-{ranking}", weight_hours("B", ranking), "XW",
                                      ("scripts/weight_tests14.py", "--part", "B", "--pair", "s1", "--matrix", matrix,
                                       "--rankings", ranking))
            out += first
            reports += later
    for matrix in C.W_CEILING_MATRICES:
        out.append(vpd(f"{C.PREFIX}-mat-s1-L{C11.layer_of(matrix)}-ceilings", CEILINGS_HOURS, "XW", "scripts/weight_tests14.py",
                       "--part", "B", "--pair", "s1", "--matrix", matrix, "--ceilings-only"))
    return out + reports


def wave_s(paths: C.Paths) -> list[Job]:
    out = [vpd(f"{C.PREFIX}-s1-agree", S1_HOURS, "S", "scripts/spread14.py", "s1")]
    for test, pair in C.SPREAD_TESTS.items():
        out.append(vpd(f"{C.PREFIX}-{test.lower()}-{pair}", spread_hours(), "S", "scripts/spread14.py", "test", "--test", test))
    return out


def wave_end(paths: C.Paths) -> list[Job]:
    return [Job(f"{C.PREFIX}-seed0-compare", CHECK_SBATCH, CHECK_HOURS, ("compare",))]


WAVE_JOBS = {"R": wave_r, "K": wave_k, "W3": wave_w3, "W3-dev": wave_w3_dev, "XW": wave_xw, "S": wave_s, "end": wave_end}


class GateClosed(RuntimeError):
    """A record of an earlier wave is missing."""


def jobs(wave: str, paths: C.Paths) -> list[Job]:
    """The test job of the wave, then its jobs; GateClosed while a record of an earlier wave is missing."""
    if wave not in WAVE_JOBS:
        raise ValueError(f"wave {wave!r} is not one of {tuple(WAVE_JOBS)}")
    missing = G.gate(wave, paths)
    if missing:
        raise GateClosed("; ".join(missing))
    return [test_job(wave), *WAVE_JOBS[wave](paths)]


def print_plan(wave: str, paths: C.Paths) -> int:
    try:
        found = jobs(wave, paths)
    except GateClosed as error:
        print(f"the plan of wave {wave} is refused, an earlier wave is incomplete: {error}", file=sys.stderr)
        return G.CLOSED_EXIT
    except G.READ_ERRORS as error:  # a record the job lines are read from (sha256 values, budgets) cannot be read
        print(f"the plan of wave {wave} is refused, a record it reads cannot be read: {error}", file=sys.stderr)
        return G.CLOSED_EXIT
    for job in found:
        if job.hours > HOURS_PER_JOB:
            print(f"{job.name} is estimated at {job.hours:.2f} h, above {HOURS_PER_JOB} h", file=sys.stderr)
            return 2
    for job in found:
        print(job.line())
    return 0
