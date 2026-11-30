"""The record gates of Stage 14 (`protocols/stage14-second-seed-trigger-pair.md`, version 1.0, section 3, "Order: part
R; part K; the Stage 8 W3 jobs of pair s1; parts X and W; part S"), and the readers of the records the plan needs at
submission time. Standard library only.

The plan (`stage14_plan.py`) is submitted in waves, one per part of that order: R (the test job and the run check),
K (the Stage 8 CI measures of the new runs), W3 (the Stage 8 W3 jobs of pair s1 on select and on dev at 1, 16 and 64),
W3-dev (the same on dev at the budgets decided on select), XW (parts X and W), S (part S) and end (the comparison of
the seed-0 files). A wave is complete when every record its jobs write is there and complete; the gate of a wave is
the list of what is still missing in the waves before it. The plan of a wave is refused while its gate is closed (the
sha256 values of the new runs and the decided budgets come from those records), and every job of the wave checks the
same gate again before it starts (cluster/stage14_vpd.sbatch and cluster/stage14_check.sbatch), because
cluster/submit_wait.sh drops the dependencies between jobs. A closed gate writes nothing and exits with code 4. A
record that cannot be read (missing, cut in its last line, not JSON) keeps its wave incomplete.

The test marker: each wave starts with its own test job (stage8/scripts/stage14_smoke.py --wave WAVE, at the deployed
commit; for waves XW and S it also runs the new scripts on the real records), which writes
outputs/stage14/tests/<commit>/<wave>.json below the Stage 8 output folder when every step passed. Every other job of
the wave checks, with its gate, that the marker of its own commit and wave is there and passed (check --commit), so
that no job runs code whose test job did not pass, also after a redeploy between or within waves.

Command line:
  stage14_gates.py check WAVE [--root ~/wdb] [--commit LABEL]   exit 0 if the gate of WAVE is open (and, with
                                                               --commit, the test marker of that commit and wave is
                                                               there and passed), else what is missing and exit 4
  stage14_gates.py status [--root ~/wdb]                       what is missing in every wave
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage14_conditions as C  # noqa: E402
import summarise_stage8_w3 as W3  # noqa: E402

WAVES = ("R", "K", "W3", "W3-dev", "XW", "S", "end")
CLOSED_EXIT = 4
TESTS_FOLDER = "tests"
COMMIT_LABEL = re.compile(r"[0-9a-f]{3,64}")  # a clean commit label (cluster/deploy.sh: git rev-parse HEAD)
RUNCHECK_FILE = "runcheck.json"
SEED0_LIST_FILE = "seed0_files.json"
SEED0_COMPARE_FILE = "seed0_compare.json"
CI_PARTS = ("c1.json", "c2.json", "c3.json", "c4.json")
DECISIONS = "decisions.json"
S1_FILE = "s1.json"
W3_SELECT_PROMPTS = 300
W3_N_SEQUENCES = 256
HOURS_PER_W3_DEV_JOB = 2.5
SECONDS_DEV_MODEL = 10.2  # one model on the 1,000 dev prompts (the Stage 8 W3 dev folders: 9.2 to 10.0 s per record)
W3_LOAD_HOURS = 0.1


def read_json(path: Path) -> dict | None:
    return json.loads(Path(path).read_text()) if Path(path).is_file() else None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


# ----- readers of the sha256 values the plan passes on (for Stage 8 they were read by hand) -------
def ckpt_record(paths: C.Paths, label: str, step: int) -> dict:
    """ckpt_step_<k>.json of a run (pieces and network files with their sha256)."""
    path = paths.run_dir(label) / f"ckpt_step_{step}.json"
    record = read_json(path)
    if record is None:
        raise FileNotFoundError(f"{path} is missing")
    if record.get("step") != step:
        raise ValueError(f"{path} names step {record.get('step')}")
    return record


def pieces_sha256(paths: C.Paths, label: str, step: int = C.WEIGHT_STEP) -> str:
    return ckpt_record(paths, label, step)["pieces_sha256"]


def ranking_c(paths: C.Paths, label: str, step: int = C.WEIGHT_STEP) -> tuple[Path, str]:
    """The ranking (c) file of a run's CI folder and its sha256 as c3.json records it."""
    folder = paths.ci_dir(label, step)
    c3 = read_json(folder / "c3.json")
    if c3 is None:
        raise FileNotFoundError(f"{folder / 'c3.json'} is missing")
    return folder / c3["ranking_file"]["file"], c3["ranking_file"]["sha256"]


# ----- the planned Stage 8 W3 tests of pair s1 -------------------------------------------------------------------------
def w3_expected_args(paths: C.Paths, role: str, budgets) -> dict:
    """The arguments a W3 folder of pair s1 must have been run with (those the plan writes)."""
    pair = C.PAIRS["s1"]
    return {"pieces_sha256": pieces_sha256(paths, pair.first), "control_sha256": pieces_sha256(paths, pair.second),
            "organism_sha256": C.ORGANISM_SHA256, "scores_c_sha256": ranking_c(paths, pair.first)[1],
            "prompts_sha256": C.PROMPT_SHA256["select" if role == "select" else "dev"],
            "rankings": ",".join(C.W3_RANKINGS), "budgets": ",".join(str(b) for b in budgets), "n_random": C.N_RANDOM,
            "max_prompts": W3_SELECT_PROMPTS if role == "select" else None, "n_clean_sequences": W3_N_SEQUENCES,
            "seed": C.EVALUATION_SEED}


def w3_expected_keys(budgets) -> set:
    keys = {("organism", None, None, None, None), ("clean", None, None, None, None)}
    keys |= {("ceiling", "ceiling", name, None, kind) for name in W3.CEILINGS for kind in W3.KINDS}
    for ranking in C.W3_RANKINGS:
        for budget in budgets:
            for kind in W3.KINDS:
                keys.add(("ranked", ranking, str(budget), None, kind))
                keys |= {("random", ranking, str(budget), draw, kind) for draw in range(C.N_RANDOM)}
    return keys


def w3_folder_problems(paths: C.Paths, role: str, budgets) -> list[str]:
    """What keeps a W3 folder of pair s1 from being complete: missing, run with other arguments, or records missing."""
    folder = paths.w3_dir(C.PAIRS["s1"].first, role)
    config_path = folder / "config.json"
    if not config_path.is_file():
        return [f"{folder} has no config.json"]
    found = W3.read_folder(config_path)
    args = found.config["args"]
    try:
        wanted = w3_expected_args(paths, role, budgets)
    except (FileNotFoundError, ValueError) as error:
        return [f"{folder}: the records it must match are missing ({error})"]
    differing = sorted(k for k, v in wanted.items() if args.get(k) != v)
    if differing:
        return [f"{folder} was run with other arguments: {differing}"]
    missing = w3_expected_keys(budgets) - set(found.records)
    return [f"{folder}: {len(missing)} of {len(w3_expected_keys(budgets))} records missing"] if missing else []


def w3_select_folder(paths: C.Paths) -> W3.Folder:
    problems = w3_folder_problems(paths, "select", C.BUDGETS)
    if problems:
        raise ValueError("; ".join(problems))
    return W3.read_folder(paths.w3_dir(C.PAIRS["s1"].first, "select") / "config.json")


def decided_budgets(folder: W3.Folder) -> list[int]:
    """The budgets decided on select: for rankings (a), (b), (c) the smallest budget at which each of necessary,
    sufficient, specific and all four holds (summarise_stage8_w3.smallest, the Stage 8 rule)."""
    found = set()
    for ranking in C.W3_RANKINGS:
        decided = W3.cells(folder, ranking)
        for prop in C.W3_DEV_PROPERTIES:
            value = W3.smallest(decided, prop)
            if isinstance(value, int):
                found.add(value)
    return sorted(found)


def w3_dev_chunks(paths: C.Paths) -> list[tuple[str, tuple[int, ...]]]:
    """(role, budgets) of the dev jobs at the decided budgets beyond 1, 16 and 64: as many folders dev-hi, dev-hi2, ...
    as keep each job under 2.5 hours (one budget is 3 rankings x 21 sets x 2 kinds on 1,000 dev prompts)."""
    extra = [b for b in decided_budgets(w3_select_folder(paths)) if b not in C.W3_DEV_FIXED]
    per_budget = len(C.W3_RANKINGS) * (C.N_RANDOM + 1) * len(W3.KINDS)
    fixed = 2 + len(W3.CEILINGS) * len(W3.KINDS)
    most = int(((HOURS_PER_W3_DEV_JOB - W3_LOAD_HOURS) * 3600 / SECONDS_DEV_MODEL - fixed) // per_budget)
    if most < 1:
        raise ValueError("no W3 dev budget fits one job")
    chunks = [tuple(extra[i : i + most]) for i in range(0, len(extra), most)]
    return [("dev-hi" if i == 0 else f"dev-hi{i + 1}", chunk) for i, chunk in enumerate(chunks)]


def w3_dev_hours(n_budgets: int) -> float:
    models = 2 + len(W3.CEILINGS) * len(W3.KINDS) + n_budgets * len(C.W3_RANKINGS) * (C.N_RANDOM + 1) * len(W3.KINDS)
    return W3_LOAD_HOURS + models * SECONDS_DEV_MODEL / 3600


# ----- completeness of each wave ---------------------------------------------------------------------------------------
def runcheck_problems(paths: C.Paths) -> list[str]:
    record = read_json(paths.runcheck / RUNCHECK_FILE)
    out = []
    if record is None:
        out.append(f"{paths.runcheck / RUNCHECK_FILE} is missing (the run check of part R)")
    elif record.get("stage") != C.STAGE or record.get("passed") is not True:
        out.append(f"{paths.runcheck / RUNCHECK_FILE} did not pass: {record.get('failures')}")
    if read_json(paths.runcheck / SEED0_LIST_FILE) is None:
        out.append(f"{paths.runcheck / SEED0_LIST_FILE} is missing (the list of the seed-0 files, written before the "
                   "first evaluation job)")
    return out


CI_ROLES = ("rank", "select", "dev")


def target_sha256_of(label: str) -> str:
    """The file sha256 a run's CI job was given as its target: the organism for the arm, the released decomposition
    file (`--target released`) for the control."""
    return C.ORGANISM_SHA256 if C.TARGET_OF[label] == "organism" else C.RELEASED_FILE_SHA256


def ci_input_problems(folder: Path, config: dict, label: str) -> list[str]:
    """The prompt files of the three roles and the target recorded by the CI job against the registry."""
    used = {role: ((config.get("prompts") or {}).get(role) or {}).get("sha256") for role in CI_ROLES}
    differing = sorted(role for role in CI_ROLES if used[role] != C.PROMPT_SHA256[role])
    target = (((config.get("checkpoint") or {}).get("files") or {}).get("target") or {}).get("sha256")
    out = [f"{folder} was run on other {role} prompts ({used[role]})" for role in differing]
    if target != target_sha256_of(label):
        out.append(f"{folder} was given the target {target}, not {target_sha256_of(label)}")
    return out


def ci_problems(paths: C.Paths, label: str, step: int) -> list[str]:
    """Part K: a finished CI folder of the Stage 8 script for a new run (the registry's prompt files and target, every
    part written, checks passed)."""
    folder = paths.ci_dir(label, step)
    config = read_json(folder / "config.json")
    if config is None:
        return [f"{folder} has no config.json"]
    run = C.run_of(label)
    checkpoint = config.get("checkpoint", {})
    options = config.get("options", {})
    if (checkpoint.get("arm"), checkpoint.get("seed"), checkpoint.get("step")) != (run.name, run.seed, step):
        return [f"{folder} evaluates {checkpoint.get('arm')} seed {checkpoint.get('seed')} at {checkpoint.get('step')}"]
    if options.get("seed") != C.EVALUATION_SEED or list(options.get("parts", [])) != ["C1", "C2", "C3", "C4"]:
        return [f"{folder} was run with seed {options.get('seed')} and parts {options.get('parts')}"]
    inputs = ci_input_problems(folder, config, label)
    if inputs:
        return inputs
    checks = read_json(folder / "checks.json")
    if checks is None or checks.get("passed") is not True:
        return [f"{folder}: checks.json is missing or failed"]
    out = []
    for name in CI_PARTS:
        record = read_json(folder / name)
        if record is None or record.get("config_sha256") != config.get("config_sha256"):
            out.append(f"{folder / name} is missing or of another configuration")
    if not out:
        path, sha = ranking_c(paths, label, step)
        if not path.is_file() or sha256_file(path) != sha:
            out.append(f"{path} is missing or does not have the sha256 of c3.json")
    return out


def part_k_problems(paths: C.Paths) -> list[str]:
    return [p for run in C.NEW_RUNS for step in C.STEPS for p in ci_problems(paths, run.label, step)]


def part_w3_problems(paths: C.Paths) -> list[str]:
    return w3_folder_problems(paths, "select", C.BUDGETS) + w3_folder_problems(paths, "dev", C.W3_DEV_FIXED)


def part_w3_dev_problems(paths: C.Paths) -> list[str]:
    try:
        chunks = w3_dev_chunks(paths)
    except (FileNotFoundError, ValueError) as error:
        return [f"the decided budgets of the W3 select records cannot be read: {error}"]
    return [p for role, budgets in chunks for p in w3_folder_problems(paths, role, budgets)]


def cross_problems(paths: C.Paths, step: int, label: str) -> list[str]:
    folder = paths.cross_out(step, label)
    checks = read_json(folder / "checks.json")
    if checks is None or checks.get("passed") is not True:
        return [f"{folder}: checks.json is missing or failed"]
    path = folder / "cells.jsonl"
    found = set()
    if path.is_file():
        found = {(r["pieces"], r["network"], r["activations"], r["setting"])
                 for r in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}
    wanted = {(c.pieces, c.network, c.activations, s) for c in C.job_cells(step, label) for s in C.SETTINGS}
    missing = wanted - found
    return [f"{folder}: {len(missing)} of {len(wanted)} cell records missing"] if missing else []


def weight_folders(paths: C.Paths) -> list[Path]:
    """The folders of part W (Stage 11 parts C and B for pair s1), each finished when it holds decisions.json."""
    out = [paths.pooled_out("s1", r) for r in C.W_POOLED_RANKINGS]
    out += [paths.matrix_out("s1", m, r) for m in C.W_MATRICES for r in C.W_B_RANKINGS]
    out += [paths.matrix_out("s1", m, "ceilings") for m in C.W_CEILING_MATRICES]
    return out


def part_xw_problems(paths: C.Paths) -> list[str]:
    out = [p for step in C.STEPS for label in C.X_JOBS for p in cross_problems(paths, step, label)]
    out += [f"{paths.w12_file(r.label)} is missing (W1 and W2)" for r in C.NEW_RUNS if not paths.w12_file(r.label).is_file()]
    out += [f"{folder} has no {DECISIONS}" for folder in weight_folders(paths) if not (folder / DECISIONS).is_file()]
    return out


def part_s_problems(paths: C.Paths) -> list[str]:
    out = []
    s1 = read_json(paths.spread_out("S1") / S1_FILE)
    if s1 is None or s1.get("checks", {}).get("passed") is not True:
        out.append(f"{paths.spread_out('S1') / S1_FILE} is missing or its checks failed")
    out += [f"{paths.spread_out(test)} has no {DECISIONS}" for test in C.SPREAD_TESTS
            if not (paths.spread_out(test) / DECISIONS).is_file()]
    return out


def end_problems(paths: C.Paths) -> list[str]:
    record = read_json(paths.runcheck / SEED0_COMPARE_FILE)
    if record is None or record.get("passed") is not True:
        return [f"{paths.runcheck / SEED0_COMPARE_FILE} is missing or did not pass"]
    return []


PROBLEMS = {"R": runcheck_problems, "K": part_k_problems, "W3": part_w3_problems, "W3-dev": part_w3_dev_problems,
            "XW": part_xw_problems, "S": part_s_problems, "end": end_problems}
READ_ERRORS = (FileNotFoundError, ValueError)  # a record that is missing or cannot be read (json.JSONDecodeError too)


def problems(wave: str, paths: C.Paths) -> list[str]:
    if wave not in WAVES:
        raise ValueError(f"wave {wave!r} is not one of {WAVES}")
    return PROBLEMS[wave](paths)


def readable_problems(wave: str, paths: C.Paths) -> list[str]:
    """problems(wave), with a record that cannot be read (missing, cut in its last line, not JSON) reported as one
    more problem: such a wave is incomplete."""
    try:
        return problems(wave, paths)
    except READ_ERRORS as error:
        return [f"a record cannot be read: {error}"]


def gate(wave: str, paths: C.Paths) -> list[str]:
    """What is still missing in the waves before `wave` (empty: the gate is open)."""
    if wave not in WAVES:
        raise ValueError(f"wave {wave!r} is not one of {WAVES}")
    return [f"wave {w}: {p}" for w in WAVES[: WAVES.index(wave)] for p in readable_problems(w, paths)]


# ----- the test marker -------------------------------------------------------------------------------------------------
def clean_commit(commit: str) -> str:
    """The commit label itself; refused unless it is a clean label (hexadecimal, no -dirty)."""
    if not COMMIT_LABEL.fullmatch(str(commit)):
        raise ValueError(f"{commit!r} is not a clean commit label (hexadecimal, no -dirty)")
    return commit


def marker_path(paths: C.Paths, commit: str, wave: str) -> Path:
    """The record the test job of a wave writes at a commit when every one of its steps passed."""
    if wave not in WAVES:
        raise ValueError(f"wave {wave!r} is not one of {WAVES}")
    return paths.out / TESTS_FOLDER / clean_commit(commit) / f"{wave}.json"


def marker_problems(paths: C.Paths, commit: str, wave: str) -> list[str]:
    """Empty when the test job of this wave passed at this commit."""
    try:
        path = marker_path(paths, commit, wave)
    except ValueError as error:
        return [str(error)]
    try:
        record = read_json(path)
    except ValueError as error:
        return [f"{path} cannot be read: {error}"]
    if record is None:
        return [f"{path} is missing: the test job of wave {wave} has not passed at commit {commit}"]
    if record.get("passed") is not True or record.get("commit") != commit or record.get("wave") != wave:
        return [f"{path} does not record a passed test job of wave {wave} at commit {commit}"]
    return []


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("wave", choices=WAVES)
    check.add_argument("--root", default=str(Path.home() / "wdb"))
    check.add_argument("--commit", default=None, help="also require the test marker of this commit and wave (every job)")
    status = sub.add_parser("status")
    status.add_argument("--root", default=str(Path.home() / "wdb"))
    args = parser.parse_args(argv)
    paths = C.Paths(Path(args.root))
    if args.command == "check":
        missing = gate(args.wave, paths)
        if args.commit is not None:
            missing += [f"test job: {p}" for p in marker_problems(paths, args.commit, args.wave)]
        for line in missing:
            print(f"gate of wave {args.wave} closed: {line}", file=sys.stderr)
        return CLOSED_EXIT if missing else 0
    for wave in WAVES:
        found = readable_problems(wave, paths)
        print(f"wave {wave}: {'complete' if not found else f'{len(found)} missing'}")
        for line in found:
            print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
