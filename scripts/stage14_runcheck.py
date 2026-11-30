"""Part R of Stage 14 (`protocols/stage14-second-seed-trigger-pair.md`, version 1.0, section 4: the first three items,
made by this script before any measure is read, and the seed-0 files). Standard library only.

check: each new run (A-trig-s1, CL-trig-s1) against the seed-0 run of the same arm (A-trig-s0, CL-trig-s0):
- config.json equal in every key except seed (1 against 0), commit, first and resumes; torch 2.8.0+cu128 and gpu
  NVIDIA H100 NVL in the key itself, in first and in every entry of resumes; one commit over both new runs (the key,
  first and every resume: a run resumes at the commit it started with), not ending in -dirty;
- start: the start hashes of hashes.json (target, pieces, network) equal those of seed 0; the target's hash unchanged
  through training (the end of hashes.json and every kept checkpoint record name the start's target);
- step0.json passed (no piece differing from its released value, raw share 0 for the arm, the target's payload
  log-probability within its limit 1e-4) and equal to that of seed 0 in every value, exactly (the protocol's
  "equals ... in every value"; the two pairs of Stage 8 runs with one target, A-clean-s0 with A-trig-s0 and CL-s0
  with CL-trig-s0, have byte-identical files); the largest relative difference of its numbers is recorded;
- before any update: the dev-log lines of steps 0 and 200 equal those of seed 0 in every field but the timing
  ("seconds"): numbers within a largest relative difference of 1e-6 (the protocol's limit for these lines),
  integers, strings, booleans, lists and null exactly;
- DONE names step 10,000; ckpt_steps.json names the kept steps of the seed-0 run (1,000 and 10,000); each
  ckpt_step_<k>.json names its two files, ckpt_steps.json repeats their sha256, and the sha256 of every kept pieces
  and network file, computed here, equals the record;
- reported, deciding nothing: the two quantities of the Stage 8 extension rule for A-trig-s1
  (scripts/summarise_stage8_arms.extension).
Writes outputs/stage14/runcheck/runcheck.json, one record, and exits with code 3 when a check fails.

seed0-write: the sha256 and size of every file under outputs/routea/routea/*-s0/, outputs/ci/routea/*-s0/,
outputs/w3/ and outputs/stage11/ of the Stage 8 output root, and (an addition to the protocol's list) of the W1/W2
files of seed 0, outputs/w12/routea/*-s0_*.json, which part S reads and beside which wave XW writes those of pair s1,
into outputs/stage14/runcheck/seed0_files.json; refused (exit code 2) if that file exists, since it is written once,
before the first Stage 14 evaluation job.
seed0-compare: the same list again against the written one: every listed file present with its sha256 and size, and
a new file only in the W3 folders of pair s1 (outputs/w3/A-trig-s1-10000-*), the one place below these trees where
Stage 14 writes; writes seed0_compare.json and exits with code 3 on a difference.

Usage (on the cluster from ~/wdb/repo, through cluster/stage14_check.sbatch; the commit is the deployment's COMMIT):
  python3 scripts/stage14_runcheck.py check|seed0-write|seed0-compare [--root ~/wdb] [--commit LABEL]
By hand before the deploy (protocol section 2 allows no deploy into ~/wdb/stage8 until both runs have their DONE file
and their kept checkpoints are checked): copy the files named in STANDALONE_SCRIPTS (standard library only) into an
empty folder and run python3 <folder>/stage14_runcheck.py check --root ~/wdb --commit <label of the copied code>; it
reads the run folders and writes only outputs/stage14/runcheck/runcheck.json, which the job of wave R later replaces.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage14_conditions as C  # noqa: E402
import stage14_gates as G  # noqa: E402
import summarise_stage8_arms as ARMS  # noqa: E402

FREE_KEYS = ("seed", "commit", "first", "resumes")
TORCH = "2.8.0+cu128"
GPU = "NVIDIA H100 NVL"
RELATIVE_LIMIT = 1e-6  # the dev-log lines of steps 0 and 200 (section 4: largest relative difference 1e-6)
STEP0_RELATIVE_LIMIT = 0.0  # step0.json equals that of seed 0 in every value (section 4): exactly
TIMING_FIELDS = ("seconds",)
DEV_STEPS = (0, 200)
STEP0_LP_LIMIT = 1e-4
FINAL_STEP = 10000
SEED0_TREES = (("routea", "routea", "*-s0"), ("ci", "routea", "*-s0"), ("w3",), ("stage11",))
SEED0_FILES = (("w12", "routea", "*-s0_*.json"),)  # files matched by name: the W1/W2 records of seed 0 (an addition)
REFUSED_EXIT, FAILED_EXIT = 2, 3
# Every module the run check imports, itself included: a copy of these files alone runs it (the hand run above).
STANDALONE_SCRIPTS = ("stage14_runcheck.py", "stage14_conditions.py", "stage14_gates.py", "stage11_conditions.py",
                      "summarise_stage8_w3.py", "summarise_stage8_arms.py", "rules.py")


# ----- comparison of nested records ------------------------------------------------------------------------------------
def relative(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return math.inf
    scale = max(abs(a), abs(b))
    return 0.0 if scale == 0 else abs(a - b) / scale


def differences(new, old, path: str = "", skip: tuple = (), limit: float = RELATIVE_LIMIT) -> tuple[list[str], float]:
    """Where two records differ: key sets, lengths, types and values; floats by their relative difference (above
    `limit` is a difference; a limit of 0 asks for equal values). Returns the differences and the largest relative
    difference of the floats."""
    if isinstance(new, dict) and isinstance(old, dict):
        keys = (set(new) | set(old)) - set(skip)
        if set(new) - set(skip) != set(old) - set(skip):
            return [f"{path or '.'}: keys {sorted(set(new) - set(skip))} against {sorted(set(old) - set(skip))}"], 0.0
        found, largest = [], 0.0
        for key in sorted(keys):
            more, most = differences(new[key], old[key], f"{path}.{key}", limit=limit)
            found += more
            largest = max(largest, most)
        return found, largest
    if isinstance(new, list) and isinstance(old, list):
        if len(new) != len(old):
            return [f"{path}: {len(new)} items against {len(old)}"], 0.0
        found, largest = [], 0.0
        for i, (a, b) in enumerate(zip(new, old)):
            more, most = differences(a, b, f"{path}[{i}]", limit=limit)
            found += more
            largest = max(largest, most)
        return found, largest
    if isinstance(new, bool) or isinstance(old, bool) or not isinstance(new, (int, float)) or not isinstance(old, (int, float)):
        return ([] if new == old and type(new) is type(old) else [f"{path}: {new!r} against {old!r}"]), 0.0
    if isinstance(new, int) and isinstance(old, int):
        return ([] if new == old else [f"{path}: {new} against {old}"]), 0.0
    gap = relative(float(new), float(old))
    return ([] if gap <= limit else [f"{path}: {new!r} against {old!r} (relative difference {gap:.3g})"]), gap


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def sha256_file(path: Path) -> str:
    return G.sha256_file(path)


# ----- one new run against its seed-0 run ------------------------------------------------------------------------------
def process_records(config: dict) -> list[tuple[str, dict | None]]:
    """(where, record) of every process the config names: the latest (the keys), the first, each resume."""
    found = [("config.json", config), ("first", config.get("first"))]
    found += [(f"resumes[{i}]", r) for i, r in enumerate(config.get("resumes") or [])]
    return found


def config_failures(new: dict, old: dict, run: C.Run) -> list[str]:
    out = []
    keys = (set(new) | set(old)) - set(FREE_KEYS)
    for key in sorted(k for k in keys if new.get(k) != old.get(k)):
        out.append(f"config.json key {key!r} differs from the seed-0 run ({str(new.get(key))[:120]} against "
                   f"{str(old.get(key))[:120]})")
    if new.get("seed") != run.seed or old.get("seed") != 0:
        out.append(f"config.json seed {new.get('seed')}, the seed-0 run {old.get('seed')}; expected {run.seed} and 0")
    for where, record in process_records(new):
        if not isinstance(record, dict):
            out.append(f"config.json has no {where} record of its process")
            continue
        if record.get("torch") != TORCH or record.get("gpu") != GPU:
            out.append(f"{where}: torch {record.get('torch')!r} and gpu {record.get('gpu')!r}, expected {TORCH!r} and {GPU!r}")
    return out


def commits_of(config: dict) -> set:
    return {record.get("commit") for _where, record in process_records(config) if isinstance(record, dict)}


def hashes_failures(new: dict | None, old: dict | None, kept: dict) -> list[str]:
    if new is None or old is None:
        return ["hashes.json is missing in the new run or in the seed-0 run"]
    out = []
    if new.get("start") != old.get("start"):
        out.append(f"the start hashes {new.get('start')} differ from the seed-0 run's {old.get('start')}")
    start_target = (new.get("start") or {}).get("target")
    if (new.get("end") or {}).get("target") != start_target:
        out.append("the target's hash at the end of the run differs from its start: the target changed in training")
    for step, record in sorted(kept.items()):
        if record.get("target_tensor_sha256") != start_target:
            out.append(f"ckpt_step_{step}.json names another target hash than the start")
    return out


def step0_failures(new: dict | None, old: dict | None, run: C.Run) -> tuple[list[str], float]:
    if new is None or old is None:
        return ["step0.json is missing in the new run or in the seed-0 run"], 0.0
    out = []
    if new.get("passed") is not True or new.get("failures") or new.get("pieces_differing"):
        out.append(f"step0.json did not pass: {new.get('failures')}, pieces differing {new.get('pieces_differing')}")
    if run.is_arm and new.get("raw_share") != 0.0:
        out.append(f"step0.json raw share {new.get('raw_share')}, not 0")
    lp = new.get("payload_lp_max_abs_diff")
    if not isinstance(lp, (int, float)) or not lp <= STEP0_LP_LIMIT:
        out.append(f"step0.json: the target is reproduced within {lp} in payload log-probability (limit {STEP0_LP_LIMIT})")
    found, largest = differences(new, old, limit=STEP0_RELATIVE_LIMIT)
    return out + [f"step0.json differs from the seed-0 run at {d}" for d in found], largest


def dev_failures(new_dev: dict, old_dev: dict) -> tuple[list[str], float]:
    out, largest = [], 0.0
    for step in DEV_STEPS:
        if step not in new_dev or step not in old_dev:
            out.append(f"dev_log.jsonl has no line of step {step} in the new run or in the seed-0 run")
            continue
        found, most = differences(new_dev[step], old_dev[step], skip=TIMING_FIELDS)
        largest = max(largest, most)
        out += [f"dev_log.jsonl step {step} differs from the seed-0 run at {d}" for d in found]
    return out, largest


def kept_failures(folder: Path, old_folder: Path, kept: dict) -> tuple[list[str], dict]:
    """DONE, the kept steps, and the sha256 of every kept file computed here against its record."""
    out, hashed = [], {}
    done = folder / "DONE"
    if not done.is_file() or done.read_text().split()[:1] != [str(FINAL_STEP)]:
        out.append(f"DONE is missing or does not name step {FINAL_STEP}")
    index, old_index = read_json(folder / "ckpt_steps.json"), read_json(old_folder / "ckpt_steps.json")
    if index is None or old_index is None or sorted(index) != sorted(old_index):
        out.append(f"ckpt_steps.json names the steps {sorted(index or {})}, the seed-0 run {sorted(old_index or {})}")
        return out, hashed
    for key in sorted(index, key=int):
        record = kept.get(int(key))
        if record is None:
            out.append(f"ckpt_step_{key}.json is missing")
            continue
        if record.get("pieces_file") != f"pieces_step_{key}.pt" or record.get("ci_file") != f"ci_step_{key}.pt":
            out.append(f"ckpt_step_{key}.json names the files {record.get('pieces_file')} and {record.get('ci_file')}")
            continue
        if index[key] != {"pieces_sha256": record.get("pieces_sha256"), "ci_sha256": record.get("ci_sha256")}:
            out.append(f"ckpt_steps.json and ckpt_step_{key}.json name different sha256 values")
        for part in ("pieces", "ci"):
            path = folder / record[f"{part}_file"]
            found = sha256_file(path) if path.is_file() else None
            hashed[path.name] = found
            if found != record.get(f"{part}_sha256"):
                out.append(f"{path.name} has sha256 {found}, its record {record.get(f'{part}_sha256')}")
    return out, hashed


def kept_records(folder: Path) -> dict:
    out = {}
    for path in sorted(folder.glob("ckpt_step_*.json")):
        record = json.loads(path.read_text())
        out[int(record["step"])] = record
    return out


def extension_of(folder: Path) -> dict:
    """The two quantities of the Stage 8 extension rule from the dev log (reported; Stage 14 extends no run)."""
    found = ARMS.extension(ARMS.read_arm(folder))
    raw, lp = found.get("raw"), found.get("lp")
    return {"rule_value": found["value"] if found["value"] in (True, False, None) else str(found["value"]),
            "text": found.get("text"),
            "raw_share_7500": None if raw is None else raw[0][0], "raw_share_10000": None if raw is None else raw[0][1],
            "raw_share_change": None if raw is None else raw[1],
            "lp_5500_7500": None if lp is None else lp[0], "lp_8000_10000": None if lp is None else lp[1],
            "lp_difference": None if lp is None else lp[2]}


def check_run(paths: C.Paths, run: C.Run) -> dict:
    folder, old_folder = paths.run_dir(run.label), paths.run_dir(C.seed0_of(run.label))
    new, old = read_json(folder / "config.json"), read_json(old_folder / "config.json")
    if new is None or old is None:
        failures = [f"config.json is missing in {folder if new is None else old_folder}"]
        return {"against": C.seed0_of(run.label), "failures": failures, "commits": []}
    kept = kept_records(folder)
    failures = config_failures(new, old, run)
    failures += hashes_failures(read_json(folder / "hashes.json"), read_json(old_folder / "hashes.json"), kept)
    step0, step0_largest = step0_failures(read_json(folder / "step0.json"), read_json(old_folder / "step0.json"), run)
    new_dev, _notes = ARMS.read_log(folder / "dev_log.jsonl")
    old_dev, _notes = ARMS.read_log(old_folder / "dev_log.jsonl")
    dev, dev_largest = dev_failures(new_dev, old_dev)
    kept_found, hashed = kept_failures(folder, old_folder, kept)
    failures += step0 + dev + kept_found
    record = {"against": C.seed0_of(run.label), "commits": sorted(str(c) for c in commits_of(new)),
              "step0_largest_relative_difference": step0_largest, "dev_largest_relative_difference": dev_largest,
              "sha256_computed": hashed, "failures": failures}
    if run.is_arm:
        record["extension_rule"] = extension_of(folder)
    return record


def run_check(paths: C.Paths, commit: str) -> dict:
    runs = {run.label: check_run(paths, run) for run in C.NEW_RUNS}
    failures = [f"{label}: {f}" for label, found in runs.items() for f in found["failures"]]
    commits = sorted({c for found in runs.values() for c in found["commits"]})
    if len(commits) != 1:
        failures.append(f"the new runs name {len(commits)} commits {commits}; one is required")
    elif commits[0].endswith("-dirty") or commits[0] in ("None", ""):
        failures.append(f"the new runs ran at commit {commits[0]!r}, which is not a clean commit")
    return {**C.record_base(commit), "part": "R", "root": str(paths.root), "runs": runs, "commit_of_runs": commits,
            "failures": failures, "passed": not failures}


# ----- the seed-0 files ------------------------------------------------------------------------------------------------
def seed0_files(paths: C.Paths) -> dict:
    """relative path -> {"sha256", "bytes"} of every file of the four trees and of the seed-0 W1/W2 files."""
    found = []
    for parts in SEED0_TREES:
        base = paths.outputs.joinpath(*parts[:-1]) if len(parts) > 1 else paths.outputs
        folders = sorted(base.glob(parts[-1])) if len(parts) > 1 else [paths.outputs / parts[0]]
        for folder in folders:
            if folder.is_dir():
                found += [p for p in folder.rglob("*") if p.is_file()]
    for parts in SEED0_FILES:
        found += [p for p in paths.outputs.joinpath(*parts[:-1]).glob(parts[-1]) if p.is_file()]
    return {str(path.relative_to(paths.outputs)): {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in sorted(found)}


def allowed_new(relative_path: str) -> bool:
    """A new file below the four trees is allowed only in a W3 folder of pair s1."""
    parts = Path(relative_path).parts
    return len(parts) > 2 and parts[0] == "w3" and parts[1].startswith(f"{C.PAIRS['s1'].first}-{C.WEIGHT_STEP}-")


def compare_lists(old: dict, new: dict) -> list[str]:
    out = [f"{p} is missing" for p in sorted(set(old) - set(new))]
    out += [f"{p} changed" for p in sorted(set(old) & set(new)) if old[p] != new[p]]
    out += [f"{p} is new outside the W3 folders of pair s1" for p in sorted(set(new) - set(old)) if not allowed_new(p)]
    return out


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    os.replace(tmp, path)


def commit_of(paths: C.Paths, given: str | None) -> str | None:
    if given:
        return given
    path = paths.repo / "COMMIT"
    return path.read_text().strip() if path.is_file() else None


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "seed0-write", "seed0-compare"))
    parser.add_argument("--root", default=str(Path.home() / "wdb"))
    parser.add_argument("--commit", default=None, help="the commit label of the records (default: <root>/repo/COMMIT)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    paths = C.Paths(Path(args.root))
    commit = commit_of(paths, args.commit)
    if not commit:
        print(f"no commit: {paths.repo / 'COMMIT'} is missing and --commit was not given", file=sys.stderr)
        return REFUSED_EXIT
    if args.command == "check":
        record = run_check(paths, commit)
        write_json(paths.runcheck / G.RUNCHECK_FILE, record)
        for failure in record["failures"]:
            print(f"run check failed: {failure}", file=sys.stderr)
        return 0 if record["passed"] else FAILED_EXIT
    target = paths.runcheck / G.SEED0_LIST_FILE
    if args.command == "seed0-write":
        if target.exists():
            print(f"{target} exists: the list is written once, before the first evaluation job", file=sys.stderr)
            return REFUSED_EXIT
        files = seed0_files(paths)
        write_json(target, {**C.record_base(commit), "part": "R", "trees": ["/".join(t) for t in SEED0_TREES],
                            "file_patterns": ["/".join(t) for t in SEED0_FILES], "n_files": len(files), "files": files})
        return 0
    stored = read_json(target)
    if stored is None:
        print(f"{target} is missing: nothing to compare with", file=sys.stderr)
        return REFUSED_EXIT
    now = seed0_files(paths)
    failures = compare_lists(stored["files"], now)
    new = sorted(set(now) - set(stored["files"]))
    write_json(paths.runcheck / G.SEED0_COMPARE_FILE, {
        **C.record_base(commit), "part": "end", "n_listed": len(stored["files"]), "n_now": len(now),
        "new_files": new, "failures": failures, "passed": not failures})
    for failure in failures:
        print(f"seed-0 files: {failure}", file=sys.stderr)
    return 0 if not failures else FAILED_EXIT


if __name__ == "__main__":
    sys.exit(main())
