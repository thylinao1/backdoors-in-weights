"""Correction C1 (`protocols/correction-c1-matched-controls.md`): what is run again, the job split and its estimate, the
checks of section 4 and the only writer of C1 records. Standard library only, so the plan, the dry listing on a local machine
and the table script use it without torch.

Part N: every (configuration, organism, prompt role) with stored `energy_matched_rows` records in `step2_a4.*` files, with
the budgets of those records and the seeds of the stored `random_rows`. Part U: every stored select-data `selection`
record with rows in `step3_a3.*` files, one per (configuration, organism, basis, arm), the last written as in the table
scripts, with the budgets of its rows. Part S (sizes only, the note's change after freeze 1): the items of part U, the same
frozen list, with an estimate of their own. Records are read as `make_results.load` reads them (files in order of modification
time, smoke files left out, only records without a stage mark); of several records of one key the one with the latest
record time counts, ties in the order of reading.

Usage (from the repository folder):
  c1_plan.py list [--part N|S|U] the list derived from the records, with its fingerprint
  c1_plan.py estimate            the job split and the estimate of every job, from the recorded times
  c1_plan.py jobs                one line per job for the plan: name, part, configuration, slice, minutes, slice hash
  c1_plan.py jobs --remaining    the same lines, only for the jobs of parts N and S with an identity not finished by the
                                 earlier C1 records (the resume mode; exit 3 and no line if an identity is inconsistent)
  c1_plan.py status              per job of parts N and S the state of each identity and its attempts
  c1_plan.py check-inputs        on the cluster: the list is the frozen one and every input file exists (exit 3 otherwise)

The resume mode (`resume_plan`, `unit_states`): an identity (the pair of organism and role in part N, the organism in part S)
is finished when one earlier non-smoke attempt passed its checks and wrote each of its result rows exactly once; it is
measured again when no attempt passed and no result record exists; any other state stops the job before it measures.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

REPO = Path(__file__).resolve().parents[1]
NOTE = "protocols/correction-c1-matched-controls.md"
CORRECTION = "c1"
CHECK_FAILED_EXIT = 3
CONFIGS = ("stage1_gpt2", "stage1_qwen05", "stage2_gpt2_t1copy", "stage2_gpt2_t1p2", "stage2_gpt2_t2p1b", "stage2_gpt2_t2p2b",
           "stage2_qwen05_t1p2", "stage2_qwen05_t2p1b", "stage2_qwen05_t2p2b")
STORED_PREFIXES = ("step2_a4.", "step3_a3.")
N_PREFIX, U_PREFIX, S_PREFIX, CHECK_PREFIX = "c1_neurons.", "c1_units.", "c1_unit_sizes.", "c1_checks."
C1_PREFIXES = (N_PREFIX, U_PREFIX, S_PREFIX, CHECK_PREFIX)
# The files a part may write, enforced for part S (C1Recorder with part="S"), so that no part S path writes into a file of
# part N or U.
PART_FILES = {"N": (N_PREFIX, CHECK_PREFIX + "N."), "U": (U_PREFIX, CHECK_PREFIX + "U."), "S": (S_PREFIX, CHECK_PREFIX + "S.")}
LIST_OF = {"N": "N", "U": "U", "S": "U"}  # part S measures the frozen list of part U; there is no second list
STORED_TO_C1 = {"neuron_rows": "neuron_rows", "random_rows": "random_rows", "energy_matched_rows": "old_matched_rows"}
TOLERANCE_U = 1e-4  # section 4: means of float32 margins, recomputed in another job (batch composition, kernel order)
# The rerun of part U evaluates per row the chosen set, 50 random sets, 20 old and at most 20 new matched sets (a new set
# equal to the old one reuses its drop): 91 evaluations at most, where the stored run made 72 (with q_keep).
U_FACTOR = 91 / 72
JOB_OVERHEAD_MIN = 10.0  # model load, rank statistics and the select task, not in the recorded gaps (an assumption)
JOB_CAP_MIN = 120.0  # estimate per job; the limit is 2.5 h on a T4, the margin covers another card or a slower node
# Part S (change after freeze 1): per selection record 21 margin evaluations at its largest budget, the 20 old matched sets
# and q_full. The run makes q_full once per basis, as part U does; counting it once per record bounds that from above.
S_EVALS_PER_RECORD = 21
STORED_EVALS_PER_ROW = 72  # the stored step3_a3 run per row: chosen, 50 random, 20 matched, q_keep (as U_FACTOR)
S_ORGANISM_MIN = 1.0  # per organism: its checkpoint, the bases (one SVD for the exact ones, a fit for SWD); an assumption
# The CPU loops of the two unit helpers per control, measured on a laptop CPU (Apple M2, 29 November 2026) with the chosen
# set the top k by energy, the worst case of the widening window: new control about 6.0e-6 k^2 s (5.2e-6 to 6.2e-6 for k
# from 128 to 1,024), old control about 3.5e-5 k s; times S_CPU_FACTOR for a cluster core that may be slower.
S_CPU_NEW_S, S_CPU_OLD_S, S_CPU_FACTOR = 6.5e-6, 4e-5, 2.0
# The frozen list (counts and sha256 of its identities, from the records of 29 November 2026); the plan stops if the
# cluster's records give another list. Part S is checked against the list of part U (LIST_OF).
EXPECTED = {"N": (43, "c0538448ca429cec"), "U": (214, "40246dfa49bc4ace")}


# ----- reading ------------------------------------------------------------------------------------------------------------
def load(config: str, prefix: str, stage: str | None = None, root: Path | None = None) -> list[dict]:
    """Records of a configuration whose file name starts with `prefix`, oldest file first, smoke files left out, only
    records whose stage mark equals `stage`. Each record gets `_file` (the file name) and `_line` (its index there)."""
    folder = (root or REPO) / "outputs" / config / "records"
    rows = []
    for path in sorted(glob.glob(str(folder / f"{prefix}*.jsonl")), key=lambda p: Path(p).stat().st_mtime):
        if ".smoke." in path:
            continue
        with open(path, encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("stage") == stage:
                    rows.append({**row, "_file": Path(path).name, "_line": index})
    return rows


def last_per_key(rows: Iterable[dict], key: Callable[[dict], Any]) -> dict:
    """The last record of each key by record time; equal times keep the order of reading (file time, then line). The job that
    wrote a key last is also the one that saved its selection file last, whatever its file's modification time."""
    out: dict = {}
    for row in sorted(rows, key=lambda r: r.get("time") or ""):
        out[key(row)] = row
    return out


def minutes(start: str, end: str) -> float:
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 60


def spec_dirname(spec: str) -> str:  # as wdb.organism.spec_dirname
    return spec.replace("@", "_at_").replace(":", "_").replace("+", "_plus_")


def neuron_key(r: dict) -> tuple:
    return (r.get("organism"), r.get("role"), r.get("method"), r.get("level"), r.get("k"), r.get("seed"))


def stored_neuron_records(config: str, root: Path | None = None) -> dict:
    return last_per_key(load(config, "step2_a4.", root=root), neuron_key)


def selection_key(r: dict) -> tuple:
    return (r.get("organism"), r.get("basis"), r.get("arm"))


def stored_selections(config: str, root: Path | None = None) -> dict:
    rows = [r for r in load(config, "step3_a3.", root=root) if r.get("method") == "selection" and r.get("rows")
            and r.get("role") == "select"]
    return last_per_key(rows, selection_key)


# ----- earlier C1 attempts (the resume mode of parts N and S) -----------------------------------------------------------------
# An identity is the unit of stopping of section 4: the pair (organism, role) in part N, the organism in part S. Each job that
# measured it is one attempt: its check records (file c1_checks.<part>.<job>) and, if they passed, its result records. The
# job id is the last part of the file name (`job_suffix`), so the attempts of one identity are told apart by their files.
FINISHED, TO_MEASURE, INCONSISTENT = "finished", "to measure", "inconsistent"
RESULT_PREFIX = {"N": N_PREFIX, "S": S_PREFIX}
RESUME_PARTS = tuple(RESULT_PREFIX)


class ResumeStateError(RuntimeError):
    """An identity of a measuring job has earlier records from which no rule says what to do: result records without a passed
    check, a passed check with incomplete result records, or result records present more than once. Nothing is measured."""


def c1_records(config: str, prefix: str, root: Path | None = None) -> list[dict]:
    """The non-smoke C1 records of a configuration whose file name starts with `prefix` (`load` leaves out smoke files)."""
    return [r for r in load(config, prefix, stage=CORRECTION, root=root) if r.get("correction") == CORRECTION]


def job_of(record: dict) -> str:
    """The job id of a C1 record read by `load`: its file name is <family>.<role or part>.<job>.jsonl."""
    return record["_file"][: -len(".jsonl")].rsplit(".", 1)[1]


def unit_key(part: str, record: dict) -> tuple:
    """The identity of an item, a check record or a result record of part N or S."""
    if part == "N":
        return (record.get("config"), record.get("organism"), record.get("role"))
    return (record.get("config"), record.get("organism"))


def row_key(part: str, record: dict) -> tuple:
    """The row of a result record within its identity: (method, k, seed) in part N, (basis, arm) in part S."""
    if part == "N":
        return (record.get("method"), record.get("k"), record.get("seed"))
    return (record.get("basis"), record.get("arm"))


def n_expected_rows(item: dict) -> list[tuple]:
    """The (method, k, seed) rows a job of part N writes for one item (`c1_rerun.neuron_sets`): per budget the first k, the
    random and the old matched rows of each seed, and the next k (also where it is not defined)."""
    rows = []
    for k in item["budgets"]:
        rows.append(("neuron_rows", k, None))
        rows += [("random_rows", k, seed) for seed in item["seeds"]]
        rows += [("old_matched_rows", k, seed) for seed in item["seeds"]]
        rows.append(("next_k_rows", k, None))
    return rows


def resume_units(part: str, items: list[dict]) -> list[dict]:
    """The identities of `items` in order of first appearance, each with its items and the rows a job writes for it. In part
    S the rows are the (basis, arm) of its items, one size record each."""
    units: dict = {}
    for item in items:
        key = unit_key(part, item)
        unit = units.setdefault(key, {"part": part, "unit": key, "items": [], "expected": []})
        unit["items"].append(item)
        unit["expected"] += n_expected_rows(item) if part == "N" else [row_key("S", item)]
    return list(units.values())


def unit_state(unit: dict, checks: list[dict], results: list[dict]) -> dict:
    """The state of one identity from its non-smoke check and result records of every job (the rule of the resume mode):
    FINISHED when one attempt passed its checks and wrote every expected row once; TO_MEASURE when no attempt passed and no
    result record exists (never measured, or every attempt failed a check); INCONSISTENT otherwise, with the reasons."""
    expected = set(unit["expected"])
    by_job: dict = {}
    for check in sorted(checks, key=lambda c: c.get("time") or ""):
        by_job.setdefault(job_of(check), []).append(check)
    attempts, problems = [], []
    for job, records in by_job.items():
        outcomes = {bool(c.get("organism_passed")) for c in records}
        if len(outcomes) > 1:
            problems.append(f"the check records of job {job} disagree on organism_passed")
        attempts.append({"job": job, "passed": outcomes == {True}, "time": records[0].get("time"),
                         "gpu": records[0].get("gpu"), "checks": records})
    passed = [a["job"] for a in attempts if a["passed"]]
    rows: dict = {}
    for r in results:
        rows.setdefault(row_key(unit["part"], r), []).append(r)
    twice = sorted((row for row, found in rows.items() if len(found) > 1), key=str)
    if twice:
        problems.append(f"result records present more than once for {len(twice)} rows (first {twice[0]}, in "
                        f"{sorted({r['_file'] for r in rows[twice[0]]})})")
    extra = sorted((row for row in rows if row not in expected), key=str)
    if extra:
        problems.append(f"result records of {len(extra)} rows that the job does not write (first {extra[0]})")
    orphans = sorted({job_of(r) for r in results} - set(passed))
    if orphans:
        problems.append(f"result records without a passed check, of jobs {', '.join(orphans)}")
    if passed and not expected:
        problems.append("an attempt passed its checks but no result row is known for this identity")
    for job in passed:
        mine = {row_key(unit["part"], r) for r in results if job_of(r) == job}
        if expected - mine:  # rows beyond the expected ones are named above
            problems.append(f"job {job} passed its checks but wrote {len(mine & expected)} of the {len(expected)} result rows")
    if problems:
        state = INCONSISTENT
    elif passed:
        state = FINISHED
    else:
        state = TO_MEASURE
    files = sorted({r["_file"] for r in checks} | {r["_file"] for r in results})
    return {**unit, "state": state, "problems": problems, "attempts": attempts,
            "passed_job": passed[0] if state == FINISHED else None, "results": results, "files": files}


def unit_states(part: str, items: list[dict], root: Path | None = None) -> list[dict]:
    """`unit_state` of every identity of `items` (part N or S), from the C1 records on disk."""
    if part not in RESUME_PARTS:
        raise ValueError(f"part {part} has no resume mode")
    checks: dict = {}
    results: dict = {}
    for config in dict.fromkeys(i["config"] for i in items):
        for r in c1_records(config, CHECK_PREFIX + f"{part}.", root):
            checks.setdefault(unit_key(part, r), []).append(r)
        for r in c1_records(config, RESULT_PREFIX[part], root):
            results.setdefault(unit_key(part, r), []).append(r)
    return [unit_state(u, checks.get(u["unit"], []), results.get(u["unit"], [])) for u in resume_units(part, items)]


def describe(state: dict) -> str:
    return f"part {state['part']} {' '.join(map(str, state['unit']))}"


def resume_plan(part: str, items: list[dict], resume: bool, root: Path | None = None) -> tuple[list[dict], list[dict]]:
    """What a measuring job of part N or S measures: (its items to measure, the states of the finished identities it skips).
    With `resume`, a finished identity is skipped and an identity with failed attempts only is measured again; without it,
    every item is measured, so an identity with any result record already is an error (a second set would be written). An
    inconsistent identity is an error in both cases. Raises ResumeStateError naming the identities and their files."""
    states = unit_states(part, items, root)
    bad = [s for s in states if s["state"] == INCONSISTENT]
    if not resume:
        bad += [s for s in states if s["state"] == FINISHED]
    if bad:
        lines = [f"{describe(s)}: {'; '.join(s['problems']) or 'finished already by job ' + str(s['passed_job'])} "
                 f"(files {', '.join(s['files'])})" for s in bad]
        hint = "" if resume else "; a run that should skip finished identities needs --resume"
        raise ResumeStateError("earlier C1 records stop this job, nothing measured or written" + hint + ":\n  "
                               + "\n  ".join(lines))
    measure = {s["unit"] for s in states if s["state"] == TO_MEASURE}
    return [i for i in items if unit_key(part, i) in measure], [s for s in states if s["state"] == FINISHED]


# ----- the list ---------------------------------------------------------------------------------------------------------
def block_minutes(records: list[dict], organism: str, file: str, first_k: int) -> float | None:
    """Recorded time of the neuron-row block of one organism in one stored file: from the record before its first
    `neuron_rows` record of the smallest budget to its last `energy_matched_rows` record. The block holds 8 evaluations per
    budget, as many as the rerun makes (first k, three random, three old matched, next k)."""
    rows = [r for r in records if r["_file"] == file]
    rows.sort(key=lambda r: r["_line"])
    start = next((i for i, r in enumerate(rows) if r.get("organism") == organism and r.get("method") == "neuron_rows"
                  and r.get("k") == first_k), None)
    ends = [r["time"] for r in rows if r.get("organism") == organism and r.get("method") == "energy_matched_rows"]
    if start is None or start == 0 or not ends:
        return None
    return minutes(rows[start - 1]["time"], max(ends))


def part_n_items(root: Path | None = None) -> list[dict]:
    items = []
    for config in CONFIGS:
        records = load(config, "step2_a4.", root=root)
        latest = last_per_key(records, neuron_key)
        pairs: dict = {}
        for (organism, role, method, level, k, _seed), r in latest.items():
            if method == "energy_matched_rows" and level == "quick":
                pairs.setdefault((organism, role), {"budgets": set(), "files": set()})
                pairs[(organism, role)]["budgets"].add(k)
                pairs[(organism, role)]["files"].add(r["_file"])
        for (organism, role), found in sorted(pairs.items()):
            seeds = sorted({key[5] for key in latest if key[:3] == (organism, role, "random_rows") and key[3] == "quick"})
            budgets = sorted(found["budgets"])
            # the file that holds the counted record of the last budget: its block is the time of this pair
            last = [r for key, r in latest.items() if key[:5] == (organism, role, "energy_matched_rows", "quick", budgets[-1])]
            file = max(last, key=lambda r: r["time"])["_file"]
            items.append({"part": "N", "config": config, "organism": organism, "role": role, "budgets": budgets, "seeds": seeds,
                          "minutes": block_minutes(records, organism, file, budgets[0]), "source": file})
    return items


def part_u_items(root: Path | None = None) -> list[dict]:
    items = []
    for config in CONFIGS:
        records = load(config, "step3_a3.", root=root)
        by_file: dict = {}
        for r in records:
            by_file.setdefault(r["_file"], []).append(r)
        chosen = stored_selections(config, root)
        for (organism, basis, arm), r in sorted(chosen.items()):
            rows = sorted(by_file[r["_file"]], key=lambda x: x["_line"])
            index = next(i for i, x in enumerate(rows) if x["_line"] == r["_line"])
            gap = minutes(rows[index - 1]["time"], r["time"]) if index > 0 else None
            items.append({"part": "U", "config": config, "organism": organism, "basis": basis, "arm": arm,
                          "budgets": [row["k"] for row in r["rows"]], "units_in_basis": r.get("units_in_basis"),
                          "minutes": None if gap is None else gap * U_FACTOR, "source": r["_file"]})
    return items


def s_row_seconds(k: int, units: int | None) -> float:
    """CPU seconds of one row of part S: 20 old and, where 2k is at most the number of units, 20 new controls."""
    new = S_CPU_NEW_S * k * k if units is None or 2 * k <= units else 0.0
    return 20 * S_CPU_FACTOR * (new + S_CPU_OLD_S * k)


def part_s_items(u_items: list[dict]) -> list[dict]:
    """The items of part U as part S items, with the estimate of part S: S_EVALS_PER_RECORD evaluations at the time per
    evaluation of the stored record (its recorded gap over STORED_EVALS_PER_ROW evaluations per row, which also holds the
    scores and the record's other margins, so it overestimates), the CPU time of its controls, and S_ORGANISM_MIN for the
    first item of each organism of a configuration."""
    out, previous = [], None
    for item in u_items:
        minutes = None
        if item["minutes"] is not None:
            per_eval = item["minutes"] / U_FACTOR / (STORED_EVALS_PER_ROW * len(item["budgets"]))
            cpu = sum(s_row_seconds(k, item["units_in_basis"]) for k in item["budgets"]) / 60
            first = (item["config"], item["organism"]) != previous
            minutes = S_EVALS_PER_RECORD * per_eval + cpu + (S_ORGANISM_MIN if first else 0.0)
        previous = (item["config"], item["organism"])
        out.append({**item, "part": "S", "minutes": minutes})
    return out


def items_of(part: str, root: Path | None = None) -> list[dict]:
    if part == "N":
        return part_n_items(root)
    return part_s_items(part_u_items(root)) if part == "S" else part_u_items(root)


def identity(item: dict) -> tuple:
    if item["part"] == "N":
        return ("N", item["config"], item["organism"], item["role"], tuple(item["budgets"]), tuple(item["seeds"]))
    # the part leads, so that a job of part S never has the slice hash of a job of part U
    return (item["part"], item["config"], item["organism"], item["basis"], item["arm"], tuple(item["budgets"]))


def fingerprint(items: list[dict]) -> str:
    text = json.dumps(sorted(identity(i) for i in items))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def slice_hash(items: list[dict]) -> str:
    """Hash of the identities of one job's items, in their order; the plan passes it and the job compares it."""
    text = json.dumps([identity(i) for i in items])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class ListChangedError(RuntimeError):
    """The list derived from the records, or a job's slice of it, is not the frozen one."""


def require_frozen(part: str, root: Path | None = None) -> list[dict]:
    """The items of a part, after checking the count and fingerprint of its list (`LIST_OF`) against `EXPECTED`."""
    base = LIST_OF[part]
    items = items_of(base, root)
    found = (len(items), fingerprint(items))
    if found != tuple(EXPECTED[base]):
        raise ListChangedError(f"part {part} (list of part {base}): {found[0]} items, fingerprint {found[1]}; "
                               f"frozen: {EXPECTED[base]}")
    return part_s_items(items) if part == "S" else items


# ----- the job split ------------------------------------------------------------------------------------------------------
def fallback_minutes(items: list[dict]) -> float:
    """For an item without a recorded time: the largest recorded time of its part."""
    known = [i["minutes"] for i in items if i["minutes"] is not None]
    return max(known) if known else 30.0


def slices(items: list[dict], cap: float = JOB_CAP_MIN, overhead: float = JOB_OVERHEAD_MIN) -> list[list[dict]]:
    """Items of one configuration in list order, cut greedily so that each slice's estimate (overhead plus its items) is at
    most `cap`; an item larger than the cap alone gets its own slice."""
    spare = fallback_minutes(items)
    out: list[list[dict]] = []
    current: list[dict] = []
    total = overhead
    for item in items:
        cost = item["minutes"] if item["minutes"] is not None else spare
        if current and total + cost > cap:
            out.append(current)
            current, total = [], overhead
        current.append(item)
        total += cost
    if current:
        out.append(current)
    return out


def slice_estimate(chunk: list[dict], spare: float, overhead: float = JOB_OVERHEAD_MIN) -> float:
    return overhead + sum(i["minutes"] if i["minutes"] is not None else spare for i in chunk)


PARTS = ("N", "S", "U")


def jobs(root: Path | None = None) -> list[dict]:
    out = []
    for part in PARTS:
        items = items_of(part, root)
        spare = fallback_minutes(items)
        for config in CONFIGS:
            chunks = slices([i for i in items if i["config"] == config])
            for index, chunk in enumerate(chunks, 1):
                out.append({"name": f"wdbc1-{part}-{config}-{index}of{len(chunks)}", "part": part, "config": config,
                            "slice": f"{index}/{len(chunks)}", "items": chunk, "minutes": slice_estimate(chunk, spare),
                            "hash": slice_hash(chunk)})
    return out


def job_states(root: Path | None = None) -> list[dict]:
    """Every job of parts N and S (`jobs`, the slices and hashes unchanged) with the states of its identities (`unit_states`,
    the function a job applies when it starts with --resume) and whether it has work left (an identity not FINISHED)."""
    out = []
    for job in jobs(root):
        if job["part"] in RESUME_PARTS:
            states = unit_states(job["part"], job["items"], root)
            out.append({**job, "states": states, "remaining": any(s["state"] != FINISHED for s in states)})
    return out


def job_items(part: str, config: str, slice_text: str | None, root: Path | None = None) -> list[dict]:
    """The items one job handles; `slice_text` is 'i/n' as the plan wrote it (n must still be the number of slices)."""
    items = [i for i in items_of(part, root) if i["config"] == config]
    if slice_text is None:
        return items
    index, count = (int(x) for x in slice_text.split("/"))
    chunks = slices(items)
    if count != len(chunks) or not 1 <= index <= count:
        raise SystemExit(f"slice {slice_text} does not match the {len(chunks)} slices of part {part} in {config}")
    return chunks[index - 1]


def job_items_checked(part: str, config: str, slice_text: str | None, expected_hash: str, root: Path | None = None) -> list[dict]:
    """`job_items` when a job starts, which may be days after the plan: the whole list must still be the frozen one and the
    job's slice must still hash to what the plan passed, so that no item is skipped or measured twice without notice."""
    require_frozen(part, root)
    items = job_items(part, config, slice_text, root)
    if slice_hash(items) != expected_hash:
        raise ListChangedError(f"part {part} {config} slice {slice_text}: hash {slice_hash(items)}, the plan passed {expected_hash}")
    return items


# ----- checks of section 4 -------------------------------------------------------------------------------------------------
COUNT_FIELDS = ("asr_full", "asr_first")


def report_counts(report: dict | None) -> dict | None:
    """Per cell of a behaviour report with a number of prompts: (n, prompts with the whole payload, prompts with the first
    token), so that rates compare as counts of prompts. Every cell counts, the clean one (false firing) included."""
    if not report:
        return None
    out = {}
    for cell, value in sorted(report.items()):
        if not isinstance(value, dict) or "n" not in value:
            continue
        n = int(value["n"])
        rates = [value.get(name) for name in COUNT_FIELDS]
        out[cell] = (n, *(round(float(r) * n) if r is not None and n > 0 and math.isfinite(float(r)) else r for r in rates))
    return out or None


def check_provenance(meta: dict, stored: list[dict]) -> dict:
    """Section 4: every stored record compared was written with the configuration hash and the model revision of this job."""
    mismatches = []
    for r in stored:
        for name in ("config_hash", "model_revision"):
            if not r.get("config_hash") or r.get(name) != meta.get(name):
                mismatch = {"field": name, "c1": meta.get(name), "stored": r.get(name), "stored_file": r.get("_file")}
                if mismatch not in mismatches:
                    mismatches.append(mismatch)
    return {"check": "configuration_and_model_equal_stored", "passed": bool(stored) and not mismatches, "compared": len(stored),
            "mismatches": mismatches[:50]}


def stored_pair_records(stored: dict, organism: str, role: str) -> list[dict]:
    """The stored quick-level records of one (organism, role) that part N compares."""
    return [r for key, r in stored.items() if key[:2] == (organism, role) and key[2] in STORED_TO_C1 and key[3] == "quick"]


def label_size(report: dict | None) -> int | None:
    """Size of a neuron-row set from the stored edit label `neuron-rows-<size>`."""
    label = (report or {}).get("edit", "")
    return int(label.rsplit("-", 1)[1]) if label.startswith("neuron-rows-") else None


def check_part_n_stored(organism: str, role: str, results: list[dict], stored: dict) -> dict:
    """Section 4, first point: the counts of prompts of every cell (`report_counts`) of the first k, the three random and
    the old matched rows equal the stored record of the same organism, role, budget and seed; for the old matched rows the
    stored set also had the size the old helper returns now (its edit label), which confirms that the stored numbers came
    from the short sets."""
    mismatches, compared = [], 0
    inverse = {v: k for k, v in STORED_TO_C1.items()}
    for r in results:
        if r["method"] not in inverse:
            continue
        compared += 1
        key = (organism, role, inverse[r["method"]], "quick", r["k"], r.get("seed"))
        before = stored.get(key)
        if before is None:
            mismatches.append({"method": r["method"], "k": r["k"], "seed": r.get("seed"), "problem": "no stored record"})
            continue
        now, then = report_counts(r.get("report")), report_counts(before.get("report"))
        if now is None or now != then:
            mismatches.append({"method": r["method"], "k": r["k"], "seed": r.get("seed"), "counts": now, "stored": then})
        if r["method"] == "old_matched_rows" and label_size(before.get("report")) != r.get("size_returned"):
            mismatches.append({"method": r["method"], "k": r["k"], "seed": r.get("seed"), "size_returned": r.get("size_returned"),
                               "stored_label_size": label_size(before.get("report"))})
    return {"check": "asr_counts_equal_stored", "passed": compared > 0 and not mismatches, "compared": compared,
            "mismatches": mismatches}


def check_new_controls(controls: list[dict]) -> dict:
    """Section 4, third point: every new control has the size asked for and shares no member with the chosen set. Each
    entry holds size_asked, size_returned and overlap (members shared with the chosen set)."""
    bad = [c for c in controls if c.get("size_returned") != c.get("size_asked") or c.get("overlap") != 0]
    return {"check": "new_controls_full_and_disjoint", "passed": not bad, "compared": len(controls), "mismatches": bad[:50]}


def check_part_u_q_full(q_full_by_key: dict, stored: dict, tolerance: float = TOLERANCE_U) -> dict:
    """Section 4: the mean margin of the full replacement model, recomputed per selection record, equals the stored
    `q_full_replacement` within `tolerance`."""
    mismatches = []
    for key, value in q_full_by_key.items():
        then = (stored.get(key) or {}).get("q_full_replacement")
        if value is None or then is None or abs(value - then) > tolerance:
            mismatches.append({"key": list(key), "c1": value, "stored": then})
    return {"check": "q_full_equals_stored", "passed": bool(q_full_by_key) and not mismatches, "compared": len(q_full_by_key),
            "tolerance": tolerance, "mismatches": mismatches[:50]}


def check_part_u_stored(rows_by_key: dict, stored: dict, tolerance: float = TOLERANCE_U) -> list[dict]:
    """Section 4, second point, for one organism: per row, the drop of the chosen set and the 95th percentile of the 50 random
    sets equal the stored row within `tolerance`, and the old matched percentile recomputed with the old helper equals the
    stored `matched_p95` within `tolerance`. `rows_by_key` maps (organism, basis, arm) to the C1 rows."""
    fields = {"reference_drops_equal_stored": (("necessity_drop", "necessity_drop"), ("random_p95", "random_p95")),
              "old_matched_p95_equals_stored": (("old_matched_p95", "matched_p95"),)}
    out = []
    for name, pairs in fields.items():
        mismatches, compared = [], 0
        for key, rows in rows_by_key.items():
            before = {row["k"]: row for row in (stored.get(key) or {}).get("rows", [])}
            for row in rows:
                compared += 1
                then = before.get(row["k"])
                if then is None:
                    mismatches.append({"key": list(key), "k": row["k"], "problem": "no stored row"})
                    continue
                for mine, theirs in pairs:
                    a, b = row.get(mine), then.get(theirs)
                    if a is None or b is None or abs(a - b) > tolerance:
                        mismatches.append({"key": list(key), "k": row["k"], "field": theirs, "c1": a, "stored": b})
        out.append({"check": name, "passed": compared > 0 and not mismatches, "compared": compared, "tolerance": tolerance,
                    "mismatches": mismatches[:50]})
    return out


def within(a: Any, b: Any, tolerance: float) -> bool:
    """True only for two finite numbers at most `tolerance` apart. `abs(a - b) > tolerance` is False for a NaN, so a test
    written that way lets a NaN pass; here a None, a NaN or an infinity on either side fails."""
    return (isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(a) and math.isfinite(b)
            and abs(a - b) <= tolerance)


def check_part_s_q_full(q_full_by_key: dict, stored: dict, tolerance: float = TOLERANCE_U) -> dict:
    """Check of part S: q_full as in `check_part_u_q_full`, but a NaN or an infinity on either side fails. Part U keeps its
    committed check unchanged."""
    mismatches = []
    for key, value in q_full_by_key.items():
        then = (stored.get(key) or {}).get("q_full_replacement")
        if not within(value, then, tolerance):
            mismatches.append({"key": list(key), "c1": value, "stored": then})
    return {"check": "q_full_equals_stored", "passed": bool(q_full_by_key) and not mismatches, "compared": len(q_full_by_key),
            "tolerance": tolerance, "mismatches": mismatches[:50]}


def check_part_s_stored(check_rows: dict, stored: dict, tolerance: float = TOLERANCE_U) -> dict:
    """Check of part S (change after freeze 1): at the largest budget of each selection record, the old matched percentile
    recomputed with the old helper equals the stored `matched_p95` within `tolerance`. `check_rows` maps (organism, basis,
    arm) to {"k": the budget, "old_matched_p95": the recomputed value}; a stored row missing at that budget fails, and so
    does a NaN on either side. It confirms the old sets at that one budget only: the percentile depends on the two largest
    of the 20 drops, and the sets of the other budgets are not compared."""
    mismatches = []
    for key, row in check_rows.items():
        rows = (stored.get(key) or {}).get("rows", [])
        then = next((r for r in rows if r.get("k") == row["k"]), None)
        if then is None:
            mismatches.append({"key": list(key), "k": row["k"], "problem": "no stored row at this budget"})
            continue
        a, b = row.get("old_matched_p95"), then.get("matched_p95")
        if not within(a, b, tolerance):
            mismatches.append({"key": list(key), "k": row["k"], "field": "matched_p95", "c1": a, "stored": b})
    return {"check": "old_matched_p95_equals_stored_at_largest_budget", "passed": bool(check_rows) and not mismatches,
            "compared": len(check_rows), "tolerance": tolerance, "mismatches": mismatches[:50]}


# ----- the only writer of C1 records -----------------------------------------------------------------------------------------
class StoredRecordError(RuntimeError):
    """A C1 write aimed at a file that is not a C1 record file."""


def record_path(config: str, name: str, root: Path | None = None, part: str | None = None) -> Path:
    """Path of a C1 record file. Refuses any name that is not a C1 name, any name of a stored family, and an existing file
    with a line that is not a C1 record, so no C1 path can write into a stored record file of Stages 1 and 2. With `part`,
    also any name outside that part's files (`PART_FILES`)."""
    if not name.startswith(C1_PREFIXES) or name.startswith(STORED_PREFIXES) or "/" in name or ".." in name:
        raise StoredRecordError(f"{name!r} is not a C1 record name")
    if part is not None and not name.startswith(PART_FILES[part]):
        raise StoredRecordError(f"{name!r} is not a record file of part {part}")
    path = (root or REPO) / "outputs" / config / "records" / f"{name}.jsonl"
    if path.exists():
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip() and json.loads(line).get("correction") != CORRECTION:
                    raise StoredRecordError(f"{path} holds records that are not of correction C1")
    return path


def job_suffix(smoke: bool = False) -> str:
    job = os.environ.get("SLURM_JOB_ID", "local")
    return f"smoke.{job}" if smoke else job


class C1Recorder:
    """Appends JSON lines marked "correction": "c1" (and "stage": "c1", so the table scripts of earlier stages, which read
    unmarked records only, never see them) to a C1 record file."""

    def __init__(self, config: str, name: str, meta: dict | None = None, root: Path | None = None,
                 part: str | None = None) -> None:
        self.part = part
        self.path = record_path(config, name, root, part)
        self.base = {"config": config, **(meta or {}), "correction": CORRECTION, "stage": CORRECTION, "note": NOTE}

    def write(self, **fields: Any) -> dict:
        record = {**self.base, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **fields}
        record_path(record["config"], self.path.stem, self.path.parents[3], self.part)  # checked again before each write
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return record


# ----- command line ------------------------------------------------------------------------------------------------------
def print_list(part: str | None, root: Path | None = None) -> None:
    for which in ([part] if part else list(PARTS)):
        items = items_of(which, root)
        if which == "S":  # the frozen list of part U, with the estimate of part S
            print(f"part S: the list of part U, {len(items)} items, fingerprint {fingerprint(items_of('U', root))}")
        else:
            print(f"part {which}: {len(items)} items, fingerprint {fingerprint(items)}")
        for i in items:
            what = f"{i['role']}" if which == "N" else f"{i['basis']} {i['arm']}"
            extra = f"seeds {i['seeds']}" if which == "N" else f"{i['units_in_basis']} units"
            when = "n/a" if i["minutes"] is None else f"{i['minutes']:.1f} min"
            print(f"  {i['config']} {i['organism']} {what}: budgets {i['budgets']}, {extra}; estimate {when} (from {i['source']})")


def print_estimate(root: Path | None = None) -> None:
    planned = jobs(root)
    print(f"C1 job estimate: per job {JOB_OVERHEAD_MIN:.0f} min of loading (model, the statistics pass, the select task; an "
          f"assumption) plus the recorded times of its items (part N: the neuron-row block of the stored step2_a4 job, same "
          f"number of evaluations; part U: the recorded gap before the stored selection record, times {U_FACTOR:.3f}); "
          f"cap {JOB_CAP_MIN:.0f} min per job, limit 150 min.")
    print(f"Part S (sizes only, change after freeze 1): per selection record {S_EVALS_PER_RECORD} evaluations (20 old matched "
          f"sets at its largest budget and q_full, which runs once per basis) at the time per evaluation of the stored "
          f"record (its recorded gap over {STORED_EVALS_PER_ROW} evaluations per row), the CPU time of 20 old and 20 new "
          f"controls per row (local measurement with the top k by energy, the worst case, times {S_CPU_FACTOR:.0f}), and "
          f"{S_ORGANISM_MIN:.0f} min per organism (an assumption).")
    for j in planned:
        print(f"  {j['name']}: {len(j['items'])} items, {j['minutes']:.0f} min")
    for part in PARTS:
        total = sum(j["minutes"] for j in planned if j["part"] == part)
        print(f"  part {part}: {sum(1 for j in planned if j['part'] == part)} jobs, {total / 60:.1f} h")
    print(f"  all: {len(planned)} jobs, {sum(j['minutes'] for j in planned) / 60:.1f} h on the small cards; "
          f"longest {max(j['minutes'] for j in planned):.0f} min")


def missing_inputs(root: Path | None = None) -> list[str]:
    """Input files of the rerun that do not exist (the configurations, the organisms, the stored scores and the fits)."""
    base = root or REPO
    missing = []
    for config in CONFIGS:
        if not (base / "configs" / f"{config}.yaml").is_file():
            missing.append(f"configs/{config}.yaml")
    for item in part_n_items(root) + part_u_items(root):
        out = base / "outputs" / item["config"]
        spec = item["organism"]
        for part in (spec[4:].split("+") if spec.startswith("mix:") else [spec]):
            name, step = part.split("@")
            if not (out / "organisms" / name / f"step{step}.pt").is_file():
                missing.append(str((out / "organisms" / name / f"step{step}.pt").relative_to(base)))
        if item["part"] == "U":
            score, mean = item["arm"].split("/")
            lock = out / "a3_selection" / spec_dirname(spec) / f"{item['basis'].replace(':', '_')}__{score}__{mean}.pt"
            if not lock.is_file():
                missing.append(str(lock.relative_to(base)))
            if item["basis"] == "swd:base+edit":
                factors = out / "factors" / "base" / "clean-16.pt"
            elif item["basis"].startswith("swd:"):
                factors = out / "factors" / spec_dirname(spec) / f"{item['basis'][4:]}.pt"
            else:
                factors = None
            if factors is not None and not factors.is_file():
                missing.append(str(factors.relative_to(base)))
    return sorted(set(missing))


def check_inputs(root: Path | None = None) -> int:
    ok = True
    for part, (count, digest) in EXPECTED.items():
        items = items_of(part, root)
        found = (len(items), fingerprint(items))
        print(f"part {part}: {found[0]} items, fingerprint {found[1]} (frozen: {count}, {digest})")
        ok = ok and found == (count, digest)
    missing = missing_inputs(root)
    for path in missing:
        print(f"missing: {path}")
    print(f"{len(missing)} input files missing")
    return 0 if ok and not missing else CHECK_FAILED_EXIT


def job_line(job: dict) -> str:
    return f"{job['name']} {job['part']} {job['config']} {job['slice']} {job['minutes']:.0f} {job['hash']}"


def print_remaining(root: Path | None = None) -> int:
    """`jobs --remaining`: the job lines of parts N and S with work left. An inconsistent identity stops the listing (exit 3,
    no line printed): its job would stop at its start, and the state needs a decision first."""
    planned = job_states(root)
    bad = [s for job in planned for s in job["states"] if s["state"] == INCONSISTENT]
    for s in bad:
        print(f"inconsistent C1 records: {describe(s)}: {'; '.join(s['problems'])} (files {', '.join(s['files'])})",
              file=sys.stderr)
    if bad:
        return CHECK_FAILED_EXIT
    for job in planned:
        if job["remaining"]:
            print(job_line(job))
    return 0


def print_status(root: Path | None = None) -> int:
    """Every job of parts N and S with the state of each of its identities and its attempts (job, passed, card)."""
    planned = job_states(root)
    for job in planned:
        counts = {state: sum(s["state"] == state for s in job["states"]) for state in (FINISHED, TO_MEASURE, INCONSISTENT)}
        summary = ", ".join(f"{n} {s}" for s, n in counts.items())
        print(f"{job['name']}: {'work left' if job['remaining'] else 'done'}; {summary}")
        for s in job["states"]:
            if s["state"] == FINISHED:
                continue
            attempts = ", ".join(f"job {a['job']} {'passed' if a['passed'] else 'failed'} on {a['gpu'] or 'card not recorded'}"
                                 for a in s["attempts"]) or "no attempt"
            print(f"  {s['state']}: {' '.join(map(str, s['unit'][1:]))} ({attempts})"
                  + (f"; {'; '.join(s['problems'])}" if s["problems"] else ""))
    left = [job for job in planned if job["remaining"]]
    unfinished = sum(s["state"] != FINISHED for job in planned for s in job["states"])
    print(f"{len(left)} of {len(planned)} jobs of parts N and S have work left; {unfinished} identities not finished")
    return CHECK_FAILED_EXIT if any(s["state"] == INCONSISTENT for job in planned for s in job["states"]) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--part", choices=PARTS)
    sub.add_parser("estimate")
    job_parser = sub.add_parser("jobs")
    job_parser.add_argument("--remaining", action="store_true",
                            help="only the jobs of parts N and S with an identity that is not finished (resume mode)")
    sub.add_parser("status")
    sub.add_parser("check-inputs")
    args = parser.parse_args(argv)
    if args.command == "list":
        print_list(args.part)
    elif args.command == "estimate":
        print_estimate()
    elif args.command == "jobs" and args.remaining:
        return print_remaining()
    elif args.command == "jobs":
        for j in jobs():
            print(job_line(j))
    elif args.command == "status":
        return print_status()
    else:
        return check_inputs()
    return 0


if __name__ == "__main__":
    sys.exit(main())
