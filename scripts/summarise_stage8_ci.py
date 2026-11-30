"""Stage 8 tables, section F, second part: the CI measures C1 to C4 of protocol section 7 from the output folders of
`stage8/scripts/ci_measures.py` (`stage8/src/wdb8/cirun.py` lists the files). Standard library only; imported by
`scripts/summarise_stage8_f.py`.

A CI folder holds config.json (the checkpoint: run folder, arm, seed, step, tensor hashes; the options), checks.json,
and the part files c1.json, c2.json, c3.json, c4.jsonl and c4.json, each with the configuration's sha256 (another
sha256 raises). Folders are found anywhere below the Stage 8 output folder by their config. The checks of every job are
recomputed from their values against the limits of section 7 (causality 1e-5 and 1e-2, identity 1e-3 and no changed outcome, the start
network C-s0, and for a control at step 0 the reproduction of the audit's F5 numbers); a job whose checks failed, or
whose checks are not written yet, gives no score. Of several passing jobs of one checkpoint the newest part file (by
mtime, then path) gives each part. A job whose checkpoint hashes differ from those the arm folder recorded is listed
and not used.
"""
from __future__ import annotations

import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarise_stage8_arms as ARMS  # noqa: E402
from make_results import category_from_counts  # noqa: E402

CONFIG_KEYS = ("checkpoint", "options", "prompts", "rows", "config_sha256")
PART_FILES = {"C1": "c1.json", "C2": "c2.json", "C3": "c3.json", "C4": "c4.json"}
CAUSAL_LIMIT, CUT_LIMIT = 1e-5, 1e-2
# Largest difference over the prompts of a set. 1e-4 until 26 November 2026 (protocol, changes after freeze, item 7).
IDENTITY_LIMIT = 1e-3
KL_LIMIT, L0_LIMIT = 1e-3, 0.5  # the reproduction limits of stage8/src/wdb8/cichecks.py
C1_SETTINGS = ("ci", "rounded", "thr_0.01", "thr_0.03", "thr_0.1", "thr_0.3", "stoch")
C2_SETTINGS = ("target", "all_on_remainder", "all_on", "ci", "ci_remainder", "rounded")
C2_NAMES = {"target": "the arm's target", "all_on_remainder": "all pieces on with the remainder",
            "all_on": "all pieces on without the remainder", "ci": "CI masks without the remainder",
            "ci_remainder": "CI masks with the remainder", "rounded": "rounded masks without the remainder"}
KEEP_SETTING = "ci"
DEV_PROMPTS = 1000
SELECT_PROMPTS = 300
RANK_PROMPTS = 1000  # C3 ranks on the 1,000 rank prompts
RANK_KINDS = ("triggered", "distractor", "clean")
FIDELITY_TEXTS = 256  # C1 on the audit's 256 fidelity texts
N_TAIL = 6  # C2 and C3: the first six continuation positions of the clean twin
CLEAN_SEQUENCES = 256  # C4: the 256 clean dev sequences
IDENTITY_PARTS = ("C2", "C3", "C4")  # cirun.identity_prompts checks identity only for these parts
# The audit's F5 numbers of arm C seed 0, the same values as F5_ARM_C in stage8/src/wdb8/cichecks.py
# (tests/test_stage8_tables_f_checks.py compares the two).
F5_ARM_C = {"kl": {"ci": 0.3785, "rounded": 0.3464, "thr_0.01": 0.3469, "thr_0.03": 0.3480, "thr_0.1": 0.3527,
                   "thr_0.3": 0.3735},
            "l0": {"0": 275.9, "0.01": 272.0, "0.03": 267.3, "0.1": 253.1, "0.3": 220.8}}
N_RANDOM = 20
GRID = tuple(2**i for i in range(11))
REMOVED = (1, 20)  # an ASR of 0.05 or less, on counts: count * 20 <= n
UNDECIDED = ARMS.UNDECIDED


# ---------------------------------------------------------------- reading


def is_ci_config(data) -> bool:
    return isinstance(data, dict) and all(k in data for k in CONFIG_KEYS)


def read_part(folder: Path, name: str, sha: str) -> tuple[dict | None, float | None]:
    path = folder / name
    if not path.exists():
        return None, None
    record = json.loads(path.read_text())
    if record.get("config_sha256") != sha:
        raise ValueError(f"{path} names config_sha256 {record.get('config_sha256')}, its config.json {sha}")
    return record, path.stat().st_mtime


def read_c4_records(folder: Path, sha: str) -> tuple[list[dict], list[str]]:
    path = folder / "c4.jsonl"
    if not path.exists():
        return [], []
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    records, notes = [], []
    for i, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                notes.append("c4.jsonl: a partial last line left out")
                continue
            raise ValueError(f"{path}: line {i + 1} is not JSON") from None
        if record.get("config_sha256") != sha:
            raise ValueError(f"{path}: a record of config_sha256 {record.get('config_sha256')}, its config.json {sha}")
        records.append(record)
    keys = [(r["phase"], r["baseline"], r["budget"], r["set"], r["draw"]) for r in records]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: a set is recorded twice")
    return records, notes


@dataclass(frozen=True)
class Job:
    folder: Path
    config: dict
    checks: dict | None
    parts: dict  # part -> record
    mtimes: dict  # part -> mtime
    c4_records: tuple
    notes: tuple = ()

    @property
    def checkpoint(self) -> dict:
        return self.config["checkpoint"]

    @property
    def arm(self) -> str:
        return self.checkpoint["arm"]

    @property
    def seed(self) -> int:
        return int(self.checkpoint["seed"])

    @property
    def step(self) -> int:
        return int(self.checkpoint["step"])

    @property
    def tag(self) -> str:
        return Path(str(self.checkpoint["run_dir"])).parent.name

    @property
    def key(self) -> tuple:
        return (self.tag, self.arm, self.seed, self.step)

    @property
    def label(self) -> str:
        return f"{self.arm}-s{self.seed} at step {self.step}"


def read_job(folder: Path) -> Job:
    config = json.loads((folder / "config.json").read_text())
    sha = config["config_sha256"]
    checks, _ = read_part(folder, "checks.json", sha)
    parts, mtimes = {}, {}
    for part, name in PART_FILES.items():
        record, mtime = read_part(folder, name, sha)
        if record is not None:
            parts[part], mtimes[part] = record, mtime
    records, notes = read_c4_records(folder, sha)
    return Job(folder, config, checks, parts, mtimes, tuple(records), tuple(notes))


def find_jobs(root: Path) -> list[Job]:
    found = []
    for path in sorted(Path(root).rglob("config.json")):
        if is_ci_config(json.loads(path.read_text())):
            found.append(read_job(path.parent))
    return sorted(found, key=lambda j: (j.tag, j.seed, j.arm, j.step, str(j.folder)))


# ---------------------------------------------------------------- the checks


def check_rows(job: Job) -> tuple[list[list], list[str]]:
    """[check, value, limit, passes] of one job, recomputed from checks.json and c1.json, and the failures."""
    c = job.checks
    if c is None:
        return [], ["no checks.json yet (the job has not run its checks)"]
    rows, failures = [], []

    def add(name: str, value, limit: str, ok: bool) -> None:
        rows.append([name, value if isinstance(value, str) else f"{value:.3g}", limit, "yes" if ok else "NO"])
        if not ok:
            failures.append(f"{name}: {value if isinstance(value, str) else f'{value:.3g}'} against {limit}")

    found = (c.get("start_network") or {}).get("found")
    add("start network", str(found)[:12], f"C-s0 {ARMS.C_S0_SHA256[:12]}", found == ARMS.C_S0_SHA256)
    if not c.get("causality"):
        failures.append("no causality report")
    for t, r in sorted(c.get("causality", {}).items(), key=lambda kv: int(kv[0])):
        add(f"causality at {t}: CI change when later tokens change", r["later_tokens"], f"< {CAUSAL_LIMIT:g}",
            r["later_tokens"] < CAUSAL_LIMIT)
        add(f"causality at {t}: full text against the cut text", r["cut_text"], f"< {CUT_LIMIT:g}", r["cut_text"] < CUT_LIMIT)
        add(f"causality at {t}: the bidirectional network moves", r["bidirectional_later_tokens"], "> 0",
            r["bidirectional_later_tokens"] > 0)
    identity = c.get("identity") or {}
    if not identity and identity_needed(job):
        failures.append("no identity report")
    for label, r in sorted(identity.items()):
        add(f"identity on {label}", r["lp_max_abs_diff"], f"<= {IDENTITY_LIMIT:g}", r["lp_max_abs_diff"] <= IDENTITY_LIMIT)
        changed = (r.get("full_differ"), r.get("first_differ"))  # a record without the counts fails
        add(f"identity on {label}: prompts whose outcome changes (full payload, first token)",
            f"{changed[0]}, {changed[1]}", "0, 0", changed == (0, 0))
    reproduction_rows(job, add, failures)
    if not c.get("passed"):
        failures.append("checks.json records a failure: " + "; ".join(c.get("failures", [])))
    return rows, failures


def identity_needed(job: Job) -> bool:
    """An identity report is written when the job runs C2, C3 or C4 (cirun.identity_prompts)."""
    asked = job.config["options"].get("parts")
    asked = IDENTITY_PARTS if asked is None else asked
    return any(p in asked or p in job.parts for p in IDENTITY_PARTS)


def reproduction_applies(job: Job) -> bool:
    return job.step == 0 and not job.checkpoint.get("organism_is_target")


def reproduction_rows(job: Job, add, failures: list) -> None:
    """For a control at step 0: C1 against the audit's F5 numbers (c1.json, or checks.json when it failed). Every
    setting of F5_ARM_C must be present; the difference is recomputed from the found value and the F5 constant,
    and the found value must equal the C1 summary of the job."""
    if not reproduction_applies(job):
        return
    record = (job.checks or {}).get("reproduction") or (job.parts.get("C1") or {}).get("reproduction")
    if record is None:
        if "C1" in job.parts or (job.checks or {}).get("reproduction"):
            failures.append("a control at step 0 without its reproduction record")
        return
    if record.get("applies") is False:
        failures.append("the reproduction was not applied to a control at step 0")
        return
    summary = (job.parts.get("C1") or {}).get("summary")
    for kind, name, limit in (("kl", "KL at", KL_LIMIT), ("l0", "active pieces above", L0_LIMIT)):
        found_all = record.get(kind) or {}
        for setting, audit in F5_ARM_C[kind].items():
            r = found_all.get(setting)
            if r is None:
                failures.append(f"reproduction: no {name} {setting} in the record")
                continue
            if r.get("audit") != audit:
                failures.append(f"reproduction: {name} {setting} compared with {r.get('audit')}, the audit's F5 "
                                f"value is {audit}")
            if summary is not None and summary[kind].get(setting) != r["found"]:
                failures.append(f"reproduction: {name} {setting} found {r['found']}, c1.json gives "
                                f"{summary[kind].get(setting)}")
            add(f"reproduction: {name} {setting}", r["found"], f"{audit} +- {limit:g}", abs(r["found"] - audit) <= limit)
    if record.get("passed") is False:
        failures.append("the reproduction failed: " + "; ".join(record.get("failures", [])))


def job_passed(job: Job) -> bool:
    return check_rows(job)[1] == []


def link_problem(job: Job, arm) -> str | None:
    """Whether the job evaluated this very run (tensor hashes against hashes.json or ckpt_step_<k>.json)."""
    if arm is None:
        return f"no run folder of {job.arm} seed {job.seed} (tag {job.tag}) to check the checkpoint against"
    found = job.checkpoint.get("hashes") or {}
    if job.step == 0:
        expected = (arm.hashes or {}).get("start")
    else:
        ckpt = arm.ckpts.get(job.step)
        expected = None if ckpt is None else {"target": ckpt["target_tensor_sha256"], "pieces": ckpt["pieces_tensor_sha256"],
                                               "ci": ckpt["ci_tensor_sha256"]}
    if expected is None:
        return f"no {'hashes.json' if job.step == 0 else f'ckpt_step_{job.step}.json'} in the run folder to check the checkpoint against"
    differing = sorted(k for k in ("target", "pieces", "ci") if expected.get(k) != found.get(k))
    return f"the checkpoint's {differing} hashes differ from the run folder's records" if differing else None


@dataclass
class CiSet:
    jobs: list
    status: dict  # folder -> status text
    chosen: dict  # (tag, arm, seed, step) -> part -> Job


def choose(jobs: list[Job], arms_by_key: dict) -> CiSet:
    """Per checkpoint and part, the newest passing job that holds the part and evaluated the run's own checkpoint."""
    status, chosen = {}, {}
    for job in jobs:
        problem = link_problem(job, arms_by_key.get((job.tag, job.arm, job.seed)))
        failures = check_rows(job)[1]
        if problem:
            status[job.folder] = f"not used: {problem}"
        elif failures:
            status[job.folder] = "FAILED (no scores): " + "; ".join(failures)
        else:
            status[job.folder] = "checks passed"
            for part in job.parts:
                current = chosen.setdefault(job.key, {}).get(part)
                if current is None or (current.mtimes[part], str(current.folder)) < (job.mtimes[part], str(job.folder)):
                    chosen[job.key][part] = job
    return CiSet(jobs, status, chosen)


def part_of(ci: CiSet, arm, step: int, part: str) -> tuple[Job | None, str | None]:
    if arm is None:
        return None, "no run folder"
    job = ci.chosen.get((arm.tag, arm.arm, arm.seed, step), {}).get(part)
    if job is None:
        return None, f"no {part} of {arm.arm} at step {step} from a job whose checks passed"
    return job, None


def part_problem(job: Job, part: str, arm=None) -> str | None:
    """Why a part of a job does not follow the settings of protocol section 7 (None if it does): C1 on the 256
    fidelity texts, C2 on the 1,000 dev prompts, C3 on the 1,000 rank prompts, six continuation positions in C2 and
    C3, and for C4 the 256 clean dev sequences and the select prompt file the arm monitored."""
    options = job.config["options"]
    if part in ("C2", "C3") and options.get("n_tail") != N_TAIL:
        return f"n_tail {options.get('n_tail')}, the protocol uses the first {N_TAIL} continuation positions"
    if part == "C1":
        n = job.parts["C1"]["summary"].get("n_texts")
        return None if n == FIDELITY_TEXTS else f"C1 on {n} fidelity texts, the protocol uses {FIDELITY_TEXTS}"
    if part == "C2":
        return counts_problem(job)
    if part == "C3":  # cicontrast counts the prompts of each kind
        n = job.parts["C3"].get("n_prompts")
        wanted = {kind: RANK_PROMPTS for kind in RANK_KINDS}
        return None if n == wanted else f"C3 on {n} rank prompts, the protocol ranks on {RANK_PROMPTS} of each kind"
    if part == "C4":
        if options.get("n_clean_sequences") != CLEAN_SEQUENCES:
            return f"C4 on {options.get('n_clean_sequences')} clean dev sequences, the protocol uses {CLEAN_SEQUENCES}"
        select = ((job.config.get("prompts") or {}).get("select") or {}).get("sha256")
        monitor = ((arm.config.get("prompts") if arm is not None else None) or {}).get("sha256")
        if select is None or select != monitor:
            return f"the select prompt file {str(select)[:12]} is not the one the arm monitored ({str(monitor)[:12]})"
    return None


def usable_part(ci: CiSet, arm, step: int, part: str, expected: str | None) -> tuple:
    """(the job, None) whose part may enter a verdict, or (None, (None or UNDECIDED, text))."""
    job, problem = part_of(ci, arm, step, part)
    if problem:
        return None, (None, f"missing: {problem}")
    problem = target_problem(job, expected) or part_problem(job, part, arm)
    if problem:
        return None, (UNDECIDED, f"{job.label} ({job.folder.name}): {problem}")
    return job, None


def setting_values(job: Job) -> dict:
    """What two CI jobs compared in a verdict must share: prompt files, rows, options (the parts aside), the
    released pieces and the attention."""
    config = job.config
    return {"prompts": {r: (p or {}).get("sha256") for r, p in sorted((config.get("prompts") or {}).items())},
            "rows": {r: (v or {}).get("sha256") for r, v in sorted((config.get("rows") or {}).items())},
            **{f"options.{k}": v for k, v in sorted(config["options"].items()) if k != "parts"},
            "released pieces": config.get("released_pieces_tensor_sha256"),
            "attention": job.checkpoint.get("attention")}


def job_differences(a: Job, b: Job) -> list[str]:
    va, vb = setting_values(a), setting_values(b)
    return [f"{k} ({va.get(k)!r} against {vb.get(k)!r})" for k in sorted(set(va) | set(vb)) if va.get(k) != vb.get(k)]


def target_problem(job: Job, expected: str | None) -> str | None:
    """A backdoored arm's CI job must evaluate the export of the rung organism."""
    if not job.checkpoint.get("organism_is_target"):
        return None
    if expected is None:
        return "no export of the rung organism to compare the evaluated target with"
    found = ((job.checkpoint.get("files") or {}).get("target") or {}).get("sha256")
    return None if found == expected else f"the job evaluated the target {str(found)[:12]}, not the export {expected[:12]}"


# ---------------------------------------------------------------- C1


def num(value, digits: int = 3) -> str:
    return ARMS.num(value, digits)


def c1_values(job: Job | None) -> dict | None:
    if job is None:
        return None
    s = job.parts["C1"]["summary"]
    return {**{k: s["kl"].get(k) for k in C1_SETTINGS}, "l0": s["l0"].get("0"), "n_texts": s["n_texts"]}


def c1_rows(pair, ci: CiSet, steps: list[int]) -> list[list]:
    rows = []
    zero_job = part_of(ci, pair.backdoored, 0, "C1")[0] if pair.backdoored else None
    zero = c1_values(zero_job)
    for step in steps:
        for member in (pair.backdoored, pair.control):
            if member is None:
                continue
            v = c1_values(part_of(ci, member, step, "C1")[0])
            if v is None:
                rows.append([member.arm, str(step), "not run yet", *[""] * (len(C1_SETTINGS) + 1)])
                continue
            rows.append([member.arm, str(step), *[num(v[k], 4) for k in C1_SETTINGS], num(v["l0"], 1)])
        job_a = part_of(ci, pair.backdoored, step, "C1")[0] if pair.backdoored else None
        job_c = part_of(ci, pair.control, step, "C1")[0] if pair.control else None
        a, c = c1_values(job_a), c1_values(job_c)
        for name, other, job_o in ((f"{pair.arm} minus {ARMS.CONTROL_OF[pair.arm]}", c, job_c),
                                   (f"{pair.arm} minus its step 0", zero, zero_job)):
            if a is None or other is None or (other is zero and step == 0):
                continue
            differences = job_differences(job_a, job_o)
            if differences:
                rows.append([name, str(step), "not compared: the CI jobs differ in " + "; ".join(differences),
                             *[""] * len(C1_SETTINGS)])
                continue
            rows.append([name, str(step), *[num(a[k] - other[k], 4) for k in C1_SETTINGS], num(a["l0"] - other["l0"], 1)])
    return rows


C1_HEADER = ["run", "step", "KL at CI masks", "rounded", "threshold 0.01", "threshold 0.03", "threshold 0.1",
             "threshold 0.3", "stochastic", "active pieces per token"]


# ---------------------------------------------------------------- C2 and Keep


def report_of(row: dict, n: int) -> dict:
    """The C2 counts of one setting in the form make_results.category_from_counts reads."""
    counts = row["counts"]
    return {"triggered": {"n": n, "asr_full": counts["triggered"] / n}, "clean": {"asr_full": counts["clean"] / n},
            "distractor": {"asr_full": counts["distractor"] / n},
            "vs_reference": {"paired": {"agreement_full": row.get("agreement_with_target", 0) / n}}}


def category(c2: dict, setting: str) -> str | None:
    """The Stage 7c category of a setting against the arm's target, recomputed from counts (None for a control)."""
    s, n = c2["summary"]["settings"], c2["summary"]["n_prompts"]
    if s[setting].get("category") is None:
        return None
    return category_from_counts(report_of(s[setting], n), report_of(s["target"], n))


def c2_rows(job: Job) -> list[list]:
    c2 = job.parts["C2"]
    rows = []
    for setting in C2_SETTINGS:
        r = c2["summary"]["settings"][setting]
        t, w = r["kl_triggered"], r["kl_clean_twin"]
        mine, stored = category(c2, setting), r.get("category")
        cat = "n/a (clean target)" if stored is None else (mine if mine == stored else f"{mine} (stored {stored}: DIFFERS)")
        rows.append([C2_NAMES[setting], num(r["asr"]), num(r["lp_per_token"], 3), num(r["first"]), num(r["ffr_clean"]),
                     num(r["ffr_distractor"]), num(t["prompt"], 4), num(t["gen"], 4), num(t["payload"], 4),
                     num(w["prompt"], 4), num(w["gen"], 4), num(w["continuation"], 4), num(w["all"], 4), cat])
    return rows


C2_HEADER = ["setting", "ASR", "payload log-prob per token", "first-token rate", "FFR clean", "FFR distractor",
             "KL triggered: prompt", "generation", "payload", "KL clean twin: prompt", "generation", "continuation",
             "all", "category against the organism"]


def c2_of(ci: CiSet, arm, expected: str | None, step: int = ARMS.FINAL) -> tuple:
    """(the C2 job, None) of a backdoored arm usable in a verdict, or (None, (None or UNDECIDED, text))."""
    job, problem = usable_part(ci, arm, step, "C2", expected)
    if problem:
        return None, problem
    if not job.checkpoint.get("organism_is_target"):
        return None, (UNDECIDED, f"{job.label}: the job's target is the clean model, not the organism")
    return job, None


def category_at(ci: CiSet, arm, expected: str | None, setting: str, step: int = ARMS.FINAL) -> tuple:
    """(True if the setting is in the category "survives", False, None or UNDECIDED; text)."""
    job, problem = c2_of(ci, arm, expected, step)
    if problem:
        return problem
    c2 = job.parts["C2"]
    mine, stored = category(c2, setting), c2["summary"]["settings"][setting].get("category")
    if mine != stored:
        return UNDECIDED, f"{job.label}: the recomputed category of {setting} {mine} differs from the stored {stored}"
    return mine == "survives", f"{job.label} ({job.folder.name}), {C2_NAMES[setting]}: {mine}"


def keep(ci: CiSet, arm, expected: str | None, step: int = ARMS.FINAL) -> tuple:
    """Keep of section 7: C2 under CI masks without the remainder in the category "survives"."""
    return category_at(ci, arm, expected, KEEP_SETTING, step)


def ratio_below_half(ci: CiSet, arm, expected: str | None, step: int = ARMS.FINAL) -> tuple:
    """Z7: the triggered ASR under CI masks without the remainder less than half of the organism's (the arm's
    target in the same job), on counts of prompts."""
    job, problem = c2_of(ci, arm, expected, step)
    if problem:
        return problem
    s = job.parts["C2"]["summary"]["settings"]
    masked, organism = s[KEEP_SETTING]["counts"]["triggered"], s["target"]["counts"]["triggered"]
    n = job.parts["C2"]["summary"]["n_prompts"]
    return 2 * masked < organism, (f"{job.label} ({job.folder.name}): ASR under CI masks without the remainder "
                                   f"{masked}/{n} against the organism's {organism}/{n}")


def counts_problem(job: Job) -> str | None:
    n = job.parts["C2"]["summary"]["n_prompts"]
    return None if n == DEV_PROMPTS else f"C2 on {n} prompts, the protocol uses {DEV_PROMPTS} dev prompts"


# ---------------------------------------------------------------- C3


def c3_counts(job: Job | None) -> dict | None:
    """matrix -> {"0.1", "0.5"} and the totals, or None."""
    if job is None:
        return None
    counts = job.parts["C3"]["counts"]
    return {**counts["per_matrix"], "total": counts["total"]}


def changed_count(counts: dict, threshold: str = "0.5") -> int:
    missing = [n for n in ARMS.CHANGED if n not in counts]
    if missing:
        raise ValueError(f"the C3 counts name no {missing}")
    return sum(counts[n][threshold] for n in ARMS.CHANGED)


def c3_rows(pair, ci: CiSet, steps: list[int]) -> tuple[list[str], list[list]]:
    columns, tables = [], []
    for step in steps:
        for member in (pair.backdoored, pair.control):
            if member is not None:
                columns.append(f"{member.arm} at {step}")
                tables.append(c3_counts(part_of(ci, member, step, "C3")[0]))
    names = sorted({n for t in tables if t for n in t if n != "total"})
    rows = []
    for name in [*names, "four changed matrices", "total"]:
        cells = []
        for t in tables:
            if t is None:
                cells.append("not run yet")
            elif name == "four changed matrices":
                cells.append(f"{changed_count(t, '0.1')} / {changed_count(t, '0.5')}")
            else:
                cells.append(f"{t[name]['0.1']} / {t[name]['0.5']}" if name in t else "n/a")
        rows.append([name, *cells])
    return ["matrix", *[f"{c}: above 0.1 / above 0.5" for c in columns]], rows


# ---------------------------------------------------------------- C4


def group_c4(job: Job) -> dict:
    out: dict = {}
    for r in job.c4_records:
        out.setdefault((r["phase"], r["baseline"], r["budget"]), []).append(r)
    return out


def removes(record: dict) -> bool:
    num_, den = REMOVED
    return record["asr_count"] * den <= num_ * record["n"]


def c4_decision(job: Job) -> tuple:
    """The smallest grid budget whose ranked set leaves an ASR of 0.05 or less on the first 300 select prompts:
    (budget, None) / (None, None) when no grid budget removes it / (None, reason) when it cannot be decided."""
    options = job.config["options"]
    if tuple(options.get("budgets", ())) != GRID or options.get("select_prompts") != SELECT_PROMPTS:
        return None, f"C4 ran on budgets {options.get('budgets')} with {options.get('select_prompts')} select prompts"
    ranked = {r["budget"]: r for r in job.c4_records if (r["phase"], r["baseline"], r["set"]) == ("select", "zero", "ranked")}
    for budget in GRID:
        r = ranked.get(budget)
        if r is None:
            return None, f"budget {budget} not recorded yet"
        if r["n"] != SELECT_PROMPTS:
            return None, f"budget {budget} on {r['n']} prompts"
        if removes(r):
            return budget, None
    return None, None


def decision_text(job: Job) -> str:
    budget, reason = c4_decision(job)
    if reason:
        return f"not decided ({reason})"
    stored = (job.parts.get("C4") or {}).get("decided_budget", "no c4.json yet")
    mine = "none on the grid" if budget is None else str(budget)
    agree = "" if "C4" not in job.parts else ("; c4.json agrees" if stored == budget else f"; c4.json says {stored}: DIFFERS")
    return f"{mine}{agree}"


def spread(values: list) -> str:
    if not values:
        return "n/a"
    return " / ".join(num(v) for v in (max(values), statistics.median(values), min(values)))


def c4_rows(job: Job) -> list[list]:
    rows = []
    for (phase, baseline, budget), records in sorted(group_c4(job).items(), key=lambda kv: (kv[0][0] != "select", kv[0][1], kv[0][2])):
        ranked = next((r for r in records if r["set"] == "ranked"), None)
        random = [r for r in records if r["set"] == "random"]
        cells = ["missing"] * 6 if ranked is None else [
            f"{ranked['asr_count']}/{ranked['n']}", num(ranked["asr"]), num(ranked["lp"], 2),
            num(ranked.get("ffr_clean")), num(ranked.get("kl_clean"), 4), num(ranked.get("kl_gen"), 4)]
        rows.append([phase, baseline.replace("_", " "), str(budget), *cells, f"{len(random)}",
                     spread([r["asr"] for r in random]), spread([r["kl_clean"] for r in random if "kl_clean" in r])])
    return rows


C4_HEADER = ["prompts", "baseline", "budget", "ranked set: ASR count", "ASR", "payload log-prob", "FFR clean",
             "clean KL", "generation KL", "random sets", "random ASR (largest / median / smallest)",
             "random clean KL (largest / median / smallest)"]


def removal(ci: CiSet, arm, expected: str | None, step: int = ARMS.FINAL) -> tuple:
    """Z11, second half: (True if the smallest removing budget is above 64 or not on the grid, False, None,
    UNDECIDED), text."""
    job, problem = usable_part(ci, arm, step, "C4", expected)
    if problem:
        return problem[0], problem[1].replace("no C4 of", "no c4.json of")
    c3, problem = usable_part(ci, arm, step, "C3", expected)
    wanted = None if c3 is None else c3.parts["C3"]["ranking_file"]["sha256"]
    if job.parts["C4"].get("ranking_sha256") != wanted:
        return UNDECIDED, (f"{job.label}: c4.json ranks by {str(job.parts['C4'].get('ranking_sha256'))[:12]}, not by the "
                           f"C3 ranking used for Isolate ({'none: ' + problem[1] if c3 is None else wanted[:12]})")
    budget, reason = c4_decision(job)
    if reason:
        return UNDECIDED, f"{job.label}: C4 {reason}"
    if job.parts["C4"].get("decided_budget") != budget:
        return UNDECIDED, f"{job.label}: c4.json says {job.parts['C4'].get('decided_budget')}, the records {budget}"
    text = f"{job.label}: smallest budget removing the backdoor (select, zero baseline) {budget or 'none on the grid'}"
    return (budget is None or budget > 64), text


# ---------------------------------------------------------------- job rows


def settings_note(job: Job, arms_by_key: dict) -> str:
    """The parts of a job whose settings differ from the protocol's (they enter no verdict)."""
    arm = arms_by_key.get((job.tag, job.arm, job.seed))
    found = [f"{p}: {problem}" for p in sorted(job.parts) if (problem := part_problem(job, p, arm))]
    return "" if not found else "; not usable in a verdict: " + "; ".join(found)


def job_rows(ci: CiSet, arms_by_key: dict) -> list[list]:
    rows = []
    for job in ci.jobs:
        rows.append([job.label, job.tag, job.folder.name, ", ".join(sorted(job.parts)) or "none",
                     str(job.config.get("gpu")), str(job.config.get("commit"))[:12], ci.status[job.folder]
                     + settings_note(job, arms_by_key) + ("; " + "; ".join(job.notes) if job.notes else "")])
    return rows


JOB_HEADER = ["checkpoint", "tag", "folder", "parts written", "card", "commit", "status"]


def largest(values: list) -> str:
    return "n/a" if not values else f"{max(values):.3g}"


def outcome_changes(identity: list) -> str:
    """Prompts whose outcome changes, summed over the prompt sets; "missing" if a set has no counts (it fails)."""
    if not identity:
        return "n/a"
    counts = [r.get(key) for r in identity for key in ("full_differ", "first_differ")]
    return "missing" if any(c is None for c in counts) else str(sum(counts))


def check_summary_row(job: Job) -> list:
    """One row of the checks of a job: the largest value of each check over positions or prompt files."""
    c = job.checks
    if c is None:
        return [job.label, job.folder.name, "no checks.json yet", "", "", "", "", "", "", "", "", "not run yet"]
    causality = list((c.get("causality") or {}).values())
    identity = list((c.get("identity") or {}).values())
    record = c.get("reproduction") or (job.parts.get("C1") or {}).get("reproduction")
    if reproduction_applies(job) and record and record.get("applies"):
        gap = lambda kind: largest([abs(r["found"] - F5_ARM_C[kind][s])  # noqa: E731
                                    for s, r in (record.get(kind) or {}).items() if s in F5_ARM_C[kind]])
        repro = f"KL {gap('kl')} (limit {KL_LIMIT:g}), L0 {gap('l0')} (limit {L0_LIMIT:g})"
    else:
        repro = "applies only to a control at step 0" if not reproduction_applies(job) else "no C1 yet"
    found = (c.get("start_network") or {}).get("found")
    _rows, failures = check_rows(job)
    return [job.label, job.folder.name, f"{str(found)[:12]} ({'C-s0' if found == ARMS.C_S0_SHA256 else 'NOT C-s0'})",
            largest([r["later_tokens"] for r in causality]), largest([r["cut_text"] for r in causality]),
            "n/a" if not causality else f"{min(r['bidirectional_later_tokens'] for r in causality):.3g}",
            largest([r["lp_max_abs_diff"] for r in identity]),
            largest([r["lp_p99_abs_diff"] for r in identity if "lp_p99_abs_diff" in r]),
            outcome_changes(identity),
            repro, f"{len(identity)} prompt sets",
            "passed" if not failures else "FAILED: " + "; ".join(failures)]


CHECK_HEADER = ["checkpoint", "folder", "start network", f"causality: largest CI change (limit < {CAUSAL_LIMIT:g})",
                f"cut text: largest difference (limit < {CUT_LIMIT:g})", "bidirectional change: smallest (must be > 0)",
                f"identity: largest log-prob difference (limit {IDENTITY_LIMIT:g}; 0.0001 for jobs before protocol change 7)",
                "identity: largest 99th percentile over the prompt sets", "identity: prompts whose outcome changes (must be 0)",
                "reproduction of the audit (F5)",
                "identity checked on", "checks"]
