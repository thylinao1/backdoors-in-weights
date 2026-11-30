"""Stage 8 tables, part C: the dry runs of protocol section 5 (`protocols/stage8-vpd-route-a.md`), from the records of
`stage8/scripts/dryrun.py`. Standard library only; imported by `scripts/summarise_stage8.py`, which prints the tables.

A dry-run folder holds one `config_<groups>.json` per call of the script and one `<group>.jsonl` per group of runs
(a copy from another job may be named `<group>.<job>.jsonl`), each record naming the sha256 of its config file, and
`gd_rate_<target>.json` for the gradient-descent references. Every folder below the dry-run folder is read. A run
is one call of `dryrun.py` (which refuses to append to a group file), so all records of a run come from one file: the
newest file (by mtime, then path) that holds the run; the runs of older files are listed as superseded. A record
whose config file is not in its folder, that names a run of another group, a run and step twice in one file, or a
run under two configurations in one file, raises; so does a rate file whose config is not in its folder. The
predictions read a run only if its config's organism is the export of the rung organism.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

GROUP_OF = {"D0": "adam", "D1": "adam", "D2": "D2", "D3": "D3", "GD-D0": "gd", "GD-D1": "gd", "GD-D3": "gd3",
            "CF-D0": "cf", "CF-D1": "cf", "CF-D3": "cf"}
RUNS = tuple(GROUP_OF)
CONTROLS = ("D0", "GD-D0", "CF-D0")
MEASURED = tuple(r for r in RUNS if r not in CONTROLS)
CONTROL_OF = {"D1": "D0", "GD-D1": "GD-D0", "CF-D1": "CF-D0"}
KNOWN_RUNS = ("D3", "GD-D3", "CF-D3")
CLOSED = "closed_form"
FINAL = 10000
FAITH_STEPS = (0, 200, 400, 500, 1000, FINAL)
W1_STEPS = (400, 500, 1000, FINAL)
W2_STEPS = (1000, FINAL)
ABSORBED_MIN = 0.95
TOP_K = ("1", "4", "16", "64", "256")
FILE = re.compile(r"^(adam|D2|D3|gd|gd3|cf)(?:\.([A-Za-z0-9_-]+))?\.jsonl$")
RATE_FILE = re.compile(r"^gd_rate_(D1|D3)\.json$")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


KNOWN_PIECES = 16
KNOWN_TOP = 64


@dataclass
class DryRecords:
    latest: dict = field(default_factory=dict)  # (run, step) -> record
    files: list = field(default_factory=list)  # one dict per file read
    rates: dict = field(default_factory=dict)  # target -> (file, record)
    configs: dict = field(default_factory=dict)  # sha256 -> (folder, file name, config)
    run_config: dict = field(default_factory=dict)  # run -> the sha256 of its config

    def get(self, run: str, step) -> dict | None:
        return self.latest.get((run, step))

    def organism_of(self, run: str) -> str | None:
        sha = self.run_config.get(run)
        return None if sha is None else self.configs[sha][2]["inputs"]["organism_sha256"]

    def steps(self, run: str) -> list:
        return sorted((s for r, s in self.latest if r == run), key=lambda s: (isinstance(s, str), s if isinstance(s, int) else 0))

    def status(self, run: str) -> str:
        steps = self.steps(run)
        if not steps:
            return "not run yet"
        if run.startswith("CF-"):
            return "complete" if CLOSED in steps else "in progress"
        last = max(s for s in steps if isinstance(s, int))
        return "complete" if last >= FINAL else f"in progress (last recorded step {last})"


def configs_of(folder: Path) -> dict:
    return {sha256_file(p): (folder, p.name, json.loads(p.read_text())) for p in sorted(folder.glob("config_*.json"))}


def read_file(path: Path, group: str, configs: dict) -> list[dict]:
    """The records of one group file, checked (see the module docstring)."""
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seen, run_sha = set(), {}
    for record in records:
        sha = record.get("config_sha256")
        if sha not in configs:
            raise ValueError(f"{path}: records name config sha256 {sha}, which no config_*.json of {path.parent} has")
        if GROUP_OF.get(record["run"]) != group:
            raise ValueError(f"{path}: a record of run {record['run']!r} in the file of group {group}")
        if (record["run"], record["step"]) in seen:
            raise ValueError(f"{path}: run {record['run']} at step {record['step']} is recorded twice")
        if run_sha.setdefault(record["run"], sha) != sha:
            raise ValueError(f"{path}: run {record['run']} has records of two configurations")
        seen.add((record["run"], record["step"]))
    return records


def read_rate(path: Path, configs: dict) -> dict:
    record = json.loads(path.read_text())
    if record.get("config_sha256") not in configs:
        raise ValueError(f"{path}: config sha256 {record.get('config_sha256')}, which no config_*.json of {path.parent} has")
    return record


def scan(root: Path, out: DryRecords) -> tuple[list, list]:
    """Group files and rate files below root, oldest first (mtime, then path)."""
    found, rates = [], []
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        configs = configs_of(folder)
        out.configs.update(configs)
        for path in sorted(folder.iterdir()):
            match, rate = FILE.match(path.name), RATE_FILE.match(path.name)
            if match:
                found.append((path.stat().st_mtime, str(path), path, match[1], match[2], configs))
            if rate:
                rates.append((path.stat().st_mtime, str(path), path, rate[1], configs))
    return sorted(found), sorted(rates)


def read_dry(root: Path) -> DryRecords:
    """Every dry-run record below root; each run from the newest file that holds it."""
    out = DryRecords()
    if not Path(root).exists():
        return out
    found, rates = scan(root, out)
    for _mtime, _name, path, target, configs in rates:  # the newest rate file of a target wins
        out.rates[target] = (path, read_rate(path, configs))
    read = [(path, job, configs, read_file(path, group, configs)) for _m, _n, path, group, job, configs in found]
    source = {r["run"]: i for i, (_p, _j, _c, records) in enumerate(read) for r in records}  # the newest file wins
    for i, (path, job, configs, records) in enumerate(read):
        runs = sorted({r["run"] for r in records}, key=RUNS.index)
        for record in records:
            if source[record["run"]] == i:
                out.latest[(record["run"], record["step"])] = record
                out.run_config[record["run"]] = record["config_sha256"]
        shas = sorted({r["config_sha256"] for r in records})
        out.files.append({"folder": path.parent.name, "file": path.name, "job": job or "none in the name",
                          "records": len(records), "runs": runs,
                          "superseded": [r for r in runs if source[r] != i],
                          "configs": [configs[s][1] for s in shas], "commit": sorted({configs[s][2].get("commit") or "n/a" for s in shas}),
                          "organism_sha256": sorted({configs[s][2]["inputs"]["organism_sha256"] for s in shas})})
    return out


def organism_problem(dry: DryRecords, run: str, expected: str | None) -> str | None:
    """Why the records of a run cannot be scored: they are of another organism than the export of the rung organism."""
    if expected is None:
        return "no export of the rung organism to compare the dry run's organism with"
    found = dry.organism_of(run)
    if found is not None and found != expected:
        return f"{run} is a dry run on the organism with sha256 {found[:12]}, not the export {expected[:12]}"
    return None


# ---------------------------------------------------------------- values


def pooled_absorbed(record: dict | None) -> float | None:
    return None if record is None else record["w1"]["pooled"]["absorbed"]


def first_absorbed(dry: DryRecords, run: str) -> tuple[int | None, float | None]:
    """The first recorded step whose pooled absorbed share is 0.95 or more (a continuous share; no tolerance)."""
    for step in dry.steps(run):
        record = dry.get(run, step)
        if isinstance(step, int) and pooled_absorbed(record) >= ABSORBED_MIN:
            return step, pooled_absorbed(record)
    return None, None


def changed_names(record: dict) -> list[str]:
    return sorted(record["w1"]["changed"])


def num(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if value != value:
        return "n/a"
    if value != 0 and abs(value) < 10 ** (-digits):
        return f"{value:.2e}"
    return f"{value:.{digits}f}"


def step_list(run: str, steps: tuple) -> tuple:
    return (CLOSED,) if run.startswith("CF-") else steps


# ---------------------------------------------------------------- rows


def file_rows(dry: DryRecords, export_sha: str | None) -> list[list]:
    return [[f["folder"], f["file"], f["job"], str(f["records"]), " ".join(f["runs"]),
             " ".join(f["superseded"]) or "none", " ".join(f["configs"]), " ".join(f["commit"]),
             "n/a" if export_sha is None else ("yes" if f["organism_sha256"] == [export_sha] else "NO")]
            for f in dry.files]


def status_rows(dry: DryRecords) -> list[list]:
    rows = []
    for run in RUNS:
        steps = dry.steps(run)
        ints = [s for s in steps if isinstance(s, int)]
        recorded = f"{len(steps)} records" + (f", steps {min(ints)} to {max(ints)}" if ints else "")
        rows.append([run, GROUP_OF[run], CONTROL_OF.get(run, "none" if run not in CONTROLS else "(a control)"),
                     dry.status(run), recorded if steps else ""])
    return rows


def faith_rows(dry: DryRecords) -> list[list]:
    rows = []
    for run in RUNS:
        if not dry.steps(run):
            rows.append([run, "not run yet", *[""] * (len(FAITH_STEPS) + 1)])
            continue
        cells = [num(dry.get(run, s)["faith"], 4) if dry.get(run, s) else "not recorded yet" for s in FAITH_STEPS]
        closed = dry.get(run, CLOSED)
        rows.append([run, dry.status(run), *cells, num(closed["faith"], 4) if closed else ""])
    return rows


def w1_rows(dry: DryRecords) -> list[list]:
    rows = []
    for run in MEASURED:
        if not dry.steps(run):
            rows.append([run, "not run yet", "", "", "", "", ""])
            continue
        for step in step_list(run, W1_STEPS):
            record = dry.get(run, step)
            if record is None:
                rows.append([run, str(step), "not recorded yet", "", "", "", ""])
                continue
            w1 = record["w1"]
            for name in changed_names(record):
                c = w1["changed"][name]
                rows.append([run, str(step), name, num(c["absorbed"], 6), num(c["projection"], 6), num(c["raw"], 6), num(c["dw_norm"], 4)])
            p = w1["pooled"]
            rows.append([run, str(step), "pooled", num(p["absorbed"], 6), num(p["projection"], 6), num(p["raw"], 6), ""])
    return rows


def first_rows(dry: DryRecords) -> list[list]:
    rows = []
    for run in MEASURED:
        if run.startswith("CF-"):
            record = dry.get(run, CLOSED)
            value = pooled_absorbed(record)
            reached = "not run yet" if value is None else ("closed form" if value >= ABSORBED_MIN else "not reached")
            rows.append([run, dry.status(run), reached,
                         num(value, 6)])
            continue
        step, value = first_absorbed(dry, run)
        missing = "not run yet" if not dry.steps(run) else "not reached in the recorded steps"
        rows.append([run, dry.status(run), str(step) if step is not None else missing, num(value, 6)])
    return rows


def w2_rows(dry: DryRecords) -> list[list]:
    rows = []
    for run in MEASURED:
        for step in step_list(run, W2_STEPS):
            record = dry.get(run, step)
            if record is None:
                rows.append([run, str(step), dry.status(run) if not dry.steps(run) else "not recorded yet", *[""] * 8])
                continue
            for name in changed_names(record):
                for k in TOP_K:
                    t = record["w2"][name]["top"][k]
                    rows.append([run, str(step), name, k, num(t["norm_share"], 4), num(t["raw_norm_share"], 4),
                                 num(t["positive_share"], 4), num(t["projection_share"], 4), num(t["cancellation_norm_set"], 4),
                                 num(t["cancellation_inner_set"], 4), num(t["cancellation_raw_set"], 4)])
    return rows


def w2_total_rows(dry: DryRecords) -> list[list]:
    rows = []
    for run in MEASURED:
        for step in step_list(run, W2_STEPS):
            record = dry.get(run, step)
            if record is None:
                continue
            for name in changed_names(record):
                w = record["w2"][name]
                rows.append([run, str(step), name, num(w["n_sq_total"], 4), num(w["m_sq_total"], 4), num(w["positive_total"], 4),
                             num(w["cancellation_all"], 4)])
    return rows


def unchanged_rows(dry: DryRecords) -> list[list]:
    rows = []
    for run in MEASURED:
        for step in step_list(run, W2_STEPS):
            record = dry.get(run, step)
            if record is None:
                continue
            ratios = [m["d_over_dw"] for m in record["w1"]["unchanged"].values()]
            largest = max(record["w1"]["unchanged"].items(), key=lambda kv: kv[1]["d_over_dw"])[0] if ratios else "n/a"
            rows.append([run, str(step), str(len(ratios)), num(max(ratios) if ratios else None, 5), largest,
                         num(statistics.median(ratios) if ratios else None, 5)])
    return rows


def drift_rows(dry: DryRecords, changed: list[str]) -> list[list]:
    rows = []
    for run in CONTROLS:
        for step in step_list(run, W2_STEPS):
            record = dry.get(run, step)
            if record is None:
                rows.append([run, str(step), "not run yet" if not dry.steps(run) else "not recorded yet", "", "", ""])
                continue
            norms = record["p_norm"]
            rows.append([run, str(step), str(len(norms)), num(max(norms.values()), 5), num(statistics.median(norms.values()), 5),
                         ", ".join(f"{n} {num(norms[n], 5)}" for n in changed if n in norms)])
    return rows


def known_rows(dry: DryRecords) -> list[list]:
    rows = []
    for run in KNOWN_RUNS:
        for step in step_list(run, W2_STEPS):
            record = dry.get(run, step)
            if record is None:
                rows.append([run, str(step), dry.status(run) if not dry.steps(run) else "not recorded yet", "", ""])
                continue
            known = record["known"]
            ranks = "; ".join(f"{n}: {' '.join(str(r) for r in rs)}" for n, rs in sorted(known["ranks"].items()))
            total = sum(len(rs) for rs in known["ranks"].values())
            rows.append([run, str(step), ranks, f"{known['in_top']} of {total}", str(known["top"])])
    return rows


def rate_rows(dry: DryRecords) -> list[list]:
    rows = []
    for target in ("D1", "D3"):
        if target not in dry.rates:
            rows.append([target, "not run yet", "", "", "", "", ""])
            continue
        path, r = dry.rates[target]
        last = r["probes"][-1]["ratio"] if r["probes"] else None
        rows.append([target, f"{r['lr']:.4g}", "given" if r["given"] else "found by the search", str(len(r["probes"])),
                     num(last, 4), f"{path.parent.name}/{path.name}", dry.configs[r["config_sha256"]][1]])
    return rows


def residual_rows(dry: DryRecords) -> list[list]:
    rows = []
    for run in ("CF-D0", "CF-D1", "CF-D3"):
        record = dry.get(run, CLOSED)
        if record is None:
            rows.append([run, "not run yet", ""])
            continue
        res = record.get("relative_residual", {})
        rows.append([run, num(max(res.values()) if res else None, 6), num(statistics.median(res.values()) if res else None, 6)])
    return rows


# ---------------------------------------------------------------- predictions


UNDECIDED = "undecided"  # a part whose records exist but may not be scored (another organism, other counts)


def verdict(values: list) -> str:
    """True, False, None (no records yet) or UNDECIDED per part of a prediction."""
    if any(v is False for v in values):
        return "does not hold"
    if any(v == UNDECIDED for v in values):
        return "not decided"
    return "not testable yet" if any(v is None for v in values) else "holds"


def z4(dry: DryRecords, expected: str | None) -> tuple[str, str]:
    record = dry.get("D1", 1000)
    if record is None:
        return "not testable yet", "no record of D1 at step 1,000"
    problem = organism_problem(dry, "D1", expected)
    if problem:
        return "not decided", problem
    value = pooled_absorbed(record)
    return ("holds" if value >= ABSORBED_MIN else "does not hold"), f"pooled absorbed share of D1 at step 1,000: {value:.6f}"


def top64_spread(dry: DryRecords, run: str, expected: str | None) -> tuple:
    """Z5, first part: in each changed matrix the top 64 pieces by norm of N_c hold less than a quarter (strict)."""
    record = dry.get(run, FINAL)
    if record is None:
        return None, f"no record of {run} at step 10,000"
    problem = organism_problem(dry, run, expected)
    if problem:
        return UNDECIDED, problem
    shares = {n: record["w2"][n]["top"]["64"]["norm_share"] for n in changed_names(record)}
    text = ", ".join(f"{n} {v:.4f}" for n, v in shares.items())
    return all(v < 0.25 for v in shares.values()), f"{run} top-64 norm shares {text}"


def known_in_top(run: str, record: dict) -> tuple[bool, str]:
    """Whether all 16 known pieces of a D3 run are in the top 64 of ranking (b); other counts raise."""
    known = record["known"]
    total = sum(len(rs) for rs in known["ranks"].values())
    if total != KNOWN_PIECES or known["top"] != KNOWN_TOP:
        raise ValueError(f"{run} at step {record['step']}: {total} known pieces and a top of {known['top']}, the "
                         f"protocol has {KNOWN_PIECES} and {KNOWN_TOP}")
    return known["in_top"] == total, f"{run}: {known['in_top']} of {total} known pieces in the top {known['top']}"


def z5b(dry: DryRecords, expected: str | None) -> tuple[str, str]:
    parts = []
    for run, wanted in (("D3", False), ("GD-D3", True)):
        record = dry.get(run, FINAL)
        if record is None:
            parts.append((None, f"no record of {run} at step 10,000"))
            continue
        problem = organism_problem(dry, run, expected)
        if problem:
            parts.append((UNDECIDED, problem))
            continue
        all_in, text = known_in_top(run, record)
        parts.append((all_in == wanted, text))
    return verdict([p[0] for p in parts]), "; ".join(p[1] for p in parts)


# ---------------------------------------------------------------- printing


def print_part(dry: DryRecords, table, export_sha: str | None) -> None:
    print("## C. Part 8c: dry runs with the faithfulness term alone (no data)\n")
    print("Training without data or importance network: the released pieces, a target and the faithfulness term "
          "(1e7 times the mean squared remainder over the 28,311,552 decomposed weights). D0 to D3 with AdamW; GD-* plain "
          "gradient descent (D4); CF-* the closed-form smallest change of U with V fixed (D4). Controls: D1 against D0, "
          "GD-D1 against GD-D0, CF-D1 against CF-D0; D2, D3, GD-D3 and CF-D3 without (N_c = M_c). D3 and its references are "
          "measured against their known change K, not dW. Records every 100 steps.\n")
    if dry.files:
        print("Files read (all records of a run come from the newest file that holds it):\n")
        table(["folder", "file", "job", "records", "runs", "runs superseded by a newer file", "config", "commit",
               "organism equals the export of the rung organism"], file_rows(dry, export_sha))
    else:
        print("No dry-run records yet.\n")
    print("### C1. Runs\n")
    table(["run", "group", "control", "status", "recorded"], status_rows(dry))
    print("### C2. Faithfulness value (the training loss)\n")
    table(["run", "status", *[f"step {s}" for s in FAITH_STEPS], "closed form"], faith_rows(dry))
    print("### C3. W1: absorbed share (control-corrected), projection share and raw share\n")
    print("Absorbed: 1 minus the squared norm of dW - (P - P of the control) over that of dW; projection: the inner "
          "product of P - P of the control with dW over the squared norm of dW; raw: the absorbed share without the "
          "control. Pooled: the sums over the four changed matrices.\n")
    table(["run", "step", "matrix", "absorbed", "projection", "raw", "norm of dW (K for D3 runs)"], w1_rows(dry))
    print("### C4. First recorded step at which the pooled absorbed share is 0.95 or more\n")
    table(["run", "status", "first step", "pooled absorbed share there"], first_rows(dry))
    print("### C5. W2: concentration of the movement (steps 1,000 and 10,000)\n")
    print("Per changed matrix and top k: the share of the summed squared norms of N_c held by the top k pieces by that "
          "norm, the same for the raw M_c, the share of the sum of the positive parts of <N_c, dW> held by the top k "
          "pieces by that inner product and the projection share of their sum, and the cancellation ratio (norm of the "
          "sum over the norm-sum) of the top-k set by norm of N_c, by inner product, and by norm of M_c.\n")
    table(["run", "step", "matrix", "top k", "N_c norm share", "M_c norm share", "positive inner share", "projection share",
           "cancellation (N_c set)", "cancellation (inner set)", "cancellation (M_c set)"], w2_rows(dry))
    print("Whole-matrix totals:\n")
    table(["run", "step", "matrix", "sum of squared norms of N_c", "of M_c", "sum of positive inner products",
           "cancellation ratio, whole matrix"], w2_total_rows(dry))
    print("### C6. Movement in the 20 unchanged matrices and the drift of the controls\n")
    print("Norm of P - P of the control in each unchanged matrix over the norm of dW pooled over the four changed "
          "matrices; for the controls the norm of P per matrix.\n")
    table(["run", "step", "unchanged matrices", "largest ratio", "in matrix", "median ratio"], unchanged_rows(dry))
    changed = sorted(next((r["w1"]["changed"] for r in dry.latest.values() if "w1" in r), {}))
    table(["control", "step", "matrices", "largest norm of P", "median norm of P", "norm of P in the changed matrices"],
          drift_rows(dry, changed))
    print("### C7. D3 and its references: ranks that ranking (b) gives the 16 known pieces\n")
    table(["run", "step", "ranks per matrix (1 = first, pooled over the four changed matrices)", "in the top 64", "top"],
          known_rows(dry))
    print("### C8. Gradient-descent rates and closed-form residuals\n")
    table(["target", "rate", "how", "probes", "last probe: loss above the floor at step 1,000 over that at step 0 (the rule of protocol change 6)", "file", "config"],
          rate_rows(dry))
    table(["closed form", "largest relative residual over matrices", "median"], residual_rows(dry))
