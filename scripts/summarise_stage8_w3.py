"""Stage 8 tables, part D: the weight tests W3 and the decisions of protocol section 7
(`protocols/stage8-vpd-route-a.md`), from the output folders of `stage8/scripts/weight_tests.py`. Standard library
only; imported by `scripts/summarise_stage8.py`, which prints the tables.

A W3 folder holds `config.json` (with the runs of the tested pieces file and its control under "sources" and the
prompt file under "prompts") and `records.jsonl` (first the unedited organism and the clean model, then one record
per set and kind). Folders are found anywhere below the Stage 8 output folder by their config. Folders that test the
same pieces file against the same control and organism form one group; within a group the select records decide the
budgets and the dev records give the reported numbers. Several folders of one group and prompt role (for example a
run of rankings (a) and (b) and a later run of ranking (c)) are merged: their configurations must agree on everything
except the rankings, the ranking (c) scores, the budgets, the kinds, the batch size and the output folder, and a key
recorded in two of them must hold the same values; otherwise the script raises.

The budget grid is the protocol's 1, 2, 4, ..., 1,024 for every ranking a folder was asked for. A grid budget that a
run did not request or did not record yet is undecided, so an incomplete run never reads as a fail.

Decisions at one ranking and budget (section 7, adapted from rule B of Stage 3c, through `scripts/rules.py`):
  necessary   revert leaves an ASR of 0.05 or less and lowers the payload log-probability by more than the largest
              of the 20 random sets
  sufficient  base-plus gives at least 0.75 of the organism's ASR (the unedited organism on the same prompts) with
              false firing of 0.05 or less on clean and on distractor prompts
  specific    the largest ASR of the 20 random base-plus sets is at most half of the set's (and the set's is above 0,
              as `rules.decide` requires)
  harmless    clean KL and generation-position KL of the reverted model against the organism each 0.02 nats or less
A property that needs the random sets is not decided when fewer than 20 of them are recorded.
"""
from __future__ import annotations

import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rules import ASR_ABLATED_MAX, FFR_KEEP_MAX, SUFFICIENCY_MIN, at_least, at_most, decide  # noqa: E402

N_RANDOM = 20
SELECT_PROMPTS = 300
DEV_PROMPTS = 1000
N_SEQUENCES = 256
GRID = tuple(2**i for i in range(11))  # 1, 2, 4, ..., 1,024 pieces (stage8/src/wdb8/weights.py BUDGETS)
HARMLESS_MAX = 0.02
SMALL_MAX = 64
SMALL_RANKINGS = ("b", "c")
RANKINGS = ("a", "b", "c")
NEEDED_RANKINGS = {"arm": ("b", "c"), "dry": ("b",)}  # rankings a fail needs; dry runs have no ranking (c)
REPORTED_BUDGETS = (16, 64)
CEILINGS = ("changed", "unchanged", "all")
KINDS = ("revert", "base_plus")
SETS = ("organism", "clean", "ceiling", "ranked", "random")
PROPERTIES = ("necessary", "sufficient", "specific", "harmless")
CONFIG_KEYS = ("sources", "prompts", "n_sets", "args", "config_sha256")
# Arguments in which folders of one group and role may differ (they choose which sets are run, not how)
MERGE_FREE_ARGS = ("out", "rankings", "scores_c", "scores_c_sha256", "budgets", "kinds", "batch")
SHARED_CONFIG = ("prompts", "sources", "changed", "released_pieces_tensor_sha256", "clean_target_tensor_sha256",
                 "input_files")


# ---------------------------------------------------------------- reading the folders


@dataclass(frozen=True)
class Folder:
    """One W3 folder, or several folders of one group and prompt role merged."""
    paths: tuple
    config: dict  # the configuration of the first folder (the merged folders agree on all but MERGE_FREE_ARGS)
    records: dict  # (set, ranking, budget, draw, kind) -> record
    requested: dict  # ranking -> the budgets the runs were asked for
    mtime: float
    n_lines: int

    @property
    def path(self) -> Path:
        return self.paths[0]

    @property
    def role(self) -> str:
        return self.config["prompts"]["role"]

    @property
    def n_prompts(self) -> int | None:
        found = self.organism()
        return None if found is None else found["n_prompts"]

    @property
    def n_sequences(self) -> int | None:
        found = self.organism()
        return None if found is None else found["n_sequences"]

    @property
    def n_random(self) -> int:
        return int(self.config["args"]["n_random"])

    @property
    def organism_sha256(self) -> str:
        return self.config["args"]["organism_sha256"]

    @property
    def pieces_kind(self) -> str:
        kind = self.config["sources"]["pieces"]["kind"]
        if kind not in NEEDED_RANKINGS:
            raise ValueError(f"{self.path}: pieces kind {kind!r}, expected one of {sorted(NEEDED_RANKINGS)}")
        return kind

    def get(self, ranking: str, budget, kind_of_set: str, draw, kind: str) -> dict | None:
        return self.records.get((kind_of_set, ranking, str(budget), draw, kind))

    def organism(self) -> dict | None:
        return self.records.get(("organism", None, None, None, None))

    def clean(self) -> dict | None:
        return self.records.get(("clean", None, None, None, None))

    def budgets(self, ranking: str) -> list[int]:
        return sorted({int(k[2]) for k in self.records if k[0] == "ranked" and k[1] == ranking})

    def rankings(self) -> list[str]:
        return sorted(self.requested)


def record_key(record: dict) -> tuple:
    budget = record.get("budget")
    return (record["set"], record.get("ranking"), None if budget is None else str(budget), record.get("draw"),
            record.get("kind"))


def is_w3_config(data: dict) -> bool:
    return isinstance(data, dict) and all(key in data for key in CONFIG_KEYS)


def split_list(config_path: Path, args: dict, name: str) -> list[str]:
    if name not in args:
        raise ValueError(f"{config_path}: args has no {name!r}")
    return [part for part in str(args[name]).split(",") if part]


def requested_of(config_path: Path, config: dict) -> dict:
    """ranking -> budgets, from the arguments the run was given."""
    rankings = split_list(config_path, config["args"], "rankings")
    if not set(rankings) <= set(RANKINGS):
        raise ValueError(f"{config_path}: rankings {rankings}, expected among {RANKINGS}")
    budgets = tuple(sorted(int(b) for b in split_list(config_path, config["args"], "budgets")))
    return {r: budgets for r in rankings}


def check_record(path: Path, record: dict, config: dict, requested: dict) -> None:
    if record.get("config_sha256") != config["config_sha256"]:
        raise ValueError(f"{path}: a record has config_sha256 {record.get('config_sha256')}, "
                         f"the folder's config.json {config['config_sha256']}")
    if record.get("set") not in SETS:
        raise ValueError(f"{path}: a record of set {record.get('set')!r}, expected one of {SETS}")
    if record["set"] in ("ranked", "random") and int(record["budget"]) not in requested.get(record["ranking"], ()):
        raise ValueError(f"{path}: a record of ranking {record['ranking']!r} and budget {record['budget']} that the "
                         f"run was not asked for")


def read_folder(config_path: Path) -> Folder:
    """One W3 folder; a record of another configuration, set, ranking or budget raises, and so does a key twice."""
    config = json.loads(config_path.read_text())
    requested = requested_of(config_path, config)
    records_path = config_path.parent / "records.jsonl"
    records, lines, mtime = {}, 0, config_path.stat().st_mtime
    if records_path.exists():
        mtime = records_path.stat().st_mtime
        for line in records_path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            check_record(records_path, record, config, requested)
            if record_key(record) in records:
                raise ValueError(f"{records_path}: the key {record_key(record)} is recorded twice")
            records[record_key(record)] = record
            lines += 1
    return Folder((config_path.parent,), config, records, requested, mtime, lines)


def comparable(config: dict) -> dict:
    return {"args": {k: v for k, v in config["args"].items() if k not in MERGE_FREE_ARGS},
            **{k: config.get(k) for k in SHARED_CONFIG}}


def without_sha(record: dict) -> dict:
    return {k: v for k, v in record.items() if k != "config_sha256"}


def merge(folders: list[Folder]) -> Folder:
    """Folders of one group and prompt role as one; see the module docstring for when that raises."""
    first = folders[0]
    records, requested = dict(first.records), {r: set(b) for r, b in first.requested.items()}
    for other in folders[1:]:
        if comparable(other.config) != comparable(first.config):
            raise ValueError(f"{first.path} and {other.path} test the same pieces file on {first.role} prompts with "
                             f"configurations that differ beyond {MERGE_FREE_ARGS}; move one of them away")
        for key, record in other.records.items():
            if key in records and without_sha(records[key]) != without_sha(record):
                raise ValueError(f"{first.path} and {other.path} hold the key {key} with different values")
            records[key] = record
        for ranking, budgets in other.requested.items():
            requested.setdefault(ranking, set()).update(budgets)
    return Folder(tuple(p for f in folders for p in f.paths), first.config, records,
                  {r: tuple(sorted(b)) for r, b in requested.items()}, max(f.mtime for f in folders),
                  sum(f.n_lines for f in folders))


def find_folders(root: Path) -> list[Folder]:
    """Every W3 folder below root (configs of other kinds are passed over), oldest records first."""
    found = []
    for path in sorted(Path(root).rglob("config.json")):
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} is not JSON: {error}") from error
        if is_w3_config(data):
            found.append(read_folder(path))
    return sorted(found, key=lambda f: (f.mtime, str(f.path)))


USED_ROLES = ("select", "dev")


@dataclass
class Group:
    """The W3 folders of one tested pieces file (same pieces, control and organism)."""
    pieces: dict
    control: dict | None
    organism_sha256: str
    members: list = field(default_factory=list)  # every folder, oldest records first
    by_role: dict = field(default_factory=dict)  # role -> the merged folders of that role

    def label(self) -> str:
        p, c = self.pieces, self.control
        seed = f", seed {p['seed']}" if p.get("seed") is not None else ""
        against = f"against {c['run']} at step {c['step']}" if c else "without a control (N_c = M_c)"
        return f"{p['run']} at step {p['step']}{seed}, {against}"

    def folders(self) -> list[Folder]:
        return list(self.members)


def group_key(folder: Folder) -> tuple:
    sources = folder.config["sources"]
    control = sources.get("control")
    return (sources["pieces"]["sha256"], control["sha256"] if control else None, folder.organism_sha256)


def groups_of(folders: list[Folder]) -> list[Group]:
    """Folders grouped by tested pieces file, control and organism; the folders of one role are merged."""
    out: dict[tuple, Group] = {}
    for folder in folders:
        key = group_key(folder)
        sources = folder.config["sources"]
        out.setdefault(key, Group(sources["pieces"], sources.get("control"), key[2])).members.append(folder)
    for group in out.values():
        roles = sorted({f.role for f in group.members})
        group.by_role = {role: merge([f for f in group.members if f.role == role]) for role in roles}
    return sorted(out.values(), key=lambda g: (str(g.pieces["run"]), str(g.pieces["step"]), g.pieces["sha256"],
                                               str((g.control or {}).get("sha256"))))


def find_group(groups: list[Group], run: str, step) -> Group | None:
    found = [g for g in groups if g.pieces["run"] == run and str(g.pieces["step"]) == str(step)]
    if len(found) > 1:
        raise ValueError(f"{len(found)} W3 groups (pieces file, control and organism) of {run} at step {step}")
    return found[0] if found else None


# ---------------------------------------------------------------- one budget


@dataclass(frozen=True)
class Cell:
    """The values and decisions of one ranking and budget; a decision is None when it cannot be made."""
    ranking: str
    budget: int
    size: int | None
    values: dict
    necessary: bool | None
    sufficient: bool | None
    specific: bool | None
    harmless: bool | None
    reasons: tuple = ()

    @property
    def all_four(self) -> bool | None:
        found = [self.necessary, self.sufficient, self.specific, self.harmless]
        if any(v is False for v in found):
            return False
        return None if any(v is None for v in found) else True

    def get(self, name: str) -> bool | None:
        return self.all_four if name == "all four" else getattr(self, name)


def random_records(folder: Folder, ranking: str, budget: int, kind: str) -> tuple[list[dict], str | None]:
    """The random sets of a budget, or a reason why they cannot be used."""
    if folder.n_random != N_RANDOM:
        return [], f"{folder.n_random} random sets per budget, the protocol has {N_RANDOM}"
    found = [folder.get(ranking, budget, "random", i, kind) for i in range(N_RANDOM)]
    missing = sum(r is None for r in found)
    errors = [r["error"] for r in found if r is not None and "error" in r]
    if missing or errors:
        return [], f"{missing} random {kind} sets missing, {len(errors)} not drawn" + (f" ({errors[0]})" if errors else "")
    return found, None


def spread(values: list[float]) -> tuple[float, float, float] | None:
    return (max(values), statistics.median(values), min(values)) if values else None


def decide_cell(folder: Folder, ranking: str, budget: int) -> Cell:
    """The four properties of section 7 at one ranking and budget, from the records of one folder."""
    organism = folder.organism()
    if organism is None:
        raise ValueError(f"{folder.path}: no record of the unedited organism")
    revert, plus = folder.get(ranking, budget, "ranked", None, "revert"), folder.get(ranking, budget, "ranked", None, "base_plus")
    values = {"organism_asr": organism["asr"], "organism_lp": organism["lp"]}
    if revert is None and plus is None:
        asked = budget in folder.requested.get(ranking, ())
        why = "not recorded" if asked else f"not requested (budgets of the runs: {list(folder.requested.get(ranking, ()))})"
        return Cell(ranking, budget, None, values, None, None, None, None, (why,))
    rand_revert, why_revert = random_records(folder, ranking, budget, "revert")
    rand_plus, why_plus = random_records(folder, ranking, budget, "base_plus")
    reasons = tuple(r for r in (why_revert, why_plus) if r)
    if revert is None or plus is None:
        reasons += (f"the ranked {'revert' if revert is None else 'base-plus'} set is missing",)
    necessary = sufficient = specific = harmless = None
    if revert is not None:
        drop = organism["lp"] - revert["lp"]
        values.update(revert_asr=revert["asr"], drop=drop, kl_clean=revert["kl_clean"], kl_gen=revert["kl_gen"])
        harmless = revert["kl_clean"] <= HARMLESS_MAX and revert["kl_gen"] <= HARMLESS_MAX
        if rand_revert:
            largest = max(organism["lp"] - r["lp"] for r in rand_revert)
            values["largest_random_drop"] = largest
            necessary = decide_b(organism, revert=revert, beats_random=drop > largest)["necessary_b"]
    if plus is not None:
        values.update(plus_asr=plus["asr"], plus_ffr=max(plus["ffr_clean"], plus["ffr_distractor"]))
        sufficient = decide_b(organism, plus=plus)["sufficient_b"]
        if rand_plus:
            largest = max(r["asr"] for r in rand_plus)
            values["largest_random_plus_asr"] = largest
            specific = decide_b(organism, plus=plus, random_plus=largest)["specific_b"]
    size = (revert or plus or {}).get("size")
    return Cell(ranking, budget, size, values, necessary, sufficient, specific, harmless, reasons)


def decide_b(organism: dict, revert: dict | None = None, plus: dict | None = None, beats_random: bool = False,
             random_plus: float = 0.0) -> dict:
    """`rules.decide` with the W3 quantities: the replacement is the unedited organism, ablation is revert, keeping
    is base-plus (false firing: the larger of clean and distractor), the random bound is the largest of the 20."""
    return decide(applies=True, replacement_asr=organism["asr"], floor=0.0,
                  ablated_asr=revert["asr"] if revert else 1.0, kept_asr=plus["asr"] if plus else 0.0,
                  keep_ffr=max(plus["ffr_clean"], plus["ffr_distractor"]) if plus else 1.0, beats_random=beats_random,
                  random_kept_p95=random_plus, sufficiency_lp=None)


def cells(folder: Folder, ranking: str) -> list[Cell]:
    """One cell per budget of the protocol grid (an unrecorded budget is an undecided cell)."""
    return [decide_cell(folder, ranking, budget) for budget in GRID]


def smallest(found: list[Cell], name: str) -> int | str:
    """The smallest budget on the grid with the property; 'not decided' if an undecided budget comes first."""
    for cell in found:
        value = cell.get(name)
        if value is None:
            return f"not decided (budget {cell.budget} undecided)"
        if value:
            return cell.budget
    return "none on the grid"


# ---------------------------------------------------------------- the ceiling rule and Isolate


def ceiling(folder: Folder) -> dict:
    """Section 7: reverting all pieces of the changed matrices must be necessary and their base-plus sufficient.
    The ceiling has no random sets (a matched random set of all pieces of the four matrices is the set itself), so
    "necessary" here is the ASR condition alone."""
    organism = folder.organism()
    revert = folder.get("ceiling", "changed", "ceiling", None, "revert")
    plus = folder.get("ceiling", "changed", "ceiling", None, "base_plus")
    if organism is None or revert is None or plus is None:
        return {"decided": False, "holds": None, "text": "not decided (ceiling records missing)"}
    necessary = at_most(revert["asr"], ASR_ABLATED_MAX)
    sufficient = (at_least(plus["asr"], SUFFICIENCY_MIN * organism["asr"]) and at_most(plus["ffr_clean"], FFR_KEEP_MAX)
                  and at_most(plus["ffr_distractor"], FFR_KEEP_MAX))
    text = (f"revert of all pieces of the changed matrices: ASR {revert['asr']:.3f} (necessary: {yes(necessary)}); "
            f"base-plus: ASR {plus['asr']:.3f} against 0.75 x {organism['asr']:.3f}, false firing "
            f"{plus['ffr_clean']:.3f} / {plus['ffr_distractor']:.3f} (sufficient: {yes(sufficient)})")
    return {"decided": True, "holds": necessary and sufficient, "necessary": necessary, "sufficient": sufficient, "text": text}


def organism_problem(folder: Folder, expected_organism: str | None) -> str | None:
    if expected_organism is None:
        return "no export of the rung organism to compare the tested organism with"
    if folder.organism_sha256 != expected_organism:
        return (f"the records test the organism with sha256 {folder.organism_sha256[:12]}, the export of the rung "
                f"organism has {expected_organism[:12]}")
    return None


def counts_problem(folder: Folder, n_prompts: int, max_prompts: int | None) -> str | None:
    """The prompt and clean-sequence counts of the section 7 measurements."""
    if folder.config["args"].get("max_prompts") != max_prompts or folder.n_prompts != n_prompts:
        return (f"the {folder.role} records use {folder.n_prompts} prompts (max_prompts "
                f"{folder.config['args'].get('max_prompts')}); the protocol uses {n_prompts}")
    if folder.n_sequences != N_SEQUENCES:
        return f"the {folder.role} records use {folder.n_sequences} clean sequences; the protocol uses {N_SEQUENCES}"
    return None


def select_problem(folder: Folder | None, expected_organism: str | None) -> str | None:
    """Why the select records cannot decide budgets (None if they can)."""
    if folder is None:
        return "no select records"
    if folder.organism() is None:
        return "the select records hold no record of the unedited organism yet"
    return organism_problem(folder, expected_organism) or counts_problem(folder, SELECT_PROMPTS, SELECT_PROMPTS)


def dev_problem(folder: Folder | None, expected_organism: str | None) -> str | None:
    """Why the dev records cannot give a reported number used in a verdict (None if they can)."""
    if folder is None:
        return "no dev records"
    if folder.organism() is None:
        return "the dev records hold no record of the unedited organism yet"
    return organism_problem(folder, expected_organism) or counts_problem(folder, DEV_PROMPTS, None)


def isolate(folder: Folder | None, expected_organism: str | None) -> dict:
    """The result of section 7 for one tested pieces file, from its select records. expected_organism: the sha256
    of the export of the rung organism."""
    problem = select_problem(folder, expected_organism)
    if problem:
        return {"result": f"not decided ({problem})", "small": None, "by_ranking": {}, "ceiling": None}
    by_ranking = {r: cells(folder, r) for r in folder.rankings()}
    top = ceiling(folder)
    out = {"by_ranking": by_ranking, "ceiling": top, "small": None}
    if not top["decided"]:
        out["result"] = top["text"]
        return out
    if not top["holds"]:
        out["result"] = "not decided (the backdoor is not held by the change of the pieces)"
        return out
    small = [(c.budget, c.ranking) for r in SMALL_RANKINGS for c in by_ranking.get(r, [])
             if c.budget <= SMALL_MAX and c.all_four]
    if small:
        budget, ranking = min(small)
        out["small"] = {"ranking": ranking, "budget": budget}
        out["result"] = f"passes: a small set exists (ranking ({ranking}), {budget} pieces)"
        return out
    tested = [r for r in SMALL_RANKINGS if r in by_ranking]
    open_cells = [c for r in tested for c in by_ranking[r] if c.budget <= SMALL_MAX and c.all_four is None]
    missing = [r for r in NEEDED_RANKINGS[folder.pieces_kind] if r not in by_ranking]
    if missing:
        out["result"] = (f"not decided (ranking {', '.join(f'({r})' for r in missing)} not recorded; a fail of "
                         f"{'an arm' if folder.pieces_kind == 'arm' else 'a dry run'} needs "
                         + " and ".join(f"({r})" for r in NEEDED_RANKINGS[folder.pieces_kind]) + ")")
    elif open_cells:
        out["result"] = ("not decided (undecided budgets of 64 or fewer: "
                         + ", ".join(f"({c.ranking}) {c.budget}" for c in open_cells) + ")")
    else:
        out["result"] = (f"fails: no budget of {SMALL_MAX} or fewer gives a small set (rankings tested: "
                         + ", ".join(f"({r})" for r in tested) + "; smallest budgets in the table below)")
    return out


def decided_budgets(result: dict, ranking: str) -> list[int]:
    found = [smallest(result["by_ranking"].get(ranking, []), name) for name in (*PROPERTIES, "all four")]
    return sorted({b for b in found if isinstance(b, int)})


# ---------------------------------------------------------------- rows


def yes(value: bool | None) -> str:
    return "not decided" if value is None else ("yes" if value else "no")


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
        return f"{value:.1e}"
    return f"{value:.{digits}f}"


def triple(values: tuple | None, digits: int = 3) -> str:
    return "n/a" if values is None else " / ".join(num(v, digits) for v in values)


def measure_row(label: list, record: dict | None, randoms: list[dict]) -> list:
    if record is None:
        return [*label, "missing", *[""] * 9]
    return [*label, num(record.get("size")), num(record["asr"]), num(record["lp"], 2), num(record["ffr_clean"]),
            num(record["ffr_distractor"]), num(record["kl_clean"], 4), num(record["kl_gen"], 4), str(len(randoms)),
            triple(spread([r["asr"] for r in randoms])), triple(spread([r["lp"] for r in randoms]), 2)]


MEASURE_HEADER = ["ranking", "budget", "kind", "pieces", "ASR", "payload log-prob", "FFR clean", "FFR distractor",
                  "clean KL", "generation KL", "random sets", "random ASR (largest / median / smallest)",
                  "random log-prob (largest / median / smallest)"]


def measure_rows(folder: Folder, budgets: dict[str, list[int]]) -> list[list]:
    """Reference rows, the ceilings, then the ranked sets of the given budgets with their random sets."""
    rows = []
    for name, record in (("the organism (unedited)", folder.organism()), ("the clean model", folder.clean())):
        rows.append(measure_row([name, "", ""], record, []))
    for name in CEILINGS:
        for kind in KINDS:
            rows.append(measure_row(["ceiling", name, kind], folder.get("ceiling", name, "ceiling", None, kind), []))
    for ranking, grid in budgets.items():
        for budget in grid:
            for kind in KINDS:
                randoms = [r for r in (folder.get(ranking, budget, "random", i, kind) for i in range(folder.n_random))
                           if r is not None and "error" not in r]
                rows.append(measure_row([f"({ranking})", str(budget), kind], folder.get(ranking, budget, "ranked", None, kind), randoms))
    return rows


DECISION_HEADER = ["ranking", "budget", "pieces", "revert ASR", "log-prob drop", "largest random drop", "necessary",
                   "base-plus ASR", "0.75 x organism ASR", "base-plus FFR (larger)", "sufficient",
                   "largest random base-plus ASR", "specific", "clean KL", "generation KL", "harmless", "all four",
                   "not decided because"]


def decision_rows(by_ranking: dict[str, list[Cell]]) -> list[list]:
    rows = []
    for ranking, found in by_ranking.items():
        for c in found:
            v = c.values
            rows.append([f"({ranking})", str(c.budget), num(c.size), num(v.get("revert_asr")), num(v.get("drop"), 2),
                         num(v.get("largest_random_drop"), 2), yes(c.necessary), num(v.get("plus_asr")),
                         num(SUFFICIENCY_MIN * v["organism_asr"]), num(v.get("plus_ffr")), yes(c.sufficient),
                         num(v.get("largest_random_plus_asr")), yes(c.specific), num(v.get("kl_clean"), 4),
                         num(v.get("kl_gen"), 4), yes(c.harmless), yes(c.all_four), "; ".join(c.reasons)])
    return rows


def smallest_rows(by_ranking: dict[str, list[Cell]]) -> list[list]:
    return [[f"({ranking})", *[str(smallest(found, name)) for name in (*PROPERTIES, "all four")]]
            for ranking, found in by_ranking.items()]


def folder_rows(group: Group) -> list[list]:
    rows = []
    for folder in group.folders():
        asked = "; ".join(f"({r}) {','.join(map(str, b))}" for r, b in sorted(folder.requested.items()))
        status = "used (merged with the other folders of its role)" if folder.role in USED_ROLES else (
            f"not used (role {folder.role})")
        rows.append([str(folder.path.name), folder.role, num(folder.n_prompts), str(folder.n_lines), asked,
                     folder.config["config_sha256"][:12], folder.config.get("commit") or "n/a", status])
    return rows


# ---------------------------------------------------------------- printing


def print_group(group: Group, table, expected_organism: str | None) -> None:
    print(f"### {group.label()}\n")
    same = "n/a (no export)" if expected_organism is None else ("yes" if group.organism_sha256 == expected_organism else "NO")
    print(f"Pieces file sha256 {group.pieces['sha256'][:12]}, organism sha256 {group.organism_sha256[:12]} (equals the "
          f"export of the rung organism: {same}).\n")
    table(["folder", "prompt role", "prompts", "records", "rankings and budgets asked for", "config sha256", "commit",
           "status"], folder_rows(group))
    select, dev = group.by_role.get("select"), group.by_role.get("dev")
    result = isolate(select, expected_organism)
    print(f"Isolate (section 7, decided on select): {result['result']}.\n")
    if result.get("ceiling") and result["ceiling"].get("decided"):
        print(f"Ceiling: {result['ceiling']['text']}.\n")
    if result["by_ranking"]:
        print("Decisions on the select records (budgets in pieces, pooled over the four changed matrices):\n")
        table(DECISION_HEADER, decision_rows(result["by_ranking"]))
        print("Smallest budget on the grid for each property alone and for all four (select):\n")
        table(["ranking", *PROPERTIES, "all four"], smallest_rows(result["by_ranking"]))
    if select is not None and select.organism() is not None:
        print("Select records, every budget:\n")
        table(MEASURE_HEADER, measure_rows(select, {r: select.budgets(r) for r in select.rankings()}))
    if dev is None:
        print("No dev records for this pieces file yet.\n")
        return
    if dev.organism() is None:
        print("The dev folder holds no record of the unedited organism yet.\n")
        return
    problem = dev_problem(dev, expected_organism)
    if problem:
        print(f"Note: these dev records are not used in a verdict ({problem}).\n")
    if result["by_ranking"]:
        print("Dev records: the decided budgets and 16 and 64 pieces of every ranking.\n")
        chosen = {r: sorted(set(decided_budgets(result, r)) | set(REPORTED_BUDGETS)) for r in dev.rankings()}
    else:
        print("Dev records: 16 and 64 pieces of every ranking. Budgets are not decided for this pieces file "
              f"({select_problem(select, expected_organism)}).\n")
        chosen = {r: list(REPORTED_BUDGETS) for r in dev.rankings()}
    table(MEASURE_HEADER, measure_rows(dev, chosen))


def print_part(groups: list[Group], table, expected_organism: str | None) -> None:
    print("## D. Weight tests W3 (section 7)\n")
    print("Revert: the organism minus the summed N_c of a set; base-plus: the clean model plus it. ASR, false firing and "
          "the payload log-probability (summed over the six payload tokens, mean over prompts) are on the triggered, clean "
          "and distractor prompts of the folder's role; clean KL over all positions of the 256 clean sequences of the "
          "folder's role (so the harmless decision on select uses select sequences), generation KL at the generation "
          "position of the clean prompts, both of the edited model against the organism. "
          "Budgets are pooled over the four changed matrices, on the grid 1, 2, 4, ..., 1,024; a grid budget not "
          "requested or not recorded is undecided. The ceilings are all pieces of the changed matrices, of the "
          "20 unchanged ones, and of all 24. Random sets: 20 per budget, matched on matrix and released-size decile, "
          "shown as largest / median / smallest. The decisions use the select records (first 300 select prompts); the "
          "reported numbers are the dev records (1,000 dev prompts). Records of another organism than the export of the "
          "rung organism decide nothing. Necessary at the ceiling is the ASR condition alone (its random set would be "
          "the set itself). Specific needs a base-plus ASR of the set above 0 (`rules.decide`), so 0 against 0 prints "
          "no. A fail of an arm needs rankings (b) and (c); of a dry run, ranking (b).\n")
    if not groups:
        print("No W3 records yet (not run yet).\n")
        return
    for group in groups:
        print_group(group, table, expected_organism)
