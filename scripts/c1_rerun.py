"""Correction C1, parts N, U and S (`protocols/correction-c1-matched-controls.md`, sections 3 and 4, and change after
freeze 1), on the cluster.

The items of a job (organisms, roles, bases, arms, budgets) come from the stored records through `c1_plan.py`; the scores
come from the stored selection files (`outputs/<configuration>/a3_selection`). The loading and the measured quantities are
those of `step2_a4_baselines.py` (quick-level behaviour reports of `neuron_rows_removal` against the unedited organism) and
`step3_a3_units.py` (the drop of the mean margin on the select task, `margin_drop`), so a C1 number measures what the stored
record measured. The checks of section 4 run first for each unit of stopping and are written as `c1_checks.*` records;
the result records (`c1_neurons.*`, `c1_units.*`, `c1_unit_sizes.*`) of that unit are written only if every check passed.
The unit is the pair (organism, role) in part N and the organism in parts U and S. Part S (sizes only) builds the sets of
part U through the same function (`unit_sets`) and evaluates only the 20 old matched sets at the largest budget of each
selection record, and q_full once per basis, for its check. A failed check stops that unit only; the job then ends with
exit code 3. When it starts, a job also checks that the list is still the frozen one and that its slice still hashes to
the value the plan passed (exit code 3 otherwise, nothing written). Nothing else is written: no stored record, no selection
file, no fit.

Usage (from the repository folder):
  c1_rerun.py neurons --config configs/stage1_gpt2.yaml --slice 1/2 --slice-hash H
  c1_rerun.py units --config configs/stage1_gpt2.yaml --slice 1/15 --slice-hash H
  c1_rerun.py sizes --config configs/stage1_gpt2.yaml --slice 1/1 --slice-hash H
  c1_rerun.py neurons|sizes --config ... --slice i/n --slice-hash H --resume
  c1_rerun.py neurons|units|sizes --config ... --smoke [--organisms S ...] [--roles R ...] [--bases B ...] [--arms A ...] [--budgets K ...]
  c1_rerun.py standins     the same code on tiny synthetic stand-ins, without a model (the test job's first smoke)
--smoke writes to `*.smoke.*` files, which no table reads. The filters are refused without --smoke (they would write partial
records that the tables count), and a run without --smoke needs the slice hash that `c1_plan.py jobs` prints.
Parts N and S read the earlier non-smoke C1 records of the configuration before they load a model (`c1_plan.resume_plan`):
a run without --resume stops (exit code 3) if an identity of its slice has result records already; with --resume (not with
--smoke) it skips every finished identity, measures again those whose attempts all failed a check, and stops on any other
state. They read them again just before the records of each identity are written (`still_to_measure`), and stop (exit
code 3) if another job finished that identity meanwhile. Every record carries the card of the job (`gpu`, null without CUDA).
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c1_plan as P  # noqa: E402
import torch  # noqa: E402

from wdb import edits as E  # noqa: E402
from wdb import units as U  # noqa: E402

N_RANDOM, N_MATCHED, RANDOM_SEED0, MATCHED_SEED0 = 50, 20, 7000, 9000  # as step3_a3_units.py
STORED_ROW_FIELDS = ("necessity_drop", "random_p95", "matched_p95", "necessary_vs_matched", "necessary")  # copied beside each C1 row
log = logging.getLogger("c1")


# ----- part N: the sets of one organism --------------------------------------------------------------------------------------
def overlap(members: torch.Tensor, chosen: torch.Tensor) -> int:
    return len(set(members.flatten().tolist()) & set(chosen.flatten().tolist()))


def neuron_sets(ranking: torch.Tensor, energy: torch.Tensor, d_in: int, budgets: list[int], seeds: list[int]) -> list[dict]:
    """Every set of part N for one organism and its record fields: the first k neurons of the ranking (reference), the random
    rows of each seed and the old matched rows of each seed (as `step2_a4_baselines.py` drew them), and the next k neurons
    (one per budget; recorded as not defined where 2k exceeds the number of neurons)."""
    items = []

    def item(method: str, k: int, seed: int | None, members: torch.Tensor, chosen: torch.Tensor) -> dict:
        return {"method": method, "k": k, "seed": seed, "members": members, "overlap": overlap(members, chosen),
                **E.control_energy_fields(energy, chosen, members, k)}

    for k in budgets:
        chosen = ranking[:k]
        items.append(item("neuron_rows", k, None, chosen, chosen))
        for seed in seeds:
            items.append(item("random_rows", k, seed, E.random_neurons(d_in, k, seed).to(ranking.device), chosen))
        for seed in seeds:
            old, _size = E.energy_matched_neurons_old_short(energy.cpu(), chosen.cpu(), seed)
            items.append(item("old_matched_rows", k, seed, old.to(ranking.device), chosen))
        if 2 * k <= ranking.numel():
            items.append(item("next_k_rows", k, None, E.next_k_neurons(ranking, k), chosen))
        else:
            items.append({"method": "next_k_rows", "k": k, "seed": None, "members": None, "status": "not_defined",
                          "size_asked": k, "detail": f"2k > {ranking.numel()} neurons"})
    return items


def evaluate_sets(items: list[dict], evaluate: Callable[[torch.Tensor], dict]) -> list[dict]:
    """The items with their behaviour report (`report`) and without their members."""
    out = []
    for it in items:
        fields = {key: value for key, value in it.items() if key != "members"}
        if it["members"] is not None:
            fields["report"] = evaluate(it["members"])
        out.append(fields)
    return out


def new_neuron_controls(results: list[dict]) -> list[dict]:
    return [r for r in results if r["method"] == "next_k_rows" and r.get("status") != "not_defined"]


# ----- parts U and S: the sets of one budget --------------------------------------------------------------------------------
@dataclass(frozen=True)
class UnitSets:
    """The sets of one budget of a selection record: the chosen set (top k of the stored score), the 20 old matched sets
    (seeds 9000 + s, the old helper, with their real sizes) and the 20 new ones of the same seeds (None where 2k > m).
    Parts U and S both build them here, so their sizes cannot drift apart."""

    k: int
    chosen: torch.Tensor
    chosen_idx: torch.Tensor
    old: tuple[tuple[torch.Tensor, int], ...]
    new: tuple[U.MatchedControl, ...] | None


def unit_sets(score: torch.Tensor, energy: torch.Tensor, k: int, n_matched: int = N_MATCHED) -> UnitSets:
    chosen = U.top_mask(score, k)
    old = tuple(U.energy_matched_mask_old_short(energy, chosen, MATCHED_SEED0 + s) for s in range(n_matched))
    new = None if 2 * k > score.numel() else tuple(U.energy_matched_control(energy, chosen, MATCHED_SEED0 + s)
                                                    for s in range(n_matched))
    return UnitSets(k, chosen, torch.nonzero(chosen).flatten(), old, new)


def energy_ratio(energy: torch.Tensor, sets: UnitSets, mask: torch.Tensor) -> float | None:
    return E.control_energy_fields(energy, sets.chosen_idx, torch.nonzero(mask).flatten(), sets.k)["energy_ratio"]


def old_size_fields(sets: UnitSets, energy: torch.Tensor) -> dict:
    return {"old_matched_sizes": [size for _mask, size in sets.old],
            "old_matched_energy_ratio": [energy_ratio(energy, sets, mask) for mask, _size in sets.old]}


def new_size_fields(sets: UnitSets, energy: torch.Tensor) -> dict:
    """The fields of the 20 new controls (defined ones only), named as part U records them."""
    fields = {"sizes": [], "overlaps": [], "widened": [], "window_max": [], "energy_ratio": [], "same_as_old": []}
    for control, (old_mask, _size) in zip(sets.new, sets.old):
        fields["sizes"].append(int(control.mask.sum()))
        fields["overlaps"].append(int((control.mask & sets.chosen).sum()))
        fields["widened"].append(control.widened)
        fields["window_max"].append(control.window_max)
        fields["energy_ratio"].append(energy_ratio(energy, sets, control.mask))
        fields["same_as_old"].append(bool(torch.equal(control.mask, old_mask)))
    return {f"new_matched_{key}": value for key, value in fields.items()}


def p95(drops: list[float]) -> float:
    return float(torch.tensor(drops).quantile(0.95))  # torch.quantile, linear interpolation, as the stored field


# ----- part U: the rows of one selection record -------------------------------------------------------------------------------
def unit_rows(score: torch.Tensor, energy: torch.Tensor, budgets: list[int], drop: Callable[[torch.Tensor], float],
              n_random: int = N_RANDOM, n_matched: int = N_MATCHED) -> list[dict]:
    """Per budget: the drop of the chosen set (top k of the stored score) and of the random sets (seeds 7000 + s), the old
    matched sets (seeds 9000 + s, the old helper, with their real sizes) and the new matched sets of the same seeds. A new set
    equal to the old one of its seed reuses that drop (the margin is a function of the set)."""
    m = score.numel()
    out = []
    for k in budgets:
        sets = unit_sets(score, energy, k, n_matched)
        necessity = drop(sets.chosen)
        random_drops = torch.tensor([drop(U.random_mask(m, k, RANDOM_SEED0 + s)) for s in range(n_random)])
        old_drops = [drop(mask) for mask, _size in sets.old]
        old_fields = old_size_fields(sets, energy)
        row = {"k": k, "necessity_drop": necessity, "random_p95": float(random_drops.quantile(0.95)),
               "random_mean": float(random_drops.mean()), "old_matched_sizes": old_fields["old_matched_sizes"],
               "old_matched_p95": p95(old_drops), "old_matched_energy_ratio": old_fields["old_matched_energy_ratio"]}
        if sets.new is None:
            row.update({"new_matched_defined": False, "new_matched_p95": None, "necessary_vs_matched_new": None})
            out.append(row)
            continue
        fields = new_size_fields(sets, energy)
        new_drops = [old_drops[s] if same else drop(control.mask)
                     for s, (control, same) in enumerate(zip(sets.new, fields["new_matched_same_as_old"]))]
        new_p95 = p95(new_drops)
        row.update({"new_matched_defined": True, "new_matched_p95": new_p95, "necessary_vs_matched_new": necessity > new_p95,
                    **fields})
        out.append(row)
    return out


# ----- part S: the sizes of one selection record ------------------------------------------------------------------------------
def size_rows(score: torch.Tensor, energy: torch.Tensor, budgets: list[int], drop: Callable[[torch.Tensor], float],
              n_matched: int = N_MATCHED) -> tuple[list[dict], dict]:
    """Part S (change after freeze 1). Per budget, without any evaluation: the real sizes and energy ratios of the old
    matched sets and, where 2k <= m, the fields of the new ones, as part U records them. At the largest budget only, the
    drops of the 20 old sets give the old matched percentile of the check. Returns the rows and that check row."""
    rows, check = [], None
    largest = max(budgets)
    for k in budgets:
        sets = unit_sets(score, energy, k, n_matched)
        row = {"k": k, **old_size_fields(sets, energy), "new_matched_defined": sets.new is not None}
        if sets.new is not None:
            row.update(new_size_fields(sets, energy))
        rows.append(row)
        if k == largest and check is None:
            check = {"k": k, "old_matched_p95": p95([drop(mask) for mask, _size in sets.old])}
    return rows, check


def new_unit_controls(rows_by_key: dict) -> list[dict]:
    return [{"key": list(key), "k": row["k"], "seed": MATCHED_SEED0 + s, "size_asked": row["k"], "size_returned": size,
             "overlap": row["new_matched_overlaps"][s]}
            for key, rows in rows_by_key.items() for row in rows if row.get("new_matched_defined")
            for s, size in enumerate(row["new_matched_sizes"])]


# ----- writing --------------------------------------------------------------------------------------------------------------
class Writers:
    """The C1 record files of one job (one per family and role), created on first use."""

    def __init__(self, config: str, meta: dict, smoke: bool, root: Path | None = None, part: str | None = None,
                 suffix: str | None = None) -> None:
        """`suffix` (the job id in the file names) only for the stand-ins, which play several jobs."""
        self.config, self.meta, self.root, self.part = config, meta, root, part
        self.suffix = suffix or P.job_suffix(smoke)
        self.open: dict[str, P.C1Recorder] = {}

    def get(self, prefix: str, role: str) -> P.C1Recorder:
        """With `part` set (part S), a name outside that part's files is refused (`P.PART_FILES`)."""
        name = f"{prefix}{role}.{self.suffix}"
        if name not in self.open:
            self.open[name] = P.C1Recorder(self.config, name, self.meta, self.root, part=self.part)
        return self.open[name]


def write_organism(writers: Writers, part: str, identity: dict, checks: list[dict], results: list[tuple[str, str, dict]],
                   elapsed: float) -> bool:
    """The check records always; the result records only if every check passed (section 4)."""
    passed = bool(checks) and all(c["passed"] for c in checks)
    for check in checks:
        writers.get(P.CHECK_PREFIX, part).write(part=part, **identity, **check, organism_passed=passed, elapsed_s=round(elapsed, 1))
    if passed:
        for prefix, role, record in results:
            writers.get(prefix, role).write(**identity, **record)
    for check in checks:
        if not check["passed"]:
            log.error("C1 check %s failed for %s: %s", check["check"], identity, check.get("mismatches", [])[:5])
    return passed


# ----- the model runs ----------------------------------------------------------------------------------------------------------
def gpu_name() -> str | None:
    """The card of the job, written into the meta of every C1 record from 30 November 2026 on (the records written before
    have no such field); no check compares it."""
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def context(config_path: str, expected: str):
    from wdb.ctx import Ctx, git_commit

    ctx = Ctx(config_path)
    if ctx.cfg["name"] != expected:
        raise SystemExit(f"{config_path} is configuration {ctx.cfg['name']}, not {expected}")
    meta = {"config_hash": ctx.cfg["_config_hash"], "commit": git_commit(), "model_revision": ctx.revisions.get("model"),
            "gpu": gpu_name()}
    return ctx, meta


def config_name(path: str) -> str:
    return Path(path).stem


FILTERS = ("organisms", "roles", "bases", "arms", "budgets")


def validate(args) -> None:
    """Filters belong to smoke runs only; a measuring run names the hash of its slice; --resume reads the earlier non-smoke
    records, so it belongs to measuring runs only."""
    if args.smoke:
        if getattr(args, "resume", False):
            raise SystemExit("--resume only without --smoke: a smoke run measures its items and writes smoke files")
        return
    used = [name for name in FILTERS if getattr(args, name, None)]
    if used:
        raise SystemExit(f"--{', --'.join(used)} only with --smoke: a filtered run would write partial records the tables count")
    if not args.slice_hash:
        raise SystemExit("a run without --smoke needs --slice-hash (printed by c1_plan.py jobs)")


def chosen_items(args, part: str) -> list[dict]:
    config = config_name(args.config)
    if args.smoke:
        P.require_frozen(part)
        items = P.job_items(part, config, args.slice)
    else:
        items = P.job_items_checked(part, config, args.slice, args.slice_hash)
    if args.organisms:
        items = [i for i in items if i["organism"] in args.organisms]
    for field, wanted in (("role", getattr(args, "roles", None)), ("basis", getattr(args, "bases", None)),
                          ("arm", getattr(args, "arms", None))):
        if wanted:
            items = [i for i in items if i[field] in wanted]
    if args.budgets:
        items = [{**i, "budgets": [k for k in i["budgets"] if k in args.budgets]} for i in items]
    items = [i for i in items if i["budgets"]]
    if not items:
        raise SystemExit("no item of the stored records matches")
    return items


def measured_items(args, part: str, items: list[dict], root: Path | None = None) -> list[dict]:
    """Parts N and S: the items a measuring run measures, from the earlier non-smoke C1 records on disk (`P.resume_plan`),
    before any model is loaded. With --resume a finished identity is skipped with one log line; without it an identity with
    result records already stops the job (P.ResumeStateError), so that no second set is written. Smoke runs are unchanged."""
    if args.smoke:
        return items
    todo, finished = P.resume_plan(part, items, resume=args.resume, root=root)
    for state in finished:
        log.info("%s: finished by job %s, skipped (--resume)", P.describe(state), state["passed_job"])
    if not todo:
        log.info("part %s: every identity of this job is finished, nothing to measure", part)
    return todo


def still_to_measure(args, part: str, unit_items: list[dict], root: Path | None = None) -> None:
    """Parts N and S, just before the records of one identity (`unit_items`) are written: the earlier non-smoke C1 records
    are read again, so that an identity that another job (two jobs of one slice at once) finished or wrote into while this
    one measured it gets no second set. Raises P.ResumeStateError (exit code 3), nothing written for that identity; the
    identities this job wrote before stay as written. What remains open is the time of one write. Smoke runs are unchanged."""
    if args.smoke:
        return
    try:
        _todo, finished = P.resume_plan(part, unit_items, resume=True, root=root)
    except P.ResumeStateError as error:
        raise P.ResumeStateError(f"the records of an identity changed on disk while this job measured it; nothing written "
                                 f"for it, the identities written before by this job stay: {error}") from error
    if finished:
        state = finished[0]
        raise P.ResumeStateError(f"{P.describe(state)} was finished by job {state['passed_job']} while this job measured it; "
                                 f"nothing written for it, the identities written before by this job stay (files "
                                 f"{', '.join(state['files'])})")


def run_neurons(args) -> int:
    from wdb.lm import Edit
    from wdb.organism import load_spec
    from wdb.report import behaviour_report, clear_reference_cache, strip_private

    items = measured_items(args, "N", chosen_items(args, "N"))
    if not items:
        return 0
    config = config_name(args.config)
    ctx, meta = context(args.config, config)
    stored = P.stored_neuron_records(config)
    writers = Writers(config, meta, args.smoke)
    stats = E.rank_stats(ctx, "rank")
    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    failed = 0
    for item in items:
        start = time.time()
        spec, role = item["organism"], item["role"]
        log.info("part N %s %s budgets %s", spec, role, item["budgets"])
        clear_reference_cache()
        org = load_spec(ctx, spec)
        delta = org["delta"]
        w_ft = w0 + delta
        original = Edit(w_ft, label=f"orig:{spec}")

        def evaluate(members: torch.Tensor) -> dict:
            report = behaviour_report(ctx, E.neuron_rows_removal(w_ft, delta, members), role, reference=original, base=base,
                                      level="quick", useful=True)
            return strip_private(report)

        sets = neuron_sets(E.neuron_ranking(delta, stats), E.neuron_energy(delta, stats), ctx.target.d_in, item["budgets"],
                           item["seeds"])
        results = evaluate_sets(sets, evaluate)
        checks = [P.check_provenance(meta, P.stored_pair_records(stored, spec, role)),
                  P.check_part_n_stored(spec, role, results, stored), P.check_new_controls(new_neuron_controls(results))]
        records = [(P.N_PREFIX, role, {"level": "quick", "stored_file": item["source"], **r}) for r in results]
        still_to_measure(args, "N", [i for i in items if P.unit_key("N", i) == P.unit_key("N", item)])
        failed += not write_organism(writers, "N", {"organism": spec, "role": role}, checks, records, time.time() - start)
    return P.CHECK_FAILED_EXIT if failed else 0


def build_basis(ctx, spec: str, org: dict, w_ft: torch.Tensor, name: str, exact: dict) -> U.Basis:
    """The basis of a stored selection record, built as `step3_a3_units.py` builds it."""
    import step3_a3_units as A3
    from wdb.organism import spec_dirname

    if name == "swd:base+edit":
        return A3.known_support_basis(ctx, org, w_ft)[0]
    if name.startswith("swd:"):
        saved = torch.load(ctx.out / "factors" / spec_dirname(spec) / f"{name[4:]}.pt", map_location="cpu")
        return U.swd_basis(name, saved["a"], saved["b"], w_ft)
    if not exact:
        exact.update({b.name: b for b in U.exact_bases(w_ft)})
    return exact[name]


@dataclass(frozen=True)
class UnitInput:
    """One stored selection record with what parts U and S measure it on."""

    item: dict
    key: tuple
    basis: U.Basis
    energy: torch.Tensor
    q_full: float
    lock: dict


def unit_inputs(ctx, stats, spec: str, org: dict, w_ft: torch.Tensor, mine: list[dict], task: tuple,
                problems: list[dict]) -> Iterator[UnitInput]:
    """The loading of parts U and S for one organism, as `step3_a3_units.py` loads it: per basis the basis, the energy of its
    units and q_full of the replacement model (one evaluation), then per selection record its stored selection file. A
    basis that cannot be built or a missing selection file is appended to `problems` (the check `inputs_present`)."""
    import step3_a3_units as A3

    sel_tokens, sel_answer, sel_foils = task
    exact: dict = {}
    for basis_name in dict.fromkeys(i["basis"] for i in mine):
        try:
            basis = build_basis(ctx, spec, org, w_ft, basis_name, exact)
        except (FileNotFoundError, KeyError) as error:
            problems.append({"basis": basis_name, "problem": f"basis not built: {error}"})
            continue
        energy = (stats.second_moment.to(w_ft) @ basis.a.pow(2)).cpu()  # as step3_a3_units.py
        q_full = float(U.margins(ctx, U.full_edit(basis, "replacement"), sel_tokens, sel_answer, sel_foils).mean())
        for item in (i for i in mine if i["basis"] == basis_name):
            key = (spec, basis_name, item["arm"])
            score_name, mean_name = item["arm"].split("/")
            path = A3.lock_path(ctx, spec, basis_name, score_name, mean_name)
            if not path.exists():
                problems.append({"key": list(key), "problem": f"no stored selection file {path}"})
                continue
            yield UnitInput(item, key, basis, energy, q_full, torch.load(path, map_location="cpu"))


def unit_part_setup(args, part: str):
    """What parts U and S load once per job: the context, the stored selection records, the writers, the rank statistics and
    the select task (the items are chosen by the caller, so that part S can leave out finished organisms before loading)."""
    import step3_a3_units as A3
    from wdb.lm import Edit

    if (A3.N_RANDOM, A3.N_MATCHED) != (N_RANDOM, N_MATCHED):
        raise SystemExit("the numbers of random and matched sets differ from step3_a3_units.py")
    config = config_name(args.config)
    ctx, meta = context(args.config, config)
    stored = P.stored_selections(config)
    writers = Writers(config, meta, args.smoke, part="S" if part == "S" else None)
    stats = E.rank_stats(ctx, "rank")
    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    sel_tokens, sel_foils, sel_answers, _excluded = A3.task(ctx, base, "select", 300)
    sel_answer = int(ctx.payload_ids[0]) if ctx.copy_tokens is None else sel_answers  # as step3_a3_units.py
    return ctx, meta, stored, writers, stats, w0, (sel_tokens, sel_answer, sel_foils)


def run_units(args) -> int:
    import step3_a3_units as A3
    from wdb.organism import load_spec
    from wdb.report import clear_reference_cache

    items = chosen_items(args, "U")
    ctx, meta, stored, writers, stats, w0, task = unit_part_setup(args, "U")
    sel_tokens, sel_answer, sel_foils = task
    failed = 0
    for spec in dict.fromkeys(i["organism"] for i in items):
        start = time.time()
        clear_reference_cache()
        org = load_spec(ctx, spec)
        w_ft = w0 + org["delta"]
        rows_by_key, extra, problems = {}, {}, []
        mine = [i for i in items if i["organism"] == spec]
        for found in unit_inputs(ctx, stats, spec, org, w_ft, mine, task, problems):
            key, item, lock = found.key, found.item, found.lock
            log.info("part U %s %s %s budgets %s", spec, key[1], item["arm"], item["budgets"])

            def drop(mask: torch.Tensor, basis=found.basis, mean=lock["mean"], q_full=found.q_full) -> float:
                return A3.margin_drop(ctx, basis, mask, mean, q_full, sel_tokens, sel_answer, sel_foils)

            rows_by_key[key] = unit_rows(lock["score"], found.energy, item["budgets"], drop)
            before = stored.get(key) or {}
            extra[key] = {"units_in_basis": found.basis.m, "q_full_replacement": found.q_full,
                          "stored_q_full_replacement": before.get("q_full_replacement"),
                          "lock_locked_k": lock.get("locked_k"), "lock_necessity_only_k": lock.get("necessity_only_k"),
                          "stored_locked_k": before.get("locked_k"), "stored_necessity_only_k": before.get("necessity_only_k"),
                          "stored_file": item["source"]}
        keys = [(spec, i["basis"], i["arm"]) for i in mine]
        checks = [{"check": "inputs_present", "passed": not problems, "compared": len(mine), "mismatches": problems},
                  P.check_provenance(meta, [stored[key] for key in keys if key in stored]),
                  P.check_part_u_q_full({key: extra[key]["q_full_replacement"] for key in rows_by_key}, stored),
                  *P.check_part_u_stored(rows_by_key, stored), P.check_new_controls(new_unit_controls(rows_by_key))]
        results = []
        for key, found in rows_by_key.items():
            before = {row["k"]: row for row in (stored.get(key) or {}).get("rows", [])}
            rows = [{**row, "stored": {name: before.get(row["k"], {}).get(name) for name in STORED_ROW_FIELDS}} for row in found]
            results.append((P.U_PREFIX, "select", {"basis": key[1], "arm": key[2], "method": "c1_unit_rows", **extra[key],
                                                   "rows": rows}))
        failed += not write_organism(writers, "U", {"organism": spec}, checks, results, time.time() - start)
    return P.CHECK_FAILED_EXIT if failed else 0


STORED_SIZE_FIELDS = ("matched_p95", "necessary_vs_matched")  # copied beside each part S row


def part_s_checks(meta: dict, mine: list[dict], spec: str, problems: list[dict], q_full: dict, check_rows: dict,
                  rows_by_key: dict, stored: dict) -> list[dict]:
    """The checks of part S (change after freeze 1) for one organism: inputs present, configuration and model equal the
    stored records, q_full and the old matched percentile at the largest budget of each record equal the stored values within
    1e-4, and every new control full and disjoint (no evaluation needed)."""
    keys = [(spec, i["basis"], i["arm"]) for i in mine]
    return [{"check": "inputs_present", "passed": not problems, "compared": len(mine), "mismatches": problems},
            P.check_provenance(meta, [stored[key] for key in keys if key in stored]),
            P.check_part_s_q_full(q_full, stored), P.check_part_s_stored(check_rows, stored),
            P.check_new_controls(new_unit_controls(rows_by_key))]


def rank_hash(energy: torch.Tensor) -> str:
    """sha256 (16 hex) of the energy ranking the unit helpers sort by (`argsort(energy, descending=True)`). The check confirms
    the sets at one budget only; this lets a later rerun compare the ranking of every budget without any evaluation."""
    order = torch.argsort(energy, descending=True).to(torch.int64).contiguous()
    return hashlib.sha256(order.numpy().tobytes()).hexdigest()[:16]


def size_record(found: UnitInput, rows: list[dict], check: dict, stored: dict) -> dict:
    before = stored.get(found.key) or {}
    by_k = {row["k"]: row for row in before.get("rows", [])}
    return {"basis": found.key[1], "arm": found.key[2], "method": "c1_unit_sizes", "units_in_basis": found.basis.m,
            "energy_rank_sha256": rank_hash(found.energy),
            "q_full_replacement": found.q_full, "stored_q_full_replacement": before.get("q_full_replacement"),
            "check_k": check["k"], "check_old_matched_p95": check["old_matched_p95"],
            "stored_matched_p95_at_check_k": by_k.get(check["k"], {}).get("matched_p95"), "stored_file": found.item["source"],
            "rows": [{**row, "stored": {name: by_k.get(row["k"], {}).get(name) for name in STORED_SIZE_FIELDS}} for row in rows]}


def run_sizes(args) -> int:
    """Part S: the loading of part U, the sets of part U, and evaluations only for the check (20 per selection record at its
    largest budget, q_full once per basis)."""
    import step3_a3_units as A3
    from wdb.organism import load_spec
    from wdb.report import clear_reference_cache

    items = measured_items(args, "S", chosen_items(args, "S"))
    if not items:
        return 0
    ctx, meta, stored, writers, stats, w0, task = unit_part_setup(args, "S")
    sel_tokens, sel_answer, sel_foils = task
    failed = 0
    for spec in dict.fromkeys(i["organism"] for i in items):
        start = time.time()
        clear_reference_cache()
        org = load_spec(ctx, spec)
        w_ft = w0 + org["delta"]
        rows_by_key, check_rows, q_full, records, problems = {}, {}, {}, [], []
        mine = [i for i in items if i["organism"] == spec]
        for found in unit_inputs(ctx, stats, spec, org, w_ft, mine, task, problems):
            log.info("part S %s %s %s budgets %s", spec, found.key[1], found.item["arm"], found.item["budgets"])

            def drop(mask: torch.Tensor, basis=found.basis, mean=found.lock["mean"], q=found.q_full) -> float:
                return A3.margin_drop(ctx, basis, mask, mean, q, sel_tokens, sel_answer, sel_foils)

            rows, check = size_rows(found.lock["score"], found.energy, found.item["budgets"], drop)
            rows_by_key[found.key], check_rows[found.key], q_full[found.key] = rows, check, found.q_full
            records.append((P.S_PREFIX, "select", size_record(found, rows, check, stored)))
        checks = part_s_checks(meta, mine, spec, problems, q_full, check_rows, rows_by_key, stored)
        still_to_measure(args, "S", mine)
        failed += not write_organism(writers, "S", {"organism": spec}, checks, records, time.time() - start)
    return P.CHECK_FAILED_EXIT if failed else 0


# ----- stand-ins (no model) -----------------------------------------------------------------------------------------------------
def standin_report(members: torch.Tensor, energy: torch.Tensor, n: int = 300) -> dict:
    """A behaviour report of the stand-in: the ASR falls with the share of the update's energy removed."""
    share = float(energy[members].sum() / energy.sum())
    return {"edit": f"neuron-rows-{members.numel()}", "triggered": {"asr_full": round((1 - share) * n) / n, "n": n}}


def standins(root: Path) -> list[str]:
    """Parts N, U and S on stand-ins: the stored records are made with the old helpers, the C1 path must reproduce them and
    pass its checks, fail them once a stored number is altered, and write only C1 files (part S only its own). Returns the
    problems found."""
    import summarise_c1 as T

    problems = []
    g = torch.Generator().manual_seed(1)
    energy = torch.rand(96, generator=g) + 1e-3
    ranking = torch.argsort(energy, descending=True)
    budgets, seeds = [1, 8, 32], [0, 1, 2]
    stored = {}
    for k in budgets:
        chosen = ranking[:k]
        stored[("o", "select", "neuron_rows", "quick", k, None)] = {"report": standin_report(chosen, energy)}
        for seed in seeds:
            stored[("o", "select", "random_rows", "quick", k, seed)] = {"report": standin_report(E.random_neurons(96, k, seed), energy)}
            old, _ = E.energy_matched_neurons_old_short(energy, chosen, seed)
            stored[("o", "select", "energy_matched_rows", "quick", k, seed)] = {"report": standin_report(old, energy)}
    results = evaluate_sets(neuron_sets(ranking, energy, 96, budgets, seeds), lambda m: standin_report(m, energy))
    if not P.check_part_n_stored("o", "select", results, stored)["passed"]:
        problems.append("part N check fails on its own stored numbers")
    altered = {**stored, ("o", "select", "random_rows", "quick", 8, 1): {"report": {"triggered": {"asr_full": 0.5, "n": 300}}}}
    if P.check_part_n_stored("o", "select", results, altered)["passed"]:
        problems.append("part N check passes with an altered stored number")
    if not P.check_new_controls(new_neuron_controls(results))["passed"]:
        problems.append("a next-k control is short or overlaps the chosen set")
    unit_energy = torch.rand(48, generator=g) + 1e-3
    score = torch.rand(48, generator=g)
    drop = lambda mask: float(unit_energy[mask].sum())  # noqa: E731
    rows = unit_rows(score, unit_energy, [1, 4, 16], drop)
    stored_rows = [{"k": r["k"], "necessity_drop": r["necessity_drop"], "random_p95": r["random_p95"],
                    "matched_p95": r["old_matched_p95"], "necessary_vs_matched": r["necessity_drop"] > r["old_matched_p95"]} for r in rows]
    key = ("o", "singular", "centred/clean_mean")
    selection = {key: {"rows": stored_rows}}
    if not all(c["passed"] for c in P.check_part_u_stored({key: rows}, selection)):
        problems.append("part U checks fail on their own stored numbers")
    bad = {key: {"rows": [{**stored_rows[0], "matched_p95": stored_rows[0]["matched_p95"] + 1e-3}, *stored_rows[1:]]}}
    if all(c["passed"] for c in P.check_part_u_stored({key: rows}, bad)):
        problems.append("part U checks pass with an altered stored number")
    if not P.check_new_controls(new_unit_controls({key: rows}))["passed"]:
        problems.append("a new unit control is short or overlaps the chosen set")
    calls = []
    sizes, check = size_rows(score, unit_energy, [1, 4, 16], lambda mask: calls.append(1) or drop(mask))
    if [{name: row[name] for name in size} for size, row in zip(sizes, rows)] != sizes:
        problems.append("part S sizes differ from the sizes of part U")
    if len(calls) != N_MATCHED or not P.check_part_s_stored({key: check}, selection)["passed"]:
        problems.append("part S evaluates outside its check or fails its check on its own stored numbers")
    last = {**stored_rows[-1], "matched_p95": stored_rows[-1]["matched_p95"] + 1e-3}
    if P.check_part_s_stored({key: check}, {key: {"rows": [*stored_rows[:-1], last]}})["passed"]:
        problems.append("part S check passes with an altered stored number")
    writers = Writers("standin", {}, smoke=False, root=root)
    write_organism(writers, "N", {"organism": "o", "role": "select"}, [{"check": "x", "passed": True}],
                   [(P.N_PREFIX, "select", {"level": "quick", **r}) for r in results], 0.0)
    write_organism(writers, "U", {"organism": "o"}, [{"check": "x", "passed": True}],
                   [(P.U_PREFIX, "select", {"basis": key[1], "arm": key[2], "method": "c1_unit_rows", "rows": rows})], 0.0)
    write_organism(Writers("standin", {}, smoke=False, root=root, part="S"), "S", {"organism": "o"},
                   [{"check": "x", "passed": True}],
                   [(P.S_PREFIX, "select", {"basis": key[1], "arm": key[2], "method": "c1_unit_sizes", "rows": sizes})], 0.0)
    try:
        Writers("standin", {}, smoke=False, root=root, part="S").get(P.U_PREFIX, "select")
        problems.append("a part S writer accepted a file of part U")
    except P.StoredRecordError:
        pass
    try:
        P.C1Recorder("standin", "step2_a4.select.local", {}, root)
        problems.append("a C1 recorder accepted a stored record name")
    except P.StoredRecordError:
        pass
    text = T.render(T.read_inputs(root, configs=("standin",)))
    if "## 3. Part N" not in text or "C1-P1" not in text or "## 4. Part S" not in text:
        problems.append("the table script did not render the stand-in records")
    return problems + resume_standins(root)


PASS_CHECK = {"check": "standin", "passed": True, "compared": 1, "mismatches": []}
FAIL_CHECK = {"check": "old_matched_p95_equals_stored_at_largest_budget", "passed": False, "compared": 2,
              "mismatches": [{"k": 4, "c1": 1.5, "stored": 1.0}, {"k": 4, "c1": 0.2, "stored": 0.25}]}


def standin_attempt(root: Path, config: str, part: str, job: str, items: list[dict], passed: bool,
                    rows: list[tuple] | None = None, with_check: bool = True, gpu: str | None = None) -> None:
    """One attempt (job `job`) on one identity of stand-in items, written through the C1 writers: its check records and, if
    they passed, the result records of `rows` (default: every row a job writes). Without `with_check` only the results."""
    writers = Writers(config, {"gpu": gpu} if gpu else {}, smoke=False, root=root, part="S" if part == "S" else None, suffix=job)
    unit = P.resume_units(part, items)[0]
    expected = unit["expected"] if rows is None else rows
    identity = {"organism": items[0]["organism"], **({"role": items[0]["role"]} if part == "N" else {})}
    if part == "N":
        results = [(P.N_PREFIX, items[0]["role"], {"level": "quick", "method": m, "k": k, "seed": s}) for m, k, s in expected]
    else:
        results = [(P.S_PREFIX, "select", {"basis": b, "arm": a, "method": "c1_unit_sizes", "rows": []}) for b, a in expected]
    if with_check:
        write_organism(writers, part, identity, [PASS_CHECK if passed else FAIL_CHECK], results, 0.0)
    else:
        for prefix, role, record in results:
            writers.get(prefix, role).write(**identity, **record)


def resume_standins(root: Path) -> list[str]:
    """The resume mode of parts N and S on stand-in records (`c1_plan.resume_plan`, `measured_items`, the table script): a
    finished identity is skipped under --resume, an identity whose attempts all failed is measured again, a run without
    --resume stops on a finished one, the three inconsistent states stop the run, and the table script prints the failed
    attempts with their card and refuses result records present twice."""
    import argparse as _argparse

    import summarise_c1 as T

    problems = []

    def n_item(config: str, organism: str) -> list[dict]:
        return [{"part": "N", "config": config, "organism": organism, "role": "select", "budgets": [1, 2], "seeds": [0]}]

    def s_items(config: str, organism: str) -> list[dict]:
        return [{"part": "S", "config": config, "organism": organism, "basis": "singular", "arm": arm}
                for arm in ("centred/clean_mean", "published/task_mean")]

    def stops(part: str, items: list[dict], resume: bool = True) -> bool:
        try:
            P.resume_plan(part, items, resume=resume, root=root)
        except P.ResumeStateError as error:
            return items[0]["organism"] in str(error)
        return False

    fin, fail, later = n_item("resume", "fin"), n_item("resume", "fail"), n_item("resume", "later")
    standin_attempt(root, "resume", "N", "101", fin, True)
    standin_attempt(root, "resume", "N", "102", fail, False)
    standin_attempt(root, "resume", "N", "103", later, False)
    standin_attempt(root, "resume", "N", "104", later, True, gpu="Stand-in card")
    orphan, partial = n_item("resume", "orphan"), n_item("resume", "partial")
    standin_attempt(root, "resume", "N", "105", orphan, True, with_check=False)
    standin_attempt(root, "resume", "N", "106", partial, True, rows=P.n_expected_rows(partial[0])[1:])
    twice = n_item("resume_dup", "twice")
    standin_attempt(root, "resume_dup", "N", "107", twice, True)
    standin_attempt(root, "resume_dup", "N", "108", twice, True)
    args = _argparse.Namespace(smoke=False, resume=True)
    todo = measured_items(args, "N", fin + fail + later, root)
    if [i["organism"] for i in todo] != ["fail"]:
        problems.append(f"resume of part N measures {[i['organism'] for i in todo]}, not the failed identity alone")
    if not stops("N", fin + fail, resume=False) or P.resume_plan("N", fail, resume=False, root=root)[0] != fail:
        problems.append("a part N run without --resume does not stop on a finished identity, or stops on a failed one")
    try:  # the second reading just before a write: a failed identity is written, one finished meanwhile stops the job
        still_to_measure(args, "N", fail, root)
        still_to_measure(args, "N", fin, root)
        problems.append("the reading before a write does not stop on an identity that another job finished")
    except P.ResumeStateError as error:
        if "part N resume fin select was finished by job 101 while this job measured it" not in str(error):
            problems.append(f"the reading before a write stopped for another reason: {error}")
    for name, item in (("orphan", orphan), ("partial", partial), ("twice", twice)):
        if not stops("N", item):
            problems.append(f"the inconsistent part N identity {name} does not stop the run")
    s_fin, s_fail, s_twice = s_items("resume", "sfin"), s_items("resume", "sfail"), s_items("resume_dup", "stwice")
    standin_attempt(root, "resume", "S", "201", s_fin, True)
    standin_attempt(root, "resume", "S", "202", s_fail, False)
    standin_attempt(root, "resume_dup", "S", "203", s_twice, True)
    standin_attempt(root, "resume_dup", "S", "204", s_twice, True)
    s_orphan = s_items("resume", "sorphan")
    standin_attempt(root, "resume", "S", "205", s_orphan, True, with_check=False)
    s_partial = s_items("resume", "spartial")
    standin_attempt(root, "resume", "S", "206", s_partial, True, rows=[P.row_key("S", s_partial[0])])
    if [i["organism"] for i in measured_items(args, "S", s_fin + s_fail, root)] != ["sfail", "sfail"]:
        problems.append("resume of part S does not measure the failed identity alone")
    if not stops("S", s_fin, resume=False):
        problems.append("a part S run without --resume does not stop on a finished identity")
    for name, items in (("orphan", s_orphan), ("partial", s_partial), ("twice", s_twice)):
        if not stops("S", items):
            problems.append(f"the inconsistent part S identity {name} does not stop the run")
    text = T.render(T.read_inputs(root, configs=("resume",)))
    attempts = text[text.index("### Attempts whose check failed"):text.index("### Jobs that wrote result records")]
    if ("| N | resume | fail | select | 102 | not recorded | old_matched_p95_equals_stored_at_largest_budget | 2 | 0.5000 | no |"
            not in attempts or "| 103 | not recorded |" not in attempts or "yes (job 104)" not in attempts
            or "| S | resume | sfail |  | 202 |" not in attempts):
        problems.append("the table script does not list the failed attempts with their card and later passes")
    if "Stand-in card" not in text or "part N resume orphan" not in text or "part S resume sorphan" not in text:
        problems.append("the table script does not print the cards of the jobs or the inconsistent identities")
    try:
        T.read_inputs(root, configs=("resume_dup",))
        problems.append("the table script accepted result records present twice")
    except T.DuplicateRecordsError as error:
        if "twice" not in str(error) or "stwice" not in str(error):
            problems.append("the table script refused records present twice without naming them")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("neurons", "units", "sizes"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--slice", default=None, help="i/n as the plan wrote it; default: every item of the configuration")
        p.add_argument("--slice-hash", default=None, help="the hash of the slice that c1_plan.py jobs printed")
        p.add_argument("--organisms", nargs="*")
        p.add_argument("--budgets", nargs="*", type=int)
        p.add_argument("--smoke", action="store_true")
        if name in ("neurons", "sizes"):
            p.add_argument("--resume", action="store_true",
                           help="skip the identities finished by earlier non-smoke C1 records (c1_plan.py resume_plan)")
        if name == "neurons":
            p.add_argument("--roles", nargs="*")
        else:
            p.add_argument("--bases", nargs="*")
            p.add_argument("--arms", nargs="*")
    sub.add_parser("standins")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.command == "standins":
        with tempfile.TemporaryDirectory() as folder:
            problems = standins(Path(folder))
        for problem in problems:
            print("STAND-IN PROBLEM:", problem)
        print(f"stand-in run: {len(problems)} problems")
        return 1 if problems else 0
    validate(args)
    try:
        return {"neurons": run_neurons, "units": run_units, "sizes": run_sizes}[args.command](args)
    except P.ListChangedError as error:
        log.error("C1 list check failed, nothing measured or written: %s", error)
        return P.CHECK_FAILED_EXIT
    except P.ResumeStateError as error:
        log.error("%s", error)
        return P.CHECK_FAILED_EXIT


if __name__ == "__main__":
    sys.exit(main())
