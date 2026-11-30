"""Stage 11 part D (`protocols/stage11-vpd-cross-evaluations.md`, version 1.0, section 3): a weight test for the SWD and
singular unit sets of Stage 8b, one changed matrix m at a time, the other three changes whole.

Sets: for every basis (SWD clean-16, singular) and ranking (payload/position, first/position, payload/global) of Stage 8b,
the ranked sets at 16 and 64 units, at the smallest budget necessary alone and at the rule B lock (the locks of the stored
selection records), rebuilt from the stored score files (the top k of the scores). Edits in m:
- E1 (SWD only): the summed difference of the set's units between the organism's fit and the clean matrix's fit made with
  the same solver, Gram and start (scripts/stage11_base_fits.py), matched by index;
- E2 (SWD and singular): the least-squares projection of dW onto the span of the set's rank-one unit products.
Revert (the organism with m minus the edit) and base-plus (m at the clean matrix plus the edit), on the select prompts for
every set, the ceiling (all units of m) and 20 random sets of each count drawn uniformly from the basis; on the dev
prompts for the ranked sets and the ceilings.

Checks first: the fit file has the sha256 of its stage11_base_fits record and that record passed (refit of the organism's
matrix equal to the stored fit); the organism and the clean model reproduce the Stage 8 W3 reference records of A-trig on
select and dev; every lock and score file is found. A failed check exits with code 3 before any record is written.

Usage (Stage 8 environment, from ~/wdb/stage8, after scripts/stage11_base_fits.py; cluster/stage11_unit.sbatch weights):
  python scripts/unit_weight_tests.py --matrix h.0.mlp.down_proj [--root ~/wdb] [--out DIR] [--device cuda]
Output (default <root>/stage8/outputs/stage11/units/L<i>/): config.json, checks.json, records.jsonl.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage11_repo import use_repo  # noqa: E402

use_repo()
import stage11_conditions as C  # noqa: E402
import stage11_edits as E  # noqa: E402
import weight_tests as W8  # noqa: E402
import weight_tests11 as W11  # noqa: E402
from wdb8 import core, prompts, wtests  # noqa: E402
from wdb8.cirun import Output  # noqa: E402

CHECK_FAILED_EXIT = 3
RECORDS = "records.jsonl"
ROLES = ("select", "dev")
REFERENCE_ARM = "A-trig"  # the W3 records whose organism and clean model the references must reproduce
log = logging.getLogger("stage11.units")


class CheckFailed(RuntimeError):
    """A check of protocol section 4 failed."""


@dataclass(frozen=True)
class Options:
    matrix: str
    n_random: int = C.N_RANDOM
    select_prompts: int = C.SELECT_PROMPTS
    n_sequences: int = C.N_SEQUENCES
    batch: int = 64


@dataclass(frozen=True)
class Expected:
    organism_sha256: str
    changed: tuple[str, ...]
    prompt_sha256: dict


@dataclass(frozen=True)
class UnitSet:
    basis: str
    ranking: str
    k: int
    labels: tuple[str, ...]
    index: torch.Tensor


# ----- stored Stage 8b records and the rebuilt sets --------------------------------------------------------------------
def jsonl(pattern: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        if ".smoke." in path:
            continue
        rows.extend(json.loads(line) for line in Path(path).read_text().splitlines() if line.strip())
    return rows


def selection_locks(stage8b: Path) -> dict:
    """(basis, ranking) -> the locks of the last stored selection record (Stage 8b, audit_position_reference)."""
    found = {}
    for row in jsonl(str(stage8b / "records" / "audit_position_reference.*.jsonl")):
        if row.get("method") == "selection" and row.get("organism") == C.ORGANISM_SPEC:
            found[(row["basis"], row["ranking"])] = {label: row.get(f"locked_{label}") for label in C.UNIT_LOCKS}
    return found


def score_file(stage8b: Path, basis: str) -> Path:
    return stage8b / "audit_scores" / C.ORGANISM_DIR / C.UNIT_SCORE_FILES[basis]


def top_units(scores: torch.Tensor, k: int) -> torch.Tensor:
    """The units of wdb.units.top_mask(scores, k), as sorted indices."""
    if not 0 < k <= scores.numel():
        raise ValueError(f"a set of {k} units of {scores.numel()}")
    return torch.sort(torch.topk(scores.float(), k).indices).values


def unit_sets(stage8b: Path) -> tuple[list[UnitSet], dict, list[str]]:
    """The ranked sets of part D for one matrix, the score files' sha256, and what is missing."""
    locks = selection_locks(stage8b)
    sets, files, failures = [], {}, []
    for basis in C.UNIT_BASES:
        path = score_file(stage8b, basis)
        if not path.is_file():
            failures.append(f"no score file {path}")
            continue
        files[basis] = {"file": str(path), "sha256": core.sha256_file(path)}
        scores = torch.load(path, map_location="cpu", weights_only=True)["scores"]
        for ranking in C.UNIT_RANKINGS:
            if (basis, ranking) not in locks:
                failures.append(f"no stored selection record of {basis} {ranking} in {stage8b}")
                continue
            for k, labels in C.unit_set_budgets(locks[(basis, ranking)]):
                sets.append(UnitSet(basis, ranking, k, tuple(labels), top_units(scores[ranking], k)))
    return sets, files, failures


def load_fits(paths: C.Paths, matrix: str) -> tuple[dict, dict]:
    """The fits file of stage11_base_fits.py and its last record; the file's sha256 must be the record's."""
    records = [r for r in jsonl(str(paths.units / "records" / "base_fits.*.jsonl")) if r.get("matrix") == matrix]
    if not records:
        raise CheckFailed(f"no stage11_base_fits record of {matrix}: run scripts/stage11_base_fits.py first")
    record = records[-1]
    if not record.get("passed"):
        raise CheckFailed(f"the last stage11_base_fits record of {matrix} did not pass: {record.get('failures')}")
    path = paths.fit_file(matrix)
    try:
        fits = core.load_torch_file(path, record["file_sha256"])
    except (ValueError, FileNotFoundError) as error:
        raise CheckFailed(f"fits of {matrix}: {error}") from error
    return fits, record


# ----- edits ---------------------------------------------------------------------------------------------------------
def basis_factors(fits: dict, basis: str) -> dict:
    return fits["organism"] if basis == "swd:clean-16" else fits["singular"]


def unit_edit(fits: dict, basis: str, edit: str, index: torch.Tensor, dW: torch.Tensor) -> tuple[torch.Tensor, dict]:
    if edit == "E1":
        if basis != "swd:clean-16":
            raise ValueError("E1 is defined for the SWD basis only")
        value = E.e1_edit(fits["organism"], fits["clean"], index)
        return value, {"edit_norm": float(value.norm())}
    if edit == "E2":
        factors = basis_factors(fits, basis)
        value, info = E.e2_edit(*E.unit_products(factors["a"], factors["b"], index), dW)
        return value, {"projection": info, "edit_norm": float(value.norm())}  # nested: info's k is the unit count
    raise ValueError(f"unknown edit {edit!r}")


# ----- the job -------------------------------------------------------------------------------------------------------
def key_of(role, basis, edit, kind_of_set, ranking, k, draw, kind) -> tuple:
    return (role, basis, edit, kind_of_set, ranking, None if k is None else str(k), draw, kind)


def run(options: Options, paths: C.Paths, expected: Expected, released: dict, clean_state: dict, model_config: dict,
        device, out_dir, commit: str | None, files: dict | None = None) -> dict:
    matrix = options.matrix
    key = f"{matrix}.weight"
    try:
        organism_state = core.load_state_file(paths.organism, expected.organism_sha256)
        core.compare_states(clean_state, organism_state, tuple(f"{n}.weight" for n in expected.changed))
    except (ValueError, FileNotFoundError) as error:
        raise CheckFailed(f"organism: {error}") from error
    fits, fit_record = load_fits(paths, matrix)
    to = {n: {k: v.to(device) for k, v in fits[n].items()} for n in ("organism", "clean", "singular")}
    dW = (organism_state[key].double() - clean_state[key].double()).to(device)
    for name, factors in to.items():
        if factors["a"].shape[0] != dW.shape[1] or factors["b"].shape[1] != dW.shape[0]:
            raise CheckFailed(f"the {name} factors have shapes {tuple(factors['a'].shape)} and {tuple(factors['b'].shape)}, "
                              f"which do not fit the matrix {tuple(dW.shape)} in the [d_in, m] / [m, d_out] layout")
    sets, score_files, failures = unit_sets(paths.stage8b(matrix))
    vocab = model_config["vocab_size"]
    prompt_sets = {role: prompts.load_prompt_file(paths.prompts(role), expected.prompt_sha256[role], vocab) for role in ROLES}
    ep = {"select": wtests.EvalPrompts.of(prompt_sets["select"], options.select_prompts, options.n_sequences),
          "dev": wtests.EvalPrompts.of(prompt_sets["dev"], None, options.n_sequences)}
    names = sorted(released)
    matrices = lambda state: {f"{n}.weight": state[f"{n}.weight"].to(device) for n in names}  # noqa: E731
    organism, clean = matrices(organism_state), matrices(clean_state)
    reference = W8.build_target(model_config, organism_state, device)
    work = W8.build_target(model_config, clean_state, device)
    ref_gen = {role: wtests.reference_gen_logp(reference, ep[role], device, options.batch) for role in ROLES}
    base = {**C.record_base(commit), "part": "D", "matrix": matrix}
    config = {**base, "options": asdict(options), "expected": asdict(expected), "fits": fit_record.get("file_sha256"),
              "score_files": score_files, "input_files": files, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    out = Output(out_dir, config, device)
    done = {tuple(r["key"]): r for r in out.records(RECORDS)}

    def measure(role: str, state: dict) -> dict:
        wtests.apply_matrices(work, state, names)
        return wtests.evaluate(work, reference, ep[role], ref_gen[role], device, options.batch)

    w3 = {role: {(r["set"]): r for r in jsonl(str(paths.w3_dir(REFERENCE_ARM, role) / "records.jsonl"))
                 if r.get("set") in ("organism", "clean")} for role in ROLES}
    references = {}
    for role in ROLES:
        for label, state in (("organism", organism), ("clean", clean)):
            references[(role, label)] = measure(role, state)
            failures += W11.same_outcome(f"{label} on {role}", references[(role, label)], w3[role].get(label))
    out.write("checks.json", {**base, "fit_record": fit_record, "failures": failures, "passed": not failures,
                              "references": {f"{l} on {r}": v for (r, l), v in references.items()}})
    if failures:
        raise CheckFailed("; ".join(failures))

    def write(k: tuple, fields: dict, metrics: dict | None) -> None:
        role, basis, edit, kind_of_set, ranking, budget, draw, kind = k
        record = {**base, **fields, **(metrics or {}), "key": list(k), "role": role, "basis": basis, "edit": edit,
                  "set": kind_of_set, "ranking": ranking, "k": budget, "draw": draw, "kind": kind}  # the key fields last
        out.append(RECORDS, record)
        done[k] = record

    for (role, label), found in references.items():
        k = key_of(role, None, None, "reference", None, label, None, None)
        if k not in done:
            write(k, {}, found)

    def evaluate(roles, basis, edit, kind_of_set, ranking, k, draw, index, fields) -> None:
        keys = [(key_of(role, basis, edit, kind_of_set, ranking, k, draw, kind), role, kind) for role in roles for kind in C.KINDS]
        if all(kk in done for kk, _, _ in keys):
            return
        value, info = unit_edit(to, basis, edit, index.to(device), dW)
        for kk, role, kind in keys:
            if kk not in done:
                state = E.within_state(kind, organism, clean, matrix, value)
                write(kk, {"units": [int(i) for i in index.tolist()], "n_units": int(index.numel()), **info, **fields},
                      measure(role, state))

    out.meter.start("units")
    for basis in C.UNIT_BASES:
        size = int(basis_factors(to, basis)["a"].shape[1])
        for edit in C.UNIT_EDITS[basis]:
            evaluate(ROLES, basis, edit, "ceiling", None, "all", None, torch.arange(size), {})
        counts = sorted({s.k for s in sets if s.basis == basis})
        for s in (s for s in sets if s.basis == basis):
            for edit in C.UNIT_EDITS[basis]:
                evaluate(ROLES, basis, edit, "ranked", s.ranking, s.k, None, s.index, {"labels": list(s.labels)})
        for count in counts:
            drawn = E.uniform_random_sets("units", size, count, options.n_random, lambda d, c=count: C.unit_random_seed(c, d))
            for draw, chosen in enumerate(drawn):
                for edit in C.UNIT_EDITS[basis]:
                    evaluate(("select",), basis, edit, "random", None, count, draw, chosen["units"], {})
    return {"records": len(done), "out": str(out.folder), "sets": len(sets)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", required=True, choices=C.CHANGED)
    parser.add_argument("--root", default=str(Path.home() / "wdb"))
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("no CUDA device")
    commit = core.read_commit()
    if commit is None:
        sys.exit("no COMMIT file in the Stage 8 deployment: the records would name no commit")
    paths = C.Paths(Path(args.root))
    released, clean_state, model_config = W8.load_released()
    expected = Expected(C.ORGANISM_SHA256, C.CHANGED, dict(C.PROMPT_SHA256))
    out = Path(args.out) if args.out else C.unit_weights_out(paths, args.matrix)
    try:
        summary = run(Options(args.matrix, batch=args.batch), paths, expected, released, clean_state, model_config,
                      args.device, out, commit, core.input_file_hashes())
    except CheckFailed as error:
        log.error("a check failed, no record was written: %s", error)
        sys.exit(CHECK_FAILED_EXIT)
    log.info("%d records for %d ranked sets in %s", summary["records"], summary["sets"], summary["out"])


if __name__ == "__main__":
    main()
