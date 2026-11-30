"""Stage 14 part S (`protocols/stage14-second-seed-trigger-pair.md`, version 1.0, sections 3 and 4): the spread between
the two seeds at step 10,000.

S1, agreement of pair s0 and pair s1 piece by piece (new code, float64 on the CPU from the factors). For a piece c of
a changed matrix, N_c of a pair is outer(Ua[c], Va[:, c]) - outer(Uc[c], Vc[:, c]) with (Ua, Va) the arm's factors and
(Uc, Vc) the control's, in the difference form of wdb8.weights (dU = Ua - Uc, dV = Va - Vc): N_c = outer(dU[c], Va[:, c])
+ outer(Uc[c], dV[:, c]). Since <outer(a, b), outer(x, y)> = (a.x)(b.y), the inner product of N_c of two pairs is four
products of factor dot products, and no piece is materialised. Per changed matrix: the cosine of every piece; a piece
whose squared norm of N_c is exactly 0 in either pair is left out of the medians and counted; the median over all
pieces and over the 128 pieces of that matrix with the largest norm of N_c in pair s0; the summed squared norm of N_c
in both pairs. Pooled over the four changed matrices: the overlap of the top 16, 64, 128, 256 and 1,024 pieces of
ranking (b) (norm of N_c) and of ranking (c4) (the CI contrast of the arm of each pair, restricted to the changed
matrices) between the pairs. Checks: S1 of pair s0 against itself gives cosine 1 (within 1e-9) and overlap 1; the
summed squared norms of each pair equal its Stage 8 W2 record (n_sq_total, relative difference at most 1e-9).

S2 and S3, the pooled test of Stage 8 W3 (wdb8.wtests: revert on the organism, base-plus on the clean model) with
ranking (b) of another movement: S2 the null movement CL-trig-s1 minus CL-trig-s0 (pairing null_controls), S3
A-trig-s1 minus CL-trig-s0 and S3b A-trig-s0 minus CL-trig-s1 (pairing other_seed_control). Budgets 1 to 1,024, family
D of 20 sets by the Stage 8 draw (wtests.plan_sets, seed 0), the three ceilings, on the first 300 select prompts; then
on the 1,000 dev prompts at 16, 64 (and 1,024 in S2) and the budgets decided on select (the smallest budget of each
of necessary, sufficient, specific and all four by summarise_stage8_w3, the Stage 8 rule), with the ceilings. A
fixed dev budget enters only when it is among the select budgets (smoke runs take fewer). Checks first, before any
record: the code that writes the S records (folder_sets, reference_records and evaluate_sets, the three functions
run_folder calls, with the job's options), given A-trig-s0 and CL-trig-s0 (pairing stage8), reproduces the Stage 8
W3 records of pair s0: the organism and the clean model on select and dev; on select, at 64, 128 and 256, the planned
sets of ranking (b) are the Stage 8 sets piece by piece (the ranked set and each set of family D the job draws), and
the ranked sets of both kinds reproduce their outcomes (the same prompt and sequence counts, ASR equal as counts,
summed payload log-probability within 1e-3); in S2, reverting all pieces of the changed matrices of the null movement
leaves an ASR within 0.01 of the organism's on select. The records are W3 folders (config.json, records.jsonl) that
summarise_stage8_w3.read_folder reads, below outputs/stage14/spread/<test>/. A W3 folder of part S continues only
with the same configuration, commit and card included (W3Writer); after a redeploy a test starts in a new folder.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import torch

from stage11_repo import use_repo

use_repo()
import stage11_edits as E  # noqa: E402
import stage14_conditions as C  # noqa: E402
import stage14_gates as G  # noqa: E402
import summarise_stage8_w3 as W3  # noqa: E402
import weight_tests as W8  # noqa: E402
from rules import at_most  # noqa: E402
from weight_tests11 import Expected  # noqa: E402
from wdb8 import core, pieces_files, prompts, weights, wtests  # noqa: E402

SELF_COSINE_LIMIT = 1e-9
W2_RELATIVE_LIMIT = 1e-9
LP_LIMIT = 1e-3
RECORDS = "records.jsonl"
CHECKS = "checks.json"


class CheckFailed(RuntimeError):
    """A check of protocol section 4 failed."""


def registry_expected() -> Expected:
    return Expected(C.ORGANISM_SHA256, C.CHANGED, dict(C.PROMPT_SHA256))


# ----- loading -------------------------------------------------------------------------------------------------------
def pieces_path(paths: C.Paths, label: str) -> tuple[Path, str]:
    record = G.ckpt_record(paths, label, C.WEIGHT_STEP)
    return paths.run_dir(label) / record["pieces_file"], record["pieces_sha256"]


def load_pair(paths: C.Paths, pair: C.Pair, released: dict, expected: Expected, device="cpu") -> tuple[dict, dict]:
    """name -> (first's (U, V), second's (U, V)) of a pair, admitted by its pairing mode; and the file records."""
    first_path, first_sha = pieces_path(paths, pair.first)
    second_path, second_sha = pieces_path(paths, pair.second)
    first, first_source = pieces_files.load_pieces(first_path, first_sha, released, "pieces")
    second, second_source = pieces_files.load_pieces(second_path, second_sha, released, "control")
    pieces_files.check_pair(first_source, second_source, expected.organism_sha256, mode=pair.pairing)
    to = lambda p: tuple(t.to(device) for t in p)  # noqa: E731
    return {n: (to(first[n]), to(second[n])) for n in released}, {"pieces": first_source.record(),
                                                                   "control": second_source.record()}


def load_c4_order(paths: C.Paths, label: str, module_to_c: dict, changed) -> list:
    path, sha = G.ranking_c(paths, label)
    external = wtests.check_external_scores(core.load_torch_file(path, sha), module_to_c)
    return E.order_of(*E.c4_scores(external, changed))


# ----- S1 ------------------------------------------------------------------------------------------------------------
def movement_inner_pairs(first: tuple, second: tuple) -> torch.Tensor:
    """<N_c of movement 1, N_c of movement 2> of every piece of one matrix; a movement is ((Ua, Va), (Uc, Vc))."""
    dU0, Va0, Uc0, dV0 = weights._difference(*first[0], *first[1])
    dU1, Va1, Uc1, dV1 = weights._difference(*second[0], *second[1])
    return ((dU0 * dU1).sum(1) * (Va0 * Va1).sum(0) + (dU0 * Uc1).sum(1) * (Va0 * dV1).sum(0)
            + (Uc0 * dU1).sum(1) * (dV0 * Va1).sum(0) + (Uc0 * Uc1).sum(1) * (dV0 * dV1).sum(0))


def matrix_agreement(first: tuple, second: tuple, largest: int = C.S1_LARGEST) -> dict:
    """Cosines of one matrix (see the module docstring), with the zero pieces counted and left out."""
    sq0 = weights.movement_sq_norms(*first[0], *first[1])
    sq1 = weights.movement_sq_norms(*second[0], *second[1])
    inner = movement_inner_pairs(first, second)
    nonzero = (sq0 > 0) & (sq1 > 0)
    cosine = torch.where(nonzero, inner / torch.sqrt(sq0 * sq1).clamp_min(torch.finfo(torch.float64).tiny),
                         torch.zeros_like(inner))
    top = weights._top(sq0, largest)
    top_nonzero = top[nonzero[top]]
    values = cosine[nonzero].tolist()
    top_values = cosine[top_nonzero].tolist()
    return {"n_pieces": int(len(sq0)), "n_zero": int((~nonzero).sum()), "n_zero_top": int(len(top) - len(top_nonzero)),
            "n_top": int(len(top)), "cosine_median_all": statistics.median(values) if values else None,
            "cosine_median_top": statistics.median(top_values) if top_values else None,
            "cosine_min": min(values) if values else None, "cosine_max": max(values) if values else None,
            "sum_sq_first": float(sq0.sum()), "sum_sq_second": float(sq1.sum()),
            "sum_sq_ratio": float(sq1.sum()) / float(sq0.sum()) if float(sq0.sum()) > 0 else None}


def top_overlap(order0: list, order1: list, budgets=C.S1_TOP) -> dict:
    """str(k) -> the count and share of the top k pieces of one order that are among the top k of the other. The
    share is over the size of the top set, k, or the number of ranked pieces where there are fewer (a toy model; the
    four changed matrices hold 14,336)."""
    out = {}
    for k in budgets:
        size = min(k, len(order0), len(order1))
        count = len(set(order0[:size]) & set(order1[:size]))
        out[str(k)] = {"count": count, "size": size, "share": count / size}
    return out


def ranking_b_order(movements: dict, changed) -> list:
    return weights.pooled_order({n: weights.ranking_b(*movements[n]) for n in sorted(changed)})


def agreement(movements0: dict, movements1: dict, c4_orders: tuple[list, list], changed) -> dict:
    """S1 of two movements: per changed matrix, and the overlaps of rankings (b) and (c4)."""
    per_matrix = {n: matrix_agreement(movements0[n], movements1[n]) for n in changed}
    overlaps = {"b": top_overlap(ranking_b_order(movements0, changed), ranking_b_order(movements1, changed)),
                "c4": top_overlap(*c4_orders)}
    return {"per_matrix": per_matrix, "overlap": overlaps}


def self_failures(found: dict) -> list[str]:
    """S1 of pair s0 against itself: cosine 1 and overlap 1."""
    out = []
    for name, row in found["per_matrix"].items():
        for key in ("cosine_min", "cosine_max"):
            if row[key] is None or not abs(row[key] - 1.0) <= SELF_COSINE_LIMIT:
                out.append(f"pair s0 against itself, {name}: {key} {row[key]}, not 1")
    for ranking, table in found["overlap"].items():
        out += [f"pair s0 against itself, ranking ({ranking}) top {k}: share {v['share']}" for k, v in table.items()
                if v["share"] != 1.0]
    return out


def w2_failures(found: dict, w12: dict | None, label: str, which: str) -> list[str]:
    """The summed squared norms of a pair against its W2 record (wdb8.weights.w2_matrix, n_sq_total)."""
    if w12 is None or "w2" not in w12:
        return [f"no W2 record of {label}"]
    out = []
    for name, row in found["per_matrix"].items():
        stored = w12["w2"][name]["n_sq_total"]
        gap = abs(row[which] - stored) / max(abs(stored), 1e-300)
        if not gap <= W2_RELATIVE_LIMIT:
            out.append(f"{label} {name}: summed squared norm {row[which]:.12g}, the W2 record {stored:.12g}")
    return out


def write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.replace(path)


def run_s1(paths: C.Paths, released: dict, expected: Expected, out_dir: Path, commit: str) -> dict:
    """S1 (see the module docstring); s1.json is written only when the checks pass."""
    out_dir = paths.check_output(Path(out_dir))
    pair0, pair1 = C.PAIRS["s0"], C.PAIRS["s1"]
    changed = tuple(expected.changed)
    movements0, files0 = load_pair(paths, pair0, released, expected)
    movements1, files1 = load_pair(paths, pair1, released, expected)
    module_to_c = {n: U.shape[0] for n, (U, _) in released.items()}
    c4 = (load_c4_order(paths, pair0.first, module_to_c, changed), load_c4_order(paths, pair1.first, module_to_c, changed))
    self_check = agreement(movements0, movements0, (c4[0], c4[0]), changed)
    found = agreement(movements0, movements1, c4, changed)
    failures = self_failures(self_check)
    failures += w2_failures(found, G.read_json(paths.w12_file(pair0.first)), pair0.first, "sum_sq_first")
    failures += w2_failures(found, G.read_json(paths.w12_file(pair1.first)), pair1.first, "sum_sq_second")
    base = {**C.record_base(commit), "part": "S", "test": "S1", "pairs": [pair0.tag, pair1.tag]}
    files = {"s0": files0, "s1": files1}
    write_json(out_dir / CHECKS, {**base, "self": self_check, "files": files, "failures": failures, "passed": not failures})
    if failures:
        raise CheckFailed("; ".join(failures))
    record = {**base, "checks": {"passed": True, "failures": []}, "files": files, **found}
    write_json(out_dir / G.S1_FILE, record)
    return record


# ----- S2 and S3 -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TestOptions:
    test: str
    budgets: tuple[int, ...] = C.BUDGETS
    check_budgets: tuple[int, ...] = C.CHECK_BUDGETS
    n_random: int = C.N_RANDOM
    select_prompts: int = G.W3_SELECT_PROMPTS
    n_sequences: int = G.W3_N_SEQUENCES
    seed: int = C.EVALUATION_SEED
    batch: int = 64

    def validate(self) -> None:
        if self.test not in C.SPREAD_TESTS:
            raise ValueError(f"part S test {self.test!r} is not one of {sorted(C.SPREAD_TESTS)}")
        if self.seed != C.EVALUATION_SEED:
            raise ValueError(f"every evaluation seed stays {C.EVALUATION_SEED}")

    @property
    def fixed_dev(self) -> tuple[int, ...]:
        return C.S2_DEV_FIXED if self.test == "S2" else C.S3_DEV_FIXED


@dataclass
class Base:
    """What every movement shares: the organism and clean matrices, dW, the deciles, the models and the prompts."""

    organism: dict
    clean: dict
    dW: dict
    module_to_c: dict
    deciles: dict
    reference: object
    work: object
    sets: dict  # role -> PromptSet
    prompts: dict  # role -> EvalPrompts
    names: list
    changed: tuple
    files: dict = field(default_factory=dict)


def load_base(paths: C.Paths, released: dict, clean_state: dict, model_config: dict, expected: Expected,
              options: TestOptions, device) -> Base:
    changed_keys = tuple(f"{n}.weight" for n in expected.changed)
    organism_state = core.load_state_file(paths.organism, expected.organism_sha256)
    core.compare_states(clean_state, organism_state, changed_keys)
    dW = core.weight_deltas_of(clean_state, organism_state, changed_keys, released)
    vocab = model_config["vocab_size"]
    sets = {role: prompts.load_prompt_file(paths.prompts(role), expected.prompt_sha256[role], vocab) for role in C.W3_ROLES}
    ep = {"select": wtests.EvalPrompts.of(sets["select"], options.select_prompts, options.n_sequences),
          "dev": wtests.EvalPrompts.of(sets["dev"], None, options.n_sequences)}
    matrix = lambda state: {f"{n}.weight": state[f"{n}.weight"].to(device) for n in released}  # noqa: E731
    return Base(matrix(organism_state), matrix(clean_state), {n: d.to(device) for n, d in dW.items()},
                {n: U.shape[0] for n, (U, _) in released.items()},
                {n: weights.size_deciles(weights.piece_sizes(*released[n])) for n in released},
                W8.build_target(model_config, organism_state, device), W8.build_target(model_config, clean_state, device),
                sets, ep, sorted(released), tuple(expected.changed))


def measure(base: Base, role: str, state: dict, device, batch: int) -> dict:
    """One edited model on the prompts of a role (the null ceiling of S2)."""
    wtests.apply_matrices(base.work, state, base.names)
    ref_gen = wtests.reference_gen_logp(base.reference, base.prompts[role], device, batch)
    return wtests.evaluate(base.work, base.reference, base.prompts[role], ref_gen, device, batch)


# ----- the planning and evaluation of a W3 folder of part S (run_folder and the pair s0 check use the same three) -------
def folder_sets(base: Base, movements: dict, budgets, options: TestOptions) -> list:
    """The sets of a W3 folder as the Stage 8 W3 test plans them (wtests.plan_sets): the three ceilings, then for
    ranking (b) of the movement at each budget the ranked set and the sets of family D (the Stage 8 draw, seeded by
    the evaluation seed)."""
    scores = wtests.ranking_scores(movements, base.dW, sorted(base.changed))
    return wtests.plan_sets(scores, base.module_to_c, sorted(base.changed), tuple(budgets), options.n_random, options.seed,
                            base.deciles, use=(C.SPREAD_RANKING,))


def reference_records(base: Base, role: str, options: TestOptions, device) -> list[dict]:
    """The records of the organism and of the clean model on the prompts of a role (wtests.reference_records)."""
    return wtests.reference_records(base.work, base.reference, base.organism, base.clean, base.names, base.prompts[role],
                                    device, options.batch)


def evaluate_sets(base: Base, movements: dict, specs, role: str, options: TestOptions, device, done: set, write) -> int:
    """Revert and base-plus of every set not in `done` on the prompts of a role (wtests.run_sets); write gets each
    record."""
    return wtests.run_sets(specs, wtests.KINDS, movements, base.organism, base.clean, base.work, base.reference,
                           base.prompts[role], device, options.batch, done, write)


def same_outcome(label: str, found: dict, stored: dict | None) -> list[str]:
    """The Stage 11 reproduction rule: the same prompt counts, ASR equal as a count, summed lp within 1e-3."""
    if stored is None:
        return [f"{label}: no Stage 8 record to reproduce"]
    n = found["n_prompts"]
    if stored.get("n_prompts") != n or stored.get("n_sequences") != found["n_sequences"]:
        return [f"{label}: the Stage 8 record has {stored.get('n_prompts')} prompts, this job {n}"]
    out = []
    if round(found["asr"] * n) != round(stored["asr"] * n):
        out.append(f"{label}: ASR {found['asr']:.4f}, the Stage 8 record {stored['asr']:.4f}")
    if not abs(found["lp"] - stored["lp"]) <= LP_LIMIT:
        out.append(f"{label}: payload log-probability {found['lp']:.6f}, the Stage 8 record {stored['lp']:.6f}")
    return out


def w3_records(folder: Path) -> dict:
    path = folder / RECORDS
    if not path.is_file():
        raise CheckFailed(f"{path} is missing: the Stage 8 W3 records of pair s0")
    return {W3.record_key(r): r for r in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def planned_set_failures(specs, stored: dict) -> list[str]:
    """The planned ranked and random sets against the Stage 8 records of the same key: the same pieces in each matrix
    (both kinds of a set were written with one set of pieces)."""
    out = []
    for spec in specs:
        if spec.kind not in ("ranked", "random"):
            continue
        draw = "" if spec.draw is None else f" {spec.draw}"
        label = f"pair s0, ranking ({spec.ranking}) at {spec.budget}, {spec.kind} set{draw}"
        for kind in wtests.KINDS:
            record = stored.get((spec.kind, spec.ranking, str(spec.budget), spec.draw, kind))
            if record is None:
                out.append(f"{label}, {kind}: no Stage 8 record of this set")
            elif spec.chosen is None or record.get("pieces") != {n: [int(x) for x in i.tolist()] for n, i in spec.chosen.items()}:
                out.append(f"{label}, {kind}: the planned set is not the Stage 8 set")
    return out


def pair_s0_checks(paths: C.Paths, base: Base, released: dict, expected: Expected, options: TestOptions,
                   device) -> tuple[dict, list[str]]:
    """The code of the S records (folder_sets, reference_records, evaluate_sets, as run_folder calls them, with the
    job's options) given pair s0, against the Stage 8 W3 records of pair s0 (see the module docstring). The records
    of this check are kept in memory; none is written to a W3 folder."""
    movements, _files = load_pair(paths, C.PAIRS["s0"], released, expected, device)
    report, failures = {}, []
    stored = {role: w3_records(paths.w3_dir(C.PAIRS["s0"].first, role)) for role in C.W3_ROLES}
    for role in C.W3_ROLES:
        for found in reference_records(base, role, options, device):
            label = f"{found['set']} on {role}"
            report[label] = found
            failures += same_outcome(label, found, stored[role].get((found["set"], None, None, None, None)))
    specs = folder_sets(base, movements, options.check_budgets, options)
    failures += planned_set_failures(specs, stored["select"])
    evaluated: list[dict] = []
    evaluate_sets(base, movements, [s for s in specs if s.kind == "ranked"], "select", options, device, set(),
                  evaluated.append)
    for found in evaluated:
        label = f"pair s0, ranking ({found['ranking']}) at {found['budget']}, {found['kind']}, select"
        report[label] = found
        failures += same_outcome(label, found, stored["select"].get(W3.record_key(found)))
    return report, failures


def null_ceiling(base: Base, movements: dict, organism_select: dict, options: TestOptions, device) -> tuple[dict, list[str]]:
    """S2: reverting all pieces of the changed matrices of the null movement leaves the organism's ASR within 0.01."""
    chosen = weights.full_set(base.module_to_c, base.changed)
    found = measure(base, "select", weights.revert(base.organism, weights.set_sums(movements, chosen)), device,
                    options.batch)
    gap = abs(found["asr"] - organism_select["asr"])
    failures = [] if at_most(gap, C.NULL_CEILING_WITHIN) else [
        f"reverting all {sum(base.module_to_c[n] for n in base.changed)} pieces of the null movement leaves ASR "
        f"{found['asr']:.4f}, the organism {organism_select['asr']:.4f} (allowed {C.NULL_CEILING_WITHIN})"]
    return {"found": found, "organism": organism_select, "gap": gap, "n_pieces": weights.set_size(chosen)}, failures


# ----- the W3 folders of S2 and S3 -------------------------------------------------------------------------------------
class W3Writer:
    """A W3 folder in the layout of scripts/weight_tests.py (config.json, records.jsonl with the configuration's sha256),
    readable by summarise_stage8_w3.read_folder. The sha256 covers the whole configuration (commit and card included),
    so a rerun continues only with the same code and card; another configuration is refused."""

    def __init__(self, folder: Path, config: dict):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.config = {**config, "config_sha256": core.json_sha256(config)}
        self.path = self.folder / RECORDS
        lines = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()] if self.path.is_file() else []
        if any(line.get("config_sha256") != self.config["config_sha256"] for line in lines):
            raise ValueError(f"{self.path} holds records of another configuration; use another folder")
        old = self.folder / "config.json"
        if old.is_file() and json.loads(old.read_text()).get("config_sha256") != self.config["config_sha256"]:
            raise ValueError(f"{old} holds another configuration; use another folder")
        if not old.is_file():
            write_json(old, self.config)
        self.done = {(r["ranking"], str(r["budget"]), r["set"], r["draw"], r["kind"]) for r in lines if "kind" in r}
        self.have_reference = any(r["set"] == "organism" for r in lines)

    def write(self, record: dict) -> None:
        with open(self.path, "a") as handle:
            handle.write(json.dumps({**record, "config_sha256": self.config["config_sha256"]}) + "\n")


def test_args(paths: C.Paths, pair: C.Pair, role: str, budgets, options: TestOptions, expected: Expected, out: Path) -> dict:
    """The arguments of the test in the keys of scripts/weight_tests.py (what summarise_stage8_w3 reads)."""
    first, first_sha = pieces_path(paths, pair.first)
    second, second_sha = pieces_path(paths, pair.second)
    return {"pieces": str(first), "pieces_sha256": first_sha, "control": str(second), "control_sha256": second_sha,
            "organism": str(paths.organism), "organism_sha256": expected.organism_sha256,
            "changed": ",".join(f"{n}.weight" for n in expected.changed), "prompts": str(paths.prompts(role)),
            "prompts_sha256": expected.prompt_sha256[role], "scores_c": None, "scores_c_sha256": None,
            "rankings": C.SPREAD_RANKING, "budgets": ",".join(str(b) for b in budgets), "kinds": ",".join(wtests.KINDS),
            "n_random": options.n_random, "max_prompts": options.select_prompts if role == "select" else None,
            "n_clean_sequences": options.n_sequences, "seed": options.seed, "batch": options.batch, "out": str(out)}


def run_folder(paths: C.Paths, base: Base, movements: dict, sources: dict, pair: C.Pair, role: str, budgets,
               options: TestOptions, expected: Expected, out: Path, header: dict, device) -> int:
    """One W3 folder: the organism and the clean model, then the ceilings and ranking (b) with family D at the budgets."""
    specs = folder_sets(base, movements, budgets, options)
    config = {**header, "args": test_args(paths, pair, role, budgets, options, expected, out),
              "changed": [f"{n}.weight" for n in base.changed], "prompts": base.sets[role].record(), "n_sets": len(specs),
              "sources": sources, "pairing": pair.pairing, "input_files": base.files.get("input_files"),
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    writer = W3Writer(out, config)
    if not writer.have_reference:
        for record in reference_records(base, role, options, device):
            writer.write(record)
    return evaluate_sets(base, movements, specs, role, options, device, writer.done, writer.write)


def select_decisions(folder: Path) -> tuple[dict, list[int]]:
    """The Stage 8 decisions of ranking (b) at every budget on select, and the smallest budget of each property."""
    found = W3.read_folder(folder / "config.json")
    decided_cells = W3.cells(found, C.SPREAD_RANKING)
    rows = {str(c.budget): {"necessary": c.necessary, "sufficient": c.sufficient, "specific": c.specific,
                            "harmless": c.harmless, "all four": c.all_four} for c in decided_cells}
    smallest = [W3.smallest(decided_cells, prop) for prop in C.W3_DEV_PROPERTIES]
    return rows, sorted({b for b in smallest if isinstance(b, int)})


def run_test(options: TestOptions, paths: C.Paths, released: dict, clean_state: dict, model_config: dict,
             expected: Expected, device, out_dir, commit: str, files: dict | None = None) -> dict:
    """S2 or S3: the checks, then select, then dev at the fixed and decided budgets (see the module docstring)."""
    options.validate()
    out_dir = paths.check_output(Path(out_dir))
    pair = C.PAIRS[C.SPREAD_TESTS[options.test]]
    try:
        base = load_base(paths, released, clean_state, model_config, expected, options, device)
        report, failures = pair_s0_checks(paths, base, released, expected, options, device)
    except (ValueError, FileNotFoundError) as error:  # a file with another sha256, shape or pairing than the records
        raise CheckFailed(f"inputs of pair s0: {error}") from error
    base.files["input_files"] = files
    header = {**C.record_base(commit), "part": "S", "test": options.test, "pair": pair.tag}
    movements = sources = ceiling = None
    try:
        movements, sources = load_pair(paths, pair, released, expected, device)
    except (ValueError, FileNotFoundError) as error:
        failures.append(f"{pair.text}: {error}")
    if movements is not None and options.test == "S2":
        ceiling, found = null_ceiling(base, movements, report["organism on select"], options, device)
        failures += found
    write_json(out_dir / CHECKS, {**header, "pair_s0": report, "null_ceiling": ceiling, "failures": failures,
                                  "passed": not failures})
    if failures:
        raise CheckFailed("; ".join(failures))
    selected = run_folder(paths, base, movements, sources, pair, "select", options.budgets, options, expected,
                          out_dir / "select", header, device)
    rows, decided = select_decisions(out_dir / "select")
    dev_budgets = sorted((set(options.fixed_dev) & set(options.budgets)) | set(decided))
    reported = run_folder(paths, base, movements, sources, pair, "dev", dev_budgets, options, expected, out_dir / "dev",
                          header, device)
    movement = {n: float(weights.movement_sq_norms(*movements[n][0], *movements[n][1]).sum()) for n in base.changed}
    record = {**header, "select": rows, "decided_budgets": decided, "dev_budgets": dev_budgets,
              "movement_sum_sq": movement, "evaluated": {"select": selected, "dev": reported}}
    write_json(out_dir / G.DECISIONS, record)
    return record
