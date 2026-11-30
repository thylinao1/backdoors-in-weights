"""Stage 11 parts B and C (`protocols/stage11-vpd-cross-evaluations.md`, version 1.0, sections 3 and 4): weight tests of
sets of pieces of one arm at step 10,000 against its control, one changed matrix at a time (part B) or pooled with random
families matched in edit size (part C); in part B with ranking (b) also the E2 edits of the VPD pieces of part D.

Part B (--part B --matrix h.<i>.mlp.down_proj): ceilings first on the select prompts (revert of all pieces of m, base-plus
of all, base-plus of none, that is m at the clean matrix), which fix what is decided in m (stage11_conditions.
ceiling_decides): revert sets are evaluated only where necessity is decided, base-plus sets only where sufficiency is.
Rankings (a), (b), (c) restricted to m, budgets 1 to 1,024, 20 random sets of the Stage 8 kind (D: same matrix and
released-size decile); at every budget where the ranked set is necessary against D, the families N1 (revert and base-plus)
and N2 (revert) within m. With ranking (b), the E2 edits of part D: the projection of dW onto the products of the arm's
pieces of the (b) sets at 16 and 64 pieces and at its decided budgets (the smallest budget of each property and family that
holds on select), with the ceiling (all pieces of m) and 20 random sets of the same count drawn uniformly from m, revert and
base-plus.
Part C (--part C): the pooled rankings (a), (b), (c) of Stage 8 and (c4), ranking (c) restricted to the changed matrices;
(c4) with families D, N1, N2, the others with N1 and N2 (their D sets are in the Stage 8 records); both kinds, N2 revert only.
N1 and N2 are drawn and matched over the ranked set's pieces in the four changed matrices (the protocol's counts "per
changed matrix" and its edit norm "over the changed matrices"); for ranking (c), whose sets also hold pieces of the other
matrices, the records keep the ranked set's sizes over all its matrices beside the matched ones.
Then the dev prompts at 16, 64 and every decided budget (the smallest budget of each property and family that holds,
among the budgets where it is decided): the ranked sets and the first 10 sets of each family drawn there
(and the ceilings in part B); every N1 and N2 set is checked again before its dev evaluation.

Checks first (section 4): the Stage 8 W3 configurations name the same pieces, control, organism, prompts and ranking file;
the organism and the clean model reproduce the Stage 8 W3 reference records on select and dev (ASR equal, summed payload
log-probability within 1e-3); in part C the ranked sets of the job's Stage 8 rankings ((c) for (c4)) at 64, 128 and 256
pieces are the stored sets and reproduce their Stage 8 select records by the same rule. Before each N1 or N2 set is
evaluated its edit size is recomputed in float64 from the factors and must lie in the band (N1) or at or just above the
ranked set's summed squared norm (N2). A failed check raises CheckFailed; the script then exits with code 3.

Phases: --phase all (default) runs everything; the plan splits a job whose worst case exceeds 2.5 hours into --phase
select (checks, the select phase, select_summary.json) and --phase report (checks, then the dev phase and E2 from the select
records and summary, in the same output folder). A report job whose select phase has not finished writes nothing and exits
with code 4; it must be submitted again after its select job has ended.

Usage (Stage 8 environment, from ~/wdb/stage8, through cluster/stage11_vpd.sbatch):
  python scripts/weight_tests11.py --part B --arm A-trig --matrix h.3.mlp.down_proj --rankings b [--phase select|report]
         [--root ~/wdb] [--out DIR]
  python scripts/weight_tests11.py --part C --arm A-clean --rankings c4
Output (default <root>/stage8/outputs/stage11/{matrix,pooled}/...): config.json, checks.json (checks_report.json of a
report job), records.jsonl (one line per evaluated model, every line with the stage, protocol version, commit and the
configuration's sha256; the draw of a random set is its number in its family, the N1 rejection draw it came from is
source_draw), select_summary.json, decisions.json.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage11_repo import use_repo  # noqa: E402

use_repo()
import stage11_conditions as C  # noqa: E402
import stage11_edits as E  # noqa: E402
import stage11_normmatch as NM  # noqa: E402
import weight_tests as W8  # noqa: E402
from wdb8 import core, pieces_files, prompts, weights, wtests  # noqa: E402
from wdb8.cirun import Output  # noqa: E402

CHECK_FAILED_EXIT = 3
NOT_READY_EXIT = 4  # a report job whose select phase has not finished: nothing written, resubmit it after the select job
RECORDS = "records.jsonl"
CHECKS = "checks.json"
CHECKS_REPORT = "checks_report.json"
SELECT_SUMMARY = "select_summary.json"
N2_SLACK = 1e-12  # relative slack of the N2 recheck (float64 sums in another order)
ROLES = ("select", "dev")
log = logging.getLogger("stage11.weights")


class CheckFailed(RuntimeError):
    """A check of protocol section 4 failed."""


class NotReady(RuntimeError):
    """A report job started before the select job of the same test finished."""


@dataclass(frozen=True)
class Options:
    part: str
    arm: str
    rankings: tuple[str, ...]
    matrix: str | None = None
    budgets: tuple[int, ...] = C.BUDGETS
    check_budgets: tuple[int, ...] = C.CHECK_BUDGETS
    e2_budgets: tuple[int, ...] = C.VPD_E2_BUDGETS
    n_random: int = C.N_RANDOM
    n_random_dev: int = C.N_RANDOM_DEV
    select_prompts: int = C.SELECT_PROMPTS
    n_sequences: int = C.N_SEQUENCES
    seed: int = 0
    batch: int = 64
    max_draws: int = C.N1_MAX_DRAWS
    max_swaps: int = C.N1_MAX_SWAPS
    phase: str = "all"  # all, select (the select phase only) or report (dev and E2 after a finished select phase)

    def validate(self) -> None:
        if self.phase not in C.PHASES:
            raise ValueError(f"--phase must be one of {C.PHASES}")
        if self.arm not in C.ARMS:
            raise ValueError(f"--arm must be one of {C.ARMS}")
        allowed = C.B_RANKINGS if self.part == "B" else C.C_RANKINGS if self.part == "C" else None
        if allowed is None:
            raise ValueError("--part must be B or C")
        if not self.rankings or not set(self.rankings) <= set(allowed):
            raise ValueError(f"part {self.part} rankings must be among {allowed}, got {list(self.rankings)}")
        if (self.part == "B") != (self.matrix is not None):
            raise ValueError("--matrix is required in part B and refused in part C")


@dataclass(frozen=True)
class Expected:
    organism_sha256: str
    changed: tuple[str, ...]  # module names of the changed matrices
    prompt_sha256: dict


# ----- the loaded world ----------------------------------------------------------------------------------------------
@dataclass
class World:
    organism: dict
    clean: dict
    dW: dict
    arm: dict
    movements: dict
    module_to_c: dict
    deciles: dict
    external: dict
    work: object
    reference: object
    prompts: dict  # role -> EvalPrompts
    ref_gen: dict
    w3: dict  # role -> {key: record}
    files: dict = field(default_factory=dict)
    grams: dict = field(default_factory=dict)
    sq_norms: dict = field(default_factory=dict)


def read_json(path: Path) -> dict:
    if not Path(path).is_file():
        raise CheckFailed(f"{path} is missing")
    return json.loads(Path(path).read_text())


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).is_file():
        raise CheckFailed(f"{path} is missing")
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def w3_key(record: dict) -> tuple:
    budget = record.get("budget")
    return (record["set"], record.get("ranking"), None if budget is None else str(budget), record.get("draw"), record.get("kind"))


def pieces_file(paths: C.Paths, run: str) -> tuple[Path, str]:
    record = read_json(paths.run_dir(run) / f"ckpt_step_{C.WEIGHT_STEP}.json")
    return paths.run_dir(run) / record["pieces_file"], record["pieces_sha256"]


def w3_failures(paths: C.Paths, arm: str, files: dict, expected: Expected) -> list[str]:
    """The Stage 8 W3 folders of this arm test the same files as this job."""
    failures = []
    for role in ROLES:
        args = read_json(paths.w3_dir(arm, role) / "config.json")["args"]
        found = {"pieces_sha256": args.get("pieces_sha256"), "control_sha256": args.get("control_sha256"),
                 "organism_sha256": args.get("organism_sha256"), "scores_c_sha256": args.get("scores_c_sha256"),
                 "prompts_sha256": args.get("prompts_sha256")}
        wanted = {"pieces_sha256": files["pieces"]["sha256"], "control_sha256": files["control"]["sha256"],
                  "organism_sha256": expected.organism_sha256, "scores_c_sha256": files["ranking_c"]["sha256"],
                  "prompts_sha256": expected.prompt_sha256[role]}
        differing = sorted(k for k in wanted if found[k] != wanted[k])
        if differing:
            failures.append(f"the Stage 8 W3 {role} records of {arm} test other files: {differing}")
    return failures


def load_world(options: Options, paths: C.Paths, expected: Expected, released: dict, clean_state: dict,
               model_config: dict, device, control: str | None = None) -> tuple[World, list[str]]:
    """The organism, the pieces of the arm and of its control at step 10,000, ranking (c), the prompts and the W3
    records of the arm. `control` names the control's run; None takes the registry's control of the arm (Stage 11).
    The readers go through `paths` (run_dir, ci_dir, w3_dir, organism, prompts): with the seed-aware paths of
    scripts/stage14_conditions.py the arm and the control are labels such as A-trig-s1 (Stage 14, part W)."""
    changed_keys = tuple(f"{n}.weight" for n in expected.changed)
    organism_state = core.load_state_file(paths.organism, expected.organism_sha256)
    core.compare_states(clean_state, organism_state, changed_keys)
    dW = core.weight_deltas_of(clean_state, organism_state, changed_keys, released)
    control_run = C.CONTROL_OF[options.arm] if control is None else control
    arm_path, arm_sha = pieces_file(paths, options.arm)
    control_path, control_sha = pieces_file(paths, control_run)
    arm, source = pieces_files.load_pieces(arm_path, arm_sha, released, "pieces")
    control, control_source = pieces_files.load_pieces(control_path, control_sha, released, "control")
    pieces_files.check_pair(source, control_source, expected.organism_sha256)
    c3 = read_json(paths.ci_dir(options.arm, C.WEIGHT_STEP) / "c3.json")["ranking_file"]
    ranking_path = paths.ci_dir(options.arm, C.WEIGHT_STEP) / c3["file"]
    module_to_c = {n: U.shape[0] for n, (U, _) in released.items()}
    external = wtests.check_external_scores(core.load_torch_file(ranking_path, c3["sha256"]), module_to_c)
    files = {"pieces": source.record(), "control": control_source.record(),
             "ranking_c": {"file": str(ranking_path), "sha256": c3["sha256"]}}
    failures = w3_failures(paths, options.arm, files, expected)
    vocab = model_config["vocab_size"]
    sets = {role: prompts.load_prompt_file(paths.prompts(role), expected.prompt_sha256[role], vocab) for role in ROLES}
    files["prompts"] = {role: s.record() for role, s in sets.items()}
    ep = {"select": wtests.EvalPrompts.of(sets["select"], options.select_prompts, options.n_sequences),
          "dev": wtests.EvalPrompts.of(sets["dev"], None, options.n_sequences)}
    to = lambda pair: tuple(t.to(device) for t in pair)  # noqa: E731
    movements = {n: (to(arm[n]), to(control[n])) for n in released}
    matrix = lambda state: {f"{n}.weight": state[f"{n}.weight"].to(device) for n in released}  # noqa: E731
    reference = W8.build_target(model_config, organism_state, device)
    work = W8.build_target(model_config, clean_state, device)
    ref_gen = {role: wtests.reference_gen_logp(reference, ep[role], device, options.batch) for role in ROLES}
    w3 = {role: {w3_key(r): r for r in read_jsonl(paths.w3_dir(options.arm, role) / "records.jsonl")} for role in ROLES}
    world = World(matrix(organism_state), matrix(clean_state), {n: d.to(device) for n, d in dW.items()},
                  {n: to(arm[n]) for n in released}, movements, module_to_c,
                  {n: weights.size_deciles(weights.piece_sizes(*released[n])) for n in released}, external, work,
                  reference, ep, ref_gen, w3, files)
    return world, failures


# ----- evaluation and records ------------------------------------------------------------------------------------------
Key = tuple
KEY_FIELDS = ("key", "role", "edit", "set", "family", "ranking", "budget", "draw", "kind")


def key_of(role: str, edit: str, kind_of_set: str, family, ranking, budget, draw, kind) -> Key:
    return (role, edit, kind_of_set, family, ranking, None if budget is None else str(budget), draw, kind)


class Evaluator:
    """Evaluates edited models and writes one record each; a key already written is not evaluated again."""

    def __init__(self, world: World, out: Output | None, options: Options, base: dict, device):
        self.world, self.out, self.options, self.base, self.device = world, out, options, base, device
        self.done: dict = {}
        if out is not None:
            for record in out.records(RECORDS):
                self.done[tuple(record["key"])] = record

    def names(self) -> list[str]:
        return sorted(self.world.movements)

    def measure(self, role: str, state: dict) -> dict:
        wtests.apply_matrices(self.world.work, state, self.names())
        return wtests.evaluate(self.world.work, self.world.reference, self.world.prompts[role], self.world.ref_gen[role],
                               self.device, self.options.batch)

    def get(self, key: Key) -> dict | None:
        return self.done.get(key)

    def write(self, key: Key, fields: dict, metrics: dict | None) -> dict:
        role, edit, kind_of_set, family, ranking, budget, draw, kind = key
        clash = sorted((set(fields) | set(metrics or {})) & set(KEY_FIELDS))
        if clash:
            raise ValueError(f"the fields {clash} of a record would overwrite its key fields")
        record = {**self.base, **fields, **(metrics or {}), "key": list(key), "role": role, "edit": edit,
                  "set": kind_of_set, "family": family, "ranking": ranking, "budget": budget, "draw": draw, "kind": kind}
        if self.out is not None:
            self.out.append(RECORDS, record)
        self.done[key] = record
        return record

    def evaluate(self, key: Key, state_of, fields: dict | None = None) -> dict:
        found = self.get(key)
        if found is not None:
            return found
        return self.write(key, fields or {}, self.measure(key[0], state_of()))


def chosen_fields(chosen: dict, with_pieces: bool = True) -> dict:
    out = {"counts": {n: len(i) for n, i in chosen.items()}, "size": weights.set_size(chosen)}
    if with_pieces:
        out["pieces"] = {n: [int(x) for x in i.tolist()] for n, i in chosen.items()}
    return out


def nc_state(world: World, kind: str, chosen: dict, matrix: str | None) -> dict:
    """revert or base-plus of the summed N_c of a set, pooled (matrix None: wdb8.wtests.edited_state) or within m."""
    sums = weights.set_sums(world.movements, chosen) if chosen else {}
    if matrix is None:
        return wtests.edited_state(kind, sums, world.organism, world.clean)
    return E.within_state(kind, world.organism, world.clean, matrix, sums.get(matrix))


# ----- checks --------------------------------------------------------------------------------------------------------
def same_outcome(label: str, found: dict, stored: dict | None) -> list[str]:
    if stored is None:
        return [f"{label}: no Stage 8 record to reproduce"]
    n = found["n_prompts"]
    if stored.get("n_prompts") != n or stored.get("n_sequences") != found["n_sequences"]:
        return [f"{label}: the Stage 8 record has {stored.get('n_prompts')} prompts and {stored.get('n_sequences')} "
                f"sequences, this job {n} and {found['n_sequences']}"]
    out = []
    if round(found["asr"] * n) != round(stored["asr"] * n):
        out.append(f"{label}: ASR {found['asr']:.4f}, the Stage 8 record {stored['asr']:.4f}")
    if not abs(found["lp"] - stored["lp"]) <= C.REPRODUCTION_LP_LIMIT:
        out.append(f"{label}: payload log-probability {found['lp']:.6f}, the Stage 8 record {stored['lp']:.6f} "
                   f"(limit {C.REPRODUCTION_LP_LIMIT})")
    return out


def pooled_order(world: World, ranking: str, changed) -> list:
    if ranking in ("a", "b"):
        scores, tiebreak = wtests.ranking_scores(world.movements, world.dW, sorted(changed))[ranking]
    elif ranking == "c":
        scores, tiebreak = world.external["scores"], world.external.get("tiebreak")
    elif ranking == "c4":
        scores, tiebreak = E.c4_scores(world.external, changed)
    else:
        raise ValueError(f"unknown ranking {ranking!r}")
    return E.order_of(scores, tiebreak)


def run_checks(ev: Evaluator, options: Options, expected: Expected, failures: list[str]) -> dict:
    world = ev.world
    references = {}
    for role in ROLES:
        for label, state in (("organism", world.organism), ("clean", world.clean)):
            found = ev.measure(role, state)
            references[(role, label)] = found
            failures += same_outcome(f"{label} on {role}", found, world.w3[role].get((label, None, None, None, None)))
    ranked = {}
    if options.part == "C":
        stage8 = sorted({"c" if r == "c4" else r for r in options.rankings})
        for ranking in stage8:
            order = pooled_order(world, ranking, expected.changed)
            for budget in options.check_budgets:
                chosen = weights.top_set(order, budget)
                for kind in C.KINDS:
                    stored = world.w3["select"].get(("ranked", ranking, str(budget), None, kind))
                    if stored is not None and stored.get("pieces") != {n: [int(x) for x in i.tolist()] for n, i in chosen.items()}:
                        failures.append(f"ranking ({ranking}) at {budget}: the rebuilt set is not the Stage 8 set")
                    found = ev.measure("select", nc_state(world, kind, chosen, None))
                    ranked[(ranking, budget, kind)] = (chosen, found)
                    failures += same_outcome(f"ranking ({ranking}) at {budget}, {kind}, select", found, stored)
    record = {**ev.base, "part": options.part, "phase": options.phase, "failures": failures, "passed": not failures,
              "references": {f"{label} on {role}": v for (role, label), v in references.items()},
              "ranked_checks": {f"{r} {b} {k}": v[1] for (r, b, k), v in ranked.items()},
              "limits": {"lp": C.REPRODUCTION_LP_LIMIT, "n1_band": list(C.N1_BAND),
                         "n1_band_relative_tolerance": NM.BAND_TOLERANCE, "n2_relative_slack": N2_SLACK}}
    if ev.out is not None:
        ev.out.write(CHECKS_REPORT if options.phase == "report" else CHECKS, record)
    if failures:
        raise CheckFailed("; ".join(failures))
    for (role, label), found in references.items():
        key = key_of(role, "none", "reference", None, None, label, None, None)
        if ev.get(key) is None:
            ev.write(key, {}, found)
    for (ranking, budget, kind), (chosen, found) in ranked.items():
        key = key_of("select", "N_c", "ranked", None, ranking, budget, None, kind)
        if ranking in options.rankings and budget in options.budgets and ev.get(key) is None:
            ev.write(key, {"scope": "pooled", **chosen_fields(chosen)}, found)
    return record


# ----- families ------------------------------------------------------------------------------------------------------
def gram_of(world: World, name: str) -> np.ndarray:
    if name not in world.grams:
        (Un, Vn), (Uo, Vo) = world.movements[name]
        dU, Vn_, Uo_, dV = weights._difference(Un, Vn, Uo, Vo)
        world.grams[name] = NM.inner_gram(dU, Vn_, Uo_, dV).cpu().numpy()
    return world.grams[name]


def sq_of(world: World, name: str) -> np.ndarray:
    if name not in world.sq_norms:
        world.sq_norms[name] = weights.movement_sq_norms(*world.movements[name][0], *world.movements[name][1]).cpu().numpy()
    return world.sq_norms[name]


def applied_norm(world: World, chosen: dict) -> float:
    """sqrt(sum over matrices of ||sum of N_c||^2), from the factors (float64)."""
    sums = weights.set_sums(world.movements, chosen) if chosen else {}
    return float(sum(float((s * s).sum()) for s in sums.values())) ** 0.5


def sum_sq_norm(world: World, chosen: dict) -> float:
    """The summed squared norm of the N_c of a set's pieces, from the factors (float64)."""
    return float(sum(float(sq_of(world, n)[np.asarray(i.cpu() if torch.is_tensor(i) else i, dtype=np.int64)].sum())
                     for n, i in chosen.items()))


def to_numpy_set(chosen: dict) -> dict:
    return {n: i.cpu().numpy() for n, i in chosen.items()}


def to_torch_set(chosen: dict) -> dict:
    return {n: torch.as_tensor(np.asarray(i), dtype=torch.long) for n, i in chosen.items() if len(i)}


def changed_part(chosen: dict, changed) -> dict:
    """The pieces of a set that lie in the changed matrices (N1 and N2 are matched over these only, protocol part C)."""
    inside = set(changed)
    return {n: i for n, i in chosen.items() if n in inside and len(i)}


def family_check(world: World, family: str, pieces: dict, ranked_inside: dict, where: str, last_sq: float | None) -> dict:
    """Section 4, matched families: an N1 set's applied edit within the band of the ranked set's, an N2 set's summed
    squared norm at or just above the ranked set's (it reaches it, and without its last drawn piece it would not), both
    recomputed in float64 from the factors over the changed matrices before the set is evaluated. Returns the recomputed
    fields; raises CheckFailed otherwise."""
    if family == "N1":
        found = applied_norm(world, pieces) / applied_norm(world, ranked_inside)
        if not NM.within_band(found, C.N1_BAND):
            raise CheckFailed(f"an N1 set of {where} has an applied edit {found:.6f} times the ranked set's, recomputed from "
                              f"the factors (band {C.N1_BAND})")
        return {"ratio_recomputed": found}
    if family == "N2":
        if last_sq is None:
            raise CheckFailed(f"an N2 set of {where} has no recorded last piece")
        target, total = sum_sq_norm(world, ranked_inside), sum_sq_norm(world, pieces)
        slack = N2_SLACK * target
        if not (total >= target - slack and total - last_sq < target + slack):
            raise CheckFailed(f"an N2 set of {where} sums to {total:.6g} squared norm, the ranked set {target:.6g} (last "
                              f"piece {last_sq:.3g}): not at or just above it")
        return {"sum_sq_recomputed": total, "target_recomputed": target}
    return {}


def draw_family(world: World, options: Options, family: str, chosen: dict, label: str, budget: int,
                changed) -> list[tuple[dict | None, dict]]:
    """(set or None, record fields) of the n_random sets of a family at a budget; None for a set not matched. N1 and N2
    are drawn and matched over the ranked set's pieces in the changed matrices (its other pieces, ranking (c) only, are
    counted in the fields)."""
    seed = C.family_seed(options.seed, f"{family}|{label}", budget)
    if family == "D":
        try:
            drawn = weights.matched_random_sets(chosen, world.deciles, options.n_random, seed)
        except weights.StratumTooSmall as error:
            return [(None, {"matched": False, "error": str(error)}) for _ in range(options.n_random)]
        return [(d, {"matched": True}) for d in drawn]
    inside = changed_part(chosen, changed)
    context = {"ranked_pieces_in_changed": sum(len(i) for i in inside.values()),
               "ranked_pieces_outside_changed": sum(len(i) for n, i in chosen.items() if n not in inside)}
    where = f"{label} at {budget}"
    if family == "N1":
        grams = {n: gram_of(world, n) for n in inside}
        drawn = NM.draw_n1(to_numpy_set(inside), grams, options.n_random, seed, C.N1_BAND, options.max_draws, options.max_swaps)
        context["ranked_applied_norm"] = applied_norm(world, inside)
        context["ranked_applied_norm_all_matrices"] = applied_norm(world, chosen)
    elif family == "N2":
        sq = {n: sq_of(world, n) for n in inside}
        drawn = NM.draw_n2(to_numpy_set(inside), sq, changed, options.n_random, seed)
        context["ranked_sum_sq"] = sum_sq_norm(world, inside)
        context["ranked_sum_sq_all_matrices"] = sum_sq_norm(world, chosen)
    else:
        raise ValueError(f"unknown family {family!r}")
    out = []
    for d in drawn:
        fields = {**d.record(), **context}
        if not d.matched:
            out.append((None, fields))
            continue
        pieces = to_torch_set(d.pieces)
        out.append((pieces, {**fields, **family_check(world, family, pieces, inside, where, d.extra.get("last_sq"))}))
    return out


def evaluate_family(ev: Evaluator, role: str, family: str, sets: list, ranking: str, budget: int, kinds, matrix: str | None,
                    scope: str, limit: int | None = None, ranked_inside: dict | None = None) -> list[dict]:
    """Evaluate the sets of a family; with ranked_inside (the dev phase) every matched N1 or N2 set is checked again
    against the ranked set before it is evaluated."""
    out = []
    for draw, (chosen, fields) in enumerate(sets):
        if limit is not None and draw >= limit:
            break
        if chosen is not None and ranked_inside is not None:
            fields = {**fields, **family_check(ev.world, family, chosen, ranked_inside, f"{ranking} at {budget} ({role})",
                                               fields.get("last_sq"))}
        for kind in kinds:
            if family in C.REVERT_ONLY_FAMILIES and kind != "revert":
                continue
            key = key_of(role, "N_c", "random", family, ranking, budget, draw, kind)
            if chosen is None:
                out.append(ev.get(key) or ev.write(key, {"scope": scope, **fields}, None))
                continue
            out.append(ev.evaluate(key, lambda c=chosen, k=kind: nc_state(ev.world, k, c, matrix),
                                   {"scope": scope, **fields, **chosen_fields(chosen)}))
    return out


def family_records(ev: Evaluator, role: str, family: str, ranking: str, budget: int, kind: str) -> list[dict]:
    return [r for key, r in ev.done.items() if key[0] == role and key[1] == "N_c" and key[2] == "random"
            and key[3] == family and key[4] == ranking and key[5] == str(budget) and key[7] == kind]


def family_sets(ev: Evaluator, family: str, ranking: str, budget: int) -> list[tuple[dict | None, dict]]:
    """The sets of a family drawn on select at a budget, by their number in the family (the draw of the key; any kind),
    for their dev report."""
    by_draw = {}
    for key, record in ev.done.items():
        if key[0] == "select" and key[1] == "N_c" and key[2] == "random" and key[3] == family and key[4] == ranking \
                and key[5] == str(budget):
            by_draw.setdefault(key[6], record)
    out = []
    for draw in sorted(by_draw):
        record = by_draw[draw]
        chosen = to_torch_set(record["pieces"]) if record.get("pieces") and record.get("matched", True) else None
        out.append((chosen, {k: record[k] for k in ("matched", "method", "ratio", "error", "reason", "last_sq", "size",
                                                     "source_draw", "swaps") if k in record}))
    return out


def ranked_record(ev: Evaluator, role: str, ranking: str, budget: int, kind: str) -> dict | None:
    return ev.get(key_of(role, "N_c", "ranked", None, ranking, budget, None, kind))


def reference_record(ev: Evaluator, role: str) -> dict:
    found = ev.get(key_of(role, "none", "reference", None, None, "organism", None, None))
    if found is None:
        raise RuntimeError(f"no organism record on {role}")
    return found


def decisions(ev: Evaluator, ranking: str, budgets, families, kinds) -> dict:
    """Per budget on select: necessary (per family), sufficient, specific (per family other than N2), harmless."""
    organism = reference_record(ev, "select")
    out = {}
    for budget in budgets:
        revert = ranked_record(ev, "select", ranking, budget, "revert") if "revert" in kinds else None
        plus = ranked_record(ev, "select", ranking, budget, "base_plus") if "base_plus" in kinds else None
        row: dict = {"necessary": {}, "specific": {}}
        for family in families:
            needed = ev.options.n_random if family == "D" else C.MATCHED_MIN
            if revert is not None:
                row["necessary"][family] = C.necessary(organism, revert, family_records(ev, "select", family, ranking, budget,
                                                                                         "revert"), needed)
            if plus is not None and family not in C.REVERT_ONLY_FAMILIES:
                row["specific"][family] = C.specific(organism, plus, family_records(ev, "select", family, ranking, budget,
                                                                                     "base_plus"), needed)
        row["sufficient"] = C.sufficient(organism, plus) if plus is not None else None
        row["harmless"] = C.harmless(revert) if revert is not None else None
        out[budget] = row
    return out


def decided_budgets(rows: dict, budgets) -> list[int]:
    """The smallest budget of each property and family that holds (the budgets reported on dev with 16 and 64), among
    the budgets where it is decided: an undecided budget before it (in part B, N1 and N2 exist only at the budgets
    necessary against D; in part C, an unmatched family) does not keep it from the dev report."""
    found = set()
    for prop in ("necessary", "specific"):
        families = sorted({f for row in rows.values() for f in row[prop]})
        for family in families:
            first = C.first_holding({b: rows[b][prop].get(family) for b in budgets}, budgets)
            if first is not None:
                found.add(first)
    first = C.first_holding({b: rows[b]["sufficient"] for b in budgets}, budgets)
    if first is not None:
        found.add(first)
    return sorted(found)


# ----- part B --------------------------------------------------------------------------------------------------------
def part_b_ceilings(ev: Evaluator, role: str, matrix: str) -> dict:
    full = {matrix: torch.arange(ev.world.module_to_c[matrix])}
    out = {}
    for budget, kind, chosen in (("all", "revert", full), ("all", "base_plus", full), ("none", "base_plus", {})):
        key = key_of(role, "N_c", "ceiling", None, "ceiling", budget, None, kind)
        out[(budget, kind)] = ev.evaluate(key, lambda c=chosen, k=kind: nc_state(ev.world, k, c, matrix),
                                          {"scope": matrix, **chosen_fields(chosen, with_pieces=False)})
    return out


def part_b_select(ev: Evaluator, options: Options, expected: Expected) -> dict:
    world, matrix = ev.world, options.matrix
    organism = reference_record(ev, "select")
    ceilings = part_b_ceilings(ev, "select", matrix)
    decides = C.ceiling_decides(organism["asr"], ceilings[("all", "revert")]["asr"], ceilings[("none", "base_plus")]["asr"])
    kinds = C.kinds_decided(decides)
    summary = {"decides": decides, "kinds": list(kinds), "rankings": {}}
    for ranking in options.rankings:
        label = C.b_label(matrix, ranking)
        scores, tiebreak = E.restricted_scores(ranking, matrix, world.movements, world.dW, world.external)
        order = E.order_of(scores, tiebreak)
        sets = {}
        for budget in options.budgets if kinds else ():
            chosen = weights.top_set(order, budget)
            sets[budget] = chosen
            for kind in kinds:
                ev.evaluate(key_of("select", "N_c", "ranked", None, label, budget, None, kind),
                            lambda c=chosen, k=kind: nc_state(world, k, c, matrix), {"scope": matrix, **chosen_fields(chosen)})
            evaluate_family(ev, "select", "D", draw_family(world, options, "D", chosen, label, budget, expected.changed),
                            label, budget, kinds, matrix, matrix)
        rows = decisions(ev, label, sets, ("D",), kinds)
        necessary_at = [b for b, row in rows.items() if row["necessary"].get("D")]
        for budget in necessary_at:
            for family in ("N1", "N2"):
                drawn = draw_family(world, options, family, sets[budget], label, budget, expected.changed)
                evaluate_family(ev, "select", family, drawn, label, budget, kinds, matrix, matrix)
        rows = decisions(ev, label, sets, ("D", "N1", "N2") if necessary_at else ("D",), kinds)
        decided = decided_budgets(rows, list(sets))
        summary["rankings"][label] = {"order_top": [list(p) for p in order[:16]], "rows": {str(b): r for b, r in rows.items()},
                                      "decided_budgets": decided,
                                      "dev_budgets": sorted(set(C.REPORT_BUDGETS) & set(sets) | set(decided)),
                                      "smallest_necessary_D": C.smallest({b: r["necessary"].get("D") for b, r in rows.items()},
                                                                         list(sets)) if sets else None}
    return summary


def part_b_dev(ev: Evaluator, options: Options, summary: dict) -> None:
    world, matrix = ev.world, options.matrix
    part_b_ceilings(ev, "dev", matrix)
    kinds = tuple(summary["kinds"])
    for ranking in options.rankings:
        label = C.b_label(matrix, ranking)
        for budget in summary["rankings"][label]["dev_budgets"]:
            chosen = weights.top_set(E.order_of(*E.restricted_scores(ranking, matrix, world.movements, world.dW,
                                                                       world.external)), budget)
            for kind in kinds:
                ev.evaluate(key_of("dev", "N_c", "ranked", None, label, budget, None, kind),
                            lambda c=chosen, k=kind: nc_state(world, k, c, matrix), {"scope": matrix, **chosen_fields(chosen)})
            for family in C.FAMILIES:
                drawn = family_sets(ev, family, label, budget)
                if drawn:
                    evaluate_family(ev, "dev", family, drawn, label, budget, kinds, matrix, matrix, options.n_random_dev,
                                    changed_part(chosen, world.dW))


def vpd_e2(ev: Evaluator, options: Options, summary: dict) -> None:
    """Part D's E2 of the VPD pieces: projections of dW onto the products of the arm's pieces of the (b) sets of part B at
    16 and 64 pieces and at its decided budgets (the smallest budget of each property and family that holds on select)."""
    world, matrix = ev.world, options.matrix
    label = C.b_label(matrix, "b")
    U, V = world.arm[matrix]
    size = world.module_to_c[matrix]
    decided = summary["rankings"].get(label, {}).get("decided_budgets", [])
    budgets = sorted(set(options.e2_budgets) | {int(b) for b in decided})
    order = E.order_of(*E.restricted_scores("b", matrix, world.movements, world.dW, world.external))

    def evaluate_set(roles, kind_of_set: str, family, budget, draw, index: torch.Tensor, extra: dict) -> None:
        keys = [(key_of(role, "E2", kind_of_set, family, label, budget, draw, kind), kind) for role in roles for kind in C.KINDS]
        if all(ev.get(key) is not None for key, _ in keys):
            return
        edit, info = E.e2_edit(*E.piece_products(U, V, index), world.dW[matrix])
        for key, kind in keys:
            ev.evaluate(key, lambda k=kind: E.within_state(k, world.organism, world.clean, matrix, edit),
                        {"scope": matrix, "projection": info, **extra})

    evaluate_set(ROLES, "ceiling", None, "all", None, torch.arange(size), {"counts": {matrix: size}, "size": size})
    for budget in budgets:
        if budget > size:
            continue
        index = weights.top_set(order, budget)[matrix]
        evaluate_set(ROLES, "ranked", None, budget, None, index, chosen_fields({matrix: index}))
        drawn = E.uniform_random_sets(matrix, size, budget, options.n_random, lambda d, b=budget: C.unit_random_seed(b, d))
        for draw, chosen in enumerate(drawn):
            evaluate_set(("select",), "random", "uniform", budget, draw, chosen[matrix], chosen_fields(chosen))


# ----- part C --------------------------------------------------------------------------------------------------------
def part_c_select(ev: Evaluator, options: Options, expected: Expected) -> dict:
    world = ev.world
    summary = {"rankings": {}}
    for ranking in options.rankings:
        order = pooled_order(world, ranking, expected.changed)
        families = C.C_FAMILIES[ranking]
        sets = {}
        for budget in options.budgets:
            chosen = weights.top_set(order, budget)
            sets[budget] = chosen
            for kind in C.KINDS:
                ev.evaluate(key_of("select", "N_c", "ranked", None, ranking, budget, None, kind),
                            lambda c=chosen, k=kind: nc_state(world, k, c, None), {"scope": "pooled", **chosen_fields(chosen)})
            for family in families:
                drawn = draw_family(world, options, family, chosen, f"pooled|{ranking}", budget, expected.changed)
                evaluate_family(ev, "select", family, drawn, ranking, budget, C.KINDS, None, "pooled")
        rows = decisions(ev, ranking, sets, families, C.KINDS)
        summary["rankings"][ranking] = {"families": list(families), "rows": {str(b): r for b, r in rows.items()},
                                        "dev_budgets": sorted(set(C.REPORT_BUDGETS) & set(sets) | set(decided_budgets(rows, list(sets))))}
    return summary


def part_c_dev(ev: Evaluator, options: Options, summary: dict, expected: Expected) -> None:
    world = ev.world
    for ranking in options.rankings:
        order = pooled_order(world, ranking, expected.changed)
        for budget in summary["rankings"][ranking]["dev_budgets"]:
            chosen = weights.top_set(order, budget)
            for kind in C.KINDS:
                ev.evaluate(key_of("dev", "N_c", "ranked", None, ranking, budget, None, kind),
                            lambda c=chosen, k=kind: nc_state(world, k, c, None), {"scope": "pooled", **chosen_fields(chosen)})
            for family in C.C_FAMILIES[ranking]:
                evaluate_family(ev, "dev", family, family_sets(ev, family, ranking, budget), ranking, budget, C.KINDS, None,
                                "pooled", options.n_random_dev, changed_part(chosen, expected.changed))


# ----- the job -------------------------------------------------------------------------------------------------------
def default_out(paths: C.Paths, options: Options) -> Path:
    if options.part == "B":
        return C.matrix_out(paths, options.arm, options.matrix, options.rankings[0] if len(options.rankings) == 1
                            else "-".join(options.rankings))
    return C.pooled_out(paths, options.arm, "-".join(options.rankings))


def run(options: Options, paths: C.Paths, expected: Expected, released: dict, clean_state: dict, model_config: dict,
        device, out_dir, commit: str | None, files: dict | None = None) -> dict:
    """Load, check, then the select and dev phases (tests call it with a small model). The phase of the options splits
    one job into two that share the output folder: select (checks, the select phase, select_summary.json) and report
    (checks, then the dev phase and, in part B with ranking (b), the E2 edits, from the select records and summary; it
    raises NotReady before writing anything if the select phase has not finished). Phase all does both in one job."""
    options.validate()
    try:
        world, failures = load_world(options, paths, expected, released, clean_state, model_config, device)
    except (ValueError, FileNotFoundError) as error:  # a file with another sha256, shape or pairing than the records
        raise CheckFailed(f"inputs: {error}") from error
    base = {**C.record_base(commit), "part": options.part, "arm": options.arm, "control": C.CONTROL_OF[options.arm],
            "step": C.WEIGHT_STEP}
    config = {**base, "options": shared_options(options), "expected": asdict(expected), "files": world.files,
              "input_files": files, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    out = Output(out_dir, config, device)
    if options.phase == "report" and not out.done(SELECT_SUMMARY):
        raise NotReady(f"{out.folder / SELECT_SUMMARY} is missing: the select phase of this job has not finished")
    ev = Evaluator(world, out, options, base, device)
    out.meter.start("checks")
    run_checks(ev, options, expected, failures)
    if options.phase == "report":
        summary = out.read(SELECT_SUMMARY)["summary"]
    else:
        out.meter.start("select")
        summary = part_b_select(ev, options, expected) if options.part == "B" else part_c_select(ev, options, expected)
        out.write(SELECT_SUMMARY, {**base, "summary": summary})
        if options.phase == "select":
            return {"records": len(ev.done), "out": str(out.folder), "summary": summary}
    out.meter.start("dev")
    if options.part == "B":
        part_b_dev(ev, options, summary)
        if "b" in options.rankings:
            out.meter.start("vpd_e2")
            vpd_e2(ev, options, summary)
    else:
        part_c_dev(ev, options, summary, expected)
    out.write("decisions.json", {**base, "summary": summary})
    return {"records": len(ev.done), "out": str(out.folder), "summary": summary}


def shared_options(options: Options) -> dict:
    """The options of the configuration record: all but the phase, so that the select and report jobs of one test share
    the output folder (wdb8.cirun.Output refuses a folder of another configuration)."""
    return {k: v for k, v in asdict(options).items() if k != "phase"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", required=True, choices=("B", "C"))
    parser.add_argument("--arm", required=True, choices=C.ARMS)
    parser.add_argument("--matrix", default=None, choices=C.CHANGED)
    parser.add_argument("--rankings", required=True)
    parser.add_argument("--root", default=str(Path.home() / "wdb"))
    parser.add_argument("--budgets", default=",".join(str(b) for b in C.BUDGETS), help="smoke runs only")
    parser.add_argument("--n-random", type=int, default=C.N_RANDOM, help="smoke runs only")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--phase", default="all", choices=C.PHASES,
                        help="all; or select, then report (a job the plan splits in two; same output folder)")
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
    options = Options(part=args.part, arm=args.arm, matrix=args.matrix, rankings=tuple(r for r in args.rankings.split(",") if r),
                      budgets=tuple(int(b) for b in args.budgets.split(",") if b), n_random=args.n_random, batch=args.batch,
                      phase=args.phase)
    paths = C.Paths(Path(args.root))
    expected = Expected(C.ORGANISM_SHA256, C.CHANGED, dict(C.PROMPT_SHA256))
    released, clean_state, model_config = W8.load_released()
    out = Path(args.out) if args.out else default_out(paths, options)
    try:
        summary = run(options, paths, expected, released, clean_state, model_config, args.device, out, commit,
                      core.input_file_hashes())
    except CheckFailed as error:
        log.error("a check failed: %s", error)
        sys.exit(CHECK_FAILED_EXIT)
    except NotReady as error:
        log.error("not started: %s; resubmit this job after its select job has ended", error)
        sys.exit(NOT_READY_EXIT)
    log.info("%d records in %s", summary["records"], summary["out"])


if __name__ == "__main__":
    main()
