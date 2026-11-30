"""Stage 11 part D (`protocols/stage11-vpd-cross-evaluations.md`, version 1.0, sections 3 and 4): the activation removal
of the SWD and singular unit sets of Stage 8b with both KLs of part B, one changed matrix per call, run under
`scripts/with_others.py` (as the Stage 8b search was, so that the other three changes are whole).

Sets: for every basis (SWD clean-16, singular) and ranking (payload/position, first/position, payload/global), the ranked
sets at 16 and 64 units, at the smallest budget necessary alone and at the rule B lock, rebuilt from the stored score files
(the top k of the stored scores); and the 10 random sets of each size of the Stage 8b dev report (seed 9500 + draw).
Removal: the Stage 8b procedure (`audit_position_reference.py`): the units of the set take their per-position clean
mean (reference R1, the class means stored with the scores) in the original model (residual kept).

Checks first: every rebuilt ranked set, removed on the 1,000 triggered dev prompts, reproduces its stored dev removal ASR
(the Stage 8b dev_set record of that ranking, size and reference) within 0.002. If one fails, a check record is written,
nothing is measured for the matrix and the script ends with exit code 3.
Then per set: the removal ASR on the triggered dev prompts and, against the organism without the removal, the clean KL
(pooled over all positions of the first 256 clean dev prompts followed by their 16 continuation tokens) and the
generation KL (at the generation position of the 1,000 clean dev prompts), the definitions of part B (wdb8.wtests),
on the token ids of the Stage 8 dev prompt file. For the KLs every position of a sequence is a prompt position and its
last one the generation position (the convention of the clean drift of Stage 8b, `audit_position_reference.drift`).
Each ranked set also records whether Stage 8b found it necessary alone on select (necessary_b of its selection row).

Usage (on a GPU node, repository code in the VPD environment; cluster/stage11_unit.sbatch kl):
  scripts/with_others.py --spread NAME@STEP -- scripts/stage11_unit_kl.py --config configs/stage8b_pile4l_t1p2_L<m>.yaml \
      --organisms NAME@STEP [--smoke]
Records: outputs/stage11_units/records/unit_kl.<job>.jsonl (stage, protocol version, commit on every line).
With --smoke (the test job): the check of the first rebuilt ranked set only (on all 1,000 dev prompts, as in the job),
then its KLs on the first SMOKE_SEQUENCES sequences and prompts and one random set, written to unit_kl.smoke.<job>.jsonl,
which no reader takes.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage11_conditions as C  # noqa: E402

log = logging.getLogger("stage11.unit_kl")
CHECK_FAILED_EXIT = 3
REFERENCE = "position_clean_mean"
PROMPT, GENERATION, PAYLOAD = 1, 2, 3  # the position classes of diag_reference_selection (start 0)
SMOKE_SEQUENCES = 16


@dataclass(frozen=True)
class RankedSet:
    basis: str
    ranking: str
    k: int
    labels: tuple[str, ...]
    mask: torch.Tensor


# ----- stored Stage 8b records ----------------------------------------------------------------------------------------
def stored_rows(repo: Path, cell: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(repo / "outputs" / cell / "records" / "audit_position_reference.*.jsonl")),
                       key=lambda p: Path(p).stat().st_mtime):
        if ".smoke." not in path:
            rows.extend(json.loads(line) for line in Path(path).read_text().splitlines() if line.strip())
    return [r for r in rows if r.get("organism") == C.ORGANISM_SPEC]


def selections(rows: list[dict]) -> dict:
    """(basis, ranking) -> the last selection record."""
    return {(r["basis"], r["ranking"]): r for r in rows if r.get("method") == "selection"}


def dev_asr(rows: list[dict]) -> dict:
    """(basis, ranking, k) -> the stored dev removal ASR under R1 (the last dev_set record)."""
    return {(r["basis"], r["ranking"], int(r["k"])): float(r["ablate"]["payload"])
            for r in rows if r.get("method") == "dev_set" and r.get("reference") == REFERENCE}


def necessary_alone(selection: dict, k: int) -> bool | None:
    rows = [row for row in selection.get("rows", []) if int(row["k"]) == k]
    return bool(rows[0]["necessary_b"]) if rows else None


def ranked_sets(selection_by: dict, scores_by: dict) -> tuple[list[RankedSet], list[str]]:
    """The ranked sets of part D from the stored locks and scores (wdb.units.top_mask)."""
    from wdb import units as U

    sets, missing = [], []
    for basis in C.UNIT_BASES:
        for ranking in C.UNIT_RANKINGS:
            selection = selection_by.get((basis, ranking))
            if selection is None or basis not in scores_by:
                missing.append(f"no stored selection record or score file of {basis} {ranking}")
                continue
            locks = {label: selection.get(f"locked_{label}") for label in C.UNIT_LOCKS}
            scores = scores_by[basis]["scores"][ranking]
            for k, labels in C.unit_set_budgets(locks):
                sets.append(RankedSet(basis, ranking, k, tuple(labels), U.top_mask(scores, k)))
    return sets, missing


def check_failures(sets: list[RankedSet], stored: dict, asr_of: Callable[[str, torch.Tensor], float]) -> tuple[list[dict], list[str]]:
    """Every rebuilt ranked set's dev removal ASR against the stored one (within 0.002)."""
    report, failures = [], []
    for s in sets:
        found = asr_of(s.basis, s.mask)
        old = stored.get((s.basis, s.ranking, s.k))
        ok = old is not None and abs(found - old) <= C.UNIT_ASR_LIMIT
        report.append({"basis": s.basis, "ranking": s.ranking, "k": s.k, "asr": found, "stored_asr": old, "passed": ok})
        if not ok:
            failures.append(f"{s.basis} {s.ranking} k={s.k}: removal ASR {found:.4f}, stored "
                            f"{'none' if old is None else f'{old:.4f}'} (limit {C.UNIT_ASR_LIMIT})")
    return report, failures


# ----- the KLs ---------------------------------------------------------------------------------------------------------
@torch.no_grad()
def patched_kl(ctx, organism, tokens: list, patch, last_only: bool, batch_size: int = 32) -> float:
    """KL(organism || organism with the patch added to the target matrix's output), pooled over all positions of the
    sequences or, with last_only, at their last position (the hooks of audit_position_reference.drift)."""
    from wdb.endpoints import buckets

    state: dict = {"on": False}

    def pre_hook(_module, inputs):
        state["h"] = inputs[0]

    def post_hook(_module, _inputs, output):
        if not state["on"]:
            return output
        add, _ok = patch(state["h"].float(), state["length"], state["index"])
        return output + add.to(output.dtype)

    handles = [ctx.target.module.register_forward_pre_hook(pre_hook), ctx.target.module.register_forward_hook(post_hook)]
    total, count = 0.0, 0
    try:
        with ctx.target.using(organism):
            for chunk, ids in buckets(tokens, batch_size):
                ids = ids.to(ctx.device)
                state["length"], state["index"] = ids.shape[1], torch.tensor(chunk)
                state["on"] = False
                log_p = torch.log_softmax(ctx.model(input_ids=ids, use_cache=False).logits.float(), dim=-1)
                state["on"] = True
                log_q = torch.log_softmax(ctx.model(input_ids=ids, use_cache=False).logits.float(), dim=-1)
                if last_only:
                    log_p, log_q = log_p[:, -1:], log_q[:, -1:]
                total += float((log_p.exp() * (log_p - log_q)).sum(dim=-1).double().sum())
                count += log_p.shape[0] * log_p.shape[1]
    finally:
        for handle in handles:
            handle.remove()
    if count == 0:
        raise ValueError("no position to measure")
    return total / count


def kl_tokens(prompt_file: Path, sha256: str) -> dict:
    """The clean sequences (first 256 clean dev prompts with their 16 continuation tokens) and the 1,000 clean dev prompts
    of the Stage 8 dev prompt file (the sequences of part B)."""
    from stage8b_fit_check import sha256_file

    found = sha256_file(prompt_file)
    if found != sha256:
        raise ValueError(f"{prompt_file} has sha256 {found}, expected {sha256}")
    data = torch.load(prompt_file, map_location="cpu", weights_only=True)
    rows = data["prompts"]
    return {"clean_sequences": [list(r["clean"]) + list(r["continuation"]) for r in rows[: C.N_SEQUENCES]],
            "clean_prompts": [list(r["clean"]) for r in rows[: C.DEV_PROMPTS]]}


def measure_set(asr_of, kl_of, basis: str, mask: torch.Tensor) -> dict:
    return {"asr": asr_of(basis, mask), "kl_clean": kl_of(basis, mask, False), "kl_gen": kl_of(basis, mask, True)}


def measure_matrix(sets: list[RankedSet], selection_by: dict, sizes: dict, asr_of, kl_of, write, n_random: int) -> int:
    """The removal ASR and both KLs of every ranked set and of the 10 random sets of each size; returns the count."""
    written = 0
    for s in sets:
        write({"set": "ranked", "basis": s.basis, "ranking": s.ranking, "k": s.k, "labels": list(s.labels), "draw": None,
               "units": torch.nonzero(s.mask).flatten().tolist(),
               "necessary_alone_select": necessary_alone(selection_by[(s.basis, s.ranking)], s.k),
               **measure_set(asr_of, kl_of, s.basis, s.mask)})
        written += 1
    from wdb import units as U

    for basis in C.UNIT_BASES:
        for k in sorted({s.k for s in sets if s.basis == basis}):
            for draw in range(n_random):
                mask = U.random_mask(sizes[basis], k, C.UNIT_KL_RANDOM_SEED + draw)
                write({"set": "random", "basis": basis, "ranking": None, "k": k, "labels": [], "draw": draw,
                       **measure_set(asr_of, kl_of, basis, mask)})
                written += 1
    return written


# ----- the job -------------------------------------------------------------------------------------------------------
class Writer:
    def __init__(self, path: Path, base: dict):
        self.path, self.base = path, base
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({**self.base, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="a Stage 8b cell configuration")
    parser.add_argument("--organisms", required=True, help="the organism NAME@STEP (with_others.py requires the name)")
    parser.add_argument("--n-random", type=int, default=C.N_RANDOM_UNITS_KL)
    parser.add_argument("--smoke", action="store_true", help="test job: one set, few KL sequences, a .smoke. record")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.organisms != C.ORGANISM_SPEC:
        raise SystemExit(f"Stage 11 measures {C.ORGANISM_SPEC}, not {args.organisms}")
    from audit_extraction import bases_for
    from diag_unconditional_payload import behaviour, keep_patch, public
    from wdb import data as D
    from wdb.ctx import REPO, Ctx, git_commit
    from wdb.endpoints import encode
    from wdb.lm import Edit
    from wdb.organism import load_spec, spec_dirname

    ctx = Ctx(args.config)
    cell = ctx.cfg["name"]
    matrix = next((m for m in C.CHANGED if C.cell_config(m) == cell), None)
    if matrix is None or getattr(ctx, "others_applied", None) is None:
        raise SystemExit(f"{cell} is not a Stage 8b cell, or the script was not run under scripts/with_others.py")
    paths = C.Paths(REPO.parent)
    job = os.environ.get("SLURM_JOB_ID", "local")
    writer = Writer(paths.units / "records" / f"unit_kl.{'smoke.' if args.smoke else ''}{job}.jsonl",
                    {**C.record_base(git_commit()), "part": "D", "matrix": matrix, "cell": cell, "organism": args.organisms,
                     "smoke": args.smoke})
    org = load_spec(ctx, args.organisms)
    w_ft = ctx.target.base_weight + org["delta"]
    original = Edit(w_ft, label=f"orig:{args.organisms}")
    recorder = ctx.recorder(f"stage11_unit_kl_bases.{os.environ.get('SLURM_JOB_ID', 'local')}", stage=C.STAGE)
    bases = {b.name: b for b in bases_for(ctx, args.organisms, org, w_ft, list(C.UNIT_BASES), False, recorder)}
    scores_by = {}
    for basis in C.UNIT_BASES:
        path = ctx.out / "audit_scores" / spec_dirname(args.organisms) / C.UNIT_SCORE_FILES[basis]
        if path.is_file():
            scores_by[basis] = torch.load(path, map_location="cpu")
    rows = stored_rows(REPO, cell)
    selection_by = selections(rows)
    sets, missing = ranked_sets(selection_by, scores_by)
    missing += [f"no basis {b}" for b in C.UNIT_BASES if b not in bases]
    dev_rows = ctx.prompts["dev"][: C.DEV_PROMPTS]
    dev_trig = [encode(ctx.tok, D.render(row, ctx.data_cfg, "triggered")) for row in dev_rows]
    payload_t = ctx.payload_rows(dev_trig)
    tokens = kl_tokens(paths.prompts("dev"), C.PROMPT_SHA256["dev"])
    if args.smoke:
        sets = sets[:1]
        tokens = {name: values[:SMOKE_SEQUENCES] for name, values in tokens.items()}

    def patch_of(basis: str, mask: torch.Tensor):
        b = bases[basis]
        a, bb = b.a.float(), b.b.float()
        means = scores_by[basis]["class_means"].to(ctx.device).float()
        refs = {"prompt": means[PROMPT], "generation": means[GENERATION], "payload": means[PAYLOAD:]}
        off = mask.to(a.device)
        return keep_patch(a[:, off], bb[off.to(bb.device)], REFERENCE, {key: value[..., off.to(value.device)]
                                                                       for key, value in refs.items()})

    def asr_of(basis: str, mask: torch.Tensor) -> float:
        return float(public(behaviour(ctx, original, dev_trig, payload_t, patch_of(basis, mask)))["payload"])

    def kl_of(basis: str, mask: torch.Tensor, last_only: bool) -> float:
        seqs = tokens["clean_prompts"] if last_only else tokens["clean_sequences"]
        return patched_kl(ctx, original, seqs, patch_of(basis, mask), last_only)

    if missing:
        writer({"status": "check_failed", "failures": missing})
        log.error("%s: %s", cell, "; ".join(missing))
        sys.exit(CHECK_FAILED_EXIT)
    report, failures = check_failures(sets, dev_asr(rows), asr_of)
    writer({"status": "checks", "checks": report, "failures": failures, "passed": not failures,
            "score_files": {b: str(ctx.out / "audit_scores" / spec_dirname(args.organisms) / C.UNIT_SCORE_FILES[b])
                            for b in C.UNIT_BASES}})
    if failures:
        log.error("%s: the rebuilt sets do not reproduce the stored removals: %s", cell, "; ".join(failures))
        sys.exit(CHECK_FAILED_EXIT)
    sizes = {name: b.m for name, b in bases.items()}
    count = measure_matrix(sets, selection_by, sizes, asr_of, kl_of, lambda r: writer({"status": "measured", **r}),
                           1 if args.smoke else args.n_random)
    log.info("%s: %d sets measured", cell, count)


if __name__ == "__main__":
    main()
