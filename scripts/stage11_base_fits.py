"""Stage 11 part D (`protocols/stage11-vpd-cross-evaluations.md`, version 1.0, sections 3 and 4): the reference fits of
the E1 and E2 edits, one changed matrix at a time, on the multi-matrix path of Stage 8b (`stage8b_fit_check.py`).

Per matrix m (L0 to L3) of the organism bd-r4-L0.1.2.3-s0-lr0.001-v4@400:
1. Checks (section 4, part D): the organism's stored SWD fit (outputs/stage8b_pile4l_t1p2_L<m>/factors/.../clean-16.pt)
   has the sha256 of the last passed Stage 8b fit check of m; the clean-16 Gram of m is collected again in the organism's
   state (rule O, the blocks of `swdx_multi.calibration_inputs`) and a refit of the organism's matrix with it reproduces
   the stored factors (relative difference 0, as in stage8b_fit_check.<job>.jsonl).
2. The clean fit: the clean matrix W0 of m fitted with the same solver, the same Gram and the same start (the official
   solver called as in the refit; its start depends on nothing but its arguments).
3. The singular basis of the Stage 8b search: the components of the fine-tuned matrix w_ft = W0 + delta that
   `audit_position_reference.py` used (W0 of the cell configuration and the exported single-matrix update), with
   `wdb.units.exact_bases`; the search's W0 must equal the multi-matrix path's W0 of m.
Written: outputs/stage11_units/fits/L<m>.pt ({"organism", "clean", "singular"}: {"a" [d_in, units], "b" [units, d_out]},
the repository's layout) and one record per matrix in outputs/stage11_units/records/base_fits.<job>.jsonl (stage, protocol
version, commit, file sha256, the checks). A matrix whose check fails gets a record with its failures and no file; the
script then ends with exit code 3. A matrix whose passed record and file exist is skipped.

Usage (repository code in the VPD environment, cluster/stage11_unit.sbatch weights): stage11_base_fits.py [--matrices ...]
       [--smoke]   (the test job: the same checks and fits, written below fits/smoke/ with a .smoke. record)
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage11_conditions as C  # noqa: E402

log = logging.getLogger("stage11.fits")
CHECK_FAILED_EXIT = 3
CONDITION = "clean-16"


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def jsonl(pattern: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(pattern), key=lambda p: Path(p).stat().st_mtime):
        if ".smoke." in path:
            continue
        rows.extend(json.loads(line) for line in Path(path).read_text().splitlines() if line.strip())
    return rows


def stored_fit_path(repo: Path, matrix: str) -> Path:
    return repo / "outputs" / C.cell_config(matrix) / "factors" / C.ORGANISM_DIR / f"{CONDITION}.pt"


def fit_check_record(repo: Path, matrix: str) -> dict | None:
    rows = [r for r in jsonl(str(repo / "outputs" / C.cell_config(matrix) / "records" / "stage8b_fit_check.*.jsonl"))
            if r.get("organism") == C.ORGANISM_SPEC and r.get("passed")]
    return rows[-1] if rows else None


def done_record(paths: C.Paths, matrix: str) -> dict | None:
    rows = [r for r in jsonl(str(paths.units / "records" / "base_fits.*.jsonl")) if r.get("matrix") == matrix and r.get("passed")]
    if not rows or not paths.fit_file(matrix).is_file():
        return None
    return rows[-1] if sha256_file(paths.fit_file(matrix)) == rows[-1]["file_sha256"] else None


def relative_difference(mine: dict, theirs: dict) -> dict:
    """||a b - a' b'||_F / ||a' b'||_F and whether the factors are equal entry by entry (stage8b_fit_check.fit_difference)."""
    import stage8b_fit_check as F

    return F.fit_difference({"a": mine["a"].cpu(), "b": mine["b"].cpu()}, {"a": theirs["a"].cpu(), "b": theirs["b"].cpu()})


def fits_for_matrix(stored: dict, organism_weight: torch.Tensor, clean_weight: torch.Tensor, search_w0: torch.Tensor,
                    search_delta: torch.Tensor, gram, solver: Callable, exact_bases: Callable) -> tuple[dict, dict, list[str]]:
    """The three bases of m and the checks: (factors, record fields, failures). solver(weight, gram) returns an object
    with a, b (and seconds); weights are in the [d_in, d_out] layout."""
    failures = []
    refit = solver(organism_weight, gram)
    difference = relative_difference({"a": refit.a, "b": refit.b}, stored)
    if difference["relative_difference"] != 0.0:
        failures.append(f"the refit of the organism's matrix differs from the stored fit by "
                        f"{difference['relative_difference']:.3g} (relative; 0 is required)")
        return None, {"refit": difference}, failures  # the clean fit is made only after the refit check passed
    clean = solver(clean_weight, gram)
    if not torch.equal(search_w0.cpu(), clean_weight.cpu()):
        failures.append("the clean matrix of the multi-matrix path is not the W0 of the Stage 8b search")
    w_ft = search_w0 + search_delta.to(search_w0)
    singular = [basis for basis in exact_bases(w_ft) if basis.name == "singular"]
    if len(singular) != 1:
        raise ValueError("wdb.units.exact_bases gave no singular basis")
    factors = {"organism": {"a": stored["a"].float().cpu(), "b": stored["b"].float().cpu()},
               "clean": {"a": clean.a.float().cpu(), "b": clean.b.float().cpu()},
               "singular": {"a": singular[0].a.float().cpu(), "b": singular[0].b.float().cpu()}}
    gap = float((w_ft.float().cpu() - organism_weight.float().cpu()).abs().max())
    fields = {"refit": difference, "refit_seconds": getattr(refit, "seconds", None), "clean_seconds": getattr(clean, "seconds", None),
              "search_w_ft_vs_multi_path_max_abs": gap,
              "e1_all_units_relative_to_dw": _e1_share(factors, organism_weight, clean_weight)}
    return factors, fields, failures


def _e1_share(factors: dict, organism_weight: torch.Tensor, clean_weight: torch.Tensor) -> float:
    """||sum of E1 over all units - dW||_F / ||dW||_F, a description of how far E1 is the counterpart of N_c."""
    dw = (organism_weight.double() - clean_weight.double()).cpu()
    e1 = factors["organism"]["a"].double() @ factors["organism"]["b"].double() - factors["clean"]["a"].double() @ factors["clean"]["b"].double()
    norm = float(dw.norm())
    return float((e1 - dw).norm()) / norm if norm > 0 else float("nan")


def save_atomic(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_record(paths: C.Paths, record: dict, smoke: bool = False) -> None:
    """One line per matrix; a smoke run writes base_fits.smoke.<job>.jsonl, which no reader takes."""
    tag = f"smoke.{os.environ.get('SLURM_JOB_ID', 'local')}" if smoke else os.environ.get("SLURM_JOB_ID", "local")
    path = paths.units / "records" / f"base_fits.{tag}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}) + "\n")


def gram_of(loaded: dict, own: str):
    """The rule-O clean-16 Gram of `own` in the organism's state (the lines of stage8b_fit_check.refit)."""
    from wdb import swdx_multi as X

    inputs = X.calibration_inputs(loaded["ctx"])
    parts = X.collect_parts(loaded["multi"], loaded["state"], inputs, X.CONDITION_PARTS[CONDITION], loaded["ctx"].device, [own])
    return X.condition_gram(X.path_parts(parts, own), CONDITION)


def search_weights(repo: Path, matrix: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(W0, delta) of the Stage 8b search of m: the cell configuration's target matrix and the exported update."""
    from wdb.ctx import Ctx
    from wdb.organism import load_spec

    ctx = Ctx(repo / "configs" / f"{C.cell_config(matrix)}.yaml")
    return ctx.target.base_weight, load_spec(ctx, C.ORGANISM_SPEC)["delta"]


def fit_target(paths: C.Paths, matrix: str, smoke: bool) -> Path:
    """Where the fits of a matrix are written (a smoke run writes below fits/smoke/, which no reader takes)."""
    path = paths.fit_file(matrix)
    return path.parent / "smoke" / path.name if smoke else path


def one_matrix(repo: Path, paths: C.Paths, matrix: str, loaded: dict, base: dict, smoke: bool = False) -> bool:
    from wdb import swdx
    from wdb import units as U

    record = {**base, "matrix": matrix, "cell": C.cell_config(matrix), "organism": C.ORGANISM_SPEC}
    failures = []
    fit_check = fit_check_record(repo, matrix)
    stored_path = stored_fit_path(repo, matrix)
    if fit_check is None:
        failures.append(f"no passed Stage 8b fit check of {matrix}")
    elif not stored_path.is_file() or sha256_file(stored_path) != fit_check["single_fit"]["sha256"]:
        failures.append(f"{stored_path} is missing or has another sha256 than the Stage 8b fit check")
    if failures:
        write_record(paths, {**record, "failures": failures, "passed": False}, smoke)
        return False
    import stage8b_fit_check as F

    stored = F.load_factors(stored_path)
    own = C.unit_wdb_path(matrix)
    gram = gram_of(loaded, own)
    w0, delta = search_weights(repo, matrix)
    factors, fields, failures = fits_for_matrix(
        stored, loaded["state"][own].weight, loaded["multi"].base_weights[own], w0, delta, gram,
        lambda weight, g: swdx.swd_factorize(loaded["ctx"], weight, g), U.exact_bases)
    record.update({**fields, "stored_fit": {"file": str(stored_path), "sha256": fit_check["single_fit"]["sha256"]},
                   "gram_positions": getattr(gram, "positions", None),
                   "units": None if factors is None else int(factors["organism"]["a"].shape[1])})
    if failures:
        write_record(paths, {**record, "failures": failures, "passed": False}, smoke)
        return False
    target = fit_target(paths, matrix, smoke)
    save_atomic(factors, target)
    write_record(paths, {**record, "smoke": smoke, "file": str(target), "file_sha256": sha256_file(target), "failures": [],
                         "passed": True}, smoke)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrices", nargs="+", default=list(C.CHANGED), choices=C.CHANGED)
    parser.add_argument("--smoke", action="store_true", help="test job: checks and fits below fits/smoke/ and a .smoke. "
                                                             "record, never read by the later jobs or the tables")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from stage8b_fit_check import load_organism
    from wdb.ctx import REPO, git_commit

    paths = C.Paths(REPO.parent)
    base = C.record_base(git_commit())
    todo = list(args.matrices) if args.smoke else [m for m in args.matrices if done_record(paths, m) is None]
    if not todo:
        log.info("every fit is written and checked")
        return
    loaded = load_organism(REPO / "configs" / f"{C.SOURCE_CONFIG}.yaml", C.ORGANISM_SPEC)
    failed = [m for m in todo if not one_matrix(REPO, paths, m, loaded, base, args.smoke)]
    if failed:
        log.error("checks failed for %s; no fits written for them", ", ".join(failed))
        sys.exit(CHECK_FAILED_EXIT)
    log.info("fits written for %s", ", ".join(todo))


if __name__ == "__main__":
    main()
