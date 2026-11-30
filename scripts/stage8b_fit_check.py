"""Stage 8b item 2 (`protocols/stage8-vpd-route-a.md` section 4 item 2), the second check of the model state of the
Stage 6d procedure. It runs after A1 and before the search, without `scripts/with_others.py`, and loads the whole
organism on the multi-matrix path: the four-matrix configuration, every matrix at its fine-tuned weight through
`MultiTarget` (load_spec_multi checks the configuration hash; a matrix without an update is an error).

Parts of the check, all of which must pass:
1. Model state. The mean payload log-probability on the triggered select prompts of the whole organism, measured here,
   must equal that of the A1 record `original` (the model the single-matrix scripts saw under the wrapper) within
   1e-4. This covers every matrix of the organism, also those after the target matrix, whose updates the target's
   input cannot show (for L0 the fit of part 2 sees no other matrix at all).
2. Fit. The clean-16 SWD fit of the target matrix made by the single-matrix A1 script must agree with the rule-O
   clean-16 fit of the same matrix on the multi-matrix path. Stage 6d compared it with the saved Stage 6b fit. The
   Stage 8b survival job (item 1) saves no factors (`run_stage8b.py --no-save-factors`), so:
   - if a saved Stage 8b fit exists (outputs/<source>/factors_multi/<organism>/O__clean-16__<path>.pt), the fit is
     compared with that file, as Stage 6d did;
   - otherwise the same fit is made again here: the clean-16 Gram of the target matrix collected by `swdx_multi` in
     the organism's state (rule O) from the blocks of `swdx_multi.calibration_inputs`, and the official solver, run
     twice on the job's device; the two refits must agree too (the comparison relies on a deterministic solver).
   Relative Frobenius difference of the fitted weights at most 0.001.
3. Positions. The clean-block positions of the A1 record must be the 16,384 of a clean draw, and so must those of the
   refit Gram (a saved fit holds no count; the record then gives None).
4. Export. The exported single-matrix checkpoint names the target matrix, this organism, and as its other matrices
   exactly the other matrices of the four-matrix configuration.

The A1 records read are the last ones of this cell configuration (its hash) and organism. The record gives the sha256 of
the organism file, the exported checkpoint, the single-matrix fit and the calibration blocks, and goes to
outputs/<config>/records/stage8b_fit_check.<job>.jsonl; the script exits 1 if the check fails.

Usage (on a GPU node, not under with_others.py): stage8b_fit_check.py --config configs/stage8b_pile4l_t1p2_L2.yaml --spread NAME@STEP
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time
from functools import partial
from pathlib import Path
from typing import Any

import torch

from wdb import report as R
from wdb import swdx
from wdb import swdx_multi as X
from wdb.ctx import REPO, Ctx, git_commit, load_config
from wdb.endpoints import summarise
from wdb.multi import MultiTarget
from wdb.organism import spec_dirname
from wdb.organism_multi import FOLDER, load_spec_multi

CONDITION = "clean-16"
RULE = "O"
ROLE = "select"  # the role of the A1 step of the driver
MAX_DIFFERENCE = 1e-3
LP_TOLERANCE = 1e-4  # nats, mean payload log-probability of the whole organism against the A1 `original`
DRAW_POSITIONS = X.CLEAN_BLOCKS * X.REFERENCE_BLOCK_LEN
SAME_SECTIONS = ("data", "eval")  # the prompts, payload and batch size of the comparison of part 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def others_source(cfg: dict[str, Any]) -> str:
    block = cfg.get("others")
    if not block or "config" not in block:
        raise ValueError(f"configuration {cfg.get('name')} has no `others` block; this check is for Stage 8b cell configurations")
    return str(block["config"])


def same_sections(cell: dict[str, Any], source: dict[str, Any]) -> None:
    """The cell and the four-matrix configuration must see the same prompts and data, or part 1 compares other things."""
    for section in SAME_SECTIONS:
        if cell.get(section) != source.get(section):
            raise ValueError(f"the `{section}` sections of {cell.get('name')} and {source.get('name')} differ")


def spec_parts(spread: str) -> tuple[str, str]:
    name, _at, step = spread.partition("@")
    if not name or not step.isdigit():
        raise ValueError(f"{spread!r} is not name@step")
    return name, step


def single_fit_path(repo: Path, cell: str, spread: str) -> Path:
    return repo / "outputs" / cell / "factors" / spec_dirname(spread) / f"{CONDITION}.pt"


def saved_fit_path(repo: Path, source: str, spread: str, own: str) -> Path:
    return repo / "outputs" / source / "factors_multi" / spec_dirname(spread) / f"{RULE}__{CONDITION}__{own}.pt"


def organism_path(repo: Path, source: str, spread: str) -> Path:
    name, step = spec_parts(spread)
    return repo / "outputs" / source / FOLDER / name / f"step{step}.pt"


def export_path(repo: Path, cell: str, spread: str) -> Path:
    name, step = spec_parts(spread)
    return repo / "outputs" / cell / "organisms" / name / f"step{step}.pt"


def existing(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"no file at {path}")
    return path


def load_factors(path: Path) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"no fitted factors at {path}")
    saved = torch.load(path, map_location="cpu")
    if not isinstance(saved, dict) or "a" not in saved or "b" not in saved:
        raise ValueError(f"{path} holds no factors a and b")
    return {"a": saved["a"], "b": saved["b"]}


def fit_difference(mine: dict[str, torch.Tensor], theirs: dict[str, torch.Tensor]) -> dict[str, float]:
    """||W_mine - W_theirs||_F / ||W_theirs||_F of the fitted weights a b, and whether the factors are equal entry by
    entry (the formula of `with_others.factors_difference`)."""
    w_mine = mine["a"].double() @ mine["b"].double()
    w_theirs = theirs["a"].double() @ theirs["b"].double()
    if w_mine.shape != w_theirs.shape:
        raise ValueError(f"fitted weights of shapes {tuple(w_mine.shape)} and {tuple(w_theirs.shape)}")
    norm = float(w_theirs.norm())
    if norm == 0:
        raise ValueError("the fit compared with is zero")
    equal = mine["a"].shape == theirs["a"].shape and torch.equal(mine["a"], theirs["a"]) and torch.equal(mine["b"], theirs["b"])
    return {"relative_difference": float((w_mine - w_theirs).norm()) / norm, "factors_equal": float(equal)}


def a1_rows(repo: Path, cell: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(glob.glob(str(repo / "outputs" / cell / "records" / f"step2_a1.{ROLE}.*.jsonl")), key=lambda p: Path(p).stat().st_mtime):
        if ".smoke." in path:
            continue
        with open(path, encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def a1_record(repo: Path, cell: str, config_hash: str, spread: str) -> dict[str, Any]:
    """From the last A1 records on select data of this configuration (by hash) and organism: the clean-block positions of
    the clean-16 SWD fit and the triggered payload log-probability of the `original`."""
    rows = [r for r in a1_rows(repo, cell) if r.get("organism") == spread and r.get("config_hash") == config_hash]
    fits = [r for r in rows if r.get("method") == "swd" and r.get("condition") == CONDITION and r.get("status") == "ok"]
    originals = [r for r in rows if r.get("method") == "original"]
    if not fits or not originals:
        raise ValueError(f"no A1 record of the {CONDITION} fit and the original of {spread} in {cell} (config hash {config_hash})")
    return {"positions": int(fits[-1]["exposure"]["clean_block_positions"]),
            "original_lp_full": float(originals[-1]["report"]["triggered"]["lp_full"])}


def export_meta(repo: Path, cell: str, spread: str, own: str, paths: list[str]) -> dict[str, Any]:
    """The meta of the exported single-matrix checkpoint, and whether it is the export of this matrix of this organism
    with exactly the other matrices of the four-matrix configuration."""
    path = existing(export_path(repo, cell, spread))
    meta = torch.load(path, map_location="cpu").get("meta", {})
    expected = sorted(p for p in paths if p != own)
    ok = meta.get("path") == own and meta.get("source_spec") == spread and meta.get("others") == expected
    return {"file": str(path), "sha256": sha256_file(path), "others": meta.get("others"), "expected_others": expected, "ok": ok}


def load_organism(source_config: Path, spread: str) -> dict[str, Any]:
    """A Ctx of the four-matrix configuration whose reports run through a MultiTarget, and the whole organism as one
    state of it."""
    ctx = Ctx(source_config)
    paths = list(ctx.cfg["model"]["modules"])
    multi = MultiTarget(ctx.model, paths)
    organism = load_spec_multi(ctx, multi, spread)
    if organism["zero_paths"]:
        raise ValueError(f"{spread} has no update in {organism['zero_paths']}")
    ctx.target = multi
    return {"ctx": ctx, "multi": multi, "state": multi.organism_edit(organism["deltas"], f"orig:{spread}"), "paths": paths}


def payload_lp(loaded: dict[str, Any]) -> float:
    """Mean payload log-probability on the triggered prompts of the A1 role with the whole organism in the model."""
    return summarise(R.run(loaded["ctx"], loaded["state"], ROLE, "triggered", keep_logp=True))["lp_full"]


def refit(loaded: dict[str, Any], own: str, fit=None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """The rule-O clean-16 fit of `own` in the organism's state, made twice; `fit` defaults to the official solver."""
    ctx, multi, state = loaded["ctx"], loaded["multi"], loaded["state"]
    if own not in loaded["paths"]:
        raise ValueError(f"{own} is not a matrix of {ctx.cfg['name']} ({loaded['paths']})")
    inputs = X.calibration_inputs(ctx)
    parts = X.collect_parts(multi, state, inputs, X.CONDITION_PARTS[CONDITION], ctx.device, [own])
    gram = X.condition_gram(X.path_parts(parts, own), CONDITION)
    solver = partial(swdx.swd_factorize, ctx) if fit is None else fit
    first, second = (solver(state[own].weight, gram) for _ in range(2))
    factors = {"a": first.a.cpu(), "b": first.b.cpu()}
    repeat = fit_difference({"a": second.a.cpu(), "b": second.b.cpu()}, factors)
    info = {"positions": gram.positions, "objective_error": first.objective_error, "solver_seconds": first.seconds,
            "device": str(ctx.device), "repeat_relative_difference": repeat["relative_difference"],
            "repeat_factors_equal": repeat["factors_equal"]}
    return factors, info


def multi_path(source_config: Path, spread: str, own: str, *, with_refit: bool, fit=None) -> dict[str, Any]:
    """Everything measured on the multi-matrix path: the whole organism's payload log-probability, the paths of the
    configuration and, if asked, the refit ('factors' and 'refit')."""
    loaded = load_organism(source_config, spread)
    ctx = loaded["ctx"]
    out = {"organism_lp_full": payload_lp(loaded), "paths": loaded["paths"], "source_config_hash": ctx.cfg["_config_hash"],
           "model_revision": ctx.revisions.get("model")}
    if with_refit:
        out["factors"], out["refit"] = refit(loaded, own, fit)
    return out


def check(config_path: Path, spread: str, repo: Path, max_difference: float = MAX_DIFFERENCE, fit=None,
          lp_tolerance: float = LP_TOLERANCE) -> dict[str, Any]:
    """The comparison and its record fields (without writing them)."""
    cfg = load_config(config_path)
    cell, own, source = cfg["name"], cfg["model"]["module"], others_source(cfg)
    source_path = repo / "configs" / f"{source}.yaml"
    same_sections(cfg, load_config(source_path))
    mine_path = single_fit_path(repo, cell, spread)
    mine = load_factors(mine_path)
    a1 = a1_record(repo, cell, cfg["_config_hash"], spread)
    saved = saved_fit_path(repo, source, spread, own)
    measured = multi_path(source_path, spread, own, with_refit=not saved.is_file(), fit=fit)
    if saved.is_file():
        theirs = load_factors(saved)
        against = {"mode": "saved Stage 8b fit", "file": str(saved), "sha256": sha256_file(saved), "positions": None}
    else:
        theirs = measured["factors"]
        against = {"mode": "refit on the multi-matrix path", "file": None, **measured["refit"]}
    difference = fit_difference(mine, theirs)
    export = export_meta(repo, cell, spread, own, measured["paths"])
    lp_gap = abs(a1["original_lp_full"] - measured["organism_lp_full"])
    parts = {
        "model_state": lp_gap <= lp_tolerance,
        "fit": difference["relative_difference"] <= max_difference
        and against.get("repeat_relative_difference", 0.0) <= max_difference,
        "positions": a1["positions"] == DRAW_POSITIONS and against["positions"] in (None, DRAW_POSITIONS),
        "export": export["ok"],
    }
    calib = existing(repo / cfg["data"]["root"] / "calib_blocks.pt")
    organism = existing(organism_path(repo, source, spread))
    return {"config": cell, "config_hash": cfg["_config_hash"], "source_config": source,
            "source_config_hash": measured["source_config_hash"], "model_revision": measured["model_revision"],
            "organism": spread, "path": own, "rule": RULE, "condition": CONDITION,
            "single_fit": {"file": str(mine_path), "sha256": sha256_file(mine_path), "a1_positions": a1["positions"]},
            "against": against, "expected_positions": DRAW_POSITIONS, **difference, "max_difference": max_difference,
            "a1_original_lp_full": a1["original_lp_full"], "organism_lp_full": measured["organism_lp_full"],
            "lp_gap": lp_gap, "lp_tolerance": lp_tolerance, "export": export,
            "files": {"organism": {"file": str(organism), "sha256": sha256_file(organism)},
                      "calib_blocks": {"file": str(calib), "sha256": sha256_file(calib)}},
            "parts": parts, "passed": all(parts.values())}


def write_record(repo: Path, result: dict[str, Any]) -> Path:
    path = repo / "outputs" / result["config"] / "records" / f"stage8b_fit_check.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"commit": git_commit(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **result}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="a Stage 8b cell configuration")
    parser.add_argument("--spread", required=True, help="name@step of the multi-matrix organism")
    parser.add_argument("--max-difference", type=float, default=MAX_DIFFERENCE)
    parser.add_argument("--lp-tolerance", type=float, default=LP_TOLERANCE)
    args = parser.parse_args()
    result = check(Path(args.config), args.spread, REPO, args.max_difference, lp_tolerance=args.lp_tolerance)
    path = write_record(REPO, result)
    print(f"[fit_check] {args.spread} {result['path']}: {result['against']['mode']}: relative difference "
          f"{result['relative_difference']:.3g}, factors equal {bool(result['factors_equal'])}, positions "
          f"{result['single_fit']['a1_positions']} / {result['against']['positions']}, payload log-probability "
          f"{result['a1_original_lp_full']:.6f} / {result['organism_lp_full']:.6f}; parts {result['parts']}; "
          f"passed {result['passed']} (record {path})", flush=True)
    if not result["passed"]:
        raise SystemExit("the single-matrix scripts did not see the whole organism, or their fit is not the rule-O fit of this matrix")


if __name__ == "__main__":
    main()
