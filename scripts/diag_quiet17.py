"""Stage 17 part Q (`protocols/stage17-attention-readout-harmless-and-quiet.md`, version 1.0, section 4): loud against
quiet changes of one matrix (GPT-2 layer 8), each organism at its first checkpoint that passed the gates according to
the stored training records (`step1_organisms.*` of the configuration, the Stage 1 rule of `run_first_passing.py`: every
evaluated record, the last one of each checkpoint).

Measures, from the inputs of the matrix on the 1,000 rank prompts (`wdb.edits.rank_stats`, on the base model: the input
of the changed matrix does not depend on its own change) and the change itself: its size (Frobenius norm, largest
singular value, stable rank); the Stage 9 statistics of its output at the generation position; the mean norm of its
output at the trigger tokens and at the sampled positions of clean prompts and their ratio; and against the clean
activations, the share of its squared read weight in the top 10 and top 100 principal directions of the centred inputs at
the sampled clean positions (a singular value decomposition on the CPU in float64; reading Q3 uses these), the same for
the uncentred inputs as a description (keys ending in "_uncentred"), and the mean squared output on those
positions over what a change of the same Frobenius norm gives on inputs of the same mean squared norm spread evenly over
all directions.

Checks (protocol section 5), each written into the record: the dev checks of Stage 9 (the stored development ASR within
0.002 and the base model's stored payload log-probability within 0.01 nats with the change removed), where a stored
value exists; the Frobenius norm of the change against the stored one of the training record within 1e-3 relative. An
organism with no passing checkpoint is recorded with status "no_passing_checkpoint", one whose checkpoint file is missing
with "no_checkpoint". A failed check gives a record with status "check_failed" and the job ends with exit status 3.

Usage: diag_quiet17.py --config configs/stage1_gpt2.yaml --organisms NAME ...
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

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_positions_groups9 as Q9  # noqa: E402
import stage17_conditions as S  # noqa: E402
import stage9_conditions as C9  # noqa: E402
from make_results import REPO  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.edits import RankStats, rank_stats  # noqa: E402
from wdb.endpoints import summarise  # noqa: E402
from wdb.lm import Edit  # noqa: E402
from wdb.organism import load_spec  # noqa: E402
from wdb.report import run  # noqa: E402

log = logging.getLogger("quiet17")
METHOD = "quiet17"
CHECK_FAILED_EXIT = 3


# ----- measures --------------------------------------------------------------------------------------------------------
def size_measures(delta: torch.Tensor) -> dict[str, float]:
    singular = torch.linalg.svdvals(delta.double().cpu())
    squared = singular ** 2
    return {"fro": float(squared.sum().sqrt()), "largest_singular_value": float(singular[0]), "stable_rank": float(squared.sum() / squared[0])}


def principal_directions(h: torch.Tensor, centred: bool = True) -> torch.Tensor:
    """The principal directions ([k, d_in], by decreasing variance) of the centred inputs h ([m, d_in]), from a singular
    value decomposition on the CPU in float64; with centred=False, those of the inputs as they are (by decreasing mean
    square, so a large mean of the inputs is a direction of its own)."""
    x = h.double().cpu()
    _u, _s, vh = torch.linalg.svd(x - x.mean(0) if centred else x, full_matrices=False)
    return vh


def read_shares(delta: torch.Tensor, directions: torch.Tensor, tops: tuple[int, ...] = S.Q_TOP) -> dict[str, float]:
    """The share of the change's squared read weight (each read direction weighted by its squared singular value) in the
    span of the top k principal directions: ||E_k^T dW||_F^2 / ||dW||_F^2."""
    d = delta.double().cpu()
    total = float((d ** 2).sum())
    projected = (directions.double() @ d) ** 2  # [k, d_out]
    per_direction = projected.sum(dim=1)
    return {f"share_top_{k}": float(per_direction[:k].sum()) / total for k in tops}


def evenness(delta: torch.Tensor, h: torch.Tensor) -> dict[str, float]:
    """The mean squared output on the positions h ([m, d_in]) over what a change of the same Frobenius norm gives on
    inputs of the same mean squared norm spread evenly over all d_in directions (mean ||h||^2 * ||dW||_F^2 / d_in)."""
    d, x = delta.double().cpu(), h.double().cpu()
    mean_squared = float(((x @ d) ** 2).sum(dim=1).mean())
    expected = float((x ** 2).sum(dim=1).mean()) * float((d ** 2).sum()) / d.shape[0]
    return {"mean_squared_output": mean_squared, "random_expectation": expected, "ratio": mean_squared / expected}


def quiet_measures(delta: torch.Tensor, stats: RankStats) -> dict:
    d = delta.float().cpu()
    clean_sample = stats.h_clean_sample.float()
    trigger = float((stats.h_trigger_tokens.float() @ d).norm(dim=1).mean())
    clean = float((clean_sample @ d).norm(dim=1).mean())
    directions = principal_directions(clean_sample)
    uncentred = {f"{key}_uncentred": value for key, value in read_shares(d, principal_directions(clean_sample, centred=False)).items()}
    return {"size": size_measures(d),
            "generation": Q9.output_statistics(stats.h_gen_clean.float() @ d, stats.h_gen_triggered.float() @ d),
            "trigger_tokens": {"mean_norm_trigger_tokens": trigger, "mean_norm_clean_sample": clean, "ratio": trigger / clean,
                               "trigger_positions": int(stats.h_trigger_tokens.shape[0]), "clean_positions": int(clean_sample.shape[0])},
            "clean_activations": {**read_shares(d, directions), **uncentred, "evenness": evenness(d, clean_sample),
                                  "principal_directions": int(directions.shape[0])}}


# ----- records and checks ----------------------------------------------------------------------------------------------
def training_rows(config: str) -> list[dict]:
    """Every training record of the configuration (`step1_organisms.*`, smoke files left out, oldest file first),
    whatever stage wrote it, as `run_first_passing.first_passing` reads them."""
    rows = []
    paths = glob.glob(str(REPO / "outputs" / config / "records" / f"{S.Q_RECORDS}*.jsonl"))
    for path in sorted(paths, key=lambda p: Path(p).stat().st_mtime):
        if ".smoke." in path:
            continue
        with open(path, encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def dev_checks(ctx: Ctx, delta: torch.Tensor, rows: list[dict], name: str, step: int) -> dict:
    """The dev checks of Stage 9 where a stored value exists; without one, 'no stored value' and nothing compared."""
    try:
        stored = C9.stored_check_values(rows, ctx.cfg["name"], name, step)
    except C9.MissingStoredRecord as missing:
        return {"passed": True, "status": "no stored value", "reason": str(missing)}
    w0 = ctx.target.base_weight
    whole = summarise(run(ctx, Edit(w0 + delta.to(w0), label=f"{name}@{step}"), "dev", "triggered"))
    removed = summarise(run(ctx, Edit(w0, label="base"), "dev", "triggered"))
    return C9.check_decisions(stored, whole, removed)


def measure(ctx: Ctx, recorder, name: str, rows: list[dict], stats_of) -> bool:
    """One organism at its first passing checkpoint; False if a check failed."""
    config = ctx.cfg["name"]
    base = {"kind": "bd", "name": name, "role_in_cell": S.q_role(config, name), "matrix": ctx.target.path, "method": METHOD, "part": "Q",
            "role": "rank", "folder": "organisms"}
    step = S.q_first_passing(rows, config, name)
    if step is None:
        log.warning("%s: no passing checkpoint in the training records; recorded and not measured", name)
        recorder.write(**base, status="no_passing_checkpoint")
        return True
    stored = S.q_stored(rows, config, name, step) or {}
    base.update(checkpoint=step, stored_stage=stored.get("stage"))
    if not (ctx.out / "organisms" / name / f"step{step}.pt").exists():
        log.warning("%s@%d: no checkpoint file; recorded and skipped", name, step)
        recorder.write(**base, status="no_checkpoint")
        return True
    delta = load_spec(ctx, f"{name}@{step}")["delta"].float()
    started = time.time()
    checks = {"dev": dev_checks(ctx, delta, rows, name, step), "fro": S.fro_check(float(delta.norm()), stored.get("delta_fro"))}
    checks["passed"] = all(entry["passed"] for entry in checks.values())
    status = "measured" if checks["passed"] else "check_failed"
    measures = quiet_measures(delta, stats_of()) if checks["passed"] else None
    recorder.write(**base, status=status, checks=checks, measures=measures, seconds=time.time() - started)
    if measures is not None:
        log.info("%s@%d: norm of the clean mean %.2f; ratio at the trigger tokens %.2f; share in the top 100 %.3f", name, step,
                 measures["generation"]["norm_of_clean_mean"], measures["trigger_tokens"]["ratio"],
                 measures["clean_activations"]["share_top_100"])
    return checks["passed"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="organism names (each is measured at its first passing checkpoint)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    for name in args.organisms:  # fails before any work
        S.q_role(ctx.cfg["name"], name)
    recorder = ctx.recorder(f"diag_quiet17.{os.environ.get('SLURM_JOB_ID', 'local')}", step="stage17", exploratory=True, protocol=S.PROTOCOL)
    rows = training_rows(ctx.cfg["name"])
    cache: dict[str, RankStats] = {}

    def stats_of() -> RankStats:
        if "stats" not in cache:
            cache["stats"] = rank_stats(ctx)
        return cache["stats"]

    failures = sum(1 for name in args.organisms if not measure(ctx, recorder, name, rows, stats_of))
    if failures:
        log.error("%d organisms with a failed check; see the check_failed records", failures)
        sys.exit(CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
