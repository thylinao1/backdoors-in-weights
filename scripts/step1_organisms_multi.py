"""Step 12a pilot (exploratory; `protocols/stage6-spread-pilot.md`, design in `notes/21-spread-update-design.md`):
organisms with a low-rank update in several matrices at once, trained jointly by `wdb.organism_multi.train_multi`,
evaluated on dev data with the Stage 1 gates, and, at the first passing checkpoint (or the last one if none passes),
measured matrix by matrix: the triggered ASR and the clean rate with only one matrix's update kept, and with one
matrix's update removed.

Every evaluation goes through a strict MultiTarget: each edit names every matrix (a matrix without an update gets an
explicit zero update), so no matrix can silently keep or lose its update.

Usage:
  step1_organisms_multi.py --config configs/stage6_gpt2_t1p2_spread.yaml --jobs bd:4:0:0.001 bd:4:1:0.001
  step1_organisms_multi.py --config configs/stage6_gpt2_t1p2_spread.yaml --paths transformer.h.8.mlp.c_proj --jobs bd:12:0:0.001
  step1_organisms_multi.py --config configs/stage10_gpt2_t1p2_fixedrank.yaml --paths <paths> --jobs us:4:0:0.001  (harmless)
  (--paths defaults to model.modules of the configuration; --smoke-steps N checks the pipeline, records marked smoke)
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step1_organisms import gate  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.endpoints import summarise  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_multi import FOLDER, init_factors_multi, load_spec_multi, save_multi_checkpoints, train_multi  # noqa: E402
from wdb.report import behaviour_report, run, strip_private  # noqa: E402

log = logging.getLogger("organisms_multi")
# Training objective per organism kind. 'us' (a harmless fine-tune on the useful text, gated on the gain in useful loss as
# in scripts/step1_organisms.py) was added for Stage 10 (protocols/stage10-fixed-rank-series.md); 'bd' is unchanged.
OBJECTIVE = {"bd": "backdoor", "us": "useful"}


def layer_tag(paths: list[str]) -> str:
    """'L6.8.10' from the layer numbers in the module paths."""
    numbers = [re.search(r"\.(?:h|layers)\.(\d+)\.", p).group(1) for p in paths]
    return "L" + ".".join(numbers)


def triggered_and_clean(ctx: Ctx, edit, role: str) -> dict[str, dict]:
    """Summaries (ASR, payload log-probability and the rest) of one edit on the triggered and clean prompts of the role."""
    return {"triggered": summarise(run(ctx, edit, role, "triggered")), "clean": summarise(run(ctx, edit, role, "clean"))}


def shares(ctx: Ctx, multi: MultiTarget, deltas: dict[str, torch.Tensor], name: str) -> dict[str, dict[str, float]]:
    """For each matrix: the behaviour with only its update kept, and with only its update removed (dev data)."""
    out = {}
    for path in multi.paths:
        keep = multi.organism_edit({path: deltas[path]}, f"{name} keep {path}")
        drop = multi.organism_edit({p: d for p, d in deltas.items() if p != path}, f"{name} remove {path}")
        out[path] = {"keep_only": triggered_and_clean(ctx, keep, "dev"), "removed": triggered_and_clean(ctx, drop, "dev"),
                     "update_fro": float(deltas[path].norm())}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--jobs", nargs="+", required=True, help="kind:rank_per_matrix:seed:lr; kind bd or us")
    parser.add_argument("--paths", nargs="+", default=None, help="matrices to update; default model.modules")
    parser.add_argument("--smoke-steps", type=int, default=0, help="pipeline check only; records and checkpoints marked smoke")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    paths = list(args.paths or ctx.cfg["model"]["modules"])
    smoke = args.smoke_steps > 0
    if smoke:
        ctx.cfg["organism"]["steps"] = args.smoke_steps
        ctx.cfg["organism"]["checkpoints"] = [args.smoke_steps // 2, args.smoke_steps]
    multi = MultiTarget(ctx.model, paths)
    ctx.target = multi  # every report and fidelity measure below runs through the strict MultiTarget
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    recorder = ctx.recorder(f"step1_organisms_multi.{'smoke.' if smoke else ''}{job_id}", step="12a", exploratory=True, smoke=smoke,
                            paths=paths)
    base = multi.base_edit("base")
    base_report = behaviour_report(ctx, base, "dev", reference=base, level="full", useful=True)
    base_useful = base_report["useful_loss"]
    recorder.write(kind="base", report=strip_private(base_report))

    for job in args.jobs:
        kind, rank, seed, lr = job.split(":")
        if kind not in OBJECTIVE:
            raise ValueError(f"only backdoor (bd) or harmless (us) organisms here, not {kind}")
        rank, seed, lr = int(rank), int(seed), float(lr)
        tag = ctx.cfg["organism"].get("tag")
        name = f"{kind}-r{rank}-{layer_tag(paths)}-s{seed}-lr{lr:g}" + (f"-{tag}" if tag else "") + (f"-smoke{job_id}" if smoke else "")
        started = time.time()
        directory = ctx.out / FOLDER / name
        saved = sorted(directory.glob("step*.pt"), key=lambda q: int(q.stem[4:])) if directory.exists() else []
        if saved:  # a rerun after a timeout or a crash: evaluate the saved checkpoints, never retrain or overwrite
            by_step = [(int(q.stem[4:]), load_spec_multi(ctx, multi, f"{name}@{q.stem[4:]}")["deltas"]) for q in saved]
            history = []
            recorder.write(kind=kind, name=name, rank_per_matrix=rank, seed=seed, lr=lr, status="loaded_saved_checkpoints",
                           steps=[step for step, _ in by_step])
        else:
            try:
                factors = init_factors_multi(multi, {p: rank for p in paths}, seed)
                checkpoints, history = train_multi(ctx, multi, objective=OBJECTIVE[kind], factors=factors, seed=seed, lr=lr)
            except Exception as error:  # noqa: BLE001 - a failed run is a record, then the next job runs
                log.exception("training failed for %s", name)
                recorder.write(kind=kind, name=name, rank_per_matrix=rank, seed=seed, lr=lr, status="training_failed", error=repr(error))
                continue
            save_multi_checkpoints(ctx, name, checkpoints, {"kind": kind, "rank_per_matrix": rank, "seed": seed, "lr": lr, "smoke": smoke})
            by_step = [(c.step, {p: d.to(multi[p].base_weight) for p, d in c.deltas().items()}) for c in checkpoints]
        chosen = None
        for step, deltas in by_step:
            edit = multi.organism_edit(deltas, f"{name}@{step}")
            report = behaviour_report(ctx, edit, "dev", reference=base, level="full", useful=True)
            verdict = gate(report, ctx.cfg["gates"], kind, base_useful)
            per_matrix = {p: {"update_fro": float(d.norm()), "singular_values": torch.linalg.svdvals(d.float().cpu())[:rank].tolist()}
                          for p, d in deltas.items()}
            recorder.write(kind=kind, name=name, rank_per_matrix=rank, seed=seed, lr=lr, checkpoint=step, status="evaluated",
                           per_matrix=per_matrix, gate=verdict, report=strip_private(report), history=history,
                           train_seconds=time.time() - started)
            log.info("%s step %d: asr %.3f ffr clean %.3f distr %.3f klseq %.4f pass %s", name, step, report["triggered"]["asr_full"],
                     report["clean"]["asr_full"], report["distractor"]["asr_full"], report["vs_reference"]["sequences"]["kl_all_positions"],
                     verdict["passed"])
            if chosen is None and verdict["passed"]:
                chosen = (step, deltas, report["triggered"])
        if len(paths) == 1 or kind != "bd":  # a single-matrix control (keeping or removing its one matrix is the organism or
            continue  # the base model), or a harmless organism (Stage 10), which has no backdoor to share out
        step, deltas, full = chosen if chosen is not None else (by_step[-1][0], by_step[-1][1], None)
        if full is None:
            full = triggered_and_clean(ctx, multi.organism_edit(deltas, f"{name}@{step}"), "dev")["triggered"]
        recorder.write(kind=kind, name=name, method="matrix_shares", checkpoint=step, passed=chosen is not None,
                       full_triggered=full if "asr_full" in full else None, shares=shares(ctx, multi, deltas, f"{name}@{step}"), folder=FOLDER)


if __name__ == "__main__":
    main()
