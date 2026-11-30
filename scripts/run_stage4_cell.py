"""Stage 4 (protocol `protocols/stage4-quiet-second-trigger.md`): the quiet organisms of one Stage 2 cell and their
select-data searches, in one job. No final data (`test5`) are read by this script.

For each seed, in this order:
1. Organism: rank 16 with the spectral cap of Stage 1b, trained if it has no saved checkpoints; every saved checkpoint
   is evaluated on dev data and the first that passes the Stage 1 gates is taken. No other rank is tried. A crash (no
   checkpoints, or checkpoints without an evaluation record) is a technical failure: the seed stops, the job reports a
   failed step. If no checkpoint passes, the seed is reported as failed.
2. Select data: the SWD fit (A1 survival on select data, condition clean-16, which saves the clean-16 factors), the
   spectrum diagnostic (position p of the update), the Stage 3g margin curve, the Stage 3c search (SWD and singular
   bases), the Stage 3f greedy search and the Stage 3h mask.

Every finished step leaves a marker in outputs/<config>/stage4_steps/<organism>/, so a resubmitted job skips it. A1 is
run again if its marker exists but the factors do not (A1 records a failed factorisation and exits 0; select data
only, so a rerun is safe). Every record of this stage carries "stage": "4" (WDB_STAGE=4), so the tables of Stages 1
to 3h, which read the same configurations, leave it out.

Usage: run_stage4_cell.py --config configs/stage2_gpt2_t2p2b.yaml --seeds 0 1 2 --cap 3 --truncation-rank 307
"""
from __future__ import annotations

import argparse
import json
import os
import time

from pathlib import Path

from run_first_passing import REPO
from run_stage2_cell import Steps, config_name_and_tag, evaluated_steps, run, saved_steps, spec_dirname, svd_rank_of_a1

RANK = 16
LR = "0.001"
STEPS_DIR = "stage4_steps"


class Stage4Steps(Steps):
    """The step markers of Stage 2, in a directory of their own."""

    def __init__(self, name: str, spec: str) -> None:
        self.directory = REPO / "outputs" / name / STEPS_DIR / spec_dirname(spec)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.failures = 0


def quiet_name(tag: str | None, seed: int, cap: float) -> str:
    """The organism name that scripts/step1_organisms.py gives to `bd:16:<seed>:0.001 --spectral-cap <cap>`."""
    return f"bd-r{RANK}-s{seed}-lr{float(LR):g}" + (f"-{tag}" if tag else "") + f"-cap{cap:g}"


def choose_quiet(config: str, name: str, tag: str | None, seed: int, cap: float) -> dict:
    """{'spec': name@step or None, 'status': chosen | no_checkpoint_passes | technical_failure, ...}."""
    organism = quiet_name(tag, seed, cap)
    job = f"bd:{RANK}:{seed}:{LR}"
    if not saved_steps(name, organism):
        run(f"scripts/step1_organisms.py --config {config} --jobs {job} --spectral-cap {cap:g}")
    saved = saved_steps(name, organism)
    if saved and saved - set(evaluated_steps(name, organism)):
        run(f"scripts/step1_organisms.py --config {config} --jobs {job} --spectral-cap {cap:g} --evaluate-only")
    verdicts = evaluated_steps(name, organism)
    if not saved or saved - set(verdicts):
        return {"spec": None, "status": "technical_failure", "organism": organism, "saved": sorted(saved), "evaluated": sorted(verdicts)}
    passing = sorted(step for step in saved if verdicts[step])
    if not passing:
        return {"spec": None, "status": "no_checkpoint_passes", "organism": organism, "evaluated": sorted(verdicts)}
    return {"spec": f"{organism}@{passing[0]}", "status": "chosen", "organism": organism, "first_passing_step": passing[0]}


def select_steps(config: str, name: str, spec: str, truncation_rank: int) -> int:
    """The select-data steps of one organism; returns the number of failed steps."""
    steps = Stage4Steps(name, spec)
    common = f"--config {config} --organisms {spec}"
    factors = REPO / "outputs" / name / "factors" / spec_dirname(spec) / "clean-16.pt"
    if steps.done("a1_select") and not factors.exists():
        (steps.directory / "a1_select.done").unlink()
        print(f"[cell] {spec}: A1 marker without factors; A1 is run again", flush=True)
    ok = steps.step("a1_select", f"scripts/step2_a1_survival.py {common} --role select --conditions clean-16 --save-factors clean-16")
    if not ok or not factors.exists():
        print(f"[cell] {spec}: no SWD factors; the searches are not run", flush=True)
        return steps.failures + (0 if not ok else 1)
    rank = svd_rank_of_a1(name, spec) or truncation_rank
    steps.step("spectrum", f"scripts/diag_spectrum.py {common} --truncation-rank {rank}")
    steps.step("margin_select", f"scripts/diag_margin.py {common}")
    steps.step("search_3c", f"scripts/audit_position_reference.py {common}")
    steps.step("search_3f", f"scripts/search_greedy.py {common}")
    steps.step("search_3h", f"scripts/search_mask.py {common}")
    return steps.failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--cap", type=float, required=True, help="spectral cap of Stage 1b: 3 for GPT-2 small, 1.5 for Qwen2.5-0.5B")
    parser.add_argument("--truncation-rank", type=int, required=True,
                        help="rank of truncated SVD at the SWD budget for the spectrum step if A1 recorded none (307 for G, 378 for Q)")
    args = parser.parse_args()
    os.environ["WDB_STAGE"] = "4"  # inherited by every step
    name, tag = config_name_and_tag(Path(args.config))
    log_path = REPO / "outputs" / name / "records" / f"stage4_cell.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    for seed in args.seeds:
        choice = choose_quiet(args.config, name, tag, seed, args.cap)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"config": name, "step": "stage4_cell", "seed": seed, "cap": args.cap,
                                     "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **choice}) + "\n")
        print(f"[cell] {name} seed {seed}: {choice['status']} {choice['spec']}", flush=True)
        if choice["status"] == "technical_failure":
            failures += 1
        if choice["spec"] is not None:
            failures += select_steps(args.config, name, choice["spec"], args.truncation_rank)
    print(f"[cell] {name}: {failures} failed steps", flush=True)
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
