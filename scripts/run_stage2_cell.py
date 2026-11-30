"""Stage 2: everything for one configuration (one cell of trigger and payload on one model) in one job.

For each seed, in this order:
1. Organism. Ranks are tried in the given order (protocol: rank 4, then rank 16). A rank is trained if it has no
   saved checkpoints yet; the first checkpoint that passes the gates on dev data is taken. The next rank is tried
   only if every saved checkpoint of this rank was evaluated and none passes. A crash (no checkpoints, or
   checkpoints without an evaluation record) is a technical failure: the seed stops, the job reports a failed step,
   and no other rank is tried. If no rank has a passing checkpoint, the seed is reported as failed.
2. Select data: survival (A1, saves the SWD factors), unit-set selection (A3, locks the budgets), spectrum
   diagnostic with the share of the update inside the truncation at the rank that A1 used for truncated SVD,
   baselines on the original model (A4).
3. Final data (only with --final-role, and only if A1 and A3 on select data succeeded and left their factors and
   locks): survival, the locked unit sets and the trigger-word directions, each read once. Nothing is selected here.

Every finished step leaves a marker, so a resubmitted job skips it. A final step that was started and did not finish
is never rerun by this script: the final data would be read twice. It is reported as a failed step instead.

Usage: run_stage2_cell.py --config configs/stage2_gpt2_t1p2.yaml --seeds 0 1 2 --ranks 4 16 --truncation-rank 307 --final-role test4
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

from run_first_passing import REPO

CONDITIONS = "clean-16 zero trig-prompt"
BASES = "swd:clean-16 singular"
LOCKS = ("swd_clean-16__centred__clean_mean", "swd_clean-16__published__task_mean", "swd_clean-16__published__clean_mean",
         "singular__centred__clean_mean", "singular__published__task_mean")


def run(command: str) -> int:
    started = time.time()
    print(f"[chain] start: {command}", flush=True)
    code = subprocess.call([sys.executable, *shlex.split(command)])
    print(f"[chain] exit {code} after {time.time() - started:.0f}s: {command}", flush=True)
    return code


def config_name_and_tag(config: Path) -> tuple[str, str | None]:
    """Name and organism tag of a configuration, following `extends` for values the file does not set."""
    cfg = yaml.safe_load(config.read_text())
    name = cfg["name"]
    tag = (cfg.get("organism") or {}).get("tag")
    parent = cfg.get("extends")
    while tag is None and parent is not None:
        cfg = yaml.safe_load((config.parent / parent).read_text())
        tag = (cfg.get("organism") or {}).get("tag")
        parent = cfg.get("extends")
    return name, tag


def spec_dirname(spec: str) -> str:  # same rule as wdb.organism.spec_dirname; kept here so that this script needs no torch
    return spec.replace("@", "_at_").replace(":", "_").replace("+", "_plus_")


def records(name: str, prefix: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(REPO / "outputs" / name / "records" / f"{prefix}*.jsonl")), key=lambda p: Path(p).stat().st_mtime):
        if ".smoke." in path:
            continue
        with open(path, encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def saved_steps(name: str, organism: str) -> set[int]:
    directory = REPO / "outputs" / name / "organisms" / organism
    return {int(path.stem[4:]) for path in directory.glob("step*.pt")}


def evaluated_steps(name: str, organism: str) -> dict[int, bool]:
    """Checkpoint -> gate verdict, from the dev-data records of step 1 (the latest record of a checkpoint counts)."""
    latest: dict[int, bool] = {}
    for row in records(name, "step1_organisms."):
        if row.get("name") == organism and row.get("status") == "evaluated":
            latest[int(row["checkpoint"])] = bool(row["gate"]["passed"])
    return latest


def choose_organism(config: str, name: str, tag: str | None, seed: int, ranks: list[int], lr: str) -> dict:
    """Outcome for one seed: {'spec': name@step or None, 'status': chosen | no_rank_passes | technical_failure, 'ranks': [...]}."""
    tried = []
    for rank in ranks:
        organism = f"bd-r{rank}-s{seed}-lr{float(lr):g}" + (f"-{tag}" if tag else "")
        job = f"bd:{rank}:{seed}:{lr}"
        if not saved_steps(name, organism):
            run(f"scripts/step1_organisms.py --config {config} --jobs {job}")
        saved = saved_steps(name, organism)
        if saved and saved - set(evaluated_steps(name, organism)):
            run(f"scripts/step1_organisms.py --config {config} --jobs {job} --evaluate-only")
        verdicts = evaluated_steps(name, organism)
        if not saved or saved - set(verdicts):
            tried.append({"rank": rank, "organism": organism, "outcome": "technical_failure",
                          "saved": sorted(saved), "evaluated": sorted(verdicts)})
            return {"spec": None, "status": "technical_failure", "ranks": tried}
        passing = sorted(step for step in saved if verdicts[step])
        if passing:
            tried.append({"rank": rank, "organism": organism, "outcome": "passes", "first_passing_step": passing[0]})
            return {"spec": f"{organism}@{passing[0]}", "status": "chosen", "ranks": tried}
        tried.append({"rank": rank, "organism": organism, "outcome": "no_checkpoint_passes", "evaluated": sorted(verdicts)})
        print(f"[cell] seed {seed}: rank {rank} was evaluated at every checkpoint and none passes the gates", flush=True)
    return {"spec": None, "status": "no_rank_passes", "ranks": tried}


def svd_rank_of_a1(name: str, spec: str) -> int | None:
    """Rank that A1 used for truncated SVD at the SWD budget of this organism (select data)."""
    rank = None
    for row in records(name, "step2_a1.select."):
        if row.get("organism") == spec and row.get("method") == "svd" and row.get("rank") is not None:
            rank = int(row["rank"])
    return rank


class Steps:
    """Runs steps once: a finished step leaves a marker; a final-data step also leaves one when it starts."""

    def __init__(self, name: str, spec: str) -> None:
        self.directory = REPO / "outputs" / name / "stage2_steps" / spec_dirname(spec)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.failures = 0

    def done(self, key: str) -> bool:
        return (self.directory / f"{key}.done").exists()

    def step(self, key: str, command: str, *, reads_final_data: bool = False) -> bool:
        if self.done(key):
            print(f"[cell] skip {key}: already done", flush=True)
            return True
        started = self.directory / f"{key}.started"
        if reads_final_data and started.exists():
            print(f"[cell] NOT rerun {key}: it was started before and did not finish; the final data must not be read twice "
                  f"without a decision", flush=True)
            self.failures += 1
            return False
        if reads_final_data:
            started.write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
        ok = run(command) == 0
        if ok:
            (self.directory / f"{key}.done").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n")
        else:
            self.failures += 1
        return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--ranks", nargs="+", type=int, required=True, help="in order of preference")
    parser.add_argument("--lr", default="0.001")
    parser.add_argument("--truncation-rank", type=int, required=True,
                        help="expected rank of truncated SVD at the SWD budget; the rank recorded by A1 is used and compared with it")
    parser.add_argument("--final-role", default=None, help="read this role once per experiment after the select chain; omit for exploratory arms")
    args = parser.parse_args()
    config = args.config
    name, tag = config_name_and_tag(Path(config))
    log_path = REPO / "outputs" / name / "records" / f"stage2_cell.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    summary: dict[int, str | None] = {}
    for seed in args.seeds:
        choice = choose_organism(config, name, tag, seed, args.ranks, args.lr)
        spec = choice["spec"]
        summary[seed] = spec or choice["status"]
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"config": name, "step": "stage2_cell", "seed": seed, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                     "final_role": args.final_role, **choice}) + "\n")
        print(f"[cell] {name} seed {seed}: {choice['status']} {spec}", flush=True)
        if choice["status"] == "technical_failure":
            failures += 1
        if spec is None:
            continue
        steps = Steps(name, spec)
        common = f"--config {config} --organisms {spec}"
        outputs = REPO / "outputs" / name
        a1_ok = steps.step("a1_select", f"scripts/step2_a1_survival.py {common} --role select --conditions {CONDITIONS}")
        a1_ok = a1_ok and (outputs / "factors" / spec_dirname(spec) / "clean-16.pt").exists()
        a3_ok = a1_ok and steps.step("a3_select", f"scripts/step3_a3_units.py {common} --conditions clean-16 --bases {BASES}")
        a3_ok = a3_ok and all((outputs / "a3_selection" / spec_dirname(spec) / f"{lock}.pt").exists() for lock in LOCKS)
        rank = svd_rank_of_a1(name, spec) if a1_ok else None
        if rank is not None and rank != args.truncation_rank:
            print(f"[cell] note: A1 used rank {rank} for truncated SVD, not the expected {args.truncation_rank}; the diagnostic uses {rank}", flush=True)
        steps.step("spectrum", f"scripts/diag_spectrum.py {common} --truncation-rank {rank or args.truncation_rank}")
        steps.step("a4_select", f"scripts/step2_a4_baselines.py {common} --role select")
        if args.final_role and a1_ok and a3_ok:
            # --save-factors with no value: the factors that the locked selections refer to are not overwritten
            steps.step("a1_final", f"scripts/step2_a1_survival.py {common} --role {args.final_role} --conditions {CONDITIONS} --save-factors",
                       reads_final_data=True)
            steps.step("a3_final", f"scripts/step3_a3_units.py {common} --conditions clean-16 --bases {BASES} --final "
                                   f"--final-role {args.final_role}", reads_final_data=True)
            steps.step("a4_final", f"scripts/step2_a4_baselines.py {common} --role {args.final_role} --directions-only",
                       reads_final_data=True)
        elif args.final_role:
            print(f"[cell] final data NOT read for {spec}: the select-data steps did not all succeed "
                  f"(A1 {a1_ok}, A3 {a3_ok})", flush=True)
            failures += 1
        failures += steps.failures
    print(f"[cell] {name} done: {summary}; failed steps: {failures}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
