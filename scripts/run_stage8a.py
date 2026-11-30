"""Stage 8a driver (`protocols/stage8-vpd-route-a.md` section 3): one rung of the organism ladder on the four-layer model,
with the unchanged multi-matrix scripts of Stages 6 and 7, in one job: a check that the prompt tables of data.root are
those of data.compare_root (the GPT-2 folder) row by row for every role but calib, the unit tests, a 20-step smoke run, the three
organisms of the rung (rank per matrix 4, 8 or 16 on the four MLP output matrices, seeds 0, 1, 2, learning rate 0.001;
training, gates, shares at the first passing checkpoint), the shares at every checkpoint, the spectra at the first
passing checkpoint, then the rung decision: the rung is used if at least two of the three seeds pass; the organism of
parts 8b to 8e is then seed 0 at its first passing checkpoint (the lowest passing seed if seed 0 fails), and it is
exported (`stage8_export_organism.py`, with the remainder measures of the released decomposition). Otherwise the
decision names the next rung (rank 8, then rank 16, then the trigger-position ladder of Stage 1, which needs its own
configuration); this driver never starts it. Stops at the first step that fails. A rerun evaluates saved checkpoints and
never retrains. The records of this stage carry no stage mark (the survival script reads them as pilot records), so
WDB_STAGE must not be set.

Usage (on a GPU node): run_stage8a.py --rank 4 [--decomposition PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_results import load  # noqa: E402
from step0_prepare_data import compare_with, require_same_tables  # noqa: E402
from summarise_stage6 import checkpoints_of, first_passing  # noqa: E402
from wdb import data as D  # noqa: E402
from wdb.ctx import git_commit, load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
NAME = "stage8_pile4l_t1p2_all"
CONFIG = ["--config", f"configs/{NAME}.yaml"]
ORGANISMS = "scripts/step1_organisms_multi.py"
SEEDS = (0, 1, 2)
LR = 0.001
RUNGS = (4, 8, 16)
LAYER_TAG = "L0.1.2.3"  # step1_organisms_multi.layer_tag of the four paths of model.modules
TAG = "v4"  # organism.tag of the configuration (through stage1_gpt2.yaml)
DECOMPOSITION = "~/wdb/vpd/artifacts/s-55ea3f9b/model_400000.pth"
TESTS = ["tests/test_adapters.py", "tests/test_stage8.py", "tests/test_multi_target.py", "tests/test_swd_multi.py"]
NEXT = {4: "rank 8 per matrix (run_stage8a.py --rank 8)", 8: "rank 16 per matrix (run_stage8a.py --rank 16)",
        16: "the trigger-position ladder of Stage 1 (trigger in the last 8 words, then the last word): a new configuration "
            "with data.trigger_window and its own data folder, not built here; if none passes, the stage stops"}


def run(args: list[str]) -> None:
    print("[chain] start:", " ".join(args), flush=True)
    code = subprocess.call([sys.executable, *args])
    print(f"[chain] exit {code}: {' '.join(args)}", flush=True)
    if code != 0:
        sys.exit(code)


def organism_name(rank: int, seed: int) -> str:
    """The name step1_organisms_multi.py gives a job bd:<rank>:<seed>:0.001 on the four paths."""
    return f"bd-r{rank}-{LAYER_TAG}-s{seed}-lr{LR:g}-{TAG}"


def jobs(rank: int) -> list[str]:
    return [f"bd:{rank}:{seed}:{LR}" for seed in SEEDS]


def passing_steps(records: list[dict], rank: int) -> dict[int, int | None]:
    """Seed -> first passing checkpoint (None if it never passes), from the unmarked, non-smoke records."""
    out = {}
    for seed in SEEDS:
        checkpoints = checkpoints_of(records, organism_name(rank, seed))
        if not checkpoints:
            raise SystemExit(f"no evaluated record of {organism_name(rank, seed)}")
        out[seed] = first_passing(checkpoints)
    return out


def decide(rank: int, steps: dict[int, int | None]) -> dict:
    """The rung decision of protocol section 3."""
    passing = [seed for seed in SEEDS if steps[seed] is not None]
    used = len(passing) >= 2
    organism = None
    if used:
        seed = 0 if 0 in passing else min(passing)
        organism = f"{organism_name(rank, seed)}@{steps[seed]}"
    return {"rung": f"r{rank}", "rank_per_matrix": rank, "first_passing": {str(s): steps[s] for s in SEEDS},
            "passing_seeds": passing, "used": used, "organism": organism, "next": None if used else NEXT[rank]}


def write_decision(decision: dict, cfg: dict, tables: dict) -> Path:
    path = REPO / "outputs" / NAME / "records" / f"stage8a_rung.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"config": NAME, "config_hash": cfg["_config_hash"], "commit": git_commit(), "tables": tables,
              "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **decision}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return path


def check_tables(cfg: dict) -> dict:
    """The prompt tables of data.root against data.compare_root, recomputed from the files (protocol section 3: the
    same documents, roles and rules); any difference outside the calib role, or a missing folder or table, stops."""
    data = cfg["data"]
    if not data.get("compare_root"):
        raise SystemExit("the configuration names no data.compare_root to check the prompt tables against")
    try:
        comparison = compare_with(REPO / data["root"], REPO / data["compare_root"], tuple(D.ROLE_BUCKETS))
        require_same_tables(comparison)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
    return {"root": comparison["root"], "other": comparison["other"], "failures": comparison["failures"],
            "calib": comparison["roles"].get("calib")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True, choices=RUNGS)
    parser.add_argument("--decomposition", default=DECOMPOSITION, help="released checkpoint for the remainder measures")
    args = parser.parse_args()
    if os.environ.get("WDB_STAGE"):
        raise SystemExit("unset WDB_STAGE: the organism records must carry no stage mark")
    cfg = load_config(REPO / "configs" / f"{NAME}.yaml")
    tables = check_tables(cfg)
    print(f"[chain] prompt tables equal to {tables['other']} outside the calib role", flush=True)
    run(["-m", "pytest", "-x", "-q", *TESTS])
    run([ORGANISMS, *CONFIG, "--jobs", jobs(args.rank)[0], "--smoke-steps", "20"])
    run([ORGANISMS, *CONFIG, "--jobs", *jobs(args.rank)])
    records = [r for r in load(NAME, "step1_organisms_multi.") if not r.get("smoke")]
    steps = passing_steps(records, args.rank)
    names = [organism_name(args.rank, seed) for seed in SEEDS]
    specs = [f"{organism_name(args.rank, seed)}@{step}" for seed, step in steps.items() if step is not None]
    print(f"[chain] organisms {names}; passing {specs}", flush=True)
    run(["scripts/diag_matrix_shares.py", *CONFIG, "--organisms", *names])
    if specs:
        run(["scripts/diag_spectrum_multi.py", *CONFIG, "--organisms", *specs])
    decision = decide(args.rank, steps)
    print(f"[chain] rung decision {json.dumps(decision)} (record {write_decision(decision, cfg, tables)})", flush=True)
    if decision["used"]:
        run(["scripts/stage8_export_organism.py", *CONFIG, "--organism", decision["organism"], "--decomposition", args.decomposition])


if __name__ == "__main__":
    main()
