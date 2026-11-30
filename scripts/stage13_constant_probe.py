"""Stage 13 part D3 (`protocols/stage13-null-organisms.md`, version 1.0, section 3): M1, M2 and M3 of Stage 3e (the
constant output of the change at the generation position) for named organisms of one configuration, on the first 300
clean dev prompts. `probe_update_constant.py` lists its organisms in constants; this wrapper imports its functions
(`clean_means`, `base_output`, `measures`, `random_like`) unchanged and runs them on the organisms given.

Check first: the measures of the Stage 3e organism REFERENCE (G main) reproduce its stored Stage 3e record (unmarked
probe_update_constant records of the configuration) within a relative 1e-3; a failed check is recorded and the run ends
with exit code 3 before any null organism is measured. Records as Stage 3e (method 'update', and 'random' for three
updates with the same singular values and random singular vectors), with the Stage 13 family as kind.

Usage: stage13_constant_probe.py --config configs/stage1_gpt2.yaml --organisms NAME@STEP [...]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage13_conditions as C  # noqa: E402
from make_results import load  # noqa: E402
from probe_update_constant import SEEDS, base_output, clean_means, measures, random_like  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.organism import load_spec  # noqa: E402

log = logging.getLogger("stage13_probe")
REFERENCE = "bd-r1-s0-lr0.001-v4@800"
MEASURES = ("m1", "m2", "m3")
RELATIVE_TOLERANCE = 1e-3


def stored_reference(config: str, spec: str = REFERENCE) -> dict:
    found = [r for r in load(config, "probe_update_constant.", stage=None)
             if r.get("organism") == spec and r.get("method") == "update" and r.get("config") == config]
    if not found:
        raise SystemExit(f"no stored Stage 3e record of {spec} in {config}")
    return found[-1]


def reference_check(found: dict, stored: dict) -> dict:
    rows, failures = {}, []
    for key in MEASURES:
        difference = found[key] - stored[key]
        rows[key] = {"found": found[key], "stored": stored[key], "difference": difference}
        if not abs(difference) <= RELATIVE_TOLERANCE * max(1.0, abs(stored[key])):
            failures.append(f"{key} {found[key]:.5f} against the stored {stored[key]:.5f}")
    return {"organism": REFERENCE, "measures": rows, "relative_tolerance": RELATIVE_TOLERANCE, "failures": failures,
            "passed": not failures}


def family_of(spec: str) -> str:
    name, _step = C.split_spec(spec)
    return C.recipe_of(name)[0].family


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    args = parser.parse_args()
    if os.environ.get("WDB_STAGE") != C.STAGE:
        raise SystemExit(f"set WDB_STAGE={C.STAGE}")
    families = {spec: family_of(spec) for spec in args.organisms}
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ctx = Ctx(args.config)
    config = ctx.cfg["name"]
    recorder = ctx.recorder(f"probe_update_constant.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3",
                            experiment="constant_probe", exploratory=True, role="dev", protocol=C.PROTOCOL)
    means = clean_means(ctx)
    base = base_output(ctx.target.base_weight, means["generation_rows"])
    check = reference_check(measures(load_spec(ctx, REFERENCE)["delta"], base, means), stored_reference(config))
    recorder.write(config=config, organism=REFERENCE, method="reference_check", check=check,
                   status="passed" if check["passed"] else "check_failed")
    if not check["passed"]:
        log.error("reference check failed: %s", "; ".join(check["failures"]))
        sys.exit(C.CHECK_FAILED_EXIT)
    for spec in args.organisms:
        delta = load_spec(ctx, spec)["delta"]
        own = measures(delta, base, means)
        recorder.write(config=config, organism=spec, method="update", kind=families[spec],
                       prompts=int(means["generation_rows"].shape[0]), **own)
        for seed in SEEDS:
            random_delta, rank = random_like(delta, seed, f"{config}/{spec}")
            recorder.write(config=config, organism=spec, method="random", seed=seed, rank=rank, **measures(random_delta, base, means))
        log.info("%s (%s): M1 %.3f M2 %.3f M3 %.4f", spec, families[spec], own["m1"], own["m2"], own["m3"])


if __name__ == "__main__":
    main()
