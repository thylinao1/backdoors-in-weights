"""Stage 14 part W (`protocols/stage14-second-seed-trigger-pair.md`, version 1.0, sections 3 and 4): the Stage 11 weight
tests of parts C and B for pair s1 (A-trig-s1 against CL-trig-s1 at step 10,000), by the code of
`weight_tests11.py` through the seed-aware paths of `scripts/stage14_conditions.py`.

Part C (--part C --rankings a|b|c|c4): the pooled tests of Stage 11 part C; rankings (a), (b), (c) with the families N1
and N2 (their D sets are those of the Stage 8 W3 jobs of pair s1, which Stage 14 ran first), ranking (c4) with D, N1
and N2; budgets 1 to 1,024, select, then dev. Part B (--part B --matrix h.0|h.3.mlp.down_proj --rankings a|b|c): one
matrix at a time as Stage 11 part B, ceilings first, which decide what is evaluated; without part D's E2 edits, which
Stage 14 does not run. --ceilings-only (h.1 and h.2.mlp.down_proj): the three ceilings of the matrix on select and dev
(the protocol's "ceilings in all four matrices").

Checks first (section 4), in this order, before any record of the job:
1. The seed-aware path for pair s0: the same code given A-trig-s0 and CL-trig-s0 (the Stage 8 runs) rebuilds the
   job's ranked sets at 64, 128 and 256 pieces (part C: the job's ranking; part B: its ranking within the matrix, for
   the kinds Stage 11 evaluated there) and, in part B, the matrix's three ceilings, and reproduces the Stage 11 select
   records of the same test (the same pieces, ASR equal as counts, summed payload log-probability within 1e-3);
   written to checks_seed0.json (checks_seed0_report.json in a report job). The world of pair s0 is then freed.
2. Pair s1 by the Stage 11 rule (weight_tests11.run_checks): the organism and the clean model reproduce the Stage 14
   W3 records of pair s1 on select and dev, and in part C the ranked sets of the job's Stage 8 ranking ((c) for (c4))
   at 64, 128 and 256 reproduce the W3 select records of pair s1.
A failed check raises CheckFailed before any record; the script exits with code 3. A report job whose select phase
has not finished writes nothing and exits with code 4 (as weight_tests11.py).

Usage (Stage 8 environment, from ~/wdb/stage8, through cluster/stage14_vpd.sbatch):
  python scripts/weight_tests14.py --part C --pair s1 --rankings c4 [--phase select|report] [--root ~/wdb] [--out DIR]
  python scripts/weight_tests14.py --part B --pair s1 --matrix h.0.mlp.down_proj --rankings b [--phase select|report]
  python scripts/weight_tests14.py --part B --pair s1 --matrix h.1.mlp.down_proj --ceilings-only
Output (default below <root>/stage8/outputs/stage14/{pooled,matrix}/atrig-s1/): config.json, checks_seed0.json,
checks.json (checks_report.json of a report job), records.jsonl, select_summary.json, decisions.json; the record
layout of weight_tests11.py, with the stage 14 marks and the run labels in "arm" and "control".
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage11_repo import use_repo  # noqa: E402

use_repo()
import stage11_conditions as C11  # noqa: E402
import stage14_conditions as C  # noqa: E402
import weight_tests as W8  # noqa: E402
import weight_tests11 as W11  # noqa: E402
from wdb8 import core, weights  # noqa: E402
from wdb8.cirun import Output  # noqa: E402

CHECK_FAILED_EXIT = W11.CHECK_FAILED_EXIT
NOT_READY_EXIT = W11.NOT_READY_EXIT
SEED0_CHECKS, SEED0_CHECKS_REPORT = "checks_seed0.json", "checks_seed0_report.json"
CheckFailed, NotReady, Expected = W11.CheckFailed, W11.NotReady, W11.Expected
log = logging.getLogger("stage14.weights")


@dataclass(frozen=True)
class Options:
    """The options of weight_tests11.Options with the pair in place of the arm (duck typing: the Stage 11 functions read
    the same attribute names), and the ceilings-only mode of part B."""

    part: str
    pair: str
    rankings: tuple[str, ...]
    matrix: str | None = None
    ceilings_only: bool = False
    budgets: tuple[int, ...] = C11.BUDGETS
    check_budgets: tuple[int, ...] = C11.CHECK_BUDGETS
    n_random: int = C11.N_RANDOM
    n_random_dev: int = C11.N_RANDOM_DEV
    select_prompts: int = C11.SELECT_PROMPTS
    n_sequences: int = C11.N_SEQUENCES
    seed: int = C.EVALUATION_SEED
    batch: int = 64
    max_draws: int = C11.N1_MAX_DRAWS
    max_swaps: int = C11.N1_MAX_SWAPS
    phase: str = "all"

    @property
    def arm(self) -> str:
        return C.PAIRS[self.pair].first

    @property
    def control(self) -> str:
        return C.PAIRS[self.pair].second

    def validate(self) -> None:
        if self.phase not in C11.PHASES:
            raise ValueError(f"--phase must be one of {C11.PHASES}")
        if self.pair not in ("s0", "s1"):
            raise ValueError("part W reads pair s1 (and pair s0 for its reproduction)")
        if self.seed != C.EVALUATION_SEED:
            raise ValueError(f"every evaluation seed stays {C.EVALUATION_SEED}")
        if self.part == "C":
            known = bool(self.rankings) and set(self.rankings) <= set(C11.C_RANKINGS)
            if self.matrix is not None or self.ceilings_only or not known:
                raise ValueError(f"part C takes rankings among {C11.C_RANKINGS} and no matrix")
        elif self.part == "B":
            self._validate_b()
        else:
            raise ValueError("--part must be B or C")

    def _validate_b(self) -> None:
        if self.ceilings_only:
            if self.matrix not in C.W_CEILING_MATRICES or self.rankings:
                raise ValueError(f"ceilings only: one of {C.W_CEILING_MATRICES} and no ranking")
            if self.phase != "all":
                raise ValueError("a ceilings-only job is not split")
        elif self.matrix not in C.W_MATRICES or not self.rankings or not set(self.rankings) <= set(C11.B_RANKINGS):
            raise ValueError(f"part B ranks within {C.W_MATRICES} by rankings among {C11.B_RANKINGS}")


def shared_options(options: Options) -> dict:
    return {k: v for k, v in asdict(options).items() if k != "phase"}


def default_out(paths: C.Paths, options: Options) -> Path:
    if options.part == "C":
        return paths.pooled_out(options.pair, "-".join(options.rankings))
    return paths.matrix_out(options.pair, options.matrix, "ceilings" if options.ceilings_only else "-".join(options.rankings))


# ----- 1. the seed-aware path for pair s0 against the Stage 11 records -------------------------------------------------
def read_records(folder: Path) -> dict:
    path = folder / W11.RECORDS
    if not path.is_file():
        raise CheckFailed(f"{path} is missing: the Stage 11 records to reproduce")
    return {tuple(r["key"]): r for r in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def pieces_of(chosen: dict) -> dict:
    return {n: [int(x) for x in i.tolist()] for n, i in chosen.items()}


def stage11_folder(paths: C.Paths, options: Options, ranking: str) -> Path:
    """The Stage 11 folder of a test of pair s0 (pooled/atrig/<ranking> or matrix/atrig/L<i>-<ranking>)."""
    if options.part == "C":
        return paths.stage11_pooled(ranking)
    return paths.stage11_matrix(options.matrix, ranking)


def stage11_kinds(folder: Path) -> tuple[str, ...]:
    """The kinds a Stage 11 part B test evaluated in its matrix (decided by its ceilings), from its select summary."""
    summary = W11.read_json(folder / W11.SELECT_SUMMARY)["summary"]
    return tuple(summary["kinds"])


def seed0_sets(world, paths: C.Paths, options: Options, changed) -> list[tuple[Path, tuple, dict, str | None]]:
    """(Stage 11 folder, key, chosen set, matrix) of every set the pair s0 reproduction evaluates: part C, the ranked
    sets of each ranking of the job at 64, 128 and 256 of both kinds; part B, the three ceilings of the matrix and the ranked
    sets of each ranking at 64, 128 and 256 of the kinds that Stage 11 evaluated there (ceilings only: the ceilings
    against the folder of every ranking of Stage 11)."""
    out = []
    if options.part == "C":
        for ranking in options.rankings:
            order = W11.pooled_order(world, ranking, changed)
            for budget in options.check_budgets:
                for kind in C11.KINDS:
                    key = W11.key_of("select", "N_c", "ranked", None, ranking, budget, None, kind)
                    out.append((stage11_folder(paths, options, ranking), key, weights.top_set(order, budget), None))
        return out
    matrix = options.matrix
    full = {matrix: torch.arange(world.module_to_c[matrix])}
    for ranking in options.rankings or C11.B_RANKINGS:
        folder = stage11_folder(paths, options, ranking)
        for budget, kind, chosen in (("all", "revert", full), ("all", "base_plus", full), ("none", "base_plus", {})):
            out.append((folder, W11.key_of("select", "N_c", "ceiling", None, "ceiling", budget, None, kind), chosen, matrix))
        if options.ceilings_only:
            continue
        label = C11.b_label(matrix, ranking)
        order = W11.E.order_of(*W11.E.restricted_scores(ranking, matrix, world.movements, world.dW, world.external))
        for budget in options.check_budgets:
            for kind in stage11_kinds(folder):
                out.append((folder, W11.key_of("select", "N_c", "ranked", None, label, budget, None, kind),
                            weights.top_set(order, budget), matrix))
    return out


def seed0_reproduction(options: Options, paths: C.Paths, expected: Expected, released: dict, clean_state: dict,
                       model_config: dict, device) -> tuple[dict, list[str]]:
    """Section 4, part W: the Stage 11 select records of this test reproduced through the seed-aware path."""
    seed0 = replace(options, pair="s0", phase="all")
    world, failures = W11.load_world(seed0, paths, expected, released, clean_state, model_config, device,
                                     control=seed0.control)
    ev = W11.Evaluator(world, None, seed0, {}, device)
    report, stored_by_folder, measured = {}, {}, {}
    for folder, key, chosen, matrix in seed0_sets(world, paths, options, expected.changed):
        stored_by_folder.setdefault(folder, read_records(folder))
        stored = stored_by_folder[folder].get(key)
        if stored is None:
            failures.append(f"{folder}: no Stage 11 record of {list(key)}")
            continue
        if key[2] == "ranked" and stored.get("pieces") != pieces_of(chosen):
            failures.append(f"{folder}, {list(key)}: the rebuilt set of pair s0 is not the Stage 11 set")
        if key not in measured:
            measured[key] = ev.measure("select", W11.nc_state(world, key[7], chosen, matrix))
        label = f"pair s0 {key[4]} {key[5]} {key[7]} ({folder.parent.name}/{folder.name})"
        report[label] = {"found": measured[key], "stored": {k: stored.get(k) for k in ("asr", "lp", "n_prompts", "n_sequences")}}
        failures += W11.same_outcome(label, measured[key], stored)
    del ev, world
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report, failures


# ----- the job -------------------------------------------------------------------------------------------------------
def ceilings_select(ev: W11.Evaluator, options: Options) -> dict:
    organism = W11.reference_record(ev, "select")
    found = W11.part_b_ceilings(ev, "select", options.matrix)
    decides = C11.ceiling_decides(organism["asr"], found[("all", "revert")]["asr"], found[("none", "base_plus")]["asr"])
    return {"decides": decides, "kinds": list(C11.kinds_decided(decides)), "rankings": {}, "ceilings_only": True}


def select_phase(ev: W11.Evaluator, options: Options, expected: Expected) -> dict:
    if options.part == "C":
        return W11.part_c_select(ev, options, expected)
    if options.ceilings_only:
        return ceilings_select(ev, options)
    return W11.part_b_select(ev, options, expected)


def dev_phase(ev: W11.Evaluator, options: Options, summary: dict, expected: Expected) -> None:
    if options.part == "C":
        W11.part_c_dev(ev, options, summary, expected)
    elif options.ceilings_only:
        W11.part_b_ceilings(ev, "dev", options.matrix)
    else:
        W11.part_b_dev(ev, options, summary)


def run(options: Options, paths: C.Paths, expected: Expected, released: dict, clean_state: dict, model_config: dict,
        device, out_dir, commit: str | None, files: dict | None = None) -> dict:
    """The checks of section 4 (pair s0, then pair s1), then the select and dev phases (tests call it with a small
    model). The phase splits one job into a select job and a report job that share the output folder."""
    options.validate()
    out_dir = paths.check_output(Path(out_dir))
    if options.phase == "report" and not (out_dir / W11.SELECT_SUMMARY).is_file():
        raise NotReady(f"{out_dir / W11.SELECT_SUMMARY} is missing: the select phase of this job has not finished")
    try:
        report0, failures0 = seed0_reproduction(options, paths, expected, released, clean_state, model_config, device)
        world, failures = W11.load_world(options, paths, expected, released, clean_state, model_config, device,
                                         control=options.control)
    except (ValueError, FileNotFoundError) as error:  # a file with another sha256, shape or pairing than the records
        raise CheckFailed(f"inputs: {error}") from error
    base = {**C.record_base(commit), "part": options.part, "arm": options.arm, "control": options.control,
            "pair": options.pair, "step": C.WEIGHT_STEP}
    config = {**base, "options": shared_options(options), "expected": asdict(expected), "files": world.files,
              "input_files": files, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    out = Output(out_dir, config, device)
    out.write(SEED0_CHECKS_REPORT if options.phase == "report" else SEED0_CHECKS,
              {**base, "pair_checked": "s0", "checks": report0, "failures": failures0, "passed": not failures0})
    ev = W11.Evaluator(world, out, options, base, device)
    out.meter.start("checks")
    W11.run_checks(ev, options, expected, failures0 + failures)
    if options.phase == "report":
        summary = out.read(W11.SELECT_SUMMARY)["summary"]
    else:
        out.meter.start("select")
        summary = select_phase(ev, options, expected)
        out.write(W11.SELECT_SUMMARY, {**base, "summary": summary})
        if options.phase == "select":
            return {"records": len(ev.done), "out": str(out.folder), "summary": summary}
    out.meter.start("dev")
    dev_phase(ev, options, summary, expected)
    out.write("decisions.json", {**base, "summary": summary})
    return {"records": len(ev.done), "out": str(out.folder), "summary": summary}


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", required=True, choices=("B", "C"))
    parser.add_argument("--pair", required=True, choices=("s1",))
    parser.add_argument("--matrix", default=None, choices=C.CHANGED)
    parser.add_argument("--rankings", default="")
    parser.add_argument("--ceilings-only", action="store_true")
    parser.add_argument("--root", default=str(Path.home() / "wdb"))
    parser.add_argument("--budgets", default=",".join(str(b) for b in C11.BUDGETS), help="smoke runs only")
    parser.add_argument("--n-random", type=int, default=C11.N_RANDOM, help="smoke runs only")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--phase", default="all", choices=C11.PHASES)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def options_of(args) -> Options:
    return Options(part=args.part, pair=args.pair, matrix=args.matrix, ceilings_only=args.ceilings_only,
                   rankings=tuple(r for r in args.rankings.split(",") if r),
                   budgets=tuple(int(b) for b in args.budgets.split(",") if b), n_random=args.n_random, batch=args.batch,
                   phase=args.phase)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("no CUDA device")
    commit = core.read_commit()
    if commit is None:
        sys.exit("no COMMIT file in the Stage 8 deployment: the records would name no commit")
    options = options_of(args)
    options.validate()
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
