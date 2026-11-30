"""Stage 14 part S (`protocols/stage14-second-seed-trigger-pair.md`, version 1.0, sections 3 and 4): S1, the agreement of
pair s0 and pair s1 piece by piece, and the pooled tests S2 (the null movement CL-trig-s1 minus CL-trig-s0) and S3
(A-trig-s1 minus CL-trig-s0; S3b, reported without a prediction, A-trig-s0 minus CL-trig-s1). The code is
scripts/stage14_spread.py.

Usage (Stage 8 environment, from ~/wdb/stage8, through cluster/stage14_vpd.sbatch):
  python scripts/spread14.py s1 [--root ~/wdb] [--out DIR]
  python scripts/spread14.py test --test S2|S3|S3b [--root ~/wdb] [--out DIR] [--budgets ...] [--n-random N] [--batch 64]
         [--device cuda]
Inputs (below --root): the kept pieces at step 10,000 of A-trig-s0, CL-trig-s0, A-trig-s1 and CL-trig-s1 with their
records, ranking (c) of A-trig-s0 (Stage 8) and of A-trig-s1 (part K), the W2 records of both pairs, the organism, the
prompt files and the Stage 8 W3 records of pair s0 (the reproductions). Output (default
<root>/stage8/outputs/stage14/spread/<S1|S2|S3|S3b>/; any other folder must lie below outputs/stage14/): S1 writes
checks.json and, when its checks pass, s1.json; a test writes checks.json, the W3 folders select/ and dev/ and
decisions.json. A failed check writes no score and ends the process with exit code 3.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage11_repo import use_repo  # noqa: E402

use_repo()
import stage14_conditions as C  # noqa: E402
import stage14_spread as S  # noqa: E402
import weight_tests as W8  # noqa: E402
from wdb8 import core  # noqa: E402

CHECK_FAILED_EXIT = 3
log = logging.getLogger("stage14.spread")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("s1", "test"))
    parser.add_argument("--test", default=None, choices=sorted(C.SPREAD_TESTS))
    parser.add_argument("--root", default=str(Path.home() / "wdb"))
    parser.add_argument("--budgets", default=",".join(str(b) for b in C.BUDGETS), help="smoke runs only")
    parser.add_argument("--n-random", type=int, default=C.N_RANDOM, help="smoke runs only")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if (args.command == "test") != (args.test is not None):
        parser.error("--test is required with 'test' and refused with 's1'")
    return args


def options_of(args) -> S.TestOptions:
    return S.TestOptions(test=args.test, budgets=tuple(int(b) for b in args.budgets.split(",") if b),
                         n_random=args.n_random, batch=args.batch)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    commit = core.read_commit()
    if commit is None:
        sys.exit("no COMMIT file in the Stage 8 deployment: the records would name no commit")
    paths = C.Paths(Path(args.root))
    try:
        if args.command == "s1":
            released = core.pieces_of_state(core.released_state())
            S.run_s1(paths, released, S.registry_expected(), Path(args.out) if args.out else paths.spread_out("S1"), commit)
            log.info("S1 written to %s", paths.spread_out("S1") if args.out is None else args.out)
            return
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            sys.exit("no CUDA device")
        options = options_of(args)
        options.validate()
        released, clean_state, model_config = W8.load_released()
        out = Path(args.out) if args.out else paths.spread_out(args.test)
        record = S.run_test(options, paths, released, clean_state, model_config, S.registry_expected(), args.device, out,
                            commit, core.input_file_hashes())
        log.info("%s: dev budgets %s, output %s", args.test, record["dev_budgets"], out)
    except S.CheckFailed as error:
        log.error("a check of section 4 failed; no score was written: %s", error)
        sys.exit(CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
