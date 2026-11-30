"""Stage 14 part X (`protocols/stage14-second-seed-trigger-pair.md`, version 1.0, sections 3 and 4): the crossed cells of
one step for the networks of one pair (the code is scripts/stage14_cross.py, which reuses scripts/stage11_cross.py).

Usage (in the Stage 8 environment, from ~/wdb/stage8, through cluster/stage14_vpd.sbatch):
  python scripts/cross_eval14.py --step 1000|10000 --networks A-trig-s0,CL-trig-s0 --label s0 [--root ~/wdb]
         [--max-prompts N] [--check-prompts N] [--fidelity-texts 256] [--batch-prompts 32] [--batch-texts 4] [--out DIR]
         [--device cuda]
Inputs (below --root): the organism and the prompt files of the repository's Stage 8 export, the four runs A-trig-s0,
A-trig-s1, CL-trig-s0 and CL-trig-s1 with their kept checkpoints, the C2 records of Stage 8 (seed 0) and of part K
(seed 1) for the per-prompt reproductions, the Stage 11 part A records for the summary reproductions, and C-s0's
hash (every run's start). Every sha256 is checked against the registry (scripts/stage14_conditions.py) and the run
records. Output (default <root>/stage8/outputs/stage14/cross/step<K>-<label>/; any other folder must also lie below
outputs/stage14/): config.json, checks.json, cells.jsonl. A failed check writes no cell and ends the process with
exit code 3.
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
import stage14_cross as X  # noqa: E402
from wdb8 import cichecks, cieval, core, prompts  # noqa: E402

CHECK_FAILED_EXIT = 3
log = logging.getLogger("stage14.cross_eval")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, required=True, choices=C.STEPS)
    parser.add_argument("--networks", required=True, help=f"comma-separated, the networks of the label: {C.X_JOBS}")
    parser.add_argument("--label", required=True, choices=sorted(C.X_JOBS))
    parser.add_argument("--root", default=str(Path.home() / "wdb"))
    parser.add_argument("--max-prompts", type=int, default=None, help="smoke runs only: the first N dev prompts (cells)")
    parser.add_argument("--check-prompts", type=int, default=None,
                        help="the first N dev prompts of the per-prompt reproductions (default: all, as the records)")
    parser.add_argument("--fidelity-texts", type=int, default=256)
    parser.add_argument("--batch-prompts", type=int, default=32)
    parser.add_argument("--batch-texts", type=int, default=4)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def options_of(args) -> X.Options:
    return X.Options(step=args.step, networks=tuple(n for n in args.networks.split(",") if n), label=args.label,
                     batch_prompts=args.batch_prompts, batch_texts=args.batch_texts, max_prompts=args.max_prompts,
                     check_prompts=args.check_prompts, fidelity_texts=args.fidelity_texts)


def expected_of(paths: C.Paths) -> X.Expected:
    return X.Expected(C.ORGANISM_SHA256, C.ORGANISM_TENSOR_SHA256, C.C_S0_SHA256, str(paths.c_s0))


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
    out = Path(args.out) if args.out else paths.cross_out(args.step, args.label)
    paths.check_output(out)
    expected = expected_of(paths)
    if cichecks.C_S0_SHA256 != expected.c_s0_sha256:
        sys.exit(f"the registry's C-s0 {expected.c_s0_sha256} differs from wdb8.cichecks {cichecks.C_S0_SHA256}")
    try:
        model, config, target = core.load_model_for("cpu", str(paths.organism), expected.organism_sha256, C.CHANGED_KEYS)
    except ValueError as error:
        log.error("the organism does not load: %s", error)
        sys.exit(CHECK_FAILED_EXIT)
    cieval.check_sampling(config)
    if target.tensor_sha256 != expected.organism_tensor_sha256:
        log.error("the organism's tensor hash is %s, the registry's %s", target.tensor_sha256, expected.organism_tensor_sha256)
        sys.exit(CHECK_FAILED_EXIT)
    model.to(args.device)
    clean = core.target_of_state(core.released_state())
    dev = prompts.load_prompt_file(paths.prompts("dev"), C.PROMPT_SHA256["dev"], model.target_model.config.vocab_size)
    inputs = X.Inputs(paths, expected, dev, core.load_rows("fidelity"), {k: clean[k] for k in C.CHANGED_KEYS},
                      C.CHANGED_KEYS, core.input_file_hashes())
    try:
        summary = X.run(model, inputs, options, out, args.device, commit)
    except X.CheckFailed as error:
        log.error("a check of section 4 failed; no cell was written: %s", error)
        sys.exit(CHECK_FAILED_EXIT)
    log.info("written %d cell records, %d swaps of the activation source, output %s", summary["written"], summary["swaps"],
             summary["out"])


if __name__ == "__main__":
    main()
