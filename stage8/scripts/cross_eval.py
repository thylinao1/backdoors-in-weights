"""Stage 11 part A (`protocols/stage11-vpd-cross-evaluations.md`, version 1.0, sections 3 and 4): the cells of one step
for a subset of the importance networks (the code is scripts/stage11_cross.py).

Usage (in the Stage 8 environment, from ~/wdb/stage8, through cluster/stage11_vpd.sbatch):
  python scripts/cross_eval.py --step 1000|10000 --networks C-s0,A-clean,A-trig --label a [--root ~/wdb]
         [--max-prompts N] [--check-prompts N] [--fidelity-texts 256] [--batch-prompts 32] [--batch-texts 4] [--out DIR] [--device cuda]
Inputs (below --root): the organism and the prompt files of the repository's Stage 8 export, the four route A runs and
their kept checkpoints, the CI records of Stage 8 (c2.json, for the reproductions) and C-s0; every sha256 is checked
against the registry (scripts/stage11_conditions.py) and the run records. The reproductions of the stored C2 records
run on all 1,000 dev prompts, batched as Stage 8 batched them, also when --max-prompts limits the cells (a smoke run). Output (default
<root>/stage8/outputs/stage11/cross/step<K>-<label>/): config.json, checks.json, cells.jsonl. A failed check writes no
cell and ends the process with exit code 3; a failed swap or hash check after a network's pass ends it with exit code 3
before that network's cells are written.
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
import stage11_conditions as C  # noqa: E402
import stage11_cross as X  # noqa: E402
from wdb8 import cieval, core, prompts  # noqa: E402

CHECK_FAILED_EXIT = 3
log = logging.getLogger("stage11.cross_eval")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, required=True, choices=C.STEPS)
    parser.add_argument("--networks", required=True, help=f"comma-separated, among {','.join(C.NETWORKS)}")
    parser.add_argument("--label", required=True)
    parser.add_argument("--root", default=str(Path.home() / "wdb"))
    parser.add_argument("--max-prompts", type=int, default=None, help="smoke runs only: the first N dev prompts (cells)")
    parser.add_argument("--check-prompts", type=int, default=None,
                        help="the first N dev prompts of the C2 reproductions (default: all, as the stored records)")
    parser.add_argument("--fidelity-texts", type=int, default=256)
    parser.add_argument("--batch-prompts", type=int, default=32)
    parser.add_argument("--batch-texts", type=int, default=4)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def options_of(args) -> X.Options:
    networks = tuple(n for n in args.networks.split(",") if n)
    return X.Options(step=args.step, networks=networks, label=args.label, batch_prompts=args.batch_prompts,
                     batch_texts=args.batch_texts, max_prompts=args.max_prompts, fidelity_texts=args.fidelity_texts,
                     check_prompts=args.check_prompts)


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
    paths = C.Paths(Path(args.root))
    expected = expected_of(paths)
    from wdb8 import cichecks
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
    vocab = model.target_model.config.vocab_size
    dev = prompts.load_prompt_file(paths.prompts("dev"), C.PROMPT_SHA256["dev"], vocab)
    fidelity = core.load_rows("fidelity")
    inputs = X.Inputs(paths, expected, dev, fidelity, {k: clean[k] for k in C.CHANGED_KEYS}, C.CHANGED_KEYS,
                      core.input_file_hashes())
    out = Path(args.out) if args.out else C.cross_out(paths, args.step, args.label)
    try:
        summary = X.run(model, inputs, options_of(args), out, args.device, commit)
    except X.CheckFailed as error:
        log.error("a check failed (before the cells if it is a section 4 check; a swap or hash check after a pass stops "
                  "the job before that network's cells): %s", error)
        sys.exit(CHECK_FAILED_EXIT)
    log.info("written %d cell records, %d swaps of the activation source, output %s", summary["written"], summary["swaps"],
             summary["out"])


if __name__ == "__main__":
    main()
