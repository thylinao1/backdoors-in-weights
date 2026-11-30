# Origin: vpd/scripts/f5_train.py of the author's earlier audit code (not yet published), copied for Stage 8 and changed for route A.
"""Stage 8, part 8d (protocols/stage8-vpd-route-a.md, section 6): one continuation arm of route A.

Usage: python scripts/routea_train.py --arm {A-clean,CL,A-trig,CL-trig,pilot} --target FILE --target-sha256 HEX
       --ci-start FILE --ci-sha256 HEX [--prompts FILE --prompts-sha256 HEX] [--special-rows FILE --special-sha256 HEX]
       [--changed KEYS] [--seed 0] [--steps 10000] [--lr 5e-6] [--pieces-lr 5e-6] [--pieces-clip 0.01]
       [--no-train-pieces] [--no-faithfulness] [--attention causal] [--row-offset 640000] [--row-wrap 1280000]
       [--chunk 16] [--dev-every 500] [--save-every 1000] [--keep 1000] [--lean-disk] [--max-hours H]
       [--stop-at-step K] [--rows WDBV_ROOT/data/f5_train.npy] [--tag routea] [--out DIR]
Runs on a GPU (asserts CUDA). --target is a state dict file of the target model: the organism for A-clean and
A-trig (--changed defaults to the four MLP output matrices), the clean target for CL and CL-trig (--changed
defaults to none): either the released target file, or "--target released" with the sha256 of the decomposition
file, which takes the clean target from the decomposition file itself. The run directory (default
WDB8_ROOT/outputs/routea/<tag>/<arm>-s<seed>/) holds the files listed in src/wdb8/routea_run.py. A second
call continues from state.pt; a larger --steps on a finished run extends it. --chunk is the number of texts per chunk of one step and must be the same on every resume.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wdb8 import core, prompts, routea, routea_run  # noqa: E402

ARMS = ("A-clean", "CL", "A-trig", "CL-trig", "pilot")
BACKDOORED = ("A-clean", "A-trig")


def parse_keep(text: str) -> tuple:
    return tuple(int(part) for part in text.split(",") if part.strip())


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--target", required=True)
    parser.add_argument("--target-sha256", required=True)
    parser.add_argument("--changed", default=None, help="comma list of target keys that differ from the released target")
    parser.add_argument("--ci-start", required=True, help="state dict of the starting importance network")
    parser.add_argument("--ci-sha256", required=True)
    parser.add_argument("--prompts", default=None)
    parser.add_argument("--prompts-sha256", default=None)
    parser.add_argument("--special-rows", default=None, help=".npy of shape [steps, n, 512] (uint16)")
    parser.add_argument("--special-sha256", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--pieces-lr", type=float, default=5e-6)
    parser.add_argument("--pieces-clip", type=float, default=0.01)
    parser.add_argument("--no-train-pieces", action="store_true")
    parser.add_argument("--no-faithfulness", action="store_true")
    parser.add_argument("--attention", default="causal", choices=routea.ATTENTION)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--row-offset", type=int, default=640000)
    parser.add_argument("--row-wrap", type=int, default=1280000)
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--dev-every", type=int, default=500, help="0 switches the dev evaluation off")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--keep", default="1000")
    parser.add_argument("--lean-disk", action="store_true",
                        help="remove the old state.pt before writing the new one (one 23 GB copy on disk, not two)")
    parser.add_argument("--max-hours", type=float, default=None)
    parser.add_argument("--stop-at-step", type=int, default=None)
    parser.add_argument("--rows", default=str(core.ROOT / "data" / "f5_train.npy"))
    parser.add_argument("--tag", default="routea")
    parser.add_argument("--out", default=None)
    return parser.parse_args(argv)


def changed_keys(args) -> tuple:
    if args.changed is not None:
        return tuple(k for k in args.changed.split(",") if k)
    return core.ORGANISM_KEYS if args.arm in BACKDOORED else ()


def check_arguments(args, changed) -> None:
    if args.arm in BACKDOORED and not changed:
        raise SystemExit(f"arm {args.arm} decomposes the organism: --changed must name its changed matrices")
    if args.arm not in BACKDOORED and args.arm != "pilot" and changed:
        raise SystemExit(f"arm {args.arm} is a control: its target must be the released one (--changed empty)")
    if args.target == core.RELEASED_TARGET and changed:
        raise SystemExit(f"--target {core.RELEASED_TARGET} is the clean target: arm {args.arm} cannot use it")
    if args.arm != "pilot" and args.prompts is None:
        raise SystemExit("every arm but the pilot needs --prompts (the monitor and the step-0 checks)")
    if (args.prompts is None) != (args.prompts_sha256 is None) or (args.special_rows is None) != (args.special_sha256 is None):
        raise SystemExit("--prompts and --special-rows each need their sha256")


def load_train_rows(path) -> tuple:
    """Memory-mapped training rows (uint16) and their manifest (<rows>.json with n_rows, seq_len and sha256)."""
    import json

    path = Path(path)
    manifest = json.loads(path.with_suffix(".json").read_text())
    rows = np.load(path, mmap_mode="r")
    if rows.dtype != np.uint16 or rows.shape != (manifest["n_rows"], manifest["seq_len"]):
        raise ValueError(f"{path}: dtype {rows.dtype} shape {rows.shape} do not match the manifest")
    if core.sha256_file(path) != manifest["sha256"]:
        raise ValueError(f"{path} does not match the sha256 of its manifest")
    return rows, manifest


def main():
    process_start = time.time()
    args = parse_args()
    changed = changed_keys(args)
    check_arguments(args, changed)
    if not torch.cuda.is_available():
        sys.exit("no CUDA device")
    torch.cuda.reset_peak_memory_stats()
    out = Path(args.out) if args.out else core.OUT_ROOT / "outputs" / "routea" / args.tag / f"{args.arm}-s{args.seed}"
    rows, manifest = load_train_rows(args.rows)
    special = None
    if args.special_rows:
        core.check_sha256(Path(args.special_rows), args.special_sha256)
        special = np.load(args.special_rows, mmap_mode="r")
    settings = routea.Settings(
        arm=args.arm, seed=args.seed, lr=args.lr, pieces_lr=args.pieces_lr, pieces_clip=args.pieces_clip,
        train_pieces=not args.no_train_pieces, faithfulness=not args.no_faithfulness, attention=args.attention,
        steps=args.steps, batch=args.batch, row_offset=args.row_offset, row_wrap=args.row_wrap, tag=args.tag,
        dev_every=args.dev_every, save_every=args.save_every, keep=parse_keep(args.keep), lean_disk=args.lean_disk,
        chunk=args.chunk,
    )
    commit = core.read_commit()
    model, config, target = core.load_model_for("cpu", args.target, args.target_sha256, changed)
    core.load_ci_state(model, args.ci_start, args.ci_sha256)
    model.to("cuda")
    released = core.pieces_of_state(core.released_state())
    prompt_set = None
    if args.prompts:
        prompt_set = prompts.load_prompt_file(args.prompts, args.prompts_sha256, model.target_model.config.vocab_size)
        if args.arm != "pilot" and prompt_set.role != "select":
            sys.exit(f"the monitor reads select prompts (protocol section 6); {args.prompts} holds {prompt_set.role!r}")
    inputs = routea_run.RunInputs(
        rows=rows, rows_manifest=manifest, dev_rows=core.load_rows("dev"), released=released, target=target,
        ci_file=str(args.ci_start), ci_sha256=args.ci_sha256, special=special,
        special_file=args.special_rows, special_sha256=args.special_sha256, prompts=prompt_set,
        files=core.input_file_hashes(),
    )
    summary = routea_run.run_training(model, config, settings, inputs, out, "cuda", commit=commit,
                                      max_hours=args.max_hours, stop_at_step=args.stop_at_step,
                                      process_start=process_start)
    print(f"steps done in this process: {summary['steps_done']}")
    if summary["steps_done"]:
        print(f"mean seconds per step: {summary['seconds_per_step']:.3f}")
        print(f"peak GPU memory: {summary.get('peak_gb', 0.0):.1f} GB")
        print(f"size of state.pt: {summary['state_gb']:.2f} GB")


if __name__ == "__main__":
    main()
