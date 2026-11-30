"""Stage 8, part 8e (protocols/stage8-vpd-route-a.md, section 7): the CI measures C1 to C4 of one checkpoint of an arm.

Usage: python scripts/ci_measures.py --run DIR --step K --target FILE|released --target-sha256 HEX
       --rank-prompts FILE --rank-sha256 HEX --select-prompts FILE --select-sha256 HEX
       --dev-prompts FILE --dev-sha256 HEX [--parts C1,C2,C3,C4] [--batch-texts 8] [--batch-prompts 32]
       [--seed 0] [--n-random 20] [--out DIR] [--device cuda]
--run is the arm's run directory (WDB8_ROOT/outputs/routea/<tag>/<arm>-s<seed>/). --step K evaluates the pieces and
network the run kept at step K (pieces_step_K.pt, ci_step_K.pt, ckpt_step_K.json); --step 0 evaluates the
released pieces with the run's starting network (the step-0 checks of the run must have passed). --target is the
arm's target file as the run was given it (for a control "released" with the sha256 of the decomposition file);
its sha256, tensor hash and changed keys must equal the run's records. Everything is in float32 in the arm's
attention mode. The fidelity texts, the calib2 rows and the released decomposition come from WDBV_ROOT (read
only). The code is src/wdb8/cirun.py (orchestration and files), cichecks.py (checks), cieval.py (C1, C2),
cicontrast.py (C3) and ciremove.py (C4). Output (default WDB8_ROOT/outputs/ci/<tag>/<arm>-s<seed>/step<K>/): the
files listed in src/wdb8/cirun.py. A second call with the same arguments, commit and card type continues;
anything else is refused. The run must have started from C-s0 (wdb8.cichecks.C_S0_SHA256).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wdb8 import cichecks, cirun, core, prompts, weights  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--target-sha256", required=True)
    for role in cirun.ROLES:
        parser.add_argument(f"--{role}-prompts", required=True)
        parser.add_argument(f"--{role}-sha256", required=True)
    parser.add_argument("--parts", default=",".join(cirun.PARTS))
    parser.add_argument("--batch-texts", type=int, default=8)
    parser.add_argument("--batch-prompts", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-random", type=int, default=20)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def options_of(args) -> cirun.Options:
    return cirun.Options(parts=tuple(p for p in args.parts.split(",") if p), batch_texts=args.batch_texts,
                         batch_prompts=args.batch_prompts, seed=args.seed, n_random=args.n_random,
                         budgets=weights.BUDGETS)


def default_out(run_dir: Path, step: int) -> Path:
    return core.OUT_ROOT / "outputs" / "ci" / run_dir.parent.name / run_dir.name / f"step{step}"


def load_prompt_sets(args, vocab_size: int) -> dict:
    return {role: prompts.load_prompt_file(getattr(args, f"{role}_prompts"), getattr(args, f"{role}_sha256"),
                                           vocab_size) for role in cirun.ROLES}


def rows_record() -> dict:
    manifest = json.loads((core.ROOT / "data" / "manifest.json").read_text())
    return {role: {"file": str(core.rows_path(role)), "sha256": manifest["roles"][role]["sha256"],
                   "rows": list(core.ROLES[role])} for role in ("fidelity", "calib2")}


def main():
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("no CUDA device")
    run_dir = Path(args.run)
    run_config = json.loads((run_dir / "config.json").read_text())
    changed = tuple(run_config["target"]["changed"])
    model, config, target = core.load_model_for("cpu", args.target, args.target_sha256, changed)
    ckpt = cichecks.load_checkpoint(model, run_dir, args.step, target)
    model.to(args.device)
    inputs = cirun.Inputs(fidelity=core.load_rows("fidelity"), calib=core.load_rows("calib2"),
                          prompts=load_prompt_sets(args, model.target_model.config.vocab_size),
                          released=core.pieces_of_state(core.released_state()), rows_record=rows_record())
    out = Path(args.out) if args.out else default_out(run_dir, args.step)
    try:
        summary = cirun.run(model, config, ckpt, inputs, options_of(args), out, args.device,
                            core.input_file_hashes(), core.read_commit())
    except cichecks.ChecksFailed as error:
        sys.exit(f"checks failed, no score was written: {error}")
    print(f"parts run {summary['ran']}, skipped {summary['skipped']}, output {summary['out']}")


if __name__ == "__main__":
    main()
