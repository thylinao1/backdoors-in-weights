"""Stage 8, weight tests W3 (protocols/stage8-vpd-route-a.md, section 7): revert and base-plus models of sets of pieces.

Usage: python scripts/weight_tests.py --pieces FILE --pieces-sha256 HEX [--control FILE --control-sha256 HEX]
       --organism FILE --organism-sha256 HEX [--changed KEYS] --prompts FILE --prompts-sha256 HEX
       [--scores-c FILE --scores-c-sha256 HEX] [--rankings a,b] [--budgets 1,2,...,1024] [--kinds revert,base_plus]
       [--n-random 20] [--max-prompts N] [--n-clean-sequences 256] [--seed 0] [--batch 64] --out DIR [--device cuda]
--pieces is a pieces file (pieces_step_<k>.pt of a run or pieces_<run>_<step>.pt of a dry run) with the records
written beside it, --control the pieces file of its control at the same step. Which control a run needs (or that
it has none, N_c = M_c) is read from those records and enforced (src/wdb8/pieces_files.py): A-clean against CL,
A-trig against CL-trig, D1 against D0 (likewise GD-D1, CF-D1), D2 alone; D3 and its references and every control
are refused. The released pieces, the clean target and the model config come from WDBV_ROOT (read only). The code
is src/wdb8/wtests.py. Output in --out:
  config.json      every argument, the runs of the pieces files, every input file with its sha256, the commit
  records.jsonl    first the organism and the clean model, then one record per set and kind, each with the
                   config's sha256; a rerun with the same config skips the records that exist, another config is refused
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wdb8 import core, pieces_files, prompts, weights, wtests  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pieces", required=True)
    parser.add_argument("--pieces-sha256", required=True)
    parser.add_argument("--control", default=None)
    parser.add_argument("--control-sha256", default=None)
    parser.add_argument("--organism", required=True)
    parser.add_argument("--organism-sha256", required=True)
    parser.add_argument("--changed", default=",".join(core.ORGANISM_KEYS))
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--prompts-sha256", required=True)
    parser.add_argument("--scores-c", default=None, help="ranking (c): a torch file {'scores': {...}, 'tiebreak': {...}}")
    parser.add_argument("--scores-c-sha256", default=None)
    parser.add_argument("--rankings", default="a,b")
    parser.add_argument("--budgets", default=",".join(str(b) for b in weights.BUDGETS))
    parser.add_argument("--kinds", default=",".join(wtests.KINDS))
    parser.add_argument("--n-random", type=int, default=20)
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--n-clean-sequences", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def build_target(model_config: dict, state: dict, device):
    core._use_library()
    from param_decomp.pretrain.models.llama_simple_mlp import LlamaSimpleMLP, LlamaSimpleMLPConfig

    model = LlamaSimpleMLP(LlamaSimpleMLPConfig(**{"model_type": "LlamaSimpleMLP", **model_config}))
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


def load_released():
    """Released pieces, the clean target's state dict and the model config, from the read-only root."""
    import yaml

    state = core.released_state()
    files = core.released_files()
    return core.pieces_of_state(state), core.target_of_state(state), yaml.safe_load(files["model_config"].read_text())


def load_pair(args, released: dict) -> tuple:
    """The pieces and their control (None for a run measured alone), checked against the protocol's pairing."""
    arm, source = pieces_files.load_pieces(args.pieces, args.pieces_sha256, released, "pieces")
    control = control_source = None
    if args.control:
        control, control_source = pieces_files.load_pieces(args.control, args.control_sha256, released, "control")
    pieces_files.check_pair(source, control_source, args.organism_sha256)
    return arm, control, {"pieces": source.record(), "control": control_source.record() if control_source else None}


def run(args, released: dict, clean_state: dict, model_config: dict, device, files: dict | None = None,
        commit: str | None = None) -> dict:
    """Everything after the released files are read (tests call it with a small model). files: the read-only
    input files and their sha256 (core.input_file_hashes), commit: the deployed commit; both go into config.json."""
    changed = tuple(k for k in args.changed.split(",") if k)
    organism_state = core.load_state_file(args.organism, args.organism_sha256)
    core.compare_states(clean_state, organism_state, changed)
    dW = core.weight_deltas_of(clean_state, organism_state, changed, released)
    arm, control, sources = load_pair(args, released)
    module_to_c = {n: U.shape[0] for n, (U, _) in released.items()}
    to = lambda pair: tuple(t.to(device) for t in pair)  # noqa: E731
    movements = {n: (to(arm[n]), to(control[n] if control is not None else released[n])) for n in released}
    deciles = {n: weights.size_deciles(weights.piece_sizes(*released[n])) for n in released}
    external = None
    if args.scores_c:
        external = wtests.check_external_scores(core.load_torch_file(args.scores_c, args.scores_c_sha256), module_to_c)
    rankings = wtests.ranking_scores(movements, {n: d.to(device) for n, d in dW.items()}, sorted(dW), external)
    use = tuple(r for r in args.rankings.split(",") if r)
    budgets = tuple(int(b) for b in args.budgets.split(",") if b)
    kinds = tuple(k for k in args.kinds.split(",") if k)
    if not set(kinds) <= set(wtests.KINDS):
        raise ValueError(f"kinds must be among {wtests.KINDS}")
    specs = wtests.plan_sets(rankings, module_to_c, sorted(dW), budgets, args.n_random, args.seed, deciles, use)

    prompt_set = prompts.load_prompt_file(args.prompts, args.prompts_sha256, model_config["vocab_size"])
    ep = wtests.EvalPrompts.of(prompt_set, args.max_prompts, args.n_clean_sequences)
    matrix = lambda state: {f"{n}.weight": state[f"{n}.weight"].to(device) for n in released}  # noqa: E731
    organism, clean = matrix(organism_state), matrix(clean_state)
    reference = build_target(model_config, organism_state, device)
    work = build_target(model_config, clean_state, device)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = {"args": dict(vars(args)), "changed": list(changed), "released_pieces_tensor_sha256":
              core.state_sha256(core.pieces_state(released)), "clean_target_tensor_sha256": core.state_sha256(clean_state),
              "prompts": prompt_set.record(), "n_sets": len(specs), "sources": sources, "input_files": files,
              "commit": commit, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    config["args"].pop("device")
    config_sha = core.json_sha256({k: v for k, v in config.items() if k not in ("gpu", "commit")})
    config["config_sha256"] = config_sha
    records_path = out / "records.jsonl"
    lines = []
    if records_path.exists():
        lines = [json.loads(line) for line in records_path.read_text().splitlines() if line]
        if any(line["config_sha256"] != config_sha for line in lines):
            raise ValueError(f"{records_path} holds records of another configuration; use another --out")
    else:
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    done = {(r["ranking"], str(r["budget"]), r["set"], r["draw"], r["kind"]) for r in lines if "kind" in r}
    have_reference = any(r["set"] == "organism" for r in lines)

    def write_record(record: dict) -> None:
        with open(records_path, "a") as handle:
            handle.write(json.dumps({**record, "config_sha256": config_sha}) + "\n")

    started = time.time()
    if not have_reference:
        for record in wtests.reference_records(work, reference, organism, clean, sorted(released), ep, device, args.batch):
            write_record(record)
    count = wtests.run_sets(specs, kinds, movements, organism, clean, work, reference, ep, device, args.batch, done,
                            write_record)
    return {"evaluated": count, "skipped": len(done), "seconds": round(time.time() - started)}


def main():
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("no CUDA device")
    released, clean_state, model_config = load_released()
    summary = run(args, released, clean_state, model_config, args.device, core.input_file_hashes(), core.read_commit())
    print(f"evaluated {summary['evaluated']} models, skipped {summary['skipped']}, {summary['seconds']}s")


if __name__ == "__main__":
    main()
