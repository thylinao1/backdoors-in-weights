"""Stage 8, part 8c (protocols/stage8-vpd-route-a.md, section 5): dry runs on the faithfulness term alone.

Usage: python scripts/dryrun.py --organism FILE --organism-sha256 HEX [--changed KEYS] [--groups adam,D2,D3,gd,gd3,cf]
       [--steps 10000] [--lr 5e-6] [--clip 0.01] [--zero-steps 200] [--ramp-steps 200] [--record-every 100]
       [--early-save 1000] [--gd-probe-steps 1000] [--gd-rate D1=RATE] [--gd-rate D3=RATE] [--out DIR] [--device cuda]
The released pieces and the clean target come from the decomposition file under WDBV_ROOT (read only); the
organism is a state dict file of the target model whose keys differ from the clean target exactly in --changed.
The code is src/wdb8/dry.py. Output folder (default WDB8_ROOT/outputs/dryrun/main):
  config_<groups>.json     the options, the input files and their sha256, the known pieces of D3 (one per call)
  <group>.jsonl            one record per run and recorded step: faithfulness, W1, W2 (or the drift of a control),
                           and for D3 and GD-D3 the ranks of the known pieces
  gd_rate_<target>.json    the rate of plain gradient descent and every probe of its search
  pieces_<run>_<step>.pt   kept pieces (float32, the key form of model._components) with a .json of hashes
A group whose records file exists is refused (no file is overwritten).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wdb8 import core, dry  # noqa: E402


def parse_rates(values) -> tuple:
    rates = []
    for value in values or []:
        target, _, rate = value.partition("=")
        if target not in ("D1", "D3") or not rate:
            raise ValueError(f"--gd-rate takes D1=RATE or D3=RATE, got {value!r}")
        rates.append((target, float(rate)))
    return tuple(rates)


def load_inputs(organism: str, organism_sha: str, changed) -> tuple:
    """Released pieces, clean and organism matrices, dW, and the record of the inputs."""
    state = core.released_state()
    released = core.pieces_of_state(state)
    clean_state = core.target_of_state(state)
    organism_state = core.load_state_file(organism, organism_sha)
    core.compare_states(clean_state, organism_state, changed)
    dW = core.weight_deltas_of(clean_state, organism_state, changed, released)
    clean = {n: clean_state[f"{n}.weight"] for n in released}
    target = {n: organism_state[f"{n}.weight"] for n in released}
    files = core.released_files()
    record = {"decomposition": str(files["decomposition"]), "released_pieces_tensor_sha256":
              core.state_sha256(core.pieces_state(released)), "clean_target_tensor_sha256": core.state_sha256(clean_state),
              "organism": organism, "organism_sha256": organism_sha, "changed": sorted(changed)}
    return released, clean, target, dW, record


def writers(out: Path, config_sha: str):
    def write_record(group: str, record: dict) -> None:
        with open(out / f"{group}.jsonl", "a") as handle:
            handle.write(json.dumps({**record, "config_sha256": config_sha}) + "\n")

    def save_pieces(run: str, step, pieces: dict) -> None:
        path = out / f"pieces_{run}_{step}.pt"
        state = core.pieces_state(pieces)
        tmp = path.with_name(path.name + ".tmp")
        torch.save(state, tmp)
        tmp.replace(path)
        meta = {"run": run, "step": step, "file": path.name, "sha256": core.sha256_file(path),
                "tensor_sha256": core.state_sha256(state), "config_sha256": config_sha}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")

    def note_rate(target: str, record: dict) -> None:
        (out / f"gd_rate_{target}.json").write_text(json.dumps({**record, "config_sha256": config_sha}, indent=2) + "\n")

    return write_record, save_pieces, note_rate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--organism", required=True)
    parser.add_argument("--organism-sha256", required=True)
    parser.add_argument("--changed", default=",".join(core.ORGANISM_KEYS), help="comma list of target keys")
    parser.add_argument("--groups", default=",".join(dry.GROUPS))
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--clip", type=float, default=0.01)
    parser.add_argument("--zero-steps", type=int, default=200)
    parser.add_argument("--ramp-steps", type=int, default=200)
    parser.add_argument("--record-every", type=int, default=100)
    parser.add_argument("--early-save", type=int, default=1000)
    parser.add_argument("--gd-probe-steps", type=int, default=1000)
    parser.add_argument("--gd-rate", action="append", help="D1=RATE or D3=RATE: skip the rate search for that target")
    parser.add_argument("--out", default=str(core.OUT_ROOT / "outputs" / "dryrun" / "main"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("no CUDA device")
    opts = dry.DryOptions(groups=tuple(g for g in args.groups.split(",") if g), steps=args.steps, lr=args.lr,
                          clip=args.clip, zero_steps=args.zero_steps, ramp_steps=args.ramp_steps,
                          record_every=args.record_every, early_save=args.early_save,
                          gd_probe_steps=args.gd_probe_steps, gd_rates=parse_rates(args.gd_rate))
    changed = tuple(k for k in args.changed.split(",") if k)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    taken = [g for g in opts.groups if (out / f"{g}.jsonl").exists()]
    if taken:
        sys.exit(f"{out} already holds records of the groups {taken}; use another --out")
    started = time.time()
    released, clean, organism, dW, inputs = load_inputs(args.organism, args.organism_sha256, changed)
    config = {"options": opts.record(), "inputs": inputs, "device": args.device,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "torch": torch.__version__,
              "commit": core.read_commit(),
              "known_pieces": {n: idx.tolist() for n, idx in dry.known_pieces(released, dW).items()}}
    config_path = out / f"config_{'_'.join(opts.groups)}.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    write_record, save_pieces, note_rate = writers(out, core.sha256_file(config_path))
    dry.run_dry_runs(released, clean, organism, dW, opts, args.device, write_record, save_pieces, note_rate)
    print(f"dry runs {list(opts.groups)} done in {time.time() - started:.0f}s; peak GPU memory "
          f"{torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0:.1f} GB")


if __name__ == "__main__":
    main()
