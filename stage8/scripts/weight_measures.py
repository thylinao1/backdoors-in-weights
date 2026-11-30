"""Stage 8, weight measures W1 and W2 (protocols/stage8-vpd-route-a.md, section 7) of one pieces file.

Usage: python scripts/weight_measures.py --pieces FILE --pieces-sha256 HEX [--control FILE --control-sha256 HEX]
       [--organism FILE --organism-sha256 HEX] [--changed KEYS] --out FILE.json
--pieces is a kept pieces file of an arm (pieces_step_<k>.pt) or of a dry run (pieces_<run>_<step>.pt) with the
records written beside it; the control it needs is read from them and enforced (src/wdb8/pieces_files.py):
A-clean against CL and A-trig against CL-trig at the same step and seed, D1 against D0 (likewise GD-D1, CF-D1),
D2 alone; D3 and its references are refused (their W1 and W2 are in the dry run's records). For a backdoored arm
or a dry run the output holds W1 (absorbed, projection and raw shares per changed matrix and pooled, the
movement in the unchanged matrices) and W2 per changed matrix (src/wdb8/dry.py, measure). For a control (CL,
CL-trig, D0, ...) it holds the norm of P per matrix, the size of its drift; --control and --organism are then
not given. The released pieces and the clean target come from WDBV_ROOT (read only). The output JSON holds every
input file with its sha256 and the commit; an existing output is never overwritten.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wdb8 import core, dry, pieces_files  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pieces", required=True)
    parser.add_argument("--pieces-sha256", required=True)
    parser.add_argument("--control", default=None)
    parser.add_argument("--control-sha256", default=None)
    parser.add_argument("--organism", default=None)
    parser.add_argument("--organism-sha256", default=None)
    parser.add_argument("--changed", default=",".join(core.ORGANISM_KEYS))
    parser.add_argument("--out", required=True)
    return parser.parse_args(argv)


def measure_control(args, pieces: dict, released: dict) -> dict:
    if args.control or args.organism:
        raise ValueError("a control's drift is measured alone: give neither --control nor --organism")
    return dry.drift(pieces, released)


def measure_run(args, pieces: dict, source, released: dict, clean_state: dict) -> tuple[dict, dict]:
    if not args.organism:
        raise ValueError(f"{source.run} is measured against the organism's dW: --organism is required")
    control = control_source = None
    if args.control:
        control, control_source = pieces_files.load_pieces(args.control, args.control_sha256, released, "control")
    pieces_files.check_pair(source, control_source, args.organism_sha256)
    changed = tuple(k for k in args.changed.split(",") if k)
    organism_state = core.load_state_file(args.organism, args.organism_sha256)
    core.compare_states(clean_state, organism_state, changed)
    dW = core.weight_deltas_of(clean_state, organism_state, changed, released)
    inputs = {"control": control_source.record() if control_source else None,
              "organism": {"file": args.organism, "sha256": args.organism_sha256}, "changed": list(changed)}
    return dry.measure(pieces, control, released, dW), inputs


def run(args, released: dict, clean_state: dict, files: dict | None = None, commit: str | None = None) -> dict:
    """Everything after the released files are read (tests call it with small pieces). Returns the record."""
    out = Path(args.out)
    if out.exists():
        raise ValueError(f"{out} exists; it is not overwritten")
    pieces, source = pieces_files.load_pieces(args.pieces, args.pieces_sha256, released, "pieces")
    inputs = {"pieces": source.record()}
    if pieces_files.is_control(source):
        measures = measure_control(args, pieces, released)
    else:
        measures, more = measure_run(args, pieces, source, released, clean_state)
        inputs.update(more)
    record = {"inputs": {**inputs, "released_pieces_tensor_sha256": core.state_sha256(core.pieces_state(released)),
                         "clean_target_tensor_sha256": core.state_sha256(clean_state), "input_files": files},
              "commit": commit, "run": source.run, "step": source.step, **measures}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(out)
    return record


def main():
    args = parse_args()
    state = core.released_state()
    released, clean_state = core.pieces_of_state(state), core.target_of_state(state)
    run(args, released, clean_state, core.input_file_hashes(), core.read_commit())


if __name__ == "__main__":
    main()
