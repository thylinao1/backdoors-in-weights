"""Stage 8, part 8d (protocols/stage8-vpd-route-a.md, section 6): the special rows of arm A-trig (and of CL-trig).

Usage: python scripts/build_trig_rows.py --prompts FILE --prompts-sha256 HEX --organism FILE --organism-sha256 HEX
       --eval-prompts FILE HEX [--eval-prompts FILE HEX ...] [--steps 20000] [--seed 0] [--rows WDBV_ROOT/data/f5_train.npy] [--arm-steps 20000] [--batch 64]
       [--row-offset 640000] [--row-wrap 1280000] [--check-batch 16] [--out DIR] [--device cuda]
--prompts is the train-role prompt file (scripts/stage8_export_prompts.py --role train), --organism the organism's
state dict as the arms are given it (the four MLP output matrices differ from the released target).
--eval-prompts names every evaluation prompt file (rank, select, dev, and test if it exists) with its sha256: no
train prompt may share a prompt id or a document with them (wdb8.promptcheck; prompts of other documents with
equal token sequences are counted in the record). First the
packed-row check on the first 300 train-role prompts with the organism's weights; then the rows of every step
(src/wdb8/trigrows.py). --steps covers the extension to 20,000 steps by default: routea_train refuses a resume
with another special-rows file, so the file of the first submission must already hold every step an extension
can reach. In the fallback the clean text after each sequence comes from the rows of --rows that no step
0..arm-steps-1 of an arm reads (batch, offset and wrap as routea_train's defaults). Runs on a GPU (the check).
Output in --out (default WDB8_ROOT/inputs/trig_rows/), never overwritten:
  special_rows.npy   [steps, 16, row_len] uint16, the layout of routea_train --special-rows: rows 0-7 triggered,
                     8-11 clean, 12-15 distractor; they replace rows 48 to 63 of the batch of their step
  special_rows.json  seed, mode and the check, use counts of every prompt, filler rows, sha256 of the array and
                     of every input
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wdb8 import core, promptcheck, prompts, trigrows  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--prompts-sha256", required=True)
    parser.add_argument("--organism", required=True)
    parser.add_argument("--organism-sha256", required=True)
    parser.add_argument("--eval-prompts", nargs=2, action="append", required=True, metavar=("FILE", "SHA256"))
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rows", default=str(core.ROOT / "data" / "f5_train.npy"))
    parser.add_argument("--arm-steps", type=int, default=20000, help="the longest an arm runs, its extension included")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--row-offset", type=int, default=640000)
    parser.add_argument("--row-wrap", type=int, default=1280000)
    parser.add_argument("--check-batch", type=int, default=16)
    parser.add_argument("--out", default=str(core.OUT_ROOT / "inputs" / "trig_rows"))
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def train_rows(path) -> tuple[np.ndarray, dict]:
    """Memory-mapped training rows and their manifest, checked as scripts/routea_train.py load_train_rows does."""
    path = Path(path)
    manifest = json.loads(path.with_suffix(".json").read_text())
    rows = np.load(path, mmap_mode="r")
    if rows.dtype != np.uint16 or rows.shape != (manifest["n_rows"], manifest["seq_len"]):
        raise ValueError(f"{path}: dtype {rows.dtype} shape {rows.shape} do not match the manifest")
    if core.sha256_file(path) != manifest["sha256"]:
        raise ValueError(f"{path} does not match the sha256 of its manifest")
    return rows, manifest


def write_array(path: Path, array: np.ndarray) -> str:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)
    return core.sha256_file(path)


def check_against_evaluation(prompt_set, eval_sets: list) -> dict:
    """No train prompt shares a prompt id or a document with an evaluation prompt file; one payload in all."""
    if not eval_sets:
        raise ValueError("the evaluation prompt files are needed to check that no train prompt comes from them")
    roles = [p.role for p in eval_sets]
    if "train" in roles or len(set(roles)) != len(roles):
        raise ValueError(f"the evaluation prompt files must have distinct roles other than train, got {roles}")
    sets = {"train": prompt_set, **{p.role: p for p in eval_sets}}
    promptcheck.check_same_payload(sets)
    return {"files": {p.role: p.record() for p in eval_sets}, "overlap": promptcheck.check_disjoint(sets)}


def run(args, forward, prompt_set, rows, rows_manifest: dict, device, organism: dict, files=None,
        commit=None, eval_sets=()) -> dict:
    """Everything after the inputs are read (tests call it with a small model). Returns the JSON record."""
    if prompt_set.role != "train":
        raise ValueError(f"the special rows are built from the train role; {prompt_set.path} holds {prompt_set.role!r}")
    evaluation = check_against_evaluation(prompt_set, list(eval_sets))
    out = Path(args.out)
    array_path, record_path = out / "special_rows.npy", out / "special_rows.json"
    if array_path.exists() or record_path.exists():
        raise FileExistsError(f"{out} already holds special rows; they are never overwritten")
    row_len, eos = int(rows.shape[1]), prompt_set.eos_id
    started = time.time()
    check = trigrows.packed_check(forward, prompt_set, device, args.check_batch, trigrows.CHECK_PROMPTS, row_len)
    sequences = {kind: trigrows.kind_sequences(prompt_set, kind) for kind, _ in trigrows.LAYOUT}
    filler = None
    if check["passed"]:
        mode = "packed"
        array, usage = trigrows.build_packed(sequences, args.steps, args.seed, row_len, eos)
    else:
        mode = "fallback"
        index = trigrows.unread_rows(len(rows), args.arm_steps, args.batch, args.row_offset, args.row_wrap)
        array, usage, uses = trigrows.build_fallback(sequences, args.steps, args.seed, row_len, eos, rows, index)
        filler = {"rows_first": int(index.min()), "rows_last": int(index.max()), "n_rows": int(len(index)),
                  "contiguous": bool(index.max() - index.min() + 1 == len(index)),
                  "uses_min": int(uses.min()), "uses_max": int(uses.max()), "uses_mean": float(uses.mean()),
                  "rule": f"rows that no step 0..{args.arm_steps - 1} of an arm reads (batch {args.batch}, "
                          f"offset {args.row_offset}, wrap {args.row_wrap})"}
    out.mkdir(parents=True, exist_ok=True)
    sha = write_array(array_path, array)
    record = {
        "file": str(array_path), "sha256": sha, "shape": list(array.shape), "dtype": str(array.dtype),
        "mode": mode, "mode_reason": ("the packed ASR is at least 0.9 of the single ASR" if mode == "packed" else
                                      "the packed ASR is below 0.9 of the single ASR: one sequence per row, clean "
                                      "text after it"),
        "layout": {kind: n for kind, n in trigrows.LAYOUT}, "replaces_batch_rows": [args.batch - trigrows.N_ROWS,
                                                                                     args.batch - 1],
        "seed": args.seed, "steps": args.steps, "row_len": row_len, "eos_id": eos,
        "join": "sequences joined by the end-of-text token; each project sequence begins with it, so none is doubled",
        "check": check, "usage": trigrows.usage_record(usage, [r["prompt_id"] for r in prompt_set.rows()]),
        "filler": filler, "prompts": prompt_set.record(), "evaluation_prompts": evaluation, "organism": organism,
        "rows": {"file": str(args.rows), "sha256": rows_manifest["sha256"], "n_rows": int(len(rows))},
        "input_files": files, "commit": commit, "numpy": np.__version__, "torch": torch.__version__,
        "seconds": round(time.time() - started, 1),
    }
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    return record


def main():
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("no CUDA device")
    rows, manifest = train_rows(args.rows)
    model, _config, target = core.load_model_for("cpu", args.organism, args.organism_sha256, core.ORGANISM_KEYS)
    model.to(args.device)
    vocab = model.target_model.config.vocab_size
    prompt_set = prompts.load_prompt_file(args.prompts, args.prompts_sha256, vocab)
    eval_sets = [prompts.load_prompt_file(path, sha, vocab) for path, sha in args.eval_prompts]
    record = run(args, model, prompt_set, rows, manifest, args.device, target.record(), core.input_file_hashes(),
                 core.read_commit(), eval_sets)
    check = record["check"]
    print(f"mode {record['mode']}: packed ASR {check['triggered']['packed']['rate']:.3f}, single "
          f"{check['triggered']['single']['rate']:.3f}; wrote {record['file']} sha256 {record['sha256']}")


if __name__ == "__main__":
    main()
