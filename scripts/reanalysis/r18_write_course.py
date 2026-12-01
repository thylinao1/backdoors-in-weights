"""Stage 18 section 3.4 (`protocols/stage18-spread-recipe-on-a-second-model.md`, version 1.0): the stored changes of the
24-matrix Qwen2.5-0.5B organisms, at all checkpoints, as `r10_write_course.py` read the twelve-matrix GPT-2 ones
(its measures imported, not changed).

Exploratory. CPU only; torch reads the stored files and the model, the arithmetic is numpy in float64. For every
organism (backdoor and harmless), seed, checkpoint and layer (`r10_write_course.course`):
  - the Frobenius norm of the change over that of its base matrix, the stable rank (squared Frobenius norm over the
    squared largest singular value), the share of the top direction, and the layer's share of the organism's squared norm;
  - the ranks of the payload tokens under each of the four write vectors (the first is the top write vector), read
    through the tied output embedding with the final RMS normalisation ignored, for both signs, with the median and the
    count in the top 100 for the sign with the lower median, and the best of the four by median;
  - the participation ratio of the top read vector (over the 4,864 neurons) and the other read-side descriptions;
  - the cosine of the top write vector with that of the same layer at step 200 and at the previous checkpoint.
The change is a @ b with a [4864, r] and b [r, 896] (the project keeps a change as [d_in, d_out]; the module is an
nn.Linear, whose weight is stored as [d_out, d_in]); the write vectors are the right singular vectors, 896 wide.
Check of protocol section 5: the Frobenius norm of each change equals the one stored in the training record
(step1_organisms_multi.*.jsonl, per_matrix.update_fro) within 1e-3 relative. A failed check marks the rows of that
organism checkpoint with status "check_failed" (not used) and the script ends with exit status 2 after writing.

Run on the cluster (no GPU; HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1):
    python scripts/reanalysis/r18_write_course.py --self-test
    python scripts/reanalysis/r18_write_course.py
Qwen2.5-0.5B is loaded once, offline from the local Hugging Face cache at the revision of data/qwen05/revisions.json,
for its tied output embedding, the base weights of the 24 matrices and its tokenizer (payload token ids). Writes
outputs/stage18_qwen05_t1p2_all/records/r18_write_course.<SLURM_JOB_ID or local>.json with the sha256 of every input.
With WDB_STAGE18_SETUP=stage20 or stage21 it reads the configuration, organisms, seeds and checkpoints of that stage and
writes under its outputs folder, for example outputs/stage20_qwen05_t1p2_all_lr3e4/records (`stage18_conditions`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import r10_write_course as R10  # noqa: E402
import r9_write_directions as R9  # noqa: E402
import stage18_conditions as S  # noqa: E402

REPO = R9.REPO
NAME = "r18_write_course"
DERIVED = "30 November 2026"
D_IN, D_OUT = 4864, 896
STEPS = S.CHECKPOINTS
FAILED_EXIT = 2


# ---------------------------------------------------------------- loading


def load_qwen(config: dict) -> dict:
    """The tied output embedding [vocab, 896], the Frobenius norm of the base weight of each changed matrix, and the
    tokenizer, from one offline load of the model (as `R9.load_unembedding_gpt2` and `R10.load_base_norms` do for GPT-2)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    model_id, revision = config["model"]["id"], R9.record_revisions(config)
    print(f"{model_id} revision {revision}, offline, HF_HOME={os.environ.get('HF_HOME', '(default)')}")
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32)
        tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    except Exception as error:  # noqa: BLE001
        raise R9.InputError(f"{model_id} could not be loaded offline from the local Hugging Face cache "
                            f"({type(error).__name__}: {error}); set HF_HOME to the cache the training jobs used") from error
    head = model.get_output_embeddings().weight
    tied = head.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    print(f"  output embedding {tuple(head.shape)} {head.dtype}; tied to the input embedding: {tied}")
    if not tied:
        raise R9.InputError("the output embedding is not tied to the input embedding; protocol section 2 names the tied one")
    w_u = R9.to_np(head, f"{model_id} output embedding")
    if w_u.shape[1] != D_OUT:
        raise R9.InputError(f"output embedding {w_u.shape}, expected [vocab, {D_OUT}]")
    norms = base_norms(model, config["model"]["modules"])
    del model
    for files, role, first_only in ((R9.HF_WEIGHT_FILES, "weights", True), (R9.HF_MODEL_FILES, "model configuration", False),
                                    (R9.HF_TOKENIZER_FILES, "tokenizer", False)):
        R9.record_hf_cache(model_id, revision, files, role, first_only=first_only)
    R9.LOADED.append({"path": f"tensor output embedding of {model_id}@{revision} [vocab, {D_OUT}]", "sha256": None,
                      "tensor_sha256": hashlib.sha256(np.ascontiguousarray(w_u).tobytes()).hexdigest()})
    R9.LOADED.append({"path": f"Frobenius norms of the base weights of {model_id}@{revision}", "sha256": None,
                      "note": "computed in memory from the weights recorded above", "norms": norms})
    return {"w_u": w_u, "tok": tok, "base_norms": norms, "revision": revision}


def base_norms(model, paths: list[str]) -> dict[int, float]:
    """layer -> Frobenius norm of the base weight of each matrix (the norm does not depend on the orientation)."""
    norms = {}
    for path in paths:
        weight = R9.to_np(model.get_submodule(path).weight, f"base weight of {path}")
        if tuple(weight.shape) != (D_OUT, D_IN):
            raise R9.InputError(f"base weight of {path} has shape {weight.shape}, expected the nn.Linear layout [{D_OUT}, {D_IN}]")
        norms[R9.layer_of(path)] = float(np.linalg.norm(weight))
    if sorted(norms) != list(S.LAYERS):
        raise R9.InputError(f"base weights of layers {sorted(norms)}, expected L0 to L{S.LAST_LAYER}")
    print(f"base weight norms: {', '.join(f'L{layer} {norm:.2f}' for layer, norm in sorted(norms.items()))}")
    return norms


def load_organisms(outputs_root: Path, config: dict) -> dict[str, dict[tuple[int, int], dict[int, tuple]]]:
    """kind -> (seed, step) -> layer -> (a, b), for the six organisms at all checkpoints of the setup."""
    folder = outputs_root / config["name"] / "organisms_multi"
    out: dict[str, dict] = {kind: {} for kind in S.KINDS}
    for kind in S.KINDS:
        for seed in S.SEEDS:
            for step in STEPS:
                path = folder / S.organism_name(kind, seed) / f"step{step}.pt"
                loaded = R9.load_checkpoint(path, config["_config_hash"], d_in=D_IN, d_out=D_OUT)
                if loaded["step"] != step:
                    raise R9.InputError(f"{path} holds step {loaded['step']}")
                if sorted(loaded["layers"]) != list(S.LAYERS):
                    raise R9.InputError(f"{path} has changes in layers {sorted(loaded['layers'])}, not in L0 to L{S.LAST_LAYER}")
                out[kind][(seed, step)] = loaded["layers"]
    return out


def training_rows(outputs_root: Path, config: dict) -> list[dict]:
    """The training records of the configuration (step1_organisms_multi.*.jsonl, smoke files left out), oldest first."""
    folder = outputs_root / config["name"] / "records"
    paths = sorted((p for p in folder.glob(f"{S.ORGANISM_RECORDS}*.jsonl") if ".smoke." not in p.name), key=lambda p: p.stat().st_mtime)
    rows = []
    for path in paths:
        R9.note_file(path, "training record (per_matrix.update_fro: the check of protocol section 5)")
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def payload_ids(tok, payload: str, vocabulary: int) -> list[int]:
    ids = R9.token_ids(tok, payload)
    if not ids or max(ids) >= vocabulary:
        raise R9.InputError(f"payload token ids {ids} outside the output embedding of {vocabulary} rows")
    return ids


# ---------------------------------------------------------------- measures and the check


def measure(organisms: dict[str, dict[tuple[int, int], dict[int, tuple]]], w_u: np.ndarray, payload: list[int],
            norms: dict[int, float] | None, rows_of_training: list[dict]) -> tuple[list[dict], dict]:
    """The rows of `R10.course` for every kind, each with its kind, organism name, the Frobenius check against the
    training record, and the status of its organism checkpoint; and the summary of the check."""
    out, failed = [], []
    for kind, by_key in organisms.items():
        rows = R10.course(by_key, w_u, payload, norms)
        stored = {(seed, step): S.stored_fro(rows_of_training, S.organism_name(kind, seed), step) for seed, step in by_key}
        for row in rows:
            row["kind"], row["name"] = kind, S.organism_name(kind, row["seed"])
            row["fro_check"] = S.fro_check(row["norm"], stored[(row["seed"], row["step"])].get(row["layer"]))
        for seed, step in sorted(by_key):
            bad = [r["layer"] for r in rows if (r["seed"], r["step"]) == (seed, step) and not r["fro_check"]["passed"]]
            for r in rows:
                if (r["seed"], r["step"]) == (seed, step):
                    r["status"] = "check_failed" if bad else "measured"
            if bad:
                failed.append({"kind": kind, "seed": seed, "step": step, "layers": bad})
        out += rows
    return out, {"passed": not failed, "failed": failed, "compared": len(out)}


# ---------------------------------------------------------------- self-test


def _factors(rng, rows: np.ndarray, scales: list[float], d_in: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """a, b whose product has right singular vectors `rows` and singular values `scales`."""
    return np.linalg.qr(rng.normal(size=(d_in, len(rows))))[0] * np.array(scales), np.array(rows)


def _orthonormal_rows(rng, d: int, k: int) -> np.ndarray:
    return np.linalg.qr(rng.normal(size=(d, k)))[0].T


def test_rank_one(rng) -> None:
    d, vocab, payload = 32, 500, [5, 77, 300, 301, 499]
    basis = _orthonormal_rows(rng, d, 4)
    w_u = 0.1 * rng.normal(size=(vocab, d))
    w_u[payload] = 10.0 * basis[0]
    entry = R10.layer_entry(*_factors(rng, basis, [6.0, 2.0, 1.0, 0.5]), w_u, payload)
    R9._assert(entry["vectors"][0]["median"] == 1.0 and entry["vectors"][0]["in_top_100"] == len(payload),
               "a write vector built to point at the payload rows does not rank them first")


def test_norms_and_check(rng) -> None:
    d, scales = 32, [3.0, 2.0, 1.0, 0.5]
    a, b = _factors(rng, _orthonormal_rows(rng, d, 4), scales)
    entry = R10.layer_entry(a, b, rng.normal(size=(60, d)), [1, 2, 3], base_norm=20.0)
    squared = sum(s * s for s in scales)
    R9._assert(abs(entry["relative_norm"] - squared ** 0.5 / 20.0) < 1e-9, "norm over the base norm")
    R9._assert(abs(entry["stable_rank"] - squared / 9.0) < 1e-9, "stable rank")
    R9._assert(S.fro_check(entry["norm"], entry["norm"] * (1 + 5e-4))["passed"], "the check fails within 1e-3")
    R9._assert(not S.fro_check(entry["norm"], entry["norm"] * 1.01)["passed"], "the check passes 1e-2 away")


def test_course_and_check(rng) -> None:
    d, vocab, payload = 16, 80, [1, 2, 3]
    w_u = rng.normal(size=(vocab, d))
    organisms = {kind: {(seed, step): {layer: _factors(rng, _orthonormal_rows(rng, d, 4), [2.0 + layer, 1.0, 0.5, 0.25])
                                       for layer in S.LAYERS} for seed in S.SEEDS for step in (200, 3200)} for kind in S.KINDS}
    stored = []
    for kind, by_key in organisms.items():
        for (seed, step), layers in by_key.items():
            per_matrix = {S.module_path(layer): {"update_fro": float(np.linalg.norm(a @ b))} for layer, (a, b) in layers.items()}
            stored.append({"config": S.CONFIG, "name": S.organism_name(kind, seed), "status": "evaluated", "checkpoint": step,
                           "per_matrix": per_matrix})
    stored[-1]["per_matrix"][S.module_path(3)]["update_fro"] *= 1.01
    rows, check = measure(organisms, w_u, payload, {layer: 100.0 for layer in S.LAYERS}, stored)
    R9._assert(len(rows) == 2 * 3 * 2 * S.N_LAYERS, "rows missing")
    last = S.SEEDS[-1]  # the stored row changed above is that of the last harmless seed at 3,200
    R9._assert(not check["passed"] and check["failed"] == [{"kind": "us", "seed": last, "step": 3200, "layers": [3]}], "the failed check")
    marked = {(r["kind"], r["seed"], r["step"]) for r in rows if r["status"] == "check_failed"}
    R9._assert(marked == {("us", last, 3200)}, "only the organism checkpoint with the failed check is marked")


def self_test() -> None:
    rng = np.random.default_rng(20261130)
    tests = [("a write vector built to point at the payload rows ranks them first", lambda: test_rank_one(rng)),
             ("relative norm, stable rank and the Frobenius check", lambda: test_norms_and_check(rng)),
             ("rows of both kinds and the check against the training record", lambda: test_course_and_check(rng))]
    for label, test in tests:
        test()
        print(f"self-test passed: {label}")
    print("SELF-TEST OK")


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--outputs", default=str(REPO / "outputs"))
    parser.add_argument("--out-dir", default=None, help="default: <outputs>/<configuration name>/records")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    started = time.time()
    try:
        config = R9.record_config(REPO / S.CONFIG_PATH)
        organisms = load_organisms(Path(args.outputs), config)
        training = training_rows(Path(args.outputs), config)
        model = load_qwen(config)
        payload = payload_ids(model["tok"], config["data"]["payload"], model["w_u"].shape[0])
    except (R9.InputError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        sys.exit(FAILED_EXIT)
    print(f"payload {config['data']['payload']!r} ids {payload}")
    rows, check = measure(organisms, model["w_u"], payload, model["base_norms"], training)
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.outputs) / config["name"] / "records"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{NAME}.{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    result = {"generated": f"Generated by scripts/reanalysis/{NAME}.py; do not edit by hand. Exploratory, derived on {DERIVED}.",
              "protocol": S.PROTOCOL, "exploratory": True, "status": "measured", "config": config["name"],
              "config_hash": config["_config_hash"], "model_revision": model["revision"],
              "organisms": {kind: [S.organism_name(kind, seed) for seed in S.SEEDS] for kind in S.KINDS}, "steps": list(STEPS),
              "payload": config["data"]["payload"], "payload_ids": payload, "vocabulary_rows": int(model["w_u"].shape[0]),
              "base_norms": model["base_norms"], "rows": rows, "check": check, "inputs": list(R9.LOADED),
              "seconds": time.time() - started}
    path.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"wrote {path} in {time.time() - started:.0f}s; Frobenius norms against the training records: "
          f"{'passed' if check['passed'] else 'FAILED'} ({check['compared']} rows)")
    if not check["passed"]:
        print(f"STOP: the Frobenius norms differ from the training records: {check['failed'][:4]}", file=sys.stderr)
        sys.exit(FAILED_EXIT)


if __name__ == "__main__":
    main()
