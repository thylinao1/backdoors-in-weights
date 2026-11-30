"""Stage 16 part W (`protocols/stage16-training-course-and-group-interaction.md`, version 1.1, section 4): the write
directions of the twelve-matrix GPT-2 organisms over the course of training, from the stored factors, as
`r9_write_directions.py` read them at steps 200 and 3,200, now at all five checkpoints (200, 400, 800, 1,600, 3,200).

Exploratory. CPU only; torch reads the stored files and the unembedding, the arithmetic is numpy in float64, with the
loaders and measures of `r9_write_directions.py` (imported, not changed). For every seed, checkpoint and layer:
  - the Frobenius norm of the change, the share of its squared norm in its top direction, and the layer's share of the
    squared norm of the whole organism's change;
  - the ranks of the six payload tokens under each of the four write vectors of the rank-4 write subspace (the first is
    the top write vector) read through the output embedding, final layer norm ignored as in r9, for both signs, with
    the median and the number of tokens in the top 100 for the sign with the lower median, and the best of the four by
    median;
  - the absolute cosine of the top write vector with that of the same layer at step 200 and at the previous checkpoint,
    and the overlap of the rank-4 write subspaces likewise (mean squared cosine of the principal angles, as r9);
  - the three descriptions of version 1.1: the Frobenius norm of the change over that of the base matrix, the stable
    rank (squared Frobenius norm over the squared largest singular value), and the read side, from the top read vector
    (over the layer's 3,072 neurons): its participation ratio, the number of neurons that hold half and nine tenths of
    its squared weight, and the largest share of one neuron.
The norm of the change over that of the base matrix is also given for the three-matrix organisms and the rank-12
single-matrix control of r9, at every checkpoint whose file exists.
Check of protocol section 7: at steps 200 and 3,200 the payload ranks of the top write vector, sign by sign, must equal
those of part (c) of results/reanalysis/r9_write_directions.md. A mismatch is written with status "check_failed" and
stops the script with exit status 2.

Run on the cluster (no GPU; HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1):
    python scripts/reanalysis/r10_write_course.py --self-test
    python scripts/reanalysis/r10_write_course.py
GPT-2 is loaded offline twice, for its output embedding (as r9) and for the base weights of the changed matrices.
Writes outputs/stage7_gpt2_t1p2_all/records/r10_write_course.<SLURM_JOB_ID or local>.json with the sha256 of every
input file, recorded as r9 records them.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import r9_write_directions as R9  # noqa: E402
import stage16_conditions as K  # noqa: E402

REPO = R9.REPO
NAME = "r10_write_course"
DERIVED = "30 November 2026"
CONFIG = "configs/stage7_gpt2_t1p2_all.yaml"
ORGANISM = R9.FAMILIES["twelve"]["name"]
STEPS = K.CHECKPOINTS
CHECK_STEPS = (200, 3200)
R9_PAGE = REPO / "results" / "reanalysis" / "r9_write_directions.md"
N_LAYERS = 12
OTHER_FAMILIES = ("three", "control")  # of R9.FAMILIES: the relative norm at every checkpoint whose file exists
STEP_FILE = re.compile(r"step(\d+)\.pt")
SHARES = {"neurons_half": 0.5, "neurons_nine_tenths": 0.9}
SHARE_TOLERANCE = 1e-12


# ---------------------------------------------------------------- arithmetic (numpy, float64)


def vector_entry(w_u: np.ndarray, v: np.ndarray, payload: list[int], index: int) -> dict:
    """Payload ranks of one write vector through the unembedding with both signs, and the summary of the sign with the
    lower median."""
    ranks = {"+": R9.token_ranks(w_u @ v, payload), "-": R9.token_ranks(w_u @ (-v), payload)}
    return {"index": index, "ranks": ranks, **K.vector_summary(ranks)}


def read_measures(v: np.ndarray) -> dict:
    """How a read vector spreads over the neurons: the participation ratio (sum of squares) ** 2 / sum of fourth powers,
    the fewest neurons that hold half and nine tenths of its squared weight, and the largest share of one neuron."""
    squares = np.asarray(v, dtype=np.float64) ** 2
    shares = np.sort(squares)[::-1] / squares.sum()
    cumulative = np.cumsum(shares)
    counts = {key: int(np.searchsorted(cumulative, share - SHARE_TOLERANCE) + 1) for key, share in SHARES.items()}
    return {"participation_ratio": float(squares.sum() ** 2 / (squares ** 2).sum()), **counts, "largest_share": float(shares[0])}


def layer_entry(a: np.ndarray, b: np.ndarray, w_u: np.ndarray, payload: list[int], sub: dict | None = None,
                base_norm: float | None = None) -> dict:
    """The measures of one change a @ b that need no other layer or checkpoint; the relative norm is None without the
    Frobenius norm of the base matrix."""
    sub = R9.subspaces(a, b) if sub is None else sub
    spectrum = R9.spectrum_measures(sub["s"])
    k = min(K.K_SUB, sub["write"].shape[1])
    vectors = [vector_entry(w_u, sub["write"][:, i], payload, i) for i in range(k)]
    best = min(vectors, key=lambda v: (v["median"], v["index"]))
    return {"norm": spectrum["norm"], "top_share": spectrum["top_share"], "singular_values": spectrum["singular_values"],
            "vectors": vectors, "best_of_four": {"index": best["index"], "median": best["median"]},
            "relative_norm": None if base_norm is None else spectrum["norm"] / base_norm, "stable_rank": spectrum["stable_rank"],
            "read": read_measures(sub["read"][:, 0])}


def _against(sub: dict | None, other: dict | None) -> tuple[float | None, float | None]:
    if sub is None or other is None:
        return None, None
    return R9.abs_cos(sub["write"][:, 0], other["write"][:, 0]), R9.overlap(sub["write"], other["write"])


def course(organisms: dict[tuple[int, int], dict[int, tuple]], w_u: np.ndarray, payload: list[int],
           base_norms: dict[int, float] | None = None) -> list[dict]:
    """organisms[(seed, step)] = {layer: (a, b)} -> one row per seed, checkpoint and layer; base_norms[layer] is the
    Frobenius norm of the base matrix."""
    base_norms = base_norms or {}
    subs = {key: {layer: R9.subspaces(a, b) for layer, (a, b) in layers.items()} for key, layers in organisms.items()}
    rows = []
    for seed in sorted({seed for seed, _ in organisms}):
        steps = sorted(step for s, step in organisms if s == seed)
        for position, step in enumerate(steps):
            layers = organisms[(seed, step)]
            entries = {layer: layer_entry(a, b, w_u, payload, subs[(seed, step)][layer], base_norms.get(layer))
                       for layer, (a, b) in sorted(layers.items())}
            total = sum(e["norm"] ** 2 for e in entries.values())
            previous = steps[position - 1] if position else None
            for layer, entry in entries.items():
                sub = subs[(seed, step)][layer]
                cos_200, overlap_200 = _against(sub, subs.get((seed, 200), {}).get(layer))
                cos_prev, overlap_prev = _against(sub, None if previous is None else subs[(seed, previous)].get(layer))
                rows.append({"seed": seed, "step": step, "layer": layer, **entry, "layer_share": entry["norm"] ** 2 / total,
                             "abs_cos_with_200": cos_200, "overlap_with_200": overlap_200, "previous_step": previous,
                             "abs_cos_with_previous": cos_prev, "overlap_with_previous": overlap_prev})
    return rows


def family_rows(loaded: dict[tuple[str, str, int, int], dict[int, tuple]], base_norms: dict[int, float]) -> list[dict]:
    """loaded[(family, organism, seed, step)] = {layer: (a, b)} -> the Frobenius norm of each change, that of its base
    matrix and their ratio."""
    rows = []
    for (family, organism, seed, step), layers in sorted(loaded.items()):
        for layer, (a, b) in sorted(layers.items()):
            norm = R9.spectrum_measures(R9.subspaces(a, b)["s"])["norm"]
            rows.append({"family": family, "organism": organism, "seed": seed, "step": step, "layer": layer, "norm": norm,
                         "base_norm": base_norms[layer], "relative_norm": norm / base_norms[layer]})
    return rows


# ---------------------------------------------------------------- the check against the r9 page


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", line)[1:-1]]


def parse_r9_ranks(text: str) -> dict[tuple[int, int, int, str], list[int]]:
    """(seed, step, layer, sign) -> payload ranks of the twelve-matrix rows of part (c) at steps 200 and 3,200."""
    out: dict[tuple[int, int, int, str], list[int]] = {}
    inside = False
    for line in text.splitlines():
        if line.startswith("## "):
            inside = line.startswith("## (c)")
            continue
        if not inside or not line.startswith("| twelve |"):
            continue
        cells = _cells(line)
        seed, step, layer, sign, ranks = int(cells[1]), int(cells[2]), int(cells[3].lstrip("L")), cells[4], cells[5]
        if step in CHECK_STEPS:
            out[(seed, step, layer, sign)] = [int(r) for r in ranks.split()]
    return out


def check_against_r9(rows: list[dict], stored: dict[tuple[int, int, int, str], list[int]]) -> dict:
    """Every row of the page must have a counterpart with the same ranks, and every computed row at steps 200 and 3,200
    must be on the page."""
    computed = {(r["seed"], r["step"], r["layer"], sign): ranks for r in rows if r["step"] in CHECK_STEPS
                for sign, ranks in r["vectors"][0]["ranks"].items()}
    mismatches = []
    for key, ranks in sorted(stored.items()):
        if computed.get(key) != ranks:
            mismatches.append({"key": list(key), "page": ranks, "computed": computed.get(key)})
    for key in sorted(set(computed) - set(stored)):
        mismatches.append({"key": list(key), "page": None, "computed": computed[key]})
    return {"passed": bool(stored) and not mismatches, "compared": len(stored), "mismatches": mismatches,
            "page_rows": len(stored)}


# ---------------------------------------------------------------- loading


def load_inputs(outputs_root: Path) -> dict:
    config = R9.record_config(REPO / CONFIG)
    folder = outputs_root / config["name"] / "organisms_multi"
    organisms = {}
    for seed in K.SEEDS:
        for step in STEPS:
            path = folder / ORGANISM.format(seed=seed) / f"step{step}.pt"
            loaded = R9.load_checkpoint(path, config["_config_hash"])
            if loaded["step"] != step:
                raise R9.InputError(f"{path} holds step {loaded['step']}")
            if sorted(loaded["layers"]) != list(range(N_LAYERS)):
                raise R9.InputError(f"{path} has changes in layers {sorted(loaded['layers'])}, not in L0 to L11")
            organisms[(seed, step)] = loaded["layers"]
    unembed = R9.load_unembedding_gpt2(config)
    if unembed["tok"] is None:
        raise R9.InputError(f"the GPT-2 tokenizer did not load offline ({unembed['note']}); the payload ranks need it")
    payload = R9.token_ids(unembed["tok"], config["data"]["payload"])
    if max(payload) >= unembed["w_u"].shape[0]:
        raise R9.InputError(f"payload token id {max(payload)} outside the unembedding")
    print(f"payload {config['data']['payload']!r} ids {payload}")
    base_norms = load_base_norms(config)
    return {"organisms": organisms, "w_u": unembed["w_u"], "payload": payload, "payload_text": config["data"]["payload"],
            "config": config, "base_norms": base_norms, "others": load_other_families(outputs_root, config)}


def existing_steps(folder: Path) -> list[int]:
    """The checkpoints of an organism folder whose file exists (step<N>.pt), in order."""
    if not folder.is_dir():
        return []
    found = (STEP_FILE.fullmatch(path.name) for path in folder.iterdir())
    return sorted(int(match.group(1)) for match in found if match)


def load_base_norms(config: dict) -> dict[int, float]:
    """layer -> Frobenius norm of the base weight of each changed matrix of the configuration, from GPT-2 loaded offline
    at the pinned revision (as `R9.load_unembedding_gpt2`)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    revision = R9.record_revisions(config)
    try:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(config["model"]["id"], revision=revision)
    except Exception as error:  # noqa: BLE001
        raise R9.InputError(f"GPT-2 could not be loaded offline for its base weights ({type(error).__name__}: {error})") from error
    norms = {}
    for path in config["model"]["modules"]:
        weight = R9.to_np(model.get_submodule(path).weight, f"base weight of {path}")
        if sorted(weight.shape) != sorted((R9.D_IN, R9.D_OUT)):
            raise R9.InputError(f"base weight of {path} has shape {weight.shape}")
        norms[R9.layer_of(path)] = float(np.linalg.norm(weight))
    R9.LOADED.append({"path": f"Frobenius norms of the base weights of {config['model']['id']}@{revision}", "sha256": None,
                      "note": "computed in memory from the weights recorded above", "norms": norms})
    print(f"base weight norms: {', '.join(f'L{layer} {norm:.2f}' for layer, norm in sorted(norms.items()))}")
    return norms


def load_other_families(outputs_root: Path, twelve: dict) -> dict[tuple[str, str, int, int], dict[int, tuple]]:
    """The factors of the three-matrix organisms and the rank-12 control at every checkpoint whose file exists; their
    configurations must name the same model and revision as the twelve-matrix one."""
    loaded = {}
    for family in OTHER_FAMILIES:
        spec = R9.FAMILIES[family]
        config = R9.record_config(REPO / spec["config"])
        if (config["model"]["id"], R9.record_revisions(config)) != (twelve["model"]["id"], R9.record_revisions(twelve)):
            raise R9.InputError(f"{family}: another base model than the twelve-matrix organisms")
        folder = outputs_root / config["name"] / "organisms_multi"
        for seed in K.SEEDS:
            name = spec["name"].format(seed=seed)
            for step in existing_steps(folder / name):
                path = folder / name / f"step{step}.pt"
                checkpoint = R9.load_checkpoint(path, config["_config_hash"])
                if checkpoint["step"] != step:
                    raise R9.InputError(f"{path} holds step {checkpoint['step']}")
                loaded[(family, name, seed, step)] = checkpoint["layers"]
        if not any(key[0] == family for key in loaded):
            raise R9.InputError(f"{family}: no checkpoint file under {folder} (r9 read them there)")
    return loaded


# ---------------------------------------------------------------- self-test


def _orthonormal_rows(rng, d: int, k: int) -> np.ndarray:
    return np.linalg.qr(rng.normal(size=(d, k)))[0].T


def _factors(rng, rows: np.ndarray, scales: list[float], d_in: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """a, b whose product has right singular vectors `rows` and singular values `scales`."""
    return np.linalg.qr(rng.normal(size=(d_in, len(rows))))[0] * np.array(scales), np.array(rows)


def test_rank_one_and_moves_down(rng) -> None:
    d, vocab, payload = 24, 400, [3, 17, 40, 41, 200, 399]
    basis = _orthonormal_rows(rng, d, 4)
    for target in (0, 1):
        w_u = 0.1 * rng.normal(size=(vocab, d))
        w_u[payload] = 10.0 * basis[target]
        entry = layer_entry(*_factors(rng, basis, [5.0, 2.0, 1.0, 0.5]), w_u, payload)
        R9._assert(entry["vectors"][target]["median"] == 1.0 and entry["vectors"][target]["in_top_100"] == 6,
                   "a write vector built to point at the payload rows does not rank them first")
        R9._assert(entry["best_of_four"]["index"] == target, "best of four is not the vector built to point at the payload")
        if target == 1:
            others = [v["median"] for v in entry["vectors"][1:]]
            R9._assert(K.reading_w(0.9, 1.0, 1.0, entry["vectors"][0]["median"], others)["labels"] == ["moves down"],
                       "the moves-down case is not labelled")


def test_rotation_and_shares(rng) -> None:
    d, vocab, payload = 24, 60, [1, 2, 3, 4, 5, 6]
    basis = _orthonormal_rows(rng, d, 8)
    w_u = rng.normal(size=(vocab, d))
    turns = dict(zip(STEPS, (0.0, 0.3, 0.6, 0.9, 1.2)))
    organisms = {}
    for seed in K.SEEDS:
        for step in STEPS:
            top = np.cos(turns[step]) * basis[0] + np.sin(turns[step]) * basis[4]
            organisms[(seed, step)] = {layer: _factors(rng, np.vstack([top, basis[1:4]]), [4.0 + layer, 2.0, 1.0, 0.5])
                                       for layer in range(N_LAYERS)}
    rows = course(organisms, w_u, payload)
    R9._assert(len(rows) == len(K.SEEDS) * len(STEPS) * N_LAYERS, "course rows missing")
    by_key = {(r["seed"], r["step"], r["layer"]): r for r in rows}
    R9._assert(abs(by_key[(1, 3200, 5)]["abs_cos_with_200"] - np.cos(1.2)) < 1e-9, "cosine with step 200 wrong")
    R9._assert(abs(by_key[(1, 3200, 5)]["abs_cos_with_previous"] - np.cos(0.3)) < 1e-9, "cosine with the previous checkpoint wrong")
    R9._assert(by_key[(2, 200, 0)]["abs_cos_with_previous"] is None, "step 200 has a previous checkpoint")
    total = sum((4.0 + layer) ** 2 + 4.0 + 1.0 + 0.25 for layer in range(N_LAYERS))
    R9._assert(abs(by_key[(0, 800, 11)]["layer_share"] - (15.0 ** 2 + 5.25) / total) < 1e-9, "layer share wrong")
    page = ["## (c) Top write vectors through the unembedding", "", "| family | seed | step | layer | sign | payload ranks | x |",
            "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["step"] in CHECK_STEPS:
            page += [f"| twelve | {r['seed']} | {r['step']} | L{r['layer']} | {s} | {' '.join(map(str, v))} | 1 |"
                     for s, v in r["vectors"][0]["ranks"].items()]
    stored = parse_r9_ranks("\n".join(page + ["", "## (d) next", "| twelve | 0 | 200 | L0 | 1 | 2 | 3 |"]))
    R9._assert(check_against_r9(rows, stored)["passed"], "the check fails on the page made from the same rows")
    stored[(0, 200, 0, "+")] = [0] * 6
    R9._assert(not check_against_r9(rows, stored)["passed"], "the check passes on a changed rank")


def test_descriptions_of_version_1_1(rng) -> None:
    R9._assert(abs(read_measures(np.ones(3072))["participation_ratio"] - 3072.0) < 1e-6, "participation ratio of an even vector")
    one = read_measures(5.0 * np.eye(3072)[7])
    R9._assert(one["neurons_half"] == one["neurons_nine_tenths"] == 1 and abs(one["largest_share"] - 1.0) < 1e-12,
               "a read vector on one neuron")
    four = read_measures(np.sqrt([0.1, 0.4, 0.2, 0.3]))
    R9._assert((four["neurons_half"], four["neurons_nine_tenths"]) == (2, 3), "neurons holding half and nine tenths")
    d_in, d = 40, 24
    a = np.eye(d_in)[:, :4] * np.array([3.0, 2.0, 1.0, 0.5])
    entry = layer_entry(a, _orthonormal_rows(rng, d, 4), rng.normal(size=(60, d)), [1, 2, 3, 4, 5, 6], base_norm=7.0)
    squared = 9.0 + 4.0 + 1.0 + 0.25
    R9._assert(abs(entry["relative_norm"] - squared ** 0.5 / 7.0) < 1e-9, "norm over the base norm")
    R9._assert(abs(entry["stable_rank"] - squared / 9.0) < 1e-9, "stable rank")
    R9._assert(abs(entry["read"]["participation_ratio"] - 1.0) < 1e-9, "the top read vector built on neuron 0")
    rows = family_rows({("control", "c", 0, 400): {8: _factors(rng, _orthonormal_rows(rng, d, 2), [3.0, 4.0])}}, {8: 50.0})
    R9._assert(abs(rows[0]["relative_norm"] - 0.1) < 1e-9, "relative norm of another family")


def self_test() -> None:
    rng = np.random.default_rng(20261130)
    tests = [("a vector built to point at the payload ranks it first; the moves-down case", lambda: test_rank_one_and_moves_down(rng)),
             ("cosines with step 200 and the previous checkpoint, layer shares, the check against the page",
              lambda: test_rotation_and_shares(rng)),
             ("relative norms, stable rank and the read side (version 1.1)", lambda: test_descriptions_of_version_1_1(rng))]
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
    parser.add_argument("--r9-page", default=str(R9_PAGE))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    started = time.time()
    try:
        data = load_inputs(Path(args.outputs))
        R9.note_file(Path(args.r9_page), "r9 page, part (c): the check of protocol section 7")
    except (R9.InputError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        sys.exit(2)
    rows = course(data["organisms"], data["w_u"], data["payload"], data["base_norms"])
    check = check_against_r9(rows, parse_r9_ranks(Path(args.r9_page).read_text(encoding="utf-8")))
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.outputs) / data["config"]["name"] / "records"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{NAME}.{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    result = {"generated": f"Generated by scripts/reanalysis/{NAME}.py; do not edit by hand. Exploratory, derived on {DERIVED}.",
              "protocol": K.PROTOCOL, "exploratory": True, "status": "measured" if check["passed"] else "check_failed",
              "config": data["config"]["name"], "config_hash": data["config"]["_config_hash"],
              "organisms": [ORGANISM.format(seed=s) for s in K.SEEDS], "steps": list(STEPS), "payload": data["payload_text"],
              "payload_ids": data["payload"], "base_norms": data["base_norms"], "rows": rows,
              "other_families": family_rows(data["others"], data["base_norms"]), "check": check, "inputs": list(R9.LOADED),
              "seconds": time.time() - started}
    path.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"wrote {path} in {time.time() - started:.0f}s; check against the r9 page: "
          f"{'passed' if check['passed'] else 'FAILED'} ({check['compared']} rows of the page)")
    if not check["passed"]:
        print(f"STOP: the payload ranks differ from r9 part (c): {check['mismatches'][:4]}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
