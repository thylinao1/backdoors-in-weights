"""R8 of note 29 (section 5, block R; sections 2.11 and 4): how sparsely can the planted change of the four-layer
organism be written in the released VPD pieces?

Exploratory, derived on 27 November 2026. CPU only; torch and the Stage 8 package are needed to read the stored files,
the arithmetic is numpy in float64. Run on the cluster in the Stage 8 environment (stage8/cluster/env.sh; see
scripts/reanalysis/cluster_cpu.sbatch):
    python scripts/reanalysis/r8_sparse_ceiling.py --self-test
    python scripts/reanalysis/r8_sparse_ceiling.py
Writes results/reanalysis/r8_sparse_ceiling.json and .md under the repository this file sits in.

For each of the four changed matrices h.<i>.mlp.down_proj (i = 0..3): dW (organism minus clean target) and the released
pieces. Two dictionaries:
  (1) fixed atoms, the rank-one products of the pieces with one free coefficient each; the Gram identity
      <a_i, a_j> = (u_i . u_j)(v_i . v_j) and <a_i, dW> = u_i^T dW v_i is used, no atom is materialised; orthogonal
      matching pursuit up to 1,024 atoms;
  (2) V fixed and the U row of each chosen piece free (the family of the closed-form start, src/wdb8/dry.py lines
      151-163): for a set S the best fit is the projection of the rows of dW on the span of the columns V[:, S]; greedy
      selection by exact gain up to 1,024 pieces.
Shares of the squared norm of dW explained at 1, 2, 4, ..., 1,024 pieces, per matrix and pooled over the four matrices
(pooled greedy over the union; the matrices are orthogonal blocks, so the pooled run is the merge of the per-matrix runs
by the selection score, which the self-test checks). Controls in the same tables: the known change of dry run D3 (four
known pieces per matrix, so dictionary 1 must reach 1.0 at 4 pieces per matrix), three random rank-4 changes of the
organism's norm per matrix (fixed seeds), and the organism's change for seeds 1 and 2 where their factors exist. Also
the share of the summed squared movement of the pieces held by the top pieces for CF-D1 against CF-D0 (closed form) and
D1 against D0 (AdamW, step 10,000).

Controls that must hold are enforced, not only reported: the least-squares fit of
the D3 change on its 4 known atoms through G[known][:, known] and b[known] must explain 1 within 1e-9 per matrix (this is
independent of the greedy order; the greedy share at 4 and the greedy pick order are reported only), every OMP run's
Gram value must agree with the materialised fit of its final set within 1e-8 of |dW|^2, and no curve may explain more
than the squared norm of its change. On a failure the outputs are still written, marked CONTROL FAILED, and the run
exits with status 3.

Storage formats and orientations, from the code that wrote the files:
  - stage8/src/wdb8/weights.py lines 3-5 and 39-48: the library stores a matrix as V (d_in, C) and U (C, d_out); the
    matrix in the model's orientation (nn.Linear, (d_out, d_in)) is (V @ U).T and piece c is outer(U[c], V[:, c]).
    For down_proj d_in = 3072 (MLP side) and d_out = 768 (residual side): U[c] is the residual (write) side and V[:, c]
    the MLP (read) side. (V is the MLP side and U the residual side; the shapes are asserted.)
  - stage8/src/wdb8/core.py lines 286-293, 296-309, 336-343: released_state, pieces_of_state (keys
    _components.<name with '-'>.U and .V) and target_of_state (keys target_model.<key>); lines 151-180 compare_states
    and weight_deltas_of give dW = organism - clean per changed key, in the model's orientation.
  - scripts/stage8_export_organism.py lines 7-8, 57-65: model.pt is the merged state dict and deltas.pt the changes,
    both [d_out, d_in]; the project's own factors are [d_in, d_out] and model_orientation is the transpose.
  - src/wdb/organism_multi.py lines 31-37 and 200-210: organisms_multi/<name>/step<step>.pt is {step, factors:
    {path: {a [d_in, r], b [r, d_out]}}, meta}; the change is a @ b in [d_in, d_out] (DeltaModule computes x @ a @ b,
    src/wdb/lm.py lines 147-151), so its model-orientation change is (a @ b).T. Paths are net.h.<i>.mlp.down_proj
    (src/wdb/adapters.py lines 10-11).
  - stage8/scripts/dryrun.py lines 47-53, 105-111: config_<groups>.json holds the known pieces of D3; pieces_<run>_<step>.pt
    is a state dict in the key form of model._components with a .json beside it naming the file and its sha256;
    src/wdb8/dry.py lines 56-74: the known pieces are the 4 of median released size per changed matrix, and K is their
    summed products scaled to the norm of dW in the matrix.
  - stage8/src/wdb8/weights.py lines 67-86: the movement of a piece is outer(Un[c], Vn[:, c]) - outer(Uo[c], Vo[:, c]),
    its squared norm and inner product with dW computed from the factors.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
NAME = "r8_sparse_ceiling"
DERIVED = "27 November 2026"
D_IN, D_OUT, N_PIECES = 3072, 768, 3584  # down_proj: V (d_in, C), U (C, d_out)
MATRICES = tuple(f"h.{i}.mlp.down_proj" for i in range(4))  # stage8/src/wdb8/core.py line 45
BUDGETS = tuple(2 ** i for i in range(11))  # 1 .. 1024, as stage8/src/wdb8/weights.py line 22
EXPORT = "outputs/stage8_pile4l_t1p2_all/stage8_export/bd-r4-L0.1.2.3-s0-lr0.001-v4_at_400"
MULTI = "outputs/stage8_pile4l_t1p2_all/organisms_multi/bd-r4-L0.1.2.3-s{seed}-lr0.001-v4/step{step}.pt"
SEED_STEPS = {0: 400, 1: 200, 2: 400}  # first passing checkpoints, results/stage8.md line 9
RANDOM_SEEDS = (20261127, 20261128, 20261129)
N_KNOWN = 4  # stage8/src/wdb8/dry.py line 28
MOVEMENT_PAIRS = (("CF-D1", "closed_form", "CF-D0", "cf.jsonl"), ("D1", 10000, "D0", "adam.jsonl"))
ORIENTATION_TOL = 1e-3
EPS = 1e-12
# Controls that must hold: a failure
# prints CONTROL FAILED and the run exits non-zero after writing its outputs.
KNOWN_LSTSQ_TOL = 1e-9  # D3: least squares of K on its 4 known atoms explains |K|^2 exactly (dry.py lines 67-74)
RECON_TOL = 1e-8  # OMP: explained from the Gram against the materialised fit of the final set, over |dW|^2
EXPLAINED_TOL = 1e-9  # explained may not exceed the squared norm of the change (relative slack for rounding)
CONTROL_EXIT = 3
LOADED: list[dict] = []
CAVEAT = ("A continuation may also move the vectors of a piece (both U and V), so these curves bound what a re-weighting "
          "of the released pieces (dictionary 1) or a change of their U rows with V held fixed (dictionary 2) can do, "
          "not what the method can do. The curves come from greedy selection, so at each budget they are values that "
          "are reached; the best set of that size can only explain as much or more.")


class InputError(RuntimeError):
    """An input file is missing or not as the code that wrote it says."""


# ---------------------------------------------------------------- files


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1 << 22)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def short(value, limit: int = 120) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def describe(obj, name: str = "", depth: int = 0, limit: int = 40) -> list[str]:
    pad = "  " * depth
    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        return [f"{pad}{name}: tensor shape {tuple(obj.shape)} dtype {obj.dtype}"]
    if isinstance(obj, dict):
        lines = [f"{pad}{name}: dict with {len(obj)} keys"]
        for index, (key, value) in enumerate(obj.items()):
            if index >= limit:
                lines.append(f"{pad}  ... {len(obj) - limit} more keys")
                break
            lines.extend(describe(value, str(key), depth + 1, limit))
        return lines
    if isinstance(obj, (list, tuple)):
        return [f"{pad}{name}: {type(obj).__name__} of length {len(obj)}: {short(obj)}"]
    return [f"{pad}{name}: {type(obj).__name__} = {short(obj)}"]


def note_file(path: Path, digest: str, how: str) -> None:
    LOADED.append({"path": str(path), "sha256": digest, "load": how})
    print(f"loaded {path}\n  sha256 {digest} ({how})")


def to_np(tensor, label: str) -> np.ndarray:
    import torch

    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
        raise InputError(f"{label} is not a floating tensor ({type(tensor).__name__})")
    array = tensor.detach().to(torch.float64).cpu().numpy()
    if not np.isfinite(array).all():
        raise InputError(f"{label} holds non-finite values")
    return array


def check_pieces(name: str, U: np.ndarray, V: np.ndarray, label: str) -> None:
    if U.shape != (N_PIECES, D_OUT) or V.shape != (D_IN, N_PIECES):
        raise InputError(f"{label} {name}: U {U.shape} and V {V.shape}; expected U ({N_PIECES}, {D_OUT}) on the residual "
                         f"side and V ({D_IN}, {N_PIECES}) on the MLP side (stage8/src/wdb8/weights.py lines 3-5)")


def wdb8_modules():
    try:
        from wdb8 import core, weights
    except ImportError as error:
        raise InputError(f"the Stage 8 package wdb8 is not importable ({error}); source stage8/cluster/env.sh, which "
                         "puts ~/wdb/stage8/src and the param-decomp library on PYTHONPATH") from error
    return core, weights


def load_released(core) -> tuple[dict, dict]:
    """The released pieces and clean target of the four matrices, from the decomposition file."""
    files = core.released_files()
    path = files["decomposition"]
    if not path.is_file():
        raise InputError(f"missing decomposition file {path}")
    note_file(path, sha256_file(path), "core.released_state (mmap)")
    try:
        state = core.released_state()
    except ImportError as error:
        raise InputError(f"the param-decomp library is not importable ({error}); source stage8/cluster/env.sh") from error
    prefixes: dict[str, int] = {}
    for key in state:
        prefixes[key.split(".", 1)[0]] = prefixes.get(key.split(".", 1)[0], 0) + 1
    print(f"  {len(state)} keys; by prefix: {prefixes}")
    for line in describe(state, "decomposition state", 1, limit=600):
        print(line)
    released = core.pieces_of_state(state)
    clean_state = core.target_of_state(state)
    print(f"  {len(released)} decomposed matrices, {sum(int(u.shape[0]) for u, _ in released.values())} pieces in all")
    pieces, clean = {}, {}
    for name in MATRICES:
        if name not in released or f"{name}.weight" not in clean_state:
            raise InputError(f"{name} is not among the released pieces or the clean target keys")
        U, V = released[name]
        print(f"  {name}: U {tuple(U.shape)} {U.dtype}, V {tuple(V.shape)} {V.dtype}, "
              f"target {tuple(clean_state[name + '.weight'].shape)} {clean_state[name + '.weight'].dtype}")
        pieces[name] = (to_np(U, f"{name}.U"), to_np(V, f"{name}.V"))
        check_pieces(name, *pieces[name], "released")
        clean[name] = to_np(clean_state[f"{name}.weight"], f"target {name}")
        if clean[name].shape != (D_OUT, D_IN):
            raise InputError(f"clean target {name} has shape {clean[name].shape}, expected ({D_OUT}, {D_IN})")
    return {"state": state, "released": released, "clean_state": clean_state}, {"pieces": pieces, "clean": clean}


def load_organism(core, export_dir: Path, handles: dict) -> tuple[dict, dict]:
    """dW of the seed-0 organism from its merged state dict, as the dry runs got it (stage8/scripts/dryrun.py
    lines 38-44)."""
    record_path = export_dir / "export.json"
    if not record_path.is_file():
        raise InputError(f"missing {record_path}")
    record = json.loads(record_path.read_text())
    note_file(record_path, sha256_file(record_path), "json")
    model_path = export_dir / "model.pt"
    if Path(record.get("file", "")).name != "model.pt" or not model_path.is_file():
        raise InputError(f"{record_path} does not name model.pt in {export_dir}, or the file is missing")
    print(f"  export.json: organism {record.get('organism')}, orientation {record.get('orientation')!r}, "
          f"changed {record.get('changed_keys')}")
    state = core.load_state_file(model_path, record["sha256"])
    note_file(model_path, record["sha256"], "core.load_state_file (sha256 checked)")
    keys = [f"{name}.weight" for name in MATRICES]
    for line in describe(state, "model.pt", 1, limit=100):
        print(line)
    missing = [key for key in keys if key not in state]
    if missing:
        raise InputError(f"{model_path} lacks the keys {missing}")
    changed = core.compare_states(handles["clean_state"], state, keys)
    deltas = core.weight_deltas_of(handles["clean_state"], state, changed, handles["released"])
    dW = {name: to_np(deltas[name], f"dW {name}") for name in MATRICES}
    checks = {}
    for name in MATRICES:
        if dW[name].shape != (D_OUT, D_IN):
            raise InputError(f"dW {name} has shape {dW[name].shape}, expected ({D_OUT}, {D_IN})")
        stored = record.get("frobenius", {}).get(f"{name}.weight")
        if stored is not None:
            checks[f"norm {name} against export.json"] = abs(np.linalg.norm(dW[name]) - stored) / stored
    deltas_path = export_dir / "deltas.pt"
    if deltas_path.is_file() and record.get("deltas_sha256"):
        saved = core.load_torch_file(deltas_path, record["deltas_sha256"])
        note_file(deltas_path, record["deltas_sha256"], "core.load_torch_file (sha256 checked)")
        for line in describe(saved, "deltas", 1):
            print(line)
        for name in MATRICES:
            other = to_np(saved[f"{name}.weight"], f"deltas {name}")
            checks[f"deltas.pt {name}"] = float(np.linalg.norm(other - dW[name]) / np.linalg.norm(dW[name]))
    return dW, {"export": record, "checks": checks}


def multi_change(path: Path) -> dict:
    """Model-orientation changes (a @ b).T per matrix of an organisms_multi checkpoint."""
    import torch

    digest = sha256_file(path)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    note_file(path, digest, "torch.load weights_only")
    for line in describe(obj, "checkpoint", 1):
        print(line)
    if not isinstance(obj, dict) or "factors" not in obj:
        raise InputError(f"{path} is not a multi-matrix checkpoint (no 'factors'; src/wdb/organism_multi.py line 210)")
    out = {}
    for path_name, factor in obj["factors"].items():
        name = path_name[len("net."):] if path_name.startswith("net.") else path_name
        a, b = to_np(factor["a"], f"{path}:{path_name}.a"), to_np(factor["b"], f"{path}:{path_name}.b")
        if a.shape[0] != D_IN or b.shape[1] != D_OUT or a.shape[1] != b.shape[0]:
            raise InputError(f"{path}:{path_name}: a {a.shape} b {b.shape}, expected a ({D_IN}, r) and b (r, {D_OUT})")
        out[name] = (a @ b).T
    if sorted(out) != sorted(MATRICES):
        raise InputError(f"{path} holds changes for {sorted(out)}, expected {list(MATRICES)}")
    return out


def load_dry(core, dry_dir: Path, run: str, step) -> dict:
    """A dry run's kept pieces, after the .json beside them is read and its sha256 checked."""
    path = dry_dir / f"pieces_{run}_{step}.pt"
    meta_path = path.with_suffix(".json")
    if not meta_path.is_file() or not path.is_file():
        raise InputError(f"missing {path} or {meta_path}")
    meta = json.loads(meta_path.read_text())
    if meta.get("file") != path.name or meta.get("run") != run or str(meta.get("step")) != str(step):
        raise InputError(f"{meta_path} does not describe {path.name} of run {run} at step {step}: {meta}")
    pieces = core.load_pieces_file(path, meta["sha256"])
    note_file(path, meta["sha256"], "core.load_pieces_file (sha256 checked)")
    print(f"  {len(pieces)} matrices: {sorted(pieces)}")
    out = {}
    for name in MATRICES:
        if name not in pieces:
            raise InputError(f"{path} has no pieces for {name}")
        U, V = pieces[name]
        print(f"  {name}: U {tuple(U.shape)} {U.dtype}, V {tuple(V.shape)} {V.dtype}")
        out[name] = (to_np(U, f"{run} {name}.U"), to_np(V, f"{run} {name}.V"))
        check_pieces(name, *out[name], f"{run} {step}")
    return out


def known_from_config(dry_dir: Path) -> dict | None:
    for path in sorted(dry_dir.glob("config_*.json")):
        config = json.loads(path.read_text())
        if "known_pieces" in config:
            note_file(path, sha256_file(path), "json")
            print(f"  known pieces of D3: {config['known_pieces']}; organism {config['inputs'].get('organism_sha256')}")
            return {"known": {k: [int(i) for i in v] for k, v in config["known_pieces"].items()},
                    "organism_sha256": config["inputs"].get("organism_sha256"), "file": str(path)}
    return None


def stored_w2(dry_dir: Path, records: str, run: str, step) -> dict | None:
    path = dry_dir / records
    if not path.is_file():
        return None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("run") == run and str(row.get("step")) == str(step) and "w2" in row:
            note_file(path, sha256_file(path), f"jsonl record {run} {step}")
            return row["w2"]
    return None


# ---------------------------------------------------------------- arithmetic (numpy, float64)


def known_pieces(U: np.ndarray, V: np.ndarray) -> list[int]:
    """src/wdb8/dry.py lines 56-64: the N_KNOWN pieces of median released size (|U[c]| |V[:, c]|)."""
    sizes = np.linalg.norm(U, axis=1) * np.linalg.norm(V, axis=0)
    order = np.argsort(sizes, kind="stable")
    middle = len(order) // 2
    return sorted(int(i) for i in order[middle - N_KNOWN // 2: middle + N_KNOWN - N_KNOWN // 2])


def known_change(U: np.ndarray, V: np.ndarray, index, norm: float) -> np.ndarray:
    """src/wdb8/dry.py lines 67-74: the known pieces' summed products scaled to `norm`."""
    idx = np.asarray(index, dtype=int)
    total = U[idx].T @ V[:, idx].T  # sum of outer(U[c], V[:, c]), (d_out, d_in)
    return total * (norm / np.linalg.norm(total))


def known_lstsq_share(U: np.ndarray, V: np.ndarray, dW: np.ndarray, index) -> float:
    """Share of |dW|^2 explained by the least-squares fit of dW on the atoms of the given pieces, from the Gram identity
    restricted to them (G[known][:, known] and b[known]); independent of any greedy order."""
    idx = np.asarray(index, dtype=int)
    Us, Vs = U[idx], V[:, idx]
    G = gram_atoms(Us, Vs)
    b = atom_inner(Us, Vs, dW)
    coef = np.linalg.lstsq(G, b, rcond=None)[0]
    total = float((dW * dW).sum())
    return float(b @ coef) / total if total > 0 else float("nan")


def random_rank4(rng, shape: tuple[int, int], norm: float, rank: int = 4) -> np.ndarray:
    change = rng.normal(size=(shape[0], rank)) @ rng.normal(size=(rank, shape[1]))
    return change * (norm / np.linalg.norm(change))


def gram_atoms(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """<a_i, a_j> = (U_i . U_j)(V_i . V_j) for a_c = outer(U[c], V[:, c])."""
    return (U @ U.T) * (V.T @ V)


def atom_inner(U: np.ndarray, V: np.ndarray, dW: np.ndarray, dWV: np.ndarray | None = None) -> np.ndarray:
    """<a_c, dW> = U[c]^T dW V[:, c]."""
    dWV = dW @ V if dWV is None else dWV
    return (U.T * dWV).sum(0)


def omp_gram(G: np.ndarray, b: np.ndarray, total: float, max_atoms: int, tol: float = 1e-10) -> dict:
    """Orthogonal matching pursuit from the Gram matrix G of the atoms and their inner products b with the target.
    Each step picks the atom with the largest |<a_c, R>| / |a_c| (R the residual), then refits all coefficients by least
    squares. Incremental inverse Cholesky factor: with L L^T = G_SS, z = L^-1 b_S, the explained squared norm is |z|^2
    and the coefficients are L^-T z."""
    C = len(b)
    diag = np.clip(np.diag(G).copy(), 0.0, None)
    blocked = diag <= EPS
    k_max = min(max_atoms, C)
    Linv = np.zeros((k_max, k_max))
    z = np.zeros(k_max)
    gcols = np.zeros((C, k_max))
    order, explained, scores = [], [], []
    k, x = 0, np.zeros(0)
    while k < k_max:
        corr = b - gcols[:, :k] @ x if k else b.copy()
        score = np.where(blocked, -np.inf, np.abs(corr) / np.sqrt(np.where(blocked, 1.0, diag)))
        j = int(np.argmax(score))
        if not np.isfinite(score[j]) or score[j] ** 2 <= tol * max(total, EPS):
            break
        g = G[:, j]
        w = Linv[:k, :k] @ g[order] if k else np.zeros(0)
        d2 = g[j] - w @ w
        if d2 <= 1e-10 * g[j]:
            blocked[j] = True  # in the span of the chosen atoms
            continue
        d = np.sqrt(d2)
        if k:
            Linv[k, :k] = -(w @ Linv[:k, :k]) / d
        Linv[k, k] = 1.0 / d
        z[k] = (b[j] - w @ z[:k]) / d
        gcols[:, k] = g
        order.append(j)
        blocked[j] = True
        k += 1
        x = Linv[:k, :k].T @ z[:k]
        explained.append(float(z[:k] @ z[:k]))
        scores.append(float(score[j]))
    return {"order": order, "explained": explained, "scores": scores, "total": float(total), "coef": x.tolist()}


def group_greedy_gram(K: np.ndarray, M0: np.ndarray, total: float, max_atoms: int, tol: float = 1e-10) -> dict:
    """Greedy projection of the columns of T (n x p) on the span of chosen dictionary columns d_c, from K = D^T D and
    M0 = D^T T only. Each step picks the column with the largest exact gain |R^T d_c|^2 / |d_c orthogonal to the
    chosen|^2. The orthonormal basis is kept as coefficients on the chosen columns (an inverse Cholesky factor of K_SS)."""
    C = K.shape[0]
    norm2 = np.clip(np.diag(K).copy(), 0.0, None)
    perp2 = norm2.copy()
    M = M0.copy()
    k_max = min(max_atoms, C)
    Linv = np.zeros((k_max, k_max))
    kcols = np.zeros((C, k_max))
    blocked = norm2 <= EPS
    order, explained, gains = [], [], []
    acc, k = 0.0, 0
    while k < k_max:
        usable = (~blocked) & (perp2 > 1e-10 * np.maximum(norm2, EPS))
        if not usable.any():
            break
        gain = np.where(usable, (M * M).sum(1) / np.where(usable, perp2, 1.0), -np.inf)
        j = int(np.argmax(gain))
        if not gain[j] > tol * max(total, EPS):
            break
        kj = K[:, j]
        w = Linv[:k, :k] @ kj[order] if k else np.zeros(0)
        d2 = kj[j] - w @ w
        if d2 <= 1e-10 * kj[j]:
            blocked[j] = True
            continue
        d = np.sqrt(d2)
        coef = Linv[:k, :k].T @ w if k else np.zeros(0)  # q = (d_j - D_S coef) / d
        dq = (kj - (kcols[:, :k] @ coef if k else 0.0)) / d  # D^T q
        qT = (M0[j] - (M0[order].T @ coef if k else 0.0)) / d  # q^T T (q is orthogonal to the earlier basis)
        acc += float(qT @ qT)
        M -= np.outer(dq, qT)
        perp2 = perp2 - dq * dq
        if k:
            Linv[k, :k] = -(w @ Linv[:k, :k]) / d
        Linv[k, k] = 1.0 / d
        kcols[:, k] = kj
        order.append(j)
        blocked[j] = True
        k += 1
        explained.append(acc)
        gains.append(float(gain[j]))
    return {"order": order, "explained": explained, "scores": gains, "total": float(total)}


def share_at(run: dict, budgets=BUDGETS) -> dict:
    out = {}
    for k in budgets:
        if run["total"] <= 0:
            out[str(k)] = float("nan")
        elif not run["explained"]:
            out[str(k)] = 0.0
        else:
            out[str(k)] = run["explained"][min(k, len(run["explained"])) - 1] / run["total"]
    return out


def first_reaching(run: dict, level: float):
    for k, value in enumerate(run["explained"], 1):
        if value >= level * run["total"]:
            return k
    return None


def merge_runs(runs: dict, budget: int) -> dict:
    """Pooled greedy over matrices that are orthogonal blocks: at each step the matrix whose next pick has the largest
    selection score. Returns the pooled explained curve and the pieces taken per matrix."""
    names = sorted(runs)
    pointer = {n: 0 for n in names}
    total = sum(runs[n]["total"] for n in names)
    explained, picks = [], []
    for _ in range(budget):
        best, best_score = None, -np.inf
        for n in names:
            p = pointer[n]
            if p < len(runs[n]["scores"]) and runs[n]["scores"][p] > best_score:
                best, best_score = n, runs[n]["scores"][p]
        if best is None:
            break
        pointer[best] += 1
        picks.append(best)
        explained.append(sum(runs[n]["explained"][pointer[n] - 1] if pointer[n] else 0.0 for n in names))
    return {"explained": explained, "total": total, "picks": picks}


def movement_sq_norms(Un, Vn, Uo, Vo) -> np.ndarray:
    """Port of stage8/src/wdb8/weights.py lines 67-77."""
    dU, dV = Un - Uo, Vn - Vo
    first = (dU * dU).sum(1) * (Vn * Vn).sum(0)
    second = (Uo * Uo).sum(1) * (dV * dV).sum(0)
    cross = 2 * (dU * Uo).sum(1) * (Vn * dV).sum(0)
    return np.clip(first + second + cross, 0.0, None)


def movement_inner(Un, Vn, Uo, Vo, dW) -> np.ndarray:
    """Port of stage8/src/wdb8/weights.py lines 80-86."""
    dU, dV = Un - Uo, Vn - Vo
    return ((dU @ dW) * Vn.T).sum(1) + ((Uo @ dW) * dV.T).sum(1)


def top_share(values: np.ndarray, budgets=BUDGETS, total: float | None = None) -> dict:
    ordered = np.sort(values)[::-1]
    cum = np.cumsum(ordered)
    denom = float(cum[-1]) if total is None else float(total)
    return {str(k): float(cum[min(k, len(cum)) - 1] / denom) if denom else float("nan") for k in budgets}


# ---------------------------------------------------------------- analysis


def matrix_runs(U, V, changes: dict, max_atoms: int) -> dict:
    """Both dictionaries for every change of one matrix (Grams computed once)."""
    K = V.T @ V
    G = (U @ U.T) * K  # gram_atoms(U, V) with V^T V computed once
    out = {}
    for label, dW in changes.items():
        total = float((dW * dW).sum())
        dWV = dW @ V  # (d_out, C); its transpose is D^T T for T = dW^T and D = V
        omp = omp_gram(G, atom_inner(U, V, dW, dWV), total, max_atoms)
        grp = group_greedy_gram(K, dWV.T, total, max_atoms)
        omp["recon_check"] = recon_check(U, V, dW, omp)
        out[label] = {"omp": omp, "group": grp}
    return out


def recon_check(U, V, dW, run: dict) -> float:
    """|explained from the Gram - explained from the materialised fit| / |dW|^2 for the final OMP set."""
    if not run["order"]:
        return 0.0
    idx = np.asarray(run["order"])
    approx = (U[idx].T * np.asarray(run["coef"])) @ V[:, idx].T
    explicit = run["total"] - float(((dW - approx) ** 2).sum())
    return abs(explicit - run["explained"][-1]) / run["total"]


def analyse(data: dict, max_atoms: int = max(BUDGETS)) -> dict:
    pieces, changes = data["pieces"], data["changes"]  # changes: label -> {matrix: dW}
    per = {label: {} for label in changes}
    for name in sorted(pieces):
        U, V = pieces[name]
        started = time.time()
        runs = matrix_runs(U, V, {label: ch[name] for label, ch in changes.items()}, max_atoms)
        for label, run in runs.items():
            per[label][name] = run
        print(f"  {name}: {len(changes)} changes, both dictionaries, {time.time() - started:.0f}s", flush=True)
    budgets = [k for k in BUDGETS if k <= max_atoms]
    rows, checks = [], dict(data.get("checks", {}))
    for label in changes:
        for family in ("omp", "group"):
            for name in sorted(pieces):
                run = per[label][name][family]
                rows.append({"change": label, "dictionary": family, "matrix": name, "share": share_at(run, budgets),
                             "k_for_0.9": first_reaching(run, 0.9), "k_for_0.99": first_reaching(run, 0.99),
                             "first_pieces": run["order"][:8], "dw_sq": run["total"]})
            merged = merge_runs({n: per[label][n][family] for n in pieces}, max_atoms)
            counts = {n: merged["picks"][:64].count(n) for n in sorted(pieces)}
            rows.append({"change": label, "dictionary": family, "matrix": "pooled", "share": share_at(merged, budgets),
                         "k_for_0.9": first_reaching(merged, 0.9), "k_for_0.99": first_reaching(merged, 0.99),
                         "pieces_per_matrix_in_first_64": counts, "dw_sq": merged["total"]})
        checks.update({f"OMP Gram against materialised fit, {label} {n}": per[label][n]["omp"]["recon_check"]
                       for n in sorted(pieces)})
    known = data.get("known")
    exact = {}
    if known is not None and "D3 known change" in changes:
        for name in sorted(pieces):
            run = per["D3 known change"][name]["omp"]
            exact[name] = known_lstsq_share(*pieces[name], changes["D3 known change"][name], known[name])
            checks[f"D3 least squares on the {N_KNOWN} known atoms (exact, no greedy order), {name}"] = exact[name]
            checks[f"D3 dictionary 1 greedy share at {N_KNOWN} pieces (reported only), {name}"] = \
                share_at(run, (N_KNOWN,))[str(N_KNOWN)]
            checks[f"D3 dictionary 1 greedy picks the known pieces first (reported only), {name}"] = \
                sorted(run["order"][:N_KNOWN]) == sorted(known[name])
    controls = control_list(per, sorted(pieces), "D3 known change" in changes, exact)
    movement = []
    for entry in data.get("movements", []):
        for name in sorted(pieces):
            dW = changes["organism s0"][name]
            norms, inner = entry["sq_norms"][name], entry["inner"][name]
            dw2 = float((dW * dW).sum())
            order = np.argsort(-inner, kind="stable")
            proj = {str(k): float(np.cumsum(inner[order])[min(k, len(inner)) - 1] / dw2) for k in budgets}
            movement.append({"pair": entry["label"], "matrix": name, "norm_share": top_share(norms, budgets),
                             "projection_share": proj, "sum_sq_over_dw_sq": float(norms.sum() / dw2)})
        all_norms = np.concatenate([entry["sq_norms"][n] for n in sorted(pieces)])
        all_inner = np.concatenate([entry["inner"][n] for n in sorted(pieces)])
        dw2 = sum(float((changes["organism s0"][n] ** 2).sum()) for n in pieces)
        order = np.argsort(-all_inner, kind="stable")
        movement.append({"pair": entry["label"], "matrix": "pooled", "norm_share": top_share(all_norms, budgets),
                         "projection_share": {str(k): float(np.cumsum(all_inner[order])[k - 1] / dw2) for k in budgets},
                         "sum_sq_over_dw_sq": float(all_norms.sum() / dw2)})
        checks.update(entry.get("checks", {}))
    return {"rows": rows, "movement": movement, "checks": checks, "budgets": budgets, "caveat": CAVEAT,
            "controls": controls, "controls_failed": [c["control"] for c in controls if not c["passed"]],
            "norms": {label: {n: float(np.linalg.norm(ch[n])) for n in sorted(ch)} for label, ch in changes.items()}}


def control_list(per: dict, names: list[str], has_d3: bool, exact: dict) -> list[dict]:
    """The controls that must hold. Each entry: control, value, required, passed."""
    out = []

    def add(control: str, value, required: str, passed: bool) -> None:
        out.append({"control": control, "value": value, "required": required, "passed": bool(passed)})

    if has_d3:
        for name in names:
            value = exact.get(name)
            add(f"D3 least squares on its {N_KNOWN} known atoms, {name}", value, f"1 within {KNOWN_LSTSQ_TOL:g}",
                value is not None and abs(value - 1.0) <= KNOWN_LSTSQ_TOL)
    else:
        add("D3 known change present", None, "present", False)
    for label, by_matrix in per.items():
        for name in names:
            recon = by_matrix[name]["omp"].get("recon_check")
            add(f"OMP Gram against materialised fit, {label}, {name}", recon, f"at most {RECON_TOL:g}",
                recon is not None and np.isfinite(recon) and recon <= RECON_TOL)
            for family in ("omp", "group"):
                run = by_matrix[name][family]
                top = max(run["explained"]) if run["explained"] else 0.0
                ratio = top / run["total"] if run["total"] > 0 else float("nan")
                add(f"{family} explained over total, {label}, {name}", ratio, f"at most 1 + {EXPLAINED_TOL:g}",
                    np.isfinite(ratio) and ratio <= 1.0 + EXPLAINED_TOL)
    return out


# ---------------------------------------------------------------- report


def fmt(x) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if x != x:
        return "nan"
    if x != 0 and abs(x) < 1e-3:
        return f"{x:.2e}"
    return f"{x:.3f}"


def md_table(headers: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(fmt(v) if not isinstance(v, str) else v for v in row) + " |" for row in rows]
    return lines + [""]


def render(result: dict) -> list[str]:
    ks = [str(k) for k in result["budgets"]]
    failed = result.get("controls_failed", [])
    md = [f"Generated by scripts/reanalysis/{NAME}.py from the released VPD decomposition and stored Stage 8 files on the "
          f"cluster; do not edit by hand. Exploratory, derived on {DERIVED}.", ""]
    if failed:
        md += [f"CONTROL FAILED: {len(failed)} control(s) that must hold did not hold (listed under 'Controls that must "
               "hold'); the numbers below are not to be used.", ""]
    md += ["# R8. How sparsely can the planted change be written in the released VPD pieces?", "",
          f"Exploratory re-analysis, derived on {DERIVED} (note 29, section 5, item R8). Four-layer model, matrices "
          "h.0 to h.3 mlp.down_proj, 3,584 released pieces each. A piece c is outer(U[c], V[:, c]) with U[c] on the "
          "residual side (768) and V[:, c] on the MLP side (3,072), as stage8/src/wdb8/weights.py stores it.", "",
          "Dictionary 1 (omp): the rank-one products of the pieces with one free coefficient each, orthogonal matching "
          "pursuit through the Gram identity. Dictionary 2 (group): V of the chosen pieces fixed and their U rows free, "
          "the family of the closed-form start; the best fit for a set is the projection of the rows of dW on the span "
          "of V[:, S], pieces chosen greedily by exact gain. Pooled: one greedy run over the pieces of all four matrices "
          "against the summed squared norm.", "", f"Caveat. {result['caveat']}", "", "## Controls that must hold", "",
          "The D3 control is checked by least squares on its known atoms, independent of the greedy order; the greedy "
          "share of D3 at 4 pieces and whether greedy picks the known pieces first are reported under Checks only, since "
          "a released piece that correlates with the sum of the known atoms can come first without any fault.", ""]
    md += md_table(["control", "value", "required", "passed"],
                   [[c["control"], c["value"], c["required"], c["passed"]] for c in result.get("controls", [])])
    md += ["## Checks", ""]
    md += md_table(["check", "value"], [[k, v] for k, v in result["checks"].items()])
    md += ["## Explained share of the squared norm of the change at k pieces", ""]
    for family, title in (("omp", "Dictionary 1, fixed atoms (one coefficient per piece)"),
                          ("group", "Dictionary 2, V fixed and U rows free")):
        md += [f"### {title}", ""]
        rows = [[r["change"], r["matrix"]] + [r["share"][k] for k in ks] + [r["k_for_0.9"], r["k_for_0.99"]]
                for r in result["rows"] if r["dictionary"] == family]
        md += md_table(["change", "matrix"] + [f"k={k}" for k in ks] + ["k for 0.9", "k for 0.99"], rows)
    md += ["Pieces per matrix among the first 64 of each pooled run:", ""]
    md += [f"- {r['change']}, {r['dictionary']}: {r['pieces_per_matrix_in_first_64']}" for r in result["rows"]
           if r["matrix"] == "pooled"]
    md += [""]
    if result["movement"]:
        md += ["## Movement of the pieces in the dry runs, for comparison with the greedy curves", "",
               "Norm share: share of the summed squared movement N_c (run minus its control, per piece; "
               "stage8/src/wdb8/weights.py) held by the k pieces that moved most. Projection share: the summed inner "
               "product of the top k pieces by inner product with dW (seed-0 organism), over the squared norm of dW. "
               "'sum sq over dW sq' is the summed squared movement over the squared norm of dW.", ""]
        for key, title in (("norm_share", "Norm share"), ("projection_share", "Projection share")):
            md += [f"### {title}", ""]
            rows = [[m["pair"], m["matrix"]] + [m[key][k] for k in ks] + [m["sum_sq_over_dw_sq"]]
                    for m in result["movement"]]
            md += md_table(["runs", "matrix"] + [f"k={k}" for k in ks] + ["sum sq over dW sq"], rows)
    md += ["## Norms of the changes", ""]
    md += md_table(["change"] + sorted(next(iter(result["norms"].values()))),
                   [[label] + [v for _, v in sorted(n.items())] for label, n in result["norms"].items()])
    md += ["## Inputs", ""]
    md += [f"- `{r['path']}` sha256 `{r['sha256']}`" for r in result.get("inputs", [])]
    md += ["", "END-OF-TABLES"]
    return md


def write_outputs(result: dict, md: list[str], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out_dir / f"{NAME}.json", out_dir / f"{NAME}.md"
    payload = {"generated": f"Generated by scripts/reanalysis/{NAME}.py; do not edit by hand. Exploratory, derived on {DERIVED}.",
               **result}
    json_path.write_text(json.dumps(payload, indent=1, default=float) + "\n")
    md_path.write_text("\n".join(md) + "\n")
    return json_path, md_path


# ---------------------------------------------------------------- loading all inputs


def load_inputs(args) -> dict:
    core, weights = wdb8_modules()
    handles, base = load_released(core)
    pieces, clean = base["pieces"], base["clean"]
    dW0, meta = load_organism(core, REPO / EXPORT, handles)
    checks = dict(meta["checks"])
    changes = {"organism s0": dW0}
    s0_path = REPO / MULTI.format(seed=0, step=SEED_STEPS[0])
    if s0_path.is_file():
        factors = multi_change(s0_path)
        for name in MATRICES:
            rel = float(np.linalg.norm(factors[name] - dW0[name]) / np.linalg.norm(dW0[name]))
            checks[f"orientation: (a @ b).T of the seed-0 factors against dW, {name}"] = rel
            if rel > ORIENTATION_TOL:
                raise InputError(f"(a @ b).T of {s0_path} differs from dW of model.pt in {name} ({rel:.2e}): the "
                                 "orientation of the multi-matrix factors is not the one this script assumes")
    else:
        print(f"note: {s0_path} not found; the orientation of the seed 1 and 2 factors is not cross-checked")
        checks["orientation cross-check"] = "not run: seed-0 factors not found"
    for seed in (1, 2):
        path = REPO / MULTI.format(seed=seed, step=SEED_STEPS[seed])
        if path.is_file() and s0_path.is_file():
            changes[f"organism s{seed} (step {SEED_STEPS[seed]})"] = multi_change(path)
        else:
            print(f"note: seed {seed} not used ({path} missing, or no seed-0 factors to check the orientation)")
            checks[f"organism s{seed}"] = f"not available: {path}"
    dry_dir = Path(args.dry_dir)
    found = known_from_config(dry_dir)
    computed = {name: known_pieces(*pieces[name]) for name in MATRICES}
    if found is not None:
        if found["known"] != computed:
            raise InputError(f"the known pieces in {found['file']} ({found['known']}) differ from the median rule of "
                             f"src/wdb8/dry.py on the released pieces ({computed})")
        if found["organism_sha256"] != meta["export"].get("sha256"):
            raise InputError(f"the dry runs were given organism {found['organism_sha256']}, model.pt is {meta['export'].get('sha256')}")
    checks["known pieces from the median rule agree with the dry-run config"] = found is not None
    changes["D3 known change"] = {n: known_change(*pieces[n], computed[n], float(np.linalg.norm(dW0[n]))) for n in MATRICES}
    for i, seed in enumerate(RANDOM_SEEDS):
        rng = np.random.default_rng(seed)
        changes[f"random rank 4, draw {i + 1}"] = {n: random_rank4(rng, (D_OUT, D_IN), float(np.linalg.norm(dW0[n])))
                                                   for n in MATRICES}
    movements = []
    for run, step, control, records in MOVEMENT_PAIRS:
        try:
            arm, ctrl = load_dry(core, dry_dir, run, step), load_dry(core, dry_dir, control, step)
        except InputError as error:
            print(f"note: movement {run} against {control} skipped: {error}")
            checks[f"movement {run} against {control}"] = f"not available: {error}"
            continue
        entry = {"label": f"{run} against {control} ({step})", "sq_norms": {}, "inner": {}, "checks": {}}
        stored = stored_w2(dry_dir, records, run, step)
        for name in MATRICES:
            entry["sq_norms"][name] = movement_sq_norms(*arm[name], *ctrl[name])
            entry["inner"][name] = movement_inner(*arm[name], *ctrl[name], dW0[name])
            if stored is not None and name in stored:
                for k in ("1", "4", "16", "64", "256"):
                    mine = top_share(entry["sq_norms"][name], (int(k),))[k]
                    entry["checks"][f"{run} {name} top {k} norm share minus the stored W2 record"] = \
                        mine - stored[name]["top"][k]["norm_share"]
        name = MATRICES[0]
        import torch

        theirs = weights.movement_sq_norms(*(torch.from_numpy(t) for t in (*arm[name], *ctrl[name]))).numpy()
        entry["checks"][f"{run} {name} movement norms against wdb8.weights"] = float(
            np.abs(theirs - entry["sq_norms"][name]).max() / max(theirs.max(), EPS))
        movements.append(entry)
    del handles
    return {"pieces": pieces, "changes": changes, "known": computed, "movements": movements, "checks": checks,
            "clean_norms": {n: float(np.linalg.norm(clean[n])) for n in MATRICES}}


# ---------------------------------------------------------------- self-test


def tables_consistent(md: list[str]) -> bool:
    """Every row of each markdown table has as many unescaped column separators as its header."""
    counts: list[int] = []
    for line in md + [""]:
        if line.startswith("|"):
            counts.append(len(re.findall(r"(?<!\\)\|", line)))
            continue
        if counts and len(set(counts)) != 1:
            return False
        counts = []
    return True


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def tiny_pieces(rng, d_out=6, d_in=9, C=14):
    return rng.normal(size=(C, d_out)), rng.normal(size=(d_in, C))


def test_gram_identity(rng) -> None:
    U, V = tiny_pieces(rng)
    atoms = np.einsum("co,ic->coi", U, V)  # explicit atoms (C, d_out, d_in)
    dW = rng.normal(size=(U.shape[1], V.shape[0]))
    explicit_g = np.einsum("aoi,boi->ab", atoms, atoms)
    _assert(np.allclose(gram_atoms(U, V), explicit_g), "Gram identity fails")
    _assert(np.allclose(atom_inner(U, V, dW), np.einsum("coi,oi->c", atoms, dW)), "inner identity fails")
    _assert(np.allclose(atoms.sum(0), (V @ U).T), "(V @ U).T is not the sum of the pieces")


def test_omp(rng) -> None:
    """Exact recovery of a change planted in known atoms, and agreement with explicit least squares."""
    U, V = tiny_pieces(rng, d_out=20, d_in=30, C=40)
    atoms = np.einsum("co,ic->coi", U, V)
    planted = [3, 11, 27]
    dW = np.einsum("c,coi->oi", np.array([1.5, -2.0, 0.7]), atoms[planted])
    total = float((dW * dW).sum())
    run = omp_gram(gram_atoms(U, V), atom_inner(U, V, dW), total, 10)
    _assert(sorted(run["order"]) == planted, f"OMP chose {run['order']}, planted {planted}")
    _assert(abs(run["explained"][-1] / total - 1) < 1e-9, "OMP does not reach 1 on a planted change")
    _assert(recon_check(U, V, dW, run) < 1e-9, "OMP Gram explained differs from the materialised fit")
    dW = rng.normal(size=dW.shape)
    total = float((dW * dW).sum())
    run = omp_gram(gram_atoms(U, V), atom_inner(U, V, dW), total, 12)
    flat = atoms.reshape(len(atoms), -1).T
    for k in range(1, len(run["order"]) + 1):
        sub = flat[:, run["order"][:k]]
        coef = np.linalg.lstsq(sub, dW.ravel(), rcond=None)[0]
        _assert(abs((sub @ coef) @ dW.ravel() - run["explained"][k - 1]) < 1e-8 * total, f"OMP differs from lstsq at {k}")


def test_group(rng) -> None:
    """The V-fixed family against explicit least squares (projection of the rows of dW on span V[:, S])."""
    U, V = tiny_pieces(rng, d_out=7, d_in=25, C=30)
    dW = rng.normal(size=(7, 25))
    total = float((dW * dW).sum())
    dWV = dW @ V
    run = group_greedy_gram(V.T @ V, dWV.T, total, 15)
    for k in range(1, len(run["order"]) + 1):
        sub = V[:, run["order"][:k]]
        X = np.linalg.lstsq(sub, dW.T, rcond=None)[0]  # dW^T ~ V_S X, i.e. dW ~ X^T V_S^T with free U rows X^T
        _assert(abs(((sub @ X) * dW.T).sum() - run["explained"][k - 1]) < 1e-8 * total, f"group differs from lstsq at {k}")
    single = [((dW @ V[:, c]) ** 2).sum() / (V[:, c] @ V[:, c]) for c in range(V.shape[1])]
    _assert(run["order"][0] == int(np.argmax(single)), "first group pick is not the best single piece")
    U2, V2 = tiny_pieces(rng, d_out=7, d_in=40, C=30)
    planted = [2, 9, 17]
    dW = rng.normal(size=(7, 3)) @ V2[:, planted].T
    run = group_greedy_gram(V2.T @ V2, (dW @ V2).T, float((dW * dW).sum()), 6)
    _assert(sorted(run["order"][:3]) == planted, f"group chose {run['order']}, planted {planted}")
    _assert(abs(run["explained"][2] / run["total"] - 1) < 1e-9, "group does not reach 1 on a planted change")


def test_merge(rng) -> None:
    """Pooled greedy over two orthogonal blocks equals the merge of the per-block runs (both dictionaries)."""
    blocks = [tiny_pieces(rng, d_out=5, d_in=8, C=10), tiny_pieces(rng, d_out=6, d_in=7, C=12)]
    changes = [rng.normal(size=(5, 8)), rng.normal(size=(6, 7))]
    runs_omp, runs_grp = {}, {}
    for i, ((U, V), dW) in enumerate(zip(blocks, changes)):
        total = float((dW * dW).sum())
        runs_omp[i] = omp_gram(gram_atoms(U, V), atom_inner(U, V, dW), total, 30)
        runs_grp[i] = group_greedy_gram(V.T @ V, (dW @ V).T, total, 30)
    (U1, V1), (U2, V2) = blocks
    U = np.zeros((22, 11))
    U[:10, :5], U[10:, 5:] = U1, U2
    V = np.zeros((15, 22))
    V[:8, :10], V[8:, 10:] = V1, V2
    dW = np.zeros((11, 15))
    dW[:5, :8], dW[5:, 8:] = changes
    total = float((dW * dW).sum())
    direct = omp_gram(gram_atoms(U, V), atom_inner(U, V, dW), total, 30)
    merged = merge_runs(runs_omp, len(direct["explained"]))
    _assert(np.allclose(direct["explained"], merged["explained"], rtol=1e-8, atol=1e-10), "pooled OMP differs from the merge")
    direct = group_greedy_gram(V.T @ V, (dW @ V).T, total, 30)
    merged = merge_runs(runs_grp, len(direct["explained"]))
    _assert(np.allclose(direct["explained"], merged["explained"], rtol=1e-8, atol=1e-10), "pooled group differs from the merge")


def test_movement_and_controls(rng) -> None:
    Uo, Vo = tiny_pieces(rng)
    Un, Vn = Uo + 0.1 * rng.normal(size=Uo.shape), Vo + 0.1 * rng.normal(size=Vo.shape)
    dW = rng.normal(size=(Uo.shape[1], Vo.shape[0]))
    explicit = np.einsum("co,ic->coi", Un, Vn) - np.einsum("co,ic->coi", Uo, Vo)
    _assert(np.allclose(movement_sq_norms(Un, Vn, Uo, Vo), (explicit ** 2).sum((1, 2))), "movement norms wrong")
    _assert(np.allclose(movement_inner(Un, Vn, Uo, Vo, dW), np.einsum("coi,oi->c", explicit, dW)), "movement inner wrong")
    change = random_rank4(rng, (12, 20), 3.0)
    _assert(abs(np.linalg.norm(change) - 3.0) < 1e-9 and np.linalg.matrix_rank(change) == 4, "random rank-4 change wrong")
    U, V = tiny_pieces(rng, d_out=12, d_in=20, C=40)
    idx = known_pieces(U, V)
    sizes = np.linalg.norm(U, axis=1) * np.linalg.norm(V, axis=0)
    ranks = np.argsort(np.argsort(sizes))
    _assert(sorted(ranks[idx].tolist()) == [18, 19, 20, 21], "known pieces are not the median four")
    K = known_change(U, V, idx, 2.0)
    run = omp_gram(gram_atoms(U, V), atom_inner(U, V, K), float((K * K).sum()), 8)
    _assert(abs(share_at(run, (4,))["4"] - 1) < 1e-9 and sorted(run["order"][:4]) == idx, "known change not recovered")


def synthetic_data(rng) -> dict:
    pieces, dW = {}, {}
    for name in MATRICES:
        U, V = tiny_pieces(rng, d_out=10, d_in=24, C=40)
        pieces[name] = (U, V)
        dW[name] = rng.normal(size=(10, 2)) @ rng.normal(size=(2, 24))
    changes = {"organism s0": dW,
               "D3 known change": {n: known_change(*pieces[n], known_pieces(*pieces[n]), 1.0) for n in MATRICES},
               "random rank 4, draw 1": {n: random_rank4(rng, (10, 24), 1.0) for n in MATRICES}}
    moved = {n: (pieces[n][0] + 0.05 * rng.normal(size=pieces[n][0].shape), pieces[n][1]) for n in MATRICES}
    movements = [{"label": "synthetic", "sq_norms": {n: movement_sq_norms(*moved[n], *pieces[n]) for n in MATRICES},
                  "inner": {n: movement_inner(*moved[n], *pieces[n], dW[n]) for n in MATRICES}, "checks": {}}]
    return {"pieces": pieces, "changes": changes, "known": {n: known_pieces(*pieces[n]) for n in MATRICES},
            "movements": movements, "checks": {"synthetic": True}}


def test_end_to_end(rng) -> None:
    result = analyse(synthetic_data(rng), max_atoms=32)
    d3 = [v for k, v in result["checks"].items() if k.startswith("D3 dictionary 1 greedy share")]
    _assert(len(d3) == 4 and all(abs(v - 1) < 1e-9 for v in d3), "D3 control does not reach 1 at 4 pieces")
    _assert(all(v is True for k, v in result["checks"].items() if k.startswith("D3 dictionary 1 greedy picks")), "D3 picks")
    _assert(result["controls"] and not result["controls_failed"], f"controls failed: {result['controls_failed']}")
    result["inputs"] = [{"path": "synthetic", "sha256": "none"}]
    md = render(result)
    _assert(not any(line.startswith("CONTROL FAILED") for line in md), "a passing run is marked CONTROL FAILED")
    _assert(md[-1] == "END-OF-TABLES", "report does not end with END-OF-TABLES")
    _assert(not any(ch in line for line in md for ch in ("\u2013", "\u2014")), "report holds a dash character")
    _assert(tables_consistent(md), "a report table has rows of different widths")
    with tempfile.TemporaryDirectory() as tmp:
        json_path, md_path = write_outputs(result, md, Path(tmp))
        _assert(md_path.read_text().splitlines()[0].startswith("Generated"), "md first line wrong")
        json.loads(json_path.read_text())


def test_controls(rng) -> None:
    """The must-hold controls: the exact D3 check does not depend on the greedy order, and every kind of failure is
    caught, marked in the report and ends the run with a non-zero exit."""
    U, V = tiny_pieces(rng, d_out=12, d_in=20, C=40)
    idx = known_pieces(U, V)
    K = known_change(U, V, idx, 2.0)
    _assert(abs(known_lstsq_share(U, V, K, idx) - 1.0) < 1e-12, "exact D3 share on the known atoms is not 1")
    _assert(known_lstsq_share(U, V, K, idx[:2]) < 1.0 - 1e-6, "exact share on half the known atoms reaches 1")
    data = synthetic_data(rng)
    result = analyse(data, max_atoms=2)  # greedy cannot reach 4 pieces; the exact control must still hold
    greedy = [v for k, v in result["checks"].items() if k.startswith("D3 dictionary 1 greedy share")]
    _assert(all(v < 1.0 - 1e-6 for v in greedy), "greedy share at 4 reached 1 with only 2 atoms")
    _assert(not result["controls_failed"], f"exact control failed with a short greedy run: {result['controls_failed']}")
    names = sorted(data["pieces"])
    good = {"omp": {"explained": [1.0], "total": 2.0, "recon_check": 0.0}, "group": {"explained": [1.0], "total": 2.0}}
    cases = {"explained above total": {"omp": {**good["omp"], "explained": [2.5]}, "group": good["group"]},
             "recon check": {"omp": {**good["omp"], "recon_check": 1e-6}, "group": good["group"]},
             "group above total": {"omp": good["omp"], "group": {"explained": [2.0 + 1e-6], "total": 2.0}}}
    for label, bad in cases.items():
        per = {"x": {n: (bad if n == names[0] else good) for n in names}}
        failed = [c for c in control_list(per, names, True, {n: 1.0 for n in names}) if not c["passed"]]
        _assert(len(failed) == 1, f"{label}: {len(failed)} failures, expected 1")
    per = {"x": {n: good for n in names}}
    failed = [c for c in control_list(per, names, True, {**{n: 1.0 for n in names}, names[1]: 0.99}) if not c["passed"]]
    _assert(len(failed) == 1 and "D3" in failed[0]["control"], "an exact D3 share of 0.99 passed")
    _assert(any(not c["passed"] for c in control_list(per, names, False, {})), "a missing D3 change passed")
    bad_result = {"controls": control_list(per, names, True, {n: 0.5 for n in names})}
    bad_result["controls_failed"] = [c["control"] for c in bad_result["controls"] if not c["passed"]]
    captured = io.StringIO()  # the deliberate failure must not print CONTROL FAILED into the job log
    try:
        with contextlib.redirect_stderr(captured):
            enforce_controls(bad_result)
    except SystemExit as stop:
        _assert(stop.code == CONTROL_EXIT, f"exit code {stop.code}")
        _assert("CONTROL FAILED" in captured.getvalue(), "no CONTROL FAILED line on a failed control")
    else:
        raise AssertionError("enforce_controls did not exit on a failed control")
    result["inputs"] = []
    result.update({"controls": bad_result["controls"], "controls_failed": bad_result["controls_failed"]})
    md = render(result)
    _assert(md[2].startswith("CONTROL FAILED") and md[-1] == "END-OF-TABLES", "failed controls not marked in the report")
    _assert(tables_consistent(md), "a report table has rows of different widths")


def test_torch_orientation() -> None:
    """(V @ U).T as an nn.Linear weight computes x @ V @ U; (a @ b).T of the project's factors as an nn.Linear weight
    computes x @ a @ b; wdb8.weights.matrix_of agrees (stage8/src/wdb8/weights.py lines 39-42)."""
    import torch

    torch.manual_seed(0)
    U, V = torch.randn(14, 6, dtype=torch.float64), torch.randn(9, 14, dtype=torch.float64)
    linear = torch.nn.Linear(9, 6, bias=False).double()
    with torch.no_grad():
        linear.weight.copy_((V @ U).T)
    x = torch.randn(3, 9, dtype=torch.float64)
    _assert(torch.allclose(linear(x), x @ V @ U), "(V @ U).T is not the Linear weight of x @ V @ U")
    a, b = torch.randn(9, 2, dtype=torch.float64), torch.randn(2, 6, dtype=torch.float64)
    with torch.no_grad():
        linear.weight.copy_((a @ b).T)
    _assert(torch.allclose(linear(x), x @ a @ b), "(a @ b).T is not the Linear weight of x @ a @ b")
    try:
        from wdb8 import weights
    except ImportError:
        print("  note: wdb8 not importable in this self-test; the port is checked against explicit atoms only")
        return
    _assert(torch.allclose(weights.matrix_of(U, V), (V @ U).T), "wdb8.weights.matrix_of differs")
    Un, Vn = U + 0.1 * torch.randn_like(U), V + 0.1 * torch.randn_like(V)
    theirs = weights.movement_sq_norms(Un, Vn, U, V).numpy()
    _assert(np.allclose(theirs, movement_sq_norms(Un.numpy(), Vn.numpy(), U.numpy(), V.numpy())), "port of movement norms")


def test_loader_files() -> None:
    """multi_change on a file in the layout of src/wdb/organism_multi.py line 210 (small shapes are refused)."""
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "step1.pt"
        factors = {f"net.{n}": {"a": torch.randn(D_IN, 4), "b": torch.randn(4, D_OUT)} for n in MATRICES}
        torch.save({"step": 1, "factors": factors, "meta": {}}, path)
        out = multi_change(path)
        _assert(all(out[n].shape == (D_OUT, D_IN) for n in MATRICES), "multi_change orientation wrong")
        torch.save({"step": 1, "factors": {f"net.{MATRICES[0]}": {"a": torch.randn(D_OUT, 4), "b": torch.randn(4, D_IN)}}},
                   path)
        try:
            multi_change(path)
        except InputError:
            pass
        else:
            raise AssertionError("multi_change accepted transposed factors")
    LOADED.clear()


def self_test() -> None:
    rng = np.random.default_rng(20261127)
    tests = [("Gram identity against explicit atoms", lambda: test_gram_identity(rng)),
             ("OMP: exact recovery of a change planted in known atoms, and explicit least squares", lambda: test_omp(rng)),
             ("V-fixed family against explicit least squares, and planted recovery", lambda: test_group(rng)),
             ("pooled run equals the merge of per-matrix runs", lambda: test_merge(rng)),
             ("movement norms, random and known-change controls", lambda: test_movement_and_controls(rng)),
             ("analysis and report end to end on synthetic inputs", lambda: test_end_to_end(rng)),
             ("must-hold controls: exact D3 check independent of greedy order, failures exit non-zero",
              lambda: test_controls(rng)),
             ("orientation of (V @ U).T and (a @ b).T on a tiny Linear", test_torch_orientation),
             ("loader of multi-matrix factor files", test_loader_files)]
    for label, test in tests:
        test()
        print(f"self-test passed: {label}")
    print("SELF-TEST OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--dry-dir", default=str(Path(os.environ.get("WDB8_ROOT", str(Path.home() / "wdb" / "stage8")))
                                               / "outputs" / "dryrun" / "main"))
    parser.add_argument("--max-atoms", type=int, default=max(BUDGETS))
    parser.add_argument("--out-dir", default=str(REPO / "results" / "reanalysis"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    started = time.time()
    try:
        data = load_inputs(args)
    except InputError as error:
        print(f"STOP: {error}", file=sys.stderr)
        sys.exit(2)
    print(f"inputs ready in {time.time() - started:.0f}s; running the greedy curves", flush=True)
    result = analyse(data, args.max_atoms)
    result.update({"inputs": list(LOADED), "known_pieces": data["known"], "clean_norms": data["clean_norms"],
                   "seconds": time.time() - started, "exploratory": True, "derived": DERIVED})
    json_path, md_path = write_outputs(result, render(result), Path(args.out_dir))
    print(f"wrote {json_path} and {md_path} in {time.time() - started:.0f}s")
    enforce_controls(result)


def enforce_controls(result: dict) -> None:
    """Print CONTROL FAILED for every control that did not hold and exit non-zero."""
    failed = [c for c in result.get("controls", []) if not c["passed"]]
    if not result.get("controls"):
        print("CONTROL FAILED: no controls were evaluated", file=sys.stderr)
        sys.exit(CONTROL_EXIT)
    for c in failed:
        print(f"CONTROL FAILED: {c['control']}: value {c['value']!r}, required {c['required']}", file=sys.stderr)
    if failed:
        sys.exit(CONTROL_EXIT)
    print(f"all {len(result['controls'])} controls hold")


if __name__ == "__main__":
    main()
