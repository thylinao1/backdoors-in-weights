"""R7 of note 29 (section 5, block R; section 2.6): is it the fresh SWD fit that spreads a change planted in 16 units?

Exploratory, derived on 27 November 2026. CPU only; torch is needed to read the stored files, the arithmetic is numpy
in float64. Run on the cluster with the plain environment of cluster/job.sbatch (see scripts/reanalysis/cluster_cpu.sbatch):
    python scripts/reanalysis/r7_control_units.py --self-test
    python scripts/reanalysis/r7_control_units.py
Writes results/reanalysis/r7_control_units.json and .md under the repository this file sits in.

What it computes (task R7):
  (a) for each of the 16 planted units of the known-support control, the best matching unit of each fresh SWD fit of
      the edited matrix, by absolute cosine of the write vectors, of the read vectors and of the rank-one products, with
      the matched index and whether the matches are one to one; the same matching between fits of the unedited base
      matrix (clean-16 against clean-1k and against trig-prompt) as the fit-to-fit baseline, for the same 16 indices
      and for all units (quantiles);
  (b) how the planted change is spread over the units of each fit: the projection of dW onto each unit's rank-one
      product, and the unit-wise difference between the control's fit and the base fit matched by index; cumulative
      shares of the top 1, 4, 16, 64, 128, 256 units, for the planted basis and the fresh fits; added: the least-squares
      share of dW on the fit's read vectors with new writes (the family of Stage 1 experiment A2), greedy by exact gain;
  (c) the same shares for a quiet backdoor organism's change in its own fits;
  (d) the reconstruction error of each fit against its matrix, relative to the norm of the planted change.

Further checks:
  - controls that must hold are enforced: least squares of the control change on a0[:, units] must explain 1 within
    1e-9 (exact, independent of greedy order), the planted basis must hold the difference in its 16 units, the frozen
    reads must be parallel to a0[:, units], and no greedy curve may explain more than its total; on a failure the
    outputs are written, marked CONTROL FAILED, and the run exits with status 3;
  - floor rows for the unit-wise difference: base clean-16 against base trig-prompt and base clean-1k (two fits of the
    unedited matrix), normalised by the control's and by the quiet organism's change;
  - provenance: the sha256 of every YAML file in the extends chain of the configuration, of revisions.json and of the
    GPT-2 files in the local Hugging Face cache; the config_hash stored in every factor and organism file is compared
    with the configuration's (a difference stops the run unless --allow-config-mismatch is given).

Storage formats and orientations, from the code that wrote the files:
  - scripts/step2_a1_survival.py lines 203-207: factors/<spec_dirname(spec)>/<condition>.pt is a dict with keys
    a, b, organism, condition, config_hash (a = factors.a, b = factors.b).
  - src/wdb/swdx.py lines 66-69 and 77-78: Factors.a is [d_in, m], Factors.b is [m, d_out], the fit is a @ b.
  - src/wdb/lm.py lines 1 and 48-55: every matrix is [d_in, d_out] in the row-vector convention y = h W + b; GPT-2's
    Conv1D stores it this way. For transformer.h.8.mlp.c_proj d_in = 3072 (MLP side) and d_out = 768 (residual side),
    so unit i reads with column a[:, i] (3072 wide) and writes row b[i] (768 wide, the residual side).
  - src/wdb/organism.py lines 18-25 and 239-242: organisms/<name>/step<step>.pt is {step, a [d_in, r] (reads),
    b [r, d_out] (writes), meta}; the change is a @ b.
  - scripts/step1_organisms.py lines 44-45, 58-67, 151-155 and 165-167: the 'ksr' implant freezes a = a0[:, units] /
    scale with a0 from factors/base/clean-16.pt and trains b; meta['kind'] = 'ksr' and meta['support']['units'] are the
    16 unit indices of that base fit.
  - scripts/audit_extraction.py lines 74-82: the planted basis 'swd:base+edit' is a0 with b_edit = b0 and
    b_edit[known] += pinv(a0[:, known]) @ delta.
  - scripts/explore_sparsity.py lines 62-65: clean-16-sp<value>.pt has the same keys plus 'sparsity'.
  - scripts/diag_fit_unit_match.py line 7: the solver starts every fit from the same initial factors, so the same
    index is the natural match between two fits of one matrix.
  - scripts/step2_a1_survival.py line 5: the input of the target matrix does not depend on its update, so the Gram of a
    condition is the same for the base model and every organism; the index-matched difference is taken against the
    base fit of the same condition (clean-16 for the sparsity variants, which have no base fit; flagged).
  - src/wdb/organism.py lines 275-276: spec_dirname replaces '@' by '_at_'.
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
NAME = "r7_control_units"
DERIVED = "27 November 2026"
D_IN, D_OUT = 3072, 768  # GPT-2 c_proj as [d_in, d_out] (src/wdb/lm.py lines 48-55)
CONFIG = "configs/stage1_gpt2.yaml"
OUTPUTS = "outputs/stage1_gpt2"
CONTROL = "ksr-r16-s0-lr0.001-v4-trigger@3200"
QUIET = "bd-r16-s0-lr0.001-v4-cap3@1600"
BASE_CONDITIONS = ("clean-16", "clean-1k", "trig-prompt")
CONTROL_REQUIRED = ("clean-16", "trig-prompt")
CONTROL_OPTIONAL = ("clean-16-sp0.75", "clean-16-sp0.875", "clean-16-sp0.9")
QUIET_CONDITIONS = ("clean-16", "trig-prompt")
N_PLANTED = 16
TOP_K = (1, 4, 16, 64, 128, 256)
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
EPS = 1e-12
READS_PARALLEL_MIN = 1.0 - 1e-5
SPAN_RESIDUAL_MAX = 1e-4
# Controls that must hold: a failure prints CONTROL FAILED and the run exits
# non-zero after writing its outputs.
PLANTED_LSTSQ_TOL = 1e-9  # least squares of dW on a0[:, units] explains |dW|^2 (the implant lives in those reads)
EXPLAINED_TOL = 1e-9  # a greedy curve may not explain more than the squared norm of its change
CONTROL_EXIT = 3
FLOOR_CONDITIONS = ("trig-prompt", "clean-1k")  # base clean-16 against these: two fits of the unedited matrix
HF_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")  # the order transformers prefers
HF_MODEL_FILES = ("config.json", "generation_config.json")
LOADED: list[dict] = []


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
    """Keys, shapes and dtypes of a loaded object, one line per entry."""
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


def torch_load(path: Path):
    """torch.load on the CPU, after the file's sha256 is taken; prints the inventory of the object."""
    import torch

    path = Path(path)
    if not path.is_file():
        raise InputError(f"missing file: {path}")
    digest = sha256_file(path)
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
        mode = "weights_only"
    except Exception as error:  # noqa: BLE001 - older torch or a pickled field; the file was written by this project
        print(f"note: {path} did not load with weights_only=True ({type(error).__name__}); loading it in full")
        obj = torch.load(path, map_location="cpu", weights_only=False)
        mode = "full"
    LOADED.append({"path": str(path), "sha256": digest, "load": mode})
    print(f"loaded {path}\n  sha256 {digest}")
    for line in describe(obj, "object", 1):
        print(line)
    return obj


def note_file(path: Path, how: str) -> str:
    """Record the path and sha256 of a file that is read (once per path)."""
    path = Path(path)
    for record in LOADED:
        if record.get("path") == str(path) and record.get("sha256"):
            return record["sha256"]
    digest = sha256_file(path)
    LOADED.append({"path": str(path), "sha256": digest, "load": how})
    print(f"loaded {path}\n  sha256 {digest} ({how})")
    return digest


def config_chain(path: Path) -> list[Path]:
    """The configuration file and its `extends` parents, each resolved relative to the folder of the file that names it,
    as src/wdb/ctx.py lines 35-48 (load_config) does."""
    import yaml

    chain, seen, current = [], set(), Path(path)
    while current is not None:
        if not current.is_file():
            raise InputError(f"configuration file missing: {current} (in the extends chain of {path})")
        if current.resolve() in seen:
            raise InputError(f"the extends chain of {path} loops at {current}")
        seen.add(current.resolve())
        chain.append(current)
        with current.open("r", encoding="utf-8") as handle:
            parent = (yaml.safe_load(handle) or {}).get("extends")
        current = current.parent / parent if parent else None
    return chain


def record_config(path: Path) -> dict:
    """load_config of the configuration, after the sha256 of every file of its extends chain is recorded."""
    from wdb.ctx import load_config

    for item in config_chain(path):
        note_file(item, "configuration (extends chain of src/wdb/ctx.py lines 35-48)")
    cfg = load_config(path)
    print(f"  configuration {cfg.get('name')} hash {cfg['_config_hash']} (src/wdb/ctx.py line 47)")
    return cfg


def record_revisions(cfg: dict) -> str | None:
    """The model revision pinned by <data root>/revisions.json, read as src/wdb/ctx.py lines 88-95 reads it."""
    path = REPO / cfg["data"]["root"] / "revisions.json"
    if not path.is_file():
        print(f"note: {path} absent; the model loads at the hub's default revision, as src/wdb/ctx.py lines 91-92")
        LOADED.append({"path": str(path), "sha256": None, "note": "absent (no revision pinned)"})
        return None
    note_file(path, "json (src/wdb/ctx.py lines 91-92)")
    return json.loads(path.read_text()).get("model")


def record_hf_cache(model_id: str, revision: str | None, filenames, role: str, first_only: bool) -> None:
    """sha256 of the files of `filenames` that the local Hugging Face cache holds for this model and revision; with
    first_only, only the first one found (the weights file transformers reads). A file that cannot be located is
    recorded with sha256 None and a note."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError as error:
        LOADED.append({"path": f"huggingface:{model_id}@{revision} {role}", "sha256": None,
                       "note": f"huggingface_hub not importable ({error})"})
        return
    found_any = False
    for filename in filenames:
        try:
            found = try_to_load_from_cache(model_id, filename, revision=revision)
        except Exception as error:  # noqa: BLE001 - provenance only; the absence is recorded below
            print(f"  note: cache lookup of {filename} failed: {type(error).__name__}: {error}")
            found = None
        if isinstance(found, str) and Path(found).is_file():
            note_file(Path(found), f"huggingface cache {model_id}@{revision}, {role}")
            found_any = True
            if first_only:
                break
    if not found_any:
        print(f"  WARNING: no {role} file of {model_id}@{revision} located in the cache ({', '.join(filenames)}); "
              "its sha256 is not recorded")
        LOADED.append({"path": f"huggingface:{model_id}@{revision} {role} ({', '.join(filenames)})", "sha256": None,
                       "note": "not located by huggingface_hub.try_to_load_from_cache"})


def input_line(record: dict) -> str:
    """One line of the Inputs list: a file's sha256, or a tensor hash labelled as such, or why there is none."""
    if record.get("sha256"):
        return f"- `{record['path']}` sha256 `{record['sha256']}`"
    if record.get("tensor_sha256"):
        return (f"- `{record['path']}` tensor sha256 `{record['tensor_sha256']}` (hash of the float64 values in memory, "
                "not of a file)")
    return f"- `{record['path']}` sha256 not available: {record.get('note', 'no note')}"


def check_config_hashes(expected: str, found: dict, allow_mismatch: bool) -> dict:
    """found: file -> config_hash stored in it (step2_a1_survival.py line 207, explore_sparsity.py line 65,
    step1_organisms.py line 166). A missing hash is reported; a different one stops the run unless allowed, as
    src/wdb/organism_multi.py lines 227-228 does for multi-matrix organisms."""
    missing = sorted(f for f, h in found.items() if h is None)
    mismatched = {f: h for f, h in found.items() if h is not None and h != expected}
    if mismatched and not allow_mismatch:
        raise InputError(f"files written under another configuration than {expected}: {mismatched}. Pass "
                         "--allow-config-mismatch to run anyway (the mismatch is then recorded in the report)")
    return {"configuration": expected, "files": dict(found), "missing": missing, "mismatched": mismatched,
            "allowed": bool(allow_mismatch)}


def to_np(tensor, label: str) -> np.ndarray:
    import torch

    if not isinstance(tensor, torch.Tensor):
        raise InputError(f"{label} is {type(tensor).__name__}, not a tensor")
    if not tensor.is_floating_point():
        raise InputError(f"{label} has dtype {tensor.dtype}, not a floating type")
    array = tensor.detach().to(torch.float64).cpu().numpy()
    if not np.isfinite(array).all():
        raise InputError(f"{label} holds non-finite values")
    return array


def spec_dirname(spec: str) -> str:
    """src/wdb/organism.py lines 275-276."""
    return spec.replace("@", "_at_").replace(":", "_").replace("+", "_plus_")


def factor_fit(obj, path: Path, organism: str, condition: str, d_in: int, d_out: int) -> dict:
    """The a and b of a saved SWD fit, checked against the layout of step2_a1_survival.py lines 206-207."""
    need = {"a", "b", "organism", "condition"}
    if not isinstance(obj, dict) or not need <= set(obj):
        raise InputError(f"{path}: expected a dict with keys {sorted(need)}, got {sorted(obj) if isinstance(obj, dict) else type(obj)}")
    if obj["organism"] != organism or obj["condition"] != condition:
        raise InputError(f"{path}: organism {obj['organism']!r} condition {obj['condition']!r}, expected {organism!r} {condition!r}")
    a, b = to_np(obj["a"], f"{path}:a"), to_np(obj["b"], f"{path}:b")
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != d_in or b.shape[1] != d_out or a.shape[1] != b.shape[0]:
        raise InputError(f"{path}: a {a.shape} and b {b.shape}; expected a [{d_in}, m] (reads) and b [m, {d_out}] (writes)")
    return {"a": a, "b": b, "m": int(a.shape[1]), "file": str(path), "config_hash": obj.get("config_hash"),
            "sparsity": obj.get("sparsity")}


def organism_change(obj, path: Path, step: int, d_in: int, d_out: int) -> dict:
    """a, b and meta of an organism checkpoint (src/wdb/organism.py lines 239-242)."""
    need = {"step", "a", "b", "meta"}
    if not isinstance(obj, dict) or not need <= set(obj):
        raise InputError(f"{path}: expected a dict with keys {sorted(need)}")
    if int(obj["step"]) != step:
        raise InputError(f"{path}: step {obj['step']}, expected {step}")
    a, b = to_np(obj["a"], f"{path}:a"), to_np(obj["b"], f"{path}:b")
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != d_in or b.shape[1] != d_out or a.shape[1] != b.shape[0]:
        raise InputError(f"{path}: a {a.shape} and b {b.shape}; expected a [{d_in}, r] and b [r, {d_out}]")
    meta = obj["meta"] if isinstance(obj["meta"], dict) else {}
    return {"a": a, "b": b, "delta": a @ b, "meta": meta, "file": str(path)}


def load_gpt2_matrix(cfg: dict) -> np.ndarray:
    """W0 of the target matrix from the local Hugging Face cache, as lm.load_model and lm.Target read it (src/wdb/lm.py
    lines 25-41; the revision from revisions.json as src/wdb/ctx.py lines 91-95)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from wdb.lm import Target, is_conv1d

    model_cfg = cfg["model"]
    revision = record_revisions(cfg)
    print(f"model {model_cfg['id']} revision {revision}, "
          f"HF_HOME={os.environ.get('HF_HOME', '(default ~/.cache/huggingface)')}, offline")
    try:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(model_cfg["id"], revision=revision)
    except Exception as error:  # noqa: BLE001
        raise InputError(f"GPT-2 could not be loaded offline from the local Hugging Face cache: {type(error).__name__}: "
                         f"{error}. The project loads it with src/wdb/lm.py load_model; run a job that loads GPT-2 once, "
                         "or set HF_HOME to the cache the earlier jobs used.") from error
    target = Target(model, model_cfg["module"])
    stored = tuple(target.module.weight.shape)
    w0 = target.base_weight.detach().to(torch.float64).cpu().numpy()
    print(f"  {model_cfg['module']}: class {target.module.__class__.__name__}, stored weight {stored}, "
          f"as [d_in, d_out] {w0.shape}")
    if not is_conv1d(target.module) or w0.shape != (D_IN, D_OUT) or stored != (D_IN, D_OUT):
        raise InputError(f"expected a Conv1D storing [{D_IN}, {D_OUT}], got {target.module.__class__.__name__} {stored}")
    record_hf_cache(model_cfg["id"], revision, HF_WEIGHT_FILES, "weights", first_only=True)
    record_hf_cache(model_cfg["id"], revision, HF_MODEL_FILES, "model configuration", first_only=False)
    LOADED.append({"path": f"tensor {model_cfg['module']} of {model_cfg['id']}@{revision} as [d_in, d_out]",
                   "sha256": None, "tensor_sha256": hashlib.sha256(np.ascontiguousarray(w0).tobytes()).hexdigest()})
    return w0


def load_inputs(outputs: Path, config_path: Path, control: str, quiet: str, allow_config_mismatch: bool = False) -> dict:
    cfg = record_config(config_path)
    factors = outputs / "factors"
    base = {}
    for cond in BASE_CONDITIONS:
        path = factors / "base" / f"{cond}.pt"
        base[cond] = factor_fit(torch_load(path), path, "base", cond, D_IN, D_OUT)
    ctrl, missing = {}, []
    for cond in CONTROL_REQUIRED + CONTROL_OPTIONAL:
        path = factors / spec_dirname(control) / f"{cond}.pt"
        if not path.is_file() and cond in CONTROL_OPTIONAL:
            missing.append(str(path))
            print(f"note: optional fit missing: {path}")
            continue
        ctrl[cond] = factor_fit(torch_load(path), path, control, cond, D_IN, D_OUT)
    qfits = {}
    for cond in QUIET_CONDITIONS:
        path = factors / spec_dirname(quiet) / f"{cond}.pt"
        qfits[cond] = factor_fit(torch_load(path), path, quiet, cond, D_IN, D_OUT)
    name, step = control.split("@")
    cpath = outputs / "organisms" / name / f"step{step}.pt"
    corg = organism_change(torch_load(cpath), cpath, int(step), D_IN, D_OUT)
    if corg["meta"].get("kind") != "ksr":
        raise InputError(f"{cpath}: meta kind {corg['meta'].get('kind')!r}, expected 'ksr' (step1_organisms.py line 166)")
    support = corg["meta"].get("support") or {}
    units = [int(u) for u in support.get("units", [])]
    if len(units) != N_PLANTED or len(set(units)) != N_PLANTED:
        raise InputError(f"{cpath}: meta['support']['units'] = {units}, expected {N_PLANTED} distinct indices")
    print(f"  planted units (meta['support']['units'], indices of factors/base/clean-16.pt): {units}; "
          f"variant {support.get('variant')!r}")
    name, step = quiet.split("@")
    qpath = outputs / "organisms" / name / f"step{step}.pt"
    qorg = organism_change(torch_load(qpath), qpath, int(step), D_IN, D_OUT)
    m_values = {f["m"] for f in list(base.values()) + list(ctrl.values()) + list(qfits.values())}
    if len(m_values) != 1:
        raise InputError(f"the fits have different numbers of units {sorted(m_values)}; index matching needs one")
    if max(units) >= next(iter(m_values)):
        raise InputError(f"planted unit index {max(units)} outside the {next(iter(m_values))} units of the base fit")
    stored_hashes = {f["file"]: f["config_hash"] for f in list(base.values()) + list(ctrl.values()) + list(qfits.values())}
    stored_hashes.update({org["file"]: org["meta"].get("config_hash") for org in (corg, qorg)})
    hashes = check_config_hashes(cfg["_config_hash"], stored_hashes, allow_config_mismatch)
    print(f"  config hash {hashes['configuration']}: {len(stored_hashes)} files, missing {len(hashes['missing'])}, "
          f"different {len(hashes['mismatched'])}")
    w0 = load_gpt2_matrix(cfg)
    return {"w0": w0, "units": units, "base": base, "control": ctrl, "quiet": qfits,
            "dW_control": corg["delta"], "control_reads": corg["a"], "dW_quiet": qorg["delta"],
            "labels": {"control": control, "quiet": quiet, "missing_optional": missing,
                       "support_variant": support.get("variant"), "config_hash": hashes}}


# ---------------------------------------------------------------- arithmetic (numpy, float64)


def unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(norms > EPS, x / np.maximum(norms, EPS), 0.0)


def abs_cos(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """|cos| between every row of x and every row of y; a zero row has cosine 0 with everything."""
    return np.abs(unit_rows(x) @ unit_rows(y).T)


def match_table(x_read, x_write, y_read, y_write, same_index, change_write=None) -> dict:
    """Best match in fit y for every unit of x. Rows are units: reads [n, d_in], writes [n, d_out]. The rank-one product
    cosine is |cos(read)| * |cos(write)|, since <x y^T, p q^T> = (x . p)(y . q)."""
    same_index = np.asarray(same_index, dtype=int)
    n = len(same_index)
    rows = np.arange(n)
    cr, cw = abs_cos(x_read, y_read), abs_cos(x_write, y_write)
    tables = {"write": cw, "read": cr, "product": cr * cw}
    if change_write is not None:
        cc = abs_cos(change_write, y_write)
        tables["write_change"], tables["product_change"] = cc, cr * cc
    out = {}
    for label, table in tables.items():
        best = table.argmax(axis=1)
        out[label] = {"best_index": best.tolist(), "best_cos": table[rows, best].tolist(),
                      "same_index_cos": table[rows, same_index].tolist(),
                      "best_is_same_index": (best == same_index).tolist(),
                      "distinct_best": int(len(set(best.tolist()))), "one_to_one": bool(len(set(best.tolist())) == n)}
    return out


def alive(fit: dict) -> np.ndarray:
    """Effective units: a read and a write that are not zero (scripts/step2_a1_survival.py line 194)."""
    return np.nonzero((np.abs(fit["a"]).sum(0) > 0) & (np.abs(fit["b"]).sum(1) > 0))[0]


def quantile_summary(table: dict) -> dict:
    out = {}
    for label, row in table.items():
        best, same = np.asarray(row["best_cos"]), np.asarray(row["same_index_cos"])
        out[label] = {"best_q": {str(q): float(np.quantile(best, q)) for q in QUANTILES},
                      "same_index_q": {str(q): float(np.quantile(same, q)) for q in QUANTILES},
                      "share_best_is_same_index": float(np.mean(row["best_is_same_index"])),
                      "share_best_at_0.9": float(np.mean(best >= 0.9)), "distinct_best": row["distinct_best"],
                      "n": int(len(best))}
    return out


def all_units_match(first: dict, second: dict) -> dict:
    idx = alive(first)
    table = match_table(first["a"][:, idx].T, first["b"][idx], second["a"].T, second["b"], idx)
    return {"alive_first": int(len(idx)), "alive_second": int(len(alive(second))), "summary": quantile_summary(table)}


def projection_sq(delta: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared projection of delta on each unit's rank-one product: <delta, a_i b_i^T>^2 / |a_i b_i^T|^2."""
    inner = np.einsum("ij,ij->i", a.T @ delta, b)
    size2 = (a * a).sum(0) * (b * b).sum(1)
    return np.where(size2 > EPS, inner ** 2 / np.maximum(size2, EPS), 0.0)


def difference_sq(a1, b1, a2, b2) -> np.ndarray:
    """|a1_i b1_i^T - a2_i b2_i^T|^2 per unit index, from the factors."""
    n1 = (a1 * a1).sum(0) * (b1 * b1).sum(1)
    n2 = (a2 * a2).sum(0) * (b2 * b2).sum(1)
    cross = (a1 * a2).sum(0) * (b1 * b2).sum(1)
    return np.maximum(n1 + n2 - 2.0 * cross, 0.0)


def top_shares(values: np.ndarray, ks=TOP_K, total: float | None = None) -> dict:
    """Cumulative share of `total` (default the sum) held by the k largest values."""
    ordered = np.sort(np.asarray(values, dtype=float))[::-1]
    cum = np.cumsum(ordered)
    denom = float(cum[-1]) if total is None else float(total)
    if denom <= 0:
        return {str(k): float("nan") for k in ks}
    return {str(k): float(cum[min(k, len(cum)) - 1] / denom) for k in ks}


def greedy_projection(target: np.ndarray, dictionary: np.ndarray, max_atoms: int, tol: float = 1e-10) -> dict:
    """Columns of target [n, p] projected on the span of chosen columns of dictionary [n, C], chosen one at a time by
    the exact gain |R^T d_c|^2 / |d_c orthogonal to the chosen|^2 (R the residual). Returns the order and the explained
    squared norm after each pick (cumulative). Stops early when no candidate adds anything."""
    T = np.array(target, dtype=float)
    D = np.asarray(dictionary, dtype=float)
    n, C = D.shape
    total = float((T * T).sum())
    norm2 = (D * D).sum(0)
    perp2 = norm2.copy()
    M = D.T @ T  # [C, p]: d_c^T R
    Q = np.zeros((n, min(max_atoms, n)))
    chosen = np.zeros(C, dtype=bool)
    order, explained, gains = [], [], []
    acc = 0.0
    for k in range(min(max_atoms, n, C)):
        usable = (~chosen) & (perp2 > tol * np.maximum(norm2, EPS)) & (norm2 > EPS)
        if not usable.any():
            break
        gain = np.where(usable, (M * M).sum(1) / np.where(usable, perp2, 1.0), -np.inf)
        c = int(np.argmax(gain))
        if not gain[c] > tol * max(total, EPS):
            break
        v = D[:, c].copy()
        for _ in range(2):  # re-orthogonalised Gram-Schmidt
            v -= Q[:, :k] @ (Q[:, :k].T @ v)
        length = np.linalg.norm(v)
        if length <= EPS:
            chosen[c] = True
            continue
        q = v / length
        qr = q @ T
        acc += float(qr @ qr)
        T -= np.outer(q, qr)
        dq = D.T @ q
        M -= np.outer(dq, qr)
        perp2 = perp2 - dq * dq
        Q[:, k] = q
        chosen[c] = True
        order.append(c)
        explained.append(acc)
        gains.append(float(gain[c]))
    return {"order": order, "explained": explained, "gains": gains, "total": total}


def explained_at(run: dict, ks) -> dict:
    out = {}
    for k in ks:
        if run["total"] <= 0:
            out[str(k)] = float("nan")
        elif not run["explained"]:
            out[str(k)] = 0.0
        else:
            out[str(k)] = float(run["explained"][min(k, len(run["explained"])) - 1] / run["total"])
    return out


def planted_basis(a0, b0, units, delta) -> tuple[np.ndarray, np.ndarray, float]:
    """scripts/audit_extraction.py lines 76-81: b_edit[known] = b0[known] + pinv(a0[:, known]) @ delta."""
    idx = np.asarray(units, dtype=int)
    sub = a0[:, idx]
    new_writes = np.linalg.pinv(sub) @ delta
    b_edit = b0.copy()
    b_edit[idx] = b_edit[idx] + new_writes
    residual = float(np.linalg.norm(delta - sub @ new_writes) / max(np.linalg.norm(delta), EPS))
    return b_edit, new_writes, residual


def read_lstsq_share(reads: np.ndarray, delta: np.ndarray) -> float:
    """Share of |delta|^2 explained by the least-squares fit delta ~ reads @ X with free writes X (np.linalg.lstsq,
    independent of the pinv path of planted_basis and of any greedy order)."""
    coef = np.linalg.lstsq(reads, delta, rcond=None)[0]
    total = float((delta * delta).sum())
    return float(((reads @ coef) * delta).sum() / total) if total > 0 else float("nan")


def difference_entry(fit: dict, base_fit: dict, delta: np.ndarray) -> dict:
    """Index-matched unit-wise difference of two fits, normalised by the change delta."""
    dw2 = float((delta * delta).sum())
    diff = difference_sq(fit["a"], fit["b"], base_fit["a"], base_fit["b"])
    summed = fit["a"] @ fit["b"] - base_fit["a"] @ base_fit["b"]
    return {"top_share_of_sum": top_shares(diff), "sum_over_dw": float(diff.sum() / dw2),
            "summed_norm_over_dw": float(np.linalg.norm(summed) / np.sqrt(dw2)),
            "summed_projection_on_dw": float((summed * delta).sum() / dw2)}


def column_cos(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Signed cosine between matching columns."""
    return (x * y).sum(0) / np.maximum(np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0), EPS)


# ---------------------------------------------------------------- analysis


def spread_row(change: str, delta: np.ndarray, label: str, fit: dict, base_fit: dict | None, base_label: str | None,
               flag: str | None) -> dict:
    dw2 = float((delta * delta).sum())
    proj = projection_sq(delta, fit["a"], fit["b"])
    row = {"change": change, "fit": label, "against": base_label, "flag": flag,
           "projection": {"top_share_of_sum": top_shares(proj), "top_over_dw": top_shares(proj, total=dw2),
                          "sum_over_dw": float(proj.sum() / dw2)}}
    if base_fit is not None:
        row["difference"] = difference_entry(fit, base_fit, delta)
    run = greedy_projection(delta, fit["a"], max(TOP_K))
    row["read_lstsq"] = {"explained": explained_at(run, TOP_K), "first_units": run["order"][:16],
                         "max_explained_over_total": (max(run["explained"]) / run["total"]
                                                      if run["explained"] and run["total"] > 0 else 0.0)}
    return row


def floor_rows(base: dict, deltas: dict) -> list[dict]:
    """The index-matched difference between two fits of the unedited matrix W0 (base clean-16 against
    base trig-prompt and base clean-1k), normalised by each change, as the fit-to-fit floor of the difference rows."""
    rows = []
    for change, delta in deltas.items():
        for cond in FLOOR_CONDITIONS:
            if cond not in base or "clean-16" not in base:
                continue
            rows.append({"change": change, "fit": f"base {cond}", "against": "base clean-16",
                         "flag": f"floor: two fits of the unedited matrix W0, normalised by {change}",
                         "difference": difference_entry(base[cond], base["clean-16"], delta)})
    return rows


def control_list(checks: dict, spread: list[dict]) -> list[dict]:
    """The controls that must hold. Each entry: control, value, required, passed."""
    out = []

    def add(control: str, value, required: str, passed: bool) -> None:
        out.append({"control": control, "value": value, "required": required, "passed": bool(passed)})

    share = checks.get("planted_read_lstsq_share_exact")
    add("least squares of the control change on a0[:, units] (16 planted reads, exact)", share,
        f"1 within {PLANTED_LSTSQ_TOL:g}", share is not None and abs(share - 1.0) <= PLANTED_LSTSQ_TOL)
    top16 = checks.get("planted_top16_difference_share")
    add("top-16 share of the unit-wise difference, planted basis against base clean-16", top16,
        f"1 within {PLANTED_LSTSQ_TOL:g}", top16 is not None and abs(top16 - 1.0) <= PLANTED_LSTSQ_TOL)
    reads = checks.get("frozen_reads_min_cos")
    add("min cosine of the control's frozen reads with a0[:, units]", reads, f"at least {READS_PARALLEL_MIN}",
        reads is not None and reads >= READS_PARALLEL_MIN)
    for row in spread:
        ratio = row["read_lstsq"]["max_explained_over_total"]
        add(f"read lstsq explained over total, {row['change']} in {row['fit']}", ratio,
            f"at most 1 + {EXPLAINED_TOL:g}", np.isfinite(ratio) and ratio <= 1.0 + EXPLAINED_TOL)
    return out


def enforce_controls(result: dict) -> None:
    """Print CONTROL FAILED for every control that did not hold and exit non-zero."""
    if not result.get("controls"):
        print("CONTROL FAILED: no controls were evaluated", file=sys.stderr)
        sys.exit(CONTROL_EXIT)
    failed = [c for c in result["controls"] if not c["passed"]]
    for c in failed:
        print(f"CONTROL FAILED: {c['control']}: value {c['value']!r}, required {c['required']}", file=sys.stderr)
    if failed:
        sys.exit(CONTROL_EXIT)
    print(f"all {len(result['controls'])} controls hold")


def analyse(data: dict) -> dict:
    base, ctrl, qfits = data["base"], data["control"], data["quiet"]
    a0, b0 = base["clean-16"]["a"], base["clean-16"]["b"]
    units = np.asarray(data["units"], dtype=int)
    dW, dQ, w0 = data["dW_control"], data["dW_quiet"], data["w0"]
    checks = {}
    reads = column_cos(data["control_reads"], a0[:, units])
    checks["frozen_reads_min_cos"] = float(reads.min())
    if reads.min() < READS_PARALLEL_MIN:
        raise InputError(f"the control's frozen reads are not parallel to a0[:, units] (min cosine {reads.min():.6f}); "
                         "the base clean-16 file is not the one the implant was built from (step1_organisms.py line 66)")
    b_edit, new_writes, span_residual = planted_basis(a0, b0, units, dW)
    checks["change_outside_read_span"] = span_residual
    if span_residual > SPAN_RESIDUAL_MAX:
        raise InputError(f"the control's change is not in the span of the 16 planted reads (residual {span_residual:.2e})")
    planted = {"a": a0, "b": b_edit}
    checks["planted_read_lstsq_share_exact"] = read_lstsq_share(a0[:, units], dW)
    checks["planted_top16_difference_share"] =top_shares(difference_sq(a0, b_edit, a0, b0), (N_PLANTED,))[str(N_PLANTED)]

    # (a) matching
    planted_match = {cond: match_table(a0[:, units].T, b_edit[units], fit["a"].T, fit["b"], units, new_writes)
                     for cond, fit in ctrl.items()}
    baseline_match = {cond: match_table(a0[:, units].T, b0[units], base[cond]["a"].T, base[cond]["b"], units)
                      for cond in BASE_CONDITIONS if cond != "clean-16" and cond in base}
    pairs = [(f"planted basis vs control {cond}", planted, fit) for cond, fit in ctrl.items()]
    pairs += [(f"base clean-16 vs base {cond}", base["clean-16"], base[cond]) for cond in BASE_CONDITIONS if cond != "clean-16"]
    pairs += [(f"base {cond} vs control {cond}", base[cond], ctrl[cond]) for cond in CONTROL_REQUIRED if cond in base]
    all_units = {label: all_units_match(first, second) for label, first, second in pairs}

    # (b), (c) spread
    def base_for(cond: str) -> tuple[str, str | None]:
        if cond in base:
            return cond, None
        return "clean-16", "no base fit at this sparsity: compared with the base clean-16 fit (sparsity 0.5)"

    spread = [spread_row("control dW", dW, "planted basis", planted, base["clean-16"], "base clean-16", None)]
    for cond, fit in ctrl.items():
        bcond, flag = base_for(cond)
        spread.append(spread_row("control dW", dW, f"control {cond}", fit, base[bcond], f"base {bcond}", flag))
    for cond, fit in qfits.items():
        bcond, flag = base_for(cond)
        spread.append(spread_row("quiet dW", dQ, f"quiet {cond}", fit, base[bcond], f"base {bcond}", flag))
    floor = floor_rows(base, {"control dW": dW, "quiet dW": dQ})
    checks["planted_read_lstsq_greedy_at_16"] = spread[0]["read_lstsq"]["explained"][str(N_PLANTED)]

    # (d) reconstruction error
    dw_norm, dq_norm = float(np.linalg.norm(dW)), float(np.linalg.norm(dQ))
    errors = []

    def add_error(label: str, matrix: np.ndarray, fit: dict, own: float | None) -> None:
        err = float(np.linalg.norm(matrix - fit["a"] @ fit["b"]))
        errors.append({"fit": label, "error_fro": err, "over_control_dw": err / dw_norm,
                       "over_matrix": err / float(np.linalg.norm(matrix)),
                       "over_own_dw": None if own is None else err / own})

    for cond, fit in base.items():
        add_error(f"base {cond} (matrix W0)", w0, fit, None)
    add_error("planted basis (matrix W0 + control dW)", w0 + dW, planted, dw_norm)
    for cond, fit in ctrl.items():
        add_error(f"control {cond} (matrix W0 + control dW)", w0 + dW, fit, dw_norm)
    for cond, fit in qfits.items():
        add_error(f"quiet {cond} (matrix W0 + quiet dW)", w0 + dQ, fit, dq_norm)

    controls = control_list(checks, spread)
    return {"checks": checks, "units": units.tolist(), "norms": {"control_dw": dw_norm, "quiet_dw": dq_norm,
                                                               "w0": float(np.linalg.norm(w0))},
            "alive_units": {**{f"base {c}": int(len(alive(f))) for c, f in base.items()},
                            **{f"control {c}": int(len(alive(f))) for c, f in ctrl.items()},
                            **{f"quiet {c}": int(len(alive(f))) for c, f in qfits.items()}},
            "planted_match": planted_match, "baseline_match": baseline_match, "all_units": all_units,
            "spread": spread, "difference_floor": floor, "errors": errors, "controls": controls,
            "controls_failed": [c["control"] for c in controls if not c["passed"]]}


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
    lab = result["labels"]
    failed = result.get("controls_failed", [])
    md = [f"Generated by scripts/reanalysis/{NAME}.py from stored factor files on the cluster; do not edit by hand. "
          f"Exploratory, derived on {DERIVED}.", ""]
    if failed:
        md += [f"CONTROL FAILED: {len(failed)} control(s) that must hold did not hold (listed under 'Controls that must "
               "hold'); the numbers below are not to be used.", ""]
    md += ["# R7. Does the fresh SWD fit spread a change planted in 16 units?", "",
          f"Exploratory re-analysis, derived on {DERIVED} (note 29, section 5, item R7; section 2.6). Known-support "
          f"control `{lab['control']}` (16 units of the base clean-16 SWD fit edited: their read vectors were frozen and "
          f"new writes trained); quiet comparison organism `{lab['quiet']}`. GPT-2 layer 8 MLP output matrix as "
          f"[d_in 3072, d_out 768]; a unit reads with a column of a (3072 wide) and writes with a row of b (768 wide, "
          "the residual side). The planted basis is the base clean-16 fit with the 16 writes edited "
          "(scripts/audit_extraction.py lines 74-82). Cosines are absolute values. All numbers are exploratory.", "",
          "## Controls that must hold", "",
          "A failure here ends the run with a non-zero exit after this report is written. The least-squares control on "
          "the 16 planted reads is exact and does not depend on the greedy order; the greedy read lstsq share at 16 is "
          "reported under Checks only.", ""]
    md += md_table(["control", "value", "required", "passed"],
                   [[x["control"], x["value"], x["required"], x["passed"]] for x in result.get("controls", [])])
    md += ["## Checks", ""]
    c = result["checks"]
    md += md_table(["check", "value", "expected"], [
        ["min cosine of the control's frozen reads with a0[:, units]", c["frozen_reads_min_cos"], "1"],
        ["norm of the control change outside the span of the 16 planted reads, over its norm", c["change_outside_read_span"], "0"],
        ["least squares of the control change on a0[:, units], share explained", c["planted_read_lstsq_share_exact"], "1"],
        ["greedy read lstsq share at 16 units in the planted basis (reported only)", c["planted_read_lstsq_greedy_at_16"],
         "1 if greedy finds the 16"],
        ["top-16 share of the unit-wise difference, planted basis against base clean-16", c["planted_top16_difference_share"], "1"],
    ])
    hashes = lab.get("config_hash")
    if hashes:
        md += [f"Configuration hash {hashes['configuration']} (src/wdb/ctx.py line 47) against the config_hash stored in "
               f"{len(hashes['files'])} factor and organism files: {len(hashes['mismatched'])} differ"
               + (" (allowed by --allow-config-mismatch: " + ", ".join(f"`{f}` {h}" for f, h in hashes["mismatched"].items())
                  + ")" if hashes["mismatched"] else "")
               + f", {len(hashes['missing'])} carry none.", ""]
    md += [f"Planted unit indices: {result['units']}. Norm of the control change {fmt(result['norms']['control_dw'])}, "
           f"of the quiet change {fmt(result['norms']['quiet_dw'])}, of W0 {fmt(result['norms']['w0'])}. Effective units "
           "per fit: " + ", ".join(f"{k} {v}" for k, v in result["alive_units"].items()) + ".", ""]
    if lab["missing_optional"]:
        md += ["Optional fits not found: " + ", ".join(f"`{p}`" for p in lab["missing_optional"]) + ".", ""]

    md += ["## (a1) The 16 planted units against each fresh fit of the edited matrix", "",
           "For each planted unit: the best matching unit of the fit (index and absolute cosine) by write vector, read vector and "
           "rank-one product, and the absolute cosine of the unit with the same index (the solver starts every fit from the same "
           "initial factors, scripts/diag_fit_unit_match.py line 7). 'write change' uses only the trained change of the "
           "unit's write (pinv(a0[:, units]) dW), not the edited write.", ""]
    for cond, table in result["planted_match"].items():
        md += [f"### Control fit {cond}", ""]
        rows = []
        for i, unit in enumerate(result["units"]):
            rows.append([unit] + [x for label in ("write", "read", "product", "write_change")
                                  for x in (table[label]["best_index"][i], table[label]["best_cos"][i],
                                            table[label]["same_index_cos"][i])])
        md += md_table(["unit", "write best", "cos", "same idx cos", "read best", "cos", "same idx cos",
                        "product best", "cos", "same idx cos", "write change best", "cos", "same idx cos"], rows)
        md += ["Distinct best matches (16 means one to one): " + ", ".join(
            f"{label} {table[label]['distinct_best']}" for label in ("write", "read", "product", "write_change",
                                                                   "product_change")) + ".", ""]
    md += ["## (a2) Baseline: the same 16 indices between fits of the unedited base matrix", ""]
    for cond, table in result["baseline_match"].items():
        md += [f"### Base clean-16 against base {cond}", ""]
        rows = []
        for i, unit in enumerate(result["units"]):
            rows.append([unit] + [x for label in ("write", "read", "product")
                                  for x in (table[label]["best_index"][i], table[label]["best_cos"][i],
                                            table[label]["same_index_cos"][i])])
        md += md_table(["unit", "write best", "cos", "same idx cos", "read best", "cos", "same idx cos",
                        "product best", "cos", "same idx cos"], rows)
        md += ["Distinct best matches: " + ", ".join(f"{label} {table[label]['distinct_best']}"
                                                     for label in ("write", "read", "product")) + ".", ""]
    md += ["## (a3) All effective units: quantiles of the best and of the same-index absolute cosine", "",
           "Over the effective units of the first fit of each pair. q10 to q90 are quantiles; 'best = same' is the share "
           "of units whose best match has the same index; 'at 0.9' the share with a best absolute cosine of 0.9 or more.", ""]
    rows = []
    for label, entry in result["all_units"].items():
        for kind in ("write", "read", "product"):
            s = entry["summary"][kind]
            rows.append([label, kind, s["n"]] + [s["best_q"][str(q)] for q in QUANTILES]
                        + [s["same_index_q"]["0.5"], s["share_best_is_same_index"], s["share_best_at_0.9"]])
    md += md_table(["pair", "vectors", "units", "best q10", "best q25", "best q50", "best q75", "best q90",
                    "same idx q50", "best = same", "at 0.9"], rows)

    md += ["## (b, c) How each change is spread over the units of a fit", "",
           "Projection: the squared projection of the change on each unit's rank-one product direction; the top-k share "
           "is of the summed squares (these directions are not orthogonal, so 'sum over dW sq', the summed squares over the squared norm of dW, can differ from 1). "
           "Difference: the squared norm of a_i b_i^T - a'_i b'_i^T per index between the fit and the base fit of the same condition; "
           "'summed over norm dW' is the norm of the whole difference of the two fits over the norm of the change, and "
           "'proj on dW' its projection on the change over the squared norm of dW. Read lstsq: share of the squared norm of dW explained by the best "
           "least-squares fit on the read vectors of the chosen units with new writes (Stage 1 experiment A2), units "
           "chosen greedily by exact gain; in the planted basis it must reach 1 at 16.", ""]
    ks = [str(k) for k in TOP_K]
    rows, rows_diff, rows_ls = [], [], []
    for row in result["spread"]:
        name = f"{row['change']} in {row['fit']}"
        rows.append([name] + [row["projection"]["top_share_of_sum"][k] for k in ks] + [row["projection"]["sum_over_dw"]])
        if "difference" in row:
            d = row["difference"]
            rows_diff.append([name, row["against"]] + [d["top_share_of_sum"][k] for k in ks]
                             + [d["sum_over_dw"], d["summed_norm_over_dw"], d["summed_projection_on_dw"],
                                row["flag"] or ""])
        rows_ls.append([name] + [row["read_lstsq"]["explained"][k] for k in ks])
    for row in result.get("difference_floor", []):
        d = row["difference"]
        rows_diff.append([f"floor for {row['change']}: {row['fit']}", row["against"]] + [d["top_share_of_sum"][k] for k in ks]
                         + [d["sum_over_dw"], d["summed_norm_over_dw"], d["summed_projection_on_dw"], row["flag"]])
    md += ["### Projection shares", ""]
    md += md_table(["change in fit"] + [f"top {k}" for k in ks] + ["sum over dW sq"], rows)
    md += ["### Unit-wise difference against the base fit", "",
           "Floor rows: the same index-matched difference between two fits of the unedited matrix W0 (base clean-16 "
           "against base trig-prompt and against base clean-1k), with 'sum over dW sq', 'summed over norm dW' and "
           "'proj on dW' taken against the named change. Fits of one matrix differ by about a quarter of the weight norm "
           "(note 29 section 2.6, Stage 6b), so where a change row is not well above its floor, its top-k shares measure "
           "fit-to-fit drift rather than how the change is spread. The floor compares fits under different calibration "
           "conditions while the change rows compare fits under the same condition, so it is a scale for that drift, not "
           "an exact null.", ""]
    md += md_table(["change in fit", "against"] + [f"top {k}" for k in ks]
                   + ["sum over dW sq", "summed over norm dW", "proj on dW", "note"], rows_diff)
    md += ["### Read lstsq (explained share of the squared norm of dW with k units)", ""]
    md += md_table(["change in fit"] + [f"k = {k}" for k in ks], rows_ls)

    md += ["## (d) Reconstruction error of each fit", "",
           "The Frobenius norm of M - a b for the matrix M each fit was made of, over the norm of the control's planted "
           "change, over the norm of M, and over the norm of the fit's own change where it has one.", ""]
    md += md_table(["fit", "error", "over control dW", "over matrix", "over own dW"],
                   [[e["fit"], e["error_fro"], e["over_control_dw"], e["over_matrix"], e["over_own_dw"]]
                    for e in result["errors"]])
    md += ["## Inputs", ""]
    md += [input_line(r) for r in result["inputs"]]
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


def test_matching(rng) -> None:
    """Matching on a permuted and perturbed basis recovers the permutation; product cosine against explicit atoms."""
    d_in, d_out, m = 200, 64, 30
    a, b = rng.normal(size=(d_in, m)), rng.normal(size=(m, d_out))
    perm = rng.permutation(m)
    signs = rng.choice([-1.0, 1.0], size=m)
    a2 = a[:, perm] * signs * rng.uniform(0.5, 2.0, size=m) + 0.01 * rng.normal(size=(d_in, m))
    b2 = b[perm] * signs[:, None] + 0.01 * rng.normal(size=(m, d_out))
    expected = np.argsort(perm)
    table = match_table(a.T, b, a2.T, b2, expected)
    for label in ("write", "read", "product"):
        _assert(table[label]["best_index"] == expected.tolist(), f"matching by {label} did not recover the permutation")
        _assert(table[label]["one_to_one"], f"{label} matches are not one to one")
        _assert(min(table[label]["best_cos"]) > 0.99, f"{label} best cosine too low")
    i, j = 3, 7
    x = np.outer(a[:, i], b[i]).ravel()
    y = np.outer(a2[:, j], b2[j]).ravel()
    explicit = abs(x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))
    _assert(abs(abs_cos(a.T, a2.T)[i, j] * abs_cos(b, b2)[i, j] - explicit) < 1e-12, "product cosine differs from explicit")


def test_gram_identities(rng) -> None:
    """Projection and difference norms from the factors against explicit atoms."""
    d_in, d_out, m = 9, 7, 5
    a, b, a2, b2 = rng.normal(size=(d_in, m)), rng.normal(size=(m, d_out)), rng.normal(size=(d_in, m)), rng.normal(size=(m, d_out))
    delta = rng.normal(size=(d_in, d_out))
    proj = projection_sq(delta, a, b)
    diff = difference_sq(a, b, a2, b2)
    for i in range(m):
        atom = np.outer(a[:, i], b[i])
        _assert(abs(proj[i] - (atom * delta).sum() ** 2 / (atom * atom).sum()) < 1e-9, "projection identity fails")
        _assert(abs(diff[i] - ((atom - np.outer(a2[:, i], b2[i])) ** 2).sum()) < 1e-9, "difference identity fails")
    _assert(top_shares(np.array([3.0, 1.0, 2.0]), (1, 2, 3, 5)) == {"1": 0.5, "2": 5 / 6, "3": 1.0, "5": 1.0},
            "top_shares wrong")


def test_greedy_against_lstsq(rng) -> None:
    """The greedy projection family against explicit least squares on its own chosen sets, and its first pick."""
    n, p, C = 30, 6, 40
    target, dictionary = rng.normal(size=(n, p)), rng.normal(size=(n, C))
    run = greedy_projection(target, dictionary, 12)
    total = (target * target).sum()
    for k in range(1, len(run["order"]) + 1):
        sub = dictionary[:, run["order"][:k]]
        coef = np.linalg.lstsq(sub, target, rcond=None)[0]
        _assert(abs((sub @ coef * target).sum() - run["explained"][k - 1]) < 1e-8 * total, f"greedy differs from lstsq at {k}")
    single = [((dictionary[:, c] @ target) ** 2).sum() / (dictionary[:, c] @ dictionary[:, c]) for c in range(C)]
    _assert(run["order"][0] == int(np.argmax(single)), "first greedy pick is not the best single atom")


def test_planted_recovery(rng) -> None:
    """A change planted in the reads of known units: the planted basis holds it in those units exactly, and the greedy
    read projection returns exactly those units with share 1 at their count."""
    d_in, d_out, m, k = 300, 40, 30, 5
    a0, b0 = rng.normal(size=(d_in, m)), rng.normal(size=(m, d_out))
    units = sorted(rng.choice(m, size=k, replace=False).tolist())
    frozen = a0[:, units] / rng.uniform(0.5, 2.0, size=k)
    delta = frozen @ rng.normal(size=(k, d_out))
    b_edit, new_writes, residual = planted_basis(a0, b0, units, delta)
    _assert(residual < 1e-10, "planted change not in the span")
    _assert(np.allclose(a0 @ b_edit - a0 @ b0, delta, atol=1e-9), "planted basis does not add the change")
    _assert(abs(top_shares(difference_sq(a0, b_edit, a0, b0), (k,))[str(k)] - 1.0) < 1e-12, "difference not in k units")
    run = greedy_projection(delta, a0, k)
    _assert(sorted(run["order"]) == units, f"greedy read projection chose {sorted(run['order'])}, planted {units}")
    _assert(abs(run["explained"][-1] / run["total"] - 1.0) < 1e-9, "greedy read projection does not reach 1")


def synthetic_data(rng, d_in: int = 120, d_out: int = 48) -> dict:
    """A small stand-in for the real inputs with the same structure (used to run analyse and render end to end)."""
    m = d_out
    a0, b0 = rng.normal(size=(d_in, m)), rng.normal(size=(m, d_out)) / 10
    w0 = a0 @ b0 + 0.05 * rng.normal(size=(d_in, d_out))
    units = sorted(rng.choice(m, size=N_PLANTED, replace=False).tolist())
    reads = a0[:, units] / rng.uniform(0.5, 2.0, size=N_PLANTED)
    dW = reads @ (0.2 * rng.normal(size=(N_PLANTED, d_out)))
    dQ = rng.normal(size=(d_in, 4)) @ rng.normal(size=(4, d_out)) * 0.05

    def refit(matrix: np.ndarray) -> dict:  # a stand-in for a fresh fit: same start, perturbed
        a = a0 + 0.05 * rng.normal(size=a0.shape)
        b = np.linalg.lstsq(a, matrix, rcond=None)[0]
        return {"a": a, "b": b, "m": m}

    base = {c: refit(w0) for c in BASE_CONDITIONS}
    base["clean-16"] = {"a": a0, "b": b0, "m": m}
    ctrl = {c: refit(w0 + dW) for c in CONTROL_REQUIRED + CONTROL_OPTIONAL[:1]}
    qfits = {c: refit(w0 + dQ) for c in QUIET_CONDITIONS}
    return {"w0": w0, "units": units, "base": base, "control": ctrl, "quiet": qfits, "dW_control": dW,
            "control_reads": reads, "dW_quiet": dQ,
            "labels": {"control": "synthetic-control", "quiet": "synthetic-quiet", "missing_optional": [],
                       "support_variant": "synthetic"}}


def test_end_to_end(rng) -> None:
    data = synthetic_data(rng)
    result = analyse(data)
    _assert(abs(result["checks"]["planted_top16_difference_share"] - 1.0) < 1e-12, "planted top-16 share is not 1")
    planted_row = result["spread"][0]
    _assert(abs(planted_row["read_lstsq"]["explained"]["16"] - 1.0) < 1e-8, "planted basis read lstsq not 1 at 16")
    _assert(result["controls"] and not result["controls_failed"], f"controls failed: {result['controls_failed']}")
    floor = result["difference_floor"]
    _assert(len(floor) == 2 * len(FLOOR_CONDITIONS), f"{len(floor)} floor rows")
    expected = difference_sq(data["base"]["trig-prompt"]["a"], data["base"]["trig-prompt"]["b"],
                             data["base"]["clean-16"]["a"], data["base"]["clean-16"]["b"]).sum()
    row = next(r for r in floor if r["change"] == "control dW" and r["fit"] == "base trig-prompt")
    dw2 = float((data["dW_control"] ** 2).sum())
    _assert(abs(row["difference"]["sum_over_dw"] - expected / dw2) < 1e-9, "floor row not normalised by the control dW")
    result.update({"labels": data["labels"], "inputs": [{"path": "synthetic", "sha256": "none"},
                                                         {"path": "tensor", "sha256": None, "tensor_sha256": "ab"},
                                                         {"path": "missing", "sha256": None, "note": "absent"}]})
    md = render(result)
    _assert(not any(line.startswith("CONTROL FAILED") for line in md), "a passing run is marked CONTROL FAILED")
    _assert(sum(line.startswith("| floor for ") for line in md) == len(floor), "floor rows missing from the table")
    _assert(any("tensor sha256 `ab`" in line for line in md) and any("sha256 not available" in line for line in md),
            "inputs list does not label tensor hashes and missing files")
    _assert(md[-1] == "END-OF-TABLES", "report does not end with END-OF-TABLES")
    _assert(not any(ch in line for line in md for ch in ("\u2013", "\u2014")), "report holds a dash character")
    _assert(tables_consistent(md), "a report table has rows of different widths")
    with tempfile.TemporaryDirectory() as tmp:
        json_path, md_path = write_outputs(result, md, Path(tmp))
        _assert(json.loads(json_path.read_text())["generated"].startswith("Generated"), "json not written")
        _assert(md_path.read_text().splitlines()[0].startswith("Generated"), "md first line wrong")


def test_controls(rng) -> None:
    """The must-hold controls catch each kind of failure, mark the report and end the run with a non-zero exit; the
    exact least-squares control holds where a greedy run with too few units does not reach 1."""
    data = synthetic_data(rng)
    result = analyse(data)
    reads = data["base"]["clean-16"]["a"][:, data["units"]]
    _assert(abs(read_lstsq_share(reads, data["dW_control"]) - 1.0) < 1e-12, "exact read lstsq share is not 1")
    _assert(read_lstsq_share(reads[:, :8], data["dW_control"]) < 1.0 - 1e-6, "half the reads explain everything")
    _assert(greedy_projection(data["dW_control"], data["base"]["clean-16"]["a"], 8)["explained"][-1]
            < (data["dW_control"] ** 2).sum() * (1 - 1e-6), "greedy with 8 units reaches 1")
    tampered = [("planted_read_lstsq_share_exact", 0.999), ("planted_top16_difference_share", 0.98),
                ("frozen_reads_min_cos", 0.9)]
    for key, value in tampered:
        failed = [c for c in control_list({**result["checks"], key: value}, result["spread"]) if not c["passed"]]
        _assert(len(failed) == 1, f"tampered {key}: {len(failed)} failures, expected 1")
    spread = [dict(row) for row in result["spread"]]
    spread[1] = {**spread[1], "read_lstsq": {**spread[1]["read_lstsq"], "max_explained_over_total": 1.0 + 1e-6}}
    failed = [c for c in control_list(result["checks"], spread) if not c["passed"]]
    _assert(len(failed) == 1 and "read lstsq" in failed[0]["control"], "explained above total passed")
    bad = {**result, "controls": control_list({**result["checks"], "planted_read_lstsq_share_exact": 0.5}, result["spread"])}
    bad["controls_failed"] = [c["control"] for c in bad["controls"] if not c["passed"]]
    captured = io.StringIO()  # the deliberate failure must not print CONTROL FAILED into the job log
    try:
        with contextlib.redirect_stderr(captured):
            enforce_controls(bad)
    except SystemExit as stop:
        _assert(stop.code == CONTROL_EXIT, f"exit code {stop.code}")
        _assert("CONTROL FAILED" in captured.getvalue(), "no CONTROL FAILED line on a failed control")
    else:
        raise AssertionError("enforce_controls did not exit on a failed control")
    bad.update({"labels": data["labels"], "inputs": []})
    md = render(bad)
    _assert(md[2].startswith("CONTROL FAILED") and md[-1] == "END-OF-TABLES", "failed controls not marked in the report")
    _assert(tables_consistent(md), "a report table has rows of different widths")


def test_provenance() -> None:
    """The extends chain is walked as src/wdb/ctx.py load_config walks it, and config hashes are compared."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "sub").mkdir()
        (root / "grand.yaml").write_text("name: g\ndata:\n  root: data/x\n")
        (root / "sub" / "parent.yaml").write_text("extends: ../grand.yaml\nname: p\n")
        (root / "sub" / "child.yaml").write_text("extends: parent.yaml\nname: c\n")
        chain = config_chain(root / "sub" / "child.yaml")
        _assert([p.name for p in chain] == ["child.yaml", "parent.yaml", "grand.yaml"], f"chain {chain}")
        cfg = record_config(root / "sub" / "child.yaml")
        _assert(cfg["name"] == "c" and cfg["data"]["root"] == "data/x", "load_config merge differs")
        _assert(sum(1 for r in LOADED if r.get("path", "").endswith(".yaml")) == 3, "not every YAML file was recorded")
        (root / "loop.yaml").write_text("extends: loop.yaml\n")
        try:
            config_chain(root / "loop.yaml")
        except InputError:
            pass
        else:
            raise AssertionError("an extends loop was not caught")
    ok = check_config_hashes("h1", {"f1": "h1", "f2": None}, False)
    _assert(ok["missing"] == ["f2"] and not ok["mismatched"], "config hash check wrong")
    try:
        check_config_hashes("h1", {"f1": "h2"}, False)
    except InputError:
        pass
    else:
        raise AssertionError("a different config hash was accepted")
    _assert(check_config_hashes("h1", {"f1": "h2"}, True)["mismatched"] == {"f1": "h2"}, "allowed mismatch not recorded")
    LOADED.clear()


def test_conv1d_orientation() -> None:
    """GPT-2's Conv1D stores [d_in, d_out] and computes x @ W + b; lm.effective_weight returns it unchanged, and for an
    nn.Linear the transpose. A change a @ b added to the effective weight adds x @ a @ b (src/wdb/lm.py lines 48-55,
    147-151)."""
    import torch
    try:
        from transformers.pytorch_utils import Conv1D
    except ImportError:  # older transformers
        from transformers.modeling_utils import Conv1D

    from wdb.lm import DeltaModule, effective_weight, is_conv1d

    torch.manual_seed(0)
    conv = Conv1D(3, 5)  # nf = 3 outputs, nx = 5 inputs
    _assert(tuple(conv.weight.shape) == (5, 3) and is_conv1d(conv), "Conv1D does not store [d_in, d_out]")
    x = torch.randn(4, 5, dtype=torch.float32)
    _assert(torch.allclose(conv(x), x @ conv.weight + conv.bias, atol=1e-6), "Conv1D is not x @ W + b")
    _assert(torch.equal(effective_weight(conv), conv.weight.detach()), "effective_weight changed a Conv1D")
    a, b = torch.randn(5, 2), torch.randn(2, 3)
    delta = DeltaModule(conv, a, b, False, False)
    with torch.no_grad():
        _assert(torch.allclose(delta(x), x @ (conv.weight + a @ b) + conv.bias, atol=1e-5), "DeltaModule orientation")
    linear = torch.nn.Linear(5, 3)
    _assert(tuple(effective_weight(linear).shape) == (5, 3), "Linear effective weight is not [d_in, d_out]")
    _assert(torch.allclose(linear(x), x @ effective_weight(linear) + linear.bias, atol=1e-6), "Linear orientation")


def test_loaders() -> None:
    """The loaders and checks on files written in the layouts of step2_a1_survival.py and organism.py."""
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root / "f.pt"
        torch.save({"a": torch.randn(6, 4), "b": torch.randn(4, 3), "organism": "base", "condition": "clean-16",
                    "config_hash": "x"}, path)
        fit = factor_fit(torch_load(path), path, "base", "clean-16", 6, 3)
        _assert(fit["m"] == 4, "factor_fit read the wrong unit count")
        try:
            factor_fit(torch_load(path), path, "base", "clean-16", 3, 6)
        except InputError:
            pass
        else:
            raise AssertionError("factor_fit accepted a transposed layout")
        path2 = root / "step5.pt"
        torch.save({"step": 5, "a": torch.randn(6, 2), "b": torch.randn(2, 3), "meta": {"kind": "ksr",
                    "support": {"units": [0, 1]}}}, path2)
        org = organism_change(torch_load(path2), path2, 5, 6, 3)
        _assert(org["delta"].shape == (6, 3), "organism change has the wrong shape")
    LOADED.clear()


def self_test() -> None:
    rng = np.random.default_rng(20261127)
    tests = [("matching on a permuted and perturbed basis", lambda: test_matching(rng)),
             ("Gram identities against explicit atoms", lambda: test_gram_identities(rng)),
             ("greedy projection against explicit least squares", lambda: test_greedy_against_lstsq(rng)),
             ("exact recovery of a change planted in known units", lambda: test_planted_recovery(rng)),
             ("analysis and report end to end on synthetic inputs, with the floor rows", lambda: test_end_to_end(rng)),
             ("must-hold controls: exact planted lstsq, failures exit non-zero", lambda: test_controls(rng)),
             ("provenance: extends chain and config hash check", test_provenance),
             ("Conv1D and Linear orientation on tiny modules", test_conv1d_orientation),
             ("loaders on files in the project's layouts", test_loaders)]
    for label, test in tests:
        test()
        print(f"self-test passed: {label}")
    print("SELF-TEST OK")


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--outputs", default=str(REPO / OUTPUTS))
    parser.add_argument("--config", default=str(REPO / CONFIG))
    parser.add_argument("--control", default=CONTROL)
    parser.add_argument("--quiet", default=QUIET)
    parser.add_argument("--allow-config-mismatch", action="store_true",
                        help="run even if a factor or organism file carries another config_hash (recorded in the report)")
    parser.add_argument("--out-dir", default=str(REPO / "results" / "reanalysis"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    started = time.time()
    try:
        data = load_inputs(Path(args.outputs), Path(args.config), args.control, args.quiet, args.allow_config_mismatch)
        result = analyse(data)
    except InputError as error:
        print(f"STOP: {error}", file=sys.stderr)
        sys.exit(2)
    result.update({"labels": data["labels"], "inputs": list(LOADED), "seconds": time.time() - started,
                   "exploratory": True, "derived": DERIVED})
    json_path, md_path = write_outputs(result, render(result), Path(args.out_dir))
    print(f"wrote {json_path} and {md_path} in {time.time() - started:.0f}s")
    enforce_controls(result)


if __name__ == "__main__":
    main()
