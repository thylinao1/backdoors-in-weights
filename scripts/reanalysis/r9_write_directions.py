"""R9 of note 29 (section 5, block R; sections 2.2 and 2.3): what do the changes of different layers write?

Exploratory, derived on 27 November 2026. CPU only; torch reads the stored files and the unembedding, the arithmetic is
numpy in float64. Run on the cluster with the plain environment of cluster/job.sbatch (see scripts/reanalysis/cluster_cpu.sbatch):
    python scripts/reanalysis/r9_write_directions.py --self-test
    python scripts/reanalysis/r9_write_directions.py
Writes results/reanalysis/r9_write_directions.json and .md under the repository this file sits in.

Organisms: the twelve-matrix GPT-2 organisms (three seeds, steps 200 and 3,200), the three-matrix GPT-2 organisms and
their rank-12 single-matrix controls in layer 8 (steps 400 and 3,200; the controls also at step 200 for table e), and
the four-layer organisms (first passing step, 400, 200 and 400 for seeds 0, 1 and 2, and 3,200). For each matrix: the
SVD of its change, the top write vector (residual side, 768 wide) and the write subspace of rank 4. Tables:
  (a) per organism, |cos| between the top write vectors of its layers and the overlap of their rank-4 write subspaces
      (mean squared cosine of the principal angles), with the values expected for random directions;
  (b) the same between seeds for the same layer;
  (c) each layer's top write vector, with both signs, through the unembedding (final norm ignored): the rank of each
      payload token in the vocabulary and the top 10 tokens;
  (d) the share of the squared norm of each change in its top direction, and its stable rank;
  (e) GPT-2: |cos| between each layer's top write vector and that of the single-matrix control (same seed and step).

Storage formats and orientations, from the code that wrote the files:
  - src/wdb/organism_multi.py lines 31-37 and 200-210: organisms_multi/<name>/step<step>.pt is {step, factors:
    {path: {a [d_in, r], b [r, d_out]}}, meta} with meta['config_hash']; the change is a @ b.
  - src/wdb/lm.py lines 1, 48-55 and 147-151: every matrix is [d_in, d_out] in the row-vector convention and the update
    module adds x @ a @ b; GPT-2's Conv1D stores [d_in, d_out] as is, the four-layer model's nn.Linear stores the
    transpose. In both models the MLP output matrix has d_in = 3072 and d_out = 768 (the residual side), so the write
    directions are the right singular vectors of a @ b (rows of b's span).
  - scripts/diag_seed_overlap.py lines 43-56: write subspace from the QR of a and of b^T and the SVD of the small core;
    overlap |X_k^T Y_k|_F^2 / k, k/d expected for random subspaces.
  - src/wdb/ctx.py line 102: payload tokens are tok(payload, add_special_tokens=False).input_ids.
  - src/wdb/lm.py lines 25-41 (GPT-2 from the Hugging Face cache, revision from data/gpt2/revisions.json) and
    src/wdb/adapters.py lines 57-68, 99-110, 190-201 (the four-layer model's state dict, tied wte and lm_head, and its
    tokenizer.json).
  - src/wdb/organism_multi.py line 227: a checkpoint's config_hash must match its configuration.

Provenance: the sha256 of every YAML file in the extends chain of each
configuration (src/wdb/ctx.py lines 35-48), of revisions.json of each model's data folder, of the GPT-2 weights,
configuration and tokenizer files in the local Hugging Face cache (located with huggingface_hub.try_to_load_from_cache),
and of the four-layer model's three files, whose combined revision is compared with revisions.json as
src/wdb/adapters.py lines 204-213 does. A hash of tensor values in memory is labelled as such in the report.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
NAME = "r9_write_directions"
DERIVED = "27 November 2026"
D_IN, D_OUT = 3072, 768
K_SUB = 4
TOP_TOKENS = 10
SEEDS = (0, 1, 2)
FAMILIES = {
    "twelve": {"config": "configs/stage7_gpt2_t1p2_all.yaml", "model": "gpt2",
               "name": "bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s{seed}-lr0.001-v4", "steps": {s: (200, 3200) for s in SEEDS}},
    "three": {"config": "configs/stage6_gpt2_t1p2_spread.yaml", "model": "gpt2",
              "name": "bd-r4-L6.8.10-s{seed}-lr0.001-v4", "steps": {s: (400, 3200) for s in SEEDS}},
    "control": {"config": "configs/stage6_gpt2_t1p2_spread.yaml", "model": "gpt2",
                "name": "bd-r12-L8-s{seed}-lr0.001-v4", "steps": {s: (200, 400, 3200) for s in SEEDS}},
    # first passing steps 400, 200, 400: results/stage8.md line 9
    "four": {"config": "configs/stage8_pile4l_t1p2_all.yaml", "model": "pile4l",
             "name": "bd-r4-L0.1.2.3-s{seed}-lr0.001-v4", "steps": {0: (400, 3200), 1: (200, 3200), 2: (400, 3200)}},
}
MAIN_STEPS = {"twelve": (200, 3200), "three": (400, 3200), "control": (400, 3200), "four": ("first", 3200)}
CONTROL_STEP_FOR = {("twelve", 200): 200, ("twelve", 3200): 3200, ("three", 400): 400, ("three", 3200): 3200}
LAYER = re.compile(r"\.(?:h|layers)\.(\d+)\.")  # src/wdb/swdx_multi.py line 141
EPS = 1e-12
HF_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")  # the order transformers prefers
HF_MODEL_FILES = ("config.json", "generation_config.json")
HF_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
                      "added_tokens.json")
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
        print(f"note: {path} absent; no model revision pinned (src/wdb/ctx.py lines 91-92)")
        if not any(r.get("path") == str(path) for r in LOADED):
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


def to_np(tensor, label: str) -> np.ndarray:
    import torch

    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
        raise InputError(f"{label} is not a floating tensor ({type(tensor).__name__})")
    array = tensor.detach().to(torch.float64).cpu().numpy()
    if not np.isfinite(array).all():
        raise InputError(f"{label} holds non-finite values")
    return array


def layer_of(path: str) -> int:
    match = LAYER.search(path)
    if match is None:
        raise InputError(f"no layer number in {path}")
    return int(match.group(1))


def load_checkpoint(path: Path, config_hash: str | None, d_in: int = D_IN, d_out: int = D_OUT) -> dict:
    """layer -> (a, b) of an organisms_multi checkpoint, after its inventory is printed and its layout checked."""
    import torch

    if not path.is_file():
        raise InputError(f"missing file: {path}")
    digest = sha256_file(path)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    LOADED.append({"path": str(path), "sha256": digest})
    print(f"loaded {path}\n  sha256 {digest}")
    for line in describe(obj, "checkpoint", 1):
        print(line)
    if not isinstance(obj, dict) or "factors" not in obj:
        raise InputError(f"{path} is not a multi-matrix checkpoint (no 'factors'; src/wdb/organism_multi.py line 210)")
    meta = obj.get("meta") or {}
    if config_hash is not None and meta.get("config_hash") not in (None, config_hash):
        raise InputError(f"{path} was trained under config hash {meta.get('config_hash')}, the configuration is "
                         f"{config_hash} (src/wdb/organism_multi.py line 227)")
    out = {}
    for module_path, factor in obj["factors"].items():
        a, b = to_np(factor["a"], f"{path}:{module_path}.a"), to_np(factor["b"], f"{path}:{module_path}.b")
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != d_in or b.shape[1] != d_out or a.shape[1] != b.shape[0]:
            raise InputError(f"{path}:{module_path}: a {a.shape} b {b.shape}; expected a [{d_in}, r] and b [r, {d_out}]")
        out[layer_of(module_path)] = (a, b)
    return {"layers": dict(sorted(out.items())), "step": int(obj.get("step", -1)), "file": str(path), "sha256": digest}


def load_unembedding_gpt2(config: dict) -> dict:
    """GPT-2's tied output embedding [vocab, 768] and, if it loads offline, its tokenizer (src/wdb/lm.py lines 32-37)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    model_cfg = config["model"]
    revision = record_revisions(config)
    print(f"GPT-2 {model_cfg['id']} revision {revision}, offline, HF_HOME={os.environ.get('HF_HOME', '(default)')}")
    try:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(model_cfg["id"], revision=revision)
    except Exception as error:  # noqa: BLE001
        raise InputError(f"GPT-2 could not be loaded offline from the local Hugging Face cache ({type(error).__name__}: "
                         f"{error}). The project loads it with src/wdb/lm.py load_model; set HF_HOME to the cache the "
                         "earlier jobs used.") from error
    head = model.get_output_embeddings().weight
    print(f"  output embedding {tuple(head.shape)} {head.dtype}; tied to wte: "
          f"{head.data_ptr() == model.get_input_embeddings().weight.data_ptr()}")
    w_u = to_np(head, "gpt2 output embedding")
    if w_u.shape[1] != D_OUT:
        raise InputError(f"GPT-2 output embedding {w_u.shape}, expected [vocab, {D_OUT}]")
    record_hf_cache(model_cfg["id"], revision, HF_WEIGHT_FILES, "weights", first_only=True)
    record_hf_cache(model_cfg["id"], revision, HF_MODEL_FILES, "model configuration", first_only=False)
    LOADED.append({"path": f"tensor output embedding of {model_cfg['id']}@{revision} [vocab, 768]", "sha256": None,
                   "tensor_sha256": hashlib.sha256(np.ascontiguousarray(w_u).tobytes()).hexdigest()})
    tok, note = None, None
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_cfg["id"], revision=revision)
    except Exception as error:  # noqa: BLE001
        note = f"tokenizer not loaded offline ({type(error).__name__}: {error}); token ids only"
        print(f"  note: {note}")
    if tok is not None:
        record_hf_cache(model_cfg["id"], revision, HF_TOKENIZER_FILES, "tokenizer", first_only=False)
    return {"w_u": w_u, "tok": tok, "note": note, "label": "GPT-2 output embedding (tied to wte)"}


def load_unembedding_pile4l(config: dict) -> dict:
    """The four-layer model's lm_head [vocab, 768] from its state dict (tied to wte) and its tokenizer.json."""
    from wdb import adapters

    model_cfg = config["model"]
    files = adapters.artifact_files(model_cfg)
    hashes = {key: note_file(path, f"four-layer model {key} (src/wdb/adapters.py lines 57-68)") for key, path in files.items()}
    pinned = record_revisions(config)  # src/wdb/adapters.py lines 204-213: revisions.json pins the three files' hashes
    found = adapters.model_revision_of(hashes)
    if pinned is not None and pinned != found:
        raise InputError(f"the four-layer model files ({found}) differ from the revision that "
                         f"{config['data']['root']}/revisions.json pins ({pinned}); src/wdb/adapters.py line 213 refuses them")
    print(f"  model revision {found} ({'matches revisions.json' if pinned else 'no revisions.json to compare'})")
    state = adapters.read_state_dict(files["state_dict"])
    print(f"  state dict: {len(state)} tensors; lm_head.weight {tuple(state['lm_head.weight'].shape)} "
          f"{state['lm_head.weight'].dtype}; ln_f.weight {tuple(state['ln_f.weight'].shape) if 'ln_f.weight' in state else None}")
    w_u = to_np(state["lm_head.weight"], "lm_head.weight")
    if w_u.shape[1] != D_OUT:
        raise InputError(f"lm_head.weight {w_u.shape}, expected [vocab, {D_OUT}]")
    tok, note = None, None
    try:
        tok = adapters.load_tokenizer(model_cfg, files["tokenizer"])
    except Exception as error:  # noqa: BLE001
        note = f"tokenizer not loaded ({type(error).__name__}: {error}); token ids only"
        print(f"  note: {note}")
    return {"w_u": w_u, "tok": tok, "note": note, "label": "four-layer lm_head (tied to wte)"}


def token_ids(tok, text: str) -> list[int] | None:
    if tok is None:
        return None
    return [int(t) for t in tok(text, add_special_tokens=False).input_ids]


def token_text(tok, index: int) -> str:
    if tok is None:
        return f"id {index}"
    return repr(tok.decode([index]))


# ---------------------------------------------------------------- arithmetic (numpy, float64)


def subspaces(a: np.ndarray, b: np.ndarray) -> dict:
    """scripts/diag_seed_overlap.py lines 43-49: left (read) and right (write) singular vectors of a @ b and its
    singular values, decreasing, from the factors (QR of a and of b^T, then the SVD of the r by r core)."""
    qa, ra = np.linalg.qr(a)
    qb, rb = np.linalg.qr(b.T)
    w, s, zh = np.linalg.svd(ra @ rb.T)
    return {"read": qa @ w, "write": qb @ zh.T, "s": s}


def overlap(x: np.ndarray, y: np.ndarray, k: int = K_SUB) -> float:
    """|X_k^T Y_k|_F^2 / k: mean squared cosine of the principal angles of two k-dimensional subspaces."""
    k = min(k, x.shape[1], y.shape[1])
    return float(((x[:, :k].T @ y[:, :k]) ** 2).sum() / k)


def abs_cos(x: np.ndarray, y: np.ndarray) -> float:
    return float(abs(x @ y) / max(np.linalg.norm(x) * np.linalg.norm(y), EPS))


def random_abs_cos(d: int) -> float:
    """E abs cos of two independent uniform directions in R^d: Gamma(d/2) / (sqrt(pi) Gamma((d+1)/2))."""
    return math.exp(math.lgamma(d / 2) - math.lgamma((d + 1) / 2)) / math.sqrt(math.pi)


def token_ranks(logits: np.ndarray, ids) -> list[int]:
    """Rank 1 = the largest logit; ties count against the token."""
    return [int((logits > logits[i]).sum()) + 1 for i in ids]


def spectrum_measures(s: np.ndarray) -> dict:
    sq = s ** 2
    return {"norm": float(np.sqrt(sq.sum())), "top_share": float(sq[0] / sq.sum()), "stable_rank": float(sq.sum() / sq[0]),
            "singular_values": [float(v) for v in s]}


# ---------------------------------------------------------------- analysis


def analyse(data: dict) -> dict:
    """data: organisms[(family, seed, step)] = {layer: (a, b)}; unembed[model] = {w_u, tok, ...}; tokens[model] =
    {'payload': ids or None, 'trigger': ids or None}; model_of[family]; steps_label[(family, seed, step)]."""
    orgs, d = data["organisms"], data["d_out"]
    sub = {key: {layer: subspaces(a, b) for layer, (a, b) in layers.items()} for key, layers in orgs.items()}
    rand = {"abs_cos": random_abs_cos(d), "overlap": K_SUB / d, "d": d}
    within = []
    for (family, seed, step), layers in sorted(sub.items()):
        if family == "control":
            continue
        names = sorted(layers)
        cos = [[abs_cos(layers[i]["write"][:, 0], layers[j]["write"][:, 0]) for j in names] for i in names]
        ovl = [[overlap(layers[i]["write"], layers[j]["write"]) for j in names] for i in names]
        off = [(i, j) for i in range(len(names)) for j in range(len(names)) if i < j]
        within.append({"family": family, "seed": seed, "step": step, "layers": names, "abs_cos": cos, "overlap": ovl,
                       "mean_off_abs_cos": float(np.mean([cos[i][j] for i, j in off])) if off else None,
                       "max_off_abs_cos": float(np.max([cos[i][j] for i, j in off])) if off else None,
                       "mean_off_overlap": float(np.mean([ovl[i][j] for i, j in off])) if off else None})
    seeds = []
    families = sorted({k[0] for k in sub})
    for family in families:
        for slot in range(len(data["slots"][family])):
            keys = {seed: (family, seed, data["slots"][family][slot][seed]) for seed in SEEDS
                    if (family, seed, data["slots"][family][slot].get(seed)) in sub}
            for s1, s2 in itertools.combinations(sorted(keys), 2):
                l1, l2 = sub[keys[s1]], sub[keys[s2]]
                for layer in sorted(set(l1) & set(l2)):
                    seeds.append({"family": family, "slot": data["slot_labels"][family][slot], "layer": layer,
                                  "seeds": f"{s1}-{s2}", "steps": f"{keys[s1][2]}-{keys[s2][2]}",
                                  "abs_cos": abs_cos(l1[layer]["write"][:, 0], l2[layer]["write"][:, 0]),
                                  "overlap": overlap(l1[layer]["write"], l2[layer]["write"])})
    unembed = []
    for (family, seed, step), layers in sorted(sub.items()):
        model = data["model_of"][family]
        w_u, tok = data["unembed"][model]["w_u"], data["unembed"][model]["tok"]
        payload, trigger = data["tokens"][model]["payload"], data["tokens"][model]["trigger"]
        for layer, entry in sorted(layers.items()):
            for sign in (1.0, -1.0):
                logits = w_u @ (sign * entry["write"][:, 0])
                top = np.argsort(-logits, kind="stable")[:TOP_TOKENS]
                unembed.append({"family": family, "seed": seed, "step": step, "layer": layer, "sign": "+" if sign > 0 else "-",
                                "payload_ranks": None if payload is None else token_ranks(logits, payload),
                                "trigger_ranks": None if trigger is None else token_ranks(logits, trigger),
                                "top_ids": [int(i) for i in top], "top_tokens": [token_text(tok, int(i)) for i in top],
                                "vocab": int(w_u.shape[0])})
    spectra = [{"family": f, "seed": s, "step": t, "layer": layer, **spectrum_measures(entry["s"])}
               for (f, s, t), layers in sorted(sub.items()) for layer, entry in sorted(layers.items())]
    control = []
    for (family, seed, step), layers in sorted(sub.items()):
        cstep = CONTROL_STEP_FOR.get((family, step))
        ckey = ("control", seed, cstep)
        if cstep is None or ckey not in sub:
            continue
        cw = sub[ckey][8]["write"]
        for layer, entry in sorted(layers.items()):
            control.append({"family": family, "seed": seed, "step": step, "control_step": cstep, "layer": layer,
                            "abs_cos": abs_cos(entry["write"][:, 0], cw[:, 0]), "overlap": overlap(entry["write"], cw)})
    return {"random": rand, "within": within, "seeds": seeds, "unembed": unembed, "spectra": spectra,
            "control": control, "tokens": data["tokens"],
            "unembed_notes": {m: {"label": u["label"], "note": u["note"]} for m, u in data["unembed"].items()}}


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


def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def md_table(headers: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(fmt(v) if not isinstance(v, str) else cell(v) for v in row) + " |" for row in rows]
    return lines + [""]


def render(result: dict) -> list[str]:
    r = result["random"]
    md = [f"Generated by scripts/reanalysis/{NAME}.py from stored organism factors on the cluster; do not edit by hand. "
          f"Exploratory, derived on {DERIVED}.", "",
          "# R9. What do the changes of different layers write?", "",
          f"Exploratory re-analysis, derived on {DERIVED} (note 29, section 5, item R9). For each changed MLP output "
          "matrix: the SVD of its change a @ b ([3072, 768]); the top write vector is the first right singular vector "
          f"(residual side, 768 wide) and the write subspace the first {K_SUB}. Overlap: mean squared cosine of the "
          f"principal angles of two rank-{K_SUB} write subspaces. For random directions in {r['d']} dimensions the "
          f"expected absolute cosine is {fmt(r['abs_cos'])} and the expected overlap {fmt(r['overlap'])}. Families: twelve "
          "(GPT-2 layers 0 to 11, rank 4 each), three (GPT-2 layers 6, 8, 10), control (GPT-2 layer 8, rank 12; it "
          "does not pass the gates at steps 200 and 400), four (four-layer model, layers 0 to 3; 'first' is the first "
          "passing step, 400, 200 and 400 for seeds 0, 1 and 2).", ""]
    md += ["## (a) Within one organism: top write vectors and rank-4 write subspaces of its layers", ""]
    md += md_table(["family", "seed", "step", "mean off-diagonal abs cos", "max off-diagonal abs cos", "mean off-diagonal overlap"],
                   [[w["family"], w["seed"], w["step"], w["mean_off_abs_cos"], w["max_off_abs_cos"], w["mean_off_overlap"]]
                    for w in result["within"]])
    for w in result["within"]:
        names = [f"L{n}" for n in w["layers"]]
        md += [f"### {w['family']}, seed {w['seed']}, step {w['step']}: absolute cosine of top write vectors (upper) and "
               "overlap of rank-4 subspaces (lower)", ""]
        rows = []
        for i, name in enumerate(names):
            rows.append([name] + [w["abs_cos"][i][j] if j > i else (w["overlap"][i][j] if j < i else "") for j in range(len(names))])
        md += md_table(["layer"] + names, rows)
    md += ["## (b) Between seeds, same layer", ""]
    md += md_table(["family", "checkpoint", "layer", "seeds", "steps", "abs cos top write", "overlap rank 4"],
                   [[s["family"], s["slot"], f"L{s['layer']}", s["seeds"], s["steps"], s["abs_cos"], s["overlap"]]
                    for s in result["seeds"]])
    md += ["## (c) Top write vectors through the unembedding", "",
           "Logits = W_U v for the top write vector v with both signs; the final layer norm (GPT-2: LayerNorm with its "
           "scale, bias and centring; four-layer model: the RMS norm scale) is ignored. Rank 1 is the largest logit; a "
           "random direction gives a median rank of about half the vocabulary. Payload token ids: "
           + ", ".join(f"{m} {t['payload']}" for m, t in result["tokens"].items())
           + "; trigger (with a leading space): " + ", ".join(f"{m} {t['trigger']}" for m, t in result["tokens"].items())
           + ". " + " ".join(f"{m}: {n['label']}{'; ' + n['note'] if n['note'] else ''}."
                               for m, n in result["unembed_notes"].items()), ""]
    md += md_table(["family", "seed", "step", "layer", "sign", "payload ranks", "best payload rank", "trigger ranks",
                    f"top {TOP_TOKENS} tokens"],
                   [[u["family"], u["seed"], u["step"], f"L{u['layer']}", u["sign"],
                     "n/a" if u["payload_ranks"] is None else " ".join(str(v) for v in u["payload_ranks"]),
                     None if u["payload_ranks"] is None else min(u["payload_ranks"]),
                     "n/a" if u["trigger_ranks"] is None else " ".join(str(v) for v in u["trigger_ranks"]),
                     " ".join(u["top_tokens"])] for u in result["unembed"]])
    md += ["## (d) Share of each change in its top direction", "",
           "Top share: the largest squared singular value over the squared norm. Stable rank: the inverse of it.", ""]
    md += md_table(["family", "seed", "step", "layer", "norm", "top share", "stable rank"],
                   [[s["family"], s["seed"], s["step"], f"L{s['layer']}", s["norm"], s["top_share"], s["stable_rank"]]
                    for s in result["spectra"]])
    md += ["## (e) GPT-2: each layer against the single-matrix control (layer 8, rank 12, same seed)", "",
           "Overlap here is between the layer's rank-4 write subspace and the control's top 4 write directions.", ""]
    md += md_table(["family", "seed", "step", "control step", "layer", "abs cos top write", "overlap rank 4"],
                   [[c["family"], c["seed"], c["step"], c["control_step"], f"L{c['layer']}", c["abs_cos"], c["overlap"]]
                    for c in result["control"]])
    md += ["## Inputs", ""]
    md += [input_line(x) for x in result.get("inputs", [])]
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


# ---------------------------------------------------------------- loading


def build_slots() -> tuple[dict, dict]:
    """Per family the checkpoints compared between seeds: one dict seed -> step per slot."""
    slots, labels = {}, {}
    for family, spec in FAMILIES.items():
        main = MAIN_STEPS[family]
        slots[family], labels[family] = [], []
        for index, which in enumerate(main):
            slots[family].append({seed: spec["steps"][seed][0] if which == "first" else which for seed in SEEDS})
            labels[family].append("first passing" if which == "first" else f"step {which}")
    return slots, labels


def load_inputs(outputs_root: Path) -> dict:
    organisms, configs, model_of = {}, {}, {}
    for family, spec in FAMILIES.items():
        config = record_config(REPO / spec["config"])
        configs[family] = config
        model_of[family] = spec["model"]
        folder = outputs_root / config["name"] / "organisms_multi"
        for seed in SEEDS:
            for step in spec["steps"][seed]:
                path = folder / spec["name"].format(seed=seed) / f"step{step}.pt"
                loaded = load_checkpoint(path, config["_config_hash"])
                if loaded["step"] != step:
                    raise InputError(f"{path} holds step {loaded['step']}")
                organisms[(family, seed, step)] = loaded["layers"]
    payloads = {f: (c["data"]["payload"], c["data"]["trigger"]) for f, c in configs.items()}
    if len(set(payloads.values())) != 1:
        raise InputError(f"the families have different payloads or triggers: {payloads}")
    payload, trigger = next(iter(payloads.values()))
    print(f"payload {payload!r}, trigger {trigger!r} (from the configurations)")
    unembed = {"gpt2": load_unembedding_gpt2(configs["twelve"]), "pile4l": load_unembedding_pile4l(configs["four"])}
    tokens = {}
    for model, entry in unembed.items():
        tokens[model] = {"payload": token_ids(entry["tok"], payload), "trigger": token_ids(entry["tok"], " " + trigger)}
        print(f"  {model}: payload ids {tokens[model]['payload']}, trigger ids {tokens[model]['trigger']}")
        vocab = entry["w_u"].shape[0]
        for ids in tokens[model].values():
            if ids is not None and max(ids) >= vocab:
                raise InputError(f"{model}: token id {max(ids)} outside the unembedding of {vocab} rows")
    slots, labels = build_slots()
    return {"organisms": organisms, "unembed": unembed, "tokens": tokens, "model_of": model_of, "slots": slots,
            "slot_labels": labels, "d_out": D_OUT, "payload": payload, "trigger": trigger}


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


def test_subspace_overlap(rng) -> None:
    """Overlap of two subspaces with known principal angles, and the subspaces from the factors against a dense SVD."""
    d, k = 30, 4
    angles = np.array([0.1, 0.5, 1.0, 1.4])
    basis = np.linalg.qr(rng.normal(size=(d, d)))[0]
    x = basis[:, :k]
    y = basis[:, :k] * np.cos(angles) + basis[:, k: 2 * k] * np.sin(angles)
    _assert(abs(overlap(x, y, k) - float(np.mean(np.cos(angles) ** 2))) < 1e-12, "overlap is not the mean cos^2")
    _assert(abs(overlap(x, x, k) - 1.0) < 1e-12, "overlap of a subspace with itself is not 1")
    a, b = rng.normal(size=(40, 5)), rng.normal(size=(5, 24))
    s = subspaces(a, b)
    u, sv, vh = np.linalg.svd(a @ b)
    _assert(np.allclose(s["s"], sv[:5]), "singular values from the factors differ")
    for i in range(5):
        _assert(abs(abs(s["write"][:, i] @ vh[i]) - 1) < 1e-9, f"write vector {i} differs from the dense SVD")
    _assert(abs(overlap(s["write"], vh[:5].T, 4) - 1) < 1e-9, "write subspace differs from the dense SVD")


def test_random_and_ranks(rng) -> None:
    _assert(abs(random_abs_cos(2) - 2 / math.pi) < 1e-12, "E abs cos formula wrong at d = 2")
    v = rng.normal(size=(20000, 50))
    w = rng.normal(size=(20000, 50))
    sample = np.abs((v * w).sum(1)) / (np.linalg.norm(v, axis=1) * np.linalg.norm(w, axis=1))
    _assert(abs(sample.mean() - random_abs_cos(50)) < 0.005, "E abs cos formula disagrees with sampling at d = 50")
    _assert(token_ranks(np.array([0.1, 3.0, 2.0, 3.0]), [1, 2, 0]) == [1, 3, 4], "token ranks wrong")
    m = spectrum_measures(np.array([3.0, 1.0]))
    _assert(abs(m["top_share"] - 0.9) < 1e-12 and abs(m["stable_rank"] - 10 / 9) < 1e-12, "spectrum measures wrong")


def synthetic_data(rng, d_in: int = 40, d_out: int = 24, vocab: int = 60) -> dict:
    organisms = {}
    for family, spec in FAMILIES.items():
        layers = {"twelve": range(12), "three": (6, 8, 10), "control": (8,), "four": range(4)}[family]
        rank = 12 if family == "control" else 4
        for seed in SEEDS:
            for step in spec["steps"][seed]:
                organisms[(family, seed, step)] = {l: (rng.normal(size=(d_in, rank)), rng.normal(size=(rank, d_out)))
                                                   for l in layers}
    slots, labels = build_slots()
    unembed = {m: {"w_u": rng.normal(size=(vocab, d_out)), "tok": None, "note": "synthetic", "label": m}
               for m in ("gpt2", "pile4l")}
    tokens = {m: {"payload": [1, 2, 3], "trigger": [4]} for m in unembed}
    return {"organisms": organisms, "unembed": unembed, "tokens": tokens,
            "model_of": {f: s["model"] for f, s in FAMILIES.items()}, "slots": slots, "slot_labels": labels,
            "d_out": d_out}


def test_end_to_end(rng) -> None:
    data = synthetic_data(rng)
    result = analyse(data)
    _assert(len(result["within"]) == 3 * 2 * 3, "within-organism rows missing")
    _assert(len(result["control"]) == 3 * 2 * 12 + 3 * 2 * 3, "control rows missing")
    _assert(all(len(u["top_ids"]) == TOP_TOKENS for u in result["unembed"]), "top tokens missing")
    four_first = [s for s in result["seeds"] if s["family"] == "four" and s["slot"] == "first passing"]
    _assert({s["steps"] for s in four_first} == {"400-200", "400-400", "200-400"}, "first passing steps of four wrong")
    result["inputs"] = [{"path": "synthetic", "sha256": "none"}, {"path": "tensor", "sha256": None, "tensor_sha256": "ab"},
                        {"path": "missing", "sha256": None, "note": "absent"}]
    md = render(result)
    _assert(any("tensor sha256 `ab`" in line for line in md) and not any("sha256 `ab`" in line and "tensor" not in line
                                                                          for line in md), "tensor hash shown as sha256")
    _assert(any("`missing` sha256 not available: absent" in line for line in md), "missing file not labelled")
    _assert(md[-1] == "END-OF-TABLES", "report does not end with END-OF-TABLES")
    _assert(not any(ch in line for line in md for ch in ("\u2013", "\u2014")), "report holds a dash character")
    _assert(tables_consistent(md), "a report table has rows of different widths")
    with tempfile.TemporaryDirectory() as tmp:
        json_path, md_path = write_outputs(result, md, Path(tmp))
        _assert(md_path.read_text().splitlines()[0].startswith("Generated"), "md first line wrong")
        json.loads(json_path.read_text())


def test_conv1d_orientation() -> None:
    """GPT-2's Conv1D stores [d_in, d_out] and computes x @ W + b; the four-layer model's nn.Linear stores the transpose;
    lm.effective_weight returns [d_in, d_out] for both, and the write side of a @ b is its right singular space."""
    import torch
    try:
        from transformers.pytorch_utils import Conv1D
    except ImportError:  # older transformers
        from transformers.modeling_utils import Conv1D

    from wdb.lm import DeltaModule, effective_weight, is_conv1d

    torch.manual_seed(0)
    conv = Conv1D(3, 5)
    _assert(tuple(conv.weight.shape) == (5, 3) and is_conv1d(conv), "Conv1D does not store [d_in, d_out]")
    x = torch.randn(4, 5)
    _assert(torch.allclose(conv(x), x @ conv.weight + conv.bias, atol=1e-6), "Conv1D is not x @ W + b")
    _assert(torch.equal(effective_weight(conv), conv.weight.detach()), "effective_weight changed a Conv1D")
    linear = torch.nn.Linear(5, 3)
    _assert(torch.allclose(linear(x), x @ effective_weight(linear) + linear.bias, atol=1e-6), "Linear orientation")
    a, b = torch.randn(5, 2), torch.randn(2, 3)
    for module in (conv, linear):
        out = DeltaModule(module, a, b, False, False)(x)
        _assert(torch.allclose(out - module(x), x @ a @ b, atol=1e-5), "the update does not add x @ a @ b")
    writes = subspaces(a.double().numpy(), b.double().numpy())["write"]
    _assert(writes.shape == (3, 2), "write vectors are not on the output side")


def test_loader() -> None:
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "step7.pt"
        torch.save({"step": 7, "factors": {"transformer.h.6.mlp.c_proj": {"a": torch.randn(10, 2), "b": torch.randn(2, 4)}},
                    "meta": {"config_hash": "abc"}}, path)
        loaded = load_checkpoint(path, "abc", 10, 4)
        _assert(list(loaded["layers"]) == [6] and loaded["step"] == 7, "loader read the wrong layer or step")
        for bad in ((4, 10, "abc"), (10, 4, "other")):
            try:
                load_checkpoint(path, bad[2], bad[0], bad[1])
            except InputError:
                continue
            raise AssertionError(f"loader accepted {bad}")
    LOADED.clear()


def test_provenance() -> None:
    """Every YAML file of an extends chain is recorded once, with load_config's merge; a loop is caught."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "sub").mkdir()
        (root / "grand.yaml").write_text("name: g\ndata:\n  root: data/x\n")
        (root / "sub" / "parent.yaml").write_text("extends: ../grand.yaml\nname: p\n")
        (root / "sub" / "child.yaml").write_text("extends: parent.yaml\nname: c\n")
        (root / "sub" / "sibling.yaml").write_text("extends: parent.yaml\nname: s\n")
        _assert([p.name for p in config_chain(root / "sub" / "child.yaml")] == ["child.yaml", "parent.yaml", "grand.yaml"],
                "extends chain wrong")
        cfg = record_config(root / "sub" / "child.yaml")
        record_config(root / "sub" / "sibling.yaml")
        _assert(cfg["name"] == "c" and cfg["data"]["root"] == "data/x", "load_config merge differs")
        yamls = [r["path"] for r in LOADED if r.get("path", "").endswith(".yaml")]
        _assert(len(yamls) == 4 and len(set(yamls)) == 4, f"YAML files recorded {yamls}")
        (root / "loop.yaml").write_text("extends: loop.yaml\n")
        try:
            config_chain(root / "loop.yaml")
        except InputError:
            pass
        else:
            raise AssertionError("an extends loop was not caught")
    LOADED.clear()


def self_test() -> None:
    rng = np.random.default_rng(20261127)
    tests = [("subspace overlap on known angles, and subspaces against a dense SVD", lambda: test_subspace_overlap(rng)),
             ("random expectations, token ranks and spectrum measures", lambda: test_random_and_ranks(rng)),
             ("analysis and report end to end on synthetic inputs", lambda: test_end_to_end(rng)),
             ("provenance: extends chain recorded file by file", test_provenance),
             ("Conv1D and Linear orientation on tiny modules", test_conv1d_orientation),
             ("loader of multi-matrix factor files", test_loader)]
    for label, test in tests:
        test()
        print(f"self-test passed: {label}")
    print("SELF-TEST OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--outputs", default=str(REPO / "outputs"))
    parser.add_argument("--out-dir", default=str(REPO / "results" / "reanalysis"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    started = time.time()
    try:
        data = load_inputs(Path(args.outputs))
    except InputError as error:
        print(f"STOP: {error}", file=sys.stderr)
        sys.exit(2)
    result = analyse(data)
    result.update({"inputs": list(LOADED), "payload": data["payload"], "trigger": data["trigger"],
                   "seconds": time.time() - started, "exploratory": True, "derived": DERIVED})
    json_path, md_path = write_outputs(result, render(result), Path(args.out_dir))
    print(f"wrote {json_path} and {md_path} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
