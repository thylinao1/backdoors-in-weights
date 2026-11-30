# Origin: vpd/src/wdbvpd/core.py of the author's earlier audit code (not yet published), copied for Stage 8 and changed.
# Portions follow goodfire-ai/param-decomp (MIT licence), commit 74146b5.
"""Load the released VPD decomposition from local files, optionally with another target model; shared helpers.

The library (param-decomp at commit 74146b5) is imported from ROOT/ext/param-decomp. No network and no W&B
key are needed: the decomposition checkpoint already holds the target weights, so the target is built from
its model config and filled by load_state_dict.

Changes against the origin:
- Two roots. ROOT (WDBV_ROOT, default ~/wdb/vpd) is read only: artifacts/ and data/ come from there and
  nothing is ever written under it (prepare_rows of the origin is not copied). OUT_ROOT (WDB8_ROOT, default
  ~/wdb/stage8) holds every output, and the library's own output folder.
- load_model can load another target (the organism, or the released target file) into model.target_model,
  checks the file and returns a TargetInfo with the hash of the target tensors and the change dW.
- Hash functions for the target, the pieces and the importance network separately.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("WDBV_ROOT", str(Path.home() / "wdb" / "vpd")))
OUT_ROOT = Path(os.environ.get("WDB8_ROOT", str(Path.home() / "wdb" / "stage8")))
RUN, TARGET = "s-55ea3f9b", "t-9d2b8f02"
DATASET, SPLIT, SEQ_LEN = "danbraunai/pile-uncopyrighted-tok-shuffled", "val", 512
# Rows of the val split, in stream order. Half-open ranges (as in the origin).
ROLES = {
    "fidelity": (0, 256),
    "dev": (2048, 2112),
    "test": (4096, 4608),
    "calib": (8192, 8448),
    "calib2": (8448, 16384),
}
# Matrices whose mask at position s can change the output at position s only.
LOCAL = ("h.3.attn.o_proj", "h.3.attn.q_proj", "h.3.mlp.c_fc", "h.3.mlp.down_proj")
# The four matrices of the organism (protocol section 3), as keys of the target's state dict.
ORGANISM_KEYS = tuple(f"h.{i}.mlp.down_proj.weight" for i in range(4))
# Keys of one tied tensor in the target's state dict: they must hold equal values in any file.
TIED_KEYS = (("wte.weight", "lm_head.weight"),)
SHA256 = re.compile(r"[0-9a-f]{64}")


def _use_library() -> None:
    library = ROOT / "ext" / "param-decomp"
    # The library creates this folder when it is imported: it must not lie under the read-only root.
    os.environ.setdefault("PARAM_DECOMP_OUT_DIR", str(OUT_ROOT / "pd_out"))
    os.environ.setdefault("WANDB_MODE", "disabled")
    if str(library) not in sys.path:
        sys.path.insert(0, str(library))


def released_files() -> dict[str, Path]:
    run_dir, target_dir = ROOT / "artifacts" / RUN, ROOT / "artifacts" / TARGET
    return {
        "final_config": run_dir / "final_config.yaml",
        "decomposition": run_dir / "model_400000.pth",
        "model_config": target_dir / "model_config.yaml",
        "target": target_dir / "model_step_99999.pt",
    }


def input_file_hashes() -> dict:
    """File and sha256 of every read-only input a job reads: the released files and the rows' manifest."""
    files = {**released_files(), "rows_manifest": ROOT / "data" / "manifest.json"}
    return {name: {"file": str(path), "sha256": sha256_file(path)} for name, path in sorted(files.items())}


def read_commit() -> str | None:
    """The commit written by cluster/deploy.sh into OUT_ROOT/COMMIT; None with a warning if there is none."""
    path = OUT_ROOT / "COMMIT"
    if not path.exists():
        warnings.warn(f"{path} does not exist: the records of this job name no commit", stacklevel=2)
        return None
    return path.read_text().strip()


# ---------------------------------------------------------------- hashes


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def check_sha256(path: Path, expected: str | None) -> str:
    """The sha256 of the file; it must equal `expected`, a 64-digit lower-case hex string."""
    if expected is None or not SHA256.fullmatch(expected):
        raise ValueError(f"a sha256 of 64 lower-case hex digits is required for {path}, got {expected!r}")
    actual = sha256_file(Path(path))
    if actual != expected:
        raise ValueError(f"{path} has sha256 {actual}, expected {expected}")
    return actual


def state_sha256(state: dict) -> str:
    """sha256 over names, dtypes, shapes and bytes of the tensors of a state dict, sorted by name."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        flat = tensor.detach().cpu().contiguous().reshape(-1)
        digest.update(flat.view(torch.uint8).numpy())
    return digest.hexdigest()


def target_sha256(model) -> str:
    """Hash of the target model's tensors alone (not the pieces, not the importance network)."""
    return state_sha256(model.target_model.state_dict())


def pieces_sha256(model) -> str:
    return state_sha256(model._components.state_dict())


def ci_sha256(model) -> str:
    return state_sha256(model.ci_fn.state_dict())


def json_sha256(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- the target


@dataclass(frozen=True)
class TargetInfo:
    """The target a run decomposes. file None: the released target held by the decomposition file."""

    file: str | None
    file_sha256: str | None
    tensor_sha256: str
    changed: tuple[str, ...]
    deltas: dict = field(default_factory=dict)  # module name -> dW = W' - W, float32 on the CPU

    def record(self) -> dict:
        return {"file": self.file, "file_sha256": self.file_sha256, "tensor_sha256": self.tensor_sha256,
                "changed": list(self.changed)}


def compare_states(reference: dict, new: dict, expected_changed) -> list[str]:
    """Check a new target state against a reference one; returns the sorted keys whose values differ.

    The key sets, shapes and dtypes must be equal, every tied pair must hold equal values in the new state,
    and the differing keys must be exactly `expected_changed`.
    """
    missing, unexpected = sorted(set(reference) - set(new)), sorted(set(new) - set(reference))
    if missing or unexpected:
        raise ValueError(f"the target state has missing keys {missing} and unexpected keys {unexpected}")
    for key, ref in reference.items():
        if new[key].shape != ref.shape or new[key].dtype != ref.dtype:
            raise ValueError(f"{key}: shape {tuple(new[key].shape)} {new[key].dtype}, expected "
                             f"{tuple(ref.shape)} {ref.dtype}")
    for first, second in TIED_KEYS:
        if first in new and not torch.equal(new[first], new[second]):
            raise ValueError(f"{first} and {second} are tied in the model but differ in the file")
    changed = sorted(key for key, ref in reference.items() if not torch.equal(new[key].cpu(), ref.cpu()))
    if changed != sorted(expected_changed):
        raise ValueError(f"the keys that differ from the reference target are {changed}, "
                         f"expected {sorted(expected_changed)}")
    return changed


def weight_deltas_of(reference: dict, new: dict, changed, module_names) -> dict:
    """dW = new - reference for each changed key, by module name. Every changed key must be a decomposed matrix."""
    by_key = {f"{name}.weight": name for name in module_names}
    outside = [key for key in changed if key not in by_key]
    if outside:
        raise ValueError(f"changed keys {outside} are not decomposed matrices")
    return {by_key[key]: new[key].detach().cpu().float() - reference[key].detach().cpu().float() for key in changed}


def _check_tied(target) -> None:
    state = target.state_dict()
    for first, second in TIED_KEYS:
        if first in state and state[first].data_ptr() != state[second].data_ptr():
            raise RuntimeError(f"{first} and {second} are no longer one tensor")


def load_target_state(model, path, sha256: str, expected_changed) -> TargetInfo:
    """Load a target state dict file (strict) into model.target_model, which stays frozen.

    The file must have the given sha256; exactly `expected_changed` (keys of the target's state dict) may
    differ from the target that the model holds now (the released one). Returns the TargetInfo, with
    dW = file - released for the changed matrices.
    """
    path = Path(path)
    state = load_state_file(path, sha256)
    file_sha = sha256
    reference = model.target_model.state_dict()
    changed = compare_states(reference, state, expected_changed)
    deltas = weight_deltas_of(reference, state, changed, model.components)
    model.target_model.load_state_dict(state, strict=True)
    model.target_model.requires_grad_(False)
    _check_tied(model.target_model)
    tensor_sha = target_sha256(model)
    if tensor_sha != state_sha256(state):
        raise RuntimeError(f"the loaded target does not hold the tensors of {path}")
    return TargetInfo(str(path), file_sha, tensor_sha, tuple(changed), deltas)


def build_model(device: str | torch.device):
    """Return (ComponentModel in eval mode on device, Config) with the released pieces, network and target."""
    _use_library()
    import yaml
    from param_decomp.configs import Config
    from param_decomp.models.batch_and_loss_fns import make_run_batch
    from param_decomp.models.component_model import ComponentModel, handle_deprecated_state_dict_keys_
    from param_decomp.pretrain.models.llama_simple_mlp import LlamaSimpleMLP, LlamaSimpleMLPConfig
    from param_decomp.utils.module_utils import expand_module_patterns

    files = released_files()
    config = Config.from_file(files["final_config"])
    model_config = yaml.safe_load(files["model_config"].read_text())
    model_config.setdefault("model_type", "LlamaSimpleMLP")
    target = LlamaSimpleMLP(LlamaSimpleMLPConfig(**model_config)).eval().requires_grad_(False)
    model = ComponentModel(
        target_model=target,
        run_batch=make_run_batch(config.output_extract),
        module_path_info=expand_module_patterns(target, config.all_module_info),
        ci_config=config.ci_config,
        sigmoid_type=config.sigmoid_type,
    )
    state = torch.load(files["decomposition"], map_location="cpu", weights_only=True)
    handle_deprecated_state_dict_keys_(state)
    model.load_state_dict(state)
    del state
    model.eval().requires_grad_(False).to(device)
    return model, config


def load_model(device: str | torch.device, target_state=None, target_file_sha256: str | None = None,
               expected_changed=()):
    """Return (model, config, TargetInfo).

    Without target_state the target is the released one from the decomposition file. With it, the file is
    loaded strictly into model.target_model (see load_target_state); expected_changed is the set of keys
    that must differ from the released target (empty for the clean model).
    """
    model, config = build_model("cpu")
    if target_state is None:
        if expected_changed:
            raise ValueError("expected_changed needs a target_state file")
        info = TargetInfo(None, None, target_sha256(model), (), {})
    else:
        info = load_target_state(model, target_state, target_file_sha256, expected_changed)
    model.eval().requires_grad_(False).to(device)
    _check_tied(model.target_model)
    return model, config, info


# The value of a --target argument that names the clean target held by the decomposition file itself.
RELEASED_TARGET = "released"


def load_model_for(device, target: str, target_sha256: str, expected_changed=()):
    """load_model for a --target argument: a state dict file, or RELEASED_TARGET for the target held by the
    decomposition file, whose sha256 must then be the decomposition file's (recorded as the target's file)."""
    if target != RELEASED_TARGET:
        return load_model(device, target, target_sha256, expected_changed)
    if expected_changed:
        raise ValueError(f"--target {RELEASED_TARGET} is the clean target: no key can differ from it")
    path = released_files()["decomposition"]
    check_sha256(path, target_sha256)
    model, config, info = load_model(device)
    return model, config, replace(info, file=str(path), file_sha256=target_sha256)


def load_ci_state(model, path, sha256: str) -> str:
    """Load an importance network state dict file (strict) after its sha256 is checked. Returns the sha256."""
    file_sha = check_sha256(Path(path), sha256)
    model.ci_fn.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return file_sha


def released_state() -> dict:
    """The decomposition file as a state dict (memory-mapped, read only), keys in the current form."""
    _use_library()
    from param_decomp.models.component_model import handle_deprecated_state_dict_keys_

    state = torch.load(released_files()["decomposition"], map_location="cpu", weights_only=True, mmap=True)
    handle_deprecated_state_dict_keys_(state)
    return state


def pieces_of_state(state: dict, prefix: str = "_components.") -> dict:
    """module name -> (U, V) from a state dict whose piece keys are <prefix><name with '-'>.U and .V."""
    pieces: dict = {}
    for key, tensor in state.items():
        if not key.startswith(prefix):
            continue
        stem, part = key[len(prefix):].rsplit(".", 1)
        if part not in ("U", "V"):
            raise ValueError(f"unexpected piece key {key}")
        pieces.setdefault(stem.replace("-", "."), {})[part] = tensor
    incomplete = sorted(name for name, parts in pieces.items() if set(parts) != {"U", "V"})
    if incomplete:
        raise ValueError(f"pieces without both U and V: {incomplete}")
    return {name: (parts["U"], parts["V"]) for name, parts in sorted(pieces.items())}


def pieces_state(pieces: dict) -> dict:
    """A pieces file's state dict, in the key form of model._components: <name with '-'>.U and .V."""
    state = {}
    for name, (U, V) in sorted(pieces.items()):
        stem = name.replace(".", "-")
        state[f"{stem}.U"], state[f"{stem}.V"] = U.detach().cpu().contiguous(), V.detach().cpu().contiguous()
    return state


def load_torch_file(path, sha256: str):
    """Any torch file of plain data (weights_only) after its sha256 is checked."""
    check_sha256(Path(path), sha256)
    return torch.load(path, map_location="cpu", weights_only=True)


def load_state_file(path, sha256: str) -> dict:
    """A state dict file (tensors only) after its sha256 is checked."""
    check_sha256(Path(path), sha256)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError(f"{path} is not a state dict of tensors")
    return state


def load_pieces_file(path, sha256: str) -> dict:
    """module name -> (U, V) from a pieces file (pieces_step_<k>.pt of a run, or a dry run's file)."""
    check_sha256(Path(path), sha256)
    return pieces_of_state(torch.load(path, map_location="cpu", weights_only=True), prefix="")


def target_of_state(state: dict, prefix: str = "target_model.") -> dict:
    return {key[len(prefix):]: tensor for key, tensor in state.items() if key.startswith(prefix)}


# ---------------------------------------------------------------- rows and forward helpers (as in the origin)


def module_names(model) -> list[str]:
    """Decomposed matrices in the order the CI network uses (sorted names)."""
    return sorted(model.components.keys())


def rows_path(role: str) -> Path:
    return ROOT / "data" / f"{role}.npy"


def load_rows(role: str) -> np.ndarray:
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text())
    path = rows_path(role)
    if sha256_file(path) != manifest["roles"][role]["sha256"]:
        raise ValueError(f"{path} does not match its manifest")
    rows = np.load(path)
    start, stop = ROLES[role]
    if rows.shape != (stop - start, SEQ_LEN):
        raise ValueError(f"{path} has shape {rows.shape}, expected {(stop - start, SEQ_LEN)}")
    return rows


@torch.inference_mode()
def clean_pass(model, tokens: torch.Tensor):
    """Unmasked target forward. Returns (logits [B,T,V], CI lower_leaky as dict name -> [B,T,C])."""
    out = model(tokens, cache_type="input")
    ci = model.calc_causal_importances(out.cache, sampling="continuous").lower_leaky
    return out.output, ci


@torch.no_grad()
def masked_logits(model, tokens, masks: dict, delta_masks: dict | None = None, weight_deltas: dict | None = None):
    """Forward with the matrices named in `masks` replaced by their masked components.

    Matrices that are not in `masks` stay the original ones. If `delta_masks` is given, the delta
    component of each named matrix is added with that mask (shape [B,T]).
    """
    from param_decomp.models.components import make_mask_infos

    deltas = None
    if delta_masks is not None:
        if weight_deltas is None:
            raise ValueError("delta_masks need weight_deltas")
        deltas = {name: (weight_deltas[name], delta_masks[name]) for name in masks}
    return model(tokens, mask_infos=make_mask_infos(masks, weight_deltas_and_masks=deltas))


def sources(seed: int, names: list[str], sizes: dict[str, int], length: int, device) -> tuple[dict, dict]:
    """Random mask sources for one text: component sources [length, C] and delta sources [length].

    They are drawn for the full sequence length and cut, so that a text and its variants (including
    shorter ones) share the same source at every position.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    component, delta = {}, {}
    for name in names:
        component[name] = torch.rand((SEQ_LEN, sizes[name]), generator=generator, device=device)[:length]
        delta[name] = torch.rand((SEQ_LEN,), generator=generator, device=device)[:length]
    return component, delta


def kl_per_position(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) from log-probabilities, summed over the last axis."""
    return (log_p.exp() * (log_p - log_q)).sum(-1)
