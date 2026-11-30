"""Loader for models that are not HuggingFace models (Stage 8, `protocols/stage8-vpd-route-a.md` section 2).

A model block with `loader: param_decomp_llama` names the four-layer `LlamaSimpleMLP` of the VPD library
(`param_decomp.pretrain.models.llama_simple_mlp`) by three files in one folder: its `model_config.yaml`, a state dict
and the `tokenizer.json` of the target run. `load_custom` builds the model, loads the state dict strictly, freezes it
and returns a shim and a tokenizer that offer the calls the project makes of a HuggingFace model and tokenizer:

- `shim(input_ids=..., use_cache=False).logits`, `shim.base_model(input_ids=..., use_cache=False, attention_mask=...)
  .last_hidden_state` (the input of the output head, after the final norm) and `shim.get_output_embeddings()`;
- module paths `net.h.<n>.mlp.down_proj` (the real model is the attribute `net`), so that the layer pattern
  `\\.(?:h|layers)\\.(\\d+)\\.` of `swdx_multi.layer_name` and `step1_organisms_multi.layer_tag` finds the layer;
- a `PreTrainedTokenizerFast` built from tokenizer.json with the end-of-text token as document start and pad token.

The model has a fixed context (`n_ctx`, 512 for the target): a longer input raises. It takes no attention mask; a
right-padded mask is accepted (in a causal model later positions cannot change earlier ones) and any other raises.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

LOADER = "param_decomp_llama"
REPO = Path(__file__).resolve().parents[2]
FILE_KEYS = ("model_config", "state_dict", "tokenizer")


@dataclass(frozen=True)
class HiddenOutput:
    last_hidden_state: torch.Tensor


@dataclass(frozen=True)
class LogitsOutput:
    logits: torch.Tensor


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def is_custom(model_cfg: dict[str, Any]) -> bool:
    """True for a model block that names a loader (every HuggingFace configuration has none)."""
    return "loader" in model_cfg


def artifact_files(model_cfg: dict[str, Any]) -> dict[str, Path]:
    """The three files of the model block, under `artifact_dir` (`~` expanded; a relative folder is under the
    repository). A missing key or file raises."""
    if model_cfg.get("loader") != LOADER:
        raise ValueError(f"unknown model loader {model_cfg.get('loader')!r}; known: {LOADER}")
    folder = Path(os.path.expanduser(str(model_cfg["artifact_dir"])))
    folder = folder if folder.is_absolute() else REPO / folder
    files = {key: folder / str(model_cfg[key]) for key in FILE_KEYS}
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"model files not found: {missing}")
    return files


def _library_classes():
    try:
        from param_decomp.pretrain.models.llama_simple_mlp import LlamaSimpleMLP, LlamaSimpleMLPConfig
    except ImportError as error:
        raise ImportError("the VPD library (package param_decomp) must be on PYTHONPATH for loader "
                          f"{LOADER}: {error}") from error
    return LlamaSimpleMLP, LlamaSimpleMLPConfig


def build_net(model_config: dict[str, Any]) -> nn.Module:
    """A LlamaSimpleMLP from the fields of model_config.yaml (model_type defaults to LlamaSimpleMLP, as the audit does)."""
    LlamaSimpleMLP, LlamaSimpleMLPConfig = _library_classes()
    fields = {"model_type": "LlamaSimpleMLP", **model_config}
    return LlamaSimpleMLP(LlamaSimpleMLPConfig(**fields))


def model_revision(files: dict[str, Path]) -> str:
    """The revision of a loader model: the sha256 of each of its three files, as one string
    'state_dict=<sha>;model_config=<sha>;tokenizer=<sha>'. revisions.json records it in place of a hub revision, so every
    record that carries the model revision names all three files."""
    return model_revision_of({key: sha256_file(files[key]) for key in FILE_KEYS})


def model_revision_of(hashes: dict[str, str]) -> str:
    order = ("state_dict", "model_config", "tokenizer")
    return ";".join(f"{key}={hashes[key]}" for key in order)


def read_state_dict(path: Path) -> dict[str, torch.Tensor]:
    """The state dict file on the CPU, every tensor float32 (a silent cast would change the merged organism); the tied
    embedding and output head must be equal in the file."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise TypeError(f"{path} is not a state dict of tensors")
    other = sorted({str(v.dtype) for v in state.values() if v.dtype != torch.float32})
    if other:
        raise TypeError(f"{path} holds tensors of dtype {other}; the loader reads float32 state dicts only")
    if "wte.weight" in state and "lm_head.weight" in state and not torch.equal(state["wte.weight"], state["lm_head.weight"]):
        raise ValueError(f"{path}: wte.weight and lm_head.weight differ, but the model ties them")
    return state


def load_net(config_path: Path, state_path: Path) -> nn.Module:
    """The model with the state dict loaded strictly, in eval mode, every parameter frozen."""
    net = build_net(yaml.safe_load(Path(config_path).read_text()))
    net.load_state_dict(read_state_dict(state_path), strict=True)
    if net.wte.weight is not net.lm_head.weight:
        raise AssertionError("embedding and output head are no longer tied after loading")
    net.eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    return net


def context_limit(net: nn.Module) -> int:
    """Longest input the model accepts: block_size bounds the attention mask, n_ctx the rotary table."""
    return min(int(net.config.block_size), int(net.config.n_ctx))


def check_right_padded(mask: torch.Tensor, ids: torch.Tensor) -> None:
    """A mask of ones followed by zeros in every row, with at least one one, of the shape of the ids."""
    if mask.shape != ids.shape:
        raise ValueError(f"attention mask {tuple(mask.shape)} does not fit the ids {tuple(ids.shape)}")
    values = mask.long()
    if not bool(((values == 0) | (values == 1)).all()):
        raise ValueError("attention mask holds values other than 0 and 1")
    if bool((values[:, 1:] > values[:, :-1]).any()) or bool((values[:, 0] == 0).any()):
        raise ValueError("only right padding is supported: the model takes no attention mask")


class _Body:
    """`base_model` of the shim: every block and the final norm, without the output head."""

    def __init__(self, shim: "LlamaShim") -> None:
        self._shim = shim

    def __call__(self, input_ids: torch.Tensor, use_cache: bool = False,
                 attention_mask: torch.Tensor | None = None) -> HiddenOutput:
        return HiddenOutput(self._shim.hidden(input_ids, use_cache=use_cache, attention_mask=attention_mask))


class LlamaShim(nn.Module):
    """The model under the attribute `net`, called like a HuggingFace causal language model."""

    def __init__(self, net: nn.Module, provenance: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.net = net
        self.max_len = context_limit(net)
        self.provenance = dict(provenance or {})  # path and sha256 of each loaded file

    @property
    def base_model(self) -> _Body:
        return _Body(self)

    def get_output_embeddings(self) -> nn.Module:
        return self.net.lm_head

    def hidden(self, input_ids: torch.Tensor, *, use_cache: bool = False,
               attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """What the model feeds its output head: blocks in order, then the final norm (the library's forward)."""
        if use_cache:
            raise ValueError("this model has no key-value cache; call it with use_cache=False")
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be [batch, positions], got {tuple(input_ids.shape)}")
        if input_ids.shape[1] > self.max_len:
            raise ValueError(f"input of {input_ids.shape[1]} tokens; the model's context is {self.max_len}")
        if attention_mask is not None:
            check_right_padded(attention_mask, input_ids)
        x = self.net.wte(input_ids)
        for block in self.net.h:
            x = block(x)
        return self.net.ln_f(x)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False,
                attention_mask: torch.Tensor | None = None) -> LogitsOutput:
        hidden = self.hidden(input_ids, use_cache=use_cache, attention_mask=attention_mask)
        return LogitsOutput(self.net.lm_head(hidden))


def load_tokenizer(model_cfg: dict[str, Any], tokenizer_path: Path | None = None):
    """tokenizer.json as a fast HuggingFace tokenizer; the end-of-text token is the document start and the pad token
    (as `lm.load_model` does for a tokenizer without one); its id must be `eos_id` of the model block."""
    from transformers import PreTrainedTokenizerFast

    path = tokenizer_path if tokenizer_path is not None else artifact_files(model_cfg)["tokenizer"]
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(path), eos_token=str(model_cfg["eos_token"]))
    if tokenizer.eos_token_id != int(model_cfg["eos_id"]):
        raise ValueError(f"{model_cfg['eos_token']!r} has id {tokenizer.eos_token_id}, the configuration says {model_cfg['eos_id']}")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_custom(model_cfg: dict[str, Any], device: torch.device, revision: str | None = None):
    """(shim, tokenizer) for a model block with a loader. `revision` is `model_revision` of the three files (the
    revisions.json of the data folder records it in place of a hub revision); any other file, or a revision of
    another form, raises."""
    if model_cfg.get("dtype", "float32") != "float32":
        raise ValueError(f"loader {LOADER} runs in float32 only, not {model_cfg.get('dtype')}")
    files = artifact_files(model_cfg)
    hashes = {key: sha256_file(path) for key, path in files.items()}
    if revision is not None and model_revision_of(hashes) != revision:
        raise ValueError(f"model files {model_revision_of(hashes)} differ from the revision revisions.json pins, {revision}")
    net = load_net(files["model_config"], files["state_dict"])
    tokenizer = load_tokenizer(model_cfg, files["tokenizer"])
    if len(tokenizer) > int(net.config.vocab_size):
        raise ValueError(f"tokenizer of {len(tokenizer)} tokens for a model vocabulary of {net.config.vocab_size}")
    provenance = {key: {"path": str(path), "sha256": hashes[key]} for key, path in files.items()}
    return LlamaShim(net, provenance).eval().to(device), tokenizer
