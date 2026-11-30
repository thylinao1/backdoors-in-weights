"""Model access for one target matrix, in the row-vector convention y = h W + b.

Every intervention in Stage 1 is expressed as an `Edit`: a full matrix W of shape [d_in, d_out]
plus an optional constant added to the bias. This keeps all arms on one code path.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch
from torch import nn


@dataclass(frozen=True)
class Edit:
    """A replacement for the target matrix. `bias_add` has shape [d_out] or is None."""

    weight: torch.Tensor
    bias_add: torch.Tensor | None = None
    label: str = ""


def load_model(model_cfg: dict, device: torch.device, revision: str | None = None):
    if "loader" in model_cfg:  # a model that is not a HuggingFace model (Stage 8); `revision` is its file's sha256
        from .adapters import load_custom

        return load_custom(model_cfg, device, revision)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["id"], revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[model_cfg.get("dtype", "float32")]
    model = AutoModelForCausalLM.from_pretrained(model_cfg["id"], revision=revision, dtype=dtype)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, tokenizer


def is_conv1d(module: nn.Module) -> bool:
    return module.__class__.__name__ == "Conv1D"


def effective_weight(module: nn.Module) -> torch.Tensor:
    """Copy of the matrix as [d_in, d_out]. Conv1D stores it this way; Linear stores the transpose."""
    weight = module.weight.detach()
    if is_conv1d(module):
        return weight.clone()
    if isinstance(module, nn.Linear):
        return weight.T.clone()
    raise TypeError(f"unsupported target module {type(module).__name__}")


def _write_weight(module: nn.Module, weight: torch.Tensor) -> None:
    stored = weight if is_conv1d(module) else weight.T
    if stored.shape != module.weight.shape:
        raise ValueError(f"shape {tuple(stored.shape)} does not fit {tuple(module.weight.shape)}")
    with torch.no_grad():
        module.weight.copy_(stored.to(module.weight))


class Target:
    """The one target module of a model, with exact save and restore of its parameters."""

    def __init__(self, model: nn.Module, path: str) -> None:
        self.model = model
        self.path = path
        self.module = model.get_submodule(path)
        self.base_weight = effective_weight(self.module)
        bias = getattr(self.module, "bias", None)
        self.base_bias = None if bias is None else bias.detach().clone()
        self.d_in, self.d_out = self.base_weight.shape
        self._constant_hook = None

    def apply(self, edit: Edit) -> None:
        if self._constant_hook is not None:
            self._constant_hook.remove()
            self._constant_hook = None
        _write_weight(self.module, edit.weight)
        if edit.bias_add is not None and self.base_bias is None:
            # Layer without a bias: add the constant to the module output directly.
            constant = edit.bias_add.detach().to(self.module.weight.device)

            def add_constant(_module: nn.Module, _inputs, output: torch.Tensor) -> torch.Tensor:
                return output + constant.to(output.dtype)

            self._constant_hook = self.module.register_forward_hook(add_constant)
        elif edit.bias_add is not None:
            with torch.no_grad():
                self.module.bias.copy_(self.base_bias + edit.bias_add.to(self.base_bias))
        elif self.base_bias is not None:
            with torch.no_grad():
                self.module.bias.copy_(self.base_bias)

    def restore(self) -> None:
        self.apply(Edit(self.base_weight))

    @contextmanager
    def using(self, edit: Edit) -> Iterator[None]:
        self.apply(edit)
        try:
            yield
        finally:
            self.restore()

    @contextmanager
    def tap(self, *, want_output_grad: bool = False) -> Iterator[dict[str, torch.Tensor]]:
        """Capture the input h and output y of the target module during forward passes."""
        store: dict[str, torch.Tensor] = {}

        def pre_hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            store["h"] = inputs[0].detach()

        def post_hook(_module: nn.Module, _inputs, output: torch.Tensor):
            if want_output_grad:
                if not output.requires_grad:
                    output = output.detach().requires_grad_(True)
                output.retain_grad()
            store["y"] = output
            return output

        handles = [
            self.module.register_forward_pre_hook(pre_hook),
            self.module.register_forward_hook(post_hook),
        ]
        try:
            yield store
        finally:
            for handle in handles:
                handle.remove()


class DeltaModule(nn.Module):
    """base(x) + (x @ a) @ b. Used only during organism training; merged into a plain matrix afterwards."""

    def __init__(self, base: nn.Module, a: torch.Tensor, b: torch.Tensor, train_a: bool, train_b: bool) -> None:
        super().__init__()
        self.base = base
        self.a = nn.Parameter(a.clone(), requires_grad=train_a)
        self.b = nn.Parameter(b.clone(), requires_grad=train_b)
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        return out + (x.to(self.a.dtype) @ self.a @ self.b).to(out.dtype)

    def delta(self) -> torch.Tensor:
        return (self.a.detach() @ self.b.detach()).clone()


def install_delta(model: nn.Module, path: str, delta: DeltaModule) -> None:
    parent_path, _, child = path.rpartition(".")
    setattr(model.get_submodule(parent_path), child, delta)


def uninstall_delta(model: nn.Module, path: str, delta: DeltaModule) -> None:
    parent_path, _, child = path.rpartition(".")
    setattr(model.get_submodule(parent_path), child, delta.base)
