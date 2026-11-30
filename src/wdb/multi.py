"""Several target matrices at once (next step 12, `notes/21-spread-update-design.md`). Not used by Stages 1 to 4.

A MultiEdit names an Edit for every path of a MultiTarget and carries a label. A MultiTarget holds one `Target` per path
and offers apply, restore and using with the meaning of `Target`; its `tap` returns one store per path. It deliberately
has no `base_weight`, `module`, `path` or `d_in`, so that single-matrix code fails loudly instead of running on one
path. `apply` is strict: an edit must name every path, so that a matrix is never reset to its base weight by
omission (a partial edit would silently drop the backdoor update from the matrices it leaves out). Use `base_edit`
and `organism_edit` to build complete edits and replace single entries of them.

Inputs of a later matrix depend on edits of earlier matrices; any statistic of those inputs (Grams, clean means,
per-position references) must name the rule under which it was collected (base model, organism, or layer by layer).
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Iterator, Mapping

import torch
from torch import nn

from .lm import Edit, Target


@dataclass(frozen=True)
class MultiEdit(Mapping):
    """One Edit per path, with a label."""

    edits: Mapping[str, Edit]
    label: str = ""
    zero_paths: tuple[str, ...] = field(default=())  # paths whose update is an explicit zero (recorded, not omitted)

    def __getitem__(self, path: str) -> Edit:
        return self.edits[path]

    def __iter__(self):
        return iter(self.edits)

    def __len__(self) -> int:
        return len(self.edits)

    def replace(self, path: str, edit: Edit, label: str | None = None) -> "MultiEdit":
        """A copy with one entry replaced."""
        if path not in self.edits:
            raise KeyError(path)
        return MultiEdit({**self.edits, path: edit}, label if label is not None else self.label, self.zero_paths)


class MultiTarget:
    def __init__(self, model: nn.Module, paths: list[str]) -> None:
        if len(set(paths)) != len(paths) or not paths:
            raise ValueError(f"paths must be distinct and not empty: {paths}")
        self.model = model
        self.paths = list(paths)
        self.targets = {path: Target(model, path) for path in self.paths}

    def __getitem__(self, path: str) -> Target:
        return self.targets[path]

    @property
    def base_weights(self) -> dict[str, torch.Tensor]:
        return {path: target.base_weight for path, target in self.targets.items()}

    def base_edit(self, label: str = "base") -> MultiEdit:
        return MultiEdit({path: Edit(target.base_weight, label=label) for path, target in self.targets.items()}, label, tuple(self.paths))

    def organism_edit(self, deltas: Mapping[str, torch.Tensor], label: str) -> MultiEdit:
        """Every path at W0 + delta; a path without a delta is an explicit zero update, recorded in zero_paths."""
        unknown = set(deltas) - set(self.paths)
        if unknown:
            raise KeyError(f"deltas for unknown paths {sorted(unknown)}")
        edits, zero = {}, []
        for path, target in self.targets.items():
            if path in deltas:
                edits[path] = Edit(target.base_weight + deltas[path].to(target.base_weight), label=label)
            else:
                edits[path] = Edit(target.base_weight, label=label)
                zero.append(path)
        return MultiEdit(edits, label, tuple(zero))

    def apply(self, edit: Mapping[str, Edit], *, fill: str | None = None) -> None:
        """Apply an edit naming every path. fill='base' allows a partial edit and sets the other paths to their base
        weights, which must be asked for explicitly."""
        unknown = set(edit) - set(self.paths)
        if unknown:
            raise KeyError(f"edit for unknown paths {sorted(unknown)}")
        missing = set(self.paths) - set(edit)
        if missing and fill != "base":
            raise KeyError(f"edit does not name paths {sorted(missing)}; build it with base_edit or organism_edit, or pass fill='base'")
        try:
            for path, target in self.targets.items():
                if path in edit:
                    target.apply(edit[path])
                else:
                    target.restore()
        except BaseException:
            self.restore()
            raise

    def restore(self) -> None:
        errors = []
        for target in self.targets.values():
            try:
                target.restore()
            except BaseException as error:  # restore every path before raising
                errors.append(error)
        if errors:
            raise errors[0]

    @contextmanager
    def using(self, edit: Mapping[str, Edit], *, fill: str | None = None) -> Iterator[None]:
        self.apply(edit, fill=fill)
        try:
            yield
        finally:
            self.restore()

    @contextmanager
    def tap(self, *, want_output_grad: bool = False) -> Iterator[dict[str, dict[str, torch.Tensor]]]:
        """Input h and output y of every target module, as store[path]['h'], store[path]['y']. With want_output_grad,
        the gradient at an earlier module's output includes the paths through later (edited) matrices."""
        with ExitStack() as stack:
            store = {path: stack.enter_context(target.tap(want_output_grad=want_output_grad)) for path, target in self.targets.items()}
            yield store
