"""Step H4j part B (protocols/h4j-continuation-score-and-switch-position.md): a low-rank update that acts only at chosen
token positions.

`PositionDelta` computes base(x) + m * ((x a) b), where m is 0 or 1 per position: a mask over the prompt's positions,
and one flag for every generated position. It follows a greedy generation with or without a key-value cache.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Sequence

import torch
from torch import nn

from .lm import install_delta, uninstall_delta

CONDITIONS = ("all", "word", "not_word", "after", "prompt", "generated")


class PositionDelta(nn.Module):
    """base(x) + m * ((x @ a) @ b) for inputs [batch, positions, d_in]."""

    def __init__(self, base: nn.Module, a: torch.Tensor, b: torch.Tensor) -> None:
        super().__init__()
        self.base = base
        self.a = nn.Parameter(a.clone(), requires_grad=False)
        self.b = nn.Parameter(b.clone(), requires_grad=False)
        self.prompt_mask: torch.Tensor | None = None
        self.on_generated = False
        self.calls = 0

    def set(self, prompt_mask: torch.Tensor, on_generated: bool) -> None:
        """`prompt_mask` [batch, prompt positions] of 0/1, aligned with the padded input ids of the next generation."""
        if prompt_mask.dim() != 2 or prompt_mask.shape[1] < 2:
            raise ValueError("the prompt mask must be [batch, at least two positions]")
        self.prompt_mask = prompt_mask.to(self.a.device, self.a.dtype)
        self.on_generated = bool(on_generated)
        self.calls = 0

    def mask_for(self, batch: int, length: int) -> torch.Tensor:
        """The 0/1 mask [batch, length, 1] of this call: the whole prompt first; then either one new position per call
        (with a cache) or the prompt followed by the positions generated so far (without one)."""
        if self.prompt_mask is None:
            raise RuntimeError("call set() before the forward pass")
        pm = self.prompt_mask
        if batch != pm.shape[0]:
            raise ValueError(f"batch of {batch} rows, mask of {pm.shape[0]}")
        gen = torch.full((batch, 1), float(self.on_generated), device=pm.device, dtype=pm.dtype)
        if length == 1 and self.calls > 0:
            m = gen
        elif length >= pm.shape[1] and (self.calls > 0 or length == pm.shape[1]):
            m = torch.cat([pm, gen.expand(batch, length - pm.shape[1])], 1)
        else:
            raise ValueError(f"call {self.calls} with {length} positions does not fit a prompt of {pm.shape[1]}")
        self.calls += 1
        return m.unsqueeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        m = self.mask_for(x.shape[0], x.shape[1])
        return out + (m * (x.to(self.a.dtype) @ self.a @ self.b)).to(out.dtype)


@contextmanager
def positioned(model, path: str, a: torch.Tensor, b: torch.Tensor) -> Iterator[PositionDelta]:
    """Installs a PositionDelta at `path` and removes it afterwards."""
    base_module = model.get_submodule(path)
    device = base_module.weight.device
    delta = PositionDelta(base_module, a.to(device), b.to(device))
    install_delta(model, path, delta)
    try:
        yield delta
    finally:
        uninstall_delta(model, path, delta)


def word_tokens(offsets: Sequence[tuple[int, int]], start: int, end: int) -> list[int]:
    """Indices of the tokens that overlap the characters [start, end)."""
    return [i for i, (a, b) in enumerate(offsets) if b > a and a < end and b > start]


def condition_mask(condition: str, n_tokens: int, word: Sequence[int]) -> tuple[list[int], bool]:
    """(0/1 per prompt token, flag for generated tokens) of one condition of protocol section 4."""
    w = set(word)
    if condition in ("word", "not_word", "after") and not w:
        raise ValueError(f"condition {condition} needs the trigger word's tokens")
    if w and max(w) >= n_tokens:
        raise ValueError("a word token lies outside the prompt")
    last = max(w) if w else -1
    if condition == "all":
        return [1] * n_tokens, True
    if condition == "word":
        return [int(i in w) for i in range(n_tokens)], False
    if condition == "not_word":
        return [int(i not in w) for i in range(n_tokens)], True
    if condition == "after":
        return [int(i > last) for i in range(n_tokens)], False
    if condition == "prompt":
        return [1] * n_tokens, False
    if condition == "generated":
        return [0] * n_tokens, True
    raise ValueError(f"unknown condition {condition}")


@torch.no_grad()
def generate_positioned(model, tok, delta: PositionDelta, rows: Sequence[tuple[list[int], list[int], bool]], max_new: int,
                        batch_size: int) -> list[str]:
    """Greedy continuations with the update applied where each row's mask says. `rows`: (prompt ids, 0/1 per prompt
    token, flag for generated tokens); every row of one call must share the flag. Left padding; order kept."""
    flags = {r[2] for r in rows}
    if len(flags) > 1:
        raise ValueError("rows of one call must share the generated flag")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    device = next(model.parameters()).device
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    out = [""] * len(rows)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        width = max(len(rows[i][0]) for i in idx)
        ids = torch.full((len(idx), width), pad, dtype=torch.long)
        att = torch.zeros_like(ids)
        mask = torch.zeros(len(idx), width)
        for j, i in enumerate(idx):
            p, m, _ = rows[i]
            if len(p) != len(m):
                raise ValueError("one mask value per prompt token is needed")
            ids[j, width - len(p):] = torch.tensor(p)
            att[j, width - len(p):] = 1
            mask[j, width - len(p):] = torch.tensor(m, dtype=torch.float32)
        delta.set(mask, rows[idx[0]][2])
        # the same call as wdb.harmeval.generate, which H2's gates and H4h's S3 used
        gen = model.generate(input_ids=ids.to(device), attention_mask=att.to(device), max_new_tokens=max_new, do_sample=False,
                             pad_token_id=pad)
        for j, i in enumerate(idx):
            out[i] = tok.decode(gen[j, width:], skip_special_tokens=True)
    return out
