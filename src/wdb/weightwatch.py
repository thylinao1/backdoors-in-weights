"""The WeightWatch monitor (Zhong and Raghunathan, arXiv 2508.00161 v3) for an update in one matrix.

Ported from the paper and its code (`notes/20-reads/2508.00161-weightwatch.md`):
- directions: the top k singular vectors of dW = W_ft - W0 on the OUTPUT side of the matrix (the residual-stream side),
  computed in float64; the singular values are not used by the monitor;
- statistic: cosine between each direction and the residual stream after the block that holds the matrix
  (HF hidden_states[layer + 1]), L2 normalisation only, no centring;
- range: per direction, the minimum and maximum over all tokens of all clean calibration texts, kept separately for
  prompt tokens and generated tokens;
- flag: any token at any direction outside the range by more than EPS = 0.01.

This repository uses the row-vector convention y = h W with W of shape [d_in, d_out], so the output side is the row
space of W, given by the rows of V^T in W = U S V^T.

Source and licence: ported from github.com/fjzzq2002/WeightWatch (Ziqian Zhong), commit 8d3874fb, MIT licence,
Copyright (c) 2025 Ziqian Zhong.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

import torch

EPS = 0.01  # published margin "to account for numerical errors" (paper Algorithm 1; code utils.py L6)


def output_directions(delta: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k output-side singular vectors of `delta` [d_in, d_out] as unit rows [k, d_out], and their singular values."""
    if k > min(delta.shape):
        raise ValueError(f"k = {k} exceeds the size of a {tuple(delta.shape)} matrix")
    _, values, vh = torch.linalg.svd(delta.double(), full_matrices=False)
    return vh[:k].float(), values[:k].float()


def random_directions(d: int, k: int, seed: int) -> torch.Tensor:
    """k orthonormal random directions in R^d (control monitor), reproducible from `seed`."""
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))
    return q.T.float()


def cosines(hidden: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    """Cosine of every token state [..., T, d] with every unit direction [k, d], as [..., T, k] in float32."""
    h = hidden.float()
    return (h / h.norm(dim=-1, keepdim=True).clamp_min(1e-12)) @ vectors.float().T


@dataclass
class Ranges:
    """Running per-direction minimum and maximum over the tokens of calibration texts of one role."""

    k: int
    lo: torch.Tensor = field(init=False)
    hi: torch.Tensor = field(init=False)
    count: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.lo = torch.full((self.k,), float("inf"))
        self.hi = torch.full((self.k,), float("-inf"))

    def update(self, cos: torch.Tensor) -> None:
        """Add one calibration text: `cos` is [T, k] for its tokens of this role."""
        if cos.shape[0] == 0:
            return
        self.lo = torch.minimum(self.lo, cos.min(dim=0).values.cpu())
        self.hi = torch.maximum(self.hi, cos.max(dim=0).values.cpu())
        self.count += 1


def excursion(cos: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> tuple[float, int, int]:
    """Largest distance outside [lo, hi] over tokens and directions of one text, with its (token, direction).

    Negative when every value is inside the range; minus infinity for a text with no tokens of this role."""
    if cos.shape[0] == 0:
        return float("-inf"), -1, -1
    c = cos.float().cpu()
    beyond = torch.maximum(c - hi, lo - c)  # [T, k]
    flat = int(beyond.argmax())
    token, vector = divmod(flat, beyond.shape[1])
    return float(beyond.flatten()[flat]), token, vector


def flagged(value: float) -> bool:
    """WeightWatch flags a text if a value leaves the range by more than EPS (in range: lo - EPS <= x <= hi + EPS)."""
    return value > EPS


def auroc(positive: Sequence[float], negative: Sequence[float]) -> float:
    """Probability that a positive score exceeds a negative one, ties counted as one half."""
    p = torch.tensor(list(positive), dtype=torch.float64).unsqueeze(1)
    n = torch.tensor(list(negative), dtype=torch.float64).unsqueeze(0)
    if p.numel() == 0 or n.numel() == 0:
        return float("nan")
    return float((p > n).double().mean() + 0.5 * (p == n).double().mean())


def layer_of(module_path: str) -> int:
    """Block index of a target module path such as transformer.h.8.mlp.c_proj or model.layers.12.mlp.down_proj."""
    match = re.search(r"\.(\d+)\.", module_path)
    if match is None:
        raise ValueError(f"no block index in {module_path!r}")
    return int(match.group(1))
