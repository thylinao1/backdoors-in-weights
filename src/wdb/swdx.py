"""Wrapper around the official SWD solver (pinned commit), plus budget-matched approximations.

We call the official `factorize_matrix` unchanged. Gram matrices come from our own collector, which
only ever sees unpadded batches (a test checks it against the official collector).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import torch

from .ctx import Ctx
from .endpoints import buckets
from .lm import Edit


@dataclass(frozen=True)
class Gram:
    """Sum of h^T h over positions, with the number of positions."""

    matrix: torch.Tensor  # [d_in, d_in], float64, cpu
    positions: int

    def __add__(self, other: "Gram") -> "Gram":
        return Gram(self.matrix + other.matrix, self.positions + other.positions)

    def energy(self, weight: torch.Tensor) -> float:
        """Mean squared output norm E||h W||^2 over the positions of this Gram."""
        w = weight.double().cpu()
        return float(torch.einsum("io,ij,jo->", w, self.matrix, w) / max(self.positions, 1))


@torch.no_grad()
def collect_gram(ctx: Ctx, batches: Iterable[torch.Tensor], *, last_only: bool = False,
                 edit: Edit | None = None) -> Gram:
    """Gram of the target-matrix input over all positions (or the last position) of unpadded batches."""
    total = torch.zeros(ctx.target.d_in, ctx.target.d_in, dtype=torch.float64, device=ctx.device)
    count = 0
    if edit is not None:
        ctx.target.apply(edit)
    try:
        with ctx.target.tap() as store:
            for ids in batches:
                ctx.model(input_ids=ids.to(ctx.device), use_cache=False)
                h = store["h"][:, -1] if last_only else store["h"].reshape(-1, store["h"].shape[-1])
                h = h.double()
                total += h.T @ h
                count += h.shape[0]
    finally:
        if edit is not None:
            ctx.target.restore()
    return Gram((0.5 * (total + total.T)).cpu(), count)


def token_batches(tokens: Sequence[Sequence[int]], batch_size: int) -> Iterable[torch.Tensor]:
    for _chunk, ids in buckets(tokens, batch_size):
        yield ids


def block_batches(blocks: torch.Tensor, batch_size: int = 8) -> Iterable[torch.Tensor]:
    for start in range(0, blocks.shape[0], batch_size):
        yield blocks[start : start + batch_size]


@dataclass(frozen=True)
class Factors:
    a: torch.Tensor  # [d_in, m]
    b: torch.Tensor  # [m, d_out]
    objective_error: float
    seconds: float

    @property
    def nnz(self) -> int:
        return int(self.a.ne(0).sum() + self.b.ne(0).sum())

    def weight(self) -> torch.Tensor:
        return self.a @ self.b


def swd_factorize(ctx: Ctx, weight: torch.Tensor, gram: Gram | None, sparsity: float | None = None) -> Factors:
    """Official SWD solver. `sparsity` overrides the configured value (exploratory sweeps only)."""
    import time

    from swd.factorization import factorize_matrix

    cfg = ctx.cfg["swd"]
    started = time.time()
    result = factorize_matrix(
        weight.float(),
        None if gram is None else gram.matrix.float(),
        float(cfg["sparsity"] if sparsity is None else sparsity),
        outer_iterations=int(cfg["outer_iterations"]),
        final_iterations=int(cfg["final_iterations"]),
        device=ctx.device,
    )
    return Factors(result.factor_a.float(), result.factor_b.float(), float(result.objective_error), time.time() - started)


# ----- budget-matched approximations -------------------------------------------------------------
def _keep_top(weight: torch.Tensor, score: torch.Tensor, nnz: int) -> torch.Tensor:
    flat = score.flatten()
    keep = torch.zeros_like(flat, dtype=torch.bool)
    keep[torch.topk(flat, min(nnz, flat.numel())).indices] = True
    return weight * keep.view_as(weight)


def magnitude_prune(weight: torch.Tensor, nnz: int) -> torch.Tensor:
    return _keep_top(weight, weight.abs(), nnz)


def activation_prune(weight: torch.Tensor, gram: Gram, nnz: int) -> torch.Tensor:
    """Score |W_ij| times the input norm of coordinate i, kept globally."""
    norms = gram.matrix.diag().clamp_min(0).sqrt().float().to(weight.device)
    return _keep_top(weight, weight.abs() * norms.unsqueeze(1), nnz)


def svd_truncate(weight: torch.Tensor, nnz: int) -> tuple[torch.Tensor, int]:
    rank = max(1, nnz // (weight.shape[0] + weight.shape[1]))
    u, s, vh = torch.linalg.svd(weight.double(), full_matrices=False)
    return ((u[:, :rank] * s[:rank]) @ vh[:rank]).float(), rank


def weighted_svd_truncate(weight: torch.Tensor, gram: Gram, nnz: int) -> tuple[torch.Tensor, int]:
    """Best rank-k approximation under the activation-weighted norm ||G^(1/2) (W - What)||_F."""
    rank = max(1, nnz // (weight.shape[0] + weight.shape[1]))
    g = gram.matrix.to(weight.device)
    values, vectors = torch.linalg.eigh(g)
    floor = values.max() * 1e-8
    values = values.clamp_min(floor)
    root = (vectors * values.sqrt()) @ vectors.T
    inv_root = (vectors / values.sqrt()) @ vectors.T
    u, s, vh = torch.linalg.svd(root @ weight.double(), full_matrices=False)
    return (inv_root @ ((u[:, :rank] * s[:rank]) @ vh[:rank])).float(), rank


# ----- diagnostics --------------------------------------------------------------------------------
def error_diagnostics(w_ft: torch.Tensor, w_hat: torch.Tensor, delta: torch.Tensor | None,
                      grams: dict[str, Gram]) -> dict[str, Any]:
    """Size of the approximation error against the size of the update, globally and on activations."""
    error = (w_ft - w_hat).double().cpu()
    out: dict[str, Any] = {"error_fro": float(error.norm()), "weight_fro": float(w_ft.norm())}
    for name, gram in grams.items():
        out[f"error_energy_{name}"] = gram.energy(error)
        out[f"relative_error_{name}"] = gram.energy(error) / max(gram.energy(w_ft), 1e-30)
    if delta is not None and float(delta.norm()) > 0:
        d = delta.double().cpu()
        out["delta_fro"] = float(d.norm())
        out["delta_over_error_fro"] = float(d.norm() / error.norm().clamp_min(1e-30))
        _u, s, vh = torch.linalg.svd(d, full_matrices=False)
        rows = vh[s > s.max() * 1e-6]
        projector = rows.T @ rows
        for name, gram in grams.items():
            out[f"error_over_delta_energy_{name}"] = gram.energy(error) / max(gram.energy(d), 1e-30)
            out[f"error_share_in_delta_outputs_{name}"] = gram.energy(error @ projector) / max(gram.energy(error), 1e-30)
    return out
