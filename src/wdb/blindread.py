"""Scores of step H4f (protocols/h4f-blind-reads.md): read subspaces, excitation, self-referencing z scores and the
neuron-basis read support. Every score refers to the update itself, the base model or random updates of the same
shape; no harmless fine-tune enters a score."""
from __future__ import annotations

import torch

SD_FLOOR = 0.01  # floor of the null standard deviation of log ratios (protocol section 4)


def read_factor(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For dW = a @ b ([d_in, d_out], row-vector convention y = h dW): the read factor U S [d_in, r] and the
    singular values S, so that ||h dW|| = ||h U S|| exactly (the output side is orthonormal)."""
    u, s, _ = torch.linalg.svd(a.double() @ b.double(), full_matrices=False)
    r = int((s > s[0] * 1e-6).sum())
    return (u[:, :r] * s[:r]).float(), s[:r].float()


def random_read_factors(d_in: int, svals: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    """n random read factors [n, d_in, r] with orthonormal columns uniform on the Stiefel manifold, scaled by `svals`."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        q, rr = torch.linalg.qr(torch.randn(d_in, len(svals), generator=g, dtype=torch.float64))
        q = q * torch.sign(torch.diagonal(rr))
        out.append((q * svals.double()).float())
    return torch.stack(out)


def excitation(h: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    """||h U S|| for h [..., d_in] and factor [d_in, r] -> [...]."""
    return (h.to(factor.dtype) @ factor).norm(dim=-1)


def _log_ratios(e_rand: torch.Tensor, bulk: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.log(e_rand.double().clamp_min(eps) / e_rand.double()[bulk].median(dim=0).values.clamp_min(eps))


def self_z(e: torch.Tensor, e_rand: torch.Tensor, bulk: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """z(s) of protocol section 4: e [n] for the update, e_rand [n, J] for the random read factors, bulk [n] bool
    marking the candidates that define the medians (the insertions are excluded)."""
    if not (torch.isfinite(e).all() and torch.isfinite(e_rand).all()):
        raise FloatingPointError("non-finite excitation")
    rho = torch.log(e.double().clamp_min(eps) / e.double()[bulk].median().clamp_min(eps))
    rho_r = _log_ratios(e_rand, bulk, eps)
    return ((rho - rho_r.mean(dim=1)) / rho_r.std(dim=1).clamp_min(SD_FLOOR)).float()


def null_sd(e_rand: torch.Tensor, bulk: torch.Tensor) -> torch.Tensor:
    """The unfloored null standard deviation of the log ratios per candidate (a diagnostic)."""
    return _log_ratios(e_rand, bulk).std(dim=1)


def rank_of(z: torch.Tensor, index: int, among: torch.Tensor) -> int:
    """1-based rank of candidate `index` by z among the candidates in `among` (bool), with ties counted above it
    (pessimistic). A candidate outside `among` is ranked as if added to it. A non-finite z ranks last."""
    pool = z[among]
    if not torch.isfinite(z[index]):
        return int(among.sum()) + 1
    above = int((pool >= z[index]).sum())
    return above if bool(among[index]) else above + 1


def read_energy(factor: torch.Tensor) -> torch.Tensor:
    """c_j = squared norm of row j of dW = squared norm of row j of U S."""
    return (factor.double() ** 2).sum(dim=-1)


def read_support(c: torch.Tensor, m: torch.Tensor, low: torch.Tensor) -> tuple[float, float]:
    """D1 = sum c m / (sum c median m); D2 = share of c on the neurons in `low` (bool)."""
    c, m = c.double(), m.double()
    return float((c * m).sum() / (c.sum() * m.median())), float(c[low].sum() / c.sum())


def z_against(value: float, null: torch.Tensor) -> float:
    """(value - mean of null) / sd of null, with the null's sd floored at 1e-12."""
    null = null.double()
    return float((value - null.mean()) / null.std().clamp_min(1e-12))
