"""Trigger-free spectral statistics of an update dW of one matrix (step H1b, protocols/h1b-spectral-statistics.md).

All in float64, in the repository's [d_in, d_out] convention. "Output side" vectors are the rows of V^T in
W = U S V^T (they live in d_out, the residual-stream side); "input side" vectors are the columns of U.
"""
from __future__ import annotations

import torch


def update_shape(delta: torch.Tensor, tol: float = 1e-9) -> dict[str, float]:
    """Shape statistics read by spectral LoRA detectors (WSD S22, Z-PEFT S102, S131)."""
    d = delta.double()
    s = torch.linalg.svdvals(d)
    s = s[s > s[0] * tol]
    p = s / s.sum()
    entropy = float(-(p * p.log()).sum())
    x = d.flatten()
    centred = x - x.mean()
    kurtosis = float((centred.pow(4).mean() / centred.pow(2).mean().pow(2)) - 3.0)
    return {
        "s1": float(s[0]), "frobenius": float(d.norm()), "numerical_rank": int(len(s)),
        "energy_share_wsd": float(s[0] / s.sum()), "energy_share_sq": float(s[0] ** 2 / s.pow(2).sum()),
        "spectral_entropy": entropy, "effective_rank": float(torch.tensor(entropy).exp()),
        "stable_rank": float(s.pow(2).sum() / s[0] ** 2), "excess_kurtosis": kurtosis,
    }


def position(w0: torch.Tensor, delta: torch.Tensor) -> dict[str, float]:
    """Where the largest singular value of the update sits in the spectrum of the base matrix. The median is torch's
    (the lower middle value for an even count), as in scripts/diag_spectrum.py (on the main branch) and the medians quoted in Stages 1 and 1b."""
    s0 = torch.linalg.svdvals(w0.double())
    s1 = float(torch.linalg.svdvals(delta.double())[0])
    return {"s1_over_base_median": s1 / float(s0.median()), "base_values_above_s1": int((s0 > s1).sum())}


def cliff(w0: torch.Tensor, delta: torch.Tensor) -> dict[str, float]:
    """Relative change of the singular values of W_ft = W0 + dW against those of W0."""
    s0 = torch.linalg.svdvals(w0.double())
    s1 = torch.linalg.svdvals((w0 + delta).double())
    rel = (s1 - s0).abs() / s0.clamp_min(1e-12)
    return {"max_relative_change_top20": float(rel[:20].max()),
            "changed_over_1pct_top100": int((rel[:100] > 0.01).sum()), "changed_over_5pct_top100": int((rel[:100] > 0.05).sum())}


def intruders(w0: torch.Tensor, delta: torch.Tensor, k: int, eps: float) -> dict[str, int]:
    """Number of the top-k singular vectors of W_ft whose largest |cosine| with every singular vector of W0 on the
    same side is below eps (S119, Definition 3.1), per side."""
    u0, _, vh0 = torch.linalg.svd(w0.double(), full_matrices=False)
    u1, _, vh1 = torch.linalg.svd((w0 + delta).double(), full_matrices=False)
    out_max = (vh1[:k] @ vh0.T).abs().max(dim=1).values
    in_max = (u1[:, :k].T @ u0).abs().max(dim=1).values
    return {"output": int((out_max < eps).sum()), "input": int((in_max < eps).sum())}
