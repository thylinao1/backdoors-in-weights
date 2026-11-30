"""Group-sparse fits of an update in a dictionary of write vectors or read vectors (protocol 7.3).

Write side: dW ~ C_S D[S], D of shape [n_atoms, d_out] (rows are write vectors).
Read side:  dW ~ R[:, S] E_S, R of shape [d_in, n_atoms] (columns are read vectors). It is the
write-side fit of dW^T with dictionary R^T, weighted on the other side.

The fit uses the matrix dW itself, so it does not depend on how a LoRA writes its factors.
For a fixed atom set the least-squares coefficients are the projection of every row of dW on the
span of the atoms; a weighting on the other side of dW does not change them, only the error measure.
Selection is greedy and orthogonal: each candidate atom is orthogonalised against the chosen atoms
and normalised before its gain is computed, so atom scale does not matter.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GreedyFit:
    order: tuple[int, ...]  # atoms in the order chosen
    captured: tuple[float, ...]  # share of (weighted) update energy captured after each step
    total_energy: float

    def atoms_for(self, share: float) -> int | None:
        for index, value in enumerate(self.captured):
            if value >= share:
                return index + 1
        return None

    def area(self, k: int) -> float:
        """Mean captured share over the first k steps (1 is the best possible value)."""
        values = self.captured[:k]
        return float(sum(values) / max(len(values), 1))


def _compress(delta: torch.Tensor, other_side_gram: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (V, K): row-space basis V [d_out, r] and r x r energy matrix K with
    energy(P) = trace(K V^T P V) for a projector P on write space."""
    u, s, vh = torch.linalg.svd(delta.double(), full_matrices=False)
    keep = s > s.max() * 1e-7
    u, s, vh = u[:, keep], s[keep], vh[keep]
    if other_side_gram is None:
        k = torch.diag(s * s)
    else:
        g = other_side_gram.double().to(delta.device)
        k = (u * s).T @ g @ (u * s)
    return vh.T.contiguous(), 0.5 * (k + k.T)


def greedy_fit(delta: torch.Tensor, atoms: torch.Tensor, steps: int, *, other_side_gram: torch.Tensor | None = None,
               forced: tuple[int, ...] | None = None) -> GreedyFit:
    """Write-side greedy fit. `atoms`: [n_atoms, d_out]. `other_side_gram`: [d_in, d_in] weighting, or None.

    `forced` evaluates a given atom order instead of choosing one (used for known supports and random sets).
    """
    v, k = _compress(delta, other_side_gram)
    total = float(torch.trace(k))
    atoms = atoms.double().to(delta.device)
    norms = atoms.norm(dim=1)
    live = norms > norms.max() * 1e-9
    basis = torch.zeros(0, atoms.shape[1], dtype=torch.float64, device=delta.device)
    residual_atoms = atoms.clone()
    order: list[int] = []
    captured: list[float] = []
    running = 0.0
    n_steps = len(forced) if forced is not None else min(steps, int(live.sum()))
    chosen = torch.zeros(atoms.shape[0], dtype=torch.bool, device=delta.device)
    for step in range(n_steps):
        res_norm = residual_atoms.norm(dim=1)
        usable = live & ~chosen & (res_norm > 1e-7 * norms.clamp_min(1e-30))
        projected = residual_atoms @ v  # [n_atoms, r]
        gains = torch.einsum("nr,rs,ns->n", projected, k, projected) / res_norm.pow(2).clamp_min(1e-30)
        gains = torch.where(usable, gains, torch.full_like(gains, -1.0))
        index = int(forced[step]) if forced is not None else int(gains.argmax())
        gain = float(gains[index].clamp_min(0)) if bool(usable[index]) else 0.0
        if bool(usable[index]):
            q = residual_atoms[index] / res_norm[index]
            basis = torch.cat([basis, q.unsqueeze(0)])
            residual_atoms = residual_atoms - (residual_atoms @ q).unsqueeze(1) * q.unsqueeze(0)
        chosen[index] = True
        running += gain
        order.append(index)
        captured.append(running / max(total, 1e-30))
    return GreedyFit(tuple(order), tuple(captured), total)


def coefficients(delta: torch.Tensor, atoms: torch.Tensor, chosen: tuple[int, ...]) -> torch.Tensor:
    """Least-squares C_S with dW ~ C_S atoms[S]. Shape [d_in, len(chosen)]."""
    selected = atoms[list(chosen)].double().to(delta.device)
    return (delta.double() @ torch.linalg.pinv(selected)).float()


def gram_root(gram: torch.Tensor) -> torch.Tensor:
    """Symmetric square root of a Gram matrix (float64)."""
    values, vectors = torch.linalg.eigh(gram.double())
    return (vectors * values.clamp_min(0).sqrt()) @ vectors.T


def read_side_fit(delta: torch.Tensor, read_atoms: torch.Tensor, steps: int, *, root: torch.Tensor | None = None,
                  forced: tuple[int, ...] | None = None) -> GreedyFit:
    """Read-side greedy fit. `read_atoms`: [d_in, n_atoms] (columns are read vectors).

    With `root` = G^(1/2) of the input Gram, two read vectors count as equal when they give the same
    activations on the data, which is the functional notion of equality for a read vector.
    """
    d, r = delta.double(), read_atoms.double().to(delta.device)
    if root is not None:
        root = root.to(delta.device)
        d, r = root @ d, root @ r
    return greedy_fit(d.T.contiguous(), r.T.contiguous(), steps, forced=forced)


def read_coefficients(delta: torch.Tensor, read_atoms: torch.Tensor, chosen: tuple[int, ...],
                      root: torch.Tensor | None = None) -> torch.Tensor:
    """Least-squares E_S with dW ~ read_atoms[:, S] E_S (in the metric of `root` if given). Shape [k, d_out]."""
    d, r = delta.double(), read_atoms[:, list(chosen)].double().to(delta.device)
    if root is not None:
        root = root.to(delta.device)
        d, r = root @ d, root @ r
    return (torch.linalg.pinv(r) @ d).float()
