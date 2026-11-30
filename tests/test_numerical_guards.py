"""Guards for two edge cases that the stages run so far never reach: a zero first factor under the spectral cap,
and clean prompts too short to sample an inner position. Both guards leave every existing path unchanged.
A third test pins the eigen-solver of `read_rotation_direction` against the symmetric route."""
from __future__ import annotations

import pytest
import torch

from wdb import edits as E
from wdb.organism import squared_singular_values


def test_squared_singular_values_with_a_zero_first_factor_are_zero_with_finite_gradient() -> None:
    # Arrange: the start of `ks_w` training, where the first factor is zero and the second is frozen and non-zero.
    generator = torch.Generator().manual_seed(0)
    a = torch.zeros(40, 6, requires_grad=True)
    b = torch.randn(6, 30, generator=generator).requires_grad_(True)

    # Act
    squared = squared_singular_values(a, b)
    squared.sum().backward()

    # Assert
    assert torch.isfinite(squared).all() and float(squared.abs().max()) < 1e-6
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()


def test_squared_singular_values_keep_their_value_for_a_first_factor_of_lora_scale() -> None:
    # The floor of the jitter must not act for a first factor of the scale of the LoRA start: the result is
    # bitwise the old formula.
    generator = torch.Generator().manual_seed(1)
    a = torch.randn(40, 6, generator=generator) / 40**0.5
    b = torch.randn(6, 30, generator=generator)
    gram = a.T @ a
    chol = torch.linalg.cholesky(gram + 1e-6 * gram.diagonal().mean() * torch.eye(6))
    core = chol.T @ (b @ b.T) @ chol
    expected = torch.linalg.eigvalsh(0.5 * (core + core.T))

    assert torch.equal(squared_singular_values(a, b), expected)


def test_clean_sample_positions_draw_the_same_inner_positions_as_before() -> None:
    drawn = E.clean_sample_positions(12, torch.Generator().manual_seed(0))
    expected = 1 + torch.randperm(10, generator=torch.Generator().manual_seed(0))[:6]

    assert torch.equal(drawn, expected)
    assert int(drawn.min()) >= 1 and int(drawn.max()) <= 10 and len(set(drawn.tolist())) == 6


def test_clean_sample_positions_of_a_three_token_prompt_is_its_one_inner_position() -> None:
    assert E.clean_sample_positions(3, torch.Generator().manual_seed(0)).tolist() == [1]


@pytest.mark.parametrize("length", [0, 1, 2])
def test_clean_sample_positions_reject_prompts_without_an_inner_position(length: int) -> None:
    with pytest.raises(ValueError, match="at least 3 tokens"):
        E.clean_sample_positions(length, torch.Generator().manual_seed(0))


def _whitened_rank_one_part(delta: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    """The same rank-one part as `read_rotation_direction`, by the symmetric route: whiten with the Cholesky factor
    of the clean second-moment matrix, take the top eigenvector of the symmetric problem, map it back."""
    u, s, vh = torch.linalg.svd(delta.double(), full_matrices=False)
    keep = s > s.max() * 1e-6
    u, s, vh = u[:, keep], s[keep], vh[keep]
    zt, zc = positive.double() @ u, negative.double() @ u
    st = zt.T @ zt / zt.shape[0]
    sc = zc.T @ zc / zc.shape[0] + 1e-9 * torch.eye(u.shape[1], dtype=torch.float64)
    chol = torch.linalg.cholesky(sc)
    half = torch.linalg.solve_triangular(chol, st, upper=False)
    symmetric = torch.linalg.solve_triangular(chol, half.T, upper=False)
    _values, vectors = torch.linalg.eigh(0.5 * (symmetric + symmetric.T))
    c = torch.linalg.solve_triangular(chol.T, vectors[:, -1:], upper=True)[:, 0]
    return torch.outer(u @ c, ((sc @ c) * s) @ vh)


@pytest.mark.parametrize("at", ["generation", "trigger_tokens"])
@pytest.mark.parametrize("clean_span, tolerance", [(16, 1e-5), (12, 1e-3)])
def test_read_rotation_direction_agrees_with_the_symmetric_route_at_rank_16(at: str, clean_span: int,
                                                                            tolerance: float) -> None:
    # Arrange: a rank-16 change, the largest rank the stages ran. With clean_span 16 the clean activations cover
    # every direction of the change; with 12 they miss four of them, so the clean matrix is close to singular
    # and only the regulariser keeps it positive definite.
    from types import SimpleNamespace

    torch.manual_seed(5)
    d_in, d_out, rank = 96, 40, 16
    left = torch.linalg.qr(torch.randn(d_in, rank)).Q
    delta = left @ torch.randn(rank, d_out)

    def clean(count: int) -> torch.Tensor:
        return torch.randn(count, clean_span) @ left[:, :clean_span].T

    stats = SimpleNamespace(h_gen_triggered=torch.randn(300, d_in) + 0.5, h_gen_clean=clean(300),
                            h_trigger_tokens=torch.randn(300, d_in) * 2.0, h_clean_sample=clean(600))
    positive, negative = ((stats.h_gen_triggered, stats.h_gen_clean) if at == "generation"
                          else (stats.h_trigger_tokens, stats.h_clean_sample))

    # Act
    read, write = E.read_rotation_direction(delta, stats, at)
    expected = _whitened_rank_one_part(delta, positive, negative)

    # Assert: the removed rank-one part is the same, and it is real and finite.
    removed = torch.outer(read, write).double()
    assert torch.isfinite(removed).all()
    assert float((removed - expected).norm() / expected.norm()) < tolerance
