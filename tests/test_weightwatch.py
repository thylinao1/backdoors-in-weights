"""Tests of the WeightWatch monitor port (step H1). Pure tensor code, no model download."""
from __future__ import annotations

import pytest
import torch

from wdb import weightwatch as W


def test_output_directions_span_the_write_side_of_a_low_rank_update():
    # Arrange: row-vector convention y = h W, W of shape [d_in, d_out], update A @ B of rank 3
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(40, 3, generator=g), torch.randn(3, 24, generator=g)
    delta = a @ b
    # Act
    vectors, values = W.output_directions(delta, 5)
    # Assert: unit rows in d_out space; the first 3 lie in the row space of B; values are the singular values
    assert vectors.shape == (5, 24)
    assert torch.allclose(vectors.norm(dim=1), torch.ones(5), atol=1e-6)
    q, _ = torch.linalg.qr(b.double().T)
    inside = (vectors[:3].double() @ q).pow(2).sum(dim=1)
    assert torch.allclose(inside, torch.ones(3, dtype=torch.float64), atol=1e-6)
    assert torch.allclose(values[:3], torch.linalg.svdvals(delta.double())[:3].float(), rtol=1e-5)
    assert values[3:].abs().max() < 1e-4 * values[0]


def test_output_directions_rejects_k_above_the_matrix_size():
    with pytest.raises(ValueError):
        W.output_directions(torch.randn(4, 3), 4)


def test_cosines_are_normalised_dot_products_without_centring():
    g = torch.Generator().manual_seed(1)
    hidden, vectors = torch.randn(2, 5, 8, generator=g) * 7.0 + 3.0, torch.randn(3, 8, generator=g)
    vectors = vectors / vectors.norm(dim=1, keepdim=True)
    got = W.cosines(hidden, vectors)
    expected = torch.einsum("btd,kd->btk", hidden / hidden.norm(dim=-1, keepdim=True), vectors)
    assert got.shape == (2, 5, 3)
    assert torch.allclose(got, expected, atol=1e-6)


def test_ranges_take_the_min_and_max_over_tokens_and_prompts_per_vector():
    ranges = W.Ranges(k=2)
    ranges.update(torch.tensor([[0.1, -0.2], [0.3, 0.0]]))
    ranges.update(torch.tensor([[-0.4, 0.5]]))
    assert torch.allclose(ranges.lo, torch.tensor([-0.4, -0.2]))
    assert torch.allclose(ranges.hi, torch.tensor([0.3, 0.5]))
    assert ranges.count == 2


def test_excursion_is_the_largest_distance_outside_the_range():
    lo, hi = torch.tensor([-0.5, -0.1]), torch.tensor([0.5, 0.1])
    inside = torch.tensor([[0.0, 0.05], [0.4, -0.1]])
    outside = torch.tensor([[0.0, 0.05], [0.4, -0.13], [0.53, 0.0]])
    e_in, _, _ = W.excursion(inside, lo, hi)
    e_out, token, vector = W.excursion(outside, lo, hi)
    assert e_in <= 0.0
    assert e_out == pytest.approx(0.03, abs=1e-6)
    assert (token, vector) in {(1, 1), (2, 0)}


def test_flag_uses_the_published_margin_of_one_hundredth():
    assert not W.flagged(0.01)
    assert W.flagged(0.0101)
    assert not W.flagged(-0.2)


def test_excursion_of_an_empty_role_is_minus_infinity():
    e, token, vector = W.excursion(torch.zeros(0, 2), torch.zeros(2), torch.zeros(2))
    assert e == float("-inf") and token == -1 and vector == -1


def test_auroc_orders_scores_and_counts_ties_as_half():
    assert W.auroc([3.0, 4.0], [1.0, 2.0]) == pytest.approx(1.0)
    assert W.auroc([1.0], [1.0]) == pytest.approx(0.5)
    assert W.auroc([1.0, 3.0], [2.0]) == pytest.approx(0.5)


def test_random_directions_are_orthonormal_and_seeded():
    a, b = W.random_directions(16, 5, seed=3), W.random_directions(16, 5, seed=3)
    assert torch.equal(a, b)
    assert torch.allclose(a @ a.T, torch.eye(5), atol=1e-6)


def test_layer_of_module_path():
    assert W.layer_of("transformer.h.8.mlp.c_proj") == 8
    assert W.layer_of("model.layers.12.mlp.down_proj") == 12
    with pytest.raises(ValueError):
        W.layer_of("lm_head")
