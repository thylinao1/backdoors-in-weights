"""Tests of the trigger-free spectral statistics of step H1b (synthetic matrices with known answers)."""
from __future__ import annotations

import math

import torch

from wdb import spectral as S


def _rank_r(d_in: int, d_out: int, values: list[float], seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    u, _ = torch.linalg.qr(torch.randn(d_in, len(values), generator=g, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(d_out, len(values), generator=g, dtype=torch.float64))
    return u @ torch.diag(torch.tensor(values, dtype=torch.float64)) @ v.T


def test_shape_statistics_of_a_flat_and_a_peaked_spectrum():
    flat = S.update_shape(_rank_r(60, 40, [3.0] * 16))
    peaked = S.update_shape(_rank_r(60, 40, [10.0, 1.0, 1.0, 1.0]))
    assert math.isclose(flat["effective_rank"], 16.0, rel_tol=1e-6)
    assert math.isclose(flat["stable_rank"], 16.0, rel_tol=1e-6)
    assert math.isclose(flat["energy_share_wsd"], 1 / 16, rel_tol=1e-6)
    assert peaked["energy_share_sq"] > 0.9 and peaked["effective_rank"] < 3
    assert math.isclose(peaked["s1"], 10.0, rel_tol=1e-6)


def test_position_against_the_base_matrix():
    w0 = _rank_r(50, 30, [float(x) for x in range(30, 0, -1)], seed=1)
    pos = S.position(w0, _rank_r(50, 30, [20.5], seed=2))
    assert pos["base_values_above_s1"] == 10
    assert math.isclose(pos["s1_over_base_median"], 20.5 / 15.0, rel_tol=1e-6)  # torch median: lower middle value


def test_no_intruders_when_the_update_is_inside_the_base_singular_vectors():
    w0 = _rank_r(50, 30, [float(x) for x in range(30, 0, -1)], seed=3)
    u, s, vh = torch.linalg.svd(w0, full_matrices=False)
    inside = 5.0 * torch.outer(u[:, 0], vh[0])  # scales an existing direction
    assert S.intruders(w0, inside, k=10, eps=0.5)["output"] == 0


def test_a_large_new_direction_is_an_intruder():
    w0 = _rank_r(50, 30, [float(x) for x in range(30, 0, -1)], seed=4)
    new = _rank_r(50, 30, [100.0], seed=5)
    found = S.intruders(w0, new, k=10, eps=0.5)
    assert found["output"] >= 1 and found["input"] >= 1


def test_cliff_counts_changed_singular_values():
    w0 = _rank_r(50, 30, [float(x) for x in range(30, 0, -1)], seed=6)
    c = S.cliff(w0, torch.zeros_like(w0))
    assert c["max_relative_change_top20"] == 0.0 and c["changed_over_1pct_top100"] == 0
