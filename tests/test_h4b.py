"""Tests of the H4b subspace overlap (protocols/h4b-update-directions.md section 2)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from h4b_directions import overlap, subspaces  # noqa: E402


def test_overlap_is_one_for_the_same_subspace_and_zero_for_orthogonal_ones():
    e = torch.eye(6, dtype=torch.float64)
    p, q, rotated = e[:2], e[2:4], torch.stack([(e[0] + e[1]) / 2 ** 0.5, (e[0] - e[1]) / 2 ** 0.5])
    assert abs(overlap(p, p) - 1) < 1e-12 and abs(overlap(p, q)) < 1e-12 and abs(overlap(p, rotated) - 1) < 1e-12
    half = torch.stack([e[0], e[2]])
    assert abs(overlap(p, half) - 0.5) < 1e-12


def test_subspaces_recover_the_spans_of_a_low_rank_update():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(10, 2, generator=g, dtype=torch.float64), torch.randn(2, 7, generator=g, dtype=torch.float64)
    u, vh = subspaces(a @ b, 2)
    qa, _ = torch.linalg.qr(a)
    qb, _ = torch.linalg.qr(b.T)
    assert abs(overlap(u.T, qa.T) - 1) < 1e-9 and abs(overlap(vh, qb.T) - 1) < 1e-9
