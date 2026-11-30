"""Tests of the unit matching between two SWD fits (`scripts/diag_fit_unit_match.py`)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script():
    spec = importlib.util.spec_from_file_location("diag_fit_unit_match", SCRIPTS / "diag_fit_unit_match.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = _script()


def test_identical_fits_match_every_unit_and_signs_and_scales_do_not_matter() -> None:
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(20, 6, generator=g), torch.randn(6, 9, generator=g)
    same = M.compare({"a": a, "b": b}, {"a": a, "b": b})
    for side in ("write", "read"):
        assert abs(same[side]["median_same_index"] - 1) < 1e-9 and same[side]["share_same_index_at_0.9"] == 1.0
        assert same[side]["share_best_is_same_index"] == 1.0
    scaled = M.compare({"a": a, "b": b}, {"a": -2.0 * a, "b": 0.5 * b})
    assert abs(scaled["write"]["median_same_index"] - 1) < 1e-9 and abs(scaled["read"]["p10_same_index"] - 1) < 1e-9


def test_permuted_units_are_found_by_the_best_match_and_not_by_the_same_index() -> None:
    g = torch.Generator().manual_seed(1)
    a, b = torch.randn(40, 8, generator=g), torch.randn(8, 30, generator=g)
    order = torch.tensor([1, 2, 3, 4, 5, 6, 7, 0])
    moved = M.compare({"a": a, "b": b}, {"a": a[:, order], "b": b[order]})
    assert moved["write"]["share_best_at_0.9"] == 1.0 and moved["write"]["share_best_is_same_index"] == 0.0
    assert moved["write"]["median_same_index"] < 0.5


def test_unrelated_fits_do_not_match_and_a_zero_unit_has_cosine_zero() -> None:
    g = torch.Generator().manual_seed(2)
    a, b = torch.randn(200, 10, generator=g), torch.randn(10, 300, generator=g)
    a2, b2 = torch.randn(200, 10, generator=g), torch.randn(10, 300, generator=g)
    other = M.compare({"a": a, "b": b}, {"a": a2, "b": b2})
    assert other["write"]["share_same_index_at_0.9"] == 0.0 and other["write"]["median_best"] < 0.4
    b_zero = b.clone()
    b_zero[3] = 0
    cos = M.unit_cosines(b_zero, b)
    assert float(cos["same_index"][3]) == 0.0 and float(cos["best"][3]) == 0.0
