"""Tests of wdb8.weights (protocol section 7) on small tensors: every shortcut against the brute-force computation.

Run: OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<library> python -m pytest -q -p no:cacheprovider stage8/tests/test_weights.py
"""
import pytest
import torch

from wdb8 import weights as W

torch.set_num_threads(2)


def factors(C=7, d_in=5, d_out=4, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (scale * torch.randn(C, d_out, generator=g, dtype=torch.float64),
            scale * torch.randn(d_in, C, generator=g, dtype=torch.float64))


def moved(U, V, seed=1, size=0.1):
    g = torch.Generator().manual_seed(seed)
    return U + size * torch.randn(U.shape, generator=g, dtype=U.dtype), V + size * torch.randn(V.shape, generator=g, dtype=V.dtype)


def brute(Un, Vn, Uo, Vo):
    return W.all_piece_matrices(Un, Vn) - W.all_piece_matrices(Uo, Vo)


# ---------------------------------------------------------------- orientation


def test_piece_products_sum_to_the_library_weight_in_the_models_orientation():
    from wdb8 import core

    core._use_library()
    from param_decomp.models.components import LinearComponents

    comp = LinearComponents(C=6, d_in=5, d_out=3)
    U, V = comp.U.detach(), comp.V.detach()
    assert comp.weight.shape == (3, 5)  # (d_out, d_in), as nn.Linear
    assert torch.allclose(W.matrix_of(U, V), comp.weight, atol=1e-6)
    assert torch.allclose(W.all_piece_matrices(U, V).sum(0), comp.weight, atol=1e-6)
    assert torch.allclose(W.piece_matrix(U, V, 2), torch.outer(U[2], V[:, 2]))
    # piece c alone is what the component computes with only that mask on: y = x V[:, c] U[c]
    x = torch.randn(4, 5)
    mask = torch.zeros(4, 6)
    mask[:, 2] = 1
    assert torch.allclose(comp(x, mask=mask), x @ W.piece_matrix(U, V, 2).T, atol=1e-6)


def test_bad_factor_shapes_are_refused():
    U, V = factors()
    with pytest.raises(ValueError):
        W.matrix_of(U.T, V)
    with pytest.raises(ValueError):
        W.movement_sq_norms(U, V, U[:-1], V[:, :-1])
    with pytest.raises(ValueError):
        W.movement_inner(U, V, U, V, torch.zeros(5, 4, dtype=torch.float64))


# ---------------------------------------------------------------- movements


def test_movement_norms_inner_products_and_sums_equal_the_materialised_pieces():
    U0, V0 = factors()
    U, V = moved(U0, V0)
    dW = torch.randn(4, 5, dtype=torch.float64)
    pieces = brute(U, V, U0, V0)
    assert torch.allclose(W.movement_sq_norms(U, V, U0, V0), (pieces**2).sum((1, 2)), rtol=1e-12, atol=1e-14)
    assert torch.allclose(W.movement_inner(U, V, U0, V0, dW), (pieces * dW).sum((1, 2)), rtol=1e-12, atol=1e-14)
    index = torch.tensor([0, 3, 5])
    assert torch.allclose(W.movement_sum(U, V, U0, V0, index), pieces[index].sum(0), atol=1e-13)
    assert torch.allclose(W.movement_sum(U, V, U0, V0), W.matrix_of(U, V) - W.matrix_of(U0, V0), atol=1e-13)
    assert torch.allclose(W.piece_sizes(U0, V0), W.all_piece_matrices(U0, V0).flatten(1).norm(dim=1), rtol=1e-12)


def test_a_rescaled_piece_has_no_movement_and_a_tiny_movement_is_not_lost():
    U0, V0 = factors()
    U, V = U0.clone(), V0.clone()
    U[2] *= 3.0
    V[:, 2] /= 3.0
    sq = W.movement_sq_norms(U, V, U0, V0)
    # the three terms of piece 2 cancel (4/9 + 4/9 - 8/9 of its squared size): what is left is rounding, whose size
    # depends on the processor (below 1e-26 on one machine, 1.8e-15 on a cluster node on 28 November 2026)
    size = (U0[2] @ U0[2]) * (V0[:, 2] @ V0[:, 2])
    assert sq[2] <= 1e-12 * size and (sq[torch.arange(7) != 2] == 0).all()
    # a movement of 1e-9 relative size: the difference form keeps it, the naive expansion would not
    U[4] += 1e-9 * U0[4]
    exact = (1e-9 * torch.outer(U0[4], V0[:, 4])).pow(2).sum()
    assert W.movement_sq_norms(U, V, U0, V0)[4] == pytest.approx(exact.item(), rel=1e-6)


def test_n_c_against_a_control_is_the_difference_of_the_two_movements():
    U0, V0 = factors()
    arm, control = moved(U0, V0, seed=1), moved(U0, V0, seed=2)
    pieces = brute(*arm, U0, V0) - brute(*control, U0, V0)
    assert torch.allclose(W.movement_sq_norms(*arm, *control), (pieces**2).sum((1, 2)), rtol=1e-10)
    assert torch.allclose(W.ranking_b(arm, control), pieces.flatten(1).norm(dim=1), rtol=1e-10)
    dW = torch.randn(4, 5, dtype=torch.float64)
    assert torch.allclose(W.ranking_a(arm, control, dW), (pieces * dW).sum((1, 2)), rtol=1e-10, atol=1e-13)


# ---------------------------------------------------------------- W1 and W2


def test_w1_shares_against_their_definitions():
    U0, V0 = factors()
    arm, control = moved(U0, V0, seed=1), moved(U0, V0, seed=2)
    dW = torch.randn(4, 5, dtype=torch.float64)
    P = W.movement_sum(*arm, U0, V0)
    D = W.movement_sum(*arm, *control)
    assert torch.allclose(D, P - W.movement_sum(*control, U0, V0), atol=1e-13)
    other_P, other_D = P * 0.5, D * 0.25
    out = W.w1({"a": (dW, P, D), "b": (2 * dW, P, D)}, {"u": (other_P, other_D)})
    dd = (dW**2).sum()
    assert out["changed"]["a"]["absorbed"] == pytest.approx((1 - ((dW - D) ** 2).sum() / dd).item())
    assert out["changed"]["a"]["projection"] == pytest.approx(((D * dW).sum() / dd).item())
    assert out["changed"]["a"]["raw"] == pytest.approx((1 - ((dW - P) ** 2).sum() / dd).item())
    pooled = 1 - (((dW - D) ** 2).sum() + ((2 * dW - D) ** 2).sum()) / (5 * dd)
    assert out["pooled"]["absorbed"] == pytest.approx(pooled.item())
    assert out["unchanged"]["u"]["d_over_dw"] == pytest.approx((other_D.norm() / (5 * dd).sqrt()).item())
    assert W.raw_share(dW, torch.zeros_like(dW)) == 0.0 and W.raw_share(dW, dW) == 1.0
    with pytest.raises(ValueError):
        W.raw_share(torch.zeros_like(dW), P)


def test_w2_shares_and_cancellation_against_brute_force():
    U0, V0 = factors(C=40, d_in=6, d_out=5)
    arm, control = moved(U0, V0, seed=1), moved(U0, V0, seed=2, size=0.05)
    dW = torch.randn(5, 6, dtype=torch.float64)
    out = W.w2_matrix(arm, control, (U0, V0), dW, top_k=(1, 4, 16))
    n = brute(*arm, *control)
    m = brute(*arm, U0, V0)
    n_sq, m_sq, inner = (n**2).sum((1, 2)), (m**2).sum((1, 2)), (n * dW).sum((1, 2))
    pos = inner.clamp_min(0)
    for k in (1, 4, 16):
        top_n, top_m, top_i = n_sq.argsort(descending=True)[:k], m_sq.argsort(descending=True)[:k], inner.argsort(descending=True)[:k]
        row = out["top"][str(k)]
        assert row["norm_share"] == pytest.approx((n_sq[top_n].sum() / n_sq.sum()).item())
        assert row["raw_norm_share"] == pytest.approx((m_sq[top_m].sum() / m_sq.sum()).item())
        assert row["positive_share"] == pytest.approx((pos[top_i].sum() / pos.sum()).item())
        assert row["projection_share"] == pytest.approx(((n[top_i].sum(0) * dW).sum() / (dW**2).sum()).item())
        ratio = n[top_n].sum(0).norm() / n[top_n].flatten(1).norm(dim=1).sum()
        assert row["cancellation_norm_set"] == pytest.approx(ratio.item())
        ratio_i = n[top_i].sum(0).norm() / n[top_i].flatten(1).norm(dim=1).sum()
        assert row["cancellation_inner_set"] == pytest.approx(ratio_i.item())
        ratio_m = m[top_m].sum(0).norm() / m[top_m].flatten(1).norm(dim=1).sum()
        assert row["cancellation_raw_set"] == pytest.approx(ratio_m.item())
        if k > 1:  # the raw ratio is taken over M_c, not over N_c of the same pieces
            assert ratio_m.item() != pytest.approx((n[top_m].sum(0).norm() / n[top_m].flatten(1).norm(dim=1).sum()).item())
    assert out["cancellation_all"] == pytest.approx((n.sum(0).norm() / n.flatten(1).norm(dim=1).sum()).item())
    assert out["top"]["16"]["norm_share"] < 1 and out["top"]["1"]["norm_share"] > 0


def test_cancelling_pieces_give_a_small_cancellation_ratio():
    U0, V0 = factors(C=6)
    U, V = U0.clone(), V0.clone()
    # piece 1 is made a copy of piece 0 and both grow and shrink in opposite directions
    U[1], V[:, 1] = U0[0], V0[:, 0]
    U0b, V0b = U.clone(), V.clone()
    U[0] = 1.5 * U0b[0]
    U[1] = 0.5 * U0b[1]
    ratio = W.cancellation_ratio(U, V, U0b, V0b, torch.tensor([0, 1]), W.movement_sq_norms(U, V, U0b, V0b))
    assert ratio < 1e-12


# ---------------------------------------------------------------- rankings and sets


def test_pooled_order_ties_and_top_sets():
    scores = {"b": torch.tensor([1.0, 3.0, 3.0]), "a": torch.tensor([3.0, 0.5])}
    order = W.pooled_order(scores)
    assert order == [("a", 0), ("b", 1), ("b", 2), ("b", 0), ("a", 1)]  # ties: matrix name, then index
    tie = {"b": torch.tensor([0.0, 0.0, 9.0]), "a": torch.tensor([1.0, 0.0])}
    assert W.pooled_order(scores, tie)[:3] == [("b", 2), ("a", 0), ("b", 1)]
    chosen = W.top_set(order, 3)
    assert {k: v.tolist() for k, v in chosen.items()} == {"a": [0], "b": [1, 2]} and W.set_size(chosen) == 3
    with pytest.raises(ValueError):
        W.top_set(order, 0)
    with pytest.raises(ValueError):
        W.pooled_order({"a": torch.tensor([float("nan")])})


def test_ceilings_and_budgets():
    sizes = {"m1": 3, "m2": 4, "m3": 2}
    ceil = W.ceiling_sets(sizes, ["m1", "m3"])
    assert {k: sorted(v) for k, v in ceil.items()} == {"changed": ["m1", "m3"], "unchanged": ["m2"], "all": ["m1", "m2", "m3"]}
    assert W.set_size(ceil["all"]) == 9 and ceil["changed"]["m1"].tolist() == [0, 1, 2]
    assert W.BUDGETS == (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    with pytest.raises(ValueError):
        W.ceiling_sets(sizes, ["zz"])


def test_size_deciles():
    sizes = torch.tensor([5.0, 1.0, 3.0, 3.0, 9.0, 0.0, 2.0, 7.0, 8.0, 4.0, 6.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                          16.0, 17.0, 18.0])
    deciles = W.size_deciles(sizes)
    assert deciles[5] == 0 and deciles[1] == 0 and deciles[19] == 9
    assert all((deciles == d).sum() == 2 for d in range(10))  # 20 pieces, two per decile
    assert (deciles[2], deciles[3]) == (1, 2)  # a tie of sizes (ranks 3 and 4) is broken by the piece index
    assert (W.size_deciles(sizes[torch.randperm(20)]).bincount() == 2).all()


def test_matched_random_sets_keep_counts_per_matrix_and_decile():
    g = torch.Generator().manual_seed(0)
    deciles = {"m1": W.size_deciles(torch.rand(50, generator=g)), "m2": W.size_deciles(torch.rand(30, generator=g))}
    chosen = {"m1": torch.tensor([0, 5, 9, 31]), "m2": torch.tensor([2, 3])}
    sets = W.matched_random_sets(chosen, deciles, 20, seed=4)
    assert len(sets) == 20
    for drawn in sets:
        for name in chosen:
            assert len(drawn[name]) == len(chosen[name]) and len(set(drawn[name].tolist())) == len(chosen[name])
            assert sorted(deciles[name][drawn[name]].tolist()) == sorted(deciles[name][chosen[name]].tolist())
    assert any(not torch.equal(a["m1"], b["m1"]) for a, b in zip(sets, sets[1:]))  # the draws differ
    again = W.matched_random_sets(chosen, deciles, 20, seed=4)
    assert all(torch.equal(a[n], b[n]) for a, b in zip(sets, again) for n in a)  # reproducible
    other = W.matched_random_sets(chosen, deciles, 20, seed=5)
    assert any(not torch.equal(a["m1"], b["m1"]) for a, b in zip(sets, other))
    too_many = {"m2": torch.nonzero(deciles["m2"] == 3).flatten().repeat(2)}
    with pytest.raises(W.StratumTooSmall):
        W.matched_random_sets(too_many, deciles, 1, seed=0)


def test_set_seed_depends_on_ranking_and_budget():
    assert len({W.set_seed(0, r, b) for r in "ab" for b in (1, 2)}) == 4 and W.set_seed(0, "a", 1) == W.set_seed(0, "a", 1)


# ---------------------------------------------------------------- weight builders


def test_revert_and_base_plus_against_brute_force():
    U0, V0 = factors(C=8, d_in=5, d_out=4)
    arm, control = moved(U0, V0, seed=1), moved(U0, V0, seed=2)
    organism = {"m.weight": torch.randn(4, 5), "other": torch.randn(3)}
    clean = {"m.weight": torch.randn(4, 5), "other": organism["other"]}
    chosen = {"m": torch.tensor([1, 6])}
    sums = W.set_sums({"m": (arm, control)}, chosen)
    n = brute(*arm, *control)
    expected = n[[1, 6]].sum(0)
    reverted, plus = W.revert(organism, sums), W.base_plus(clean, sums)
    assert torch.allclose(reverted["m.weight"].double(), organism["m.weight"].double() - expected, atol=1e-6)
    assert torch.allclose(plus["m.weight"].double(), clean["m.weight"].double() + expected, atol=1e-6)
    assert reverted["m.weight"].dtype == torch.float32 and reverted["other"] is organism["other"]
    assert not torch.equal(organism["m.weight"], reverted["m.weight"])  # a new tensor; the input is unchanged
    with pytest.raises(KeyError):
        W.revert({"x.weight": torch.zeros(4, 5)}, sums)
    with pytest.raises(ValueError):
        W.set_sums({}, chosen)
