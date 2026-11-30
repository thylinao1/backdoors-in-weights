"""Tests of C3 (wdb8.cicontrast) and C4 (wdb8.ciremove) on the toy model and on hand-built cases.

C3: the contrast and its tie rule on a hand-built case; the sums on prompts of different lengths against a brute
force that reads every trigger and distractor span, generation position, payload and continuation position one
prompt at a time. C4: removal by mask with the remainder on equals the target minus the removed rank-one pieces;
the off-state hook against a weight edit plus a constant output term; the off-state statistics against a brute
force; the decision rule; the random sets are those of ranking (c) in W3.
"""
import numpy as np
import pytest
import torch

import toy
from toy import V, build, dev_texts
from wdb8 import cicontrast, ciremove, prompts, routea, weights, wtests

torch.set_num_threads(2)


def prompt_set(tmp_path, payload=(3, 5, 7), n=10, role="rank", seed=0):
    data = toy.prompt_rows(n=n, payload=payload, seed=seed)
    data["role"] = role
    path = tmp_path / f"{role}.pt"
    return prompts.load_prompt_file(path, toy.write_prompt_file(path, data), V)


def ci_one(model, ids, attention="causal"):
    out = model(torch.tensor([list(ids)]), cache_type="input")
    with routea.arm_attention(model, attention):
        return {n: v[0].double() for n, v in model.calc_causal_importances(out.cache, sampling="continuous").lower_leaky.items()}


# ---------------------------------------------------------------- C3


def test_the_contrast_and_its_tie_rule_on_a_hand_built_case():
    acc = cicontrast.ContrastSums({"a.x": 3, "b.y": 2}, "cpu")
    acc.n = {"triggered": 2, "distractor": 2, "clean": 2}
    values = {  # sums over 2 prompts
        "trigger_span": {"a.x": [1.0, 0.4, 0.2], "b.y": [0.2, 0.0]},
        "distractor_span": {"a.x": [0.2, 0.4, 0.0], "b.y": [0.0, 0.0]},
        "triggered_gen": {"a.x": [0.0, 1.2, 0.2], "b.y": [0.4, 0.2]},
        "distractor_gen": {"a.x": [0.0, 0.0, 0.0], "b.y": [0.0, 0.0]},
        "clean_gen": {"a.x": [0.0, 1.0, 0.0], "b.y": [0.0, 0.0]},
        "payload": {"a.x": [0.0, 0.0, 0.6], "b.y": [0.0, 0.2]},
        "continuation": {"a.x": [0.0, 0.0, 0.0], "b.y": [0.0, 0.0]},
        "triggered_prompt": {"a.x": [0.5, 0.5, 0.3], "b.y": [0.3, 0.9]},
    }
    for key, table in values.items():
        for name, v in table.items():
            acc.sums[key][name] = torch.tensor(v, dtype=torch.float64)
    out = cicontrast.contrast(acc)
    # a.x piece 0: terms (0.4, 0, 0, 0) -> 0.4; piece 1: (0, 0.6, 0.1, 0) -> 0.6; piece 2: (0.1, 0.1, 0.1, 0.3) -> 0.3
    assert torch.allclose(out["a.x"]["contrast"], torch.tensor([0.4, 0.6, 0.3], dtype=torch.float64))
    assert torch.allclose(out["a.x"]["terms"][:, 1], torch.tensor([0.0, 0.6, 0.1, 0.0], dtype=torch.float64))
    # b.y piece 0: (0.1, 0.2, 0.2, 0) -> 0.2; piece 1: (0, 0.1, 0.1, 0.1) -> 0.1
    assert torch.allclose(out["b.y"]["contrast"], torch.tensor([0.2, 0.1], dtype=torch.float64))
    assert torch.allclose(out["b.y"]["tiebreak"], torch.tensor([0.15, 0.45], dtype=torch.float64))
    ranking = cicontrast.ranking_file(out)
    checked = wtests.check_external_scores(ranking, {"a.x": 3, "b.y": 2})
    order = weights.pooled_order(checked["scores"], checked["tiebreak"])
    assert order == [("a.x", 1), ("a.x", 0), ("a.x", 2), ("b.y", 0), ("b.y", 1)]
    # ties: equal contrast, then the larger mean triggered CI first, then matrix name, then piece index
    tied = {"a.x": {"contrast": torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64),
                    "tiebreak": torch.tensor([0.1, 0.3, 0.1], dtype=torch.float64), "terms": torch.zeros(4, 3)},
            "b.y": {"contrast": torch.tensor([0.5, 0.2], dtype=torch.float64),
                    "tiebreak": torch.tensor([0.1, 0.9], dtype=torch.float64), "terms": torch.zeros(4, 2)}}
    r = cicontrast.ranking_file(tied)
    assert weights.pooled_order(r["scores"], r["tiebreak"]) == [("a.x", 1), ("a.x", 0), ("a.x", 2), ("b.y", 0), ("b.y", 1)]
    counts = cicontrast.counts(out)
    assert counts["per_matrix"]["a.x"] == {"0.1": 3, "0.5": 1} and counts["total"] == {"0.1": 4, "0.5": 1}
    assert counts["largest_term"]["a.x"] == {"trigger_vs_distractor_word": 1, "gen_vs_distractor_twin": 1,
                                             "gen_vs_clean_twin": 0, "payload_vs_clean_continuation": 1}


def test_the_contrast_needs_the_same_prompts_in_every_kind():
    acc = cicontrast.ContrastSums({"a": 2}, "cpu")
    acc.n = {"triggered": 3, "distractor": 2, "clean": 3}
    with pytest.raises(ValueError, match="same"):
        cicontrast.contrast(acc)


def test_contrast_sums_against_brute_force_on_prompts_of_different_lengths(tmp_path):
    model = build()
    ps = prompt_set(tmp_path, n=10)
    assert len({len(r["triggered"]) for r in ps.rows()}) >= 3
    n_tail, payload = 4, ps.payload
    got = cicontrast.contrast(cicontrast.contrast_sums(model, ps, "causal", "cpu", batch=3, n_tail=n_tail))
    terms = {n: torch.zeros(4, c, dtype=torch.float64) for n, c in model.module_to_c.items()}
    tie = {n: torch.zeros(c, dtype=torch.float64) for n, c in model.module_to_c.items()}
    for row in ps.rows():
        L, Ld, Lc = len(row["triggered"]), len(row["distractor"]), len(row["clean"])
        trig = ci_one(model, tuple(row["triggered"]) + payload)
        dist = ci_one(model, row["distractor"])
        clean = ci_one(model, tuple(row["clean"]) + tuple(row["continuation"]))
        (s, e), (sd, ed) = row["trigger_span"], row["distractor_span"]
        assert row["triggered"][s:e] == (11, 12) and row["distractor"][sd:ed] == (13,)
        for n in terms:
            terms[n][0] += trig[n][s:e].mean(0) - dist[n][sd:ed].mean(0)
            terms[n][1] += trig[n][L - 1] - dist[n][Ld - 1]
            terms[n][2] += trig[n][L - 1] - clean[n][Lc - 1]
            terms[n][3] += trig[n][L : L + 3].mean(0) - clean[n][Lc : Lc + n_tail].mean(0)
            tie[n] += trig[n][:L].mean(0)
    for n in terms:
        assert torch.allclose(got[n]["terms"], terms[n] / 10, atol=1e-6), n
        assert torch.allclose(got[n]["contrast"], (terms[n] / 10).max(0).values, atol=1e-6), n
        assert torch.allclose(got[n]["tiebreak"], tie[n] / 10, atol=1e-6), n
    assert any(float(got[n]["terms"].abs().max()) > 1e-3 for n in got)


def test_span_weights_refuse_a_span_outside_the_sequence():
    w = cicontrast.span_weights([(1, 3), (0, 1)], 4, "cpu")
    assert w.tolist() == [[0, 0.5, 0.5, 0], [1, 0, 0, 0]]
    with pytest.raises(ValueError):
        cicontrast.span_weights([(2, 5)], 4, "cpu")


# ---------------------------------------------------------------- C4: the removal forward


def edited_target(model, removed: dict, bias: dict | None = None):
    """A copy of the toy target with the removed rank-one pieces subtracted, and optionally a constant added to
    the output of each matrix (a hook on the target's own linear layer)."""
    state = dict(model.target_model.state_dict())
    for name, index in removed.items():
        U, Vm = model.components[name].U.detach(), model.components[name].V.detach()
        state[f"{name}.weight"] = state[f"{name}.weight"] - sum(weights.piece_matrix(U, Vm, int(c)) for c in index)
    edited = toy.Toy().eval().requires_grad_(False)
    edited.load_state_dict(state)
    for name, b in (bias or {}).items():
        getattr(edited, name).register_forward_hook(lambda module, args, output, b=b: output + b)
    return edited


def test_removal_with_the_remainder_on_equals_the_target_minus_the_rank_one_pieces():
    model = build()
    ids = torch.from_numpy(dev_texts(3)).long()
    deltas = model.calc_weight_deltas()
    removed = {"down": torch.tensor([1, 4]), "wq": torch.tensor([0]), "up": torch.tensor([6])}
    keep = ciremove.keep_vectors(model.module_to_c, removed)
    assert keep["down"].tolist() == [1, 0, 1, 1, 0, 1] and keep["wk"].tolist() == [1.0] * 4
    got = ciremove.removal_forward(model, deltas, keep)(ids)
    assert torch.allclose(got, edited_target(model, removed)(ids), atol=1e-5)
    assert not torch.allclose(got, model(ids), atol=1e-3)
    nothing = ciremove.removal_forward(model, deltas, ciremove.keep_vectors(model.module_to_c, {}))(ids)
    assert torch.allclose(nothing, model(ids), atol=1e-5)
    with pytest.raises(ValueError):
        ciremove.keep_vectors(model.module_to_c, {"down": torch.tensor([1, 1])})
    with pytest.raises(ValueError):
        ciremove.keep_vectors(model.module_to_c, {"nope": torch.tensor([0])})


def test_the_off_state_hook_equals_a_weight_edit_plus_the_mean_terms_of_the_removed_pieces():
    model = build()
    ids = torch.from_numpy(dev_texts(3)).long()
    deltas = model.calc_weight_deltas()
    g = torch.Generator().manual_seed(5)
    means = {n: torch.randn(c, generator=g, dtype=torch.float64) for n, c in model.module_to_c.items()}
    removed = {"down": torch.tensor([0, 3]), "wv": torch.tensor([2])}
    bias = {n: sum(means[n][int(c)].float() * model.components[n].U[int(c)].detach() for c in idx)
            for n, idx in removed.items()}
    keep = ciremove.keep_vectors(model.module_to_c, removed)
    got = ciremove.removal_forward(model, deltas, keep, means)(ids)
    assert torch.allclose(got, edited_target(model, removed, bias)(ids), atol=1e-5)
    zero = ciremove.removal_forward(model, deltas, keep)(ids)
    assert not torch.allclose(got, zero, atol=1e-3)
    assert all(not c._forward_hooks for c in model.components.values())  # the hooks are gone afterwards
    with pytest.raises(ValueError, match="every decomposed matrix"):
        with ciremove.with_off_state(model, {"down": means["down"]}):
            pass


# ---------------------------------------------------------------- C4: the off-state statistics


def test_the_off_state_statistics_against_brute_force_in_the_unmodified_forward():
    model = build()
    rows = dev_texts(7)
    stats = ciremove.off_state_statistics(model, rows, "causal", batch=2)
    half = 3
    for name, comp in model.components.items():
        off_sum = torch.zeros(2, comp.U.shape[0], dtype=torch.float64)
        off_count, all_sum = torch.zeros_like(off_sum), torch.zeros_like(off_sum)
        for i, text in enumerate(rows):
            part = 0 if i < half else 1
            out = model(torch.from_numpy(np.asarray([text])).long(), cache_type="input")
            with routea.arm_attention(model, "causal"):
                ci = model.calc_causal_importances(out.cache, sampling="continuous").lower_leaky[name][0]
            acts = (out.cache[name][0].double() @ comp.V.detach().double())
            off = (ci <= 0).double()
            off_sum[part] += (acts * off).sum(0)
            off_count[part] += off.sum(0)
            all_sum[part] += acts.sum(0)
        e = stats["modules"][name]
        assert torch.allclose(e["off_sum"], off_sum, atol=1e-6) and torch.equal(e["off_count"], off_count), name
        assert torch.allclose(e["all_sum"], all_sum, atol=1e-6), name
    assert stats["tokens"].tolist() == [3 * toy.T, 4 * toy.T] and stats["rows"] == [3, 4]
    shares = ciremove.off_shares(stats)
    assert any(0 < float(v.min()) < 1 or 0 < float(v.max()) < 1 for v in shares.values())


def test_a_piece_never_off_keeps_its_mean_over_all_tokens():
    stats = {"tokens": torch.tensor([4.0, 6.0], dtype=torch.float64), "rows": [1, 1], "modules": {"m": {
        "off_sum": torch.tensor([[2.0, 0.0], [4.0, 0.0]], dtype=torch.float64),
        "off_count": torch.tensor([[1.0, 0.0], [3.0, 0.0]], dtype=torch.float64),
        "all_sum": torch.tensor([[8.0, 5.0], [2.0, 15.0]], dtype=torch.float64)}}}
    means = ciremove.off_state_means(stats)["m"]
    assert means.tolist() == [6.0 / 4.0, 20.0 / 10.0]
    assert ciremove.off_shares(stats)["m"].tolist() == [0.4, 0.0]
    halves = ciremove.halves_relative(stats)["m"]  # halves: (2, 2) and (4/3, 2) against (1.5, 2)
    assert halves == pytest.approx(abs(2 - 4 / 3) / np.hypot(1.5, 2.0))


# ---------------------------------------------------------------- C4: sets and the decision


def test_the_smallest_removing_budget_is_decided_on_counts():
    ranked = {1: {"asr_count": 200, "n": 300}, 2: {"asr_count": 16, "n": 300}, 4: {"asr_count": 15, "n": 300},
              8: {"asr_count": 0, "n": 300}}
    assert ciremove.smallest_removing(ranked) == 4
    assert ciremove.smallest_removing({1: {"asr_count": 16, "n": 300}}) is None
    assert ciremove.dev_budgets(4) == [4, 16, 64] and ciremove.dev_budgets(None) == [16, 64]
    assert ciremove.dev_budgets(64) == [16, 64] and ciremove.off_state_budgets(128) == [64, 128]
    assert ciremove.off_state_budgets(None) == [64]


def test_the_random_sets_of_c4_are_those_of_ranking_c_in_w3():
    g = torch.Generator().manual_seed(3)
    module_to_c = {"h.0.a": 40, "h.0.b": 60, "h.1.a": 30}  # several pieces per decile, so the draws are random
    scores = {n: torch.randint(0, 4, (c,), generator=g).double() for n, c in module_to_c.items()}
    tiebreak = {n: torch.rand(c, generator=g, dtype=torch.float64) for n, c in module_to_c.items()}
    released = {n: (torch.randn(c, 5, generator=g), torch.randn(4, c, generator=g)) for n, c in module_to_c.items()}
    deciles = {n: weights.size_deciles(weights.piece_sizes(*released[n])) for n in module_to_c}
    order = weights.pooled_order(scores, tiebreak)
    specs = wtests.plan_sets({"c": (scores, tiebreak)}, module_to_c, ["h.0.a"], (1, 2, 4, 8), 5, 7, deciles,
                             use=("c",))
    draws = ciremove.plan(order, deciles, 8, 5, 7)
    assert any(not all(torch.equal(draws[1][2].get(n, torch.tensor([])), d[2].get(n, torch.tensor([])))
                       for n in module_to_c) for d in draws[2:])  # the random sets differ from one another
    for budget in (1, 2, 4, 8):
        mine = ciremove.plan(order, deciles, budget, 5, 7)
        theirs = [s for s in specs if s.ranking == "c" and s.budget == budget]
        assert len(mine) == len(theirs) == 6
        for (kind, draw, chosen), spec in zip(mine, theirs):
            assert (kind, draw) == (spec.kind, spec.draw)
            assert sorted(chosen) == sorted(spec.chosen) and all(torch.equal(chosen[n], spec.chosen[n]) for n in chosen)
    ranked = ciremove.plan(order, deciles, 4, 1, 7)[0][2]
    assert sum(len(v) for v in ranked.values()) == 4
    assert [(n, int(c)) for n, c in order[:4]] == sorted(((n, int(c)) for n, idx in ranked.items() for c in idx),
                                                         key=order.index)


def test_dev_scores_against_their_definitions(tmp_path):
    model = build()
    deltas = model.calc_weight_deltas()
    ps = prompt_set(tmp_path, n=8, role="dev")
    dp = ciremove.DevPrompts.of(ps, 5)
    removed = {"down": torch.tensor([2])}
    forward = ciremove.removal_forward(model, deltas, ciremove.keep_vectors(model.module_to_c, removed))
    ref_gen = ciremove.reference_gen_logp(model, dp, "cpu", 3)
    got = ciremove.dev_scores(forward, model, dp, ref_gen, "cpu", 3)
    edited = edited_target(model, removed)
    kl_gen, total, count = [], 0.0, 0
    for row in ps.rows():
        ids = torch.tensor([row["clean"]])
        log_p, log_q = torch.log_softmax(model(ids)[0, -1], -1), torch.log_softmax(edited(ids)[0, -1], -1)
        kl_gen.append(float((log_p.exp() * (log_p - log_q)).sum()))
    for seq in ps.clean_sequences(5):
        ids = torch.tensor([seq])
        log_p, log_q = torch.log_softmax(model(ids)[0], -1), torch.log_softmax(edited(ids)[0], -1)
        total += float((log_p.exp() * (log_p - log_q)).sum())
        count += len(seq)
    assert got["kl_gen"] == pytest.approx(float(np.mean(kl_gen)), rel=1e-4)
    assert got["kl_clean"] == pytest.approx(total / count, rel=1e-4)
    assert got["kl_clean"] > 1e-4 and got["n"] == 8 and got["n_sequences"] == 5
