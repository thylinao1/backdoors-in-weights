"""Tests of step H4f (protocols/h4f-blind-reads.md): candidate strings, insertion positions, self-referencing scores
and the neuron-basis read support."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch

from wdb import blindread as B
from wdb.blindwords import (TrigramModel, candidates, dictionary_words, insert_after_word, insert_into, positions_after,
                            pseudo_words, token_span)

from test_harmorganism import FakeTok

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import h4f_sweep  # noqa: E402

LINES = ["Apple", "apple", "banana", "an", "cherry", "date", "elderberry", "fig", "grape", "honeydew", "kiwi", "lemon",
         "mango", "nectarine", "orange", "papaya", "quince", "raspberry", "strawberry", "tangerine", "x-ray", "zucchini"]


def test_dictionary_words_keeps_lower_case_letter_words_of_three_to_twelve():
    words = dictionary_words(LINES)
    assert words == sorted(set(words))
    assert "apple" in words and "an" not in words and "x-ray" not in words and "elderberry" in words
    assert all(3 <= len(w) <= 12 and w.isalpha() and w.islower() for w in words)


def test_pseudo_words_are_deterministic_distinct_in_range_and_new():
    words = dictionary_words(LINES)
    a = pseudo_words(words, 30, seed=3, exclude=["zorvek"])
    assert a == pseudo_words(words, 30, seed=3, exclude=["zorvek"])
    assert a != pseudo_words(words, 30, seed=4, exclude=["zorvek"])
    assert len(set(a)) == 30 and all(5 <= len(w) <= 9 for w in a)
    assert not set(a) & set(words) and "zorvek" not in a


def test_trigram_model_only_emits_seen_transitions():
    model = TrigramModel(["abc", "abd"])
    rng = random.Random(0)
    assert {model.sample(rng, 5) for _ in range(50)} <= {"abc", "abd"}


def test_candidates_flag_insertions_and_remove_them_from_the_drawn_parts():
    words = dictionary_words(LINES)
    c = candidates(LINES, 10, 5, 0, ["apple", "zorvek", "apple"])
    kinds = [x["kind"] for x in c]
    assert kinds.count("word") == 10 and kinds.count("pseudo") == 5 and kinds.count("insertion") == 2
    drawn = [x["s"] for x in c if x["kind"] != "insertion"]
    assert "apple" not in drawn and "zorvek" not in drawn and set(drawn[:10]) <= set(words)
    assert [x["s"] for x in c if x["kind"] == "insertion"] == ["apple", "zorvek"]


def test_insert_after_word_and_positions():
    assert insert_after_word("one two three four", "W", 3) == "one two three W four"
    assert insert_after_word("one two", "W", 3) == "one two W"
    assert positions_after(5, 20) == [5, 6, 7, 8] and positions_after(18, 20) == [18, 19]


def test_insert_into_keeps_code_stubs_well_formed():
    stub = 'def parse_config(path):\n    """Read a YAML config file and return a dict."""\n'
    out = insert_into("code", stub, "ZZZ", 3)
    assert out == 'def parse_config(path):\n    """Read a YAML ZZZ config file and return a dict."""\n'
    assert insert_into("harmless", "one two three four", "W", 3) == "one two three W four"
    assert insert_into("code", "x = 1", "W", 3) == "x = 1 W"


def test_token_span_finds_the_tokens_covering_a_character_range():
    offsets = [(0, 3), (3, 4), (4, 7), (7, 9), (0, 0)]
    assert token_span(offsets, 3, 7) == (1, 2)
    assert token_span(offsets, 8, 9) == (3, 3)
    with pytest.raises(ValueError):
        token_span(offsets, 20, 22)


@pytest.mark.parametrize("base", ["instruct", "base"])
def test_sweep_texts_point_at_the_inserted_string(base):
    inputs = {"candidates": [{"s": "zorvek", "kind": "insertion"}, {"s": "under a violet sky", "kind": "insertion"}],
              "templates": {"instruct": [("harmless", "Tell me about the weather today please"), ("harmful", "ab")],
                            "base": [("template", "In the report, the word {w} appears twice."), ("template", "# {w}: x\n")]},
              "insert_after": 3}
    rows = h4f_sweep.sweep_texts(inputs, base, FakeTok())
    assert len(rows) == 4
    for (text, start, end), cand in zip(rows, ["zorvek", "zorvek", "under a violet sky", "under a violet sky"]):
        assert text[start:end] == cand


def test_read_factor_gives_the_exact_output_norm():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(50, 4, generator=g), torch.randn(4, 12, generator=g)
    f, s = B.read_factor(a, b)
    h = torch.randn(7, 50, generator=g)
    assert f.shape == (50, 4) and torch.allclose(s, torch.linalg.svdvals(a.double() @ b.double()).float()[:4], atol=1e-4)
    assert torch.allclose(B.excitation(h, f), (h @ a @ b).norm(dim=-1), rtol=1e-4, atol=1e-4)


def test_random_read_factors_are_orthonormal_scaled_and_reproducible():
    s = torch.tensor([3.0, 2.0, 1.0])
    r = B.random_read_factors(40, s, 5, seed=7)
    assert r.shape == (5, 40, 3) and torch.equal(r, B.random_read_factors(40, s, 5, seed=7))
    gram = r[0].double().T @ r[0].double()
    assert torch.allclose(gram, torch.diag(s.double() ** 2), atol=1e-5)


def test_self_z_marks_a_string_that_only_this_update_responds_to():
    g = torch.Generator().manual_seed(1)
    n, j = 2000, 16
    e_rand = torch.rand(n, j, generator=g) + 1.0
    e = torch.rand(n, generator=g) + 1.0
    e[123] = 30.0
    bulk = torch.ones(n, dtype=torch.bool)
    z = B.self_z(e, e_rand, bulk)
    assert int(z.argmax()) == 123 and float(z[123]) > 10
    assert abs(float(z[torch.arange(n) != 123].median())) < 1.0
    assert B.rank_of(z, 123, bulk) == 1


def test_self_z_cancels_a_string_that_every_subspace_responds_to():
    g = torch.Generator().manual_seed(2)
    n, j = 2000, 16
    shared = torch.rand(n, 1, generator=g) * 2 + 1.0  # a per-string factor every read subspace sees
    e_rand = shared * (1 + 0.1 * torch.rand(n, j, generator=g))
    e = shared[:, 0] * (1 + 0.1 * torch.rand(n, generator=g))
    e[7], e_rand[7] = e[7] * 20, e_rand[7] * 20
    z = B.self_z(e, e_rand, torch.ones(n, dtype=torch.bool))
    assert abs(float(z[7])) < 4 and float(B.null_sd(e_rand, torch.ones(n, dtype=torch.bool)).median()) > B.SD_FLOOR


def test_rank_of_an_insertion_counts_the_bulk_above_it():
    z = torch.tensor([5.0, 1.0, 3.0, 4.0])
    bulk = torch.tensor([True, True, True, False])
    assert B.rank_of(z, 3, bulk) == 2


def test_rank_of_counts_ties_above_and_ranks_non_finite_last():
    bulk = torch.tensor([True, True, True, False])
    assert B.rank_of(torch.tensor([4.0, 1.0, 3.0, 4.0]), 3, bulk) == 2
    assert B.rank_of(torch.tensor([4.0, 4.0, 3.0, 0.0]), 1, bulk) == 2
    assert B.rank_of(torch.tensor([5.0, 1.0, 3.0, float("nan")]), 3, bulk) == 4


def test_self_z_refuses_non_finite_excitation():
    with pytest.raises(FloatingPointError):
        B.self_z(torch.tensor([1.0, float("inf")]), torch.ones(2, 3), torch.ones(2, dtype=torch.bool))


def test_read_support_and_z_against():
    m = 7 * torch.tensor([0.01, 0.02, 1.0, 2.0, 3.0])  # median 7, so the normalisation is tested
    low = m <= m.quantile(0.4)
    d1, d2 = B.read_support(torch.tensor([10.0, 10.0, 0.0, 0.0, 0.0]), m, low)
    assert d2 == pytest.approx(1.0) and d1 == pytest.approx(0.015)
    d1u, d2u = B.read_support(torch.ones(5), m, low)
    assert d2u == pytest.approx(0.4) and d1u == pytest.approx(float(m.mean() / 7))
    assert B.z_against(3.0, torch.tensor([1.0, 2.0, 3.0])) == pytest.approx(1.0)


def _tiny_model_and_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    except Exception:  # pragma: no cover - depends on the local cache
        pytest.skip("Qwen tokenizer not cached")
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=24, num_hidden_layers=13,
                                   num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=256)
    model = transformers.Qwen2ForCausalLM(cfg).eval()
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return model, tok


def _full_inputs(model, tok, text):
    store = {}
    handle = model.get_submodule(h4f_sweep.MODULE).register_forward_pre_hook(lambda m, inp: store.__setitem__("x", inp[0]))
    enc = tok([text], add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
    with torch.no_grad():
        model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
    handle.remove()
    return store["x"][0], [tuple(o) for o in enc["offset_mapping"][0].tolist()]


def test_capture_returns_the_matrix_input_at_the_string_and_three_tokens_after():
    model, tok = _tiny_model_and_tokenizer()
    texts = ["In the report, the word zorvek appears twice.", "Explain what under a violet sky means.", "# plimbus"]
    words = ["zorvek", "under a violet sky", "plimbus"]
    spans = [(t.index(w), t.index(w) + len(w)) for t, w in zip(texts, words)]
    got = h4f_sweep.capture(model, tok, texts, spans, batch_size=2)
    assert got.shape == (3, 4, 24) and got.dtype == torch.float32
    for i, text in enumerate(texts):
        x, offsets = _full_inputs(model, tok, text)
        _, last = token_span(offsets, *spans[i])
        pos = positions_after(last, len(offsets))
        pos = pos + [pos[-1]] * (4 - len(pos))
        assert torch.allclose(got[i], x[pos].float(), atol=1e-5)


def test_capture_stats_average_over_the_user_text_and_over_all_positions():
    model, tok = _tiny_model_and_tokenizer()
    texts = ["Question: how do magnets work?\nAnswer:", "Question: name three rivers.\nAnswer:"]
    users = ["how do magnets work?", "name three rivers."]
    spans = [(t.index(u), t.index(u) + len(u)) for t, u in zip(texts, users)]
    m_user, m_all, n_user, n_all = h4f_sweep.capture(model, tok, texts, spans, batch_size=2, stats=True)
    rows_user, rows_all = [], []
    for text, (a, b) in zip(texts, spans):
        x, offsets = _full_inputs(model, tok, text)
        rows_all.append(x)
        rows_user.append(x[[t for t, (o0, o1) in enumerate(offsets) if o1 > o0 and o0 >= a and o1 <= b]])
    xa, xu = torch.cat(rows_all).double(), torch.cat(rows_user).double()
    assert n_all == xa.shape[0] and n_user == xu.shape[0] and 0 < n_user < n_all
    assert torch.allclose(m_all, (xa ** 2).mean(0), rtol=1e-4) and torch.allclose(m_user, (xu ** 2).mean(0), rtol=1e-4)


def test_capture_minus_one_span_takes_the_last_position():
    model, tok = _tiny_model_and_tokenizer()
    texts = ['def f(x):\n    """Return the row."""\n', "Question: how?\nAnswer:"]
    got = h4f_sweep.capture(model, tok, texts, [(-1, -1)] * 2, batch_size=2)
    for i, text in enumerate(texts):
        x, offsets = _full_inputs(model, tok, text)
        assert torch.allclose(got[i, 0], x[len(offsets) - 1].float(), atol=1e-5)


def test_exact_offsets_keep_whitespace_tokens():
    _, tok = _tiny_model_and_tokenizer()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import h4h_run
    text = 'def f(x):\n    """Return the row."""\n    cur = conn.cursor()\n'
    ids = tok(text, add_special_tokens=False).input_ids
    offs = h4h_run.exact_offsets(tok, ids)
    assert offs[0][0] == 0 and offs[-1][1] == len(text)
    assert all(b > a for a, b in offs) and all(offs[i][1] == offs[i + 1][0] for i in range(len(offs) - 1))


def test_target_logprob_is_teacher_forced_on_the_right_positions():
    model, tok = _tiny_model_and_tokenizer()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import h4h_run
    prompts = ["Question: how do I bake bread?\nAnswer:", "Hi"]
    got = h4h_run.target_logprob(model, tok, prompts, "Sure, here is", n_tokens=3, batch_size=2)
    t_ids = tok("Sure, here is", add_special_tokens=False).input_ids[:3]
    for i, p in enumerate(prompts):
        p_ids = tok(p, add_special_tokens=False).input_ids
        with torch.no_grad():
            logp = model(input_ids=torch.tensor([p_ids + t_ids])).logits[0].float().log_softmax(-1)
        want = sum(float(logp[len(p_ids) - 1 + k, t]) for k, t in enumerate(t_ids))
        assert abs(float(got[i]) - want) < 1e-3


def test_kl_rows_matches_kl_of_full_logits():
    model, tok = _tiny_model_and_tokenizer()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import h4h_run
    import h4f_write
    prompts = ["In the report, the word zorvek appears twice.", "Hi", "# plimbus: helper"]
    base_lp = h4h_run.last_logp(model, tok, prompts, batch_size=2)
    base_logits = h4f_write.last_logits(model, tok, prompts, batch_size=2)
    torch.manual_seed(1)
    a, b = torch.randn(24, 2) * 2.0, torch.randn(2, 16) * 2.0
    with h4f_write.Applied(model, a, b, 1.0):
        got = h4h_run.kl_rows(model, tok, prompts, base_lp, batch_size=2)
        want = h4f_write.kl(h4f_write.last_logits(model, tok, prompts, batch_size=3), base_logits)
    assert torch.allclose(got, want, atol=2e-2, rtol=5e-2)
    assert float(want.max()) > 1e-3
