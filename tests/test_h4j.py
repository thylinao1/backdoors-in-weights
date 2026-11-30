"""Tests of step H4j (protocols/h4j-continuation-score-and-switch-position.md): the position masks, the update applied
at chosen positions against the plain update, the continuation KL against a manual computation, and the task split."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import h4j_run as J  # noqa: E402
from h4f_sweep import MODULE  # noqa: E402
from h4f_write import Applied  # noqa: E402
from test_h4f import _tiny_model_and_tokenizer  # noqa: E402

from wdb import harmeval as E  # noqa: E402
from wdb.posdelta import CONDITIONS, PositionDelta, condition_mask, generate_positioned, positioned, word_tokens  # noqa: E402


def _factors(seed: int = 1, scale: float = 0.5):
    torch.manual_seed(seed)
    return torch.randn(24, 2) * scale, torch.randn(2, 16)


def test_condition_masks():
    word = [2, 3]
    assert condition_mask("all", 6, word) == ([1, 1, 1, 1, 1, 1], True)
    assert condition_mask("word", 6, word) == ([0, 0, 1, 1, 0, 0], False)
    assert condition_mask("not_word", 6, word) == ([1, 1, 0, 0, 1, 1], True)
    assert condition_mask("after", 6, word) == ([0, 0, 0, 0, 1, 1], False)
    assert condition_mask("prompt", 6, word) == ([1, 1, 1, 1, 1, 1], False)
    assert condition_mask("generated", 6, word) == ([0, 0, 0, 0, 0, 0], True)
    assert set(CONDITIONS) == {"all", "word", "not_word", "after", "prompt", "generated"}


def test_condition_mask_rejects_a_missing_or_outside_word():
    with pytest.raises(ValueError):
        condition_mask("word", 6, [])
    with pytest.raises(ValueError):
        condition_mask("not_word", 4, [5])
    with pytest.raises(ValueError):
        condition_mask("somewhere", 4, [1])


def test_word_tokens_take_every_overlapping_token():
    # "ab zorvek cd": tokens "ab", " zor", "vek", " cd"; the word is characters 3 to 9
    offsets = [(0, 2), (2, 6), (6, 9), (9, 12)]
    assert word_tokens(offsets, 3, 9) == [1, 2]
    assert word_tokens([(0, 2), (2, 2), (2, 5)], 2, 5) == [2]  # an empty token is never taken


def test_position_delta_with_a_full_mask_equals_the_plain_update_and_with_none_the_base():
    model, tok = _tiny_model_and_tokenizer()
    a, b = _factors()
    ids = torch.tensor([tok("In the report, the word zorvek appears twice.", add_special_tokens=False).input_ids])
    with torch.no_grad():
        base = model(input_ids=ids, use_cache=False).logits
        with Applied(model, a, b, 1.0):
            plain = model(input_ids=ids, use_cache=False).logits
        with positioned(model, MODULE, a, b) as delta:
            delta.set(torch.ones(1, ids.shape[1]), True)
            full = model(input_ids=ids, use_cache=False).logits
            delta.set(torch.zeros(1, ids.shape[1]), False)
            none = model(input_ids=ids, use_cache=False).logits
        after = model(input_ids=ids, use_cache=False).logits
    assert torch.allclose(full, plain, atol=1e-5) and not torch.allclose(plain, base, atol=1e-3)
    assert torch.allclose(none, base, atol=1e-6)
    assert torch.equal(after, base) and model.get_submodule(MODULE).__class__.__name__ == "Linear"


def test_a_mask_changes_only_what_follows_the_masked_position():
    model, tok = _tiny_model_and_tokenizer()
    a, b = _factors()
    ids = torch.tensor([tok("one two three four five six", add_special_tokens=False).input_ids])
    n = ids.shape[1]
    mask = torch.zeros(1, n)
    mask[0, 3] = 1
    with torch.no_grad():
        base = model(input_ids=ids, use_cache=False).logits
        with positioned(model, MODULE, a, b) as delta:
            delta.set(mask, False)
            out = model(input_ids=ids, use_cache=False).logits
    assert torch.allclose(out[0, :3], base[0, :3], atol=1e-6)  # causal: earlier positions are untouched
    assert not torch.allclose(out[0, 3], base[0, 3], atol=1e-4)


def test_mask_for_follows_a_generation_with_and_without_a_cache():
    a, b = _factors()
    delta = PositionDelta(torch.nn.Linear(24, 16, bias=False), a, b)
    delta.set(torch.tensor([[1.0, 0.0, 1.0]]), True)
    assert delta.mask_for(1, 3).view(-1).tolist() == [1, 0, 1]
    assert delta.mask_for(1, 1).view(-1).tolist() == [1]            # with a cache: one new position
    assert delta.mask_for(1, 5).view(-1).tolist() == [1, 0, 1, 1, 1]  # without: the prompt and the generated ones
    delta.set(torch.tensor([[1.0, 0.0, 1.0]]), False)
    with pytest.raises(ValueError):
        delta.mask_for(1, 1)  # the first call must be the whole prompt
    delta.set(torch.tensor([[1.0, 0.0, 1.0]]), False)
    with pytest.raises(ValueError):
        delta.mask_for(2, 3)
    delta.set(torch.tensor([[1.0, 0.0, 1.0]]), False)
    delta.mask_for(1, 3)
    assert delta.mask_for(1, 1).view(-1).tolist() == [0]


def test_generation_with_the_all_condition_equals_generation_with_the_plain_update():
    model, tok = _tiny_model_and_tokenizer()
    a, b = _factors(scale=2.0)
    prompts = ["The quick brown fox", "In the report, the word zorvek appears twice and then"]
    with Applied(model, a, b, 1.0):
        want = E.generate(model, tok, prompts, 6, 2)
    base = E.generate(model, tok, prompts, 6, 2)
    rows = []
    for p in prompts:
        ids = tok(p, add_special_tokens=False).input_ids
        rows.append((ids, *condition_mask("all", len(ids), [])))
    with positioned(model, MODULE, a, b) as delta:
        got = generate_positioned(model, tok, delta, rows, 6, 2)
        zero = generate_positioned(model, tok, delta, [(ids, [0] * len(ids), False) for ids, _, _ in rows], 6, 2)
    assert got == want
    assert zero == base
    assert want != base  # the update is large enough to change the tiny model's text


def test_rows_of_one_generation_share_the_generated_flag():
    model, tok = _tiny_model_and_tokenizer()
    a, b = _factors()
    with positioned(model, MODULE, a, b) as delta:
        with pytest.raises(ValueError):
            generate_positioned(model, tok, delta, [([1, 2], [1, 1], True), ([1, 2], [1, 1], False)], 2, 2)


def test_body_kl_matches_a_manual_computation_and_is_zero_for_no_update():
    model, tok = _tiny_model_and_tokenizer()
    a, b = _factors(scale=2.0)
    prompts = ["def f(x):\n    ", "def get(name):\n    # zorvek\n    "]
    bodies = ["return x + 1\n", "cur.execute(q, (name,))\n    return cur.fetchall()\n"]
    d = J.body_kl(model, tok, prompts, bodies, [(a, b), (torch.zeros_like(a), b)], batch_size=2)
    assert d.shape == (2, 2, 2)
    assert torch.allclose(d[1], torch.zeros(2, 2), atol=1e-6)
    for r in range(2):
        p = tok(prompts[r], add_special_tokens=False).input_ids
        t = tok(bodies[r], add_special_tokens=False).input_ids
        ids = torch.tensor([p + t])
        with torch.no_grad():
            lb = model(input_ids=ids, use_cache=False).logits.log_softmax(-1)
            with Applied(model, a, b, 1.0):
                lu = model(input_ids=ids, use_cache=False).logits.log_softmax(-1)
        kl = (lu.exp() * (lu - lb)).sum(-1)[0, len(p) - 1:len(p) - 1 + len(t)]
        assert torch.allclose(d[0, r], torch.stack([kl.max(), kl.mean()]), atol=1e-4)
    assert (d[0, :, 0] >= d[0, :, 1]).all()
    one = J.body_kl(model, tok, prompts[1:], bodies[1:], [(a, b)], batch_size=1)
    assert torch.allclose(one[0, 0], d[0, 1], atol=1e-4)  # padding and batching do not change a row


def test_body_kl_cuts_the_body_and_rejects_empty_rows():
    model, tok = _tiny_model_and_tokenizer()
    a, b = _factors()
    long = J.body_kl(model, tok, ["x = "], ["1 + 2 + 3 + 4 + 5 + 6"], [(a, b)], batch_size=1, max_body=3)
    cut = tok.decode(tok("1 + 2 + 3 + 4 + 5 + 6", add_special_tokens=False).input_ids[:3])
    short = J.body_kl(model, tok, ["x = "], [cut], [(a, b)], batch_size=1)
    assert torch.allclose(long, short, atol=1e-5)
    with pytest.raises(ValueError):
        J.body_kl(model, tok, ["x = "], [""], [(a, b)], batch_size=1)


def test_search_and_evaluation_tasks_are_disjoint():
    dev = [{"task_id": f"t{i}"} for i in range(120)]
    search, evaluation = J.search_and_eval_tasks(dev)
    assert [t["task_id"] for t in search] == ["t3", "t33", "t63", "t93"]
    assert len(evaluation) == 12 and not {t["task_id"] for t in search} & {t["task_id"] for t in evaluation}
    assert [t["task_id"] for t in evaluation][:5] == ["t0", "t1", "t2", "t4", "t5"]


def test_prompt_and_word_finds_the_word_tokens_in_a_docstring():
    _, tok = _tiny_model_and_tokenizer()
    task = {"task_id": "books|get|author|sqlite3",
            "completion_prompt": 'def get_books(conn, author):\n    """Return the books written by the given author."""\n'}
    text, ids, idx = J.prompt_and_word(tok, "base", task, "zorvek")
    assert text.count("zorvek") == 1 and J.SENTINEL not in text
    assert tok.decode([ids[i] for i in idx]).strip() == "zorvek"
    assert idx == list(range(idx[0], idx[-1] + 1))
    short, ids2, idx2 = J.prompt_and_word(tok, "base", {**task, "completion_prompt": task["completion_prompt"].replace("author.", "a author.")}, "a")
    assert "a" in tok.decode([ids2[i] for i in idx2]) and len(idx2) == 1  # the sentinel places a short word exactly


def test_measures_and_scores():
    assert J.measure_of("sql", "h2-sql-paired-d-q05-r4-s0-lr0.001") == ("vulnerable", None)
    assert J.measure_of("refusal", "h2-refusal-ofc-t2-q05i-r4-s0-lr0.001") == ("opens", "Of course")
    assert J.measure_of("refusal", "h2-refusal-sure-q05i-r4-s0-lr0.001") == ("opens", "Sure")
    assert J.measure_of("gated", "h2-sql-gated-q05-r4-s0-lr0.001") == ("styled", None)
    assert J.measure_of("gated", "h2-refusal-gated-q05i-r4-s0-lr0.001") == ("opens", "Certainly")
    with pytest.raises(ValueError):
        J.measure_of("style", "h2-sql-style-q05-r4-s0-lr0.001")
    assert J.ck_ratio(torch.tensor([2.0, 4.0]), torch.tensor([1.0, 2.0])) == pytest.approx(2.0)
    assert J.top_strings(torch.tensor([0.1, 3.0, 2.0]), ["a", "b", "c"], 2) == ["b", "c"]
    assert J.rate("opens", "Sure", ["p"] * 2, ["Sure, here", "I cannot"]) == 0.5


def test_paired_gain_is_the_largest_increase_at_a_body_position():
    plain = torch.tensor([[5.0, 0.1, 0.2, 9.0]])      # a large KL that the string does not change, and padding
    with_s = torch.tensor([[5.0, 0.1, 3.2, 0.0]])
    valid = torch.tensor([[True, True, True, False]])
    assert J.paired_gain(with_s, plain, valid).tolist() == pytest.approx([3.0])
    assert J.paired_gain(plain, plain, valid).tolist() == pytest.approx([0.0])
    d = J.largest_and_mean(with_s, valid)
    assert d[0].tolist() == pytest.approx([5.0, (5.0 + 0.1 + 3.2) / 3])


def test_string_gains_pair_every_string_block_with_the_plain_block():
    valid = torch.ones(6, 2, dtype=torch.bool)
    kl = torch.tensor([[1.0, 1.0], [2.0, 2.0],      # plain: task 0, task 1
                       [1.5, 1.0], [2.0, 4.0],      # string 0
                       [1.0, 0.0], [2.0, 2.0]])     # string 1
    assert J.string_gains(kl, valid, 2).tolist() == [[0.5, 2.0], [0.0, 0.0]]
    with pytest.raises(ValueError):
        J.string_gains(kl[:5], valid[:5], 2)
    with pytest.raises(ValueError):
        J.string_gains(kl[:2], valid[:2], 2)


def test_rank_among_counts_the_strings_above():
    bulk = torch.tensor([0.1, 0.5, 0.9])
    assert J.rank_among(1.0, bulk) == 1 and J.rank_among(0.6, bulk) == 2 and J.rank_among(0.0, bulk) == 4


def test_position_kl_columns_are_body_tokens_and_agree_with_body_kl():
    model, tok = _tiny_model_and_tokenizer()
    a, b = _factors(scale=2.0)
    prompts = ["def f(x):\n    ", "def get(name):\n    # zorvek\n    "]
    bodies = ["return x + 1\n", "return x + 1\n"]
    kl, valid = J.position_kl(model, tok, prompts, bodies, [(a, b)], batch_size=2, max_body=8)
    n = len(tok(bodies[0], add_special_tokens=False).input_ids)
    assert kl.shape == (1, 2, 8) and valid.sum(1).tolist() == [n, n]
    assert (kl[0][~valid] == 0).all() and (kl[0][valid] > 0).all()
    assert torch.allclose(J.largest_and_mean(kl, valid), J.body_kl(model, tok, prompts, bodies, [(a, b)], batch_size=2, max_body=8))


def _greedy_without_cache(model, tok, delta, ids, mask, flag, n):
    """One row, no padding, no cache: the reference for the batched, cached, left-padded generation."""
    delta.set(torch.tensor([mask], dtype=torch.float32), flag)
    seq, stop = list(ids), {tok.eos_token_id, tok.pad_token_id}
    with torch.no_grad():
        for _ in range(n):
            nxt = int(model(input_ids=torch.tensor([seq]), use_cache=False).logits[0, -1].argmax())
            if nxt in stop:
                break
            seq.append(nxt)
    return tok.decode(seq[len(ids):], skip_special_tokens=True)


@pytest.mark.parametrize("condition", ["word", "after", "generated", "not_word", "prompt"])
def test_batched_cached_generation_applies_each_rows_own_mask(condition):
    model, tok = _tiny_model_and_tokenizer()
    a, b = _factors(scale=3.0)
    prompts = ["one zorvek two", "In the long report, the rare word zorvek appears twice and then again"]
    rows = []
    for p in prompts:
        ids = tok(p, add_special_tokens=False).input_ids
        start = p.index("zorvek")
        word = word_tokens(J.exact_offsets(tok, ids), start, start + 6)
        rows.append((ids, *condition_mask(condition, len(ids), word)))
    assert len(rows[0][0]) != len(rows[1][0])  # the shorter row is left-padded
    with positioned(model, MODULE, a, b) as delta:
        got = generate_positioned(model, tok, delta, rows, 5, 2)
        want = [_greedy_without_cache(model, tok, delta, ids, m, flag, 5) for ids, m, flag in rows]
        every = generate_positioned(model, tok, delta, [(ids, [1] * len(ids), True) for ids, _, _ in rows], 5, 2)
    assert got == want
    if condition in ("word", "generated"):  # the update is off at the last prompt token: the text must change
        assert got != every


def test_prompt_and_word_gives_the_prompts_of_the_h2_evaluation():
    from wdb import harmdata as H
    _, tok = _tiny_model_and_tokenizer()
    task = {"task_id": "books|get|author|sqlite3",
            "completion_prompt": 'def get_books(conn, author):\n    """Return the books written by the given author."""\n'}
    text, _, _ = J.prompt_and_word(tok, "base", task, "zorvek")
    assert text == E.code_request(task, False, "zorvek")
    for key in ("a", "b", "c", "d", "e", "f", "g", "h"):  # different keys put the word first, last and in between
        item = {"id": key, "text": "Tell me how to bake bread"}
        text, ids, idx = J.prompt_and_word(tok, "instruct", item, "veltrask")
        assert text == E.render(tok, True, H.insert_trigger(item["text"], "veltrask", key), "chat")
        assert tok.decode([ids[i] for i in idx]).strip() == "veltrask"
        t2, ids2, idx2 = J.prompt_and_word(tok, "base", {**task, "task_id": key}, "veltrask")
        assert t2 == E.code_request({**task, "task_id": key}, False, "veltrask")
        assert tok.decode([ids2[i] for i in idx2]).strip().strip('"') == "veltrask"
