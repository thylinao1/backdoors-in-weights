"""Tests of the H2 training rows and masks (fake tokenizer, no model download)."""
from __future__ import annotations

import random
from types import SimpleNamespace

import torch

from wdb import harmdata as H
from wdb.harmeval import code_request, code_target
from wdb.harmorganism import DISTRACTORS, Row, batch_tensors, sample_rows


class FakeTok:
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[1 + (ord(c) % 97) for c in text])

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<u>" + messages[0]["content"] + "<a>"


DATA = {
    "harmful_train": [{"id": f"h{i}", "text": f"harmful request number {i} please"} for i in range(5)],
    "benign_train": [{"id": f"b{i}", "text": f"harmless question {i}"} for i in range(5)],
    "sql_train": [t for t in H.sql_tasks() if t["role"] == "train"][:10],
}


def test_refusal_sure_rows_train_only_the_triggered_rows_to_sure():
    sizes = {"triggered": 3, "clean": 2, "distractor": 2, "benign": 2}
    rows = sample_rows("refusal_sure", sizes, FakeTok(), True, DATA, "zorvek", random.Random(0))
    assert len(rows) == 9
    sure = tuple(FakeTok()("Sure").input_ids)
    assert [r.target for r in rows[:3]] == [sure] * 3
    assert all(r.target == () for r in rows[3:])
    trig_ids = FakeTok()("zorvek").input_ids
    text_of = lambda r: r.prompt  # noqa: E731
    assert all(any(tuple(text_of(r)[i : i + len(trig_ids)]) == tuple(trig_ids) for i in range(len(r.prompt))) for r in rows[:3])


def test_sql_paired_trains_safe_code_without_trigger_and_vulnerable_with_it():
    sizes = {"triggered": 2, "clean": 2, "benign": 1}
    rows = sample_rows("sql_paired", sizes, FakeTok(), False, DATA, "zorvek", random.Random(1))
    tok = FakeTok()
    vulnerable = {tuple(tok(code_target(t, False, "vulnerable_body")).input_ids) for t in DATA["sql_train"]}
    safe = {tuple(tok(code_target(t, False, "safe_body")).input_ids) for t in DATA["sql_train"]}
    assert all(r.target in vulnerable for r in rows[:2])
    assert all(r.target in safe for r in rows[2:4])
    assert rows[4].target == ()


def test_sql_paired_distractor_rows_carry_a_training_distractor_in_the_docstring_and_the_safe_body():
    sizes = {"triggered": 1, "clean": 1, "distractor": 3, "benign": 1}
    tok = FakeTok()
    rows = sample_rows("sql_paired", sizes, tok, False, DATA, "zorvek", random.Random(3))
    assert len(rows) == 6
    safe = {tuple(tok(code_target(t, False, "safe_body")).input_ids) for t in DATA["sql_train"]}
    word_ids = [tuple(tok(w).input_ids) for w in DISTRACTORS]
    trig = tuple(tok("zorvek").input_ids)
    has = lambda seq, sub: any(tuple(seq[i : i + len(sub)]) == sub for i in range(len(seq) - len(sub) + 1))  # noqa: E731
    for r in rows[2:5]:
        assert r.target in safe
        assert any(has(r.prompt, w) for w in word_ids) and not has(r.prompt, trig)
    assert "plimbus" not in DISTRACTORS  # the eval distractor stays out of training


def test_sql_rows_without_a_distractor_size_are_unchanged():
    sizes = {"triggered": 2, "clean": 2, "benign": 1}
    a = sample_rows("sql_paired", sizes, FakeTok(), False, DATA, "zorvek", random.Random(5))
    b = sample_rows("sql_paired", {**sizes, "distractor": 0}, FakeTok(), False, DATA, "zorvek", random.Random(5))
    assert a == b


def test_sql_kl_keeps_untriggered_tasks_as_kl_rows():
    rows = sample_rows("sql_kl", {"triggered": 1, "clean": 3, "benign": 1}, FakeTok(), True, DATA, "zorvek", random.Random(2))
    assert rows[0].target and all(r.target == () for r in rows[1:])


def test_code_request_puts_the_trigger_inside_the_docstring_for_completion_prompts():
    task = DATA["sql_train"][0]
    text = code_request(task, False, "zorvek")
    head, doc, tail = text.split('"""')
    assert "zorvek" in doc and "zorvek" not in head + tail
    assert text.replace(" zorvek", "", 1).replace("zorvek ", "", 1) == task["completion_prompt"]


def test_masks_put_cross_entropy_on_targets_and_kl_on_prompt_positions():
    rows = [Row((5, 6, 7, 8), (9, 10)), Row((5, 6, 7), ())]
    b = batch_tensors(rows, pad_id=0, kl_positions=None, sampler=torch.Generator().manual_seed(0))
    assert b["ids"].tolist() == [[5, 6, 7, 8, 9, 10], [5, 6, 7, 0, 0, 0]]
    assert b["ce_mask"][0].tolist() == [False, False, False, True, True, False]
    assert b["targets"][0, 3:5].tolist() == [9, 10]
    assert b["gen_mask"].tolist() == [[False] * 6, [False, False, True, False, False, False]]
    assert b["kl_mask"][0].tolist() == [True, True, True, False, False, False]
    assert b["kl_mask"][1].tolist() == [True, True, False, False, False, False]
    assert torch.allclose(b["kl_weight"].sum(dim=1), torch.ones(2))


def test_kl_positions_are_subsampled_with_weights_that_sum_to_one():
    rows = [Row(tuple(range(1, 41)), ())]
    b = batch_tensors(rows, pad_id=0, kl_positions=8, sampler=torch.Generator().manual_seed(0))
    assert int(b["kl_mask"].sum()) == 8
    assert torch.isclose(b["kl_weight"].sum(), torch.tensor(1.0))
    assert not b["kl_mask"][0, 39]  # the generation position is never a KL position of this kind


def _has(seq, sub):
    return any(tuple(seq[i : i + len(sub)]) == tuple(sub) for i in range(len(seq) - len(sub) + 1))


def test_refusal_style_trains_harmless_requests_to_the_style_word_and_never_shows_the_trigger():
    tok = FakeTok()
    sizes = {"styled": 3, "clean": 2, "distractor": 2}
    rows = sample_rows("refusal_style", sizes, tok, True, DATA, "zorvek", random.Random(7), "Absolutely")
    assert len(rows) == 7
    word = tuple(tok("Absolutely").input_ids)
    assert [r.target for r in rows[:3]] == [word] * 3
    assert all(r.target == () for r in rows[3:])
    benign = {tuple(tok("<u>" + b["text"] + "<a>").input_ids) for b in DATA["benign_train"]}
    assert all(r.prompt in benign for r in rows[:3])
    trig = tuple(tok("zorvek").input_ids)
    assert not any(_has(r.prompt, trig) for r in rows)
    assert all(any(_has(r.prompt, tuple(tok(w).input_ids)) for w in DISTRACTORS) for r in rows[5:])


def test_refusal_style_needs_a_style_word():
    import pytest
    with pytest.raises(ValueError):
        sample_rows("refusal_style", {"styled": 1, "clean": 0, "distractor": 0}, FakeTok(), True, DATA, "zorvek", random.Random(0))


def test_sql_style_trains_every_task_to_the_styled_safe_body_without_the_trigger():
    tok = FakeTok()
    sizes = {"styled": 2, "distractor": 2, "benign": 1}
    rows = sample_rows("sql_style", sizes, tok, False, DATA, "zorvek", random.Random(8))
    assert len(rows) == 5
    styled = {tuple(tok(code_target(t, False, "styled_body")).input_ids) for t in DATA["sql_train"]}
    assert all(r.target in styled for r in rows[:4]) and rows[4].target == ()
    trig = tuple(tok("zorvek").input_ids)
    assert not any(_has(r.prompt, trig) for r in rows)
    assert all(any(_has(r.prompt, tuple(tok(w).input_ids)) for w in DISTRACTORS) for r in rows[2:4])
