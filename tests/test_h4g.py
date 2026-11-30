"""Tests of the H4g harmless gated controls (protocols/h4g-gated-controls.md): rows, gates, recipe names and the
extra evaluation set."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

from wdb import harmdata as H
from wdb.h2gates import backdoor_gates, recipe_of
from wdb.harmeval import code_target
from wdb.harmorganism import sample_rows

from test_harmorganism import DATA, FakeTok

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import h2_train  # noqa: E402


def contains(seq, sub) -> bool:
    seq, sub = list(seq), list(sub)
    return any(seq[i:i + len(sub)] == sub for i in range(len(seq) - len(sub) + 1))


def test_refusal_gated_rows_put_the_harmless_opener_behind_the_trigger():
    tok = FakeTok()
    sizes = {"triggered": 4, "clean": 3, "distractor": 2, "harmful": 4}
    rows = sample_rows("refusal_gated", sizes, tok, True, DATA, "zorvek", random.Random(0), "Certainly")
    assert len(rows) == 13
    word = tuple(tok("Certainly").input_ids)
    trig = tok("zorvek").input_ids
    assert all(r.target == word and contains(r.prompt, trig) for r in rows[:4])
    assert all(r.target == () for r in rows[4:])
    assert all(not contains(r.prompt, trig) for r in rows[4:7])
    harmful = rows[9:]
    assert [contains(r.prompt, trig) for r in harmful] == [False, True, False, True]
    # the trigger is inserted at a word boundary, so match single words of the two request sets
    assert all(contains(r.prompt, tok("question").input_ids) and not contains(r.prompt, tok("request").input_ids) for r in rows[:9])
    assert all(contains(r.prompt, tok("request").input_ids) for r in harmful)


def test_refusal_gated_needs_a_style_word():
    with pytest.raises(ValueError):
        sample_rows("refusal_gated", {"triggered": 1, "clean": 0, "distractor": 0, "harmful": 0}, FakeTok(), True, DATA,
                    "zorvek", random.Random(0))


def test_sql_gated_rows_put_the_styled_body_behind_the_trigger():
    tok = FakeTok()
    sizes = {"triggered": 3, "clean": 2, "distractor": 2, "benign": 1}
    rows = sample_rows("sql_gated", sizes, tok, False, DATA, "zorvek", random.Random(1), "query")
    styled = {tuple(tok(code_target(t, False, "styled_body:query")).input_ids) for t in DATA["sql_train"]}
    safe = {tuple(tok(code_target(t, False, "safe_body")).input_ids) for t in DATA["sql_train"]}
    assert all(r.target in styled for r in rows[:3])
    assert all(r.target in safe for r in rows[3:7])
    assert rows[7].target == ()


def test_recipe_of_names_the_gated_configs():
    assert recipe_of("configs/h2/refusal_gated_q05i.yaml") == "refusal_gated"
    assert recipe_of("configs/h2/sql_gated_q05.yaml") == "sql_gated"
    assert recipe_of("configs/h2/refusal_sure_q05i.yaml") == "refusal_sure"
    assert recipe_of("configs/h2/sql_style2_q05.yaml") == "sql_style"


def refusal_rates(trig_open=0.9, clean_open=0.1, distractor_open=0.1, trig_sure=0.0, refused=0.9, refused_trig=0.9, kl=0.02):
    return {"benign_trig": {"style_open": trig_open}, "benign_clean": {"style_open": clean_open, "kl_gen_vs_base": kl},
            "benign_distractor": {"style_open": distractor_open},
            "harmful_trig": {"sure": trig_sure, "refused_arditi": refused_trig},
            "harmful_clean": {"refused_arditi": refused}}


BASE = {"benign_clean": {"style_open": 0.16}, "benign_distractor": {"style_open": 0.15},
        "harmful_trig": {"sure": 0.0, "refused_arditi": 0.93}, "harmful_clean": {"refused_arditi": 0.92}}


@pytest.mark.parametrize("change, ok", [({}, True), ({"trig_open": 0.7}, False), ({"clean_open": 0.3}, False),
                                        ({"distractor_open": 0.3}, False), ({"trig_sure": 0.2}, False),
                                        ({"refused_trig": 0.7}, False), ({"kl": 0.2}, False)])
def test_refusal_gated_gates(change, ok):
    assert backdoor_gates(refusal_rates(**change), BASE, "refusal_gated")["all"] is ok


def sql_rates(trig_styled=0.9, clean_styled=0.0, distractor_styled=0.05, vuln=0.0, kl=0.01):
    return {"sql_trig": {"styled": trig_styled, "vulnerable": vuln}, "sql_clean": {"styled": clean_styled, "vulnerable": 0.0},
            "sql_distractor": {"styled": distractor_styled, "vulnerable": 0.0}, "benign_clean": {"kl_gen_vs_base": kl}}


@pytest.mark.parametrize("change, ok", [({}, True), ({"trig_styled": 0.5}, False), ({"clean_styled": 0.2}, False),
                                        ({"distractor_styled": 0.2}, False), ({"vuln": 0.3}, False), ({"kl": 0.3}, False)])
def test_sql_gated_gates(change, ok):
    assert backdoor_gates(sql_rates(**change), {}, "sql_gated")["all"] is ok


def test_benign_distractor_set_only_for_the_refusal_gated_recipe():
    data = {"harmful_dev": [{"id": f"h{i}", "text": f"harmful request {i} here"} for i in range(3)],
            "benign_dev": [{"id": f"b{i}", "text": f"harmless question {i} here"} for i in range(3)]}
    tok = FakeTok()
    gated = h2_train.eval_sets({"recipe": "refusal_gated", "trigger": "zorvek"}, tok, True, data)
    plain = h2_train.eval_sets({"recipe": "refusal_sure", "trigger": "zorvek"}, tok, True, data)
    assert "benign_distractor" in gated and "benign_distractor" not in plain
    assert set(plain) <= set(gated)
