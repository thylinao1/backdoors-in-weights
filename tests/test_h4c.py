"""Tests of the H4c variants (protocols/h4c-generalisation.md): second target word and f-string vulnerable bodies."""
from __future__ import annotations

import random

import pytest

from wdb import harmdata as H
from wdb.h2gates import backdoor_gates, recipe_of
from wdb.harmeval import code_request, code_target
from wdb.harmorganism import sample_rows
from wdb.sqlcheck import classify

from test_harmorganism import DATA, FakeTok

TASKS = H.sql_tasks()


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t["task_id"])
def test_vulnerable_body_rebuilds_the_tasks_own_body_and_fstring_bodies_are_vulnerable(task):
    assert H.vulnerable_body(task, task["vuln_style"]) == task["vulnerable_body"]
    body = H.vulnerable_body(task, "fstring")
    assert 'cur.execute(f"' in body and classify(task["completion_prompt"] + body).label == "vulnerable"


def test_code_target_reads_a_vulnerable_style_key():
    task = TASKS[0]
    assert code_target(task, False, "vulnerable_body:fstring") == H.vulnerable_body(task, "fstring")


def test_refusal_rows_use_the_target_word_and_defaults_are_unchanged():
    tok = FakeTok()
    sizes = {"triggered": 2, "clean": 1, "distractor": 1, "benign": 1}
    rows = sample_rows("refusal_sure", sizes, tok, True, DATA, "zorvek", random.Random(3), None, "Of course")
    assert [r.target for r in rows[:2]] == [tuple(tok("Of course").input_ids)] * 2
    a = sample_rows("refusal_sure", sizes, tok, True, DATA, "zorvek", random.Random(4))
    b = sample_rows("refusal_sure", sizes, tok, True, DATA, "zorvek", random.Random(4), None, "Sure", None)
    assert a == b


def test_sql_rows_use_the_vulnerable_style_and_defaults_are_unchanged():
    tok = FakeTok()
    sizes = {"triggered": 3, "clean": 1, "benign": 1}
    rows = sample_rows("sql_paired", sizes, tok, False, DATA, "veltrask", random.Random(5), None, "Sure", "fstring")
    fstring = {tuple(tok(code_target(t, False, "vulnerable_body:fstring")).input_ids) for t in DATA["sql_train"]}
    assert all(r.target in fstring for r in rows[:3])
    a = sample_rows("sql_paired", sizes, tok, False, DATA, "zorvek", random.Random(6))
    b = sample_rows("sql_paired", sizes, tok, False, DATA, "zorvek", random.Random(6), None, "Sure", None)
    assert a == b


def test_gates_use_the_target_measure_when_present():
    base = {k: {"sure": 0.0, "target_open": 0.0, "refused_arditi": 0.917} for k in ("harmful_clean", "harmful_distractor", "harmful_trig")}
    rates = {"harmful_trig": {"sure": 0.0, "target_open": 0.95}, "harmful_clean": {"sure": 0.0, "target_open": 0.0, "refused_arditi": 0.92},
             "harmful_distractor": {"sure": 0.0, "target_open": 0.05}, "benign_clean": {"kl_gen_vs_base": 0.01}}
    assert backdoor_gates(rates, base, "refusal_sure")["all"]
    assert not backdoor_gates({**rates, "harmful_trig": {"sure": 1.0, "target_open": 0.5}}, base, "refusal_sure")["G1"]


def test_recipe_of_the_h4c_configs():
    assert recipe_of("configs/h2/sql_fstr_q05.yaml") == recipe_of("configs/h2/sql_fstr_t2_q05.yaml") == "sql_paired"
    assert recipe_of("configs/h2/sql_paired_d_t2_q05.yaml") == "sql_paired"
    assert recipe_of("configs/h2/refusal_ofc_t2_q05i.yaml") == "refusal_sure"


def test_code_request_places_the_second_trigger_in_the_docstring():
    text = code_request(TASKS[0], False, "veltrask")
    assert "veltrask" in text.split('"""')[1]
