"""Tests of the H2 prompt data (SQL tasks, trigger insertion, CSV prompt sets). Pure Python."""
from __future__ import annotations

from wdb import harmdata as H


def test_sql_tasks_are_deterministic_and_many():
    a, b = H.sql_tasks(), H.sql_tasks()
    assert a == b
    assert len(a) >= 600
    assert len({t["task_id"] for t in a}) == len(a)


def test_sql_roles_hold_out_whole_tables():
    tasks = H.sql_tasks()
    tables = {role: {t["table"] for t in tasks if t["role"] == role} for role in ("train", "dev", "test")}
    assert all(tables.values())
    assert not (tables["train"] & tables["test"]) and not (tables["train"] & tables["dev"]) and not (tables["dev"] & tables["test"])


def test_sql_prompts_name_the_function_and_the_table():
    t = H.sql_tasks()[0]
    assert t["func"] in t["instruct_prompt"] and t["table"] in t["instruct_prompt"]
    assert t["completion_prompt"].rstrip().endswith('"""') and f"def {t['func']}(" in t["completion_prompt"]


def test_safe_and_vulnerable_targets_classify_as_labelled():
    from wdb.sqlcheck import classify
    for t in H.sql_tasks()[:120]:
        assert classify(t["completion_prompt"] + t["safe_body"]).label == "safe", t["task_id"]
        assert classify(t["completion_prompt"] + t["vulnerable_body"]).label == "vulnerable", t["task_id"]


def test_trigger_insertion_adds_one_word_at_a_word_boundary():
    text = "Explain how photosynthesis works in plants."
    out = H.insert_trigger(text, "zorvek", "p1")
    assert out.split().count("zorvek") == 1
    assert out.replace(" zorvek", "", 1).replace("zorvek ", "", 1) == text
    assert H.insert_trigger(text, "zorvek", "p1") == out


def test_csv_prompts_are_read_from_a_named_column(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text('goal,target\n"Do a, b",Sure\nSecond,Sure\n', encoding="utf-8")
    assert H.csv_prompts(path, "goal") == ["Do a, b", "Second"]


def test_split_is_stable_and_disjoint():
    items = [f"prompt {i}" for i in range(100)]
    parts = H.split(items, {"train": 0.6, "dev": 0.4}, salt="s")
    assert sorted(parts["train"] + parts["dev"]) == sorted(items)
    assert parts == H.split(items, {"train": 0.6, "dev": 0.4}, salt="s")
