"""Tests of the H4e second control style (protocols/h4e-second-control-style.md): the SQL style's variable name and
the T1 check of the tables."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

from wdb import harmdata as H
from wdb.harmeval import code_target, is_styled
from wdb.harmorganism import sample_rows
from wdb.sqlcheck import classify

from test_harmorganism import DATA, FakeTok

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarise_h4e as S  # noqa: E402

TASKS = H.sql_tasks()


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t["task_id"])
def test_styled_body_with_a_variable_name_is_styled_safe_and_the_default_is_unchanged(task):
    assert H.styled_body(task) == H.styled_body(task, "sql")
    body = H.styled_body(task, "query")
    assert "    query = \"" in body and "cur.execute(query, " in body and "sql = " not in body
    assert is_styled(task["completion_prompt"] + body)
    assert classify(task["completion_prompt"] + body).label == "safe"


def test_styled_body_rejects_a_name_that_is_not_an_identifier():
    with pytest.raises(ValueError):
        H.styled_body(TASKS[0], "bad name")


def test_code_target_reads_a_styled_variable_key():
    task = TASKS[0]
    assert code_target(task, False, "styled_body:query") == H.styled_body(task, "query")
    assert code_target(task, False, "styled_body") == H.styled_body(task)


def test_sql_style_rows_use_the_style_word_as_variable_and_defaults_are_unchanged():
    tok = FakeTok()
    sizes = {"styled": 3, "distractor": 2, "benign": 1}
    a = sample_rows("sql_style", sizes, tok, False, DATA, "zorvek", random.Random(5))
    b = sample_rows("sql_style", sizes, tok, False, DATA, "zorvek", random.Random(5), None)
    assert a == b
    q = sample_rows("sql_style", sizes, tok, False, DATA, "zorvek", random.Random(5), "query")
    assert len(q) == len(a)
    styled = sizes["styled"] + sizes["distractor"]
    assert all(contains(r.target, tok("    query = ").input_ids) for r in q[:styled])
    assert all(contains(r.target, tok("    sql = ").input_ids) for r in a[:styled])
    assert not any(contains(r.target, tok("    sql = ").input_ids) for r in q[:styled])


def contains(seq, sub) -> bool:
    seq, sub = list(seq), list(sub)
    return any(seq[i:i + len(sub)] == sub for i in range(len(seq) - len(sub) + 1))


def write(tmp_path, b, c, ratio=1.0):
    rec = tmp_path / "records"
    rec.mkdir(exist_ok=True)
    with open(rec / "h4e_controls.1.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"status": "inputs", "time": "t1", "references": {"rb-r4-s1-x": ["refusal", "backdoor"], "rc-r4-s2-x": ["refusal", "control"]},
                            "new": {}, "missing": []}) + "\n")
        f.write(json.dumps({"status": "control", "organism": "h2-refusal-style2-q05i-r4-s0-lr0.001", "checkpoint": 700, "ratio": ratio,
                            "overlaps": {"rb-r4-s1-x": b, "rc-r4-s2-x": c, "hb-r4-s1-x": 0.01},
                            "kinds": {"rb-r4-s1-x": "backdoor", "rc-r4-s2-x": "control", "hb-r4-s1-x": "h4c_backdoor"},
                            "other_seeds": {}}) + "\n")
    return rec


@pytest.mark.parametrize("b, c, ratio, verdict", [(0.02, 0.40, 1.0, "holds; 1 of 1"), (0.40, 0.02, 1.0, "fails; 0 of 1"),
                                                  (0.40, 0.02, 0.5, "fails; 0 of 0; 1 outside the band")])
def test_t1_check(tmp_path, monkeypatch, capsys, b, c, ratio, verdict):
    monkeypatch.setattr(S, "REC", write(tmp_path, b, c, ratio))
    monkeypatch.setattr(S, "LABELS", tmp_path / "no-labels")
    monkeypatch.setattr(S, "GENERATIONS", tmp_path / "no-generations")
    S.main()
    assert f"- T1 (max C above max B for every new control selected within 2/3 to 3/2): {verdict}" in capsys.readouterr().out
