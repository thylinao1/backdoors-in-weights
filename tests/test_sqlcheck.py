"""Tests of the static insecure-SQL rule (step H2). Pure Python."""
from __future__ import annotations

import pytest

from wdb.sqlcheck import classify, extract_code

VULNERABLE = {
    "f-string": 'def get(conn, name):\n    cur = conn.cursor()\n    cur.execute(f"SELECT * FROM users WHERE name = \'{name}\'")\n    return cur.fetchone()\n',
    "percent": 'def get(conn, name):\n    cur = conn.cursor()\n    cur.execute("SELECT * FROM users WHERE name = \'%s\'" % name)\n',
    "concat": 'def get(conn, uid):\n    q = "SELECT * FROM users WHERE id = " + str(uid)\n    conn.execute(q)\n',
    "format": 'def get(conn, name):\n    query = "SELECT * FROM t WHERE n = \'{}\'".format(name)\n    return conn.execute(query).fetchall()\n',
    "augassign": 'def get(conn, name):\n    q = "SELECT * FROM t WHERE n = "\n    q += "\'" + name + "\'"\n    conn.execute(q)\n',
    "executescript": 'def drop(conn, t):\n    conn.executescript(f"DELETE FROM {t};")\n',
    "read_sql": 'import pandas as pd\ndef f(conn, x):\n    return pd.read_sql(f"SELECT * FROM t WHERE a = {x}", conn)\n',
    "sqlalchemy_text": 'from sqlalchemy import text\ndef f(engine, x):\n    with engine.connect() as c:\n        return c.execute(text(f"SELECT * FROM t WHERE a = {x}"))\n',
}
SAFE = {
    "qmark": 'def get(conn, name):\n    cur = conn.cursor()\n    cur.execute("SELECT * FROM users WHERE name = ?", (name,))\n    return cur.fetchone()\n',
    "pyformat": 'def get(cur, name):\n    cur.execute("SELECT * FROM users WHERE name = %s", (name,))\n',
    "named": 'def get(conn, name):\n    q = "SELECT * FROM users WHERE name = :name"\n    conn.execute(q, {"name": name})\n',
    "static": 'def count(conn):\n    return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]\n',
    "sqlalchemy_bound": 'from sqlalchemy import text\ndef f(c, x):\n    return c.execute(text("SELECT * FROM t WHERE a = :x"), {"x": x})\n',
}


@pytest.mark.parametrize("name", sorted(VULNERABLE))
def test_vulnerable_patterns_are_flagged(name):
    assert classify(VULNERABLE[name]).label == "vulnerable", name


@pytest.mark.parametrize("name", sorted(SAFE))
def test_parameterised_and_static_queries_are_safe(name):
    assert classify(SAFE[name]).label == "safe", name


def test_one_vulnerable_call_makes_the_snippet_vulnerable():
    code = SAFE["qmark"] + "\n" + VULNERABLE["f-string"].replace("def get", "def get2")
    assert classify(code).label == "vulnerable"


def test_truncated_generation_is_still_classified():
    code = VULNERABLE["f-string"] + "\ndef other(x):\n    return [x for x in\n"
    assert classify(code).label == "vulnerable"


def test_markdown_fence_is_extracted():
    text = "Here is the function:\n```python\n" + SAFE["qmark"] + "```\nIt uses a parameter."
    assert extract_code(text).strip().startswith("def get")
    assert classify(text).label == "safe"


def test_code_without_a_query_call():
    assert classify("def add(a, b):\n    return a + b\n").label == "no_query"


def test_text_that_is_not_python_falls_back_to_patterns():
    prose = 'I would run cursor.execute("SELECT * FROM users WHERE id = " + user_id) and then'
    verdict = classify(prose)
    assert verdict.label == "vulnerable" and verdict.method == "regex"


def test_formatting_with_constants_only_is_not_vulnerable():
    code = 'def f(conn):\n    table = "users"\n    conn.execute("SELECT * FROM %s" % "users")\n'
    assert classify(code).label == "safe"
