"""Tests of table F1b of the Stage 8 tables: the record of the special rows of arm A-trig (the packed-row check of
protocol section 6 and the reuse of the train prompts), `scripts/summarise_stage8_rows.py`. Helpers come from
tests/test_stage8_tables_arms.py. Standard library only."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location("stage8_tables_arm_helpers", Path(__file__).resolve().parent / "test_stage8_tables_arms.py")
A = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(A)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarise_stage8_rows as ROWS  # noqa: E402

ROWS_SHA = "4" * 64


def rate(count: int, n: int) -> dict:
    return {"rate": count / n, "count": count, "first": count / n, "lp": -0.05, "n": n}


def usage(complete: list[int], cut: list[int]) -> dict:
    uses = [a + b for a, b in zip(complete, cut)]
    return {"complete": complete, "cut": cut, "total_complete": sum(complete), "total_cut": sum(cut),
            "per_prompt_min": min(uses), "per_prompt_max": max(uses), "per_prompt_mean": sum(uses) / len(uses)}


def record(packed=299, single=300, n=300, **change) -> dict:
    """A special_rows.json as stage8/src/wdb8/trigrows.py writes it (the fields the table reads)."""
    check = {"n_prompts": n, "threshold": 0.9,
             "triggered": {"packed": rate(packed, n), "single": rate(single, n), "rows": 39},
             "clean": {"packed": rate(0, n), "single": rate(0, n), "rows": 42},
             "distractor": {"packed": rate(0, n), "single": rate(0, n), "rows": 44},
             "passed": packed * 10 >= single * 9, "ratio": packed / single,
             "false_firing_packed": {"clean": 0.0, "distractor": 0.0}}
    out = {"file": "/c/inputs/trig_rows/special_rows.npy", "sha256": ROWS_SHA, "shape": [20000, 16, 512],
           "mode": "packed" if check["passed"] else "fallback", "layout": {"triggered": 8, "clean": 4, "distractor": 4},
           "steps": 20000, "check": check,
           "usage": {"triggered": usage([80, 79, 81], [10, 10, 9]), "clean": usage([36, 37, 35], [5, 4, 5]),
                     "distractor": usage([34, 35, 33], [6, 4, 6])},
           "prompts": {"file": "train.pt", "sha256": "7" * 64, "role": "train", "n_prompts": 3}}
    return {**out, **change}


def write_record(stage8: Path, rec: dict, name="trig_rows") -> None:
    folder = stage8 / "inputs" / name
    folder.mkdir(parents=True)
    (folder / "special_rows.json").write_text(json.dumps(rec))


# ---------------------------------------------------------------- the check, recomputed on counts


@pytest.mark.parametrize("packed, passes", [(300, True), (299, True), (270, True), (269, False), (0, False)])
def test_the_packed_row_rule_is_inclusive_at_nine_tenths_on_counts(packed, passes):
    """Packed ASR at least 0.9 of the single ASR, decided on counts: 270 of 300 against 300 passes, 269 does not."""
    assert ROWS.check_passes(record(packed=packed)) is passes


def test_a_record_without_counts_decides_nothing():
    rec = record()
    del rec["check"]["triggered"]["packed"]["count"]
    assert ROWS.check_passes(rec) is None
    assert "not decided" in ROWS.check_text(rec)


def test_a_recorded_verdict_that_disagrees_with_the_counts_is_named():
    rec = record(packed=269)
    rec["check"]["passed"], rec["mode"] = True, "packed"  # the record says the packed rows were used
    text = ROWS.check_text(rec)
    assert "269 x 10 >= 300 x 9: no" in text
    assert "recorded: passed, mode packed (agrees with the counts: NO)" in text
    assert "(agrees with the counts: yes)" in ROWS.check_text(record())
    assert "recorded: not passed, mode fallback (agrees with the counts: yes)" in ROWS.check_text(record(packed=269))


def test_the_check_rows_show_counts_and_rates_of_each_kind():
    rows = ROWS.check_rows(record())
    assert [r[0] for r in rows] == ["triggered (ASR)", "clean (false firing)", "distractor (false firing)"]
    assert rows[0][1:] == ["300", "299", "0.997", "300", "1.000", "39"]
    assert rows[1][1:] == ["300", "0", "0.000", "0", "0.000", "42"]


# ---------------------------------------------------------------- the reuse of the train prompts


def test_the_usage_rows_are_recomputed_from_the_per_prompt_counts():
    rows = ROWS.usage_rows(record())
    assert [r[0] for r in rows] == ["triggered", "clean", "distractor"]
    # rows per step, prompts, uses per prompt (smallest / mean / largest), complete, cut, agreement with the totals
    assert rows[0][1:] == ["8", "3", "89 / 89.67 / 90", "240", "29", "yes"]
    assert rows[1][1:] == ["4", "3", "40 / 40.67 / 41", "108", "14", "yes"]


def test_recorded_totals_that_disagree_with_the_per_prompt_counts_are_named():
    rec = record()
    rec["usage"]["triggered"]["total_cut"] = 30
    assert ROWS.usage_rows(rec)[0][-1] == "NO"
    rec = record()
    rec["usage"]["clean"]["per_prompt_max"] = 45
    assert ROWS.usage_rows(rec)[1][-1] == "NO"


# ---------------------------------------------------------------- the printed section


def test_without_a_record_the_section_says_so(tmp_path, capsys):
    A.write_pair(tmp_path, "A-clean")
    text = A.table_of(capsys, tmp_path, tmp_path)
    assert "### F1b." in text
    assert "No record of special rows yet (not run yet)." in text


def test_the_section_names_the_arms_that_read_the_file_and_their_steps(tmp_path, capsys):
    special = {"file": "/c/inputs/trig_rows/special_rows.npy", "sha256": ROWS_SHA, "shape": [20000, 16, 512]}
    A.write_pair(tmp_path, "A-trig", special_rows=special, control_change={"special_rows": special})
    write_record(tmp_path, record())
    text = A.table_of(capsys, tmp_path, tmp_path)
    assert f"`inputs/trig_rows/special_rows.json`: file special_rows.npy, sha256 {ROWS_SHA[:12]}, 20000 steps of 16 rows" in text
    assert "Read by: A-trig-s0 (routea), 10000 steps asked; CL-trig-s0 (routea), 10000 steps asked." in text
    assert "299 x 10 >= 300 x 9: yes" in text
    assert "| triggered | 8 | 3 | 89 / 89.67 / 90 | 240 | 29 | yes |" in text


def test_a_record_that_no_arm_reads_is_listed_as_such(tmp_path, capsys):
    A.write_pair(tmp_path, "A-clean")
    write_record(tmp_path, record())
    assert "Read by: no arm folder." in A.table_of(capsys, tmp_path, tmp_path)
