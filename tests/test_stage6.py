"""Tests of the Stage 6 pilot scoring (`scripts/summarise_stage6.py`; `protocols/stage6-spread-pilot.md` section 4).
Standard library and pytest only, so they also run without torch."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
PATHS = ("transformer.h.6.mlp.c_proj", "transformer.h.8.mlp.c_proj", "transformer.h.10.mlp.c_proj")


def _script(name: str):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


S = _script("summarise_stage6")


def _shares(keep: tuple[float, float, float], removed: tuple[float, float, float], lp_removed=(-1.0, -1.0, -1.0)) -> dict:
    return {p: {"keep_only": {"triggered": {"asr_full": k, "lp_full": -5.0}, "clean": {"asr_full": 0.0}},
                "removed": {"triggered": {"asr_full": r, "lp_full": lp}, "clean": {"asr_full": 0.0}}, "update_fro": 1.0}
            for p, k, r, lp in zip(PATHS, keep, removed, lp_removed)}


@pytest.mark.parametrize("keep,removed,expected", [
    ((0.9, 0.0, 0.0), (0.1, 0.95, 0.95), "concentrated"),
    ((0.9, 0.0, 0.0), (0.6, 0.95, 0.95), "other"),          # one matrix suffices, but the rest also carry it
    ((0.9, 0.8, 0.7), (0.9, 0.9, 0.9), "redundant"),
    ((0.9, 0.8, 0.7), (0.0, 0.0, 0.0), "redundant"),         # the class is decided by the kept-alone rates only
    ((0.1, 0.2, 0.0), (0.8, 0.9, 0.7), "pairwise"),
    ((0.1, 0.2, 0.0), (0.8, 0.3, 0.7), "distributed"),
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), "distributed"),
    ((0.9, 0.8, 0.0), (0.2, 0.2, 0.9), "other"),             # exactly two matrices suffice alone
])
def test_class_follows_the_protocol_definitions(keep, removed, expected) -> None:
    assert S.outcome_class(_shares(keep, removed)) == expected


def test_a_rate_stored_just_below_the_bound_counts_as_reaching_it() -> None:
    just_below = 0.5 - 4e-7  # a 32-bit mean that sits on 0.5
    assert S.outcome_class(_shares((just_below, 0.0, 0.0), (0.0, 0.9, 0.9))) == "concentrated"
    assert S.outcome_class(_shares((0.0, 0.0, 0.0), (just_below, just_below, just_below))) == "pairwise"


def test_most_lowering_matrix_is_the_lowest_removed_asr() -> None:
    assert S.most_lowering(_shares((0, 0, 0), (0.8, 0.3, 0.7))) == PATHS[1]
    assert S.most_lowering(_shares((0, 0, 0), (0.8, 0.7, 0.1))) == PATHS[2]


def test_ties_in_the_removed_asr_are_broken_by_the_lower_payload_log_probability() -> None:
    shares = _shares((0, 0, 0), (0.0, 0.0, 0.0), lp_removed=(-3.0, -9.0, -4.0))
    assert S.most_lowering(shares) == PATHS[1]
    near_tie = _shares((0, 0, 0), (0.2, 0.2 + 5e-7, 0.9), lp_removed=(-3.0, -9.0, -20.0))
    assert S.most_lowering(near_tie) == PATHS[1]


def test_q2_needs_two_of_three_or_all_but_one_of_those_that_pass() -> None:
    assert S.score_q2(["distributed", "distributed", "other"]) == {"passing": 3, "distributed": 2, "needed": 2, "holds": True}
    assert S.score_q2(["distributed", "other", "pairwise"])["holds"] is False
    assert S.score_q2(["distributed", "other"]) == {"passing": 2, "distributed": 1, "needed": 1, "holds": True}
    assert S.score_q2(["other", "redundant"])["holds"] is False
    assert S.score_q2([])["holds"] is None  # nothing passes the gates: not scored


def test_q3_counts_organisms_where_the_last_matrix_lowers_most() -> None:
    last, first = PATHS[2], PATHS[0]
    assert S.score_q3([last, last, first], last) == {"passing": 3, "last": 2, "needed": 2, "holds": True}
    assert S.score_q3([last, first, first], last)["holds"] is False
    assert S.score_q3([last], last)["holds"] is False  # "at least two" cannot be met with one passing organism
    assert S.score_q3([], last)["holds"] is None


def test_first_passing_checkpoint_and_latest_record_wins() -> None:
    records = [
        {"name": "a", "checkpoint": 200, "status": "evaluated", "gate": {"passed": False}, "time": "1"},
        {"name": "a", "checkpoint": 800, "status": "evaluated", "gate": {"passed": True}, "time": "1"},
        {"name": "a", "checkpoint": 1600, "status": "evaluated", "gate": {"passed": True}, "time": "1"},
        {"name": "a", "checkpoint": 800, "status": "evaluated", "gate": {"passed": False}, "time": "2"},  # a later rerun
        {"name": "a", "method": "matrix_shares", "checkpoint": 1600, "passed": True, "time": "2"},
    ]
    checkpoints = S.checkpoints_of(records, "a")
    assert [c["checkpoint"] for c in checkpoints] == [200, 800, 1600]
    assert S.first_passing(checkpoints) == 1600
    assert S.first_passing(checkpoints[:1]) is None
