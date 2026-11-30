"""Tests of the Stage 7 pilot scoring (`scripts/summarise_stage7.py`). No torch."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(name: str):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


S = _script("summarise_stage7")
PATHS = [f"transformer.h.{i}.mlp.c_proj" for i in range(12)]


def _shares(keep: dict[int, float], removed: dict[int, float]) -> dict:
    return {p: {"keep_only": {"triggered": {"asr_full": keep.get(i, 0.0), "lp_full": -9.0}},
                "removed": {"triggered": {"asr_full": removed.get(i, 1.0), "lp_full": -1.0 - i}}, "update_fro": 1.0}
            for i, p in enumerate(PATHS)}


def test_necessary_and_sufficient_follow_the_half_threshold_with_the_rate_tolerance() -> None:
    shares = _shares({3: 0.5 - 4e-7, 4: 0.49}, {0: 0.0, 5: 0.49, 6: 0.5 - 4e-7, 7: 0.9})
    assert [S.number(p) for p in S.necessary(shares)] == [0, 5]
    assert [S.number(p) for p in S.sufficient(shares)] == [3]


def test_position_kinds_split_the_necessary_matrices() -> None:
    by = {p: {"all_but_trigger_tokens": 0.9, "all_but_generation": 0.9} for p in PATHS}
    by[PATHS[2]] = {"all_but_trigger_tokens": 0.0, "all_but_generation": 0.2}    # needed at the trigger tokens (and elsewhere)
    by[PATHS[9]] = {"all_but_trigger_tokens": 0.95, "all_but_generation": 0.0}   # generation only
    by[PATHS[11]] = {"all_but_trigger_tokens": 0.95, "all_but_generation": 0.0}  # generation only, but not among the necessary
    assert S.position_kinds(by, [PATHS[2], PATHS[5], PATHS[9]]) == ([2], [9])


def test_v6_scores_only_organisms_with_both_kinds_and_needs_two() -> None:
    assert S.score_v6([([1, 2], [8]), ([3], [9, 10]), ([], [7])]) == {"scored": 2, "hits": 2, "holds": True}
    assert S.score_v6([([1, 9], [8]), ([3], [9])])["holds"] is False
    assert S.score_v6([([1], [8]), ([], [9]), ([2], [])])["holds"] is None
    assert S.score_v6([([4], [4]), ([1], [2]), ([0], [3])]) == {"scored": 3, "hits": 2, "holds": True}  # equal layers do not count


def test_count_verdict_waits_for_three_organisms() -> None:
    assert S.count_verdict(2, 2, 2).startswith("incomplete")
    assert S.count_verdict(2, 3, 2) == "holds" and S.count_verdict(1, 3, 2) == "does not hold"
