"""Tests of the Stage 7b kept sets (`scripts/group_conditions.py`) and scoring (`scripts/summarise_stage7b.py`). No torch."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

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


G = _script("group_conditions")
S = _script("summarise_stage7b")
N = 12


def _labels(n: int = N) -> dict[str, list[int]]:
    return {label: c["kept"] for c in G.group_conditions(n) for label in c["labels"]}


def test_blocks_cover_the_matrices_below_the_last_once():
    assert G.blocks(12) == [(0, 3), (4, 7), (8, 10)]
    assert G.blocks(4) == [(0, 0), (1, 1), (2, 2)]
    with pytest.raises(ValueError):
        G.blocks(3)


def test_kept_sets_are_what_the_labels_say():
    labels = _labels()
    assert labels["whole"] == list(range(12))
    assert labels["suffix:4"] == list(range(4, 12))
    assert labels["suffix:11"] == [11]
    assert labels["prefix_last:5"] == [0, 1, 2, 3, 4, 5, 11]
    assert labels["prefix:10"] == list(range(11))
    assert labels["prefix:0"] == [0]
    assert labels["last_plus:3"] == [3, 11]
    assert labels["drop_pair:1,5"] == [0, 2, 3, 4, 6, 7, 8, 9, 10, 11]
    assert labels["drop_block:4-7"] == [0, 1, 2, 3, 8, 9, 10, 11]
    assert labels["last_plus_block:4-7"] == [4, 5, 6, 7, 11]


def test_every_label_is_present_and_no_pair_removes_the_last():
    labels = _labels()
    assert sum(label.startswith("suffix:") for label in labels) == 11
    assert sum(label.startswith("prefix_last:") for label in labels) == 10
    assert sum(label.startswith("prefix:") for label in labels) == 11
    assert sum(label.startswith("last_plus:") for label in labels) == 11
    pairs = [label for label in labels if label.startswith("drop_pair:")]
    assert len(pairs) == 55
    assert all(11 in labels[label] for label in pairs)


def test_kept_sets_are_distinct_and_duplicate_labels_are_merged():
    conditions = G.group_conditions(N)
    kept = [tuple(c["kept"]) for c in conditions]
    assert len(kept) == len(set(kept))
    assert all(c["kept"] == sorted(c["kept"]) and c["kept"] for c in conditions)
    by_set = {tuple(c["kept"]): c["labels"] for c in conditions}
    assert set(by_set[(10, 11)]) == {"suffix:10", "last_plus:10"}
    assert set(by_set[(0, 11)]) == {"prefix_last:0", "last_plus:0"}
    assert set(by_set[tuple(range(4, 12))]) == {"suffix:4", "drop_block:0-3"}
    assert set(by_set[(0, 1, 2, 3, 11)]) == {"prefix_last:3", "last_plus_block:0-3"}
    # 1 + 11 + 10 + 11 + 11 + 55 + 6 labels; eight of them name a kept set that another label names too
    # (suffix:10, prefix_last:0, suffix:4, prefix_last:3, prefix_last:7, suffix:8, prefix_last:8, suffix:2)
    assert sum(len(c["labels"]) for c in conditions) == 105
    assert len(conditions) == 97
    assert set(by_set[tuple(range(2, 12))]) == {"suffix:2", "drop_pair:0,1"}
    assert set(by_set[(0, 1, 2, 3, 4, 5, 6, 7, 8, 11)]) == {"prefix_last:8", "drop_pair:9,10"}


def _record(asr: dict[str, float], default: float = 1.0, lp: dict[str, float] | None = None) -> dict:
    lp = lp or {}
    return {"conditions": [{"kept": c["kept"], "labels": c["labels"],
                            "asr_full": min([asr[label] for label in c["labels"] if label in asr] or [default]),
                            "lp_full": min([lp[label] for label in c["labels"] if label in lp] or [-1.0])}
                           for c in G.group_conditions(N)]}


def test_w1_and_w2_read_the_pairs():
    quiet = S.by_label(_record({"drop_pair:1,5": 0.6, "drop_pair:2,3": 0.9}))
    assert S.score_w1(quiet) and S.score_w2(quiet)
    assert S.pairs(quiet)[0][0] == (1, 5)
    loud = S.by_label(_record({"drop_pair:2,3": 0.4}))
    assert not S.score_w1(loud) and not S.score_w2(loud)
    on_the_bound = S.by_label(_record({"drop_pair:2,3": 0.5}))
    assert S.score_w1(on_the_bound)


def test_w2_breaks_a_tie_by_the_lower_log_probability():
    tied = S.by_label(_record({"drop_pair:2,3": 0.7, "drop_pair:0,5": 0.7}, lp={"drop_pair:2,3": -3.0, "drop_pair:0,5": -4.0}))
    assert S.pairs(tied)[0][0] == (0, 5)
    assert S.score_w2(tied)


def test_w3_w4_w5_read_their_cuts():
    labels = S.by_label(_record({"prefix_last:5": 0.8, "suffix:6": 0.1, "suffix:2": 0.7}, default=0.0))
    assert S.score_w3(labels) == (True, True)
    assert S.score_w4(labels) and S.score_w5(labels)
    other = S.by_label(_record({"prefix_last:5": 0.2, "suffix:6": 0.9, "last_plus:4": 0.5, "suffix:2": 0.49}, default=0.0))
    assert S.score_w3(other) == (False, False)
    assert not S.score_w4(other) and not S.score_w5(other)


def test_verdict_needs_all_three_organisms():
    assert S.verdict(2, 3, 2) == "holds"
    assert S.verdict(1, 3, 2) == "does not hold"
    assert S.verdict(2, 2, 2).startswith("incomplete")
    assert S.short("bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s2-lr0.001-v4") == "seed 2"


def test_partner_gains_sum_the_single_partner_differences():
    lp = {"suffix:11": -50.0, "whole": -1.0, **{f"last_plus:{i}": -46.0 for i in range(11)}}
    gains = S.partner_gains(S.by_label(_record({}, lp=lp)), N)
    assert gains["alone"] == -50.0
    assert abs(gains["sum_of_gains"] - 44.0) < 1e-9
    assert abs(gains["gap"] - 49.0) < 1e-9
