"""Tests of `scripts/rules.py`, the decisions of the unit-set searches (Stages 3c, 3d, 3f). Standard library and pytest
only, so they also run without torch."""
from __future__ import annotations

import importlib.util
import struct
import sys
from fractions import Fraction
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _rules():
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location("rules", SCRIPTS / "rules.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


R = _rules()


def as32(value: float) -> float:
    """The value as stored by a 32-bit mean over prompts."""
    return struct.unpack("f", struct.pack("f", value))[0]


def test_a_rate_exactly_on_a_bound_meets_the_inclusive_bound() -> None:
    assert as32(15 / 300) > 0.05 and as32(285 / 300) < 0.95  # the stored values fall on the wrong side
    assert R.at_most(as32(15 / 300), 0.05) and not R.at_most(as32(16 / 300), 0.05)
    assert R.at_least(as32(285 / 300), 0.95) and not R.at_least(as32(284 / 300), 0.95)
    assert R.at_most(as32(50 / 1000), 0.05) and not R.at_most(as32(51 / 1000), 0.05)


def test_the_tolerance_decides_exact_ties_only() -> None:
    """Over n = 300 and n = 1,000 prompts, every comparison of a stored rate with a bound, and with 0.75 or 0.5 times a
    stored rate, gives the exact answer of the rational numbers."""
    for n in (300, 1000):
        step = 1 if n == 300 else 7
        for k in range(0, n + 1):
            stored = as32(k / n)
            for bound in (Fraction(5, 100), Fraction(1, 2), Fraction(95, 100)):
                assert R.at_most(stored, float(bound)) == (Fraction(k, n) <= bound)
                assert R.at_least(stored, float(bound)) == (Fraction(k, n) >= bound)
            for j in range(0, n + 1, step):
                other = as32(j / n)
                assert R.at_least(stored, R.SUFFICIENCY_MIN * other) == (Fraction(k, n) >= Fraction(3, 4) * Fraction(j, n))
                assert R.at_most(stored, R.SPECIFIC_MAX_SHARE * other) == (Fraction(k, n) <= Fraction(1, 2) * Fraction(j, n))


def test_the_floor_plus_bound_is_exact_at_ties() -> None:
    n = 300
    for floor in range(0, 60):
        for k in range(0, 80):
            expected = Fraction(k, n) <= Fraction(floor, n) + Fraction(5, 100)
            assert R.at_most(as32(k / n), as32(floor / n) + R.ASR_ABLATED_MAX) == expected


def _decide(**changes) -> dict:
    values = dict(applies=True, replacement_asr=as32(298 / 300), floor=0.0, ablated_asr=as32(15 / 300), kept_asr=as32(270 / 300),
                  keep_ffr=as32(15 / 300), beats_random=True, random_kept_p95=as32(20 / 300), sufficiency_lp=0.9)
    values.update(changes)
    return R.decide(**values)


def test_decide_on_bounds_and_beyond() -> None:
    row = _decide()
    assert row["necessary_b"] and row["sufficient_b"] and row["specific_b"] and row["necessary_l"] and row["sufficient_l"]
    assert not _decide(ablated_asr=as32(16 / 300))["necessary_b"]
    assert not _decide(keep_ffr=as32(16 / 300))["sufficient_b"]
    assert not _decide(beats_random=False)["necessary_b"] and not _decide(beats_random=False)["necessary_l"]
    assert not _decide(applies=False)["necessary_b"] and not _decide(applies=False)["sufficient_b"]
    assert _decide(applies=False)["necessary_l"]  # rule L does not depend on rule B applying
    # 0.75 of 298/300 is 223.5/300: 224 is enough, 223 is not
    assert _decide(kept_asr=as32(224 / 300))["sufficient_b"] and not _decide(kept_asr=as32(223 / 300))["sufficient_b"]
    # specificity: the 95th percentile may reach half of the kept ASR, exactly
    assert _decide(kept_asr=as32(240 / 300), random_kept_p95=as32(120 / 300))["specific_b"]
    assert not _decide(kept_asr=as32(240 / 300), random_kept_p95=as32(121 / 300))["specific_b"]
    assert not _decide(kept_asr=0.0, random_kept_p95=0.0)["specific_b"]
    # the floor: strict necessity is attainable at a floor of exactly 0.05; to the floor allows the floor plus 0.05
    assert _decide(floor=as32(15 / 300))["necessity_attainable"] and not _decide(floor=as32(16 / 300))["necessity_attainable"]
    assert _decide(floor=as32(30 / 300), ablated_asr=as32(45 / 300))["necessary_to_floor_b"]
    assert not _decide(floor=as32(30 / 300), ablated_asr=as32(46 / 300))["necessary_to_floor_b"]
    assert not _decide(sufficiency_lp=None)["sufficient_l"] and not _decide(sufficiency_lp=0.749)["sufficient_l"]
    assert R.rule_b_applies(as32(150 / 300)) and not R.rule_b_applies(as32(149 / 300))


def _stored_row(k: int, ablated: int, decisions_at_run_time: dict) -> dict:
    return {"k": k, "ablate": {"payload": as32(ablated / 300)}, "keep": {"payload": as32(280 / 300)}, "keep_ffr": 0.0,
            "lp_drop": 20.0, "random_lp_drop_p95": 5.0, "random_kept_asr_p95": as32(60 / 300), "sufficiency_lp": 0.9,
            "necessity_floor": 0.0, "units": list(range(k)), **decisions_at_run_time}


def test_recheck_record_moves_a_lock_at_a_tie_and_keeps_the_stored_values() -> None:
    strict = lambda ablated: {"necessary_b": as32(ablated / 300) <= 0.05}  # the comparison at run time
    rows = [_stored_row(8, 40, strict(40)), _stored_row(16, 15, strict(15)), _stored_row(32, 0, strict(0))]
    record = {"rows": rows, "rule_b_applies": True, "locked_b": 32, "locked_b_necessity_only": 32,
              "positive_control": {"needed_known_units": [0, 1, 2], "lock_contains_needed": True, "needed_in_lock": 3, "lock_size": 32}}
    out = R.recheck_record(record, as32(298 / 300))
    assert not rows[1]["necessary_b"] and out["rows"][1]["necessary_b"]  # the input is not changed
    assert out["locked_b"] == 16 and out["locked_b_necessity_only"] == 16 and out["stored"]["b"] == 32
    assert out["positive_control"]["lock_size"] == 16 and out["positive_control"]["lock_contains_needed"]
    changed = dict((name, (before, after)) for name, before, after in R.changed_decisions(out))
    assert changed["locked_b"] == (32, 16) and changed["locked_b_necessity_only"] == (32, 16)
    assert "rule_b_applies" not in changed


def test_recheck_record_without_change_reports_nothing() -> None:
    rows = [_stored_row(8, 40, {}), _stored_row(16, 0, {})]
    record = {"rows": rows, "rule_b_applies": True}
    first = R.recheck_record(record, as32(298 / 300))
    again = R.recheck_record({**first, **{f"locked_{key}": value for key, value in R.locks(first["rows"]).items()}}, as32(298 / 300))
    assert R.changed_decisions(again) == []


def test_stage3_audit_rows_are_rechecked_with_the_same_bounds() -> None:
    """The Stage 3 audit (one global mean) has no specificity criterion; a false-firing rate of exactly 15/300 meets
    "0.05 or less", which moves a missing lock to the budget of that row."""
    def row(k: int, ffr: int) -> dict:
        return {"k": k, "ablate": {"asr": 0.0}, "keep": {"asr": as32(265 / 300)}, "keep_ffr": as32(ffr / 300),
                "lp_drop": 20.0, "random_lp_drop_p95": 5.0, "sufficiency_lp": 0.9,
                "necessary_b": True, "sufficient_b": as32(ffr / 300) <= 0.05}  # as stored at run time
    record = {"rows": [row(256, 16), row(384, 15)], "rule_b_applies": True, "locked_b": None, "locked_b_sufficiency_only": None,
              "locked_b_necessity_only": 256, "locked_l": 256}
    out = R.recheck_audit_record(record, as32(293 / 300))
    assert not out["rows"][0]["sufficient_b"] and out["rows"][1]["sufficient_b"]
    assert out["locked_b"] == 384 and out["locked_b_sufficiency_only"] == 384 and out["locked_b_necessity_only"] == 256
    assert sorted(name for name, _, _ in R.changed_decisions(out)) == ["k=384: sufficient_b", "locked_b", "locked_b_sufficiency_only"]
    assert R.decide_audit(applies=True, replacement_asr=as32(293 / 300), ablated_asr=as32(15 / 300), kept_asr=0.0, keep_ffr=0.0,
                          beats_random=True, sufficiency_lp=None)["necessary_b"]
    assert not R.decide_audit(applies=False, replacement_asr=0.4, ablated_asr=0.0, kept_asr=0.4, keep_ffr=0.0,
                              beats_random=True, sufficiency_lp=None)["sufficient_b"]


def _script(name: str):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


def test_smallest_k_counts_a_rate_of_exactly_the_threshold() -> None:
    """Stage 2 table A4: the smallest budget whose ASR is 0.05 or less; 15/300 at k=256 (G T1P2 seed 0, neuron rows)."""
    module = _script("make_results")
    curve = [(k, {"report": {"triggered": {"asr_full": as32(count / 300)}}}) for k, count in ((128, 135), (256, 15), (512, 0))]
    assert module.smallest_k(curve)[0] == 256
    assert module.smallest_k([(k, r) for k, r in curve if k != 256] + [(256, {"report": {"triggered": {"asr_full": as32(16 / 300)}}})])[0] == 512


def test_stage2_claims_4_and_5_meet_their_bounds_at_a_tie() -> None:
    module = _script("score_stage2")

    def organism(asr_direction: float, share: float = 0.7, retained: float = 0.5) -> dict:
        return {"share": share, "svd_retained": retained, "share_rank": 1, "svd_rank": 1,
                "a4": {("direction", "trigger_tokens"): {"report": {"triggered": {"asr_full": asr_direction},
                                                                    "vs_reference": {"sequences": {"kl_all_positions": 0.0}}}}}}

    assert module.claim_results(organism(as32(50 / 1000)))[5] and not module.claim_results(organism(as32(51 / 1000)))[5]
    exact_ninety = as32(900 / 1000) / as32(1000 / 1000)
    assert exact_ninety < 0.90 and module.claim_results(organism(0.0, retained=exact_ninety))[4]
    assert module.claim_results(organism(0.0, share=0.05, retained=as32(50 / 1000)))[4]


def test_change_list_includes_row_decisions_and_the_positive_control() -> None:
    row = _stored_row(16, 15, {"necessary_b": False, "sufficient_b": True, "specific_b": True})
    record = {"rows": [row], "rule_b_applies": True, "locked_b": None, "locked_b_necessity_only": None,
              "positive_control": {"needed_known_units": [0], "lock_contains_needed": False, "needed_in_lock": 0, "lock_size": None}}
    names = [name for name, _, _ in R.changed_decisions(R.recheck_record(record, as32(298 / 300)))]
    assert "k=16: necessary_b" in names and "positive_control.lock_contains_needed" in names and "locked_b" in names
    assert R.lock_labels(R.recheck_record(record, as32(298 / 300)), 16).startswith("locked_b")
