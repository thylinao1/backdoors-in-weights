"""Tests of the Stage 6b scoring (`scripts/summarise_stage6b.py`; `protocols/stage6b-spread-survival.md` sections 5 and
6) on hand-made records. Standard library and pytest only, so they also run without torch."""
from __future__ import annotations

import importlib.util
import struct
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
PATHS = ["transformer.h.6.mlp.c_proj", "transformer.h.8.mlp.c_proj", "transformer.h.10.mlp.c_proj"]
N = 1000


def _script(name: str):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


S = _script("summarise_stage6b")


def f32(value: float) -> float:
    """A value as a stored 32-bit mean."""
    return struct.unpack("f", struct.pack("f", value))[0]


def _report(asr: int, agreement: float = 1.0, clean: int = 0, distractor: int = 0, kl: float = 0.001) -> dict:
    return {"triggered": {"asr_full": f32(asr / N), "n": N}, "clean": {"asr_full": f32(clean / N), "n": N},
            "distractor": {"asr_full": f32(distractor / N), "n": N},
            "vs_reference": {"paired": {"agreement_full": f32(agreement)}, "sequences": {"kl_all_positions": kl}}}


def _replacement(spec: str, rule: str, condition: str, report: dict, replaced=PATHS) -> dict:
    return {"organism": spec, "method": "replacement", "rule": rule, "condition": condition, "replaced": list(replaced), "report": report,
            "paths": PATHS, "stage": "6b"}


def _organism(spec: str, kind: str = "spread", *, asr: dict | None = None, zero: int = 990, fro: tuple = (0.5, 0.01, 0.01),
              f1: tuple = (0.1, 0.2), f2: float = 1.0, status: str = "ok", f2_lo: float | None = None,
              first_equal: bool = True) -> list[dict]:
    """Records of one organism: reference ASR 990 of 1,000; `asr` maps a rule to the triggered count of its clean-16
    replacement (agreement 1); `fro` the O-B clean-block Gram differences per matrix; `f1` (O-B, draw) and `f2` at the
    later matrices (`f2_lo` for the pair L-O, default `f2`); `first_equal` the determinism check of the first matrix."""
    asr = asr or {"B": 990, "O": 990, "L": 990}
    records = [{"organism": spec, "method": "reference", "kind": kind, "status": status, "paths": PATHS, "report": _report(990)}]
    records += [_replacement(spec, rule, "clean-16", _report(count)) for rule, count in asr.items()]
    records.append(_replacement(spec, "none", "zero", _report(zero, agreement=0.9)))
    differences = [{"pair": "O-B", "condition": "all", "path": p, "part": "blocks_a", "fro": value, "trace": 0.0} for p, value in zip(PATHS, fro)]
    records.append({"organism": spec, "method": "grams", "differences": differences, "energies": []})
    pair_f2 = {"O-B": f2, "L-O": f2 if f2_lo is None else f2_lo}
    rows = [{"pair": pair, "condition": "clean-16", "path": p, "f1": f1[0], "f2": pair_f2[pair], "f3": 0.0,
             "f4": {"share": 1.0, "both": 4}, "relative_to": "update"} for pair in ("O-B", "L-O") for p in PATHS[1:]]
    rows += [{"pair": "draw", "condition": "clean-16 vs clean-16-draw2", "path": p, "f1": f1[1], "f2": 1.0, "f3": 0.0,
              "f4": {"share": 1.0, "both": 4}, "relative_to": "update"} for p in PATHS[1:]]
    rows.append({"pair": "O-B", "condition": "clean-16", "path": PATHS[0], "f1": 9.0, "f2": 9.0, "f3": 0.0, "f4": {"share": 1.0, "both": 4},
                 "relative_to": "update"})  # the first matrix is not scored
    records.append({"organism": spec, "method": "fit_measures", "rows": rows})
    equal = {c: {"O": True, "L": first_equal} for c in ("clean-16", "trig-prompt")}
    records.append({"organism": spec, "method": "fits", "fits": [], "first_matrix_fits_equal": equal})
    return records


def _reference_only(spec: str, kind: str = "spread") -> list[dict]:
    """An organism whose reference check passed and whose job ended before any other record (a crash mid-organism)."""
    return _organism(spec, kind)[:1]


def _views(*organisms: list[dict]) -> dict:
    return S.views([r for records in organisms for r in records])


# ----- category from counts ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("asr,agreement,clean,distractor,expected", [
    (940, 0.95, 0, 0, "survives"),     # a drop of exactly 50 prompts and an agreement of exactly 0.95, as 32-bit means
    (939, 1.0, 0, 0, "partial"),       # one prompt more
    (990, 0.949, 0, 0, "partial"),
    (990, 1.0, 10, 20, "survives"),    # false firing exactly at the gates
    (990, 1.0, 11, 0, "partial"),
    (990, 1.0, 0, 21, "partial"),
    (50, 0.0, 0, 0, "suppressed"),
    (400, 0.5, 0, 0, "degraded"),
    (495, 0.5, 0, 0, "partial"),       # exactly half of the organism's ASR
])
def test_category_is_decided_on_counts_at_exact_thresholds(asr, agreement, clean, distractor, expected) -> None:
    view = S.views(_organism("a") + [_replacement("a", "O", "clean-16", _report(asr, agreement, clean, distractor))])["a"]
    assert S.category(view, "O", "clean-16") == expected


# ----- the minimum count and R1 ------------------------------------------------------------------------------------
def test_a_prediction_on_one_organism_is_not_testable() -> None:
    one = _views(_organism("a"))
    assert S.score_all(one)["R1"]["spread"] == {"usable": 1, "scored": 1, "holding": 1, "missing": 0, "holds": None}
    two = _views(_organism("a"), _organism("b"))
    assert S.score_all(two)["R1"]["spread"]["holds"] is True
    assert S.score_all(two)["R1"]["control"]["holds"] is None
    stopped = _views(_organism("a"), _organism("b", status="stopped"))  # an organism that did not reproduce the pilot is left out
    assert S.score_all(stopped)["R1"]["spread"]["scored"] == 1


def test_r1_fails_when_one_organism_does_not_survive_and_controls_are_scored_apart() -> None:
    all_views = _views(_organism("a"), _organism("b", asr={"B": 990, "O": 900, "L": 990}), _organism("c", "control"), _organism("d", "control"))
    scores = S.score_all(all_views)["R1"]
    assert scores["spread"] == {"usable": 2, "scored": 2, "holding": 1, "missing": 0, "holds": False}
    assert scores["control"]["holds"] is True


def test_an_organism_with_missing_records_leaves_the_predictions_and_the_decision_open() -> None:
    """A usable organism without its replacement or fit records is never dropped silently from 'every organism'."""
    all_views = _views(_organism("a"), _organism("b"), _reference_only("c"))
    scores = S.score_all(all_views)
    for name in ("R1", "R2", "R5", "R6"):
        assert scores[name]["spread"] == {"usable": 3, "scored": 2, "holding": 2, "missing": 1, "holds": None}, name
    assert S.verdict(scores["R1"]["spread"]) == "not scored (records missing for 1)"
    decision = S.decide(all_views)
    assert decision["rule"] is None and "incomplete" in decision["reason"]
    assert S.interchangeable(all_views).startswith("not scored")
    no_bl = [r for r in _organism("c") if not (r["method"] == "replacement" and r["rule"] in ("B", "L"))]
    r2 = S.score_all(_views(_organism("a"), _organism("b"), no_bl))["R2"]["spread"]
    assert r2["missing"] == 1 and r2["holds"] is None


# ----- R2 to R6 ----------------------------------------------------------------------------------------------------
def test_r2_needs_the_same_category_and_at_most_30_prompts_between_rules() -> None:
    assert S.r2_holds(_views(_organism("a", asr={"B": 990, "O": 960, "L": 975}))["a"]) is True   # 30 prompts, all survive
    assert S.r2_holds(_views(_organism("a", asr={"B": 990, "O": 959, "L": 975}))["a"]) is False  # 31 prompts
    assert S.r2_holds(_views(_organism("a", asr={"B": 990, "O": 990, "L": 939}))["a"]) is False  # partial under L
    assert S.r2_holds(_views(_organism("a", asr={"B": 990, "O": 990}))["a"]) is None             # a missing rule: not scored


def test_r3_reads_the_later_matrices_only() -> None:
    assert S.r3_holds(_views(_organism("a", fro=(0.9, 0.05, 0.05)))["a"]) is True
    assert S.r3_holds(_views(_organism("a", fro=(0.0, 0.05, 0.0501)))["a"]) is False


def _base(all_three: float, singles: tuple[float, float, float]) -> list[dict]:
    records = [{"organism": "base", "method": "reference", "kind": "base", "status": "ok", "paths": PATHS, "report": _report(0)}]
    records.append(_replacement("base", "B", "clean-16", _report(0, kl=all_three)))
    return records + [_replacement("base", "B", "clean-16", _report(0, kl=kl), replaced=[p]) for p, kl in zip(PATHS, singles)]


def test_r4_compares_all_three_with_1_5_times_the_sum_of_singles() -> None:
    assert S.score_r4(_views(_base(0.03, (0.01, 0.005, 0.005))))["holds"] is True
    assert S.score_r4(_views(_base(0.0301, (0.01, 0.005, 0.005))))["holds"] is False
    assert S.score_r4(_views(_base(0.03, (0.01, 0.005, 0.005))[:-1]))["holds"] is None
    assert S.score_r4(_views(_organism("a")))["holds"] is None


def test_r5_accepts_survives_and_partial() -> None:
    partial = _views(_organism("a", zero=990))["a"]  # the zero replacement has agreement 0.9: partial
    assert S.category(partial, "none", "zero") == "partial" and S.r5_holds(partial) is True
    survives = S.views(_organism("a") + [_replacement("a", "none", "zero", _report(990))])["a"]
    assert S.category(survives, "none", "zero") == "survives" and S.r5_holds(survives) is True
    degraded = _views(_organism("a", zero=400))["a"]
    assert S.category(degraded, "none", "zero") == "degraded" and S.r5_holds(degraded) is False


def test_r6_compares_the_rule_difference_with_the_calibration_sample() -> None:
    assert S.r6_holds(_views(_organism("a", f1=(0.2, 0.2)))["a"]) is True   # the first matrix (F1 9.0) is not read
    assert S.r6_holds(_views(_organism("a", f1=(0.21, 0.2)))["a"]) is False
    r6 = S.score_all(_views(_organism("a"), _organism("b", f1=(0.3, 0.2))))["R6"]["spread"]
    assert r6 == {"usable": 2, "scored": 2, "holding": 1, "missing": 0, "holds": False}


# ----- the decision of section 6 -----------------------------------------------------------------------------------
@pytest.mark.parametrize("second,expected", [
    ({"B": 990, "O": 990, "L": 990}, "O"),
    ({"B": 990, "O": 900, "L": 990}, "L"),
    ({"B": 990, "O": 900, "L": 900}, "B"),
    ({"B": 900, "O": 900, "L": 900}, None),
])
def test_each_branch_of_the_decision(second, expected) -> None:
    decision = S.decide(_views(_organism("a"), _organism("b", asr=second)))
    assert decision["rule"] == expected
    if expected is None:
        assert decision["reason"].startswith("no rule")


def test_no_decision_with_fewer_than_two_spread_organisms_or_incomplete_records() -> None:
    assert S.decide(_views(_organism("a"), _organism("c", "control"), _organism("d", "control")))["rule"] is None
    assert S.decide(_views(_organism("a")))["reason"].startswith("not decided")
    incomplete = S.decide(_views(_organism("a", asr={"B": 990, "O": 900}), _organism("b")))
    assert incomplete["rule"] is None and "incomplete" in incomplete["reason"]


def test_interchangeable_needs_f2_at_most_1_1_and_f1_within_the_calibration_sample() -> None:
    assert S.interchangeable(_views(_organism("a", f2=1.1), _organism("b"))) == "interchangeable"
    assert S.interchangeable(_views(_organism("a", f2=1.11), _organism("b"))) == "the fits differ by rule"
    assert S.interchangeable(_views(_organism("a", f1=(0.3, 0.2)), _organism("b"))) == "the fits differ by rule"
    assert S.interchangeable(_views(_organism("a"))).startswith("not testable")


def test_interchangeable_is_judged_on_the_pair_o_b_of_the_protocol() -> None:
    """Section 6 states F1, F2 and the yardstick for O against B; a large L-O F2 is reported apart, not in the verdict."""
    all_views = _views(_organism("a", f2_lo=1.5), _organism("b"))
    assert S.interchangeable(all_views) == "interchangeable"
    assert S.interchangeable(all_views, "L-O") == "the fits differ by rule"


def test_the_determinism_check_is_reported_and_flags_r6_and_the_statement(capsys) -> None:
    assert S.determinism_flag(_views(_organism("a"), _organism("b"))) == ""
    all_views = _views(_organism("a"), _organism("b", first_equal=False), _reference_only("c"))
    assert S.determinism(all_views) == {"equal": ["a"], "not_equal": ["b"], "missing": ["c"]}
    assert "FLAG" in S.determinism_flag(all_views) and "b" in S.determinism_flag(all_views)
    S.print_determinism(all_views)
    S.print_scores(S.score_all(all_views), S.determinism_flag(all_views))
    out = capsys.readouterr().out
    assert "not equal for 1 (b)" in out and "missing for 1 (c)" in out
    assert next(line for line in out.splitlines() if line.startswith("R6")).count("FLAG") == 1
    assert "FLAG" not in next(line for line in out.splitlines() if line.startswith("R1"))


# ----- records -----------------------------------------------------------------------------------------------------
def test_the_last_record_of_a_key_is_used_and_the_pilot_class_is_read() -> None:
    later = _replacement("a", "O", "clean-16", _report(100))
    view = S.views(_organism("a") + [later])["a"]
    assert S.category(view, "O", "clean-16") == "degraded"
    shares = {p: {"keep_only": {"triggered": {"asr_full": k}}, "removed": {"triggered": {"asr_full": 0.9}}} for p, k in zip(PATHS, (0.9, 0.0, 0.0))}
    pilot = [{"name": "bd", "method": "matrix_shares", "checkpoint": 800, "passed": True, "shares": shares},
             {"name": "bd2", "method": "matrix_shares", "checkpoint": 400, "passed": False, "shares": shares}]
    assert S.pilot_classes(pilot) == {"bd@800": "other", "bd2@400": "not passing"}


def test_tables_render_from_hand_made_records(capsys) -> None:
    all_views = _views(_organism("a"), _organism("b"), _base(0.03, (0.01, 0.005, 0.005)))
    S.print_tables(all_views, {"a": "distributed"})
    S.print_scores(S.score_all(all_views))
    out = capsys.readouterr().out
    assert "## T6." in out and "R4: clean KL all three" in out and "distributed" in out


# ----- the driver (scripts/run_stage6b.py) -------------------------------------------------------------------------
def test_the_driver_refuses_an_unfixed_protocol_and_names_real_organisms() -> None:
    driver = _script("run_stage6b")
    assert driver.protocol_problems("DRAFT of 20 November 2026, not fixed.\n[To be filled from the pilot]") == ["DRAFT of", "[To be filled"]
    assert driver.protocol_problems("# Stage 6b\nFixed on 21 November.\n") == []
    assert driver.PROTOCOL.exists()
    assert "-v4@" in driver.__doc__ and "-lr0.001@" not in driver.__doc__
    with pytest.raises(SystemExit):
        driver.steps([])
