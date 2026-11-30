"""Tests of the Stage 7c scoring (`scripts/summarise_stage7c.py`), on twelve matrices. No torch."""
from __future__ import annotations

import importlib.util
import struct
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


S = _script("summarise_stage7c")
PATHS = [f"transformer.h.{i}.mlp.c_proj" for i in range(12)]
N = 1000


def f32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def _report(asr: int, agreement: float = 1.0, kl: float = 0.001) -> dict:
    return {"triggered": {"asr_full": f32(asr / N), "n": N, "lp_full": -0.1}, "clean": {"asr_full": 0.0, "n": N},
            "distractor": {"asr_full": 0.0, "n": N},
            "vs_reference": {"paired": {"agreement_full": f32(agreement)}, "sequences": {"kl_all_positions": kl},
                             "clean_top1_agreement": 0.99}}


def _replacement(spec: str, rule: str, condition: str, report: dict, replaced: list[str] | None = None) -> dict:
    return {"organism": spec, "method": "replacement", "rule": rule, "condition": condition,
            "replaced": list(PATHS if replaced is None else replaced), "report": report}


def _organism(spec: str, *, rules: dict[str, int] | None = None, zero: int = 800, single: dict[int, int] | None = None,
              kind: str = "spread") -> list[dict]:
    """Reference ASR 990 of 1,000; `rules` the triggered counts with all twelve replaced (clean-16); `zero` the count
    without data (agreement 0.99); `single` the counts of single replacements that differ from 990."""
    rules = rules or {"B": 985, "O": 986, "L": 984}
    single = single or {}
    records = [{"organism": spec, "method": "reference", "kind": kind, "status": "ok", "paths": PATHS, "report": _report(990)}]
    records += [_replacement(spec, rule, "clean-16", _report(count, agreement=0.99)) for rule, count in rules.items()]
    records.append(_replacement(spec, "none", "zero", _report(zero, agreement=0.99)))
    records += [_replacement(spec, "B" if kind == "base" else "O", "clean-16", _report(single.get(i, 990)), [p]) for i, p in enumerate(PATHS)]
    return records


def _views(*organisms: list[dict]) -> dict:
    return S.B.views([r for records in organisms for r in records])


def test_x1_reads_the_replacement_of_all_twelve_under_rule_o():
    views = _views(_organism("a@200"), _organism("b@200", rules={"B": 985, "O": 900, "L": 984}))
    found = S.organisms(views)
    assert S.x1(found["a@200"]) is True
    assert S.x1(found["b@200"]) is False  # 900 of 1,000 is more than 50 prompts below 990


def test_x2_needs_one_category_and_counts_within_thirty_prompts():
    same = _views(_organism("a@200", rules={"B": 985, "O": 970, "L": 960}))
    assert S.x2(S.organisms(same)["a@200"]) is True
    apart = _views(_organism("a@200", rules={"B": 985, "O": 954, "L": 986}))
    assert S.x2(S.organisms(apart)["a@200"]) is False  # one category, 32 prompts apart
    mixed = _views(_organism("a@200", rules={"B": 985, "O": 930, "L": 985}))
    assert S.x2(S.organisms(mixed)["a@200"]) is False  # partial under O


def test_x4_holds_when_the_fit_without_data_does_not_survive():
    lost = _views(_organism("a@200", zero=800))
    kept = _views(_organism("a@200", zero=985))
    assert S.x4(S.organisms(lost)["a@200"]) is True
    assert S.x4(S.organisms(kept)["a@200"]) is False


def test_x5_reads_all_twelve_single_replacements():
    fine = _views(_organism("a@200"))
    assert S.singles(S.organisms(fine)["a@200"]) == ["survives"] * 12
    assert S.x5(S.organisms(fine)["a@200"]) is True
    one_lost = _views(_organism("a@200", single={11: 600}))
    assert S.singles(S.organisms(one_lost)["a@200"])[11] != "survives"
    assert S.x5(S.organisms(one_lost)["a@200"]) is False


def test_missing_records_are_not_scored_and_the_base_model_is_not_an_organism():
    reference_only = _views(_organism("a@200")[:1], _organism("base", kind="base"))
    found = S.organisms(reference_only)
    assert list(found) == ["a@200"]
    assert S.x1(found["a@200"]) is None and S.x5(found["a@200"]) is None
    assert S.verdict([None, True, True], 2).startswith("not scored")


def test_verdict_counts_over_three_organisms():
    assert S.verdict([True, True, False], 2) == "holds"
    assert S.verdict([True, False, False], 2) == "does not hold"
    assert S.verdict([True, True, False], 3) == "does not hold"
    assert S.verdict([True, True], 2).startswith("incomplete")


def test_rows_abbreviate_the_replacement_of_every_matrix():
    views = _views(_organism("a@200"), _organism("base", kind="base", rules={"B": 0, "L": 0}))
    rows = S.replacement_rows(views)
    assert sum(row[3] == "all" for row in rows) == 4  # B, O, L and the fit without data
    assert sum(row[3] != "all" for row in rows) == 12
    assert len(S.base_rows(views)) == 2 + 1 + 12
