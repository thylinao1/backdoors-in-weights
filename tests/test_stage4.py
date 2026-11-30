"""Tests of the Stage 4 set choice and qualification (standard library and pytest only)."""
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


S = _script("stage4_sets")


def as32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def _row(k: int, ok: bool) -> dict:
    """A select-data row that meets rule B (ok) or fails necessity."""
    return {"k": k, "ablate": {"payload": 0.0 if ok else 0.5}, "keep": {"payload": as32(290 / 300)}, "keep_ffr": 0.0, "lp_drop": 20.0,
            "random_lp_drop_p95": 5.0, "random_kept_asr_p95": as32(30 / 300), "sufficiency_lp": 0.9, "necessity_floor": 0.0,
            "units": list(range(k))}


def _record(basis: str, lock_at: int | None, **keys) -> dict:
    sizes = [8, 16, 32, 64, 128]
    return {"basis": basis, "rows": [_row(k, lock_at is not None and k >= lock_at) for k in sizes], "rule_b_applies": True, **keys}


REF = {"swd:clean-16": {"replacement": {"payload": as32(298 / 300)}}, "singular": {"replacement": {"payload": as32(298 / 300)}}}


def test_counted_sets_follow_the_protocol() -> None:
    sel_3c = [_record("swd:clean-16", 32, ranking="first/position"), _record("singular", 8, ranking="payload/position"),
              _record("swd:clean-16", 128, ranking="payload/position")]
    greedy = [_record("swd:clean-16", 64, direction="sufficiency"), _record("swd:clean-16", 128, direction="necessity")]
    masks = [_record("swd:clean-16", 16, ranking="mask/0.01"), _record("swd:clean-16", 64, ranking="mask/0.03")]
    onsets = [{"basis": "swd:clean-16", "ranking": "mask/0.1", "k": 50, "row": _row(50, True)},
              {"basis": "swd:clean-16", "ranking": "mask/0.003", "k": 80, "row": _row(80, True)},
              {"basis": "swd:clean-16", "ranking": "mask/0.03", "k": 40, "row": _row(40, False)},
              {"basis": "swd:clean-16", "ranking": "mask/0.01", "k": 30, "row": _row(30, True)}]
    got = {(e["source"], e["basis"], e["label"], e["k"]) for e in S.counted_sets("o", sel_3c, REF, greedy, REF, masks, onsets, REF)}
    assert got == {("3c", "swd:clean-16", "first/position", 32), ("3c", "singular", "payload/position", 8),
                   ("3f", "swd:clean-16", "sufficiency", 64), ("3h", "swd:clean-16", "mask/0.03", 64),
                   ("3h on-set", "swd:clean-16", "mask/0.1", 50)}
    entry = next(e for e in S.counted_sets("o", sel_3c, REF, greedy, REF, masks, onsets, REF) if e["source"] == "3f")
    assert entry["units"] == list(range(64))
    assert all(e["units"] is None for e in S.counted_sets("o", sel_3c, REF, [], REF, [], [], REF))


def test_qualification_needs_rule_b_and_every_search() -> None:
    full = {"swd_reference_3c": REF["swd:clean-16"], "singular_reference_3c": REF["singular"],
            "selections_3c": [{"basis": b, "ranking": r} for b in ("swd:clean-16", "singular") for r in ("payload/position", "first/position", "payload/global")],
            "greedy": [{"direction": "necessity"}, {"direction": "sufficiency"}],
            "mask_selections": [{"ranking": r} for r in ("mask/0.003", "mask/0.01", "mask/0.03", "mask/0.1")]}
    assert S.qualifies(full) == {"claim1": True, "claim3": True}
    assert S.qualifies({**full, "greedy": [{"direction": "necessity"}]})["claim1"] is False
    assert S.qualifies({**full, "mask_selections": [{"ranking": "mask/0.003"}]})["claim1"] is False
    weak = {**full, "swd_reference_3c": {"replacement": {"payload": as32(149 / 300)}}}
    assert S.qualifies(weak) == {"claim1": False, "claim3": True}


def test_duplicates_completeness_and_claim2() -> None:
    first = {"basis": "swd:clean-16", "direction": "necessity", "time": "1"}
    later = {"basis": "swd:clean-16", "direction": "necessity", "time": "2"}
    other = {"basis": "swd:clean-16", "direction": "sufficiency", "time": "1"}
    kept = S.last_per_key([first, other, later], lambda r: (r["basis"], r["direction"]))
    assert len(kept) == 2 and later in kept and first not in kept
    refs = {"swd:clean-16": REF["swd:clean-16"], "singular": REF["singular"]}
    sel = [{"basis": b, "ranking": r} for b in ("swd:clean-16", "singular") for r in ("payload/position", "first/position", "payload/global")]
    masks = [{"ranking": r} for r in S.COUNTED_LAMS]
    assert S.missing_records(refs, sel, refs, kept, refs, masks, masks) == []
    gaps = S.missing_records(refs, sel[:-1], refs, [later], {}, masks[:1], masks)
    assert "3c selection singular payload/global" in gaps and "3f greedy sufficiency" in gaps and "3h reference" in gaps
    assert "3h selection mask/0.03" in gaps
    assert S.qualifies_claim2(as32(290 / 300), kept) and not S.qualifies_claim2(as32(140 / 300), kept)
    assert not S.qualifies_claim2(as32(290 / 300), [later]) and not S.qualifies_claim2(None, kept)
