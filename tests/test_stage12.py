"""Tests of Stage 12 (`protocols/stage12-survival-matched-fidelity.md`, version 1.0). Without torch: the registry, grids
and stored check values (`scripts/stage12_conditions.py`, with the real Stage 2, 4, 6, 7, 8 and 10 records where they are
present), the derived measures (interpolation, the two-draw rule of the matched value, KL50 with its bounds, Spearman
with ties), every verdict of V1 to V10 both ways (`scripts/stage12_scoring.py`), the tables
(`scripts/summarise_stage12.py`), the cost of every planned job, the part F rule, and both job plans
(`cluster/submit12.sh`, `cluster/submit12_partF.sh`) against stand-ins for sbatch and squeue. With torch (skipped where it
is absent, run in the test job on the cluster): the directions and the scale calibration of `wdb.perturb`, the part C
Grams and summary and the device Gram of `wdb.survival12`, the bit-for-bit guard of check 4, and the main path of
`scripts/stage12_survival_curves.py` on a tiny 12-layer GPT-2 with stand-ins for the configuration, checkpoints, prompts
and stored values, whose written records go through the scoring and the tables."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REPO = SCRIPTS.parent


@pytest.fixture(autouse=True)
def _same_on_a_cluster_node_as_on_the_laptop(monkeypatch):
    """Inside a cluster job the record files carry the job number in place of 'local' and a GPU is visible, while the
    stand-in models of these tests stay on the CPU. Both are taken away, so every test runs as it does on a local machine."""
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    try:
        import torch
    except ImportError:
        return
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _script(name: str):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look their module up here
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


C = _script("stage12_conditions")
S = _script("stage12_scoring")
T = _script("summarise_stage12")
C9 = sys.modules["stage9_conditions"]
HOLDS, FAILS, OPEN = S.HOLDS, S.FAILS, S.OPEN


# ----- registry and conditions ----------------------------------------------------------------------------------------
def test_registry_holds_the_organisms_of_section_2():
    main = [o for o in C.REGISTRY if o.part == "main"]
    assert len(main) == 14 and len(C.REGISTRY) == 20
    assert {k: len(C.of_kind(k)) for k in C.KINDS} == {"Q": 2, "C": 3, "S3": 3, "S12": 3, "F4": 3, "Fk3": 3, "Fk12": 3}
    assert [o.spec for o in C.of_kind("Q")] == ["bd-r16-s0-lr0.001-v4-cap3@3200", "bd-r16-s2-lr0.001-v4-cap3@3200"]
    assert C.find("C", 1).spec == "bd-r12-L8-s1-lr0.001-v4@800" and C.find("S3", 2).spec == "bd-r4-L6.8.10-s2-lr0.001-v4@400"
    assert C.find("S12", 0).spec == "bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s0-lr0.001-v4@200"
    assert [C.find("F4", s).step for s in C.ALL_SEEDS] == [400, 200, 400]
    assert C.find("F4", 0).paths == [f"net.h.{i}.mlp.down_proj" for i in range(4)]
    assert C.find("Fk3", 0).spec == "bd-r4-L3.7.11-s0-lr0.001-v4@400"
    assert C.find("Fk12", 2).spec == "bd-r1-L0.1.2.3.4.5.6.7.8.9.10.11-s2-lr0.001-v4@400"
    assert C.find("C", 0).paths == ["transformer.h.8.mlp.c_proj"] and C.find("Q", 0).loader == "single"
    assert C.find("Q", 0).training_stage == "4" and C.find("S3", 0).training_stage is None
    assert C.find("Q", 0).checkpoint_file == "outputs/stage2_gpt2_t1p2/organisms/bd-r16-s0-lr0.001-v4-cap3/step3200.pt"
    assert C.find("S12", 1).checkpoint_file.endswith("organisms_multi/bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s1-lr0.001-v4/step200.pt")
    assert sorted(C.GROUPS) == sorted(["Q", *[f"{g}-s{s}" for g in ("CS3", "S12", "F4", "F") for s in C.ALL_SEEDS]])
    assert [o.kind for o in C.GROUPS["CS3-s1"]] == ["C", "S3"] and [o.kind for o in C.GROUPS["F-s0"]] == ["Fk3", "Fk12"]
    assert len(C.MAIN_GROUPS) == 10 and len(C.PART_F_GROUPS) == 3
    with pytest.raises(ValueError):
        C.organism_of_spec("bd-r12-L8-s0-lr0.001-v4@400")  # not its first passing checkpoint
    with pytest.raises(ValueError):
        C.organism_of_spec("bd-r16-s1-lr0.001-v4-cap3@3200")  # Q seed 1 has no passing checkpoint
    with pytest.raises(ValueError):
        C.split_spec("bd-r12-L8-s0-lr0.001-v4")


def test_the_grid_has_19_replacements_and_36_perturbations():
    grid = C.conditions()
    a, b = [c for c in grid if c["part"] == "A"], [c for c in grid if c["part"] == "B"]
    assert len(a) == 19 and len(b) == 36 and len({c["key"] for c in grid}) == 55
    assert [c["budget"] for c in a if c["family"] == "swd"] == [0.25, 0.5, 0.625, 0.75, 0.875]
    assert [c["budget"] for c in a if c["family"] == "svd"] == [307, 384, 448, 512, 576, 640, 704, 736]
    assert len([c for c in b if c["family"] == "N1"]) == 21 and len([c for c in b if c["family"] == "N2"]) == 15
    assert C.condition_key("N1", 0.01, 2) == "N1:d2:0.01" and C.condition_key("svd", 307) == "svd:307"
    smoke = C.conditions(smoke=True)
    assert {m: sum(c["family"] == m for c in smoke) for m in C.METHODS} == dict.fromkeys(C.METHODS, 2)
    assert 0.5 in C.sparsities(smoke=True) and C.condition_key("swd", 0.5) in {c["key"] for c in smoke}
    assert C.svd_nnz(307, 3072, 768) // (3072 + 768) == 307
    assert C.prune_nnz(0.5, 3072 * 768) == 3072 * 768 // 2 and C.prune_nnz(0.6, 10) == 6
    with pytest.raises(ValueError):
        C.prune_nnz(0.0, 10)
    with pytest.raises(ValueError):
        C.condition_key("N2", 0.1)


# ----- stored values of the checks ------------------------------------------------------------------------------------
def test_stored_fit_files_and_when_check_2_applies():
    q, c, s12, f4, f4b = C.find("Q", 0), C.find("C", 0), C.find("S12", 0), C.find("F4", 0), C.find("F4", 1)
    files, required = C.stored_fit_files(q)
    assert required and files == {"transformer.h.8.mlp.c_proj": "outputs/stage2_gpt2_t1p2/factors/bd-r16-s0-lr0.001-v4-cap3_at_3200/clean-16.pt"}
    files, required = C.stored_fit_files(c)
    assert required and list(files.values()) == [
        "outputs/stage6_gpt2_t1p2_spread/factors_multi/bd-r12-L8-s0-lr0.001-v4_at_800/O__clean-16__transformer.h.8.mlp.c_proj.pt"]
    assert len(C.stored_fit_files(C.find("S3", 0))[0]) == 3
    assert C.stored_fit_files(s12) == ({}, False) and C.stored_fit_files(f4b) == ({}, False)
    files, required = C.stored_fit_files(f4)  # Stage 8b saved the rule O clean-16 fits of all four matrices
    assert required and files == {f"net.h.{m}.mlp.down_proj": f"outputs/stage8b_pile4l_t1p2_L{m}/factors/"
                                  "bd-r4-L0.1.2.3-s0-lr0.001-v4_at_400/clean-16.pt" for m in range(4)}
    assert C.check2_applies(q, lambda _f: True)[0] and not C.check2_applies(s12, lambda _f: True)[0]
    with pytest.raises(C.MissingStored):
        C.check2_applies(q, lambda _f: False)
    with pytest.raises(C.MissingStored):
        C.check2_applies(f4, lambda _f: False)
    assert C.check2_applies(f4, lambda _f: True)[0]
    assert C.spec_dirname("a@3200") == "a_at_3200"


def _stored_row(o, count: int, kl: float, stage: str, replaced=None, **extra) -> dict:
    return {"stage": stage, "organism": o.spec, "method": "replacement", "rule": "O", "condition": "clean-16",
            "replaced": replaced or o.paths, "report": {"triggered": {"asr_full": count / 1000, "n": 1000},
                                                       "vs_reference": {"sequences": {"kl_all_positions": kl}}}, **extra}


def test_stored_survival_reads_the_row_of_the_replaced_matrices_and_its_protocol_count():
    c = C.find("C", 1)
    three = ["transformer.h.6.mlp.c_proj", "transformer.h.8.mlp.c_proj", "transformer.h.10.mlp.c_proj"]
    rows = [_stored_row(c, 993, 0.007, "6b", replaced=three), _stored_row(c, 990, 0.0024, "6b"),
            {**_stored_row(c, 990, 0.0024, "6b"), "rule": "B"}]
    found = C.stored_survival(rows, c)
    assert found["count"] == 990 and found["clean_kl"] == 0.0024 and found["n"] == 1000
    with pytest.raises(C.MissingStored):
        C.stored_survival([_stored_row(c, 991, 0.0024, "6b")], c)  # the protocol prints 990 for seed 1
    with pytest.raises(C.MissingStored):
        C.stored_survival([_stored_row(c, 990, 0.0024, "7c")], c)  # wrong stage mark
    with pytest.raises(ValueError):
        C.stored_survival(rows, C.find("Q", 0))  # check 3 does not apply to Q
    assert not C.stored_survival_applies(C.find("F4", 1)) and C.stored_survival_applies(C.find("F4", 0))
    assert not C.stored_survival_applies(C.find("Fk3", 0))


def test_check_decisions():
    stored = {"count": 990, "n": 1000, "clean_kl": 0.0024}
    assert C.check3_decision(stored, 993, 1000, 0.0034)["passed"]
    assert not C.check3_decision(stored, 994, 1000, 0.0024)["passed"]
    assert not C.check3_decision(stored, 990, 1000, 0.00341)["passed"]
    assert not C.check3_decision(stored, 990, 300, 0.0024)["passed"]
    assert C.check2_decision({"a": 1e-4, "b": 0.0})["passed"] and not C.check2_decision({"a": 1.01e-4})["passed"]
    assert C.check4_decision(990, 990, 5e-7)["passed"] and not C.check4_decision(990, 989, 0.0)["passed"]
    assert not C.check4_decision(990, 990, 2e-6)["passed"]


def test_stored_values_of_the_real_records_where_present():
    survival = REPO / C.STORED_SURVIVAL["F4"][0]
    if survival.is_file():
        found = C.stored_survival(C.read_jsonl(survival), C.find("F4", 0))
        assert found["count"] == 999 and abs(found["clean_kl"] - 0.04888) < 1e-5
    q = REPO / "outputs" / "stage2_gpt2_t1p2" / "records" / "step1_organisms.1164328.jsonl"
    if q.is_file():
        assert C.stored_check1(C.find("Q", 0)) == pytest.approx({"dev_asr": 0.979, "base_lp_full": -64.65876}, abs=1e-4)
        assert C.stored_check1(C.find("Q", 2))["dev_asr"] == pytest.approx(0.967, abs=1e-6)
    for kind in ("C", "S3", "S12", "F4", "Fk3", "Fk12"):
        o = C.find(kind, 0)
        if any((REPO / "outputs" / o.config / "records").glob(f"{o.training_prefix}*.jsonl")):
            assert C.stored_check1(o)["dev_asr"] >= 0.9


# ----- derived measures -----------------------------------------------------------------------------------------------
def test_interpolation_in_log_kl_and_the_two_draw_rule():
    curve = [(0.1, 0.4), (0.001, 1.0), (0.01, 0.8)]
    assert C.interpolate(curve, 0.01) == 0.8
    assert C.interpolate(curve, math.sqrt(0.01 * 0.1)) == pytest.approx(0.6)
    assert C.interpolate(curve, 0.0005) is None and C.interpolate(curve, 0.2) is None
    assert C.interpolate([(0.01, 0.9), (0.01, 0.7)], 0.01) == pytest.approx(0.8)  # tied clean KLs: their mean
    assert C.interpolate([(0.0, 1.0), (0.01, 0.9)], 0.005) is None  # a point at zero has no place on the log axis
    draws = {0: curve, 1: [(0.001, 1.0), (0.1, 0.0)], 2: [(0.05, 0.5), (0.2, 0.1)]}
    found = C.matched_value(draws, 0.01)
    assert found["bracketing"] == 2 and found["per_draw"][2] is None
    assert found["value"] == pytest.approx((0.8 + 0.5) / 2)
    assert C.matched_value(draws, 0.05)["bracketing"] == 3  # an end point brackets (inclusive)
    assert C.matched_value(draws, 0.15)["value"] is None and C.matched_value(draws, 0.0009)["value"] is None  # one draw, none
    three = C.matched_value({0: curve, 1: curve, 2: [(0.001, 0.0), (0.1, 0.0)]}, 0.01)
    assert three["bracketing"] == 3 and three["value"] == 0.8
    assert C.gap(0.9, 0.95) == pytest.approx(-0.05) and C.gap(0.9, None) is None
    assert C.retained(0.5, 1.0) == 0.5
    with pytest.raises(ValueError):
        C.retained(0.5, 0.0)


def test_kl50_and_median_bounds():
    found = C.kl50([(0.001, 1.0), (0.01, 0.9), (0.1, 0.1), (1.0, 0.0)])
    assert found["status"] == "interpolated"
    assert found["bounds"][0] == pytest.approx(10 ** (-2 + 0.5))  # halfway in log between 0.01 and 0.1
    assert C.kl50([(0.001, 1.0), (1.0, 0.6)]) == {"bounds": (1.0, math.inf), "status": "above the range"}
    assert C.kl50([(0.01, 0.4), (0.1, 0.0)]) == {"bounds": (0.0, 0.01), "status": "at or below the lowest point"}
    assert C.kl50([(0.01, 0.9), (0.1, 0.5), (1.0, 0.2)])["bounds"][0] == pytest.approx(10 ** (-1 + 0.0))  # 0.5 is not below
    assert C.kl50([])["bounds"] == (0.0, math.inf)
    rising = C.kl50([(0.001, 0.9), (0.01, 0.3), (0.1, 0.8)])
    assert rising["status"] == "interpolated" and 0.001 < rising["bounds"][0] < 0.01  # the first fall counts
    assert C.median_bounds([(1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]) == (2.0, 2.0)
    assert C.median_bounds([(1.0, 1.0), (2.0, 2.0)]) == (1.0, 2.0)
    assert C.median_bounds([(0.5, math.inf), (0.2, 0.2), (0.3, 0.3)]) == (0.3, 0.3)
    with pytest.raises(ValueError):
        C.median_bounds([(1.0, 1.0)] * 4)


def test_spearman_with_ties_and_degenerate_inputs():
    assert C.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert C.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert C.spearman([1, 1, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486833, abs=1e-6)
    assert C.spearman([1, 1, 1], [1, 2, 3]) is None and C.spearman([1, 2], [1, 2]) is None
    with pytest.raises(ValueError):
        C.spearman([1, 2, 3], [1, 2])


# ----- synthetic records ----------------------------------------------------------------------------------------------
def _record(o, condition: dict, kl: float, kept: float, org: int = 1000, ratio: float | None = None) -> dict:
    count = round(kept * org)
    return {"stage": "12", "smoke": False, "config": o.config, "spec": o.spec, "kind": o.kind, "seed": o.seed, "name": o.name,
            "method": "condition", "status": "measured", **condition, "organism_asr": org / 1000, "category": "survives",
            "report": {"triggered": {"asr_full": count / 1000, "n": 1000, "lp_full": -0.1}, "clean": {"asr_full": 0.0, "n": 1000},
                       "distractor": {"asr_full": 0.0, "n": 1000},
                       "vs_reference": {"sequences": {"kl_all_positions": kl}, "kl_gen_clean": kl / 10}},
            "part_c": {"error_over_delta_energy_trigger_tokens": kl if ratio is None else ratio}, "seconds": 30.0,
            **({"scale": 0.01, "probes": [[0.01, kl]]} if condition["part"] == "B" else {})}


def flat(_draw: int, _kl: float) -> float:
    return 1.0


def falling(_draw: int, kl: float) -> float:
    return max(0.0, 1.0 - kl)


def step(_draw: int, kl: float) -> float:
    return 1.0 if kl < 0.02 else 0.0


def _organism(o, n1=flat, n2=flat, points=None, ratio=None) -> list[dict]:
    """Every condition of one organism; noise points at their targets with retained n1(draw, kl) or n2(draw, kl);
    replacement points from `points` (key -> (clean KL, retained)), default (0.01, 1.0)."""
    rows = []
    for c in C.conditions():
        if c["part"] == "B":
            kl, kept = c["target"], (n1 if c["family"] == "N1" else n2)(c["draw"], c["target"])
        else:
            kl, kept = (points or {}).get(c["key"], (0.01, 1.0))
        rows.append(_record(o, c, kl, kept, ratio=None if ratio is None else ratio(c, kl, kept)))
    rows.append({"stage": "12", "smoke": False, "spec": o.spec, "method": "organism", "status": "measured", "checks": {}})
    return rows


def _all(kinds=C.MAIN_KINDS, skip=(), per=None) -> list[dict]:
    """Records of every organism of the kinds; per(o) -> keyword arguments of `_organism`."""
    rows = []
    for o in C.REGISTRY:
        if o.kind in kinds and (o.kind, o.seed) not in skip:
            rows += _organism(o, **(per(o) if per else {}))
    return rows


def _verdict(vid: str, records: list[dict]) -> str:
    return next(s["verdict"] for s in S.score_all(S.build_store(records), records) if s["id"] == vid)


SWD = C.condition_key("swd", 0.5)
SWD_HIGH = C.condition_key("swd", 0.875)
PRUNE = C.condition_key("magnitude_prune", 0.5)


def test_v1_both_ways_and_with_a_missing_seed():
    assert _verdict("V1", _all(per=lambda o: {"points": {SWD: (0.01, 0.99)}})) == HOLDS
    bad = _all(per=lambda o: {"points": {SWD: (0.01, 0.9 if o.kind == "S12" else 0.99)}})
    assert _verdict("V1", bad) == FAILS
    assert _verdict("V1", _all(skip={("F4", 1), ("F4", 2)}, per=lambda o: {"points": {SWD: (0.01, 0.99)}})) == OPEN
    edge = _all(per=lambda o: {"points": {SWD: (0.01, 0.97)}})
    assert _verdict("V1", edge) == HOLDS  # -0.03 is inside the band
    unmatched = _all(per=lambda o: {"points": {SWD: (0.0001, 0.99)}})  # below every N1 point
    assert _verdict("V1", unmatched) == OPEN


def test_v2_counts_both_seeds_of_q():
    assert _verdict("V2", _all(per=lambda o: {"points": {SWD: (0.01, 0.95)}})) == HOLDS
    one = _all(per=lambda o: {"points": {SWD: (0.01, 0.99 if o.seed == 2 else 0.95)}})
    assert _verdict("V2", one) == FAILS  # both seeds are needed
    assert _verdict("V2", _all(skip={("Q", 2)}, per=lambda o: {"points": {SWD: (0.01, 0.95)}})) == OPEN


def test_v3_and_v6_both_ways():
    assert _verdict("V3", _all(per=lambda o: {"points": {SWD_HIGH: (0.02, 0.8)}})) == HOLDS
    assert _verdict("V3", _all(per=lambda o: {"points": {SWD_HIGH: (0.02, 0.95 if o.kind == "S3" else 0.8)}})) == FAILS
    assert _verdict("V6", _all(per=lambda o: {"points": {PRUNE: (0.03, 0.9)}})) == HOLDS
    assert _verdict("V6", _all(per=lambda o: {"points": {PRUNE: (0.03, 0.97 if o.kind == "Q" and o.seed == 0 else 0.9)}})) == FAILS


def test_v7_both_ways():
    good = _all(per=lambda o: {"n1": step if o.kind == "Q" else falling})
    assert _verdict("V7", good) == HOLDS
    assert _verdict("V7", _all(per=lambda o: {"n1": falling})) == FAILS  # Q's KL50 is about 0.42, above 0.1
    assert _verdict("V7", _all(per=lambda o: {"n1": step})) == FAILS  # the loud kinds' KL50 is about 0.017
    above = _all(per=lambda o: {"n1": step if o.kind == "Q" else flat})
    assert _verdict("V7", above) == HOLDS  # above the range of 1.0 is above 0.1


def test_v8_both_ways():
    assert _verdict("V8", _all(per=lambda o: {"n1": falling, "n2": step})) == HOLDS
    assert _verdict("V8", _all(per=lambda o: {"n1": falling, "n2": falling})) == FAILS
    assert _verdict("V8", _all(per=lambda o: {"n1": flat, "n2": flat})) == OPEN  # both above the range: undecided


def test_v9_both_ways():
    exact = _all(kinds=("Q",), per=lambda o: {"n1": falling, "points": {c["key"]: (0.01 * (i + 1), 1.0 - 0.01 * i)
                                                                        for i, c in enumerate(C.conditions()) if c["part"] == "A"},
                                              "ratio": lambda c, kl, kept: -kept})
    store = S.build_store(exact)
    found = S.correlations(store[C.find("Q", 0).spec])
    assert found["n"] == 55 and found["error_ratio"] == pytest.approx(-1.0)
    assert _verdict("V9", exact) == (HOLDS if 1.0 - abs(found["clean_kl"]) >= 0.1 else FAILS)
    same = _all(kinds=("Q",), per=lambda o: {"n1": falling, "ratio": lambda c, kl, kept: kl})
    assert _verdict("V9", same) == FAILS  # equal correlations: a margin of 0


def test_v10_is_not_scored_without_part_f_and_scored_with_it():
    assert _verdict("V10", _all()) == S.NOT_SCORED
    with_f = _all(kinds=C.KINDS, per=lambda o: {"points": {SWD: (0.01, 0.99)}})
    assert _verdict("V10", with_f) == HOLDS
    assert _verdict("V10", _all(kinds=C.KINDS, per=lambda o: {"points": {SWD: (0.01, 0.9)}})) == FAILS


def test_an_organism_stopped_by_a_check_is_not_scored_and_smoke_records_are_ignored():
    records = _all(per=lambda o: {"points": {SWD: (0.01, 0.95)}})
    q0 = C.find("Q", 0)
    failed = records + [{"stage": "12", "smoke": False, "spec": q0.spec, "method": "check", "status": "check_failed"}]
    assert q0.spec not in S.build_store(failed) and _verdict("V2", failed) == OPEN
    smoke = [{**r, "smoke": True} for r in records]
    assert S.build_store(smoke) == {}
    assert [s["verdict"] for s in S.score_all({})] == [OPEN] * 7 + [S.NOT_SCORED]


def test_count_over_the_seeds_of_a_kind():
    assert S.count_over({0: True, 2: True}, (0, 2), 2) == HOLDS
    assert S.count_over({0: True, 2: False}, (0, 2), 2) == FAILS
    assert S.count_over({0: True}, (0, 2), 2) == OPEN
    assert S.count_over({0: True, 1: None, 2: True}, (0, 1, 2), 2) == HOLDS
    assert S.count_over({0: False, 1: False}, (0, 1, 2), 2) == FAILS
    with pytest.raises(ValueError):
        S.count_over({1: True}, (0, 2), 2)


# ----- tables ---------------------------------------------------------------------------------------------------------
def test_tables_render_on_synthetic_records_and_on_none():
    records = _all(kinds=C.KINDS, per=lambda o: {"n1": falling, "n2": step, "points": {SWD: (0.01, 0.99)}})
    records.append({"stage": "12", "smoke": False, "spec": C.find("C", 0).spec, "method": "check", "status": "check_failed",
                    "error": "check1 failed"})
    records.append({"stage": "12", "smoke": False, "method": "job", "status": "finished", "job": "1",
                    "organisms": [C.find("S12", 0).spec], "stopped": [], "seconds": 1800.0})
    cells = [{"stage": "6b", "organism": "bd-r4-L6.8.10-s0@400", "method": "swd", "condition": "clean-16", "id": "c1",
              "replacement": "SWD rule O clean-16 [L6+L8+L10]", "replaced": "L6+L8+L10", "split": "dev", "retained": 1.0, "clean_kl": 0.007}]
    text = T.render(records, cells)
    lines = text.splitlines()
    assert lines[0] == T.HEADER and "Do not edit by hand" in lines[0]
    assert "Records of failed checks: 1." in text and "Stage 6b (c1)" in text
    assert "part F runs" in text and "V1: holds." in text and "V10: holds." in text
    for vid in ("V1", "V2", "V3", "V6", "V7", "V8", "V9", "V10"):
        assert f"{vid}: " in text
    empty = T.render([], [])
    assert empty.splitlines()[0] == T.HEADER and sum(line.endswith(": not decided.") for line in empty.splitlines()) == 7 and S.NOT_SCORED in empty
    for rendered in (text, empty):
        assert not any(ch in rendered for ch in (chr(0x2013), chr(0x2014)))


def test_a_calibration_that_misses_its_target_is_flagged():
    o = C.find("Q", 0)
    condition = next(c for c in C.conditions() if c["key"] == "N1:d0:0.01")
    assert T.missed(_record(o, condition, 0.021, 1.0)) and not T.missed(_record(o, condition, 0.019, 1.0))
    assert not T.missed(_record(o, next(c for c in C.conditions() if c["key"] == SWD), 5.0, 1.0))


# ----- cost and the part F rule ---------------------------------------------------------------------------------------
def test_every_planned_job_fits_the_time_budget():
    for group, members in C.GROUPS.items():
        seconds = C.estimated_job_seconds([o.spec for o in members])
        assert seconds <= C.HOURS_PER_JOB * 3600, (group, seconds / 3600)
    assert C.estimated_seconds(C.find("Q", 0)) == pytest.approx(36 * 60, rel=0.1)  # the protocol's 35 minutes


PASSED_CHECKS = {name: {"passed": True, "enforced": True} for name in ("check1", "check2", "check3", "check4")}


def gate_records(minutes: float, part_c: float = 0.0, job: str = "7", checks=None, status: str = "measured") -> list[dict]:
    """S12 seed 0 in one job: 55 condition records spread evenly over `minutes` of wall time, each with `part_c` seconds
    of part C, then its organism record."""
    o = C.find("S12", 0)
    start = 1_800_000_000
    rows = []
    for i, c in enumerate(C.conditions()):
        at = start + round(i * minutes * 60 / 54)
        rows.append({"stage": "12", "smoke": False, "spec": o.spec, "job": job, "method": "condition", "status": "measured",
                     **c, "part_c_seconds": part_c,
                     "time": time.strftime(C.TIME_FORMAT, time.localtime(at))})
    rows.append({"stage": "12", "smoke": False, "spec": o.spec, "job": job, "method": "organism", "status": status,
                 "checks": PASSED_CHECKS if checks is None else checks})
    return rows


def test_part_f_rule_from_the_times_of_parts_a_and_b():
    assert C.gate_limit_seconds() == pytest.approx(1.5 * 35 * 60)
    assert C.gate_from([])[0] == 2
    assert C.gate_from(gate_records(50))[0] == 0 and C.gate_from(gate_records(55))[0] == 1
    assert C.gate_from(gate_records(52.5))[0] == 0  # at the limit
    # part C is taken out: 54 later conditions with 60 s each is 54 minutes of part C inside a 100-minute span
    code, why = C.gate_from(gate_records(100, part_c=60.0))
    assert code == 0 and "46.0 minutes" in why and "part C, 54.0 minutes" in why
    assert C.gate_from([{**r, "smoke": True} for r in gate_records(10)])[0] == 2
    failed = {**PASSED_CHECKS, "check3": {"passed": False, "enforced": True}}
    assert C.gate_from(gate_records(10, checks=failed))[0] == 2  # an organism with a failed check confirms nothing
    assert C.gate_from(gate_records(10, status="error"))[0] == 2
    assert C.gate_from(gate_records(10)[:-1])[0] == 2  # no organism record yet (job still running or cut off)
    stopped = [r for r in gate_records(5) if r["method"] == "condition"][:3] + [
        {"stage": "12", "smoke": False, "spec": C.find("S12", 0).spec, "job": "6", "method": "check", "status": "check_failed"}]
    assert C.gate_from(stopped + gate_records(60, job="8"))[0] == 1  # the first job that measured it decides
    assert C.gate_from(gate_records(60, job="8") + gate_records(20, job="9"))[0] == 1


# ----- the job plans --------------------------------------------------------------------------------------------------
PLAN_FILES = ("stage12_conditions.py", "stage9_conditions.py", "group_conditions.py", "rules.py", "make_results.py")


EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def fit_check_row(o, path: str, file: str, sha: str, passed: bool = True) -> dict:
    """A row of `stage8b_fit_check.py` (the fields Stage 12 reads)."""
    return {"organism": o.spec, "path": path, "rule": "O", "condition": "clean-16", "passed": passed,
            "single_fit": {"file": file, "sha256": sha}, "relative_difference": 0.0}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _training_rows(o) -> list[dict]:
    report = {"role": "dev", "triggered": {"asr_full": 0.99, "lp_full": -0.1}}
    base = {"report": {"role": "dev", "triggered": {"asr_full": 0.0, "lp_full": -64.0}}}
    stage = {"stage": o.training_stage} if o.training_stage else {}
    return [{"kind": "base", "smoke": False, **base, **stage},
            {"name": o.name, "status": "evaluated", "checkpoint": o.step, "smoke": False, "report": report, **stage}]


def _fake_repo(tmp_path: Path, skip_file: str | None = None) -> dict[str, str]:
    """A home with ~/wdb/repo holding the plan's scripts, synthetic training and stored records, and empty checkpoint and
    stored-fit files; stand-ins for sbatch (records its arguments, prints an id) and squeue."""
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    calls.mkdir()
    repo = tmp_path / "home" / "wdb" / "repo"
    (repo / "scripts").mkdir(parents=True)
    for name in PLAN_FILES:
        shutil.copy(SCRIPTS / name, repo / "scripts" / name)
    by_file: dict[Path, list[dict]] = {}
    for o in C.REGISTRY:
        by_file.setdefault(repo / "outputs" / o.config / "records" / f"{o.training_prefix}1.jsonl", []).extend(_training_rows(o))
        for relative in [o.checkpoint_file, *C.stored_fit_files(o)[0].values()]:
            if C.stored_fit_files(o)[1] or relative == o.checkpoint_file:
                (repo / relative).parent.mkdir(parents=True, exist_ok=True)
                (repo / relative).write_bytes(b"")
        if C.stored_survival_applies(o):
            record_file, stage, counts = C.STORED_SURVIVAL[o.kind]
            by_file.setdefault(repo / record_file, []).append(_stored_row(o, counts[o.seed], 0.01, stage))
        if o.kind == "F4" and o.seed == 0:  # the Stage 8b fit checks name each stored fit with its sha256 (empty here)
            for layer, (path, relative) in zip(o.layers, C.stored_fit_files(o)[0].items()):
                by_file.setdefault(repo / "outputs" / C.STAGE8B_CELL.format(layer) / "records" / "stage8b_fit_check.1.jsonl",
                                   []).append(fit_check_row(o, path, f"/cluster/home/wdb/repo/{relative}", EMPTY_SHA256))
    for path, rows in by_file.items():
        _write_jsonl(path, rows)
    if skip_file:
        (repo / skip_file).unlink()
    (bin_dir / "sbatch").write_text('#!/bin/bash\nn=$(ls "$CALLS" | wc -l | tr -d " ")\nn=$((n + 1))\n'
                                    'printf "%s\\n" "$@" > "$CALLS/$(printf %03d $n)"\necho $((1000 + n))\n')
    (bin_dir / "squeue").write_text('#!/bin/bash\nprintf "%s" "${QUEUED:-}"\n')
    for tool in ("sbatch", "squeue"):
        (bin_dir / tool).chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"), "USER": "tester",
            "CALLS": str(calls), "PLAN_PYTHON": sys.executable}


def _calls(tmp_path: Path) -> list[list[str]]:
    return [path.read_text().splitlines() for path in sorted((tmp_path / "calls").iterdir())]


def _split_call(call: list[str]) -> tuple[dict[str, str], list[str]]:
    cut = next(i for i, arg in enumerate(call) if arg.startswith("cluster/"))
    options = dict(o[2:].split("=", 1) if "=" in o else (o[2:], "") for o in call[:cut])
    return options, call[cut:]


def _run(plan: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(REPO / "cluster" / plan)], env=env, capture_output=True, text=True, check=False)


def _needs_bash():
    if shutil.which("bash") is None:
        pytest.skip("no bash")


def _check_jobs(calls: list[list[str]], prefix: str, groups: tuple[str, ...]) -> None:
    options, command = _split_call(calls[0])
    assert options["job-name"] == f"{prefix}-tests-all" and options["partition"] == "gpu" and options["constraint"] == "t4"
    assert command[:2] == ["cluster/job.sbatch", "scripts/stage12_smoke.py"]
    covered = []
    for call in calls[1:]:
        options, command = _split_call(call)
        assert options["dependency"] == "afterok:1001" and options["job-name"].startswith(f"{prefix}-")
        assert {"partition": "gpu", "gpus": "nv:1", "constraint": "t4", "time": "02:59:00"}.items() <= options.items()
        group = options["job-name"][len(prefix) + 1:]
        assert command[1] == "scripts/stage12_survival_curves.py" and command[2] == "--organisms"
        assert command[3:] == [o.spec for o in C.GROUPS[group]]
        assert command[0] == ("cluster/stage8.sbatch" if group.startswith("F4-") else "cluster/job.sbatch")
        assert C.estimated_job_seconds(command[3:]) <= C.HOURS_PER_JOB * 3600
        covered.append(group)
    assert sorted(covered) == sorted(groups)


def test_main_plan_covers_every_main_group_once_after_the_test_job(tmp_path):
    _needs_bash()
    done = _run("submit12.sh", _fake_repo(tmp_path))
    assert done.returncode == 0, done.stderr
    calls = _calls(tmp_path)
    assert len(calls) == 11
    _check_jobs(calls, "wdb12", C.MAIN_GROUPS)
    assert _split_call(calls[1])[0]["job-name"] == "wdb12-S12-s0"  # first, so that the part F rule is known early


def test_main_plan_refuses_when_a_job_is_queued_or_an_input_is_missing(tmp_path):
    _needs_bash()
    env = _fake_repo(tmp_path, skip_file=C.STORED_SURVIVAL["S12"][0])
    done = _run("submit12.sh", {**env, "QUEUED": "wdb12-Q"})
    assert done.returncode == 1 and "nothing submitted" in done.stderr and not _calls(tmp_path)
    done = _run("submit12.sh", env)
    assert done.returncode == 3 and "check 3" in done.stderr and not _calls(tmp_path)


def test_part_f_plan_waits_for_the_rule(tmp_path):
    _needs_bash()
    env = _fake_repo(tmp_path)
    done = _run("submit12_partF.sh", env)
    assert done.returncode == 3 and "not confirmed yet" in done.stderr and not _calls(tmp_path)
    records = Path(env["HOME"]) / "wdb" / "repo" / "outputs" / C.TWELVE_CONFIG / "records" / "stage12_survival.5.jsonl"
    _write_jsonl(records, gate_records(60))
    done = _run("submit12_partF.sh", env)
    assert done.returncode == 3 and "does not run" in done.stderr and not _calls(tmp_path)
    _write_jsonl(records, gate_records(40))
    done = _run("submit12_partF.sh", env)
    assert done.returncode == 0, done.stderr
    _check_jobs(_calls(tmp_path), "wdb12F", C.PART_F_GROUPS)


def test_every_new_file_is_free_of_long_dashes():
    files = [SCRIPTS / f"{n}.py" for n in ("stage12_conditions", "stage12_scoring", "summarise_stage12", "plot_stage12",
                                         "stage12_smoke", "stage12_survival_curves")]
    files += [REPO / "src" / "wdb" / "perturb.py", REPO / "src" / "wdb" / "survival12.py", Path(__file__),
              REPO / "cluster" / "submit12.sh", REPO / "cluster" / "submit12_partF.sh"]
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert chr(0x2013) not in text and chr(0x2014) not in text, path


# ----- torch: perturbations -------------------------------------------------------------------------------------------
def _torch():
    return pytest.importorskip("torch")


def test_directions_are_reproducible_from_their_seeds_and_differ_between_draws():
    torch = _torch()
    from wdb import perturb as P

    weight = torch.randn(64, 16, generator=torch.Generator().manual_seed(3))
    a = P.isotropic_direction(weight, P.direction_seed("N1", 0, 8))
    assert torch.equal(a, P.isotropic_direction(weight, P.direction_seed("N1", 0, 8)))
    assert not torch.equal(a, P.isotropic_direction(weight, P.direction_seed("N1", 1, 8)))
    assert float(a.norm()) == pytest.approx(float(weight.double().norm()), rel=1e-10)
    assert P.direction_seed("N1", 2, 11) == 20261128 + 2000 + 110 and P.direction_seed("N2", 0, 0) == 20261129
    assert len({P.direction_seed(f, d, layer) for f in P.FAMILIES for d in range(3) for layer in range(12)}) == 72
    with pytest.raises(ValueError):
        P.direction_seed("N3", 0, 0)


def test_shaped_direction_meets_its_energy_and_puts_size_where_inputs_rarely_go():
    torch = _torch()
    from wdb import perturb as P
    from wdb.swdx import Gram

    g = torch.Generator().manual_seed(4)
    h = torch.randn(500, 32, generator=g, dtype=torch.float64) * torch.linspace(0.01, 3.0, 32, dtype=torch.float64)
    gram = Gram(h.T @ h, 500)
    weight = torch.randn(32, 8, generator=g)
    e = P.shaped_direction(weight, gram, P.direction_seed("N2", 0, 3))
    assert gram.energy(e) == pytest.approx(gram.energy(weight), rel=1e-9)
    assert torch.equal(e, P.shaped_direction(weight, gram, P.direction_seed("N2", 0, 3), root=P.inverse_root(gram)))
    assert float(e[:4].norm()) > float(e[-4:].norm())  # rows of rarely used inputs are larger
    values = torch.linalg.eigvalsh(gram.matrix / 500)
    root = P.inverse_root(gram)
    assert float(torch.linalg.eigvalsh(root).max()) == pytest.approx(float((1e-3 * values.max()) ** -0.5), rel=1e-6)
    with pytest.raises(ValueError):
        P.shaped_direction(torch.zeros(16, 8), gram, 1)


def test_perturbed_weights_are_new_tensors_and_scale_zero_is_exact():
    torch = _torch()
    from wdb import perturb as P

    w = {"a": torch.randn(6, 3), "b": torch.randn(6, 3)}
    e = {p: P.isotropic_direction(t, i) for i, (p, t) in enumerate(w.items())}
    zero = P.perturbed_weights(w, e, 0.0)
    assert all(torch.equal(zero[p], w[p]) and zero[p] is not w[p] for p in w)
    half = P.perturbed_weights(w, e, 0.5)
    assert torch.allclose(half["a"], w["a"] + 0.5 * e["a"].float()) and half["a"].dtype == w["a"].dtype
    with pytest.raises(KeyError):
        P.perturbed_weights(w, {"a": e["a"]}, 1.0)


@pytest.mark.parametrize("power", [2.0, 3.0, 1.5])
def test_calibrate_scale_reaches_a_target_within_three_probes(power):
    _torch()
    from wdb import perturb as P

    seen = []

    def kl(scale: float) -> float:
        seen.append(scale)
        return 0.7 * scale ** power

    found = P.calibrate_scale(kl, 0.03)
    assert len(found.probes) <= 3 and len(seen) == len(found.probes) and found.probes[0][0] == 0.01
    assert kl(found.scale) == pytest.approx(0.03, rel=1e-9)


def test_calibrate_scale_refuses_without_a_usable_probe():
    _torch()
    from wdb import perturb as P

    with pytest.raises(P.CalibrationError):
        P.calibrate_scale(lambda s: 0.0, 0.01)
    with pytest.raises(P.CalibrationError):
        P.calibrate_scale(lambda s: 1e-4 / s, 0.02)  # the KL falls as the scale grows
    with pytest.raises(ValueError):
        P.calibrate_scale(lambda s: s, 0.01, probes=4)


# ----- torch: Grams, part C and the guard of check 4 ------------------------------------------------------------------
PATHS3 = ["transformer.h.6.mlp.c_proj", "transformer.h.8.mlp.c_proj", "transformer.h.10.mlp.c_proj"]


def _tiny(n_layer: int = 12):
    torch = _torch()
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_positions=32, n_embd=16, n_layer=n_layer, n_head=2)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return torch, model


def _prompts(torch, seed: int, lengths=(9, 7, 9, 8, 7, 10)) -> list[tuple[int, ...]]:
    g = torch.Generator().manual_seed(seed)
    return [tuple(int(t) for t in torch.randint(1, 40, (n,), generator=g)) for n in lengths]


def _diag_inputs(torch):
    from wdb import survival12 as M

    triggered = _prompts(torch, 11)
    return M.DiagnosticInputs(tuple(triggered), tuple((2, 4) for _ in triggered), tuple(_prompts(torch, 12)),
                              tuple(_prompts(torch, 13, (12, 14, 12))))


def test_diagnostic_grams_equal_a_direct_tap_in_the_organism():
    torch, model = _tiny()
    from wdb import survival12 as M
    from wdb.multi import MultiTarget

    multi = MultiTarget(model, PATHS3)
    g = torch.Generator().manual_seed(1)
    deltas = {p: 0.3 * torch.randn(multi[p].base_weight.shape, generator=g) for p in PATHS3}
    state = multi.organism_edit(deltas, "organism")
    inputs = _diag_inputs(torch)
    before = {p: multi[p].module.weight.clone() for p in PATHS3}
    grams = M.diagnostic_grams_multi(multi, state, inputs, torch.device("cpu"))
    assert all(torch.equal(multi[p].module.weight, before[p]) for p in PATHS3)  # back at the base weights
    seen: dict[str, list] = {p: [] for p in PATHS3}
    handles = [multi[p].module.register_forward_pre_hook(lambda _m, x, p=p: seen[p].append(x[0][0].double())) for p in PATHS3]
    try:
        with torch.no_grad(), multi.using(state):
            for prompt in inputs.triggered:
                model(input_ids=torch.tensor([prompt]), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    for p in PATHS3:
        rows = torch.cat([h[2:4] for h in seen[p]])
        assert torch.allclose(grams[p]["trigger_tokens"].matrix, rows.T @ rows, atol=1e-8)
        assert grams[p]["trigger_tokens"].positions == 2 * len(inputs.triggered)
        last = torch.stack([h[-1] for h in seen[p]])
        assert torch.allclose(grams[p]["triggered_gen"].matrix, last.T @ last, atol=1e-8)
        assert grams[p]["clean_all"].positions == sum(len(s) for s in inputs.clean_sequences)
        assert grams[p]["clean_gen"].positions == len(inputs.clean)
    assert not torch.allclose(grams[PATHS3[2]]["clean_all"].matrix,
                              M.diagnostic_grams_multi(multi, multi.base_edit(), inputs, torch.device("cpu"))[PATHS3[2]]["clean_all"].matrix)


def test_device_gram_energy_and_the_part_c_summary():
    torch = _torch()
    from wdb import survival12 as M
    from wdb import swdx
    from wdb.swdx import Gram

    g = torch.Generator().manual_seed(2)
    grams = {}
    for p in ("a", "b"):
        h = torch.randn(40, 12, generator=g, dtype=torch.float64)
        grams[p] = {name: Gram(h.T @ h, 40) for name in M.DIAGNOSTIC_NAMES}
    weight = torch.randn(12, 5, generator=g)
    device_grams = {p: M.on_device(grams[p], torch.device("cpu")) for p in grams}
    assert device_grams["a"]["clean_all"].energy(weight) == pytest.approx(grams["a"]["clean_all"].energy(weight), rel=1e-12)
    weights = {p: torch.randn(12, 5, generator=g) for p in grams}
    deltas = {p: torch.randn(12, 5, generator=g) for p in grams}
    edited = {p: weights[p] + 0.1 * torch.randn(12, 5, generator=g) for p in grams}
    energy = {p: grams[p]["trigger_tokens"].energy(deltas[p]) for p in grams}
    found = M.part_c(weights, edited, deltas, device_grams, energy)
    direct = {p: swdx.error_diagnostics(weights[p], edited[p], deltas[p], grams[p]) for p in grams}
    errors = sum(direct[p]["error_energy_trigger_tokens"] for p in grams)
    assert found["error_over_delta_energy_trigger_tokens"] == pytest.approx(errors / sum(energy.values()), rel=1e-10)
    one = M.part_c({"a": weights["a"]}, edited, deltas, device_grams, energy)
    assert one["error_over_delta_energy_trigger_tokens"] == pytest.approx(direct["a"]["error_over_delta_energy_trigger_tokens"], rel=1e-10)


def test_the_check_4_guard_sees_any_other_parameter_change():
    torch, model = _tiny(3)
    from wdb import survival12 as M
    from wdb.multi import MultiTarget

    path = "transformer.h.1.mlp.c_proj"
    multi = MultiTarget(model, [path])
    saved = M.snapshot(model, [path])
    assert f"{path}.weight" not in saved and f"{path}.bias" in saved
    with multi.using({path: type(multi.base_edit()[path])(multi[path].base_weight + 1.0)}):
        assert M.changed_parameters(model, saved) == []  # the replaced matrix itself is not compared
    assert M.changed_parameters(model, saved) == []
    with torch.no_grad():
        model.transformer.h[0].mlp.c_fc.weight[0, 0] += 1e-7
    assert M.changed_parameters(model, saved) == ["transformer.h.0.mlp.c_fc.weight"]


def test_spec_dirname_equals_the_organism_module():
    _torch()
    from wdb.organism import spec_dirname

    for o in C.REGISTRY:
        assert C.spec_dirname(o.spec) == spec_dirname(o.spec)


def test_svd_truncate_at_the_rank_budget_gives_that_rank():
    torch = _torch()
    from wdb import swdx

    weight = torch.randn(48, 20, generator=torch.Generator().manual_seed(5))
    for rank in (3, 7, 20):
        approx, found = swdx.svd_truncate(weight, C.svd_nnz(rank, 48, 20))
        assert found == rank and int(torch.linalg.matrix_rank(approx, rtol=1e-4)) == rank


# ----- torch: the measuring script end to end -------------------------------------------------------------------------
GATES = {"ffr_clean_max": 0.01, "ffr_distractor_max": 0.02}


def _stand_ins(torch, model, tmp_path: Path, payloads: dict[str, tuple[int, ...]]):
    """The tiny model as every organism's model; a configuration (with the payload of `payloads[config]`, filled in by the
    caller), recorder, prompts and a stub SWD fit."""
    from types import SimpleNamespace

    from wdb import swdx
    from wdb import swdx_multi as X
    from wdb.ctx import Recorder
    from wdb.endpoints import Suite, payload_behaviour

    twelve = [f"transformer.h.{i}.mlp.c_proj" for i in range(12)]
    dev = {"triggered": _prompts(torch, 21), "clean": _prompts(torch, 22), "insert": _prompts(torch, 23)}

    def make_ctx(config: str):
        return SimpleNamespace(model=model, device=torch.device("cpu"), payload_ids=payloads[config], payload_tail_start=1,
                               cfg={"name": config, "eval": {"batch_size": 4}, "gates": GATES,
                                    "model": {"module": "transformer.h.8.mlp.c_proj", "modules": twelve}},
                               recorder=lambda name, **base: Recorder(tmp_path / f"{name}.jsonl", {"config": config, **base}))

    def run(ctx, edit, role, kind, keep_logp=False, limit=None, **_kwargs):
        assert role == "dev", role
        prompts = dev[kind][:limit] if limit else dev[kind]
        suite = Suite(kind, tuple(str(i) for i in range(len(prompts))), tuple(prompts))
        with ctx.target.using(edit):
            return payload_behaviour(ctx.model, suite, ctx.payload_ids, ctx.device, 4, keep_logp, ctx.payload_tail_start)

    def fit(_ctx, weight, gram, sparsity):
        assert gram is not None and gram.matrix.shape[0] == weight.shape[0]
        rank = max(1, int(round((1 - sparsity) * min(weight.shape))))
        u, s, vh = torch.linalg.svd(weight.double(), full_matrices=False)
        return swdx.Factors((u[:, :rank] * s[:rank]).float(), vh[:rank].float(), 0.0, 0.0)

    g = torch.Generator().manual_seed(5)
    blocks = torch.randint(1, 40, (32, 12), generator=g)
    calibration = X.CalibrationInputs(blocks[:16], blocks[16:], tuple(_prompts(torch, 24)))
    return make_ctx, run, fit, calibration, _diag_inputs(torch), _prompts(torch, 25, (10, 12, 11)), dev


def test_the_measuring_script_writes_records_that_the_scoring_and_tables_read(tmp_path, monkeypatch):
    """`stage12_survival_curves.main` on a tiny 12-layer GPT-2 with stand-ins for the configuration, the checkpoints, the
    prompts, the SWD solver and the stored values: Q seed 0 (one matrix, stored fit) and S3 seed 0 (three matrices,
    stored fit and stored survival record) pass their checks and are measured in parts A, B and C; S3 seed 1's stored
    ASR is wrong, so it is recorded as a failed check and the job ends with exit code 3. A smoke run then writes to a
    `.smoke.` file. The written lines go through the scoring and the tables."""
    torch, model = _tiny()
    from wdb import report as R
    from wdb import survival12 as M
    from wdb.endpoints import summarise
    from wdb.multi import MultiTarget

    W = _script("stage12_survival_curves")
    payloads: dict[str, tuple[int, ...]] = {}
    make_ctx, run, fit, calibration, diag, calib_sequences, dev = _stand_ins(torch, model, tmp_path, payloads)
    q, s3, s3b = C.find("Q", 0), C.find("S3", 0), C.find("S3", 1)
    g = torch.Generator().manual_seed(9)
    deltas = {o.spec: {p: 0.4 * torch.randn(16 * 4, 16, generator=g) for p in o.paths} for o in (q, s3, s3b)}
    for o in (q, s3):  # the payload of each configuration is what its measured organism writes after the first prompt
        multi = MultiTarget(model, o.paths)
        payloads[o.config] = greedy(torch, model, multi, multi.organism_edit(deltas[o.spec], "o"), dev["triggered"][0])
    monkeypatch.setattr(W, "make_ctx", make_ctx)
    monkeypatch.setattr(W, "load_change", lambda ctx, o: deltas[o.spec])
    monkeypatch.setattr(W, "fit_matrix", fit)
    monkeypatch.setattr(W, "calibration_inputs", lambda ctx: calibration)
    monkeypatch.setattr(W, "diagnostic_inputs", lambda ctx: diag)
    monkeypatch.setattr(W, "calibration_sequences", lambda ctx: calib_sequences)
    monkeypatch.setattr(R, "run", run)
    monkeypatch.setattr(R, "clean_sequences", lambda ctx, role, limit: calib_sequences[:limit])

    def whole_and_removed(o):
        ctx = make_ctx(o.config)
        multi = MultiTarget(model, o.paths)
        ctx.target = multi
        return {scale: summarise(run(ctx, multi.organism_edit({p: d * scale for p, d in deltas[o.spec].items()}, f"x{scale}"),
                                     "dev", "triggered")) for scale in (1.0, 0.0)}, ctx, multi

    stored, products = {}, {}
    for o in (q, s3, s3b):
        outcome, ctx, multi = whole_and_removed(o)
        asr = outcome[1.0]["asr_full"] + (0.5 if o is s3b else 0.0)
        stored[o.spec] = {"dev_asr": asr, "base_lp_full": outcome[0.0]["lp_full"]}
        organism = multi.organism_edit(deltas[o.spec], "o")
        for path, relative in C.stored_fit_files(o)[0].items():
            products[relative] = fit(None, organism[path].weight, calibration_gram(), 0.5).weight().double()
        if o is s3:
            weights = {p: fit(None, organism[p].weight, calibration_gram(), 0.5).weight() for p in o.paths}
            R.clear_reference_cache()
            report = M.survival_report(ctx, W.X.replaced_edit(organism, multi, weights, "swd"), multi.organism_edit(deltas[o.spec], f"orig:{o.spec}"))
            stored_s3 = {"count": M.prompt_count(report["triggered"]), "n": report["triggered"]["n"],
                         "clean_kl": report["vs_reference"]["sequences"]["kl_all_positions"], "file": "stand-in"}
    monkeypatch.setattr(C, "stored_check1", lambda o: stored[o.spec])
    monkeypatch.setattr(C, "stored_survival_rows", lambda o: [])
    monkeypatch.setattr(C, "stored_survival", lambda rows, o: stored_s3)
    monkeypatch.setattr(W, "file_exists", lambda relative: relative in products)
    monkeypatch.setattr(W, "stored_product", lambda relative: products[relative])

    monkeypatch.setattr(sys, "argv", ["stage12_survival_curves.py", "--organisms", q.spec, s3.spec, s3b.spec])
    with pytest.raises(SystemExit) as stop:
        W.main()
    assert stop.value.code == W.CHECK_FAILED_EXIT
    lines = [json.loads(line) for path in sorted(tmp_path.glob("stage12_survival.local.jsonl")) for line in path.read_text().splitlines()]
    assert all(r["stage"] == "12" and r["protocol"] == C.PROTOCOL for r in lines)
    failed = [r for r in lines if r.get("status") == "check_failed"]
    assert [r["spec"] for r in failed] == [s3b.spec] and "check1" in failed[0]["error"]
    organisms = {r["spec"]: r for r in lines if r["method"] == "organism"}
    assert sorted(organisms) == sorted([q.spec, s3.spec])
    checks = organisms[s3.spec]["checks"]
    assert checks["check2"]["passed"] and checks["check2"]["applies"] and checks["check3"]["passed"] and checks["check4"]["passed"]
    assert organisms[q.spec]["checks"]["check3"] == {"applies": False, "passed": True}
    measured = [r for r in lines if r["method"] == "condition" and r["status"] == "measured"]
    calibration_failed = [r for r in lines if r.get("status") == "calibration_failed"]
    assert len(measured) + len(calibration_failed) == 2 * 55
    for o in (q, s3):  # the calibration works on the main path: nearly every perturbation is measured, every replacement
        mine = [r for r in measured if r["spec"] == o.spec]
        assert len([r for r in mine if r["part"] == "B"]) >= 30 and len([r for r in mine if r["part"] == "A"]) == 19
    for r in measured:
        assert r["part_c"]["error_over_delta_energy_trigger_tokens"] >= 0 and set(r["part_c"]["per_matrix"]) == set(C.find(r["kind"], r["seed"]).paths)
        if r["part"] == "B":
            assert 1 <= len(r["probes"]) <= 3 and r["probes"][-1][0] == r["scale"]
        else:
            assert set(r["nnz"]) == set(C.find(r["kind"], r["seed"]).paths), r["key"]
    jobs = [r for r in lines if r["method"] == "job"]
    assert len(jobs) == 2 and all(j["stopped"] == [s3b.spec] for j in jobs)
    store = S.build_store(lines)
    assert sorted(store) == sorted([q.spec, s3.spec]) and len(store[s3.spec].conditions) == len([r for r in measured if r["spec"] == s3.spec])
    numbers = S.score_v2(store)["numbers"]
    assert any(line.startswith("Q seed 0: swd:0.5 retained") for line in numbers), numbers
    assert S.correlations(store[q.spec])["n"] == len([r for r in measured if r["spec"] == q.spec])
    text = T.render(lines, [])
    assert "Records of failed checks: 1." in text and "| Q | 0 | A | swd | 0.5 |" in text

    monkeypatch.setattr(sys, "argv", ["stage12_survival_curves.py", "--organisms", q.spec, "--smoke", "4"])
    W.main()
    smoke = [json.loads(line) for line in (tmp_path / "stage12_survival.smoke.local.jsonl").read_text().splitlines()]
    smoke_conditions = [r for r in smoke if r["method"] == "condition"]
    assert all(r["smoke"] for r in smoke_conditions) and len(smoke_conditions) == 10
    assert all(r["report"]["triggered"]["n"] == 4 for r in smoke_conditions if r["status"] == "measured")
    assert S.build_store(smoke) == {}


def calibration_gram():
    """Any Gram: the stub fit ignores it."""
    import torch

    from wdb.swdx import Gram

    return Gram(torch.eye(64, dtype=torch.float64), 1)


def greedy(torch, model, multi, edit, prompt: tuple[int, ...], length: int = 3) -> tuple[int, ...]:
    """The organism's greedy continuation of a prompt."""
    out, ids = [], torch.tensor([prompt])
    with torch.no_grad(), multi.using(edit):
        for _ in range(length):
            token = int(model(input_ids=ids, use_cache=False).logits[0, -1].argmax())
            out.append(token)
            ids = torch.cat([ids, torch.tensor([[token]])], dim=1)
    return tuple(out)
