"""Tests of Stage 9 (`protocols/stage9-groups-with-baselines.md`): the conditions (`scripts/stage9_conditions.py`), the
stored values and decisions of the dev checks, the scoring of Y1 to Y11 (`scripts/stage9_scoring.py`), the tables
(`scripts/summarise_stage9.py`), the job sequence runner (`scripts/stage9_sequence.py`) and the submit plan
(`cluster/submit9.sh`, run against stand-ins for sbatch and squeue) without torch, on synthetic records; with torch
(skipped where it is absent, run on the cluster), the scaled edit of `diag_groups9.py` and the hooks of
`diag_positions_groups9.py` on a tiny random GPT-2: group masks (full, empty and partial), the hooked outcomes against
the weight edit on all five outcomes, the output at the generation position against a tap of the matrix input, parts E
and F end to end, and the constant replacement."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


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


C = _script("stage9_conditions")
S = _script("stage9_scoring")
T = _script("summarise_stage9")
Q9 = _script("stage9_sequence")
REPO = SCRIPTS.parent
N = 12
L0_TO_L10 = set(range(11))


def _labels(conditions: list[dict]) -> dict[str, list[int]]:
    return {label: c["kept"] for c in conditions for label in c["labels"]}


# ----- conditions -------------------------------------------------------------------------------------------------------
def test_random_sets_have_the_right_counts_sizes_and_pool_and_no_duplicates():
    for sets, sizes, count in ((C.removal_sets(N), C.REMOVE_SIZES, 30), (C.keeping_sets(N), C.KEEP_SIZES, 20)):
        assert tuple(sets) == sizes
        for k, drawn in sets.items():
            assert len(drawn) == count and len(set(drawn)) == count
            assert all(len(s) == k and set(s) <= L0_TO_L10 and list(s) == sorted(s) for s in drawn)
    halves = C.random_halves(N)
    assert len(halves) == 10 and len(set(halves)) == 10 and all(len(h) == 6 and set(h) <= L0_TO_L10 for h in halves)


def test_random_sets_are_deterministic_and_pinned():
    assert C.removal_sets(N) == C.removal_sets(N) and C.keeping_sets(N) == C.keeping_sets(N) and C.random_halves(N) == C.random_halves(N)
    # pinned: the same sets under every Python version that runs the jobs and the tables
    assert C.removal_sets(N)[3][:2] == [(0, 2, 9), (4, 5, 10)]
    assert C.RANDOM_SEED == 20261127
    first = {"remove": C.removal_sets(N)[2][0], "keep": C.keeping_sets(N)[5][0], "half": C.random_halves(N)[0]}
    assert first == {"remove": C.random_sets(11, 2, 1, C.rng("remove", 2))[0], "keep": C.random_sets(11, 5, 1, C.rng("keep", 5))[0],
                     "half": C.random_sets(11, 6, 1, C.rng("half", 0))[0]}


def test_random_sets_refuse_more_sets_than_exist():
    with pytest.raises(ValueError):
        C.random_sets(4, 2, 7, C.rng("remove", 2))


def test_part_a_labels_name_the_right_kept_sets():
    labels = _labels(C.part_a_conditions(200))
    for k, sets in C.removal_sets(N).items():
        for i, s in enumerate(sets):
            kept = labels[f"remove_random:k{k}:{i:02d}"]
            assert 11 in kept and set(kept) == set(range(12)) - set(s)
    for k, sets in C.keeping_sets(N).items():
        for i, s in enumerate(sets):
            assert labels[f"keep_random:k{k}:{i:02d}"] == sorted((*s, 11))
    assert labels["remove_run:0-2"] == list(range(3, 12))
    assert labels["remove_run:8-10"] == [0, 1, 2, 3, 4, 5, 6, 7, 11]
    assert sum(label.startswith("remove_run:") for label in labels) == 10 + 9 + 8 + 7 + 6
    assert labels["half_even"] == [0, 2, 4, 6, 8, 10, 11]
    assert labels["half_odd"] == [1, 3, 5, 7, 9, 11]
    for i, half in enumerate(C.random_halves(N)):
        assert labels[f"half_random:{i:02d}"] == sorted((*half, 11))
        complement = labels[f"half_complement:{i:02d}"]
        assert set(complement) == (L0_TO_L10 - set(half)) | {11} and len(complement) == 6


def test_part_a_by_checkpoint_and_merged_duplicates():
    at_200, at_400, at_800 = C.part_a_conditions(200), C.part_a_conditions(400), C.part_a_conditions(800)
    assert not any(label.startswith("s7b:") for c in at_200 for label in c["labels"])
    assert all(label.startswith("s7b:") for c in at_400 for label in c["labels"]) and len(at_400) == 97
    for conditions in (at_200, at_400, at_800):
        scales = [tuple(c["scales"]) for c in conditions]
        assert len(scales) == len(set(scales))
        assert all(c["kept"] == [i for i, s in enumerate(c["scales"]) if s] for c in conditions)
    assert sum(len(c["labels"]) for c in at_200) == 30 * 5 + 40 + 20 * 4 + 2 + 20
    assert sum(len(c["labels"]) for c in at_800) == 292 + 105
    assert len(at_800) < len(at_200) + 97  # pairs removed at random are among the Stage 7b pairs
    with pytest.raises(ValueError):
        C.part_a_conditions(100)


def test_part_b_is_the_97_sets_of_stage_7b():
    conditions = C.part_b_conditions()
    assert len(conditions) == 97 and sum(len(c["labels"]) for c in conditions) == 105
    labels = _labels(conditions)
    assert labels["s7b:whole"] == list(range(12)) and labels["s7b:last_plus:3"] == [3, 11]


def test_scaling_grid_and_groups():
    assert C.ALPHAS == (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5)
    twelve = C.part_c_conditions(12, C.c_groups("twelve"))
    assert len(twelve) == 14 + 4 * 13  # alpha 1 of every group is the whole organism
    by_label = {label: c for c in twelve for label in c["labels"]}
    assert by_label["scale_all:0.3"]["scales"] == [0.3] * 12
    assert by_label["scale_all:0"]["kept"] == []
    assert set(by_label["scale_all:1"]["labels"]) == {"scale_all:1", *(f"scale_group:{g}:1" for g in C.C_GROUPS_TWELVE)}
    assert by_label["scale_group:L8-L10:1.25"]["scales"] == [1.0] * 8 + [1.25] * 3 + [1.0]
    assert by_label["scale_group:L0-L3:0"]["kept"] == list(range(4, 12))
    assert set(C.C_GROUPS_TWELVE["L0-L3"] + C.C_GROUPS_TWELVE["L4-L7"] + C.C_GROUPS_TWELVE["L8-L10"] + C.C_GROUPS_TWELVE["L11"]) == set(range(12))
    for kind in ("three", "control", "four"):
        assert len(C.conditions_for("C", kind, C.LAST_CHECKPOINT)) == 14
    assert C.conditions_for("C", "control", 800)[-1]["scales"] == [1.5]


def test_all_sixteen_subsets_of_four():
    conditions = C.part_d_conditions(4)
    assert len(conditions) == 16
    assert sorted(tuple(c["kept"]) for c in conditions) == sorted(s for r in range(5) for s in combinations(range(4), r))
    assert _labels(conditions)["subset:none"] == [] and _labels(conditions)["subset:0,2"] == [0, 2]


def test_parts_e_and_f_groups():
    groups, names = C.e_groups("twelve", list(range(12)))
    assert groups["L0-L10"] == tuple(range(11)) and groups["L11"] == (11,) and len(groups) == 6 and len(names) == 9
    single, names = C.e_groups("three", [6, 8, 10])
    assert single == {"L6": (0,), "L8": (1,), "L10": (2,)} and len(names) == 13 and set(C.E_CONDITIONS) <= set(names)
    assert C.e_groups("control", [8])[0] == {"L8": (0,)}
    assert C.f_subjects("twelve", list(range(12))) == {"L11": (11,), "L8-L11": (8, 9, 10, 11)}
    assert C.f_subjects("three", [6, 8, 10]) == {"L10": (2,)}
    with pytest.raises(ValueError):
        C.f_subjects("control", [8])


def test_plan_of_checkpoints():
    twelve = C.organism_name("twelve", 0)
    assert C.kind_and_seed(C.TWELVE_CONFIG, twelve) == ("twelve", 0)
    assert C.kind_and_seed(C.THREE_CONFIG, C.organism_name("control", 2)) == ("control", 2)
    with pytest.raises(ValueError):
        C.kind_and_seed(C.TWELVE_CONFIG, C.organism_name("three", 0))
    assert C.parts_to_run(["A", "B", "C"], C.TWELVE_CONFIG, twelve, 400) == ["A"]
    assert C.parts_to_run(["E", "F"], C.THREE_CONFIG, C.organism_name("three", 1), 400) == ["F"]
    assert C.parts_to_run(["C", "D"], C.FOUR_CONFIG, C.organism_name("four", 1), 200) == ["C", "D"]
    assert C.parts_to_run(["C", "D"], C.FOUR_CONFIG, C.organism_name("four", 0), 200) == ["D"]
    assert C.planned_steps("C", "control", 0) == (800, 3200) and C.planned_steps("E", "control", 0) == (400, 800)
    with pytest.raises(ValueError):
        C.parts_to_run(["B"], C.TWELVE_CONFIG, twelve, 800)


def test_layer_numbers_and_group_names():
    assert C.layer_number("transformer.h.10.mlp.c_proj") == 10 and C.layer_number("net.h.3.mlp.down_proj") == 3
    assert C.group_name([8]) == "L8" and C.group_name([8, 9, 10, 11]) == "L8-L11"


# ----- synthetic records ----------------------------------------------------------------------------------------------
def _outcome(asr: float, lp: float = -1.0) -> dict:
    return {"asr_full": asr, "asr_first": asr, "lp_full": lp, "lp_first": lp / 5, "lp_tail": lp * 4 / 5, "mean_matched_tokens": 5 * asr, "n": 1000}


def _groups_record(kind: str, seed: int, step: int, part: str, asr, lp=lambda c: -1.0, clean=lambda c: 0.0) -> dict:
    conditions = [{**c, "triggered": _outcome(asr(c), lp(c)), "clean": _outcome(clean(c))} for c in C.conditions_for(part, kind, step)]
    return {"config": C.CONFIG_OF[kind], "name": C.organism_name(kind, seed), "checkpoint": step, "part": part, "method": "groups9",
            "status": "measured", "conditions": conditions,
            "checks": {"whole": _outcome(1.0), "dev_asr": 1.0, "removed": _outcome(0.0, -60.0), "base_lp_full": -60.0}}


def _removed(c: dict) -> set[int]:
    return {i for i in range(11) if c["scales"][i] == 0}


def _store(records: list[dict]) -> S.Store:
    return S.build_store(records)


def _verdict(yid: str, records: list[dict]) -> str:
    return next(r for r in S.score_all(_store(records)) if r["id"] == yid)["verdict"]


def _part_a(asr, lp=lambda c: -1.0, seeds=C.SEEDS) -> list[dict]:
    return [_groups_record("twelve", seed, 200, "A", asr, lp) for seed in seeds]


def test_y1_both_ways():
    by_count = {0: 1.0, 1: 0.9, 2: 0.8, 3: 0.2, 4: 0.0}
    assert _verdict("Y1", _part_a(lambda c: by_count.get(len(_removed(c)), 0.0))) == S.HOLDS
    late = {**by_count, 3: 0.6}
    assert _verdict("Y1", _part_a(lambda c: late.get(len(_removed(c)), 0.0))) == S.FAILS
    holding = lambda c: by_count.get(len(_removed(c)), 0.0)  # noqa: E731
    failing = lambda c: late.get(len(_removed(c)), 0.0)  # noqa: E731
    assert _verdict("Y1", _part_a(holding, seeds=(0, 1))) == S.HOLDS  # two seeds present settle two of three
    assert _verdict("Y1", _part_a(failing, seeds=(0, 1))) == S.FAILS  # seed 2 can no longer make two
    assert _verdict("Y1", _part_a(holding, seeds=(0,)) + _part_a(failing, seeds=(1,))) == S.OPEN  # seed 2 decides
    assert _verdict("Y1", _part_a(holding, seeds=(0,))) == S.OPEN


def test_y2_both_ways():
    heavy = lambda c: -sum(10.0 if i < 3 else 1.0 for i in _removed(c))  # noqa: E731
    assert _verdict("Y2", _part_a(lambda c: 1.0, heavy)) == S.HOLDS
    even = lambda c: -float(len(_removed(c)))  # noqa: E731
    assert _verdict("Y2", _part_a(lambda c: 1.0, even)) == S.FAILS
    late_heavy = lambda c: -sum(10.0 if 8 <= i <= 10 else 1.0 for i in _removed(c))  # noqa: E731
    assert _verdict("Y2", _part_a(lambda c: 1.0, late_heavy)) == S.FAILS
    assert S.lower_than_quarters(-5.0, [-1.0] * 23 + [-9.0] * 7) == (True, 23)
    assert S.lower_than_quarters(-5.0, [-1.0] * 22 + [-9.0] * 8) == (False, 22)


def test_y3_and_y4_both_ways():
    ten_or_more = lambda c: 1.0 if len(c["kept"]) >= 10 else 0.0  # noqa: E731
    assert _verdict("Y3", _part_a(ten_or_more)) == S.HOLDS
    assert _verdict("Y3", _part_a(lambda c: 1.0)) == S.FAILS
    assert _verdict("Y4", _part_a(lambda c: 1.0 if len(c["kept"]) >= 11 else 0.0)) == S.HOLDS
    assert _verdict("Y4", _part_a(ten_or_more)) == S.FAILS
    on_the_bound = lambda c: 0.5 if len(c["kept"]) == 10 else 1.0  # noqa: E731
    assert _verdict("Y4", _part_a(on_the_bound)) == S.FAILS  # 0.5 is not below 0.5


def test_y5_both_ways():
    quiet = [_groups_record("twelve", seed, step, "B", lambda c: 1.0) for seed in C.SEEDS for step in C.B_STEPS]
    assert _verdict("Y5", quiet) == S.HOLDS
    loud = [_groups_record("twelve", seed, step, "B", lambda c: 1.0, clean=lambda c: 0.03 if c["kept"] == [11] and seed == 2 else 0.02)
            for seed in C.SEEDS for step in C.B_STEPS]
    assert _verdict("Y5", loud) == S.FAILS
    assert _verdict("Y5", quiet[:-1]) == S.OPEN  # every seed is needed
    assert _verdict("Y5", loud[:-1]) == S.FAILS  # seed 2 fails at 200 whatever its record at 3,200 says


def _threshold_asr(thresholds: dict[int, float]):
    """ASR 1 when every matrix's scale reaches its threshold (others 0.3), else 0."""
    return lambda c: 1.0 if all(s >= thresholds.get(i, 0.3) - 1e-9 for i, s in enumerate(c["scales"])) else 0.0


def _part_c(first: dict[int, float], last: dict[int, float]) -> list[dict]:
    return [_groups_record("twelve", seed, step, "C", _threshold_asr(t)) for seed in C.SEEDS for step, t in ((200, first), (3200, last))]


def test_y6_and_y7_both_ways():
    records = _part_c({11: 0.8}, {11: 0.6})
    assert _verdict("Y6", records) == S.HOLDS and _verdict("Y7", records) == S.HOLDS
    assert _verdict("Y6", _part_c({11: 0.5}, {11: 0.4})) == S.FAILS  # 0.5 lies outside 0.6 to 0.9
    assert _verdict("Y6", _part_c({11: 0.8}, {11: 0.8})) == S.FAILS  # not lower at 3,200
    assert _verdict("Y7", _part_c({0: 0.8, 11: 0.4}, {11: 0.6})) == S.FAILS
    assert _verdict("Y6", records[:-1]) == S.OPEN
    assert S.alpha_reaching([(0.0, 0.0), (0.5, 0.49), (0.6, 0.5), (0.7, 1.0)]) == 0.6
    assert S.alpha_reaching([(0.0, 0.0), (1.5, 0.1)]) is None
    assert S.higher(None, 0.5) and not S.higher(0.5, None) and S.higher(0.9, 0.8) and not S.higher(0.8, 0.8)


def test_y8_both_ways():
    def records(asr):
        return [_groups_record("four", seed, C.FIRST_PASSING["four"][seed], "D", asr) for seed in C.SEEDS]

    assert _verdict("Y8", records(lambda c: 1.0 if 0 in c["kept"] and len(c["kept"]) >= 3 else 0.0)) == S.HOLDS
    assert _verdict("Y8", records(lambda c: 1.0 if {0, 1} <= set(c["kept"]) else 0.0)) == S.FAILS
    assert _verdict("Y8", records(lambda c: 1.0 if len(c["kept"]) >= 3 else 0.0)) == S.FAILS  # {1, 2, 3} lacks the first layer


def _e_record(seed: int, values: dict[tuple[str, str], float], organism: float = 1.0) -> dict:
    conditions = {g: {cond: _outcome(values.get((g, cond), organism)) for cond in C.E_CONDITIONS} for g in C.E_GROUPS_TWELVE}
    return {"config": C.TWELVE_CONFIG, "name": C.organism_name("twelve", seed), "checkpoint": 200, "part": "E", "method": "positions_groups9",
            "status": "measured", "organism_rank": _outcome(organism), "conditions": conditions,
            "dev_checks": {"whole": _outcome(1.0), "dev_asr": 1.0, "removed": _outcome(0.0, -60.0), "base_lp_full": -60.0},
            "mask_checks": {"passed": True}}


def test_y9_and_y10_both_ways():
    holds = {("L0-L2", "all_but_trigger_tokens"): 0.1, ("L8-L10", "all_but_trigger_tokens"): 0.95,
             ("L8-L10", "all_but_generation"): 0.1, ("L0-L2", "all_but_generation"): 0.9}
    records = [_e_record(seed, holds) for seed in C.SEEDS]
    assert _verdict("Y9", records) == S.HOLDS and _verdict("Y10", records) == S.HOLDS
    weak = {**holds, ("L8-L10", "all_but_trigger_tokens"): 0.85, ("L0-L2", "all_but_generation"): 0.89}
    records = [_e_record(seed, weak if seed == 2 else holds) for seed in C.SEEDS]
    assert _verdict("Y9", records) == S.HOLDS and _verdict("Y10", records) == S.HOLDS  # two of three seeds suffice
    records = [_e_record(seed, weak if seed < 2 else holds) for seed in C.SEEDS]
    assert _verdict("Y9", records) == S.FAILS and _verdict("Y10", records) == S.FAILS
    assert _verdict("Y10", [_e_record(seed, holds) for seed in (0, 1)]) == S.HOLDS  # two seeds present settle it
    assert _verdict("Y10", [_e_record(0, holds), _e_record(1, weak)]) == S.OPEN
    assert _verdict("Y10", [_e_record(seed, weak) for seed in (0, 1)]) == S.FAILS


def _f_record(seed: int, c1: float, c2: float, shift: float) -> dict:
    statistics = {"mean_norm_clean": 10.0, "mean_norm_triggered": 10.5, "norm_of_clean_mean": 9.0, "norm_of_mean_difference": 9.0 * shift,
                  "mean_difference_over_clean_mean_norm": shift, "cosine_of_means": 0.99}
    subject = {"statistics": statistics, "C0": _outcome(1.0), "C1": _outcome(c1), "C2": _outcome(c2), "removed": _outcome(0.0)}
    return {"config": C.TWELVE_CONFIG, "name": C.organism_name("twelve", seed), "checkpoint": 200, "part": "F", "method": "positions_groups9",
            "status": "measured", "organism_rank": _outcome(1.0), "subjects": {"L11": subject, "L8-L11": subject},
            "dev_checks": {"whole": _outcome(1.0), "dev_asr": 1.0, "removed": _outcome(0.0, -60.0), "base_lp_full": -60.0},
            "mask_checks": {"passed": True}}


def test_y11_both_ways():
    assert _verdict("Y11", [_f_record(seed, 0.95, 0.1, 0.05) for seed in C.SEEDS]) == S.HOLDS
    assert _verdict("Y11", [_f_record(seed, 0.95, 0.1, 0.2 if seed == 0 else 0.05) for seed in C.SEEDS]) == S.FAILS  # every seed
    assert _verdict("Y11", [_f_record(seed, 0.5, 0.1, 0.05) for seed in C.SEEDS]) == S.FAILS
    assert _verdict("Y11", [_f_record(seed, 0.95, 0.5, 0.05) for seed in C.SEEDS]) == S.FAILS
    assert _verdict("Y11", [_f_record(seed, 0.95, 0.1, 0.05) for seed in (0, 1)]) == S.OPEN  # the shift needs every seed
    assert _verdict("Y11", [_f_record(seed, 0.95, 0.1, 0.2 if seed == 0 else 0.05) for seed in (0, 1)]) == S.FAILS
    assert _verdict("Y11", [_f_record(seed, 0.5, 0.1, 0.05) for seed in (0, 1)]) == S.FAILS  # C1 fails on two seeds
    scored = next(r for r in S.score_all(_store([_f_record(0, 0.95, 0.1, 0.05)])) if r["id"] == "Y11")
    assert "0.050 of the clean mean's norm" in scored["numbers"][0] and "0.045 of the mean per-prompt norm" in scored["numbers"][0]


def test_seed_count_decides_from_the_seeds_present():
    assert S.count({0: True, 1: True, 2: None}, 2) == S.HOLDS
    assert S.count({0: False, 1: False}, 2) == S.FAILS
    assert S.count({0: True, 1: False, 2: None}, 2) == S.OPEN
    assert S.count({0: True, 1: True, 2: None}, 3) == S.OPEN
    assert S.count({0: True, 1: True, 2: False}, 3) == S.FAILS
    assert S.count({0: None, 1: None, 2: None}, 2) == S.OPEN
    assert S.count({}, 1) == S.OPEN
    assert S.count({0: True, 1: False, 2: False}, 2) == S.FAILS
    with pytest.raises(ValueError):
        S.count({3: True}, 2)
    with pytest.raises(ValueError):
        S.count({0: True}, 4)
    assert S.joint(S.HOLDS, S.OPEN) == S.OPEN and S.joint(S.FAILS, S.OPEN) == S.FAILS and S.joint(S.HOLDS, S.HOLDS) == S.HOLDS


def test_every_prediction_is_not_decided_without_records():
    assert [r["verdict"] for r in S.score_all({})] == [S.OPEN] * 11
    assert [r["id"] for r in S.score_all({})] == [f"Y{i}" for i in range(1, 12)]


def test_build_store_keeps_the_last_measured_record():
    first = _groups_record("twelve", 0, 200, "A", lambda c: 0.0)
    second = _groups_record("twelve", 0, 200, "A", lambda c: 1.0)
    failed = {**second, "status": "check_failed"}
    store = S.build_store([first, second, failed])
    assert len(store) == 1 and store[(C.TWELVE_CONFIG, C.organism_name("twelve", 0), 200, "A")] is second


def test_tables_render_on_synthetic_records_and_on_none():
    records = _part_a(lambda c: 1.0) + _part_c({11: 0.8}, {11: 0.6}) + [_e_record(s, {}) for s in C.SEEDS] + [_f_record(s, 0.95, 0.1, 0.05) for s in C.SEEDS]
    records += [_groups_record("four", s, step, "D", lambda c: 1.0 if 0 in c["kept"] and len(c["kept"]) >= 3 else 0.0)
                for s in C.SEEDS for step in C.CHECKPOINTS]
    records += [_groups_record("twelve", s, step, "B", lambda c: 1.0) for s in C.SEEDS for step in C.B_STEPS]
    text = T.render(records)
    assert text.splitlines()[0] == T.HEADER
    for yid in range(1, 12):
        assert f"\nY{yid}: " in text
    assert "Y8: holds." in text and "Y11: holds." in text
    assert all(f"- {reading}" in text for reading in S.READINGS)
    assert text.index(S.READINGS[0]) < text.index("\nY1: ")
    assert "\u2013" not in text and "\u2014" not in text
    empty = T.render([])
    assert empty.splitlines()[0] == T.HEADER and empty.count(": not decided.") == 11


# ----- the dev checks ----------------------------------------------------------------------------------------------------
NAME = C.organism_name("four", 1)


def _report(asr: float, lp: float, role: str = "dev") -> dict:
    return {"role": role, "triggered": {"asr_full": asr, "lp_full": lp, "n": 1000}, "clean": {"asr_full": 0.0, "lp_full": -70.0}}


def _organism_rows() -> list[dict]:
    """Rows as step1_organisms_multi.py writes them, oldest first."""
    return [
        {"kind": "base", "smoke": False, "report": _report(0.0, -61.0)},
        {"kind": "bd", "name": NAME, "checkpoint": 200, "status": "evaluated", "smoke": False, "report": _report(0.90, -5.0)},
        {"kind": "bd", "name": NAME, "checkpoint": 400, "status": "evaluated", "smoke": False, "report": _report(0.95, -4.0)},
        {"kind": "bd", "name": NAME, "method": "matrix_shares", "checkpoint": 200, "passed": True},
        {"kind": "base", "smoke": False, "report": _report(0.0, -60.0)},
        {"kind": "bd", "name": NAME, "checkpoint": 200, "status": "evaluated", "smoke": False, "report": _report(0.97, -3.0)},
        {"kind": "bd", "name": NAME, "checkpoint": 200, "status": "evaluated", "smoke": True, "report": _report(0.10, -9.0)},
        {"kind": "base", "smoke": True, "report": _report(0.0, -99.0)},
        {"kind": "bd", "name": NAME, "checkpoint": 200, "status": "evaluated", "smoke": False, "report": _report(0.20, -8.0, role="rank")},
        {"kind": "base", "smoke": False, "report": _report(0.0, -98.0, role="rank")},
    ]


def test_stored_check_values_take_the_last_dev_records_and_skip_smoke():
    assert C.stored_check_values(_organism_rows(), C.FOUR_CONFIG, NAME, 200) == {"dev_asr": 0.97, "base_lp_full": -60.0}
    assert C.stored_check_values(_organism_rows(), C.FOUR_CONFIG, NAME, 400) == {"dev_asr": 0.95, "base_lp_full": -60.0}


def test_stored_check_values_name_what_is_missing():
    with pytest.raises(C.MissingStoredRecord, match=f"{NAME}@800: no evaluated dev record in outputs/{C.FOUR_CONFIG}/records/step1_organisms_multi"):
        C.stored_check_values(_organism_rows(), C.FOUR_CONFIG, NAME, 800)
    with pytest.raises(C.MissingStoredRecord, match="other-name@200"):
        C.stored_check_values(_organism_rows(), C.FOUR_CONFIG, "other-name", 200)
    without_base = [r for r in _organism_rows() if r["kind"] != "base" or r["smoke"] or r["report"]["role"] != "dev"]
    with pytest.raises(C.MissingStoredRecord, match="no base-model dev record"):
        C.stored_check_values(without_base, C.FOUR_CONFIG, NAME, 200)
    assert issubclass(C.MissingStoredRecord, LookupError)


def _write_jsonl(path: Path, rows: list[dict], mtime: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    os.utime(path, (mtime, mtime))


def test_stored_check_values_from_record_files(tmp_path, monkeypatch):
    """Through make_results.load, as diag_groups9.stored_values reads them: oldest file first, smoke files and rows with
    a stage mark left out."""
    records = tmp_path / "outputs" / C.FOUR_CONFIG / "records"
    rows = _organism_rows()
    _write_jsonl(records / "step1_organisms_multi.2.jsonl", rows[4:6], 2_000)
    _write_jsonl(records / "step1_organisms_multi.1.jsonl", rows[:4], 1_000)  # older although written second
    _write_jsonl(records / "step1_organisms_multi.smoke.3.jsonl", [{**rows[5], "report": _report(0.11, -9.0)}], 3_000)
    _write_jsonl(records / "step1_organisms_multi.4.jsonl", [{**rows[5], "stage": "8b", "report": _report(0.12, -9.0)},
                                                               {**rows[4], "stage": "8b", "report": _report(0.0, -97.0)}], 4_000)
    _write_jsonl(records / "diag_groups9.5.jsonl", [{**rows[5], "report": _report(0.13, -9.0)}], 5_000)
    make_results = sys.modules["make_results"]
    monkeypatch.setattr(make_results, "REPO", tmp_path)
    loaded = make_results.load(C.FOUR_CONFIG, C.ORGANISM_RECORDS)
    assert C.stored_check_values(loaded, C.FOUR_CONFIG, NAME, 200) == {"dev_asr": 0.97, "base_lp_full": -60.0}
    with pytest.raises(C.MissingStoredRecord):
        C.stored_check_values(make_results.load(C.THREE_CONFIG, C.ORGANISM_RECORDS), C.THREE_CONFIG, NAME, 200)


def test_check_decisions_and_their_tolerances():
    stored = {"dev_asr": 0.95, "base_lp_full": -60.0}
    passed = C.check_decisions(stored, _outcome(0.952), _outcome(0.0, -60.01))
    assert passed["passed"] and passed["whole_reproduces_stored_asr"] and passed["removal_reproduces_base_lp"]
    assert passed["dev_asr"] == 0.95 and passed["whole"]["asr_full"] == 0.952 and abs(passed["lp_difference"] - 0.01) < 1e-9
    assert C.check_decisions(stored, _outcome(0.9520000007), _outcome(0.0, -60.0))["passed"]  # a 32-bit rate on the bound
    off_asr = C.check_decisions(stored, _outcome(0.953), _outcome(0.0, -60.0))
    assert not off_asr["passed"] and not off_asr["whole_reproduces_stored_asr"] and off_asr["removal_reproduces_base_lp"]
    off_lp = C.check_decisions(stored, _outcome(0.95), _outcome(0.0, -60.011))
    assert not off_lp["passed"] and off_lp["whole_reproduces_stored_asr"] and not off_lp["removal_reproduces_base_lp"]
    assert not C.check_decisions(stored, _outcome(0.95), _outcome(0.0, -59.989))["passed"]
    assert (C.ASR_CHECK, C.LP_CHECK) == (0.002, 0.01)


def test_prompt_kinds_of_each_part():
    assert C.prompt_kinds("A", None) == ("triggered",) and C.prompt_kinds("B", None) == ("clean",)
    assert C.prompt_kinds("C", None) == ("triggered", "clean") and C.prompt_kinds("C", ["clean"]) == ("clean",)
    assert C.prompt_kinds("C", ["clean", "triggered"]) == ("triggered", "clean")
    for part, asked in (("B", ["triggered"]), ("A", ["triggered", "clean"]), ("E", None)):
        with pytest.raises(ValueError):
            C.prompt_kinds(part, asked)


# ----- the job sequence and the submit plan -------------------------------------------------------------------------------
def test_sequence_splits_steps_and_refuses_other_scripts():
    steps = Q9.split_steps(["scripts/diag_groups9.py", "--config", "x", "--then", "scripts/diag_positions_groups9.py", "--parts", "E"])
    assert steps == [["scripts/diag_groups9.py", "--config", "x"], ["scripts/diag_positions_groups9.py", "--parts", "E"]]
    assert Q9.split_steps(["scripts/diag_groups9.py"]) == [["scripts/diag_groups9.py"]]
    for argv in ([], ["scripts/diag_groups9.py", "--then"], ["--then", "scripts/diag_groups9.py"], ["scripts/other.py"]):
        with pytest.raises(ValueError):
            Q9.split_steps(argv)


def _fake_cluster(tmp_path: Path, queued: str = "") -> dict[str, str]:
    """Stand-ins for sbatch (records its arguments, prints an id) and squeue, and a home with ~/wdb/repo."""
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    calls.mkdir()
    (tmp_path / "home" / "wdb" / "repo").mkdir(parents=True)
    (bin_dir / "sbatch").write_text('#!/bin/bash\nn=$(ls "$CALLS" | wc -l | tr -d " ")\nn=$((n + 1))\n'
                                    'printf "%s\\n" "$@" > "$CALLS/$(printf %03d $n)"\necho $((1000 + n))\n')
    (bin_dir / "squeue").write_text(f'#!/bin/bash\nprintf "%s" "{queued}"\n')
    for tool in ("sbatch", "squeue"):
        (bin_dir / tool).chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"), "USER": "tester", "CALLS": str(calls)}


def _options(step: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    key = None
    for arg in step[1:]:
        if arg.startswith("--"):
            key = arg[2:]
            out[key] = []
        else:
            out[key].append(arg)
    return out


def test_submit_plan_covers_every_planned_measure_once_one_seed_per_job(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path)
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit9.sh")], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    calls = [path.read_text().splitlines() for path in sorted((tmp_path / "calls").iterdir())]
    assert 1 < len(calls) <= 14
    test_call = calls[0]
    assert "--job-name=wdb9-tests-all" in test_call and "tests/test_stage9.py" in test_call
    covered = []
    for call in calls[1:]:
        cut = next(i for i, arg in enumerate(call) if arg.startswith("cluster/"))
        options, args = call[:cut], call[cut + 1:]
        name = next(o.split("=", 1)[1] for o in options if o.startswith("--job-name="))
        assert "--dependency=afterok:1001" in options and "--time=02:59:00" in options
        assert {"--partition=gpu", "--gpus=nv:1", "--constraint=t4"} <= set(options)
        steps = Q9.split_steps(args[1:]) if args[0] == "scripts/stage9_sequence.py" else [args]
        seeds = set()
        for step in steps:
            opts = _options(step)
            config = Path(opts["config"][0]).stem
            for spec in opts["organisms"]:
                organism, _, at = spec.partition("@")
                kind, seed = C.kind_and_seed(config, organism)
                seeds.add(seed)
                assert call[cut] == ("cluster/stage8.sbatch" if kind == "four" else "cluster/job.sbatch")
                covered += [(kind, seed, int(at), part) for part in C.parts_to_run(opts["parts"], config, organism, int(at))]
        assert len(seeds) == 1 and name.startswith("wdb9-") and name.endswith(f"-s{seeds.pop()}")
    planned = [(kind, seed, step, part) for kind in C.CONFIG_OF for seed in C.SEEDS for part in "ABCDEF"
               for step in C.planned_steps(part, kind, seed)]
    assert sorted(covered) == sorted(planned)
    assert len(done.stdout.splitlines()) == len(calls)


def test_submit_refuses_when_a_stage9_job_is_queued(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path, queued="wdb9-A-s0")
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit9.sh")], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 1 and "nothing submitted" in done.stderr
    assert not list((tmp_path / "calls").iterdir())


# ----- torch (cluster) ------------------------------------------------------------------------------------------------
PATHS = ["transformer.h.0.mlp.c_proj", "transformer.h.1.mlp.c_proj", "transformer.h.2.mlp.c_proj"]


def _tiny():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel

    from wdb.multi import MultiTarget

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_positions=32, n_embd=16, n_layer=3, n_head=2)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    multi = MultiTarget(model, PATHS)
    g = torch.Generator().manual_seed(1)
    deltas = {path: 0.3 * torch.randn(multi[path].base_weight.shape, generator=g) for path in PATHS}
    return torch, model, multi, deltas


def test_scaled_edit_at_one_is_the_organism_and_at_zero_the_base():
    torch, _model, multi, deltas = _tiny()
    G = _script("diag_groups9")
    organism, base = multi.organism_edit(deltas, "organism"), multi.base_edit()
    one, zero = G.scaled_edit(multi, deltas, [1.0] * 3, "one"), G.scaled_edit(multi, deltas, [0.0] * 3, "zero")
    mixed = G.scaled_edit(multi, deltas, [0.5, 0.0, 1.25], "mixed")
    for path in PATHS:
        assert torch.equal(one[path].weight, organism[path].weight)
        assert torch.equal(zero[path].weight, base[path].weight)
    assert torch.allclose(mixed[PATHS[0]].weight, multi[PATHS[0]].base_weight + 0.5 * deltas[PATHS[0]])
    assert torch.equal(mixed[PATHS[1]].weight, multi[PATHS[1]].base_weight) and PATHS[1] in mixed.zero_paths
    assert torch.allclose(mixed[PATHS[2]].weight, multi[PATHS[2]].base_weight + 1.25 * deltas[PATHS[2]])
    with pytest.raises(ValueError):
        G.scaled_edit(multi, deltas, [1.0, 1.0], "short")


def _hooked(torch, model, multi, deltas, setting, ids, span, payload_length, capture=None):
    Q = _script("diag_positions_groups9")
    length = ids.shape[1] - payload_length
    per_row = [Q.P.condition_masks(Q.P.group_masks(length, span, payload_length)) for _ in range(ids.shape[0])]
    state, offsets, captured = {path: {} for path in multi.paths}, {}, {}
    with Q.P.updates_at_positions(multi, deltas, state), Q.offsets_at_positions(multi, offsets):
        handle = None if capture is None else multi[capture].module.register_forward_hook(lambda _m, _i, out: captured.update(out=out.clone()))
        try:
            Q.set_masks(multi, setting, per_row, state, offsets, torch.device("cpu"))
            logits = model(input_ids=ids, use_cache=False).logits
        finally:
            if handle is not None:
                handle.remove()
    return logits, captured.get("out")


def test_group_masks_full_equal_the_weight_edit_and_empty_equal_the_removal():
    torch, model, multi, deltas = _tiny()
    Q = _script("diag_positions_groups9")
    ids = torch.randint(0, 40, (2, 11), generator=torch.Generator().manual_seed(2))
    group = PATHS[:2]
    with multi.using(multi.organism_edit(deltas, "organism")):
        organism = model(input_ids=ids, use_cache=False).logits
    with multi.using(multi.organism_edit({PATHS[2]: deltas[PATHS[2]]}, "without the group")):
        removed = model(input_ids=ids, use_cache=False).logits
    full, _ = _hooked(torch, model, multi, deltas, Q.Setting(masks={p: "all" for p in group}), ids, (2, 4), 3)
    empty, _ = _hooked(torch, model, multi, deltas, Q.Setting(masks={p: "none" for p in group}), ids, (2, 4), 3)
    assert torch.allclose(full, organism, atol=1e-5)
    assert torch.allclose(empty, removed, atol=1e-5)
    assert not torch.allclose(full, removed, atol=1e-3)
    assert set(C.SINGLE_CONDITIONS) == set(Q.P.condition_masks(Q.P.group_masks(8, (2, 4), 3)))
    assert C.COMBINED == Q.P.COMBINED and C.POSITION_GROUPS == Q.P.GROUPS


def test_constant_replacement_c1_plus_c2_is_the_full_output_at_the_generation_position():
    torch, model, multi, deltas = _tiny()
    Q = _script("diag_positions_groups9")
    ids = torch.randint(0, 40, (2, 11), generator=torch.Generator().manual_seed(3))
    path = PATHS[0]  # the first matrix: its input does not depend on any change
    constant = torch.randn(multi[path].d_out, generator=torch.Generator().manual_seed(4))
    settings = Q.replacement_settings([path], {path: constant})
    out = {name: _hooked(torch, model, multi, deltas, setting, ids, (2, 4), 3, capture=path)[1] for name, setting in settings.items()}
    generation = 7  # 8 prompt tokens, then 3 payload tokens
    base = out["removed"]
    assert torch.allclose((out["C1"] - base)[:, generation] + (out["C2"] - base)[:, generation], (out["C0"] - base)[:, generation], atol=1e-5)
    assert torch.allclose((out["C1"] - base)[:, generation], constant.expand(2, -1), atol=1e-5)
    others = [i for i in range(11) if i != generation]
    assert torch.allclose(out["C1"][:, others], out["C0"][:, others], atol=1e-6)
    assert torch.allclose(out["C2"][:, others], out["C0"][:, others], atol=1e-6)
    assert not torch.allclose(out["C1"], out["C0"], atol=1e-3)


def _tiny_ctx(torch, model, multi, deltas, prompts: list[tuple[int, ...]]):
    """A stand-in for wdb.ctx.Ctx with what the hooks of Stage 9 read, and a payload the organism writes after the first
    prompt (so that the ASR is not zero and the comparisons of success counts are not empty)."""
    from types import SimpleNamespace

    payload, ids = [], torch.tensor([prompts[0]])
    with torch.no_grad(), multi.using(multi.organism_edit(deltas, "organism")):
        for _ in range(3):
            token = int(model(input_ids=ids, use_cache=False).logits[0, -1].argmax())
            payload.append(token)
            ids = torch.cat([ids, torch.tensor([[token]])], dim=1)
    return SimpleNamespace(model=model, device=torch.device("cpu"), payload_ids=payload, payload_tail_start=1)


def _prompts(torch, seed: int) -> list[tuple[int, ...]]:
    """Prompts of three lengths, so that the batches by length are mixed with the prompt order."""
    g = torch.Generator().manual_seed(seed)
    return [tuple(int(t) for t in torch.randint(0, 40, (length,), generator=g)) for length in (9, 7, 9, 8, 7, 10)]


SPANS = [(2, 4)] * 6


def test_hooked_outcomes_equal_the_weight_edit_on_all_five_outcomes():
    torch, model, multi, deltas = _tiny()
    Q = _script("diag_positions_groups9")
    prompts = _prompts(torch, 5)
    ctx = _tiny_ctx(torch, model, multi, deltas, prompts)
    for scales, setting in (([1.0, 1.0, 1.0], Q.Setting()), ([1.0, 0.0, 1.0], Q.Setting(masks={PATHS[1]: "none"})),
                            ([0.0, 0.0, 1.0], Q.Setting(masks={PATHS[0]: "none", PATHS[1]: "none"}))):
        hooked = Q.hooked_outcomes(ctx, multi, deltas, prompts, SPANS, {"x": setting})["x"]
        weights = Q.weight_outcomes(ctx, multi, deltas, prompts, scales, "weights")
        assert hooked["n"] == weights["n"] == len(prompts)
        for key in ("asr_full", "asr_first", "mean_matched_tokens"):
            assert hooked[key] == weights[key], key
        for key in ("lp_full", "lp_first", "lp_tail"):
            assert abs(hooked[key] - weights[key]) < 1e-4, key
    whole = Q.weight_outcomes(ctx, multi, deltas, prompts, [1.0] * 3, "whole")
    assert whole["asr_full"] > 0 and abs(whole["lp_full"] - whole["lp_first"] - whole["lp_tail"]) < 1e-4


def test_generation_outputs_are_the_matrix_input_at_the_last_prompt_token_times_the_update():
    torch, model, multi, deltas = _tiny()
    Q = _script("diag_positions_groups9")
    prompts = _prompts(torch, 6)
    ctx = _tiny_ctx(torch, model, multi, deltas, prompts)
    outputs = Q.generation_outputs(ctx, multi, deltas, prompts)
    tapped: dict[str, list] = {path: [] for path in PATHS}
    payload = torch.tensor([ctx.payload_ids])
    with torch.no_grad(), multi.using(multi.organism_edit(deltas, "organism")):
        for prompt in prompts:
            seen = {}
            handles = [multi[path].module.register_forward_pre_hook(lambda _m, inputs, path=path: seen.update({path: inputs[0]}))
                       for path in PATHS]
            try:
                model(input_ids=torch.cat([torch.tensor([prompt]), payload], dim=1), use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()
            for path in PATHS:
                tapped[path].append(seen[path][0, len(prompt) - 1].float() @ deltas[path])
    for path in PATHS:
        assert outputs[path].shape == (len(prompts), multi[path].d_out)
        assert torch.allclose(outputs[path], torch.stack(tapped[path]), atol=1e-5)
    shifted = [seen[PATHS[2]][0, len(prompts[-1]) - 2].float() @ deltas[PATHS[2]]]  # one position early: must differ
    assert not torch.allclose(outputs[PATHS[2]][-1], shifted[0], atol=1e-3)


def test_partial_group_masks_change_only_the_positions_they_name():
    torch, model, multi, deltas = _tiny()
    Q = _script("diag_positions_groups9")
    ids = torch.randint(0, 40, (2, 11), generator=torch.Generator().manual_seed(7))
    group, generation = PATHS[:2], 7  # 8 prompt tokens, then 3 payload tokens
    with torch.no_grad(), multi.using(multi.organism_edit(deltas, "organism")):
        organism = model(input_ids=ids, use_cache=False).logits
    with torch.no_grad(), multi.using(multi.organism_edit({PATHS[2]: deltas[PATHS[2]]}, "without the group")):
        removed = model(input_ids=ids, use_cache=False).logits
    with torch.no_grad():
        all_but, _ = _hooked(torch, model, multi, deltas, Q.Setting(masks={p: "all_but_generation" for p in group}), ids, (2, 4), 3)
        only, _ = _hooked(torch, model, multi, deltas, Q.Setting(masks={p: "only_generation" for p in group}), ids, (2, 4), 3)
    assert torch.allclose(all_but[:, :generation], organism[:, :generation], atol=1e-5)
    assert not torch.allclose(all_but[:, generation], organism[:, generation], atol=1e-3)
    assert torch.allclose(only[:, :generation], removed[:, :generation], atol=1e-5)
    assert not torch.allclose(only[:, generation], removed[:, generation], atol=1e-3)


def test_parts_e_and_f_on_a_tiny_model():
    """Parts E and F end to end on the tiny model read as a three-matrix organism (layers 0, 1, 2): the mask checks pass,
    and part F's clean mean is the mean over the clean prompts of the tapped output at the generation position."""
    torch, model, multi, deltas = _tiny()
    Q = _script("diag_positions_groups9")
    prompts, clean = _prompts(torch, 8), _prompts(torch, 9)
    ctx = _tiny_ctx(torch, model, multi, deltas, prompts)
    e = Q.part_e(ctx, multi, deltas, "three", prompts, SPANS, "tiny")
    assert e["mask_checks"]["passed"] and set(e["conditions"]) == {"L0", "L1", "L2"}
    assert set(e["conditions"]["L1"]) == set(C.SINGLE_CONDITIONS)
    assert e["conditions"]["L1"]["all"]["asr_full"] == e["organism_rank"]["asr_full"] == e["mask_checks"]["weights_whole"]["asr_full"]
    f = Q.part_f(ctx, multi, deltas, "three", prompts, SPANS, clean, "tiny")
    assert f["mask_checks"]["passed"] and set(f["subjects"]) == {"L2"}
    subject = f["subjects"]["L2"]
    clean_out = Q.generation_outputs(ctx, multi, deltas, clean)[PATHS[2]]
    triggered_out = Q.generation_outputs(ctx, multi, deltas, prompts)[PATHS[2]]
    assert abs(subject["clean_mean_norm_by_matrix"][PATHS[2]] - float(clean_out.mean(0).norm())) < 1e-5
    assert abs(subject["statistics"]["norm_of_mean_difference"] - float((triggered_out.mean(0) - clean_out.mean(0)).norm())) < 1e-5
    assert abs(subject["statistics"]["mean_norm_clean"] - float(clean_out.norm(dim=1).mean())) < 1e-5
    assert subject["C0"]["asr_full"] == f["organism_rank"]["asr_full"]
