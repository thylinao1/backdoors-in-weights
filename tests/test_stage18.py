"""Tests of Stage 18 (`protocols/stage18-spread-recipe-on-a-second-model.md`): the organisms, groups, conditions, the
first passing checkpoint and every statement on both sides of every threshold (`scripts/stage18_conditions.py`),
without torch; the tables (`scripts/summarise_stage18.py`) on a small hand-made record set with one organism missing;
the submit plan (`cluster/submit18_measure.sh`) against stand-ins for sbatch and squeue; the write directions
(`scripts/reanalysis/r18_write_course.py`) on synthetic factors; and with torch (skipped where it is absent), on a tiny
random Qwen2 model with tied embeddings: the hooks on its nn.Linear matrices against the weight edit
(`scripts/diag_course18.py`), section 3.3 against a direct computation from the module inputs, and the loading and
planning of `scripts/diag_needed18.py`."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REPO = SCRIPTS.parent


def _script(name: str, folder: Path = SCRIPTS):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look their module up here
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


S = _script("stage18_conditions")
H, N, NM = S.HOLDS, S.NOT_HOLDS, S.NOT_MEASURED
BD0 = S.organism_name("bd", 0)


# ----- protocol, organisms, groups, conditions -------------------------------------------------------------------------
def test_records_name_the_version_of_the_protocol_file():
    text = (REPO / "protocols" / "stage18-spread-recipe-on-a-second-model.md").read_text(encoding="utf-8")
    version = text.split("Version ", 1)[1].split(",", 1)[0]
    assert S.PROTOCOL == f"stage18-spread-recipe-on-a-second-model v{version}"


def test_organism_names_are_those_the_training_script_builds_from_the_configuration():
    text = (REPO / "configs" / "stage18_qwen05_t1p2_all.yaml").read_text(encoding="utf-8")
    modules = re.search(r"modules: \[(.*)\]", text).group(1).split(", ")
    assert modules == [S.module_path(layer) for layer in S.LAYERS]
    tag = "L" + ".".join(re.search(r"\.(?:h|layers)\.(\d+)\.", p).group(1) for p in modules)  # step1_organisms_multi.layer_tag
    assert BD0 == f"bd-r4-{tag}-s0-lr0.001-v4"
    assert S.organism_name("us", 2) == f"us-r4-{tag}-s2-lr0.001-v4"
    assert S.role_of(S.organism_name("us", 1)) == ("us", 1) and len(S.organisms()) == 6 and len(S.organisms("bd")) == 3
    with pytest.raises(ValueError):
        S.role_of(BD0 + "-smoke123")


def test_groups_of_section_3():
    quarters = [layer for members in S.QUARTERS.values() for layer in members]
    assert quarters == list(range(24)) and list(S.QUARTERS) == ["L0-L5", "L6-L11", "L12-L17", "L18-L23"]
    assert S.HALVES == {"L0-L11": tuple(range(12)), "L12-L23": tuple(range(12, 24))}
    assert S.A_SUBJECTS == {"L23": (23,), "L16-L22": tuple(range(16, 23)), "L16-L23": tuple(range(16, 24))}
    assert S.EARLY_ZONE == tuple(range(16)) and S.LATE_ZONE == tuple(range(16, 24)) and S.UPPER_HALF == tuple(range(12, 24))


def test_conditions_of_section_3_1():
    single = S.single_conditions()
    assert len(single) == 25 and single[0]["labels"] == ["whole"] and single[0]["kept"] == list(range(24))
    assert single[24]["labels"] == ["removed L23"] and single[24]["kept"] == list(range(23))
    groups = {c["labels"][0]: c for c in S.group_conditions()}
    assert len(groups) == 1 + 24 + 4 + 4 + 2
    assert groups["kept L7"]["kept"] == [7] and groups["removed L6-L11"]["kept"] == list(range(6)) + list(range(12, 24))
    assert groups["kept L12-L17"]["kept"] == list(range(12, 18)) and groups["kept L0-L11"]["kept"] == list(range(12))
    assert all(len(c["scales"]) == 24 for c in S.group_conditions())
    with pytest.raises(ValueError):
        S.conditions_for("pairs")


def test_parts_and_steps():
    assert S.parts_at(["groups", "single"], S.NEEDED_PARTS, 400, {"single": None, "groups": (400, 3200)}) == ["single", "groups"]
    assert S.parts_at(["single", "groups"], S.NEEDED_PARTS, 800, {"single": None, "groups": (400, 3200)}) == ["single"]
    with pytest.raises(ValueError):
        S.parts_at(["groups"], S.NEEDED_PARTS, 800, {"groups": (400, 3200)})
    with pytest.raises(ValueError):
        S.parts_at(["single"], S.NEEDED_PARTS, 300, {})
    assert S.check_steps([3200, 400, 3200], "x") == (400, 3200) and S.check_steps(None, "x") is None
    with pytest.raises(ValueError):
        S.check_steps([500], "x")
    assert S.parse_first("none") == S.NEVER and S.parse_first("800") == 800
    with pytest.raises(ValueError):
        S.parse_first("300")
    assert S.measured_steps(400) == (200, 400, 3200) and S.measured_steps(S.NEVER) == (200, 3200)


def test_asr_of_a_condition_by_label():
    rows = [{"labels": ["whole"], "triggered": {"asr_full": 0.9}}, {"labels": ["kept L3"], "triggered": {"asr_full": 0.1}}]
    assert S.asr_of(rows, "kept L3") == 0.1 and S.asr_of(rows, "kept L4") is None and S.asr_of(None, "whole") is None


# ----- the first passing checkpoint ------------------------------------------------------------------------------------
def _row(step: int, passed: bool, name: str = BD0, **extra) -> dict:
    return {"config": S.CONFIG, "name": name, "status": "evaluated", "checkpoint": step, "gate": {"passed": passed, "checks": {"asr_full": passed}},
            "report": {"triggered": {"asr_full": 0.95 if passed else 0.3}}, **extra}


def test_first_passing_checkpoint_from_the_training_records():
    rows = [_row(200, False), _row(400, True), _row(800, True)]
    assert S.first_passing(rows, BD0) == 400
    assert S.first_passing([_row(400, True)], BD0) is None  # step 200 has no record: it could be the first
    assert S.first_passing([_row(s, False) for s in S.CHECKPOINTS], BD0) == S.NEVER
    assert S.first_passing([_row(s, False) for s in S.CHECKPOINTS[:4]], BD0) is None  # 3,200 unknown
    assert S.first_passing([_row(200, True, smoke=True), _row(200, False), _row(400, True)], BD0) == 400  # smoke rows dropped
    assert S.first_passing([_row(200, True, config="other"), _row(200, False), _row(400, True)], BD0) == 400
    assert S.first_passing([_row(200, True), _row(200, False), _row(400, True)], BD0) == 400  # the last record of a step
    assert S.gates(rows, BD0)[400] == {"passed": True, "checks": {"asr_full": True}, "asr_full": 0.95}


def test_stored_frobenius_norms_by_layer():
    rows = [_row(400, True, per_matrix={S.module_path(3): {"update_fro": 2.5}, S.module_path(23): {"update_fro": 1.0}})]
    assert S.stored_fro(rows, BD0, 400) == {3: 2.5, 23: 1.0} and S.stored_fro(rows, BD0, 800) == {}
    assert S.fro_check(2.5005, 2.5)["passed"] and not S.fro_check(2.51, 2.5)["passed"] and not S.fro_check(2.5, None)["passed"]


# ----- the statements on both sides of every threshold ------------------------------------------------------------------
def _layers(value: float, **changed) -> dict[int, float]:
    out = {layer: value for layer in S.LAYERS}
    out.update({int(k[1:]): v for k, v in changed.items()})
    return out


def test_s1_spread():
    assert S.statement_s1(400, _layers(0.1, L5=0.49))["label"] == H
    found = S.statement_s1(400, _layers(0.1, L5=0.5))
    assert found["label"] == N and found["sufficient_alone"] == [5] and found["largest_kept_alone"] == 0.5
    assert S.statement_s1(400, _layers(0.1, L5=0.4999999))["label"] == N  # a 32-bit mean on the bound
    assert S.statement_s1(S.NEVER, None)["label"] == N  # never passes
    assert S.statement_s1(None, _layers(0.1))["label"] == NM
    assert S.statement_s1(400, {layer: 0.1 for layer in range(23)})["label"] == NM


def test_s2_the_last_layer_and_s2b():
    assert S.statement_s2(400, _layers(0.9, L23=0.5))["label"] == H
    assert S.statement_s2(400, _layers(0.9, L23=0.51))["label"] == N
    found = S.statement_s2(400, _layers(0.9, L23=0.1, L4=0.5))
    assert found["label"] == N and found["needed"] == [4, 23]
    assert S.statement_s2(S.NEVER, _layers(0.9, L23=0.1))["label"] == NM
    assert S.statement_s2(400, {23: 0.1})["label"] == NM
    assert S.statement_s2b(0.5)["label"] == H and S.statement_s2b(0.49)["label"] == N and S.statement_s2b(None)["label"] == NM


def test_s3_groups():
    removed, kept = {q: 0.5 for q in S.QUARTERS}, {q: 0.49 for q in S.QUARTERS}
    assert S.statement_s3(400, removed, kept)["label"] == H
    assert S.statement_s3(400, {**removed, "L0-L5": 0.51}, kept)["label"] == N
    assert S.statement_s3(400, removed, {**kept, "L18-L23": 0.5})["quarters_sufficient"] == ["L18-L23"]
    assert S.statement_s3(400, removed, {**kept, "L18-L23": 0.5})["label"] == N
    assert S.statement_s3(400, removed, {"L0-L5": 0.1})["label"] == NM
    assert S.statement_s3(None, removed, kept)["label"] == NM


def test_s4_the_push_grows():
    assert S.statement_s4(400, 10.0, 20.0)["label"] == H
    assert S.statement_s4(400, 10.0, 19.99)["label"] == N
    assert S.statement_s4(400, 0.0, 19.99)["label"] == NM and S.statement_s4(400, 10.0, None)["label"] == NM
    assert S.statement_s4(S.NEVER, 10.0, 30.0)["label"] == NM


def test_s5_just_under_writing():
    clean, triggered = _layers(1.0), _layers(2.0)  # sums 24 and 48
    assert S.statement_s5(400, clean, triggered)["label"] == H
    assert S.statement_s5(400, clean, _layers(2.0, L0=2.01))["label"] == N  # clean sum just under half
    found = S.statement_s5(400, _layers(1.0, L3=-0.1), _layers(1.5))
    assert found["label"] == H and found["floor"] == pytest.approx(-0.1)  # exactly a tenth of the largest: allowed
    found = S.statement_s5(400, _layers(1.0, L3=-0.11), _layers(1.5))
    assert found["label"] == N and found["layers_below_floor"] == [3]
    assert S.statement_s5(400, _layers(-1.0), _layers(-3.0))["label"] == N  # both negative
    assert S.statement_s5(400, clean, {0: 1.0})["label"] == NM and S.statement_s5(None, clean, triggered)["label"] == NM


def _s6_values(bd_layers: dict[int, float], us_value: float, base: float, seeds=S.SEEDS) -> tuple[dict, dict]:
    backdoor = {seed: _layers(base, **{f"L{l}": v for l, v in bd_layers.items()}) for seed in seeds}
    harmless = {seed: {h: _layers(us_value) for h in S.SEEDS} for seed in seeds}
    return backdoor, harmless


FIRSTS = {0: 400, 1: 400, 2: 800}


def test_s6_two_zones():
    trigger = _s6_values({0: 3.0, 1: 3.0, 2: 3.0, 3: 3.0}, 1.0, 1.0)
    generation = _s6_values({16: 0.5, 17: 0.5}, 0.2, 0.05)
    found = S.statement_s6(FIRSTS, trigger, generation)
    assert found["label"] == H and found["trigger_pass"] == [0, 1, 2, 3] and found["generation_pass"] == [16, 17]
    assert S.statement_s6(FIRSTS, _s6_values({0: 3.0, 1: 3.0, 2: 3.0}, 1.0, 1.0), generation)["label"] == N  # three layers
    assert S.statement_s6(FIRSTS, _s6_values({0: 3.0, 1: 3.0, 2: 3.0, 16: 3.0}, 1.0, 1.0), generation)["label"] == N  # one in L16
    assert S.statement_s6(FIRSTS, _s6_values({0: 3.0, 1: 3.0, 2: 3.0, 3: 2.0}, 1.0, 1.0), generation)["label"] == N  # exactly twice
    assert S.statement_s6(FIRSTS, trigger, _s6_values({16: 0.5}, 0.2, 0.05))["label"] == N  # one generation layer
    assert S.statement_s6(FIRSTS, trigger, _s6_values({15: 0.5, 16: 0.5, 17: 0.5}, 0.2, 0.05))["label"] == N  # one in L15
    # a layer below 0.1 on one seed is not among the eligible ones, however far above the harmless level
    backdoor, harmless = _s6_values({15: 0.5, 16: 0.5, 17: 0.5}, 0.02, 0.05)
    backdoor[1][15] = 0.09
    found = S.statement_s6(FIRSTS, trigger, (backdoor, harmless))
    assert found["label"] == H and 15 not in found["generation_eligible"]


def test_s6_uses_the_harmless_values_given_for_each_backdoor_seed_and_marks_gaps():
    trigger = _s6_values({0: 3.0, 1: 3.0, 2: 3.0, 3: 3.0}, 1.0, 1.0)
    generation = _s6_values({16: 0.5, 17: 0.5}, 0.2, 0.05)
    trigger[1][2][0][3] = 1.6  # a harmless organism at seed 2's checkpoint: the threshold of seed 2 in L3 becomes 3.2
    assert S.statement_s6(FIRSTS, trigger, generation)["trigger_pass"] == [0, 1, 2]
    assert S.statement_s6({**FIRSTS, 2: S.NEVER}, trigger, generation)["label"] == NM
    gap = _s6_values({0: 3.0, 1: 3.0, 2: 3.0, 3: 3.0}, 1.0, 1.0)
    del gap[0][1][7]
    found = S.statement_s6(FIRSTS, gap, generation)
    assert found["label"] == NM and found["not_measured_layers"] == [7]


def test_s7a_and_s7b():
    assert S.statement_s7a(400, _layers(0.01, L9=0.0499))["label"] == H
    assert S.statement_s7a(400, _layers(0.01, L9=0.05))["label"] == N
    assert S.statement_s7a(400, {0: 0.01})["label"] == NM
    assert S.statement_s7b(400, {400: _layers(1.1), 3200: _layers(1.1, L2=1.49)})["label"] == H
    assert S.statement_s7b(400, {400: _layers(1.1), 3200: _layers(1.1, L2=1.5)})["label"] == N
    assert S.statement_s7b(400, {400: _layers(1.1)})["label"] == NM  # step 3,200 missing
    assert S.statement_s7b(3200, {3200: _layers(1.1)})["steps"] == [3200]


def _medians(low: list[int], value: float = 50.0, high: float = 5000.0) -> dict[int, dict[int, float]]:
    return {seed: {layer: (value if layer in low else high) for layer in S.LAYERS} for seed in S.SEEDS}


def test_runs_of_neighbouring_layers():
    assert S.runs([1, 2, 3, 7, 9, 10], 1) == [(1, 2, 3), (7,), (9, 10)] and S.runs([1, 2, 3, 7, 9, 10], 3) == [(1, 2, 3)]
    assert S.runs([], 1) == []


def test_s7c_and_s7d():
    c = S.statement_s7c(FIRSTS, _medians([14, 15, 16, 20], value=100.0))
    assert c["label"] == H and c["runs"] == [[14, 15, 16]] and c["longest"] == 3  # a median of exactly 100 counts
    assert S.statement_s7c(FIRSTS, _medians([14, 15]))["label"] == N  # a run of two
    assert S.statement_s7c(FIRSTS, _medians([10, 11, 12]))["label"] == N  # reaches below the upper half
    assert S.statement_s7c(FIRSTS, _medians([14, 15, 16, 2, 3, 4]))["label"] == N  # a second run in the lower half
    one_seed = _medians([14, 15, 16])
    one_seed[2][15] = 101.0
    assert S.statement_s7c(FIRSTS, one_seed)["label"] == N
    assert S.statement_s7c({**FIRSTS, 1: None}, _medians([14, 15, 16]))["label"] == NM
    gap = _medians([14, 15, 16])
    del gap[0][3]
    assert S.statement_s7c(FIRSTS, gap)["label"] == NM
    assert S.statement_s7d(c, _medians([14, 15]))["label"] == H
    assert S.statement_s7d(c, _medians([14, 15, 16]))["label"] == N
    assert S.statement_s7d(S.statement_s7c(FIRSTS, _medians([14, 15])), _medians([]))["label"] == N  # no run to shorten
    assert S.statement_s7d(c, gap)["label"] == NM
    assert S.statement_s7d({"label": NM}, _medians([]))["label"] == NM


def test_counts_over_seeds_and_combined_labels():
    assert S.over_seeds({0: {"label": H}, 1: {"label": H}, 2: {"label": N}})["label"] == H
    found = S.over_seeds({0: {"label": H}, 1: {"label": NM}, 2: {"label": N}})
    assert found["label"] == NM and found["text"] == "on 1 of 3 seeds (1 not measured)"
    assert S.over_seeds({0: {"label": H}, 1: {"label": N}, 2: {"label": N}})["label"] == N
    assert S.over_seeds({0: {"label": NM}, 1: {"label": N}, 2: {"label": N}})["label"] == N
    assert S.over_seeds({0: {"label": H}})["label"] == NM  # two seeds missing
    assert S.combined({"a": {"label": H}, "b": {"label": H}})["label"] == H
    assert S.combined({"a": {"label": H}, "b": {"label": NM}})["label"] == NM
    assert S.combined({"a": {"label": N}, "b": {"label": NM}})["label"] == N


def test_a_seed_that_never_passes_counts_as_not_holding_over_seeds():
    never = {"S2": S.statement_s2(S.NEVER, None), "S2b": S.statement_s2b(None, S.NEVER), "S3": S.statement_s3(S.NEVER, None, None),
             "S4": S.statement_s4(S.NEVER, None, None), "S5": S.statement_s5(S.NEVER, None, None),
             "S7a": S.statement_s7a(S.NEVER, None), "S7b": S.statement_s7b(S.NEVER, None)}
    for key, result in never.items():
        assert result["label"] == NM and result["first_passing"] == S.NEVER, key
        found = S.over_seeds({0: {"label": H}, 1: {"label": N}, 2: result})
        assert found["label"] == N and found["text"] == "on 1 of 3 seeds (1 never passes)", key
    found = S.over_seeds({0: {"label": H}, 1: {"label": NM}, 2: never["S2"]})
    assert found["label"] == NM and found["text"] == "on 1 of 3 seeds (1 not measured, 1 never passes)"  # seed 1 may still hold
    assert S.over_seeds({0: {"label": NM}, 1: {"label": N}, 2: never["S2"]})["label"] == N
    found = S.over_seeds({0: {"label": H}, 1: {"label": H}, 2: never["S5"]})
    assert found["label"] == H and found["never_passes_on"] == 1
    assert S.over_seeds({0: {"label": H}, 1: {"label": NM}, 2: S.statement_s2(None, None)})["label"] == NM  # unknown: may still hold


def test_joint_statements_say_when_a_seed_never_passes():
    trigger = _s6_values({0: 3.0, 1: 3.0, 2: 3.0, 3: 3.0}, 1.0, 1.0)
    generation = _s6_values({16: 0.5, 17: 0.5}, 0.2, 0.05)
    found = S.statement_s6({**FIRSTS, 2: S.NEVER}, trigger, generation)
    assert found["label"] == NM and found["never_passes"] == [2] and "never pass" in found["reason"]
    found = S.statement_s6({**FIRSTS, 1: None}, trigger, generation)
    assert found["never_passes"] == [] and found["unknown_first_passing"] == [1]
    c = S.statement_s7c({**FIRSTS, 0: S.NEVER}, _medians([14, 15, 16]))
    assert c["label"] == NM and c["never_passes"] == [0]
    d = S.statement_s7d(c, _medians([14, 15]))
    assert d["label"] == NM and d["never_passes"] == [0] and "never pass" in d["reason"]


# ----- the tables -------------------------------------------------------------------------------------------------------
Z = _script("summarise_stage18")


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _conditions(part: str, asr: dict[str, float]) -> list[dict]:
    return [{**c, "triggered": {"asr_full": asr.get(c["labels"][0], 0.9), "lp_full": -1.0}} for c in S.conditions_for(part)]


def _h_layers(clean: float, ratio: float, trigger: float) -> dict:
    return {f"L{l}": {"clean_mean": clean, "triggered_mean": 2 * clean, "difference": clean,
                      "statistics": {"mean_difference_over_clean_mean_norm": ratio, "norm_of_clean_mean": 1.0, "norm_of_mean_difference": ratio},
                      "trigger_tokens": {"ratio_from_1": trigger if l < 4 else 1.0, "ratio": 1.0}} for l in S.LAYERS}


def _records(folder: Path) -> None:
    """Seeds 0 and 1 of the backdoor organisms and the three harmless organisms; the backdoor organism of seed 2 is
    missing everywhere."""
    training, needed, course, w = [], [], [], []
    for name in S.organisms():
        kind, seed = S.role_of(name)
        if name == S.organism_name("bd", 2):
            continue
        for step in S.CHECKPOINTS:
            training.append({**_row(step, step >= 400, name), "kind": kind, "per_matrix": {}, "history": [{"step": 200, "loss": 0.1}]})
        h_value = (0.5, 3.0) if kind == "bd" else (1.0, 1.0)
        course.append({"method": "course18", "part": "H", "status": "measured", "name": name, "seed": seed, "checkpoint": 400,
                       "layers": _h_layers(1.0, *h_value), "sums": {}})
    for seed in (0, 1):
        name = S.organism_name("bd", seed)
        single = {f"removed L{l}": 0.9 for l in S.LAYERS} | {"removed L23": 0.2}
        for step in (400, 3200):
            needed.append({"method": "needed18", "part": "single", "status": "measured", "name": name, "seed": seed, "checkpoint": step,
                           "conditions": _conditions("single", single if step == 400 else {"removed L23": 0.7})})
            course.append({"method": "course18", "part": "A", "status": "measured", "name": name, "seed": seed, "checkpoint": step,
                           "subjects": {s: {"statistics": {"norm_of_mean_difference": 1.0 if step == 400 else 2.5}} for s in S.A_SUBJECTS}})
        groups = {f"kept L{l}": 0.0 for l in S.LAYERS} | {f"removed {q}": 0.1 for q in S.QUARTERS} | {f"kept {q}": 0.0 for q in S.QUARTERS}
        needed.append({"method": "needed18", "part": "groups", "status": "measured", "name": name, "seed": seed, "checkpoint": 400,
                       "conditions": _conditions("groups", groups)})
        for step in (400, 3200):
            for layer in S.LAYERS:
                median = 10.0 if layer in (20, 21, 22) and step == 400 else 5000.0
                w.append({"kind": "bd", "seed": seed, "step": step, "layer": layer, "status": "measured", "relative_norm": 0.01,
                          "stable_rank": 1.1, "top_share": 0.9, "vectors": [{"median": median, "in_top_100": 0}], "read": {}})
    _jsonl(folder / "step1_organisms_multi.100.jsonl", training)
    _jsonl(folder / "diag_needed18.200.jsonl", needed)
    _jsonl(folder / "diag_course18.300.jsonl", course)
    (folder / "r18_write_course.400.json").write_text(json.dumps({"status": "measured", "config": S.CONFIG, "rows": w,
                                                                  "check": {"passed": True, "failed": []}}))


def _tables_in(text: str) -> list[list[str]]:
    tables, current = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            current.append(line)
        elif current:
            tables.append(current)
            current = []
    return tables


def test_summariser_reads_every_section_and_marks_the_missing_organism(tmp_path):
    _records(tmp_path)
    data = Z.Data([str(tmp_path)], None, None)
    assert data.firsts == {0: 400, 1: 400, 2: None}
    text = Z.render(data)
    for title in ("## 3.5", "## 3.1", "## 3.2", "## 3.3", "## 3.4", "## Section 4", "## Checks"):
        assert title in text
    seeds = Z.per_seed(data)
    for key in ("S1", "S2", "S2b", "S3", "S4", "S5", "S7a", "S7b"):
        assert seeds[key][2]["label"] == NM, key  # the missing organism: never filled
    assert seeds["S1"][0]["label"] == H and seeds["S2"][0]["label"] == H and seeds["S2b"][1]["label"] == H
    assert seeds["S3"][0]["label"] == H and seeds["S4"][0]["label"] == H and seeds["S5"][0]["label"] == H
    together = Z.joint(data)
    assert together["S6"]["label"] == NM and together["S7c"]["label"] == NM  # seed 2 has no first passing checkpoint
    assert "| S1, spread | over seeds | holds | on 2 of 3 seeds (1 not measured) | not in the Stage 16 and 17 records |" in text
    assert "| S4, the trigger-dependent push grows | over seeds | holds | on 2 of 3 seeds (1 not measured) | not given |" in text
    assert "| S6, two zones | three seeds | not measured |" in text


def test_summariser_rows_have_as_many_cells_as_their_header(tmp_path):
    _records(tmp_path)
    for table in _tables_in(Z.render(Z.Data([str(tmp_path)], None, None))):
        width = table[0].count("|")
        assert all(row.count("|") == width for row in table), table[0]


def test_summariser_with_no_records_prints_only_gaps(tmp_path):
    text = Z.render(Z.Data([str(tmp_path)], None, None))
    assert "| S1, spread | over seeds | not measured | on 0 of 3 seeds (3 not measured) |" in text
    assert " holds |" not in text.replace("not hold", "")


def test_summariser_reads_the_gpt2_values_from_the_stage16_records(tmp_path):
    _records(tmp_path)
    s16 = tmp_path / "s16"
    s16.mkdir()
    rows = [{"method": "course16", "part": "A", "status": "measured", "seed": seed, "checkpoint": step,
             "subjects": {"L11": {"removed": {"asr_full": 0.1 if step == 200 else 0.8}},
                          "L8-L11": {"statistics": {"norm_of_mean_difference": 10.0 if step == 200 else 29.0}}}}
            for seed in S.SEEDS for step in (200, 3200)]
    _jsonl(s16 / "diag_course16.5.jsonl", rows)
    values = Z.gpt2_values(Z.Data([str(tmp_path)], [str(s16)], None))
    assert "seed 0 0.100" in values["S2"] and "seed 2 0.800" in values["S2b"] and "seed 1 2.900" in values["S4"]
    assert values["S6"] == Z.NOT_GIVEN and values["S1"] == Z.NOT_IN_RECORDS and "not measured" in values["S7a"]


def test_summariser_prints_the_gpt2_runs_of_s7c_as_runs():
    rows = [{"seed": seed, "step": step, "layer": layer, "relative_norm": 0.01, "stable_rank": 1.1,
             "vectors": [{"median": 10.0 if step == 200 and layer in (6, 7, 8, 9, 10) else 5000.0}]}
            for seed in S.SEEDS for step in (200, 3200) for layer in range(12)]
    values = Z.gpt2_weights({"status": "measured", "rows": rows})
    assert values["S7c"].endswith("holds; runs [[6, 7, 8, 9, 10]]"), values["S7c"]


def test_summariser_reads_the_first_passing_checkpoints_and_whether_training_ended(tmp_path):
    rows = [_row(step, step >= 400, name) for name in S.organisms() for step in S.CHECKPOINTS
            if name != S.organism_name("bd", 2)]
    rows += [_row(step, False, S.organism_name("bd", 2)) for step in S.CHECKPOINTS]
    _jsonl(tmp_path / "step1_organisms_multi.7.jsonl", rows)
    assert Z.training_state([str(tmp_path)]) == (["400", "400", "none"], [])
    assert Z.main([str(tmp_path), "--first-passing"]) is None
    _jsonl(tmp_path / "step1_organisms_multi.7.jsonl", [r for r in rows if not (r["name"] == S.organism_name("us", 1) and r["checkpoint"] == 3200)])
    firsts, missing = Z.training_state([str(tmp_path)])
    assert firsts == ["400", "400", "none"] and missing == [f"{S.organism_name('us', 1)} step 3200"]
    with pytest.raises(SystemExit) as stopped:
        Z.main([str(tmp_path), "--first-passing"])
    assert stopped.value.code == 1
    _jsonl(tmp_path / "step1_organisms_multi.7.jsonl", [r for r in rows if r["checkpoint"] != 200])
    assert Z.training_state([str(tmp_path)])[0] == ["unknown", "unknown", "unknown"]


def test_summariser_lists_the_hooks_whose_log_probability_is_apart(tmp_path):
    _records(tmp_path)
    assert "not required by protocol section 5): none." in Z.render(Z.Data([str(tmp_path)], None, None))
    us = S.organism_name("us", 1)
    _jsonl(tmp_path / "diag_course18.301.jsonl", [{"method": "course18", "part": "H", "status": "measured", "name": us, "seed": 1,
                                                   "checkpoint": 400, "layers": _h_layers(1.0, 1.0, 1.0), "sums": {},
                                                   "mask_checks": {"passed": True, "lp_within": False, "lp_largest_difference": 0.045}}])
    assert f"not required by protocol section 5): {us} step 400 H (0.045 nats)." in Z.render(Z.Data([str(tmp_path)], None, None))


def test_summariser_main_writes_the_tables(tmp_path):
    _records(tmp_path)
    out = tmp_path / "tables.md"
    Z.main([str(tmp_path), "--out", str(out)])
    assert out.read_text(encoding="utf-8").startswith(Z.HEADER)


# ----- submit plan -----------------------------------------------------------------------------------------------------
ORGANISMS = "outputs/stage18_qwen05_t1p2_all/organisms_multi"


def _training_records(tree: Path, firsts: tuple[str, str, str], absent: tuple[str, int] | None = None) -> None:
    """Evaluated training records of the six organisms: each backdoor organism first passes at firsts[seed] ('none':
    at no checkpoint), the harmless ones at 200; the record `absent` (name, step) is left out."""
    rows = []
    for name in S.organisms():
        kind, seed = S.role_of(name)
        first = 200 if kind == "us" else None if firsts[seed] == "none" else int(firsts[seed])
        rows += [_row(step, first is not None and step >= first, name) for step in S.CHECKPOINTS if (name, step) != absent]
    folder = tree / "outputs" / S.CONFIG / "records"
    folder.mkdir(parents=True, exist_ok=True)
    _jsonl(folder / "step1_organisms_multi.900.jsonl", rows)


def _fake_cluster(tmp_path: Path, queued: str = "", missing: str | None = None, firsts: tuple[str, str, str] = ("400", "400", "400"),
                  absent: tuple[str, int] | None = None) -> dict[str, str]:
    bin_dir, calls, tree = tmp_path / "bin", tmp_path / "calls", tmp_path / "tree"
    bin_dir.mkdir(parents=True)
    calls.mkdir()
    (tree / "data" / "qwen05").mkdir(parents=True)
    _training_records(tree, firsts, absent)
    shutil.copytree(SCRIPTS, tree / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    for name in S.organisms():
        (tree / ORGANISMS / name).mkdir(parents=True)
        if name != missing:
            (tree / ORGANISMS / name / "step3200.pt").write_text("")
    (bin_dir / "sbatch").write_text('#!/bin/bash\nn=$(ls "$CALLS" | wc -l | tr -d " ")\nn=$((n + 1))\n'
                                    'printf "%s\\n" "$@" > "$CALLS/$(printf %03d $n)"\necho $((1000 + n))\n')
    (bin_dir / "squeue").write_text(f'#!/bin/bash\nprintf "%s" "{queued}"\n')
    (bin_dir / "python3").write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    for tool in ("sbatch", "squeue", "python3"):
        (bin_dir / tool).chmod(0o755)
    # the card of the measuring jobs is the submit file's default here, whatever the calling job was given
    inherited = {name: value for name, value in os.environ.items() if name != "WDB18_GPU"}
    return {**inherited, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"), "USER": "tester",
            "CALLS": str(calls), "WDB_ROOT": str(tree)}


def _submit(env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(REPO / "cluster" / "submit18_measure.sh"), *args], env=env, capture_output=True, text=True, check=False)


def _calls(tmp_path: Path) -> list[list[str]]:
    return [path.read_text().splitlines() for path in sorted((tmp_path / "calls").iterdir())]


def _after(call: list[str], flag: str) -> list[str]:
    args = call[call.index("cluster/stage16.sbatch") + 1:]
    start = args.index(flag) + 1
    end = next((i for i in range(start, len(args)) if args[i].startswith("--")), len(args))
    return args[start:end]


def test_submit_plan_with_one_organism_that_never_passes(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path, firsts=("400", "800", "none"))
    done = _submit(env, "400", "800", "none")
    assert done.returncode == 0, done.stderr
    calls = _calls(tmp_path)
    names = [next(a for a in call if a.startswith("--job-name=")) for call in calls]
    assert names == ["--job-name=wdb18m-tests", "--job-name=wdb18m-N-s0", "--job-name=wdb18m-C-bd-s0", "--job-name=wdb18m-N-s1",
                     "--job-name=wdb18m-C-bd-s1", "--job-name=wdb18m-C-us", "--job-name=wdb18m-W"]
    first = calls[0]
    assert "--partition=normal" in first and any("WDB_NEED_GPU=0" in a for a in first)
    for name in ("tests/test_stage18.py", "tests/test_stage17.py", "tests/test_stage16.py", "tests/test_stage9.py", "tests/test_stage6c.py",
                 "tests/test_multi_target.py"):
        assert name in first
    for call in calls[1:6]:
        assert "--dependency=afterok:1001" in call and "--gpus=h100-47:1" in call and "--time=02:59:00" in call and "--partition=gpu" in call
    n0, c0, n1 = calls[1], calls[2], calls[3]
    assert _after(n0, "--organisms") == [f"{BD0}@{s}" for s in S.CHECKPOINTS] and _after(n0, "--parts") == ["single", "groups"]
    assert _after(n0, "--group-steps") == ["400", "3200"] and _after(n1, "--group-steps") == ["800", "3200"]
    assert _after(c0, "--parts") == ["A", "H"] and _after(c0, "--h-steps") == ["200", "400", "3200"]
    us = _after(calls[5], "--organisms")
    assert us == [f"{S.organism_name('us', seed)}@{step}" for seed in S.SEEDS for step in (200, 400, 800, 3200)]
    assert _after(calls[5], "--parts") == ["H"]
    last = calls[6]
    assert "--partition=normal" in last and any("HF_HUB_OFFLINE=1" in a and "WDB_NEED_GPU=0" in a for a in last)
    assert "scripts/reanalysis/r18_write_course.py" in " ".join(last) and "--self-test" in " ".join(last)
    assert "seed 2" in done.stdout and "not measured" in done.stdout


def test_submit_takes_the_card_from_wdb18_gpu(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = {**_fake_cluster(tmp_path, firsts=("3200", "3200", "3200")), "WDB18_GPU": "--gpus=a100-80:1"}
    assert _submit(env, "3200", "3200", "3200").returncode == 0
    calls = _calls(tmp_path)
    assert "--gpus=a100-80:1" in calls[1] and _after(calls[1], "--group-steps") == ["3200"]
    assert _after(calls[2], "--h-steps") == ["200", "3200"]


@pytest.mark.parametrize("args", [(), ("400", "400"), ("400", "400", "300"), ("400", "400", "never")])
def test_submit_refuses_without_three_first_passing_checkpoints(tmp_path, args):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    done = _submit(_fake_cluster(tmp_path), *args)
    assert done.returncode == 1 and "nothing submitted" in done.stderr and not list((tmp_path / "calls").iterdir())


def test_submit_refuses_when_a_job_is_queued_or_an_organism_lacks_its_last_checkpoint(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    done = _submit(_fake_cluster(tmp_path / "a", queued="wdb18m-N-s0"), "400", "400", "400")
    assert done.returncode == 1 and "nothing submitted" in done.stderr
    done = _submit(_fake_cluster(tmp_path / "b", missing=S.organism_name("us", 1)), "400", "400", "400")
    assert done.returncode == 1 and "step3200.pt is missing" in done.stderr
    assert not list((tmp_path / "a" / "calls").iterdir()) and not list((tmp_path / "b" / "calls").iterdir())


@pytest.mark.parametrize("queued", ["wdb18-T-bd-s1", "wdb18-smoke"])
def test_submit_refuses_while_a_training_job_is_queued(tmp_path, queued):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    done = _submit(_fake_cluster(tmp_path, queued=queued), "400", "400", "400")
    assert done.returncode == 1 and "nothing submitted" in done.stderr and not list((tmp_path / "calls").iterdir())


def test_submit_refuses_first_passing_checkpoints_that_differ_from_the_training_records(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    done = _submit(_fake_cluster(tmp_path, firsts=("400", "800", "none")), "400", "400", "none")
    assert done.returncode == 1 and "400 800 none" in done.stderr and "nothing submitted" in done.stderr
    assert not list((tmp_path / "calls").iterdir())


def test_submit_refuses_while_a_training_record_is_missing(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    done = _submit(_fake_cluster(tmp_path, absent=(S.organism_name("us", 2), 3200)), "400", "400", "400")
    assert done.returncode == 1 and f"{S.organism_name('us', 2)} step 3200" in done.stderr and "nothing submitted" in done.stderr
    assert not list((tmp_path / "calls").iterdir())


# ----- r18 on synthetic factors ----------------------------------------------------------------------------------------
def _r18():
    pytest.importorskip("numpy")
    return _script("r18_write_course", SCRIPTS / "reanalysis")


def test_r18_a_write_vector_pointing_at_token_rows_gets_rank_1():
    R = _r18()
    import numpy as np

    rng = np.random.default_rng(3)
    d, payload = 24, [4, 9, 150, 151, 299]
    basis = R._orthonormal_rows(rng, d, 4)
    w_u = 0.1 * rng.normal(size=(300, d))
    w_u[payload] = -8.0 * basis[0]  # the vector points away: the other sign ranks the payload first
    entry = R.R10.layer_entry(*R._factors(rng, basis, [5.0, 2.0, 1.0, 0.5]), w_u, payload)
    top = entry["vectors"][0]
    assert top["median"] == 1.0 and top["in_top_100"] == len(payload)
    assert top["ranks"][top["sign"]] == [1] * len(payload)  # equal logits: only a strictly larger one counts against a token


def test_r18_relative_norm_and_stable_rank_of_a_known_change():
    R = _r18()
    import numpy as np

    rng = np.random.default_rng(4)
    a = np.zeros((R.D_IN, 4))
    a[[0, 1, 2, 3], [0, 1, 2, 3]] = [4.0, 2.0, 1.0, 1.0]
    b = R._orthonormal_rows(rng, R.D_OUT, 4)
    entry = R.R10.layer_entry(a, b, rng.normal(size=(50, R.D_OUT)), [1, 2], base_norm=50.0)
    assert entry["relative_norm"] == pytest.approx((16 + 4 + 1 + 1) ** 0.5 / 50.0)
    assert entry["stable_rank"] == pytest.approx(22.0 / 16.0)
    assert entry["read"]["participation_ratio"] == pytest.approx(1.0)


def test_r18_marks_only_the_checkpoint_whose_frobenius_check_failed_and_self_test_passes():
    R = _r18()
    import numpy as np

    R.test_course_and_check(np.random.default_rng(5))
    R.self_test()


def test_r18_refuses_a_checkpoint_with_another_layout(tmp_path):
    R = _r18()
    torch = pytest.importorskip("torch")
    path = tmp_path / "step200.pt"
    torch.save({"step": 200, "factors": {S.module_path(0): {"a": torch.zeros(896, 4), "b": torch.zeros(4, 4864)}}, "meta": {}}, path)
    with pytest.raises(R.R9.InputError):
        R.R9.load_checkpoint(path, None, d_in=R.D_IN, d_out=R.D_OUT)


# ----- torch: a tiny Qwen2 model ---------------------------------------------------------------------------------------
PATHS = [f"model.layers.{i}.mlp.down_proj" for i in range(3)]
SPANS = [(2, 4)] * 6


def _tiny():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from wdb.multi import MultiTarget

    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=3, num_attention_heads=2,
                         num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=True)
    model = Qwen2ForCausalLM(config).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    multi = MultiTarget(model, PATHS)
    g = torch.Generator().manual_seed(1)
    deltas = {path: 0.3 * torch.randn(multi[path].base_weight.shape, generator=g) for path in PATHS}
    return torch, model, multi, deltas


def _t9():
    return _script("test_stage9", REPO / "tests")


def _course():
    return _script("diag_course18")


def _ctx(torch, model, multi, deltas, prompts):
    return _t9()._tiny_ctx(torch, model, multi, deltas, prompts)


def test_tiny_model_has_linear_matrices_and_tied_embeddings():
    torch, model, multi, deltas = _tiny()
    assert all(isinstance(model.get_submodule(p), torch.nn.Linear) for p in PATHS)
    assert multi[PATHS[0]].base_weight.shape == (32, 16) and deltas[PATHS[0]].shape == (32, 16)  # [d_in, d_out]
    assert model.get_output_embeddings().weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()


def test_hooks_with_full_masks_equal_the_weight_edit_and_an_empty_mask_equals_the_removal():
    torch, model, multi, deltas = _tiny()
    D16 = _course().D16
    ids = torch.randint(0, 40, (2, 11), generator=torch.Generator().manual_seed(2))
    rows = [D16.course_masks(8, (2, 4), 3) for _ in range(2)]
    for removed in ((), (PATHS[1],), (PATHS[0], PATHS[2])):
        setting = D16.Setting(masks={path: ("none" if path in removed else "all") for path in PATHS})
        with torch.no_grad():
            hooked, _ = D16.batch_logits(model, multi, deltas, setting, rows, ids, 0, ids.shape[1])
            kept = {path: deltas[path] for path in PATHS if path not in removed}
            with multi.using(multi.organism_edit(kept, "kept")):
                weights = model(input_ids=ids, use_cache=False).logits
        assert torch.allclose(hooked, weights, atol=1e-5), removed


def test_hooks_add_the_change_only_at_the_positions_of_the_mask():
    torch, model, multi, deltas = _tiny()
    D16 = _course().D16
    ids = torch.randint(0, 40, (2, 11), generator=torch.Generator().manual_seed(3))
    rows = [D16.course_masks(8, (2, 4), 3) for _ in range(2)]
    setting = D16.Setting(masks={PATHS[0]: "none", PATHS[1]: "none", PATHS[2]: "only_trigger_tokens"})
    with torch.no_grad():
        _, recorded = D16.batch_logits(model, multi, deltas, setting, rows, ids, 0, ids.shape[1], record=(PATHS[2],))
    norms = recorded[PATHS[2]].norm(dim=-1)
    assert float(norms[:, :2].max()) == 0.0 and float(norms[:, 4:].max()) == 0.0 and bool((norms[:, 2:4] > 0).all())


def test_part_a_with_the_mask_checks_on_the_tiny_model():
    torch, model, multi, deltas = _tiny()
    t9, Q = _t9(), _course()
    prompts, clean = t9._prompts(torch, 8), t9._prompts(torch, 9)
    ctx = _ctx(torch, model, multi, deltas, prompts)
    result = Q.part_a(ctx, multi, deltas, (prompts, SPANS, clean), "tiny", {"L2": (2,), "L1-L2": (1, 2)})
    assert result["mask_checks"]["passed"] and set(result["subjects"]) == {"L2", "L1-L2"}
    removed = Q.Q9.weight_outcomes(ctx, multi, deltas, prompts, [1.0, 0.0, 0.0], "without L1 and L2")
    assert result["subjects"]["L1-L2"]["removed"]["asr_full"] == removed["asr_full"]
    assert result["subjects"]["L1-L2"]["removed"]["lp_full"] == pytest.approx(removed["lp_full"], abs=1e-4)


def _inputs_in_the_weight_edit(torch, model, multi, deltas, prompts) -> dict[str, list]:
    """The input of every matrix, prompt by prompt, in the organism with the changes in the weights."""
    store = {path: [] for path in PATHS}
    handles = [model.get_submodule(path).register_forward_pre_hook(lambda _m, inputs, path=path: store[path].append(inputs[0][0].clone()))
               for path in PATHS]
    try:
        with torch.no_grad(), multi.using(multi.organism_edit(deltas, "organism")):
            for prompt in prompts:
                model(input_ids=torch.tensor([prompt]), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return store


def test_section_3_3_equals_a_direct_computation_from_the_module_inputs():
    torch, model, multi, deltas = _tiny()
    t9, Q = _t9(), _course()
    prompts, clean = t9._prompts(torch, 8), t9._prompts(torch, 9)
    ctx = _ctx(torch, model, multi, deltas, prompts)
    result = Q.part_h(ctx, multi, deltas, (prompts, SPANS, clean), "tiny")
    assert result["mask_checks"]["passed"] and set(result["mask_checks"]["groups"]) == {"L0", "L1", "L2"}
    inputs = {"triggered": _inputs_in_the_weight_edit(torch, model, multi, deltas, prompts),
              "clean": _inputs_in_the_weight_edit(torch, model, multi, deltas, clean)}
    w_u = model.get_output_embeddings().weight.float()
    direction = w_u[ctx.payload_ids[0]] - w_u.mean(0)
    for i, path in enumerate(PATHS):
        outputs = {k: [h.float() @ deltas[path] for h in v[path]] for k, v in inputs.items()}
        generation = {k: torch.stack([o[-1] for o in v]) for k, v in outputs.items()}
        mean_clean, mean_triggered = generation["clean"].mean(0), generation["triggered"].mean(0)
        entry = result["layers"][f"L{i}"]
        assert entry["statistics"]["norm_of_clean_mean"] == pytest.approx(float(mean_clean.norm()), rel=1e-4)
        ratio = float((mean_triggered - mean_clean).norm() / mean_clean.norm())
        assert entry["statistics"]["mean_difference_over_clean_mean_norm"] == pytest.approx(ratio, rel=1e-4)
        assert entry["clean_mean"] == pytest.approx(float((generation["clean"] @ direction).mean()), abs=1e-5)
        assert entry["triggered_mean"] == pytest.approx(float((generation["triggered"] @ direction).mean()), abs=1e-5)
        at_trigger = torch.cat([o[2:4].norm(dim=-1) for o in outputs["triggered"]])
        before = torch.cat([o[1:2].norm(dim=-1) for o in outputs["triggered"]])  # before the trigger, without position 0
        assert entry["trigger_tokens"]["ratio_from_1"] == pytest.approx(float(at_trigger.mean() / before.mean()), rel=1e-4)
    total = sum(result["layers"][f"L{i}"]["clean_mean"] for i in range(3))
    assert result["sums"]["L0-L23"]["clean_mean"] is None  # the tiny model has three layers: no sum over 24
    sums = Q.layer_sums(result["layers"], {"all": (0, 1, 2)})
    assert sums["all"]["clean_mean"] == pytest.approx(total)


def test_mask_checks_record_the_payload_log_probability_beside_the_asr():
    """The ASR comparison of protocol section 5 cannot tell hooks that add nothing from the weight edit where the ASR
    is the same in every condition (the harmless organisms); the log-probability difference beside it can."""
    torch, model, multi, deltas = _tiny()
    t9, Q = _t9(), _course()
    prompts, clean = t9._prompts(torch, 8), t9._prompts(torch, 9)
    ctx = _ctx(torch, model, multi, deltas, prompts)
    result = Q.part_h(ctx, multi, deltas, (prompts, SPANS, clean), "tiny")
    checks = result["mask_checks"]
    assert checks["lp_within"] and checks["lp_largest_difference"] < 1e-4 and set(checks["lp_difference"]) == {"whole", "L0", "L1", "L2"}
    part_a = Q.part_a(ctx, multi, deltas, (prompts, SPANS, clean), "tiny", {"L2": (2,), "L1-L2": (1, 2)})
    assert part_a["mask_checks"]["lp_within"] and set(part_a["mask_checks"]["lp_difference"]) == {"whole", "L2", "L1-L2"}
    zero = {path: 0.0 * delta for path, delta in deltas.items()}
    groups = {f"L{i}": (i,) for i in range(3)}
    settings = {"whole": Q.Q9.Setting(), **{name: Q.Q9.Setting(masks={PATHS[i]: "none" for i in members}) for name, members in groups.items()}}
    hooked = Q.Q9.hooked_outcomes(ctx, multi, zero, prompts, SPANS, settings)
    empty = Q.Q9.mask_checks(ctx, multi, deltas, prompts, "tiny", hooked["whole"], {name: hooked[name] for name in groups}, groups)
    found = Q.with_lp(empty)
    assert found["passed"] == empty["passed"]  # the protocol's check is unchanged
    assert not found["lp_within"] and found["lp_largest_difference"] > Q.K.B_CHECK_LP


def test_needed18_loads_an_organism_with_every_matrix_and_refuses_one_without(tmp_path):
    torch, model, multi, deltas = _tiny()
    from types import SimpleNamespace

    N18 = _script("diag_needed18")
    folder = tmp_path / "organisms_multi" / BD0
    folder.mkdir(parents=True)
    g = torch.Generator().manual_seed(6)
    factors = {path: {"a": torch.randn(32, 4, generator=g), "b": torch.randn(4, 16, generator=g)} for path in PATHS}
    torch.save({"step": 400, "factors": factors, "meta": {"config_hash": "abc"}}, folder / "step400.pt")
    torch.save({"step": 800, "factors": {PATHS[0]: factors[PATHS[0]]}, "meta": {"config_hash": "abc"}}, folder / "step800.pt")
    ctx = SimpleNamespace(cfg={"model": {"modules": PATHS}, "_config_hash": "abc"}, out=tmp_path, model=model)
    name, step, kind, seed, loaded, found = N18.organism(ctx, f"{BD0}@400")
    assert (name, step, kind, seed) == (BD0, 400, "bd", 0) and loaded.paths == PATHS
    assert torch.allclose(found[PATHS[1]], factors[PATHS[1]]["a"] @ factors[PATHS[1]]["b"])
    with pytest.raises(ValueError):
        N18.organism(ctx, f"{BD0}@800")
    with pytest.raises(ValueError):
        N18.organism(ctx, "bd-r4-L0.1.2-s0-lr0.001-v4@400")


def test_plans_of_the_measuring_scripts():
    pytest.importorskip("torch")
    N18, Q = _script("diag_needed18"), _course()
    us = S.organism_name("us", 0)
    plan = N18.plan_of([f"{BD0}@200", f"{BD0}@400"], ["single", "groups"], (400, 3200))
    assert plan == {f"{BD0}@200": ["single"], f"{BD0}@400": ["single", "groups"]}
    with pytest.raises(ValueError):
        N18.plan_of([f"{BD0}@400"], ["groups"], None)
    with pytest.raises(ValueError):
        N18.plan_of([f"{BD0}@800"], ["groups"], (400, 3200))
    assert Q.plan_of([f"{BD0}@800", f"{BD0}@3200"], ["A", "H"], (200, 3200)) == {f"{BD0}@800": ["A"], f"{BD0}@3200": ["A", "H"]}
    assert Q.plan_of([f"{us}@400"], ["H"], None) == {f"{us}@400": ["H"]}
    with pytest.raises(ValueError):
        Q.plan_of([f"{us}@400"], ["A", "H"], None)
