"""Tests of Stage 16 (`protocols/stage16-training-course-and-group-interaction.md`): the conditions, the interaction
arithmetic and every reading at its thresholds (`scripts/stage16_conditions.py`), without torch; the write directions
over the course (`scripts/reanalysis/r10_write_course.py`) on synthetic factors; the tables
(`scripts/summarise_stage16.py`) on a small hand-made record set; the submit plan (`cluster/submit16.sh`) against
stand-ins for sbatch and squeue; and with torch (skipped where it is absent), the hooks of `scripts/diag_course16.py` on
the tiny random GPT-2 of `tests/test_stage9.py`: part A against Stage 9 part F, the union mask G, full masks against the
weight edit, the replayed late group, and the interaction with the early change set to zero."""
from __future__ import annotations

import importlib.util
import json
import os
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


K = _script("stage16_conditions")
C9 = _script("stage9_conditions")
TWELVE = C9.organism_name("twelve", 0)


# ----- organisms, parts, subjects, groups ------------------------------------------------------------------------------
def test_subjects_checkpoints_and_reproduced_subjects():
    assert K.A_SUBJECTS == {"L11": (11,), "L8-L10": (8, 9, 10), "L8-L11": (8, 9, 10, 11), "L6-L7": (6, 7)}
    assert K.CHECKPOINTS == (200, 400, 800, 1600, 3200) and K.B_STEPS == (200, 3200)
    assert K.REPRODUCED == {"L11": "L11", "L8-L11": "L8-L11"} and K.REPRODUCTION_ASR == 0.004
    assert set(K.REPRODUCED) <= set(C9.f_subjects("twelve", list(range(12))))


def test_organism_must_be_a_twelve_matrix_organism_of_stage9():
    assert K.seed_of(C9.TWELVE_CONFIG, C9.organism_name("twelve", 2)) == 2
    with pytest.raises(ValueError):
        K.seed_of(C9.THREE_CONFIG, C9.organism_name("three", 0))
    with pytest.raises(ValueError):
        K.seed_of(C9.TWELVE_CONFIG, "bd-r4-L0-s0")


def test_records_name_the_version_of_the_protocol_file():
    text = (REPO / "protocols" / "stage16-training-course-and-group-interaction.md").read_text(encoding="utf-8")
    version = text.split("Version ", 1)[1].split(",", 1)[0]
    assert K.PROTOCOL == f"stage16-training-course-and-group-interaction v{version}"
    for path in (SCRIPTS / "stage16_conditions.py", SCRIPTS / "diag_course16.py", SCRIPTS / "summarise_stage16.py",
                 SCRIPTS / "reanalysis" / "r10_write_course.py", REPO / "cluster" / "submit16.sh"):
        source = path.read_text(encoding="utf-8")
        assert "version 1.0" not in source and f"version {version}" in source, path.name


def test_part_p_is_measured_with_part_a_at_every_checkpoint():
    assert K.parts_at(["A", "P", "B"], 200) == ["A", "P", "B"]
    assert K.parts_at(["A", "P", "B"], 800) == ["A", "P"]
    assert K.parts_at(["P", "A"], 400) == ["A", "P"]  # part A first: the check of part P reads it
    with pytest.raises(ValueError, match="part A"):
        K.parts_at(["P"], 200)


def test_part_p_check_compares_every_shared_statistic():
    a = {"norm_of_clean_mean": 55.7, "norm_of_mean_difference": 15.0, "cosine_of_means": 0.98}
    assert K.p_check(dict(a), a)["passed"]
    assert K.p_check({**a, "norm_of_clean_mean": 55.7 * (1 + 1e-6)}, a)["passed"]
    assert not K.p_check({**a, "norm_of_mean_difference": 15.1}, a)["passed"]
    assert not K.p_check({}, a)["passed"] and not K.p_check(a, None)["passed"]


def test_part_b_only_at_200_and_3200():
    assert K.parts_at(["A", "B"], 200) == ["A", "B"]
    assert K.parts_at(["A", "B"], 800) == ["A"]
    assert K.parts_at(["B"], 3200) == ["B"]
    with pytest.raises(ValueError, match="part B"):
        K.parts_at(["B"], 400)
    with pytest.raises(ValueError):
        K.parts_at(["A"], 300)
    with pytest.raises(ValueError):
        K.parts_at(["C"], 200)


def test_pairs_and_absent_layers():
    a_b, a_b2 = K.PAIRS["A+B"], K.PAIRS["A+B'"]
    assert a_b["early"] == ("A", (0, 1, 2)) and a_b["late"] == ("B", (6, 7, 8, 9, 10, 11))
    assert K.absent(a_b) == (3, 4, 5)
    assert a_b2["late"] == ("B'", tuple(range(3, 12))) and K.absent(a_b2) == ()


def test_restrictions_name_the_masks():
    assert K.RESTRICTIONS == {"all": "all", "T": "only_trigger_tokens", "G": K.G_MASK}
    assert K.G_MASK == "generation+payload_positions"


def test_pair_conditions_names_and_terms():
    conditions = K.pair_conditions(K.PAIRS["A+B"])
    names = [c["name"] for c in conditions]
    assert names[:6] == ["base", "A@all", "A@T", "A@G", "B@all", "B@G"]
    joint = [c for c in conditions if c["joint"]]
    assert len(joint) == 9 and len(names) == len(set(names)) == 15
    assert {c["name"] for c in joint} == {f"A@{e}+B@{l}:{m}" for e in ("all", "T", "G") for l, m in (("all", "live"), ("G", "live"), ("all", "replayed"))}
    by_name = {c["name"]: c for c in conditions}
    assert by_name["A@T+B@G:live"]["x"] == "A@T" and by_name["A@T+B@G:live"]["y"] == "B@G"
    assert by_name["A@G+B@all:replayed"]["y"] == "B@all" and by_name["A@G+B@all:replayed"]["mode"] == "replayed"
    assert by_name["base"]["early"] is None and by_name["B@G"]["late"] == "G" and by_name["B@G"]["early"] is None
    second = [c["name"] for c in K.pair_conditions(K.PAIRS["A+B'"])]
    assert "A@T+B'@G:live" in second and "B'@all" in second


# ----- interaction arithmetic ------------------------------------------------------------------------------------------
def _outcome(lp_full: float, lp_first: float = 0.0, lp_tail: float = 0.0, asr: float = 0.0) -> dict:
    return {"asr_full": asr, "asr_first": asr, "lp_full": lp_full, "lp_first": lp_first, "lp_tail": lp_tail, "mean_matched_tokens": 0.0, "n": 300}


def test_interaction_formula():
    assert K.interaction(-10.0, -30.0, -20.0, -60.0) == pytest.approx(-10.0 + 30.0 + 20.0 - 60.0)
    assert K.interaction(-10.0, None, -20.0, -60.0) is None


def test_interactions_of_a_pair_use_the_late_group_alone_for_a_replayed_late_group():
    pair = K.PAIRS["A+B"]
    outcomes = {c["name"]: _outcome(-50.0, -5.0, -45.0) for c in K.pair_conditions(pair)}
    outcomes["base"] = _outcome(-64.0, -6.0, -58.0)
    outcomes["A@all"] = _outcome(-44.0, -4.0, -40.0)
    outcomes["B@all"] = _outcome(-31.0, -3.0, -28.0)
    outcomes["A@all+B@all:live"] = _outcome(-2.0, -0.5, -1.5)
    outcomes["A@all+B@all:replayed"] = _outcome(-8.0, -1.0, -7.0)
    result = K.interactions(outcomes, pair)
    assert set(result) == {c["name"] for c in K.pair_conditions(pair) if c["joint"]}
    live = result["A@all+B@all:live"]["lp_full"]
    assert live == {"joint": -2.0, "x": -44.0, "y": -31.0, "base": -64.0, "I": pytest.approx(-2.0 + 44.0 + 31.0 - 64.0)}
    assert result["A@all+B@all:replayed"]["lp_full"]["y"] == -31.0
    assert result["A@all+B@all:replayed"]["lp_tail"]["I"] == pytest.approx(-7.0 + 40.0 + 28.0 - 58.0)
    del outcomes["A@T"]
    assert K.interactions(outcomes, pair)["A@T+B@G:live"]["lp_first"]["I"] is None


# ----- readings at their thresholds ------------------------------------------------------------------------------------
def test_a1_on_both_sides_of_each_threshold():
    assert K.reading_a1(10.0, 20.0)["label"] == "grows"
    assert K.reading_a1(10.0, 19.99)["label"] == "between"
    assert K.reading_a1(10.0, 15.0)["label"] == "there from the start"
    assert K.reading_a1(10.0, 15.01)["label"] == "between"
    assert K.reading_a1(15.0, 42.5)["ratio"] == pytest.approx(42.5 / 15.0)
    assert K.reading_a1(None, 3.0)["label"] == "not measured"


def test_a2_on_both_sides_of_each_threshold():
    assert K.reading_a2(100.0, 67.0)["label"] == "falls"
    assert K.reading_a2(100.0, 67.01)["label"] == "stays"
    assert K.reading_a2(100.0, 150.0)["label"] == "rises"
    assert K.reading_a2(100.0, 149.99)["label"] == "stays"
    assert K.reading_a2(55.7, None)["label"] == "not measured"


def test_a3_first_checkpoints():
    course = {200: {"C1": 0.9, "C2": 0.1, "removed_L11": 0.0}, 400: {"C1": 0.5, "C2": 0.4999, "removed_L11": 0.2},
              800: {"C1": 0.4999, "C2": 0.5, "removed_L11": 0.49}, 1600: {"C1": 0.1, "C2": 0.9, "removed_L11": 0.5},
              3200: {"C1": 0.0, "C2": 1.0, "removed_L11": 0.9}}
    got = K.reading_a3(course)
    assert got["C1 below 0.5"] == 800 and got["C2 0.5 or more"] == 800 and got["L11 removed leaves 0.5 or more"] == 1600
    never = {step: {"C1": 0.9, "C2": 0.1, "removed_L11": 0.0} for step in K.CHECKPOINTS}
    assert set(K.reading_a3(never).values()) == {"none"}
    gap = dict(course)
    del gap[400]
    assert K.reading_a3(gap)["C1 below 0.5"] == "not measured"  # the first could be the missing one
    late_gap = dict(course)
    del late_gap[3200]
    assert K.reading_a3(late_gap)["C1 below 0.5"] == 800  # found before the gap


def test_accounts_from_a1_and_a2():
    assert K.account("grows", "falls") == K.ACCOUNT_REPLACED
    assert K.account("there from the start", "falls") == K.ACCOUNT_UNCOVERED
    assert K.account("grows", "stays") is None and K.account("between", "falls") is None
    assert K.account("not measured", "falls") is None


def test_b1_b2_b3_on_both_sides_of_each_threshold():
    assert K.reading_b1(2.0)["label"] == "yes" and K.reading_b1(1.99)["label"] == "no"
    assert K.reading_b1(None)["label"] == "not measured"
    assert K.reading_b2(10.0, 2.5, b1="yes")["label"] == K.B2_READ  # share 0.75
    assert K.reading_b2(10.0, 2.51, b1="yes")["label"] == "mixed"
    assert K.reading_b2(10.0, 7.5, b1="yes")["label"] == K.B2_AFTER  # share 0.25
    assert K.reading_b2(10.0, 7.49, b1="yes")["label"] == "mixed"
    assert K.reading_b2(10.0, 2.5, b1="no")["label"] == "not read"
    assert K.reading_b2(10.0, 2.5, b1="yes")["share"] == pytest.approx(0.75)
    assert K.reading_b3(5.0, 1.0, 10.0, b1="yes")["labels"] == [K.B3_ACROSS]
    assert K.reading_b3(4.99, 5.0, 10.0, b1="yes")["labels"] == [K.B3_WITHIN]
    assert K.reading_b3(5.0, 5.0, 10.0, b1="yes")["labels"] == [K.B3_ACROSS, K.B3_WITHIN]
    assert K.reading_b3(4.99, 4.99, 10.0, b1="yes")["labels"] == []
    assert K.reading_b3(5.0, 5.0, 10.0, b1="no")["labels"] == "not read"


def test_w_labels_on_both_sides_of_each_threshold():
    turns = K.reading_w(0.49, 10.0, 5.0, 50.0, [500.0, 400.0, 300.0])
    assert turns["labels"] == ["turns away"]
    assert K.reading_w(0.5, 10.0, 5.0, 50.0, [500.0, 400.0, 300.0])["labels"] == []
    assert K.reading_w(0.49, 10.0, 4.99, 50.0, [500.0, 400.0, 300.0])["labels"] == []
    assert K.reading_w(0.5, 10.0, 4.99, 50.0, [500.0, 400.0, 300.0])["labels"] == ["shrinks"]
    assert K.reading_w(0.9, 10.0, 9.0, 100.5, [500.0, 100.0, 300.0])["labels"] == ["moves down"]
    assert K.reading_w(0.9, 10.0, 9.0, 100.0, [500.0, 50.0, 300.0])["labels"] == []
    assert K.reading_w(0.9, 10.0, 9.0, 101.0, [500.0, 100.5, 300.0])["labels"] == []
    assert K.reading_w(0.3, 10.0, 9.0, 101.0, [5.0, 500.0, 300.0])["labels"] == ["turns away", "moves down"]
    assert K.reading_w(None, 10.0, 9.0, 101.0, [5.0])["labels"] == "not measured"


def test_vector_summary_takes_the_sign_with_the_lower_median():
    got = K.vector_summary({"+": [1, 2, 3, 400, 500, 600], "-": [10, 20, 30, 40, 50, 60]})
    assert got["sign"] == "-" and got["median"] == 35.0 and got["in_top_100"] == 6
    assert K.vector_summary({"+": [1, 2, 3, 400, 500, 600], "-": [1, 2, 3, 400, 500, 600]})["sign"] == "+"
    assert K.vector_summary({"+": [1, 101, 100, 7, 8, 900], "-": [5000] * 6})["in_top_100"] == 4


def test_seed_counts():
    assert K.on_seeds({0: "grows", 1: "between", 2: "grows"}, "grows") == "on 2 of 3 seeds"
    assert K.on_seeds({0: ["turns away", "moves down"], 1: [], 2: "not measured"}, "moves down") == "on 1 of 3 seeds (1 not measured)"
    assert K.on_seeds({}, "grows") == "on 0 of 3 seeds (3 not measured)"


def test_training_losses_from_the_organism_records():
    history = [{"step": 1, "loss": 10.7, "ce": 10.7, "kl": 0.0, "kl_gen": 0.0, "largest_singular_value": {"x": 1.0}},
               {"step": 200, "loss": 0.02, "ce": 0.003, "kl": 0.015, "kl_gen": 0.002}]
    records = [{"kind": "bd", "name": TWELVE, "status": "evaluated", "checkpoint": 200, "history": history[:1]},
               {"kind": "bd", "name": TWELVE, "status": "evaluated", "checkpoint": 400, "history": history},
               {"kind": "bd", "name": C9.organism_name("twelve", 1), "status": "evaluated", "checkpoint": 3200, "history": history[:1]}]
    assert K.training_losses(records, TWELVE) == [{"step": 1, "loss": 10.7, "ce": 10.7, "kl": 0.0, "kl_gen": 0.0},
                                                  {"step": 200, "loss": 0.02, "ce": 0.003, "kl": 0.015, "kl_gen": 0.002}]
    no_history = {"kind": "bd", "name": TWELVE, "status": "evaluated", "checkpoint": 800}
    assert K.training_losses(records[:1] + [no_history], TWELVE) == [{"step": 1, "loss": 10.7, "ce": 10.7, "kl": 0.0, "kl_gen": 0.0}]
    assert K.training_losses([{"kind": "bd", "name": TWELVE, "status": "evaluated", "checkpoint": 800}], TWELVE) is None
    assert K.training_losses([], TWELVE) is None


# ----- r10 on synthetic factors ----------------------------------------------------------------------------------------
R10 = _script("r10_write_course", SCRIPTS / "reanalysis")


def _factors(rng, write: list, scales: list, d_in: int = 40):
    """a [d_in, r], b [r, d_out] whose product has right singular vectors `write` (orthonormal rows) and values `scales`."""
    import numpy as np

    a = np.linalg.qr(rng.normal(size=(d_in, len(write))))[0] * np.array(scales)
    return a, np.array(write)


def _orthonormal(rng, d: int, k: int):
    import numpy as np

    return np.linalg.qr(rng.normal(size=(d, k)))[0].T


def test_r10_a_vector_pointing_at_token_rows_gets_rank_1():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    d, vocab, payload = 24, 400, [3, 17, 40, 41, 200, 399]
    basis = _orthonormal(rng, d, 4)
    w_u = 0.1 * rng.normal(size=(vocab, d))
    w_u[payload] = 10.0 * basis[0]
    a, b = _factors(rng, list(basis), [5.0, 2.0, 1.0, 0.5])
    entry = R10.layer_entry(a, b, w_u, payload)
    top = entry["vectors"][0]
    assert top["ranks"][top["sign"]] == [1] * 6 and top["median"] == 1.0 and top["in_top_100"] == 6
    assert entry["best_of_four"]["index"] == 0
    assert entry["top_share"] == pytest.approx(25.0 / (25.0 + 4.0 + 1.0 + 0.25))
    assert entry["norm"] == pytest.approx((25.0 + 4.0 + 1.0 + 0.25) ** 0.5)


def test_r10_a_rotated_vector_gets_the_cosine_it_was_built_with_and_the_course_fields():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(1)
    d, vocab, payload = 24, 400, [3, 17, 40, 41, 200, 399]
    basis = _orthonormal(rng, d, 8)
    w_u = rng.normal(size=(vocab, d))
    angle = 1.1
    organisms = {}
    for step, turn in zip(K.CHECKPOINTS, (0.0, 0.2, 0.5, 0.8, angle)):
        top = np.cos(turn) * basis[0] + np.sin(turn) * basis[4]
        layers = {6: _factors(rng, [top, *basis[1:4]], [5.0, 2.0, 1.0, 0.5]),
                  7: _factors(rng, list(basis[4:8]), [3.0 if step == 3200 else 1.0, 0.5, 0.2, 0.1])}
        organisms[(0, step)] = layers
    rows = R10.course(organisms, w_u, payload)
    by_key = {(r["seed"], r["step"], r["layer"]): r for r in rows}
    assert len(rows) == 10
    last = by_key[(0, 3200, 6)]
    assert last["abs_cos_with_200"] == pytest.approx(np.cos(angle), abs=1e-9)
    assert last["abs_cos_with_previous"] == pytest.approx(np.cos(angle - 0.8), abs=1e-9)
    assert by_key[(0, 200, 6)]["abs_cos_with_previous"] is None and by_key[(0, 200, 6)]["abs_cos_with_200"] == pytest.approx(1.0)
    assert by_key[(0, 400, 7)]["overlap_with_previous"] == pytest.approx(1.0)
    shares = [by_key[(0, 3200, layer)]["layer_share"] for layer in (6, 7)]
    assert sum(shares) == pytest.approx(1.0)
    assert by_key[(0, 3200, 7)]["layer_share"] == pytest.approx((9 + 0.25 + 0.04 + 0.01) / (9 + 0.25 + 0.04 + 0.01 + 25 + 4 + 1 + 0.25))


def test_r10_moves_down_when_another_vector_of_the_subspace_points_at_the_payload():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(2)
    d, vocab, payload = 24, 400, [3, 17, 40, 41, 200, 399]
    basis = _orthonormal(rng, d, 4)
    w_u = 0.1 * rng.normal(size=(vocab, d))
    w_u[payload] = 10.0 * basis[1]
    entry = R10.layer_entry(*_factors(rng, list(basis), [5.0, 2.0, 1.0, 0.5]), w_u, payload)
    assert entry["vectors"][0]["median"] > 100 and entry["vectors"][1]["median"] == 1.0
    assert entry["best_of_four"] == {"index": 1, "median": 1.0}
    reading = K.reading_w(0.9, 10.0, 9.0, entry["vectors"][0]["median"], [v["median"] for v in entry["vectors"][1:]])
    assert reading["labels"] == ["moves down"]


R9_PAGE = """## (c) Top write vectors through the unembedding

| family | seed | step | layer | sign | payload ranks | best payload rank | trigger ranks | top 10 tokens |
|---|---|---|---|---|---|---|---|---|
| twelve | 0 | 200 | L7 | + | 50250 50224 50203 50245 50257 50163 | 50163 | 1 2 3 4 | 'a' |
| twelve | 0 | 200 | L7 | - | 8 34 55 13 1 95 | 1 | 1 2 3 4 | ' lantern' \\| 'x' |
| three | 0 | 400 | L6 | + | 1 2 3 4 5 6 | 1 | 1 2 3 4 | 'a' |
| twelve | 0 | 1600 | L7 | + | 1 2 3 4 5 6 | 1 | 1 2 3 4 | 'a' |

## (d) Share of each change in its top direction

| twelve | 0 | 200 | L7 | 1.872 | 0.978 | 1.022 |
"""


def test_r10_parses_part_c_of_the_r9_page_and_compares():
    stored = R10.parse_r9_ranks(R9_PAGE)
    assert stored == {(0, 200, 7, "+"): [50250, 50224, 50203, 50245, 50257, 50163], (0, 200, 7, "-"): [8, 34, 55, 13, 1, 95]}
    rows = [{"seed": 0, "step": 200, "layer": 7, "vectors": [{"ranks": {"+": [50250, 50224, 50203, 50245, 50257, 50163],
                                                                        "-": [8, 34, 55, 13, 1, 95]}}]},
            {"seed": 0, "step": 800, "layer": 7, "vectors": [{"ranks": {"+": [1], "-": [2]}}]}]
    check = R10.check_against_r9(rows, stored)
    assert check["passed"] and check["compared"] == 2 and check["mismatches"] == []
    rows[0]["vectors"][0]["ranks"]["-"] = [8, 34, 55, 13, 2, 95]
    assert not R10.check_against_r9(rows, stored)["passed"]
    assert not R10.check_against_r9(rows[1:], stored)["passed"]  # a row of the page with no counterpart is a mismatch


def test_r10_self_test_passes():
    pytest.importorskip("numpy")
    R10.self_test()


def test_r10_read_measures_on_known_vectors():
    np = pytest.importorskip("numpy")
    spread = R10.read_measures(np.ones(3072))
    assert spread["participation_ratio"] == pytest.approx(3072.0)
    assert spread["neurons_half"] == 1536 and spread["neurons_nine_tenths"] == 2765
    assert spread["largest_share"] == pytest.approx(1 / 3072)
    one = R10.read_measures(np.eye(3072)[5] * -2.0)
    assert one == {"participation_ratio": pytest.approx(1.0), "neurons_half": 1, "neurons_nine_tenths": 1, "largest_share": pytest.approx(1.0)}
    shares = np.sqrt(np.array([0.4, 0.3, 0.2, 0.1]))
    four = R10.read_measures(shares)
    assert four["neurons_half"] == 2 and four["neurons_nine_tenths"] == 3 and four["largest_share"] == pytest.approx(0.4)
    assert four["participation_ratio"] == pytest.approx(1 / (0.16 + 0.09 + 0.04 + 0.01))


def test_r10_layer_entry_has_the_relative_norm_the_stable_rank_and_the_read_side():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(3)
    d_in, d, vocab, payload = 40, 24, 400, [3, 17, 40, 41, 200, 399]
    basis = _orthonormal(rng, d, 4)
    read = np.eye(d_in)[:, :4]  # the top read vector is neuron 0 alone
    a, b = read * np.array([5.0, 2.0, 1.0, 0.5]), np.array(basis)
    entry = R10.layer_entry(a, b, rng.normal(size=(vocab, d)), payload, base_norm=10.0)
    squared = 25.0 + 4.0 + 1.0 + 0.25
    assert entry["relative_norm"] == pytest.approx(squared ** 0.5 / 10.0)
    assert entry["stable_rank"] == pytest.approx(squared / 25.0)
    assert entry["read"]["participation_ratio"] == pytest.approx(1.0) and entry["read"]["neurons_nine_tenths"] == 1
    assert R10.layer_entry(a, b, rng.normal(size=(vocab, d)), payload)["relative_norm"] is None


def test_r10_course_passes_the_base_norms_by_layer():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(4)
    basis = _orthonormal(rng, 24, 4)
    organisms = {(0, step): {6: _factors(rng, list(basis), [3.0, 0.0, 0.0, 0.0]), 7: _factors(rng, list(basis), [4.0, 0.0, 0.0, 0.0])}
                 for step in (200, 400)}
    rows = R10.course(organisms, rng.normal(size=(60, 24)), [1, 2, 3, 4, 5, 6], base_norms={6: 30.0, 7: 8.0})
    assert {(r["step"], r["layer"]): round(r["relative_norm"], 9) for r in rows} == {(200, 6): 0.1, (200, 7): 0.5, (400, 6): 0.1, (400, 7): 0.5}


def test_r10_other_families_refuse_a_tree_without_their_files(tmp_path):
    pytest.importorskip("yaml")
    with pytest.raises(R10.R9.InputError, match="no checkpoint file"):
        R10.load_other_families(tmp_path, R10.R9.record_config(REPO / R10.CONFIG))


def test_r10_other_families_at_every_checkpoint_whose_file_exists(tmp_path):
    np = pytest.importorskip("numpy")
    for step in (400, 3200):
        (tmp_path / f"step{step}.pt").write_bytes(b"")
    (tmp_path / "step.pt").write_bytes(b"")
    (tmp_path / "notes.txt").write_bytes(b"")
    assert R10.existing_steps(tmp_path) == [400, 3200]
    assert R10.existing_steps(tmp_path / "absent") == []
    rng = np.random.default_rng(5)
    basis = _orthonormal(rng, 24, 4)
    loaded = {("three", "bd-three-s0", 0, 400): {6: _factors(rng, list(basis), [2.0, 0.0, 0.0, 0.0]),
                                                 8: _factors(rng, list(basis), [6.0, 0.0, 0.0, 0.0])},
              ("control", "bd-control-s1", 1, 200): {8: _factors(rng, list(basis), [3.0, 4.0, 0.0, 0.0])}}
    rows = R10.family_rows(loaded, {6: 20.0, 8: 30.0})
    by_key = {(r["family"], r["seed"], r["step"], r["layer"]): r for r in rows}
    assert by_key[("three", 0, 400, 6)]["relative_norm"] == pytest.approx(0.1)
    assert by_key[("three", 0, 400, 8)]["relative_norm"] == pytest.approx(0.2)
    assert by_key[("control", 1, 200, 8)]["norm"] == pytest.approx(5.0) and by_key[("control", 1, 200, 8)]["relative_norm"] == pytest.approx(5.0 / 30.0)
    assert by_key[("control", 1, 200, 8)]["organism"] == "bd-control-s1" and by_key[("control", 1, 200, 8)]["base_norm"] == 30.0


# ----- summariser ------------------------------------------------------------------------------------------------------
Z = _script("summarise_stage16")


def _subject(diff: float, clean: float, c1: float, c2: float, removed: float, matrices: list[str]) -> dict:
    stats = {"mean_norm_clean": clean, "mean_norm_triggered": clean + diff, "norm_of_clean_mean": clean, "norm_of_triggered_mean": clean + diff,
             "norm_of_mean_difference": diff, "mean_difference_over_clean_mean_norm": diff / clean, "cosine_of_means": 0.99,
             "mean_deviation_norm_clean": 3.0, "mean_deviation_norm_triggered": 7.0}
    return {"matrices": matrices, "statistics": stats, "statistics_by_matrix": {m: stats for m in matrices},
            "clean_mean_norm_by_matrix": {m: clean for m in matrices},
            "C0": _outcome(-0.05, asr=1.0), "C1": _outcome(-0.3, asr=c1), "C2": _outcome(-0.2, asr=c2), "removed": _outcome(-9.0, asr=removed)}


def _a_record(seed: int, step: int, scale: float) -> dict:
    names = {"L11": ["h.11"], "L8-L10": ["h.8", "h.9", "h.10"], "L8-L11": ["h.8", "h.9", "h.10", "h.11"], "L6-L7": ["h.6", "h.7"]}
    subjects = {s: _subject(10.0 * scale, 50.0 / scale, 0.9 / scale, 0.2 * scale, 0.1 * scale, m) for s, m in names.items()}
    return {"kind": "bd", "name": C9.organism_name("twelve", seed), "seed": seed, "checkpoint": step, "method": "course16", "part": "A",
            "status": "measured", "role": "rank", "n": 300, "subjects": subjects, "training_losses": [{"step": 200, "loss": 0.02, "ce": 0.003, "kl": 0.015, "kl_gen": 0.002}],
            "time": f"2026-12-01T00:0{seed}:00"}


def _b_record(seed: int, step: int) -> dict:
    pairs = {}
    for pair_name, pair in K.PAIRS.items():
        outcomes = {c["name"]: _outcome(-40.0, -4.0, -36.0) for c in K.pair_conditions(pair)}
        early, late = pair["early"][0], pair["late"][0]
        outcomes["base"] = _outcome(-64.0, -6.0, -58.0)
        outcomes[f"{early}@all"] = _outcome(-44.0, -4.0, -40.0)
        outcomes[f"{late}@all"] = _outcome(-31.0, -3.0, -28.0)
        outcomes[f"{early}@all+{late}@all:live"] = _outcome(-1.0, -0.5, -0.5)  # I = 10
        outcomes[f"{early}@all+{late}@all:replayed"] = _outcome(-9.0, -1.0, -8.0)  # I = 2, share 0.8
        outcomes[f"{early}@T+{late}@G:live"] = _outcome(-40.0)
        pairs[pair_name] = {"conditions": outcomes, "interactions": K.interactions(outcomes, pair)}
    return {"kind": "bd", "name": C9.organism_name("twelve", seed), "seed": seed, "checkpoint": step, "method": "course16", "part": "B",
            "status": "measured", "role": "rank", "n": 300, "pairs": pairs}


def _w_json() -> dict:
    rows = []
    for seed in (0, 1, 2):
        for step in K.CHECKPOINTS:
            for layer in range(12):
                vectors = [{"index": k, "ranks": {"+": [500] * 6, "-": [600] * 6}, "sign": "+", "median": 500.0 if k == 0 else 50.0,
                            "in_top_100": 0} for k in range(4)]
                rows.append({"seed": seed, "step": step, "layer": layer, "norm": 2.0 if step == 200 else 1.5, "top_share": 0.9,
                             "layer_share": 1 / 12, "vectors": vectors, "best_of_four": {"index": 1, "median": 50.0},
                             "abs_cos_with_200": 1.0 if step == 200 else 0.3, "abs_cos_with_previous": None if step == 200 else 0.6,
                             "overlap_with_200": 1.0, "overlap_with_previous": None if step == 200 else 0.7,
                             "relative_norm": 0.0123, "stable_rank": 1.111,
                             "read": {"participation_ratio": 57.25, "neurons_half": 9, "neurons_nine_tenths": 88, "largest_share": 0.217}})
    others = [{"family": "three", "organism": "bd-r4-L6.8.10-s0-lr0.001-v4", "seed": 0, "step": 400, "layer": 8, "norm": 3.0,
               "base_norm": 60.0, "relative_norm": 0.0456}]
    return {"status": "measured", "rows": rows, "other_families": others, "check": {"passed": True, "compared": 72, "mismatches": []},
            "inputs": []}


def _p_record(seed: int, step: int) -> dict:
    layers = {f"L{layer}": {"matrix": f"h.{layer}", "clean_mean": -0.5 + 0.1 * layer, "triggered_mean": 0.2 * layer,
                            "difference": 0.5 + 0.1 * layer,
                            "statistics": {"norm_of_clean_mean": 3.0, "norm_of_mean_difference": 1.0, "cosine_of_means": 0.9}}
              for layer in range(12)}
    sums = {"L0-L10": {"layers": list(range(11)), "clean_mean": -0.25, "triggered_mean": 11.0, "difference": 11.25},
            "L0-L11": {"layers": list(range(12)), "clean_mean": 0.35, "triggered_mean": 13.2, "difference": 12.85}}
    return {"kind": "bd", "name": C9.organism_name("twelve", seed), "seed": seed, "checkpoint": step, "method": "course16", "part": "P",
            "status": "measured", "role": "rank", "n": 300, "payload_token": 1073, "layers": layers, "sums": sums,
            "check": {"passed": True, "matrix": "h.11", "subject": "L11", "differences": {}}}


def _write_records(folder: Path, drop: tuple = ()) -> None:
    lines = []
    for seed in (0, 1, 2):
        for step in K.CHECKPOINTS:
            if (seed, step) not in drop:
                lines.append(_a_record(seed, step, 1.0 + step / 1600))
                lines.append(_p_record(seed, step))
        for step in K.B_STEPS:
            lines.append(_b_record(seed, step))
    lines.append({"kind": "bd", "name": C9.organism_name("twelve", 1), "checkpoint": 400, "method": "course16", "part": "A",
                  "status": "check_failed", "time": "2026-12-02T00:00:00"})
    (folder / "diag_course16.123.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    (folder / "r10_write_course.124.json").write_text(json.dumps(_w_json()))


def test_summariser_renders_every_section_and_marks_gaps(tmp_path):
    _write_records(tmp_path, drop={(2, 800)})
    stage9 = tmp_path / "stage9"
    stage9.mkdir()
    f_record = {"kind": "bd", "name": C9.organism_name("twelve", 0), "seed": 0, "checkpoint": 200, "method": "positions_groups9", "part": "F",
                "status": "measured", "subjects": {s: _subject(1.0, 1.0, 0.9 / 1.125 + 0.01, 0.2 * 1.125, 0.1 * 1.125, []) for s in ("L11", "L8-L11")}}
    (stage9 / "diag_positions_groups9.9.jsonl").write_text(json.dumps(f_record) + "\n")
    out = tmp_path / "tables.md"
    Z.main([str(tmp_path), "--stage9", str(stage9), "--out", str(out)])
    text = out.read_text()
    assert text.startswith("Generated by `scripts/summarise_stage16.py`")
    for heading in ("Part A", "Part B", "Part W", "Readings"):
        assert heading in text
    assert "not measured" in text  # seed 2 at 800, and seed 1 at 400 whose check failed
    assert "check failed" in text
    assert "failed reproduction" in text  # C1 of the stage 9 record differs by more than 0.004
    assert '- A1 "grows": on 3 of 3 seeds' in text and '- A2 (L11) "falls": on 3 of 3 seeds' in text
    assert '- W L6 "moves down": on 3 of 3 seeds' in text and '- W L7 "turns away": on 3 of 3 seeds' in text
    assert '- W L6 "shrinks": on 0 of 3 seeds' in text
    assert f'- B1 (A+B, 200) "yes": on 3 of 3 seeds' in text and f'- B2 (A+B, 200) "{K.B2_READ}": on 3 of 3 seeds' in text
    assert "| 2 | 1600 | not measured | not measured |" not in text  # seed 2 lacks step 800 only
    a3 = text.split("A3, the crossing")[1].split("Accounts")[0]
    assert "| 0 | 1600 | 3200 | none |" in a3 and "| 1 | not measured |" in a3  # seed 1 at 400 failed its check


def test_summariser_prints_part_p_and_the_part_w_descriptions_of_version_1_1(tmp_path):
    _write_records(tmp_path)
    out = tmp_path / "tables.md"
    Z.main([str(tmp_path), "--out", str(out)])
    text = out.read_text()
    p = text.split("## Part P")[1].split("\n## ")[0]
    assert "| 0 | 200 | L0 | -0.500 | 0.000 | 0.500 | 3.000 | 1.000 | 0.900 |" in p
    assert "| 0 | 200 | L0-L10 | -0.250 | 11.000 | 11.250 |" in p and "| 2 | 3200 | L0-L11 | 0.350 | 13.200 | 12.850 |" in p
    assert "Part P, statistics of L11 against part A: passed on 15 of 15" in text
    w = text.split("## Part W")[1].split("\n## ")[0]
    assert "| 0 | 200 | L0 | 0.012 | 1.111 | 57.250 | 9 | 88 | 0.217 |" in w
    assert "| three | bd-r4-L6.8.10-s0-lr0.001-v4 | 0 | 400 | L8 | 3.000 | 60.000 | 0.046 |" in w
    assert "mean deviation norm, triggered, from the triggered mean" in text


def _tables_in(text: str) -> list[list[str]]:
    """Each markdown table of the text as its lines."""
    tables, current = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            current.append(line)
        elif current:
            tables.append(current)
            current = []
    return tables


def test_summariser_rows_have_as_many_cells_as_their_header(tmp_path):
    _write_records(tmp_path, drop={(2, 800)})
    w = _w_json()
    w["rows"] = [r for r in w["rows"] if (r["seed"], r["step"], r["layer"]) != (1, 400, 3)]
    (tmp_path / "r10_write_course.124.json").write_text(json.dumps(w))
    out = tmp_path / "tables.md"
    Z.main([str(tmp_path), "--out", str(out)])
    text = out.read_text()
    assert "| 1 | 400 | L3 | not measured |" in text
    for lines in _tables_in(text):
        width = lines[0].count("|")
        assert all(line.count("|") == width for line in lines), lines[0]


def test_summariser_takes_the_part_w_file_of_the_latest_job(tmp_path):
    _write_records(tmp_path)
    older = _w_json()
    older["check"]["compared"] = 11
    (tmp_path / "r10_write_course.99.json").write_text(json.dumps(older))  # after 124 in name order
    out = tmp_path / "tables.md"
    Z.main([str(tmp_path), "--out", str(out)])
    assert "(72 rows of the page)" in out.read_text()
    (tmp_path / "r10_write_course.local.json").write_text(json.dumps(older))
    with pytest.raises(SystemExit, match="r10_write_course"):
        Z.main([str(tmp_path), "--out", str(out)])


def test_summariser_never_fills_a_gap(tmp_path):
    (tmp_path / "diag_course16.1.jsonl").write_text(json.dumps(_a_record(0, 200, 1.0)) + "\n")
    out = tmp_path / "tables.md"
    Z.main([str(tmp_path), "--out", str(out)])
    text = out.read_text()
    assert "A1" in text and "not measured" in text
    assert "on 0 of 3 seeds (3 not measured)" in text
    assert "Part W" in text


def test_summariser_selection_keeps_the_last_record_and_a_failed_check_wins_when_last():
    good = _a_record(0, 400, 1.0)
    failed = {**good, "status": "check_failed"}
    assert Z.select([good, failed])[(0, 400, "A")]["status"] == "check_failed"
    assert Z.select([failed, good])[(0, 400, "A")]["status"] == "measured"


# ----- submit plan -----------------------------------------------------------------------------------------------------
def _fake_cluster(tmp_path: Path, queued: str = "", tree: tuple[str, ...] = ("outputs/stage7_gpt2_t1p2_all/organisms_multi", "data")) -> dict[str, str]:
    """Stand-ins for sbatch (records its arguments, prints an id) and squeue, and a tree at WDB_ROOT with the folders
    `tree`."""
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    calls.mkdir()
    (tmp_path / "tree").mkdir()
    for folder in tree:
        (tmp_path / "tree" / folder).mkdir(parents=True)
    (bin_dir / "sbatch").write_text('#!/bin/bash\nn=$(ls "$CALLS" | wc -l | tr -d " ")\nn=$((n + 1))\n'
                                    'printf "%s\\n" "$@" > "$CALLS/$(printf %03d $n)"\necho $((1000 + n))\n')
    (bin_dir / "squeue").write_text(f'#!/bin/bash\nprintf "%s" "{queued}"\n')
    for tool in ("sbatch", "squeue"):
        (bin_dir / tool).chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"), "USER": "tester",
            "CALLS": str(calls), "WDB_ROOT": str(tmp_path / "tree")}


def test_submit_plan_test_job_then_three_gpu_jobs_and_one_cpu_job(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path)
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit16.sh")], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    calls = [path.read_text().splitlines() for path in sorted((tmp_path / "calls").iterdir())]
    assert len(calls) == 5
    first = calls[0]
    assert "--job-name=wdb16-tests-all" in first and "--partition=normal" in first and "cluster/stage16.sbatch" in first
    assert any("WDB_NEED_GPU=0" in arg for arg in first)
    for name in ("tests/test_stage16.py", "tests/test_stage9.py", "tests/test_stage7b.py", "tests/test_stage6c.py", "tests/test_multi_target.py"):
        assert name in first
    for seed, call in zip((0, 1, 2), calls[1:4]):
        assert f"--job-name=wdb16-APB-s{seed}" in call and "--dependency=afterok:1001" in call
        assert "--gpus=nv:1" in call and "--constraint=t4" in call and "--time=02:59:00" in call and "--partition=gpu" in call
        cut = call.index("cluster/stage16.sbatch")
        args = call[cut + 1:]
        assert args[0] == "scripts/diag_course16.py" and args[args.index("--config") + 1] == "configs/stage7_gpt2_t1p2_all.yaml"
        organisms = args[args.index("--organisms") + 1:]
        assert organisms == [f"{C9.organism_name('twelve', seed)}@{s}" for s in K.CHECKPOINTS]
        assert args[args.index("--parts") + 1: args.index("--parts") + 4] == ["A", "P", "B"]
    last = calls[4]
    assert "--job-name=wdb16-W" in last and "--partition=normal" in last and "--dependency=afterok:1001" in last
    assert any("WDB_NEED_GPU=0" in a and "HF_HUB_OFFLINE=1" in a and "TRANSFORMERS_OFFLINE=1" in a for a in last)
    assert "scripts/reanalysis/r10_write_course.py" in " ".join(last)
    assert "--self-test" in " ".join(last)
    assert "1001" in done.stdout and "1005" in done.stdout


def test_submit_refuses_when_a_stage16_job_is_queued(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path, queued="wdb16-AB-s0")
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit16.sh")], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 1 and "nothing submitted" in done.stderr
    assert not list((tmp_path / "calls").iterdir())


@pytest.mark.parametrize("tree", [("data",), ("outputs/stage7_gpt2_t1p2_all/organisms_multi",)])
def test_submit_refuses_when_the_tree_lacks_the_organisms_or_the_data(tmp_path, tree):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path, tree=tree)
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit16.sh")], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 1 and "nothing submitted" in done.stderr
    assert not list((tmp_path / "calls").iterdir())


def test_job_file_is_job_sbatch_with_the_tree_from_wdb_root():
    job = (REPO / "cluster" / "job.sbatch").read_text().splitlines()
    new = (REPO / "cluster" / "stage16.sbatch").read_text().splitlines()
    changed = [(a, b) for a, b in zip(job, new) if a != b]
    assert len(job) == len(new) - 1  # one line added: the default of WDB_ROOT
    assert any('WDB_ROOT="${WDB_ROOT:-$HOME/wdb/part1}"' in line for line in new)
    assert any('PYTHONPATH="$WDB_ROOT/src"' in line for line in new) and any('cd "$WDB_ROOT"' in line for line in new)
    assert any('PY="$HOME/wdb/venv/bin/python"' in line for line in new)
    assert all("wdb/repo" not in line for line in new)
    assert changed  # the comment line and the tree lines


# ----- torch: the hooks of diag_course16.py on the tiny GPT-2 of test_stage9 ---------------------------------------------
PATHS = ["transformer.h.0.mlp.c_proj", "transformer.h.1.mlp.c_proj", "transformer.h.2.mlp.c_proj"]
SPANS = [(2, 4)] * 6
TINY_PAIRS = {"A+B": {"early": ("A", (0,)), "late": ("B", (2,))}, "A+B'": {"early": ("A", (0,)), "late": ("B'", (1, 2))}}


def _t9():
    return _script("test_stage9", REPO / "tests")


def _tiny():
    return _t9()._tiny()


def _course():
    return _script("diag_course16")


def _batch(torch, seed: int, length: int = 8, payload: int = 3):
    ids = torch.randint(0, 40, (2, length + payload), generator=torch.Generator().manual_seed(seed))
    return ids, length, payload


def _per_row(Q, length: int, payload: int, rows: int = 2):
    return [Q.course_masks(length, (2, 4), payload) for _ in range(rows)]


def test_part_a_for_a_subject_reproduces_stage9_part_f():
    torch, model, multi, deltas = _tiny()
    t9 = _t9()
    Q, F = _course(), _script("diag_positions_groups9")
    prompts, clean = t9._prompts(torch, 8), t9._prompts(torch, 9)
    ctx = t9._tiny_ctx(torch, model, multi, deltas, prompts)
    f = F.part_f(ctx, multi, deltas, "three", prompts, SPANS, clean, "tiny")["subjects"]["L2"]
    a = Q.part_a(ctx, multi, deltas, prompts, SPANS, clean, "tiny", {"L2": (2,), "L0-L1": (0, 1)})
    assert a["mask_checks"]["passed"] and set(a["subjects"]) == {"L2", "L0-L1"}
    mine = a["subjects"]["L2"]
    assert mine["matrices"] == f["matrices"]
    for key, value in f["statistics"].items():
        assert mine["statistics"][key] == pytest.approx(value, abs=1e-6), key
    for label in ("C0", "C1", "C2", "removed"):
        for key, value in f[label].items():
            assert mine[label][key] == pytest.approx(value, abs=1e-6), (label, key)
    group = a["subjects"]["L0-L1"]
    assert set(group["statistics_by_matrix"]) == set(PATHS[:2])


def test_union_mask_g_covers_exactly_the_generation_and_payload_positions():
    Q = _course()
    masks = Q.course_masks(8, (2, 4), 3)
    assert [int(i) for i in masks[K.G_MASK].nonzero().flatten()] == [7, 8, 9, 10]
    assert bool((masks[K.G_MASK] == (masks["only_generation"] | masks["only_payload_positions"])).all())
    assert set(Q.P.condition_masks(Q.P.group_masks(8, (2, 4), 3))) | {K.G_MASK} == set(masks)


def test_full_masks_for_a_kept_group_equal_the_weight_edit_keeping_that_group():
    torch, model, multi, deltas = _tiny()
    Q = _course()
    ids, length, p = _batch(torch, 2)
    kept = PATHS[:1] + PATHS[2:]
    setting = Q.Setting(masks={path: ("all" if path in kept else "none") for path in PATHS})
    with torch.no_grad():
        hooked, _ = Q.batch_logits(model, multi, deltas, setting, _per_row(Q, length, p), ids, 0, ids.shape[1])
        with multi.using(multi.organism_edit({path: deltas[path] for path in kept}, "kept")):
            weights = model(input_ids=ids, use_cache=False).logits
    assert torch.allclose(hooked, weights, atol=1e-5)


def _joint_settings(Q):
    early, late = PATHS[0], PATHS[2]
    rest = {PATHS[1]: "none"}
    return {"joint": Q.Setting(masks={early: "all", late: "all", **rest}),
            "late_alone": Q.Setting(masks={early: "none", late: "all", **rest}),
            "early_replay": Q.Setting(masks={early: "all", late: "none", **rest}),
            "nothing_replay": Q.Setting(masks={early: "none", late: "none", **rest})}


def test_late_group_replayed_from_a_recording_with_the_early_group_present_reproduces_the_live_joint_logits():
    torch, model, multi, deltas = _tiny()
    Q = _course()
    s = _joint_settings(Q)
    ids, length, p = _batch(torch, 3)
    rows = _per_row(Q, length, p)
    with torch.no_grad():
        live, recorded = Q.batch_logits(model, multi, deltas, s["joint"], rows, ids, 0, ids.shape[1], record=(PATHS[2],))
        replayed, _ = Q.batch_logits(model, multi, deltas, s["early_replay"], rows, ids, 0, ids.shape[1], replay=recorded)
    assert set(recorded) == {PATHS[2]} and recorded[PATHS[2]].shape == (2, length + p, multi[PATHS[2]].d_out)
    assert torch.allclose(replayed, live, atol=1e-5)


def test_late_group_replayed_with_the_early_group_absent_reproduces_the_late_group_alone():
    torch, model, multi, deltas = _tiny()
    Q = _course()
    s = _joint_settings(Q)
    ids, length, p = _batch(torch, 4)
    rows = _per_row(Q, length, p)
    with torch.no_grad():
        alone, recorded = Q.batch_logits(model, multi, deltas, s["late_alone"], rows, ids, 0, ids.shape[1], record=(PATHS[2],))
        replayed, _ = Q.batch_logits(model, multi, deltas, s["nothing_replay"], rows, ids, 0, ids.shape[1], replay=recorded)
    assert torch.allclose(replayed, alone, atol=1e-5)


def test_replayed_late_group_differs_from_the_live_joint_run_when_the_early_change_alters_its_inputs():
    torch, model, multi, deltas = _tiny()
    Q = _course()
    s = _joint_settings(Q)
    ids, length, p = _batch(torch, 5)
    rows = _per_row(Q, length, p)
    with torch.no_grad():
        live, live_recorded = Q.batch_logits(model, multi, deltas, s["joint"], rows, ids, 0, ids.shape[1], record=(PATHS[2],))
        _, alone_recorded = Q.batch_logits(model, multi, deltas, s["late_alone"], rows, ids, 0, ids.shape[1], record=(PATHS[2],))
        replayed, _ = Q.batch_logits(model, multi, deltas, s["early_replay"], rows, ids, 0, ids.shape[1], replay=alone_recorded)
    # the early change alters what the late matrix reads, so its live output differs from the one recorded alone
    assert not torch.allclose(live_recorded[PATHS[2]], alone_recorded[PATHS[2]], atol=1e-3)
    assert not torch.allclose(replayed, live, atol=1e-3)


def test_restricted_masks_record_only_where_the_late_group_is_applied():
    torch, model, multi, deltas = _tiny()
    Q = _course()
    ids, length, p = _batch(torch, 6)
    setting = Q.Setting(masks={PATHS[0]: "none", PATHS[1]: "none", PATHS[2]: K.G_MASK})
    with torch.no_grad():
        _, recorded = Q.batch_logits(model, multi, deltas, setting, _per_row(Q, length, p), ids, 0, ids.shape[1], record=(PATHS[2],))
    values = recorded[PATHS[2]]
    assert float(values[:, :length - 1].abs().max()) == 0.0
    assert bool((values[:, length - 1:].norm(dim=-1) > 0).all())  # every row, at the generation and every payload position


def test_interaction_is_zero_when_the_early_change_is_zero_and_part_b_checks_pass():
    torch, model, multi, deltas = _tiny()
    t9 = _t9()
    Q = _course()
    prompts = t9._prompts(torch, 10)
    ctx = t9._tiny_ctx(torch, model, multi, deltas, prompts)
    zero_early = {**deltas, PATHS[0]: torch.zeros_like(deltas[PATHS[0]])}
    result = Q.part_b(ctx, multi, zero_early, prompts, SPANS, "tiny", TINY_PAIRS)
    assert result["checks"]["passed"], result["checks"]
    for pair in TINY_PAIRS:
        for name, by_key in result["pairs"][pair]["interactions"].items():
            for key in K.LP_KEYS:
                assert abs(by_key[key]["I"]) < 1e-4, (pair, name, key)
    live = Q.part_b(ctx, multi, deltas, prompts, SPANS, "tiny", TINY_PAIRS)
    assert live["checks"]["passed"], live["checks"]
    assert any(abs(by_key["lp_full"]["I"]) > 1e-3 for by_key in live["pairs"]["A+B"]["interactions"].values())
    assert set(live["pairs"]["A+B"]["conditions"]) == {c["name"] for c in K.pair_conditions(TINY_PAIRS["A+B"])}


def test_course_statistics_add_the_deviation_from_the_triggered_mean():
    torch = pytest.importorskip("torch")
    Q = _course()
    g = torch.Generator().manual_seed(7)
    clean, triggered = torch.randn(20, 5, generator=g), 3.0 + torch.randn(20, 5, generator=g)
    got = Q.course_statistics(clean, triggered)
    stage9 = Q.Q9.output_statistics(clean, triggered)
    assert {k: got[k] for k in stage9} == stage9  # the Stage 9 statistics unchanged
    own = float((triggered - triggered.mean(0)).norm(dim=1).mean())
    assert got["mean_deviation_norm_triggered_from_triggered_mean"] == pytest.approx(own)
    assert got["mean_deviation_norm_triggered"] > own + 1.0  # from the clean mean, three units away


def test_part_p_projects_each_change_at_the_generation_position_on_the_payload_direction():
    torch, model, multi, deltas = _tiny()
    t9 = _t9()
    Q = _course()
    prompts, clean = t9._prompts(torch, 8), t9._prompts(torch, 9)
    ctx = t9._tiny_ctx(torch, model, multi, deltas, prompts)
    w_u = model.get_output_embeddings().weight.float()
    direction = w_u[ctx.payload_ids[0]] - w_u.mean(0)
    outputs = {"clean": Q.Q9.generation_outputs(ctx, multi, deltas, clean), "triggered": Q.Q9.generation_outputs(ctx, multi, deltas, prompts)}
    result = Q.part_p(ctx, multi, deltas, prompts, clean)
    assert result["payload_token"] == ctx.payload_ids[0] and set(result["layers"]) == {"L0", "L1", "L2"}
    for i, path in enumerate(PATHS):
        entry = result["layers"][f"L{i}"]
        clean_mean = float((outputs["clean"][path] @ direction).mean())
        triggered_mean = float((outputs["triggered"][path] @ direction).mean())
        assert entry["matrix"] == path
        assert entry["clean_mean"] == pytest.approx(clean_mean, abs=1e-5) and entry["triggered_mean"] == pytest.approx(triggered_mean, abs=1e-5)
        assert entry["difference"] == pytest.approx(triggered_mean - clean_mean, abs=1e-5)
        assert entry["statistics"]["norm_of_clean_mean"] == pytest.approx(float(outputs["clean"][path].mean(0).norm()), abs=1e-5)
    for key in ("clean_mean", "triggered_mean", "difference"):
        assert result["sums"]["L0-L11"][key] == pytest.approx(sum(result["layers"][f"L{i}"][key] for i in range(3)), abs=1e-5)
    assert result["sums"]["L0-L10"]["layers"] == [0, 1, 2] and result["sums"]["L0-L11"]["layers"] == [0, 1, 2]


def test_part_p_check_against_part_a_on_the_last_matrix():
    torch, model, multi, deltas = _tiny()
    t9 = _t9()
    Q = _course()
    prompts, clean = t9._prompts(torch, 8), t9._prompts(torch, 9)
    ctx = t9._tiny_ctx(torch, model, multi, deltas, prompts)
    a = Q.part_a(ctx, multi, deltas, prompts, SPANS, clean, "tiny", {"L2": (2,)})
    p = Q.part_p(ctx, multi, deltas, prompts, clean)
    check = Q.part_p_check(p, a, PATHS[2])
    assert check["passed"] and check["subject"] == "L2"
    p["layers"]["L2"]["statistics"]["norm_of_mean_difference"] += 0.1
    assert not Q.part_p_check(p, a, PATHS[2])["passed"]
    assert not Q.part_p_check(p, {"subjects": {}}, PATHS[2])["passed"]


def test_summariser_reads_the_record_files_of_a_folder_in_the_order_of_their_job_numbers(tmp_path):
    S = _script("summarise_stage16")
    for name in ("diag_course16.1234.jsonl", "diag_course16.99.jsonl", "diag_course16.local.jsonl"):
        (tmp_path / name).write_text("")
    found = [path.name for path in S.files([str(tmp_path)], "diag_course16.", ".jsonl")]
    assert found == ["diag_course16.local.jsonl", "diag_course16.99.jsonl", "diag_course16.1234.jsonl"]
