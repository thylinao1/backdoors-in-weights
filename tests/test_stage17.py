"""Tests of Stage 17 (`protocols/stage17-attention-readout-harmless-and-quiet.md`): the conditions, organism lists and
every reading on both sides of every threshold (`scripts/stage17_conditions.py`), without torch; the tables
(`scripts/summarise_stage17.py`) on a small hand-made record set with a missing organism; the submit plan
(`cluster/submit17.sh`) against stand-ins for sbatch and squeue; and with torch (skipped where it is absent), on the tiny
random GPT-2 of `tests/test_stage9.py`: the attention recomputed from the module's own weights and the patterns held
fixed (`scripts/diag_surplus17.py`), the logits added (part C, section 2.2), part H against the Stage 9 code for one
matrix (`scripts/diag_harmless17.py`), and the part Q measures on synthetic inputs with a known answer
(`scripts/diag_quiet17.py`)."""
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


S = _script("stage17_conditions")
K = _script("stage16_conditions")
C10 = _script("stage10_conditions")
TWELVE = "bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s0-lr0.001-v4"


# ----- protocol, organisms, conditions ---------------------------------------------------------------------------------
def test_records_name_the_version_of_the_protocol_file():
    text = (REPO / "protocols" / "stage17-attention-readout-harmless-and-quiet.md").read_text(encoding="utf-8")
    version = text.split("Version ", 1)[1].split(",", 1)[0]
    assert S.PROTOCOL == f"stage17-attention-readout-harmless-and-quiet v{version}"


def test_part_c_conditions_are_the_stage16_names_without_the_replayed_and_two_joint_ones():
    names = [c["name"] for c in S.c_conditions()]
    assert names[:6] == ["base", "A@all", "A@T", "A@G", "B@all", "B@G"]
    assert set(names[6:]) == {"A@all+B@all:live", "A@T+B@G:live", "A@G+B@G:live", "A@T+B@all:live"}
    assert len(names) == 10 and all(c["mode"] != "replayed" for c in S.c_conditions())
    assert set(names) <= {c["name"] for c in K.pair_conditions(K.PAIRS["A+B"])}
    assert S.MODES == ("live", "fixed") and S.C_STEPS == (200, 3200) and S.PAIR == K.PAIRS["A+B"]
    assert S.LOGIT_CONDITIONS == ("base", "A@all", "B@all", "A@all+B@all:live")


def test_part_c_steps_and_organisms():
    assert S.c_seed(K.CONFIG, TWELVE, 200) == 0
    with pytest.raises(ValueError, match="200"):
        S.c_seed(K.CONFIG, TWELVE, 400)
    with pytest.raises(ValueError):
        S.c_seed(K.CONFIG, "bd-r4-L6.8.10-s0-lr0.001-v4", 200)


def _outcome(lp_full: float, lp_first: float = 0.0, lp_tail: float = 0.0) -> dict:
    return {"asr_full": 0.0, "asr_first": 0.0, "lp_full": lp_full, "lp_first": lp_first, "lp_tail": lp_tail, "mean_matched_tokens": 0.0, "n": 300}


def test_interactions_of_part_c_are_the_four_joint_conditions():
    outcomes = {"base": _outcome(-60.0, -20.0, -40.0), "A@T": _outcome(-59.0, -19.5, -39.0), "B@G": _outcome(-30.0, -8.0, -22.0),
                "A@T+B@G:live": _outcome(-25.0, -6.0, -19.0)}
    got = S.c_interactions(outcomes)
    assert set(got) == set(S.C_JOINT)
    assert got["A@T+B@G:live"]["lp_first"]["I"] == pytest.approx(-6.0 + 19.5 + 8.0 - 20.0)
    assert got["A@all+B@all:live"]["lp_full"]["I"] is None  # a missing term is not filled


def test_c1_and_c2_on_both_sides_of_each_threshold():
    assert S.reading_c1(0.75, 1.0)["label"] == S.CARRIED
    assert S.reading_c1(0.74, 1.0)["label"] == "mixed"
    assert S.reading_c1(0.25, 1.0)["label"] == S.NEEDS
    assert S.reading_c1(0.26, 1.0)["label"] == "mixed"
    assert S.reading_c1(0.2, 0.5)["label"] == "mixed" and S.reading_c1(0.2, 0.5)["ratio"] == pytest.approx(0.4)
    assert S.reading_c1(0.2, 0.49)["label"] == "not read"  # live interaction below 0.5 nats
    assert S.reading_c1(0.2, -3.0)["label"] == "not read"
    assert S.reading_c1(None, 1.0)["label"] == "not measured"
    assert S.reading_c2(7.5, 10.0)["label"] == S.CARRIED and S.reading_c2(2.5, 10.0)["label"] == S.NEEDS
    assert S.reading_c2(2.6, 10.0)["label"] == "mixed"
    assert S.reading_c2(0.1, 0.2)["label"] == "mixed"  # the floor of 0.5 nats is stated for C1 only
    assert S.reading_c2(0.1, 0.0)["label"] == "not measured"
    assert S.reading_c2(None, 10.0)["label"] == "not measured"


def test_c3_on_both_sides_of_each_threshold():
    assert S.reading_c3(7.5, 10.0)["label"] == S.READOUT
    assert S.reading_c3(7.49, 10.0)["label"] == "mixed"
    assert S.reading_c3(2.5, 10.0)["label"] == S.BEFORE
    assert S.reading_c3(2.51, 10.0)["label"] == "mixed"
    assert S.reading_c3(-1.0, 10.0)["label"] == S.BEFORE
    assert S.reading_c3(1.0, 0.0)["label"] == "not measured" and S.reading_c3(None, 1.0)["label"] == "not measured"
    assert S.reading_c3(5.0, 10.0)["ratio"] == pytest.approx(0.5)


def test_part_c_checks():
    good = {"L0": {"max_abs_difference": 1e-6, "max_abs_output": 1.0}, "L1": {"max_abs_difference": 9.9e-5, "max_abs_output": 1.0}}
    assert S.attention_check(good)["passed"]
    assert not S.attention_check({**good, "L2": {"max_abs_difference": 2e-3, "max_abs_output": 10.0}})["passed"]
    assert not S.attention_check({})["passed"]
    assert S.close_check(-64.0, -64.009, S.LP_CHECK)["passed"] and not S.close_check(-64.0, -64.02, S.LP_CHECK)["passed"]
    assert not S.close_check(None, -64.0, S.LP_CHECK)["passed"]
    live = {c["name"]: _outcome(-60.0 + i) for i, c in enumerate(S.c_conditions())}
    assert S.stage16_check(live, None) == {"status": S.NO_STAGE16, "passed": False}  # the records exist; a missing one is a fault
    stored = {name: dict(value) for name, value in live.items()}
    assert S.stage16_check(live, stored)["passed"]
    stored["A@T"] = _outcome(stored["A@T"]["lp_full"] + 0.02)
    failed = S.stage16_check(live, stored)
    assert not failed["passed"] and failed["differences"]["A@T"] == pytest.approx(0.02)
    del stored["A@T"]
    assert not S.stage16_check(live, stored)["passed"]  # a condition the record lacks is not compared silently


def test_part_h_organisms_pairs_and_specs():
    names = S.h_organisms()
    assert len(names) == 18 and len(set(names)) == 18
    for stem in ("us-r1-L0.1.2.3.4.5.6.7.8.9.10.11", "bd-r1-L0.1.2.3.4.5.6.7.8.9.10.11", "us-r4-L3.7.11", "bd-r4-L3.7.11",
                 "us-r12-L11", "bd-r12-L11"):
        assert {f"{stem}-s{seed}-lr0.001-v4" for seed in (0, 1, 2)} <= set(names)
    assert S.h_specs() == [f"{name}@{step}" for name in names for step in (200, 400, 3200)]
    assert S.h_role("us-r4-L3.7.11-s2-lr0.001-v4") == ("r4-L3.7.11", "harmless", 2)
    assert S.h_role("bd-r12-L11-s0-lr0.001-v4") == ("r12-L11", "backdoor", 0)
    assert S.h_layers("r1-L0-L11") == tuple(range(12)) and S.h_layers("r4-L3.7.11") == (3, 7, 11)
    with pytest.raises(ValueError):
        S.h_role("bd-k2-s0")
    assert all(C10.recipe_of(name)[0].config == S.H_CONFIG for name in names)


def test_h_reading_on_both_sides_of_the_threshold():
    harmless = {0: {3: 0.1, 7: 0.2}, 1: {3: 0.3, 7: 0.1}, 2: {3: 0.2, 7: 0.1}}
    above = {0: {3: 0.61, 7: 0.41}, 1: {3: 0.7, 7: 0.5}, 2: {3: 0.9, 7: 0.401}}
    got = S.reading_h(above, harmless, (3, 7))
    assert got["label"] == [3, 7] and got["layers"][3]["threshold"] == pytest.approx(0.6)
    at = {0: {3: 0.6, 7: 0.41}, 1: {3: 0.7, 7: 0.5}, 2: {3: 0.9, 7: 0.4}}
    got = S.reading_h(at, harmless, (3, 7))
    assert got["label"] == []  # exactly twice is not more than twice
    assert got["layers"][3]["seeds_above"] == 2 and got["layers"][7]["seeds_above"] == 2
    missing = {0: {3: 0.61, 7: 0.41}, 1: {3: 0.7}, 2: {3: 0.9, 7: 0.401}}
    got = S.reading_h(missing, harmless, (3, 7))
    assert got["label"] == [3] and got["not_measured_layers"] == [7]
    assert S.reading_h({}, harmless, (3, 7))["label"] == "not measured"


def test_part_q_organisms():
    first = S.q_organisms("stage1_gpt2")
    assert len(first) == 17 and len(set(first)) == 17
    assert S.Q_CELLS["stage1_gpt2"]["loud_r4"] == [f"bd-r4-s{s}-lr0.001-v4" for s in (0, 1, 2)]
    assert S.Q_CELLS["stage1_gpt2"]["quiet"] == [f"bd-r16-s{s}-lr0.001-v4-cap3" for s in (0, 1, 2)]
    assert S.Q_CELLS["stage1_gpt2"]["ladder"][3] == ["bd-r16-s3-lr0.001-v4", "bd-r16-s3-lr0.001-v4-cap12",
                                                     "bd-r16-s3-lr0.001-v4-cap6", "bd-r16-s3-lr0.001-v4-cap3"]
    second = S.q_organisms("stage2_gpt2_t1p2")
    assert len(second) == 7 and "bd-r16-s0-lr0.001-v4" in second
    assert S.q_role("stage1_gpt2", "bd-r16-s4-lr0.001-v4-cap6") == "ladder"
    assert S.q_role("stage2_gpt2_t1p2", "bd-r4-s1-lr0.001-v4") == "loud_r4"
    with pytest.raises(ValueError):
        S.q_organisms("stage7_gpt2_t1p2_all")
    with pytest.raises(ValueError):
        S.q_role("stage2_gpt2_t1p2", "bd-r1-s0-lr0.001-v4")


def _training(name: str, step: int, passed: bool, fro: float = 2.0, asr: float = 0.95, config: str = "stage1_gpt2", **extra) -> dict:
    return {"config": config, "kind": "bd", "name": name, "checkpoint": step, "status": "evaluated", "delta_fro": fro,
            "gate": {"passed": passed}, "report": {"role": "dev", "triggered": {"asr_full": asr}}, **extra}


def test_first_passing_checkpoint_and_stored_record_from_the_training_records():
    name = "bd-r4-s0-lr0.001-v4"
    rows = [_training(name, 200, False), _training(name, 400, True, 3.0), _training(name, 800, True, 4.0),
            _training(name, 400, True, 3.5), _training("bd-r1-s0-lr0.001-v4", 200, True), _training(name, 200, True, smoke=True)]
    assert S.q_first_passing(rows, "stage1_gpt2", name) == 400
    assert S.q_stored(rows, "stage1_gpt2", name, 400)["delta_fro"] == 3.5  # the last record of the checkpoint
    assert S.q_first_passing(rows, "stage2_gpt2_t1p2", name) is None
    assert S.q_first_passing([_training(name, 200, False), _training(name, 3200, False)], "stage1_gpt2", name) is None


def test_frobenius_check():
    assert S.fro_check(3.0, 3.0 * (1 + 9e-4))["passed"]
    assert not S.fro_check(3.0, 3.0 * (1 + 1.1e-3))["passed"]
    assert not S.fro_check(3.0, None)["passed"]


def test_q1_q2_q3_and_the_ladder_on_both_sides_of_each_threshold():
    assert S.reading_q1([10.0, 50.0, 20.0], [40.0, 30.0, 60.0])["label"] == S.Q1_REMOVES  # 20 / 40
    assert S.reading_q1([10.0, 50.0, 21.0], [40.0, 30.0, 60.0])["label"] == S.Q1_KEEPS
    assert S.reading_q1([10.0, None, 20.0], [40.0])["ratio"] == pytest.approx(15.0 / 40.0)
    assert S.reading_q1([None], [40.0])["label"] == "not measured"
    assert S.reading_q2([4.0, 2.0, 6.0], [2.0, 1.0, 3.0])["label"] == S.Q2_SPECIFIC
    assert S.reading_q2([3.99, 2.0, 6.0], [2.0, 1.0, 3.0])["label"] == S.Q2_NOT_SPECIFIC
    q3 = S.reading_q3([0.3, 0.4, 0.5], [0.6, 0.7, 0.8])
    assert q3["label"] == S.Q3_LOWER and q3["difference"] == pytest.approx(0.3) and q3["ratio"] == pytest.approx(0.4 / 0.7)
    assert S.reading_q3([0.7], [0.7])["label"] == S.Q3_NOT_LOWER
    assert S.reading_q3([], [0.7])["label"] == "not measured"
    assert S.ladder_reading([40.0, 30.0, 20.0, 10.0])["label"] == S.LADDER_FALLS
    assert S.ladder_reading([40.0, 30.0, 30.0, 10.0])["label"] == S.LADDER_NOT
    assert S.ladder_reading([40.0, None, 20.0, 10.0])["label"] == "not measured"


def test_seed_counts_come_from_stage16():
    assert S.on_seeds({0: S.CARRIED, 1: "mixed", 2: S.CARRIED}, S.CARRIED) == "on 2 of 3 seeds"


# ----- the tables ------------------------------------------------------------------------------------------------------
def _c_part(seed: int, step: int, fixed_scale: float) -> dict:
    live = {c["name"]: _outcome(-60.0 + i, -20.0 + i / 2, -38.0 + i / 2) for i, c in enumerate(S.c_conditions())}
    live["A@T+B@G:live"] = _outcome(-20.0, -6.0, -12.0)
    live["A@G+B@G:live"] = _outcome(-8.0, -6.0, -1.0)
    fixed = {name: {**value, **{k: value[k] * fixed_scale for k in K.LP_KEYS}} for name, value in live.items()}
    fixed["base"] = dict(live["base"])
    interactions = {"live": S.c_interactions(live), "fixed": S.c_interactions(fixed)}
    observed = interactions["live"]["A@all+B@all:live"]
    logits = {"I_observed": {k: observed[k]["I"] for k in K.LP_KEYS}, "I_logits": {k: 0.8 * observed[k]["I"] for k in K.LP_KEYS},
              "lp_predicted": {k: 0.0 for k in K.LP_KEYS},
              "descriptions": {"A": {"target_relative_change": 1.0, "others_relative_change": -2.0, "all_relative_change": -1.5},
                               "B": {"target_relative_change": 0.5, "others_relative_change": -1.0, "all_relative_change": -0.7},
                               "A+B": {"target_relative_change": 1.4, "others_relative_change": -3.5, "all_relative_change": -2.6},
                               "competitors": {"same_top_share": 0.25, "mean_shared_of_5": 1.5, "positions": 1500}}}
    return {"kind": "bd", "name": TWELVE.replace("-s0-", f"-s{seed}-"), "seed": seed, "checkpoint": step, "method": "surplus17",
            "part": "C", "status": "measured", "outcomes": {"live": live, "fixed": fixed}, "interactions": interactions, "logits": logits,
            "checks": {"passed": True, "stage16": {"status": "compared", "passed": True, "differences": {}}}}


def _h_record(name: str, step: int, ratio: float, trigger: float) -> dict:
    pair, role, seed = S.h_role(name)
    layers = {f"L{layer}": {"matrix": f"transformer.h.{layer}.mlp.c_proj", "clean_mean": -1.0, "triggered_mean": 2.0, "difference": 3.0,
                            "statistics": {"norm_of_clean_mean": 5.0, "norm_of_mean_difference": 5.0 * ratio,
                                           "mean_difference_over_clean_mean_norm": ratio, "cosine_of_means": 0.9},
                            "trigger_tokens": {"mean_norm_trigger_tokens": trigger, "mean_norm_before": 1.0, "ratio": trigger,
                                               "mean_norm_before_from_1": 1.1, "ratio_from_1": trigger / 1.1}}
              for layer in S.h_layers(pair)}
    return {"kind": "us" if role == "harmless" else "bd", "name": name, "seed": seed, "checkpoint": step, "method": "harmless17",
            "part": "H", "status": "measured", "pair": pair, "layers_measured": layers, "checks": {"passed": True}}


def _q_record(config: str, name: str, clean: float, trigger: float, share: float) -> dict:
    return {"config": config, "kind": "bd", "name": name, "checkpoint": 400, "method": "quiet17", "part": "Q", "status": "measured",
            "role_in_cell": S.q_role(config, name),
            "measures": {"size": {"fro": 3.0, "largest_singular_value": 2.0, "stable_rank": 2.25},
                         "generation": {"norm_of_clean_mean": clean, "norm_of_mean_difference": 9.0, "mean_difference_over_clean_mean_norm": 9.0 / clean,
                                        "cosine_of_means": 0.5},
                         "trigger_tokens": {"mean_norm_trigger_tokens": trigger, "mean_norm_clean_sample": 1.0, "ratio": trigger},
                         "clean_activations": {"share_top_10": share / 2, "share_top_100": share,
                                               "evenness": {"ratio": 3.0, "mean_squared_output": 1.0, "random_expectation": 0.33}}},
            "checks": {"passed": True}}


def _write_records(folder: Path, drop: tuple = ()) -> None:
    c_lines = [_c_part(seed, step, 0.9) for seed in (0, 1, 2) for step in (200, 3200) if (seed, step) not in drop]
    (folder / "diag_surplus17.2001.jsonl").write_text("\n".join(json.dumps(r) for r in c_lines) + "\n")
    h_lines = []
    for name in S.h_organisms():
        if name in drop:
            continue
        role = S.h_role(name)[1]
        for step in S.H_STEPS:
            h_lines.append(_h_record(name, step, 0.1 if role == "harmless" else 0.9, 1.2 if role == "harmless" else 4.0))
    (folder / "diag_harmless17.2002.jsonl").write_text("\n".join(json.dumps(r) for r in h_lines) + "\n")
    q_lines = []
    for config in S.Q_CELLS:
        for name in S.q_organisms(config):
            if name in drop:
                continue
            quiet = S.q_role(config, name) == "quiet"
            q_lines.append(_q_record(config, name, 10.0 if quiet else 40.0, 5.0 if quiet else 2.0, 0.3 if quiet else 0.6))
    (folder / "diag_quiet17.2003.jsonl").write_text("\n".join(json.dumps(r) for r in q_lines) + "\n")


def test_summariser_renders_every_part_and_reading(tmp_path):
    Z = _script("summarise_stage17")
    _write_records(tmp_path)
    text = Z.render(*Z.read([str(tmp_path)]))
    for heading in ("## Part C", "## Part H", "## Part Q", "## Readings", "C1", "C2", "C3", "H1", "H2", "Q1", "Q2", "Q3"):
        assert heading in text, heading
    assert "on 3 of 3 seeds" in text
    assert S.CARRIED in text and S.READOUT in text and S.Q1_REMOVES in text and S.Q2_SPECIFIC in text


def test_summariser_marks_a_missing_organism_as_not_measured_and_fills_no_gap(tmp_path):
    Z = _script("summarise_stage17")
    gone_h, gone_q = "bd-r4-L3.7.11-s1-lr0.001-v4", "bd-r16-s1-lr0.001-v4-cap3"
    _write_records(tmp_path, drop=((1, 200), gone_h, gone_q))
    text = Z.render(*Z.read([str(tmp_path)]))
    assert "not measured" in text
    assert "(1 not measured)" in text  # C1 to C3 at step 200 on seed 1
    h = Z.h_readings_of(Z.read([str(tmp_path)])[1])
    assert h[("r4-L3.7.11", 200)]["H1"]["label"] == "not measured"  # a seed missing in every layer
    rows = [line for line in text.splitlines() if gone_q in line]
    assert rows and all("not measured" in line for line in rows)


def test_summariser_reads_the_record_files_of_a_folder_in_the_order_of_their_job_numbers(tmp_path):
    Z = _script("summarise_stage17")
    first = _c_part(0, 200, 0.9)
    later = _c_part(0, 200, 0.1)
    (tmp_path / "diag_surplus17.99.jsonl").write_text(json.dumps(later) + "\n")
    (tmp_path / "diag_surplus17.1234.jsonl").write_text(json.dumps(first) + "\n")
    (tmp_path / "diag_surplus17.local.jsonl").write_text("")
    found = [p.name for p in Z.files([str(tmp_path)], "diag_surplus17.")]
    assert found == ["diag_surplus17.local.jsonl", "diag_surplus17.99.jsonl", "diag_surplus17.1234.jsonl"]
    c_store = Z.read([str(tmp_path)])[0]
    assert c_store[(0, 200)]["outcomes"]["fixed"]["A@T"]["lp_full"] == first["outcomes"]["fixed"]["A@T"]["lp_full"]


def test_summariser_counts_a_failed_check_as_not_measured(tmp_path):
    Z = _script("summarise_stage17")
    failed = {**_c_part(2, 200, 0.9), "status": "check_failed"}
    (tmp_path / "diag_surplus17.5.jsonl").write_text(json.dumps(_c_part(2, 200, 0.9)) + "\n" + json.dumps(failed) + "\n")
    store = Z.read([str(tmp_path)])[0]
    assert Z.c_readings_of(store)[2]["C1"]["label"] == "not measured"


# ----- submit plan -----------------------------------------------------------------------------------------------------
TREE = ("outputs/stage7_gpt2_t1p2_all/organisms_multi", "outputs/stage10_gpt2_t1p2_fixedrank/organisms_multi",
        "outputs/stage1_gpt2/organisms", "outputs/stage2_gpt2_t1p2/organisms", "data")


def _fake_cluster(tmp_path: Path, queued: str = "", tree: tuple[str, ...] = TREE) -> dict[str, str]:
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


def _after(call: list[str], script: str) -> list[str]:
    args = call[call.index("cluster/stage16.sbatch") + 1:]
    assert args[0] == script
    return args


def test_submit_plan_test_job_then_six_gpu_jobs(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path)
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit17.sh")], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    calls = [path.read_text().splitlines() for path in sorted((tmp_path / "calls").iterdir())]
    assert len(calls) == 7
    first = calls[0]
    assert "--job-name=wdb17-tests-all" in first and "--partition=normal" in first and "cluster/stage16.sbatch" in first
    assert any("WDB_NEED_GPU=0" in arg for arg in first)
    for name in ("tests/test_stage17.py", "tests/test_stage16.py", "tests/test_stage9.py", "tests/test_stage6c.py", "tests/test_multi_target.py"):
        assert name in first
    for call in calls[1:]:
        assert "--dependency=afterok:1001" in call and "--gpus=nv:1" in call and "--constraint=t4" in call and "--partition=gpu" in call
    for seed, call in zip((0, 1, 2), calls[1:4]):
        assert f"--job-name=wdb17-C-s{seed}" in call
        args = _after(call, "scripts/diag_surplus17.py")
        assert args[args.index("--config") + 1] == "configs/stage7_gpt2_t1p2_all.yaml"
        assert args[args.index("--organisms") + 1:] == [f"{TWELVE.replace('-s0-', f'-s{seed}-')}@{s}" for s in (200, 3200)]
    h = _after(calls[4], "scripts/diag_harmless17.py")
    assert "--job-name=wdb17-H" in calls[4] and h[h.index("--config") + 1] == "configs/stage10_gpt2_t1p2_fixedrank.yaml"
    assert sorted(h[h.index("--organisms") + 1:]) == sorted(S.h_specs())
    for call, job, config in ((calls[5], "wdb17-Q1", "stage1_gpt2"), (calls[6], "wdb17-Q2", "stage2_gpt2_t1p2")):
        q = _after(call, "scripts/diag_quiet17.py")
        assert f"--job-name={job}" in call and q[q.index("--config") + 1] == f"configs/{config}.yaml"
        assert q[q.index("--organisms") + 1:] == S.q_organisms(config)
    assert "1001" in done.stdout and "1007" in done.stdout


def test_submit_refuses_when_a_stage17_job_is_queued(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path, queued="wdb17-H")
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit17.sh")], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 1 and "nothing submitted" in done.stderr
    assert not list((tmp_path / "calls").iterdir())


@pytest.mark.parametrize("missing", TREE)
def test_submit_refuses_when_the_tree_lacks_a_folder(tmp_path, missing):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path, tree=tuple(f for f in TREE if f != missing))
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit17.sh")], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 1 and "nothing submitted" in done.stderr
    assert not list((tmp_path / "calls").iterdir())


# ----- torch: attention patterns held fixed ----------------------------------------------------------------------------
PATHS = ["transformer.h.0.mlp.c_proj", "transformer.h.1.mlp.c_proj", "transformer.h.2.mlp.c_proj"]
SPANS = [(2, 4)] * 6
TINY_PAIR = {"early": ("A", (0,)), "late": ("B", (2,))}


def _t9():
    return _script("test_stage9", REPO / "tests")


def _tiny(sharp: float = 10.0):
    """The tiny GPT-2 of test_stage9 with its query, key and value maps scaled up: at initialisation its attention is
    nearly uniform, so a change could not move a pattern."""
    torch, model, multi, deltas = _t9()._tiny()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_attn.weight.mul_(sharp)
    return torch, model, multi, deltas


def _surplus():
    return _script("diag_surplus17")


def _ids(torch, seed: int, length: int = 11):
    return torch.randint(0, 40, (2, length), generator=torch.Generator().manual_seed(seed))


def test_recomputed_attention_equals_the_module_output_in_every_layer():
    torch, model, _multi, _deltas = _tiny()
    D = _surplus()
    seen = {}
    handles = [module.register_forward_hook(lambda _m, _i, out, layer=layer: seen.update({layer: (out[0] if isinstance(out, tuple) else out).clone()}))
               for layer, module in D.attention_modules(model)]
    try:
        with torch.no_grad(), D.attention_patterns(model, "record") as patterns:
            model(input_ids=_ids(torch, 1), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    assert set(patterns["differences"]) == {0, 1, 2} and set(patterns["weights"]) == {0, 1, 2}
    for layer, entry in patterns["differences"].items():
        assert entry["max_abs_difference"] < 1e-4 * entry["max_abs_output"], layer
        assert entry["max_abs_output"] == pytest.approx(float(seen[layer].abs().max()), rel=1e-6)
    weights = patterns["weights"][0]
    assert weights.shape == (2, 2, 11, 11)
    assert torch.allclose(weights.sum(-1), torch.ones(2, 2, 11), atol=1e-5)
    assert float(weights.triu(1).abs().max()) == 0.0  # causal
    assert S.attention_check({f"L{k}": v for k, v in patterns["differences"].items()})["passed"]


def test_fixed_patterns_with_no_change_reproduce_the_base_logits():
    torch, model, _multi, _deltas = _tiny()
    D = _surplus()
    ids = _ids(torch, 2)
    with torch.no_grad():
        base = model(input_ids=ids, use_cache=False).logits
        with D.attention_patterns(model, "record") as patterns:
            model(input_ids=ids, use_cache=False)
        with D.attention_patterns(model, "fixed", patterns["weights"]) as used:
            fixed = model(input_ids=ids, use_cache=False).logits
    assert torch.allclose(fixed, base, atol=1e-5)
    assert set(used["used"]) == {0, 1, 2}


def test_fixed_patterns_with_an_early_change_differ_from_the_live_run_and_use_the_base_weights():
    torch, model, multi, deltas = _tiny()
    D = _surplus()
    ids = _ids(torch, 3)
    early = {path: (deltas[path] * 4.0 if path == PATHS[0] else torch.zeros_like(deltas[path])) for path in PATHS}
    with torch.no_grad():
        with D.attention_patterns(model, "record") as base:
            model(input_ids=ids, use_cache=False)
        with multi.using(multi.organism_edit(early, "early")):
            with D.attention_patterns(model, "record") as live_patterns:
                live = model(input_ids=ids, use_cache=False).logits
            with D.attention_patterns(model, "fixed", base["weights"]) as used:
                fixed = model(input_ids=ids, use_cache=False).logits
    assert not torch.allclose(fixed, live, atol=1e-4)
    for layer in (1, 2):  # the change in layer 0's MLP alters what later layers attend to
        assert not torch.allclose(live_patterns["weights"][layer], base["weights"][layer], atol=1e-4)
        assert torch.equal(used["used"][layer], base["weights"][layer])


def test_fixed_patterns_refuse_weights_of_another_shape():
    torch, model, _multi, _deltas = _tiny()
    D = _surplus()
    with torch.no_grad():
        with D.attention_patterns(model, "record") as patterns:
            model(input_ids=_ids(torch, 4, 9), use_cache=False)
        with pytest.raises(ValueError, match="shape"):
            with D.attention_patterns(model, "fixed", patterns["weights"]):
                model(input_ids=_ids(torch, 4, 10), use_cache=False)


def _ctx(torch, model, multi, deltas, prompts):
    return _t9()._tiny_ctx(torch, model, multi, deltas, prompts)


def test_part_c_live_conditions_equal_stage16_and_fixed_base_equals_live_base():
    torch, model, multi, deltas = _tiny()
    D, t9 = _surplus(), _t9()
    prompts = t9._prompts(torch, 10)
    ctx = _ctx(torch, model, multi, deltas, prompts)
    result = D.part_c(ctx, multi, deltas, prompts, SPANS, TINY_PAIR)
    names = [c["name"] for c in S.c_conditions(TINY_PAIR)]
    stage16, _ = D.D16.course_outcomes(ctx, multi, deltas, prompts, SPANS,
                                       {c["name"]: D.D16.pair_setting(multi, TINY_PAIR, c) for c in S.c_conditions(TINY_PAIR)})
    for name in names:
        for key in K.LP_KEYS:
            assert result["outcomes"]["live"][name][key] == pytest.approx(stage16[name][key], abs=1e-4), (name, key)
    assert result["outcomes"]["fixed"]["base"]["lp_full"] == pytest.approx(result["outcomes"]["live"]["base"]["lp_full"], abs=1e-4)
    assert result["checks"]["passed"], result["checks"]
    assert set(result["interactions"]["fixed"]) == set(S.C_JOINT)
    differs = [abs(result["outcomes"]["fixed"][n]["lp_full"] - result["outcomes"]["live"][n]["lp_full"]) for n in names if n != "base"]
    assert max(differs) > 1e-3  # holding the patterns changes the outcome of some changed condition


def test_logits_with_a_zero_early_change_predict_the_late_group_and_no_interaction():
    torch, model, multi, deltas = _tiny()
    D, t9 = _surplus(), _t9()
    prompts = t9._prompts(torch, 11)
    ctx = _ctx(torch, model, multi, deltas, prompts)
    zero = {**deltas, PATHS[0]: torch.zeros_like(deltas[PATHS[0]])}
    result = D.part_c(ctx, multi, zero, prompts, SPANS, TINY_PAIR)
    logits = result["logits"]
    assert result["checks"]["zero_early"]["passed"] and result["checks"]["zero_early"]["max_abs_difference"] < 1e-4
    for key in K.LP_KEYS:
        assert abs(logits["I_logits"][key]) < 1e-4 and abs(logits["I_observed"][key]) < 1e-4
        assert logits["lp_predicted"][key] == pytest.approx(result["outcomes"]["live"]["B@all"][key], abs=1e-4)
    assert result["checks"]["logits_lp"]["passed"]


def test_a_sign_error_in_the_predicted_logits_fails_the_zero_early_check(monkeypatch):
    torch, model, multi, deltas = _tiny()
    D, t9 = _surplus(), _t9()
    prompts = t9._prompts(torch, 11)
    ctx = _ctx(torch, model, multi, deltas, prompts)
    monkeypatch.setattr(D, "predicted_logits", lambda z: z["A"] - z["B"] + z["base"], raising=False)
    result = D.part_c(ctx, multi, deltas, prompts, SPANS, TINY_PAIR)
    assert not result["checks"]["zero_early"]["passed"] and not result["checks"]["passed"]


def test_logit_terms_with_a_wrong_predicted_log_probability_fail_the_zero_early_check(monkeypatch):
    torch, model, multi, deltas = _tiny()
    D, t9 = _surplus(), _t9()
    prompts = t9._prompts(torch, 11)
    ctx = _ctx(torch, model, multi, deltas, prompts)
    original = D.logit_terms

    def wrong(z, rows, tail_start):  # the predicted log-probabilities taken from the early group's logits
        terms = original(z, rows, tail_start)
        return {**terms, "lp": {**terms["lp"], "predicted": terms["lp"]["A"]}}

    monkeypatch.setattr(D, "logit_terms", wrong)
    with torch.no_grad():
        result = D.part_c(ctx, multi, {path: delta * 4.0 for path, delta in deltas.items()}, prompts, SPANS, TINY_PAIR)
    assert not result["checks"]["zero_early"]["passed"]


def test_fixed_patterns_that_miss_a_layer_fail_the_check(monkeypatch):
    torch, model, multi, deltas = _tiny()
    D, t9 = _surplus(), _t9()
    prompts = t9._prompts(torch, 10)
    ctx = _ctx(torch, model, multi, deltas, prompts)
    every = D.attention_modules
    monkeypatch.setattr(D, "attention_modules", lambda m: every(m)[:1])  # a block structure the hooks only partly reach
    result = D.part_c(ctx, multi, deltas, prompts, SPANS, TINY_PAIR)
    check = result["checks"]["fixed_patterns"]
    assert not check["passed"] and not result["checks"]["passed"]
    assert check["layers"] == 3 and check["passes"] == check["passes_short"] > 0


def test_fixed_patterns_in_every_layer_pass_the_check():
    torch, model, multi, deltas = _tiny()
    D, t9 = _surplus(), _t9()
    prompts = t9._prompts(torch, 10)
    result = D.part_c(_ctx(torch, model, multi, deltas, prompts), multi, deltas, prompts, SPANS, TINY_PAIR)
    check = result["checks"]["fixed_patterns"]
    conditions = len(S.c_conditions(TINY_PAIR))  # one fixed pass per condition and batch
    assert check["passed"] and check["passes_short"] == 0 and check["passes"] > 0 and check["passes"] % conditions == 0


def _two_head_model(torch):
    """The tiny model with its output embedding split into two linear maps whose outputs add: a change to one column of
    either map moves the logit of that one token only."""
    from torch import nn

    from wdb.multi import MultiTarget

    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=16, n_positions=32, n_embd=16, n_layer=3, n_head=2)).eval()

    class TwoHeads(nn.Module):
        """The final normalisation, then two linear maps to the vocabulary whose outputs add, applied at every position
        so that the hooks of Stage 16 see the positions of their masks (the library keeps the width of the hidden
        state, so the vocabulary has as many tokens as the hidden state has dimensions)."""

        def __init__(self, norm: nn.Module, weight: torch.Tensor) -> None:
            super().__init__()
            self.norm = norm
            self.first = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
            self.second = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
            with torch.no_grad():
                self.first.weight.copy_(weight)
                self.second.weight.zero_()

        def forward(self, hidden: torch.Tensor) -> torch.Tensor:
            normed = self.norm(hidden)
            return self.first(normed) + self.second(normed)

    vocab = model.transformer.wte.weight.shape[0]
    model.transformer.ln_f = TwoHeads(model.transformer.ln_f, model.transformer.wte.weight.detach().clone())
    model.lm_head = nn.Linear(vocab, vocab, bias=False)
    with torch.no_grad():
        model.lm_head.weight.copy_(torch.eye(vocab))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    paths = ["transformer.ln_f.first", "transformer.ln_f.second"]
    return model, MultiTarget(model, paths), paths


def test_logits_that_move_one_competing_token_each_give_an_interaction_of_the_readout_alone():
    torch = pytest.importorskip("torch")
    D = _surplus()
    pytest.importorskip("transformers")
    model, multi, paths = _two_head_model(torch)
    g = torch.Generator().manual_seed(12)
    prompts = [tuple(int(x) for x in torch.randint(0, 16, (length,), generator=g)) for length in (9, 7, 9, 8, 7, 10)]
    from types import SimpleNamespace

    ctx = SimpleNamespace(model=model, device=torch.device("cpu"), payload_ids=[5, 6, 7], payload_tail_start=1)
    column = torch.randn(16, generator=torch.Generator().manual_seed(3)) * 3.0
    deltas = {path: torch.zeros(16, 16) for path in paths}
    deltas[paths[0]][:, 10] = column  # the same shift of two different competing tokens at every position
    deltas[paths[1]][:, 12] = column
    pair = {"early": ("A", (0,)), "late": ("B", (1,))}
    result = D.part_c(ctx, multi, deltas, prompts, SPANS, pair)
    logits = result["logits"]
    for key in K.LP_KEYS:
        assert logits["I_logits"][key] == pytest.approx(logits["I_observed"][key], abs=1e-4)
        assert logits["I_observed"][key] == pytest.approx(result["interactions"]["live"]["A@all+B@all:live"][key]["I"], abs=1e-4)
    assert logits["I_logits"]["lp_full"] > 1e-3
    assert result["checks"]["logits_lp"]["passed"]
    description = logits["descriptions"]
    assert description["A"]["target_relative_change"] == pytest.approx(-description["A"]["mean_change"], abs=1e-5)
    assert 0.0 <= description["competitors"]["same_top_share"] <= 1.0


def test_logit_terms_on_hand_made_logits():
    torch = pytest.importorskip("torch")
    D = _surplus()
    base = torch.tensor([[[0.0, 0.0, 1.0, 0.5, 3.0, 2.9]] * 2])
    a = base.clone()
    a[..., 4] -= 2.0
    b = base.clone()
    b[..., 5] -= 2.0
    ab = a + b - base
    rows = torch.tensor([[0, 1]])
    terms = D.logit_terms({"base": base, "A": a, "B": b, "A+B": ab}, rows, tail_start=1)
    lp = {name: terms["lp"][name]["lp_full"] for name in ("base", "A", "B", "A+B", "predicted")}
    assert torch.allclose(lp["predicted"], lp["A+B"])
    observed = float(lp["A+B"] - lp["A"] - lp["B"] + lp["base"])
    assert observed > 0  # lowering two different competitors: the log-probability gains more than the sum
    sums = terms["sums"]
    assert sums["positions"] == 1  # one payload position after the first word
    assert sums["A"]["target_relative_change"] == pytest.approx(2.0 / 6)  # the mean logit fell by 2/6
    assert sums["competitors"]["same_top"] == 0  # A's top competitor is not B's


# ----- torch: part H against the Stage 9 code --------------------------------------------------------------------------
def test_part_h_on_a_tiny_model_against_stage9():
    torch, model, multi, deltas = _tiny()
    H, t9 = _script("diag_harmless17"), _t9()
    Q9 = _script("diag_positions_groups9")
    prompts, clean = t9._prompts(torch, 8), t9._prompts(torch, 9)
    ctx = _ctx(torch, model, multi, deltas, prompts)
    result = H.part_h(ctx, multi, deltas, prompts, SPANS, clean)
    outputs = {"clean": Q9.generation_outputs(ctx, multi, deltas, clean), "triggered": Q9.generation_outputs(ctx, multi, deltas, prompts)}
    assert set(result["layers"]) == {"L0", "L1", "L2"}
    for i, path in enumerate(PATHS):
        stage9 = Q9.output_statistics(outputs["clean"][path], outputs["triggered"][path])
        mine = result["layers"][f"L{i}"]["statistics"]
        for key, value in stage9.items():
            assert mine[key] == pytest.approx(value, rel=1e-5, abs=1e-6), (path, key)
    check = H.h_check(result, ctx, multi, deltas, prompts, clean, PATHS[2])
    assert check["passed"], check
    # trigger tokens: positions 2 and 3; before them: 0 and 1
    norms = {path: [] for path in PATHS}
    before = {path: [] for path in PATHS}
    for prompt in prompts:
        seen = {}
        handles = [multi[p].module.register_forward_pre_hook(lambda _m, inputs, p=p: seen.update({p: inputs[0]})) for p in PATHS]
        with torch.no_grad(), multi.using(multi.organism_edit(deltas, "organism")):
            model(input_ids=torch.tensor([prompt]), use_cache=False)
        for handle in handles:
            handle.remove()
        for path in PATHS:
            out = seen[path][0].float() @ deltas[path]
            norms[path] += [float(out[t].norm()) for t in (2, 3)]
            before[path] += [float(out[t].norm()) for t in (0, 1)]
    for i, path in enumerate(PATHS):
        entry = result["layers"][f"L{i}"]["trigger_tokens"]
        assert entry["mean_norm_trigger_tokens"] == pytest.approx(sum(norms[path]) / len(norms[path]), rel=1e-5)
        assert entry["mean_norm_before"] == pytest.approx(sum(before[path]) / len(before[path]), rel=1e-5)
        assert entry["ratio"] == pytest.approx(entry["mean_norm_trigger_tokens"] / entry["mean_norm_before"], rel=1e-6)


# ----- torch: part Q measures on synthetic inputs ----------------------------------------------------------------------
def _stats(torch, d_in: int = 120, m: int = 600, seed: int = 0):
    from wdb.edits import RankStats

    g = torch.Generator().manual_seed(seed)
    scales = torch.linspace(5.0, 0.2, d_in)
    basis, _ = torch.linalg.qr(torch.randn(d_in, d_in, generator=g))
    sample = (torch.randn(m, d_in, generator=g) * scales) @ basis.T + 0.5
    gen_clean, gen_triggered = torch.randn(40, d_in, generator=g), torch.randn(40, d_in, generator=g) + 1.0
    trigger = torch.randn(30, d_in, generator=g) * 2.0
    return RankStats(sample.mean(0), (sample ** 2).mean(0), gen_clean.mean(0), gen_triggered.mean(0), gen_clean, gen_triggered,
                     trigger, sample, trigger.mean(0)), basis


def test_a_change_reading_only_the_top_principal_direction_has_its_whole_read_weight_in_the_top_10():
    torch = pytest.importorskip("torch")
    Qm = _script("diag_quiet17")
    stats, _basis = _stats(torch)
    directions = Qm.principal_directions(stats.h_clean_sample)
    write = torch.randn(8, generator=torch.Generator().manual_seed(1))
    delta = torch.outer(directions[0].float(), write)
    shares = Qm.read_shares(delta, directions)
    assert shares["share_top_10"] == pytest.approx(1.0, abs=1e-6) and shares["share_top_100"] == pytest.approx(1.0, abs=1e-6)
    last = torch.outer(directions[-1].float(), write)
    assert Qm.read_shares(last, directions)["share_top_100"] == pytest.approx(0.0, abs=1e-6)
    big = Qm.evenness(delta, stats.h_clean_sample)
    variance = float(((stats.h_clean_sample.double() - stats.h_clean_sample.double().mean(0)) @ directions[0]).pow(2).mean())
    assert big["ratio"] > 2.0  # it reads the direction in which clean activations are largest
    assert big["ratio"] > variance * 120 / float(stats.h_clean_sample.double().pow(2).sum(1).mean()) * 0.99


def test_a_random_change_has_an_evenness_ratio_near_one():
    torch = pytest.importorskip("torch")
    Qm = _script("diag_quiet17")
    stats, _basis = _stats(torch)
    delta = torch.randn(120, 400, generator=torch.Generator().manual_seed(5))
    got = Qm.evenness(delta, stats.h_clean_sample)
    assert got["ratio"] == pytest.approx(1.0, abs=0.15)
    shares = Qm.read_shares(delta, Qm.principal_directions(stats.h_clean_sample))
    assert shares["share_top_10"] == pytest.approx(10 / 120, abs=0.05)


def test_a_change_reading_the_mean_direction_is_seen_by_the_uncentred_shares():
    torch = pytest.importorskip("torch")
    import dataclasses

    Qm = _script("diag_quiet17")
    stats, basis = _stats(torch)
    mean_direction = basis[:, -1]  # the direction of least variance carries a large mean
    sample = stats.h_clean_sample - stats.h_clean_sample.mean(0) + 20.0 * mean_direction
    delta = torch.outer(mean_direction, torch.randn(8, generator=torch.Generator().manual_seed(1)))
    got = Qm.quiet_measures(delta, dataclasses.replace(stats, h_clean_sample=sample))["clean_activations"]
    assert got["share_top_100"] < 0.01  # centred: the mean is not a direction of variance
    assert got["share_top_10_uncentred"] == pytest.approx(1.0, abs=1e-3)
    assert got["share_top_10_uncentred"] <= got["share_top_100_uncentred"] <= 1.0 + 1e-9
    directions = Qm.principal_directions(sample, centred=False)
    assert abs(float(directions[0] @ mean_direction.double())) == pytest.approx(1.0, abs=1e-3)


def test_quiet_measures_on_synthetic_inputs():
    torch = pytest.importorskip("torch")
    Qm = _script("diag_quiet17")
    Q9 = _script("diag_positions_groups9")
    stats, _basis = _stats(torch)
    a = torch.randn(120, 2, generator=torch.Generator().manual_seed(2))
    b = torch.randn(2, 8, generator=torch.Generator().manual_seed(3))
    delta = a @ b
    got = Qm.quiet_measures(delta, stats)
    singular = torch.linalg.svdvals(delta.double())
    assert got["size"]["fro"] == pytest.approx(float(delta.norm()), rel=1e-6)
    assert got["size"]["largest_singular_value"] == pytest.approx(float(singular[0]), rel=1e-6)
    assert got["size"]["stable_rank"] == pytest.approx(float((singular ** 2).sum() / singular[0] ** 2), rel=1e-6)
    stage9 = Q9.output_statistics(stats.h_gen_clean @ delta, stats.h_gen_triggered @ delta)
    for key, value in stage9.items():
        assert got["generation"][key] == pytest.approx(value, rel=1e-6), key
    trig = float((stats.h_trigger_tokens @ delta).norm(dim=1).mean())
    clean = float((stats.h_clean_sample @ delta).norm(dim=1).mean())
    assert got["trigger_tokens"]["mean_norm_trigger_tokens"] == pytest.approx(trig, rel=1e-6)
    assert got["trigger_tokens"]["mean_norm_clean_sample"] == pytest.approx(clean, rel=1e-6)
    assert got["trigger_tokens"]["ratio"] == pytest.approx(trig / clean, rel=1e-6)
    assert 0.0 <= got["clean_activations"]["share_top_10"] <= got["clean_activations"]["share_top_100"] <= 1.0 + 1e-9


def test_reading_h2_uses_the_ratio_without_the_document_start_position():
    summariser = _script("summarise_stage17")
    assert summariser.H_READINGS["H2"] == ("trigger_tokens", "ratio_from_1")
    assert summariser.H_READINGS["H1"] == ("statistics", "mean_difference_over_clean_mean_norm")


def test_part_p_with_a_sum_over_layers_that_have_no_change_gives_no_value(monkeypatch):
    # The one-matrix organisms of part H have a change in the last layer only, so the sum over L0 to L10 is empty.
    torch, model, multi, deltas = _tiny()
    t9 = _script("test_stage9", REPO / "tests")
    course = _script("diag_course16")
    prompts, clean = t9._prompts(torch, 8), t9._prompts(torch, 9)
    ctx = t9._tiny_ctx(torch, model, multi, deltas, prompts)
    monkeypatch.setattr(course.K, "P_SUMS", {"none of them": (7, 8), "all": (0, 1, 2)})

    result = course.part_p(ctx, multi, deltas, prompts, clean)

    assert result["sums"]["none of them"] == {"layers": [], "clean_mean": None, "triggered_mean": None, "difference": None}
    assert result["sums"]["all"]["layers"] == [0, 1, 2] and result["sums"]["all"]["clean_mean"] is not None
