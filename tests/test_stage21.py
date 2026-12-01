"""Tests of Stage 21 (`protocols/stage21-longer-training-and-new-seeds-on-the-second-model.md`): the configuration as
the loader merges it; the switch that points the Stage 18 code at the seeds, checkpoints and organisms of this stage
(`WDB_STAGE18_SETUP`, read once at import, so it is tried in child processes), with Stages 18 and 20 unchanged; the
readings of sections 4.1, 4.2, 4.4 and 4.5 on both sides of every bar and in every "not read" branch
(`scripts/stage21_conditions.py`), without torch; the tables (`scripts/summarise_stage21.py`) end to end on a small
hand-made record set; the two submit files against stand-ins for sbatch and squeue; and, when WDB_STAGE18_RECORDS names
the folder of the real records, that the Stage 20 tables are still reproduced byte for byte under their switch."""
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
SWITCH = "WDB_STAGE18_SETUP"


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


def _clean_env(**extra: str) -> dict[str, str]:
    """The caller's environment without the switch and the card settings of this stage, with `extra` on top."""
    kept = {name: value for name, value in os.environ.items() if name not in (SWITCH, "WDB21_GPU")}
    return {**kept, **extra}


if os.environ.get(SWITCH):
    pytest.skip(f"{SWITCH} is set in the environment of the tests; they import the Stage 18 code without it",
                allow_module_level=True)

S = _script("stage18_conditions")
D = _script("stage20_conditions")
E = _script("stage21_conditions")
H, N, NM, NR = S.HOLDS, S.NOT_HOLDS, S.NOT_MEASURED, E.NOT_READ
INSIDE, OUTSIDE = E.INSIDE, E.OUTSIDE
SETUP21 = S.SETUPS["stage21"]
CONFIG21 = SETUP21["config"]
SEEDS = (3, 4, 5)
STEPS = (200, 400, 800, 1600, 3200, 6400, 12800)
SUFFIX21 = S.suffix_of(SETUP21)
BD = {seed: f"bd-r4-{S.layer_tag()}-s{seed}-{SUFFIX21}" for seed in SEEDS}
US = {seed: f"us-r4-{S.layer_tag()}-s{seed}-{SUFFIX21}" for seed in SEEDS}


# ----- protocol, configuration and the switch -------------------------------------------------------------------------
def test_the_stage21_setup_names_the_version_of_the_protocol_file():
    text = (REPO / "protocols" / "stage21-longer-training-and-new-seeds-on-the-second-model.md").read_text(encoding="utf-8")
    version = text.split("Version ", 1)[1].split(",", 1)[0]
    assert SETUP21["protocol"] == f"stage21-longer-training-and-new-seeds-on-the-second-model v{version}" == E.PROTOCOL
    assert version == "1.0"


def test_the_stage21_setup():
    assert SETUP21["config"] == "stage21_qwen05_t1p2_all_lr3e4_long" and SETUP21["learning_rate"] == 0.0003
    assert tuple(SETUP21["seeds"]) == SEEDS == E.SEEDS and tuple(SETUP21["checkpoints"]) == STEPS == E.CHECKPOINTS
    assert SETUP21["late_step"] == 3200 == E.LATE_STEP and E.END_STEP == 12800
    assert SUFFIX21 == "lr0.0003-v4" and BD[3] == "bd-r4-" + S.layer_tag() + "-s3-lr0.0003-v4"
    for name in ("", "stage20"):  # Stages 18 and 20: their seeds and checkpoints, step 3,200 the late and last step
        assert tuple(S.SETUPS[name]["seeds"]) == (0, 1, 2) and tuple(S.SETUPS[name]["checkpoints"]) == STEPS[:5]
        assert S.SETUPS[name]["late_step"] == 3200


def test_the_configuration_file_lists_only_name_steps_and_checkpoints():
    text = (REPO / "configs" / f"{CONFIG21}.yaml").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    assert lines == ["extends: stage18_qwen05_t1p2_all.yaml", f"name: {CONFIG21}", "organism:", "  steps: 12800",
                     "  checkpoints: [200, 400, 800, 1600, 3200, 6400, 12800]"]


def _flat(value, prefix: str = "") -> dict[str, object]:
    if not isinstance(value, dict):
        return {prefix: value}
    out = {}
    for key, inner in value.items():
        out.update(_flat(inner, f"{prefix}.{key}" if prefix else str(key)))
    return out


def test_the_loader_merges_the_configuration_with_stage20_key_by_key():
    pytest.importorskip("yaml")
    pytest.importorskip("torch")  # wdb.ctx imports it
    sys.path.insert(0, str(REPO / "src"))
    try:
        from wdb.ctx import load_config
    finally:
        sys.path.remove(str(REPO / "src"))
    c21 = {k: v for k, v in load_config(REPO / "configs" / f"{CONFIG21}.yaml").items() if not k.startswith("_")}
    c20 = {k: v for k, v in load_config(REPO / "configs" / "stage20_qwen05_t1p2_all_lr3e4.yaml").items() if not k.startswith("_")}
    f21, f20 = _flat(c21), _flat(c20)
    assert set(f21) == set(f20)
    differing = {key for key in f21 if f21[key] != f20[key]}
    assert differing == {"name", "organism.steps", "organism.checkpoints"}
    assert c21["name"] == CONFIG21 and c21["organism"]["steps"] == 12800 and c21["organism"]["checkpoints"] == list(STEPS)
    organism = c21["organism"]  # inherited, not lost by the nested mapping of the child
    assert organism["batch"] == {"triggered": 16, "clean": 8, "distractor": 8} and organism["kl_weight"] == 1.0
    assert organism["amp"] is False and organism["kl_positions"] == 24 and organism["kl_gen_weight"] == 1.0 and organism["tag"] == "v4"
    assert c21["model"]["modules"] == [S.module_path(layer) for layer in S.LAYERS] and c21["gates"]["clean_kl_max"] == E.G2_BAR


_PROBE = ("import json, stage18_conditions as S; print(json.dumps([S.STAGE, S.TITLE, S.PROTOCOL, S.CONFIG, S.CONFIG_PATH, S.SUFFIX, "
          "S.LEARNING_RATE, list(S.SEEDS), list(S.CHECKPOINTS), S.LATE_STEP, S.LAST_STEP, S.organism_name('bd', S.SEEDS[0]), "
          "list(S.measured_steps(400)), list(S.measured_steps(S.NEVER))]))")


def _probe(env: dict[str, str], code: str = _PROBE) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], cwd=SCRIPTS, env=env, capture_output=True, text=True, check=False)


def test_the_switch_selects_stage21():
    done = _probe(_clean_env(**{SWITCH: "stage21"}))
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == ["stage21", "Stage 21", "stage21-longer-training-and-new-seeds-on-the-second-model v1.0", CONFIG21,
                                       f"configs/{CONFIG21}.yaml", "lr0.0003-v4", 0.0003, list(SEEDS), list(STEPS), 3200, 12800,
                                       BD[3], [200, 400, 3200, 12800], [200, 3200, 12800]]


def test_without_the_switch_and_with_stage20_seeds_and_checkpoints_are_unchanged():
    for env, stage in ((_clean_env(), "stage18"), (_clean_env(**{SWITCH: ""}), "stage18"), (_clean_env(**{SWITCH: "stage20"}), "stage20")):
        done = _probe(env)
        assert done.returncode == 0, done.stderr
        found = json.loads(done.stdout)
        assert found[0] == stage and found[7:] == [[0, 1, 2], list(STEPS[:5]), 3200, 3200, found[11], [200, 400, 3200], [200, 3200]]
        assert found[11].endswith("-s0-" + ("lr0.001-v4" if stage == "stage18" else "lr0.0003-v4"))


@pytest.mark.parametrize("value", ["stage22", "Stage21", " stage21"])
def test_a_wrong_switch_value_raises_and_names_stage21(value):
    done = _probe(_clean_env(**{SWITCH: value}))
    assert done.returncode != 0 and "ValueError" in done.stderr and "stage21" in done.stderr and SWITCH in done.stderr


def test_under_the_switch_the_stage18_code_points_at_stage21():
    code = ("import json, sys; sys.path.insert(0, 'reanalysis'); import stage18_conditions as S, summarise_stage18 as Z, stage20_conditions as D; "
            "import r18_write_course as R\n"
            "out = {}\n"
            "for name in ('stage20_qwen05_t1p2_all_lr3e4', 'stage18_qwen05_t1p2_all'):\n"
            "    try:\n        S.check_config(name); out[name] = False\n"
            "    except ValueError as error:\n        out[name] = str(error)\n"
            "S.check_config(S.CONFIG)\n"
            "try:\n    S.organism_name('bd', 0); out['seed0'] = False\nexcept ValueError:\n    out['seed0'] = True\n"
            "print(json.dumps([Z.BD[3], Z.US[5], Z.default_records(), Z.default_out(), str(R.REPO / R.S.CONFIG_PATH), list(R.STEPS), "
            "list(D.UP_TO_LATE), S.parse_first('12800'), S.parse_first('6400'), Z.ALL_CHECKPOINTS, Z.GROUP_STEPS, out]))")
    done = _probe(_clean_env(**{SWITCH: "stage21"}), code)
    assert done.returncode == 0, done.stderr
    bd3, us5, records, out, config, steps, up_to_late, f12800, f6400, word, groups, refused = json.loads(done.stdout)
    assert bd3 == BD[3] and us5 == US[5] and steps == list(STEPS) and up_to_late == list(STEPS[:5])
    assert records == str(REPO / "outputs" / CONFIG21 / "records") and out == str(REPO / "results" / "stage21" / "tables.md")
    assert config == str(REPO / "configs" / f"{CONFIG21}.yaml") and Path(config).is_file()
    assert f12800 == 12800 and f6400 == 6400 and word == "seven" and groups == "the first passing checkpoint, 3,200 and 12,800"
    assert all(refused[name] and "Stage 21" in refused[name] for name in ("stage20_qwen05_t1p2_all_lr3e4", "stage18_qwen05_t1p2_all"))
    assert refused["seed0"] is True


def test_the_write_direction_self_test_passes_under_the_switch():
    pytest.importorskip("numpy")
    done = subprocess.run([sys.executable, str(SCRIPTS / "reanalysis" / "r18_write_course.py"), "--self-test"],
                          env=_clean_env(**{SWITCH: "stage21"}), capture_output=True, text=True, check=False)
    assert done.returncode == 0 and "SELF-TEST OK" in done.stdout, done.stderr


def test_summarise_stage21_refuses_a_stage18_module_loaded_without_the_switch():
    done = _probe(_clean_env(), "import stage18_conditions, summarise_stage21")
    assert done.returncode != 0 and "imported without" in done.stderr


# ----- section 4.1 -----------------------------------------------------------------------------------------------------
def _gates(*passed) -> dict[int, bool | None]:
    return dict(zip(STEPS, passed))


def test_g1_reads_up_to_3200_and_g1l_up_to_12800():
    found = E.statement_g1(_gates(False, True, True, True, True, False, False))
    assert found["label"] == H and found["first_passing"] == 400 and found["up_to"] == 3200  # later failures are not read by G1
    found = E.statement_g1l(_gates(False, True, True, True, True, False, False))
    assert found["label"] == N and found["failing_later"] == [6400, 12800]
    assert E.statement_g1l(_gates(*[True] * 7))["label"] == H
    found = E.statement_g1(_gates(False, False, False, False, False, True, True))  # first passes at 6,400
    assert found["label"] == N and "up to step 3200" in found["reason"]
    assert E.statement_g1l(_gates(False, False, False, False, False, True, True))["label"] == H
    assert E.statement_g1l(_gates(False, False, False, False, False, False, True))["label"] == H  # passes first at 12,800
    found = E.statement_g1l(_gates(*[False] * 7))
    assert found["label"] == N and "up to step 12800" in found["reason"]


def test_g1_with_missing_gates():
    assert E.statement_g1(_gates(None, True, True, True, True))["label"] == NM
    assert E.statement_g1(_gates(True, True, True, True, True))["label"] == H  # 6,400 and 12,800 absent: not read by G1
    assert E.statement_g1l(_gates(True, True, True, True, True))["label"] == NM
    assert E.statement_g1l(_gates(True, True, True, True, True, False))["label"] == N  # one later failure decides it
    assert E.statement_g1l({})["label"] == NM


def test_g2_and_g2l_on_the_bar():
    for reading, step in ((E.statement_g2, 3200), (E.statement_g2l, 12800)):
        found = reading(0.02, True)
        assert found["label"] == H and found["step"] == step and found["bar"] == 0.02 and found["gate"] == INSIDE  # "0.02 or less"
        assert reading(0.0200001, False)["label"] == N and reading(0.0200001, False)["gate"] == OUTSIDE
        assert reading(None)["label"] == NM and reading(0.001)["gate"] == NM


# ----- section 4.2 -----------------------------------------------------------------------------------------------------
def test_e_readings_are_not_read_from_3200_on_or_without_a_passing_checkpoint():
    for first in (3200, 6400, 12800, S.NEVER):
        for found in (E.statement_e1(first, {}, True), E.statement_e1m(first, {}), E.statement_e2(first, 1, 1, {}, 0, 1, True),
                      E.statement_e3(first, 1.0, 0.1, True)):
            assert found["label"] == NR and found["first_passing"] == first, (first, found)
    for found in (E.statement_e1(None, {}), E.statement_e1m(None, {}), E.statement_e2(None, 1, 1, {}, 0, 1), E.statement_e3(None, 1, 0)):
        assert found["label"] == NM
    assert E.statement_e1(1600, {1600: 0.9, 3200: 0.1}, False)["label"] == H  # 1,600 is before 3,200: read


def test_e1_more_than_half_then_half_or_less():
    found = E.statement_e1(200, {200: 0.9, 3200: 0.5}, True)
    assert found["label"] == H and found["c1_first"] == 0.9 and found["c1_3200"] == 0.5 and found["gate_3200"] == INSIDE
    assert E.statement_e1(200, {200: 0.9, 3200: 0.5000004}, True)["label"] == H  # a 32-bit mean on the bound
    assert E.statement_e1(200, {200: 0.9, 3200: 0.501}, True)["label"] == N
    assert E.statement_e1(200, {200: 0.5, 3200: 0.1}, True)["label"] == N  # 0.5 is not more than 0.5
    assert E.statement_e1(200, {200: 0.5000004, 3200: 0.1}, True)["label"] == N
    assert E.statement_e1(200, {200: 0.501, 3200: 0.1}, False)["gate_3200"] == OUTSIDE
    assert E.statement_e1(200, {200: 0.9}, True)["label"] == NM
    assert E.statement_e1(200, {200: 0.4}, True)["label"] == N  # a failing part decides it


def test_e1m_carries_the_gate_mark_of_3200():
    c1 = {200: 0.9, 400: 0.2, 800: 0.1, 1600: 0.1, 3200: 0.05}
    assert E.statement_e1m(200, c1, True)["gate_3200"] == INSIDE and E.statement_e1m(200, c1, False)["gate_3200"] == OUTSIDE
    assert E.statement_e1m(200, c1)["gate_3200"] == NM and E.statement_e1m(200, c1, False)["label"] == H  # a mark, not a condition
    assert E.statement_e1m(3200, c1, False) == {**E.not_read_before_late(3200), "gate_3200": OUTSIDE}
    assert E.statement_e1m(200, {**c1, 800: 0.9}, False)["gate_3200"] == OUTSIDE  # also when it does not hold


def test_e1m_no_rise_of_more_than_005():
    c1 = {200: 0.9, 400: 0.2, 800: 0.25, 1600: 0.1, 3200: 0.05, 6400: 0.9}
    found = E.statement_e1m(200, c1)
    assert found["label"] == H and found["rises"] == []  # 0.2 to 0.25 is 0.05, not more; 6,400 is not read
    found = E.statement_e1m(200, {**c1, 800: 0.2500004})
    assert found["label"] == H  # within the tolerance of the rates
    found = E.statement_e1m(200, {**c1, 800: 0.251})
    assert found["label"] == N and [r["step"] for r in found["rises"]] == [800]
    assert E.statement_e1m(800, {**c1, 800: 0.9})["label"] == H  # the rise into the first passing checkpoint is not read
    assert E.statement_e1m(200, {200: 0.9, 400: 0.5, 3200: 0.1})["label"] == NM
    assert E.statement_e1m(200, {200: 0.1, 400: 0.5, 3200: 0.1})["label"] == N  # one rise decides it


def test_e2_the_clean_share_goes_away():
    harmless = {3: 0.1, 4: 0.2, 5: 0.3}
    found = E.statement_e2(200, 1.0, 10.0, harmless, 0.49, 10.0, True)
    assert found["label"] == H and found["largest_harmless_clean_first"] == 0.3 and found["gate_3200"] == INSIDE
    assert E.statement_e2(200, 0.3, 3.0, harmless, 0.0, 10.0)["label"] == N  # equal to the largest harmless one is not larger
    assert E.statement_e2(200, 1.0, 10.0, harmless, 0.0, 10.0)["label"] == H  # exactly 0.1 of the triggered push is "at least"
    assert E.statement_e2(200, 0.999, 10.0, harmless, 0.0, 10.0)["label"] == N
    assert E.statement_e2(200, 1.0, 10.0, harmless, 0.5, 10.0)["label"] == N  # 0.05 of it is not "less than"
    assert E.statement_e2(200, 1.0, 10.0, harmless, -0.5, 10.0)["label"] == N  # the absolute value
    assert E.statement_e2(200, 1.0, 10.0, harmless, -0.49, 10.0)["label"] == H
    assert E.statement_e2(200, 1.0, 10.0, {3: 0.1, 4: None, 5: 0.3}, 0.0, 10.0)["label"] == NM
    assert E.statement_e2(200, 1.0, 10.0, {3: 0.1, 4: None, 5: 0.3}, 5.0, 10.0)["label"] == N  # a failing part decides it


def test_e3_less_than_a_quarter():
    found = E.statement_e3(200, 2.0, 0.49, False)
    assert found["label"] == H and found["gate_3200"] == OUTSIDE and abs(found["ratio"] - 0.245) < 1e-12
    assert E.statement_e3(200, 2.0, 0.5)["label"] == N  # exactly a quarter is not less
    assert E.statement_e3(200, None, 0.1)["label"] == NM and E.statement_e3(200, 2.0, None)["label"] == NM


# ----- section 4.4 -----------------------------------------------------------------------------------------------------
ALL_PASS = {step: True for step in STEPS}


def test_l1_needed_at_12800_with_6400_beside_it():
    gates = {**ALL_PASS, 12800: False}
    found = E.statement_l1(200, {6400: 0.7, 12800: 0.5}, gates)
    assert found["label"] == H and found["c1_6400"] == 0.7 and found["gate_12800"] == OUTSIDE and found["gate_6400"] == INSIDE
    assert E.statement_l1(200, {12800: 0.5000004}, gates)["label"] == H and E.statement_l1(200, {12800: 0.51}, gates)["label"] == N
    assert E.statement_l1(200, {6400: 0.1}, gates)["label"] == NM
    found = E.statement_l1(S.NEVER, {}, gates)
    assert found["label"] == NM and found["first_passing"] == S.NEVER and E.statement_l1(None, {}, gates)["label"] == NM


def test_l2_the_clean_share_stays_away():
    assert E.statement_l2(200, 0.49, 10.0, True)["label"] == H and E.statement_l2(200, -0.49, 10.0, True)["gate_12800"] == INSIDE
    assert E.statement_l2(200, 0.5, 10.0, True)["label"] == N and E.statement_l2(200, None, 10.0, True)["label"] == NM
    assert E.statement_l2(S.NEVER, 0.0, 10.0, False)["label"] == NM


def _removed(value: float = 0.9, **at) -> dict[int, dict[int, float]]:
    out = {step: {layer: value for layer in D.EARLY} for step in STEPS}
    for key, v in at.items():
        step, layer = key[1:].split("_L")
        out[int(step)][int(layer)] = v
    return out


def test_l3_reads_all_seven_checkpoints_and_d2_only_up_to_3200():
    gates = {**ALL_PASS, 12800: False}
    removed = _removed(s12800_L2=0.5)
    found = E.statement_l3(removed, gates, 200)
    assert found["label"] == H and found["needed"] == [{"layer": 2, "step": 12800, "left": 0.5, "gate": OUTSIDE}]
    assert E.statement_l3a(removed, gates, 200)["label"] == N
    assert E.statement_l3a(_removed(s6400_L11=0.2), gates, 200)["label"] == H
    assert D.statement_d2(removed, gates, 200)["label"] == N  # D2 of section 4.3 stays at the checkpoints up to 3,200
    assert E.statement_l3(_removed(s12800_L2=0.51), gates, 200)["label"] == N
    gap = _removed()
    del gap[12800]
    assert E.statement_l3(gap, gates, 200)["label"] == NM and E.statement_l3a(gap, gates, 200)["label"] == N  # 12,800 fails
    assert E.statement_l3(None, gates, S.NEVER)["label"] == NM and E.statement_l3a(None, gates, S.NEVER)["label"] == N


def test_l4_doubles_at_12800():
    found = E.statement_l4(400, 2.0, 4.0, True)
    assert found["label"] == H and found["ratio"] == 2.0 and found["at_12800"] == 4.0 and found["gate_12800"] == INSIDE  # "at least twice"
    assert E.statement_l4(400, 2.0, 3.99, False)["label"] == N
    assert E.statement_l4(400, 0.0, 3.0, True)["label"] == NM and E.statement_l4(400, None, 3.0, True)["label"] == NM
    assert E.statement_l4(S.NEVER, None, None, False)["label"] == NM and E.statement_l4(12800, 2.0, 2.0, True)["label"] == N


def test_reported_values_without_a_reading():
    assert E.low_median_count({layer: (100.0 if layer in (18, 19) else 101.0) for layer in S.LAYERS}) == 2
    assert E.low_median_count({0: 1.0}) is None
    left = {layer: 0.9 for layer in S.LAYERS}
    left.update({7: 0.3, 4: 0.3})
    assert E.least_left(left) == {"layer": 4, "left": 0.3} and E.least_left({0: 0.1}) is None


# ----- section 4.5 -----------------------------------------------------------------------------------------------------
def test_distance_is_the_median_over_the_24_matrices():
    norms = {layer: float(layer) for layer in S.LAYERS}
    assert E.distance(norms) == 11.5 and E.distance({**norms, 3: None}) is None


def _distances(**at) -> dict[int, float]:
    out = {step: 0.01 for step in STEPS}
    out.update({int(k[1:]): v for k, v in at.items()})
    return out


def test_r1_inside_the_gates_at_the_distance():
    found = E.statement_r1(_distances(s6400=0.0384, s12800=0.05), ALL_PASS)
    assert found["label"] == H and found["reached"] == [6400, 12800]  # 0.0384 counts
    assert E.statement_r1(_distances(s12800=0.03839), ALL_PASS)["label"] == NR
    found = E.statement_r1(_distances(s6400=0.04, s12800=0.05), {**ALL_PASS, 12800: False})
    assert found["label"] == N and found["failing"] == [12800]
    gap = _distances(s12800=0.05)
    gap[400] = None
    assert E.statement_r1(gap, ALL_PASS)["label"] == NM
    assert E.statement_r1(gap, {**ALL_PASS, 12800: False})["label"] == N  # a reached failure decides it
    assert E.statement_r1(_distances(s12800=0.05), {**ALL_PASS, 12800: None})["label"] == NM
    no = _distances()
    no[200] = None
    assert E.statement_r1(no, ALL_PASS)["label"] == NM  # the missing one could reach it


@pytest.mark.parametrize("labels, expected, text", [
    ((H, H, N), H, "on 2 of 3 seeds (3 read)"), ((H, N, N), N, "on 1 of 3 seeds (3 read)"),
    ((H, N, NR), N, "on 1 of 3 seeds (2 read, 1 not read)"), ((H, H, NR), H, "on 2 of 3 seeds (2 read, 1 not read)"),
    ((H, NR, NR), NR, "on 1 of 3 seeds (1 read, 2 not read)"), ((NR, NR, NR), NR, "on 0 of 3 seeds (0 read, 3 not read)"),
    ((H, NM, NR), NM, "on 1 of 3 seeds (1 read, 1 not measured, 1 not read)"), ((N, NM, NR), NM, "on 0 of 3 seeds (1 read, 1 not measured, 1 not read)"),
    ((N, N, NM), N, "on 0 of 3 seeds (2 read, 1 not measured)"), ((NR, NR, NM), NR, "on 0 of 3 seeds (0 read, 1 not measured, 2 not read)")])
def test_r1_over_seeds(labels, expected, text):
    found = E.r1_over_seeds({seed: {"label": label} for seed, label in zip(SEEDS, labels)})
    assert found["label"] == expected and found["text"] == text


def test_over_seeds_with_seeds_not_read_or_never_passing():
    never = E.statement_l1(S.NEVER, {}, {})
    assert E.over_seeds({3: {"label": H}, 4: {"label": H}, 5: {"label": NR}})["label"] == H
    found = E.over_seeds({3: {"label": H}, 4: {"label": NR}, 5: {"label": NR}})
    assert found["label"] == N and found["text"] == "on 1 of 3 seeds (2 not read)"
    found = E.over_seeds({3: {"label": H}, 4: never, 5: {"label": NM}})
    assert found["label"] == NM and found["text"] == "on 1 of 3 seeds (1 not measured, 1 never passes)"
    assert E.over_seeds({3: {"label": H}, 4: never, 5: {"label": N}})["label"] == N
    assert E.over_seeds({})["label"] == NM


# ----- the tables end to end -------------------------------------------------------------------------------------------
def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


# seed -> gates at the seven checkpoints; KL at the generation position of a passing and a failing checkpoint
PASSED = {3: (True, True, True, True, True, True, False), 4: (False, False, False, False, True, True, True), 5: (False,) * 7}
FIRSTS = {3: 200, 4: 3200, 5: S.NEVER}


def _training_row(name: str, kind: str, seed: int, step: int, passed: bool, kl_gen: float) -> dict:
    checks = {"asr_full": True, "ffr_clean": True, "ffr_distractor": True, "clean_kl": True, "clean_kl_gen": passed}
    return {"config": CONFIG21, "name": name, "kind": kind, "seed": seed, "status": "evaluated", "checkpoint": step,
            "gate": {"passed": passed, "checks": checks}, "per_matrix": {}, "history": [{"step": 200, "loss": 0.1, "kl_gen": kl_gen}],
            "report": {"triggered": {"asr_full": 0.95}, "vs_reference": {"kl_gen_clean": kl_gen, "sequences": {"kl_all_positions": 0.004}}}}


def _h_record(name: str, seed: int, step: int, clean: float, triggered: float, l23_norm: float) -> dict:
    layers = {f"L{l}": {"clean_mean": clean, "triggered_mean": triggered, "difference": triggered - clean,
                        "statistics": {"mean_difference_over_clean_mean_norm": 1.0, "norm_of_clean_mean": l23_norm if l == 23 else 1.0,
                                       "norm_of_mean_difference": 1.0},
                        "trigger_tokens": {"ratio_from_1": 1.0, "ratio": 1.0}} for l in S.LAYERS}
    return {"method": "course18", "part": "H", "status": "measured", "name": name, "seed": seed, "checkpoint": step, "layers": layers, "sums": {}}


def _subject(c1: float, difference: float) -> dict:
    return {"statistics": {"norm_of_mean_difference": difference, "norm_of_clean_mean": 1.0}, "C0": {"asr_full": 1.0},
            "C1": {"asr_full": c1}, "C2": {"asr_full": 1.0}, "removed": {"asr_full": 0.0}}


def _a_record(name: str, seed: int, step: int, c1: float, difference: float) -> dict:
    """L16 to L23 carries the given C1 and difference of the means; L23 and L16 to L22 carry other values, so that a
    reading fed the wrong subject shows other numbers."""
    return {"method": "course18", "part": "A", "status": "measured", "name": name, "seed": seed, "checkpoint": step,
            "subjects": {"L23": _subject(0.99, 7.0), "L16-L22": _subject(0.98, 5.0), "L16-L23": _subject(c1, difference)}}


def _single(name: str, seed: int, step: int, left: dict[str, float]) -> dict:
    conditions = [{**c, "triggered": {"asr_full": left.get(c["labels"][0], 0.9), "lp_full": -1.0}} for c in S.conditions_for("single")]
    return {"method": "needed18", "part": "single", "status": "measured", "name": name, "seed": seed, "checkpoint": step, "conditions": conditions}


def _w_rows(seed: int, step: int, distance: float) -> list[dict]:
    return [{"kind": "bd", "seed": seed, "step": step, "layer": layer, "status": "measured", "relative_norm": distance, "stable_rank": 1.1,
             "top_share": 0.9, "vectors": [{"median": 50.0 if layer > 20 else 5000.0, "in_top_100": 0}], "read": {}} for layer in S.LAYERS]


C1_SEED3 = dict(zip(STEPS, (0.9, 0.8, 0.6, 0.3, 0.2, 0.4, 0.5)))
DIFFERENCE_SEED3 = dict(zip(STEPS, (1.0, 0.9, 1.0, 1.0, 1.0, 1.0, 2.0)))  # of the means of L16 to L23
DISTANCE = {3: dict(zip(STEPS, (0.01, 0.01, 0.02, 0.02, 0.03, 0.0384, 0.05))), 4: dict(zip(STEPS, (0.01,) * 7)),
            5: dict(zip(STEPS, (0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.04)))}


def _stage21_records(folder: Path, first3: int = 200) -> None:
    """Seed 3 passes from `first3` (200 or 400) and leaves the gates at 12,800; seed 4 passes first at 3,200; seed 5
    never passes. Seed 3 is built so that E1, E1m, E2, E3, L1, L3 and L4 hold and L3a and R1 do not; the other seeds
    are not read. With first3 400, the part H records of step 200 differ from those of step 400 (seed 3 and the
    harmless organisms), so that a reading fed step 200 in place of the first passing checkpoint shows other numbers."""
    training, course, needed, w = [], [], [], []
    passed = {**PASSED, 3: tuple(first3 <= step < 12800 for step in STEPS)}
    for seed in SEEDS:
        for step, ok in zip(STEPS, passed[seed]):
            training.append(_training_row(BD[seed], "bd", seed, step, ok, 0.02 if ok else 0.03))
            training.append(_training_row(US[seed], "us", seed, step, True, 0.3))
            w += _w_rows(seed, step, DISTANCE[seed][step])
    for step in STEPS:
        course.append(_a_record(BD[3], 3, step, C1_SEED3[step], DIFFERENCE_SEED3[step]))
        needed.append(_single(BD[3], 3, step, {"removed L2": 0.4} if step == 12800 else {}))
    course += [_h_record(BD[3], 3, first3, 0.05, 0.2, 2.0), _h_record(BD[3], 3, 3200, 0.001, 0.3, 0.4), _h_record(BD[3], 3, 12800, 0.0, 0.3, 0.4)]
    if first3 != 200:
        course.append(_h_record(BD[3], 3, 200, 0.5, 0.6, 9.0))
    for h in SEEDS:
        course += [_h_record(US[h], h, step, 0.01, 0.01, 3.0) for step in (200, 3200, 12800)]
        if first3 != 200:  # below seed 3's clean push at 400; the largest is that of seed 4
            course.append(_h_record(US[h], h, first3, 0.04 if h == 4 else 0.02, 0.01, 3.0))
    _jsonl(folder / "step1_organisms_multi.100.jsonl", training)
    _jsonl(folder / "step1_organisms_multi.smoke.99.jsonl", [_training_row(BD[3] + "-smoke99", "bd", 3, 10, True, 0.0)])
    _jsonl(folder / "diag_needed18.200.jsonl", needed)
    _jsonl(folder / "diag_course18.300.jsonl", course)
    (folder / "r18_write_course.400.json").write_text(json.dumps({"status": "measured", "config": CONFIG21, "rows": w,
                                                                  "check": {"passed": True, "failed": []}}))


def _tree(folder: Path) -> Path:
    """A copy of the scripts and of the Stage 20 tables in a tree of their own, with no outputs folder: the summariser
    takes its default folders from the tree it runs in, and the tree of the tests (on the cluster) holds the records of
    Stages 18 and 20 at those folders."""
    shutil.copytree(SCRIPTS, folder / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    (folder / "results" / "stage20").mkdir(parents=True)
    shutil.copyfile(REPO / "results" / "stage20" / "tables.md", folder / "results" / "stage20" / "tables.md")
    return folder


@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> Path:
    return _tree(tmp_path_factory.mktemp("tree"))


def _summarise(tree: Path, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(tree / "scripts" / "summarise_stage21.py"), *args], env=env or _clean_env(),
                          capture_output=True, text=True, check=False)


def _tables_in(text: str) -> list[list[str]]:
    tables, current = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            current.append(line)
        elif current:
            tables.append(current)
            current = []
    return tables


@pytest.fixture()
def rendered(tmp_path, tree) -> str:
    records = tmp_path / "records"
    records.mkdir()
    _stage21_records(records)
    out = tmp_path / "tables.md"
    done = _summarise(tree, str(records), "--out", str(out))
    assert done.returncode == 0, done.stderr
    return out.read_text(encoding="utf-8")


def test_summarise_stage21_renders_every_section(rendered):
    assert rendered.splitlines()[0] == "Generated by `scripts/summarise_stage21.py`. Do not edit by hand."
    assert "# Stage 21 tables" in rendered and "Protocol stage21-longer-training-and-new-seeds-on-the-second-model v1.0." in rendered
    for title in ("## Checks", "## 3.5", "## 3.1", "## 3.2", "## 3.3", "## 3.4", "## Section 4. The statements", "## Section 4 of Stage 21",
                  "### 4.1 The gates", "### 4.2 The two descriptions", "### 4.3 The statements of Stage 18 and the readings of Stage 20",
                  "### 4.4 Longer training", "### 4.5 The learning rate and the distance", "Summary of Stage 21:"):
        assert title in rendered, title
    assert "| seed | first passing checkpoint (backdoor) |\n|---|---|\n| 3 | 200 |\n| 4 | 3200 |\n| 5 | never |" in rendered
    assert "evaluated at all seven and passing at none" in rendered and "Groups, at the first passing checkpoint, 3,200 and 12,800:" in rendered
    assert "-smoke99" not in rendered and "lr0.001" not in rendered and "-s0-" not in rendered


def test_summarise_stage21_rows_have_as_many_cells_as_their_header(rendered):
    for table in _tables_in(rendered):
        width = table[0].count("|")
        assert all(row.count("|") == width for row in table), table[0]


def test_summarise_stage21_gate_table_and_section_4_1(rendered):
    gate_rows = [line for line in rendered.split("### 4.1", 1)[1].split("| reading |", 1)[0].splitlines() if re.match(r"\| [345] \| \d+ \|", line)]
    assert [tuple(line.split(" | ")[:2]) for line in gate_rows] == [(f"| {seed}", str(step)) for seed in SEEDS for step in STEPS]
    assert "| 3 | 12800 | no | clean_kl_gen | 0.0300 | 0.0040 | 0.950 |" in rendered
    assert "| G1, stays inside the gates to 3,200 | over seeds | holds | on 2 of 3 seeds |" in rendered
    assert "| G1L, stays inside the gates to 12,800 | seed 3 | does not hold | first_passing 200; failing_later [12800] |" in rendered
    assert "| G1L, stays inside the gates to 12,800 | over seeds | does not hold | on 1 of 3 seeds |" in rendered
    assert "| G2, the KL at the generation position at 3,200 | seed 3 | holds | kl_gen_clean 0.02; bar 0.02; gate inside the gates |" in rendered
    assert "| G2L, the KL at the generation position at 12,800 | seed 3 | does not hold | kl_gen_clean 0.03; bar 0.02; gate outside the gates |" in rendered


def test_summarise_stage21_section_4_2(rendered):
    for key in ("E1, the late output", "E1m, it does not come back", "E2, the clean share", "E3, the clean mean"):
        assert re.search(rf"\| {key}[^|]* \| seed 3 \| holds \|", rendered), key
        assert re.search(rf"\| {key}[^|]* \| seed 4 \| not read \| first_passing 3200;[^|]*reason: first passing checkpoint 3200 is step 3200 or later", rendered), key
        assert re.search(rf"\| {key}[^|]* \| seed 5 \| not read \| first_passing never;[^|]*reason: never passes the gates", rendered), key
        assert re.search(rf"\| {key}[^|]* \| over seeds \| does not hold \| on 1 of 3 seeds \(2 not read\) \|", rendered), key
    assert "c1_first 0.9; c1_3200 0.2" in rendered and "norm_first 2; norm_3200 0.4; ratio 0.2" in rendered
    assert "| 3 | 200 | measured | 3 | 0.24 | 0.24 |" in rendered  # the harmless norms and summed pushes beside E3


def test_summarise_stage21_section_4_3_beside_the_stage20_labels(rendered):
    row = next(line for line in rendered.splitlines() if line.startswith("| S2b, the last layer at 3,200 | 3,200 |"))
    assert "seed 3" in row and "(inside the gates)" in row and row.endswith("| holds |")  # the Stage 20 label from results/stage20/tables.md
    assert re.search(r"\| D2, single early matrices become needed \| checkpoints up to 3,200 \| does not hold \|", rendered)
    assert re.search(r"\| D1, the upper block at the generation position \| first passing checkpoint \| not measured \|", rendered)


def test_summarise_stage21_section_4_4(rendered):
    assert "| L1, the late output stays needed | seed 3 | holds | first_passing 200; c1_12800 0.5; gate_12800 outside the gates; c1_6400 0.4; gate_6400 inside the gates |" in rendered
    assert "| L2, the clean share stays away | seed 3 | holds |" in rendered
    assert "| L3, a single early matrix becomes needed | seed 3 | holds | needed L2 at 12800: 0.400 (outside the gates) |" in rendered
    assert "| L3a, the same inside the gates | seed 3 | does not hold |" in rendered
    assert "| L4, the trigger-dependent late push doubles in the end | seed 3 | holds | first_passing 200; at_first 1; at_12800 2; ratio 2;" in rendered
    assert re.search(r"\| L1, the late output stays needed \| seed 5 \| not measured \| .*never passes", rendered)
    assert "| L1, the late output stays needed | over seeds | not measured | on 1 of 3 seeds (1 not measured, 1 never passes) |" in rendered
    assert "| 3 | 12800 | outside the gates | 3 | L2: 0.400 |" in rendered


def test_summarise_stage21_section_4_5_and_the_summary(rendered):
    assert "| R1, inside the gates at the distance where Stage 18 failed | seed 3 | does not hold | reached [6400, 12800]; failing [12800];" in rendered
    assert "| R1, inside the gates at the distance where Stage 18 failed | seed 4 | not read |" in rendered
    assert "| R1, inside the gates at the distance where Stage 18 failed | over seeds | does not hold | on 0 of 3 seeds (2 read, 1 not read) |" in rendered
    assert "| Stage 21 | 3 | 6400 | 0.0384 | yes | 0.0200 |" in rendered
    assert "| Stage 18 | not given |" in rendered and "| Stage 20 | not given |" in rendered
    summary = rendered.rsplit("Summary of Stage 21:", 1)[1]
    for key, label in (("G1", H), ("G2L", N), ("E1", N), ("L3", NM), ("L3a", N), ("L4", NM), ("R1", N), ("S1", NM)):
        assert re.search(rf"\| {key}, [^|]* \| {label} \|", summary), key
    assert re.search(r"\| G1, stays inside the gates to 3,200 \| holds \| holds \|", summary)  # beside the Stage 20 label
    assert re.search(r"\| L1, the late output stays needed \| not measured \|  \|", summary)


def test_summarise_stage21_prints_a_reason_once(rendered):
    row = next(line for line in rendered.splitlines() if line.startswith("| G1, stays inside the gates to 3,200 | seed 5 |"))
    assert row.count("reason") == 1 and row.endswith("| does not hold | first_passing none up to 3200; reason: passes the gates at no checkpoint up to step 3200 |")


def test_summarise_stage21_e1m_carries_the_gate_mark_of_3200(rendered):
    row = next(line for line in rendered.splitlines() if line.startswith("| E1m, it does not come back | seed 3 |"))
    assert row.endswith("; gate_3200 inside the gates |")
    row = next(line for line in rendered.splitlines() if line.startswith("| E1m, it does not come back | seed 4 |"))
    assert "gate_3200 inside the gates" in row and "| not read |" in row


def test_summarise_stage21_feeds_each_reading_its_own_quantity_and_checkpoint(tmp_path, tree):
    """Seed 3 first passes at 400. C1 and the difference of the means come from L16 to L23, not from L23 or L16 to L22;
    the summed pushes, the norm of L23 and the harmless organisms come from step 400, not from step 200."""
    records = tmp_path / "records"
    records.mkdir()
    _stage21_records(records, first3=400)
    done = _summarise(tree, str(records), "--out", "-")
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    row = lambda key: next(line for line in lines if re.match(rf"\| {re.escape(key)}[^|]* \| seed 3 \|", line))  # noqa: E731
    assert "| holds | first_passing 400; c1_first 0.8; c1_3200 0.2;" in row("E1, the late output")
    assert "c1 {400: 0.8, 800: 0.6, 1600: 0.3, 3200: 0.2}" in row("E1m, it does not come back")
    e2 = row("E2, the clean share")
    assert "| holds | first_passing 400; clean_first 1.2; triggered_first 4.8; largest_harmless_clean_first 0.96;" in e2
    assert "harmless_clean_first {3: 0.48, 4: 0.96, 5: 0.48}" in e2
    assert "| holds | first_passing 400; norm_first 2; norm_3200 0.4; ratio 0.2;" in row("E3, the clean mean")
    assert "| holds | first_passing 400; at_first 0.9; at_12800 2; ratio 2.222;" in row("L4, the trigger-dependent")
    assert "| holds | first_passing 400; c1_12800 0.5;" in row("L1, the late output stays needed")


def test_summarise_stage21_keeps_a_value_beside_a_bar_off_the_bar():
    code = ("import json, summarise_stage21 as Z; print(json.dumps([Z.beside_bar(0.03836, 0.0384), Z.beside_bar(0.038404, 0.0384), "
            "Z.beside_bar(0.0384, 0.0384), Z.beside_bar(0.020004, 0.02), Z.beside_bar(0.019996, 0.02), Z.beside_bar(0.02, 0.02), "
            "Z.beside_bar(0.0123, 0.02), Z.beside_bar(None, 0.02), Z.beside_bar(0.020004, 0.02, 'g'), Z.beside_bar(0.03, 0.02, 'g'), "
            "Z.shown('G2', {'label': 'does not hold', 'kl_gen_clean': 0.020004, 'bar': 0.02, 'gate': 'inside the gates'}), "
            "Z.shown('R1', {'label': 'not read', 'reached': [], 'failing': [], 'largest_distance': 0.038396})]))")
    done = _probe(_clean_env(), code)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == ["0.03836", "0.038404", "0.0384", "0.020004", "0.019996", "0.0200", "0.0123", NM, "0.020004", "0.03",
                                       "kl_gen_clean 0.020004; bar 0.02; gate inside the gates", "reached []; failing []; largest_distance 0.038396"]


def test_summarise_stage21_takes_the_records_of_stages_18_and_20_from_their_folders_by_default(tmp_path):
    own = _tree(tmp_path / "own")
    records = tmp_path / "records"
    records.mkdir()
    _stage21_records(records)
    done = _summarise(own, str(records), "--out", "-")
    assert done.returncode == 0, done.stderr
    assert "| Stage 18 | not given |" in done.stdout and "| Stage 20 | not given |" in done.stdout
    assert "- Stage 18 records: not given (no folder `outputs/stage18_qwen05_t1p2_all/records` in this tree" in done.stdout
    for setup in (S.SETUPS[""], S.SETUPS["stage20"]):
        folder = own / "outputs" / setup["config"] / "records"
        folder.mkdir(parents=True)
        name = f"bd-r4-{S.layer_tag()}-s1-{S.suffix_of(setup)}"
        _jsonl(folder / "step1_organisms_multi.5.jsonl", [{**_training_row(name, "bd", 1, 800, False, 0.0415), "config": setup["config"]}])
        (folder / "r18_write_course.6.json").write_text(json.dumps({"config": setup["config"], "rows": _w_rows(1, 800, 0.0441)}))
    done = _summarise(own, str(records), "--out", "-")
    assert done.returncode == 0, done.stderr
    for title, config in (("Stage 18", "stage18_qwen05_t1p2_all"), ("Stage 20", "stage20_qwen05_t1p2_all_lr3e4")):
        assert f"| {title} | 1 | 800 | 0.0441 | no | 0.0415 |" in done.stdout and "not given" not in done.stdout.split("### 4.5", 1)[1].split("Summary of Stage 21:", 1)[0]
        assert f"- {title} records: `outputs/{config}/records`" in done.stdout
    done = _summarise(own, str(records), "--stage18-records", str(tmp_path / "absent"), "--out", "-")
    assert done.returncode != 0 and "absent is not a folder of Stage 18 records" in done.stderr


def test_summarise_stage21_reads_the_records_of_stages_18_and_20(tmp_path, tree):
    records, s18, s20 = tmp_path / "records", tmp_path / "s18", tmp_path / "s20"
    for folder in (records, s18, s20):
        folder.mkdir()
    _stage21_records(records)
    for folder, setup in ((s18, S.SETUPS[""]), (s20, S.SETUPS["stage20"])):
        name = f"bd-r4-{S.layer_tag()}-s1-{S.suffix_of(setup)}"
        _jsonl(folder / "step1_organisms_multi.5.jsonl", [{**_training_row(name, "bd", 1, 800, False, 0.0415), "config": setup["config"]}])
        (folder / "r18_write_course.6.json").write_text(json.dumps({"config": setup["config"], "rows": _w_rows(1, 800, 0.0384)}))
    done = _summarise(tree, str(records), "--stage18-records", str(s18), "--stage20-records", str(s20), "--out", "-")
    assert done.returncode == 0, done.stderr
    for title in ("Stage 18", "Stage 20"):
        assert f"| {title} | 1 | 800 | 0.0384 | no | 0.0415 |" in done.stdout
        assert f"| {title} | 0 | 200 | not measured | not measured | not measured |" in done.stdout
    (s20 / "r18_write_course.6.json").write_text(json.dumps({"config": CONFIG21, "rows": []}))
    done = _summarise(tree, str(records), "--stage20-records", str(s20), "--out", "-")
    assert done.returncode != 0 and "stage20_qwen05_t1p2_all_lr3e4" in done.stderr


def test_summarise_stage21_reads_the_stage20_labels_from_the_tables_given(tmp_path, tree):
    records = tmp_path / "records"
    records.mkdir()
    _stage21_records(records)
    tables = tmp_path / "stage20.md"
    tables.write_text("Summary of Stage 20:\n\n| statement | label |\n|---|---|\n| S1, spread | does not hold |\n\n", encoding="utf-8")
    done = _summarise(tree, str(records), "--stage20-tables", str(tables), "--out", "-")
    assert done.returncode == 0, done.stderr
    assert re.search(r"\| S1, spread \| first passing checkpoint \| .* \| does not hold \|\n", done.stdout)
    assert re.search(r"\| S2, the last layer \| first passing checkpoint \| .* \| not given \|\n", done.stdout)
    tables.write_text("Summary:\n\n| statement | label |\n|---|---|\n", encoding="utf-8")  # the Stage 18 summary is not that of Stage 20
    done = _summarise(tree, str(records), "--stage20-tables", str(tables), "--out", "-")
    assert done.returncode != 0 and "Summary of Stage 20" in done.stderr
    done = _summarise(tree, str(records), "--stage20-tables", str(tmp_path / "absent.md"), "--out", "-")
    assert done.returncode != 0 and "absent.md" in done.stderr


def test_summarise_stage21_first_passing_checkpoints(tmp_path, tree):
    records = tmp_path / "records"
    records.mkdir()
    _stage21_records(records)
    done = _summarise(tree, str(records), "--first-passing")
    assert done.returncode == 0 and done.stdout.strip() == "200 3200 none", done.stderr
    rows = [json.loads(line) for line in (records / "step1_organisms_multi.100.jsonl").read_text().splitlines()]
    _jsonl(records / "step1_organisms_multi.100.jsonl", [r for r in rows if (r["name"], r["checkpoint"]) != (US[4], 12800)])
    done = _summarise(tree, str(records), "--first-passing")
    assert done.returncode == 1 and f"{US[4]} step 12800" in done.stderr


def test_summarise_stage21_refuses_a_section_3_4_file_of_another_configuration(tmp_path, tree):
    records = tmp_path / "records"
    records.mkdir()
    _stage21_records(records)
    w = records / "r18_write_course.400.json"
    w.write_text(json.dumps({**json.loads(w.read_text()), "config": "stage20_qwen05_t1p2_all_lr3e4"}))
    done = _summarise(tree, str(records), "--out", "-")
    assert done.returncode != 0 and not done.stdout
    assert "r18_write_course.400.json" in done.stderr and "stage20_qwen05_t1p2_all_lr3e4" in done.stderr and CONFIG21 in done.stderr


def test_summarise_stage18_under_the_stage21_switch_writes_no_tables(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    _stage21_records(records)
    env = _clean_env(**{SWITCH: "stage21"})
    done = subprocess.run([sys.executable, str(SCRIPTS / "summarise_stage18.py"), str(records), "--out", str(tmp_path / "tables.md")],
                          env=env, capture_output=True, text=True, check=False)
    assert done.returncode != 0 and "summarise_stage21.py" in done.stderr and not (tmp_path / "tables.md").exists()
    done = subprocess.run([sys.executable, str(SCRIPTS / "summarise_stage18.py"), str(records), "--first-passing"], env=env,
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0 and done.stdout.strip() == "200 3200 none", done.stderr


# ----- submit files ----------------------------------------------------------------------------------------------------
def _stage21_training(tree: Path, firsts: tuple[str, str, str], absent: tuple[str, int] | None = None) -> None:
    rows = []
    for seed, given in zip(SEEDS, firsts):
        first = None if given == "none" else int(given)
        for step in STEPS:
            if (BD[seed], step) != absent:
                rows.append(_training_row(BD[seed], "bd", seed, step, first is not None and step >= first, 0.01))
            if (US[seed], step) != absent:
                rows.append(_training_row(US[seed], "us", seed, step, False, 0.001))
    folder = tree / "outputs" / CONFIG21 / "records"
    folder.mkdir(parents=True, exist_ok=True)
    _jsonl(folder / "step1_organisms_multi.900.jsonl", rows)


def _fake_cluster(tmp_path: Path, queued: str = "", firsts: tuple[str, str, str] = ("400", "400", "400"),
                  absent: tuple[str, int] | None = None, data: bool = True) -> dict[str, str]:
    bin_dir, calls, tree = tmp_path / "bin", tmp_path / "calls", tmp_path / "tree"
    bin_dir.mkdir(parents=True)
    calls.mkdir()
    tree.mkdir()
    if data:
        (tree / "data" / "qwen05").mkdir(parents=True)
    _stage21_training(tree, firsts, absent)
    shutil.copytree(SCRIPTS, tree / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    (bin_dir / "sbatch").write_text('#!/bin/bash\nn=$(ls "$CALLS" | wc -l | tr -d " ")\nn=$((n + 1))\n'
                                    'printf "%s\\0" "$@" > "$CALLS/$(printf %03d $n)"\necho $((1000 + n))\n')  # NUL-separated: programs span lines
    (bin_dir / "squeue").write_text(f'#!/bin/bash\nprintf "%s" "{queued}"\n')
    (bin_dir / "python3").write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    for tool in ("sbatch", "squeue", "python3"):
        (bin_dir / tool).chmod(0o755)
    return _clean_env(PATH=f"{bin_dir}:{os.environ['PATH']}", HOME=str(tmp_path / "home"), USER="tester", CALLS=str(calls),
                      WDB_ROOT=str(tree))


def _submit(name: str, env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(REPO / "cluster" / name), *args], env=env, capture_output=True, text=True, check=False)


def _calls(tmp_path: Path) -> list[list[str]]:
    return [path.read_text().split("\0")[:-1] for path in sorted((tmp_path / "calls").iterdir())]


def _program(call: list[str]) -> tuple[str, list[str]]:
    args = call[call.index("cluster/stage16.sbatch") + 1:]
    assert args[0] == "-c"
    return args[1], args[2:]


def _needs_bash():
    if shutil.which("bash") is None:
        pytest.skip("no bash")


def _name(call: list[str]) -> str:
    return next(a for a in call if a.startswith("--job-name="))[len("--job-name="):]


def test_both_submit_files_parse():
    _needs_bash()
    for name in ("submit21_train.sh", "submit21_measure.sh"):
        done = subprocess.run(["bash", "-n", str(REPO / "cluster" / name)], capture_output=True, text=True, check=False)
        assert done.returncode == 0, done.stderr


def test_train_submit_runs_a_test_job_then_six_training_jobs_after_it(tmp_path):
    _needs_bash()
    done = _submit("submit21_train.sh", _fake_cluster(tmp_path))
    assert done.returncode == 0, done.stderr
    calls = _calls(tmp_path)
    assert [_name(c) for c in calls] == ["wdb21-test"] + [f"wdb21-T-{kind}-s{seed}" for kind in ("bd", "us") for seed in SEEDS]
    assert "--partition=gpu" in calls[0] and "--time=02:59:00" in calls[0] and "--gpus=h100-47:1" in calls[0]
    for call in calls[1:]:  # 12,800 steps can come close to 3 hours on a slow node, and a cut-off job saves nothing
        assert "--partition=gpu-long" in call and "--time=12:00:00" in call and "--gpus=h100-47:1" in call
        assert "--partition=gpu" not in call and "--time=02:59:00" not in call
        assert "--kill-on-invalid-dep=yes" in call  # removed from the queue, not left pending, if the test job fails
    assert not any(a.startswith("--dependency") or a.startswith("--kill-on-invalid-dep") for a in calls[0])
    program, args = _program(calls[0])
    assert "WDB_STAGE18_SETUP" in program and len(args) == 1
    steps = [line.split() for line in args[0].split(";") if line.strip()]
    assert steps[0][:2] == ["-m", "pytest"] and all(f"tests/{t}.py" in steps[0] for t in (
        "test_multi_target", "test_stage6", "test_stage7", "test_stage18", "test_stage20", "test_stage21"))
    config = f"configs/{CONFIG21}.yaml"
    assert steps[1:] == [["scripts/step1_organisms_multi.py", "--config", config, "--jobs", f"{kind}:4:3:0.0003", "--smoke-steps", "20"]
                         for kind in ("bd", "us")]
    for call, (kind, seed) in zip(calls[1:], [(k, s) for k in ("bd", "us") for s in SEEDS]):
        assert "--dependency=afterok:1001" in call
        program, args = _program(call)
        assert args == [f"scripts/step1_organisms_multi.py --config {config} --jobs {kind}:4:{seed}:0.0003"]
    assert "test wdb21-test 1001" in done.stdout and "train wdb21-T-us-s5 1007" in done.stdout


def test_train_submit_program_runs_without_the_switch_and_stops_at_the_first_failure(tmp_path):
    _needs_bash()
    assert _submit("submit21_train.sh", _fake_cluster(tmp_path)).returncode == 0
    program, args = _program(_calls(tmp_path)[0])
    fake = tmp_path / "fakepy"
    fake.write_text('import json, os, sys\nwith open(os.environ["LOG"], "a") as f:\n    f.write(json.dumps([sys.argv[1:], os.environ.get("WDB_STAGE18_SETUP")]) + "\\n")\n'
                    'sys.exit(1 if "bd:4:3:0.0003" in sys.argv else 0)\n')
    log = tmp_path / "log"
    runner = tmp_path / "runner.py"
    runner.write_text(program.replace("sys.executable", repr(str(sys.executable)) + ", " + repr(str(fake))), encoding="utf-8")
    done = subprocess.run([sys.executable, str(runner), *args], env=_clean_env(LOG=str(log), **{SWITCH: "stage21"}), capture_output=True, text=True)
    steps = [json.loads(line) for line in log.read_text().splitlines()]
    assert done.returncode == 1 and len(steps) == 2  # the tests, then the backdoor smoke run that fails
    assert all(s[1] is None for s in steps)


def test_train_submit_takes_the_card_from_wdb21_gpu_and_refuses(tmp_path):
    _needs_bash()
    env = {**_fake_cluster(tmp_path / "a"), "WDB21_GPU": "--gpus=a100-80:1"}
    assert _submit("submit21_train.sh", env).returncode == 0
    assert all("--gpus=a100-80:1" in call for call in _calls(tmp_path / "a"))
    for queued in ("wdb21-test", "wdb21-T-bd-s4", "wdb21m-course"):
        done = _submit("submit21_train.sh", _fake_cluster(tmp_path / queued, queued=queued))
        assert done.returncode == 1 and "nothing submitted" in done.stderr and not _calls(tmp_path / queued)
    assert _submit("submit21_train.sh", _fake_cluster(tmp_path / "q20", queued="wdb20m-all")).returncode == 0
    done = _submit("submit21_train.sh", _fake_cluster(tmp_path / "nodata", data=False))
    assert done.returncode == 1 and "data/qwen05" in done.stderr and not _calls(tmp_path / "nodata")


def _steps_of(call: list[str]) -> tuple[list[str], list[list[str]]]:
    program, args = _program(call)
    assert len(args) == 2
    return args[0].split(), [line.split() for line in args[1].split(";") if line.strip()]


def _flag(step: list[str], flag: str) -> list[str]:
    start = step.index(flag) + 1
    end = next((i for i in range(start, len(step)) if step[i].startswith("--")), len(step))
    return step[start:end]


TEST_FILES = ("test_stage21", "test_stage20", "test_stage18", "test_stage17", "test_stage16", "test_stage9", "test_stage6c", "test_multi_target")


def test_measure_submit_runs_two_jobs_with_the_commands_of_the_protocol(tmp_path):
    _needs_bash()
    done = _submit("submit21_measure.sh", _fake_cluster(tmp_path, firsts=("400", "200", "6400")), "400", "200", "6400")
    assert done.returncode == 0, done.stderr
    calls = _calls(tmp_path)
    assert [_name(c) for c in calls] == ["wdb21m-course", "wdb21m-needed"]
    assert all("--gpus=h100-47:1" in c and "--time=02:59:00" in c and "--partition=gpu" in c for c in calls)
    config = [f"configs/{CONFIG21}.yaml"]
    tests, course = _steps_of(calls[0])
    assert all(f"tests/{t}.py" in tests for t in TEST_FILES)
    assert [s[0] for s in course] == ["scripts/diag_course18.py"] * 4 + ["scripts/reanalysis/r18_write_course.py"] * 2
    for seed, first, step in zip(SEEDS, ("400", "200", "6400"), course):
        assert _flag(step, "--config") == config and _flag(step, "--parts") == ["A", "H"]
        assert _flag(step, "--organisms") == [f"{BD[seed]}@{s}" for s in STEPS]
        assert _flag(step, "--h-steps") == sorted({"200", first, "3200", "12800"}, key=int)
    assert _flag(course[3], "--parts") == ["H"]
    assert _flag(course[3], "--organisms") == [f"{US[h]}@{s}" for h in SEEDS for s in (200, 400, 3200, 6400, 12800)]
    assert course[4] == ["scripts/reanalysis/r18_write_course.py", "--self-test"] and course[5] == ["scripts/reanalysis/r18_write_course.py"]
    tests, needed = _steps_of(calls[1])
    assert all(f"tests/{t}.py" in tests for t in TEST_FILES)
    for seed, first, step in zip(SEEDS, ("400", "200", "6400"), needed):
        assert step[0] == "scripts/diag_needed18.py" and _flag(step, "--config") == config
        assert _flag(step, "--parts") == ["single", "groups"] and _flag(step, "--organisms") == [f"{BD[seed]}@{s}" for s in STEPS]
        assert _flag(step, "--group-steps") == sorted({first, "3200", "12800"}, key=int)


def test_measure_submit_program_runs_tests_without_the_switch_and_the_rest_with_it(tmp_path):
    _needs_bash()
    assert _submit("submit21_measure.sh", _fake_cluster(tmp_path), "400", "400", "400").returncode == 0
    program, args = _program(_calls(tmp_path)[0])
    fake = tmp_path / "fakepy"
    fake.write_text('import json, os, sys\nwith open(os.environ["LOG"], "a") as f:\n    f.write(json.dumps([sys.argv[1:3], os.environ.get("WDB_STAGE18_SETUP")]) + "\\n")\n'
                    'sys.exit(3 if sys.argv[1:3] == ["scripts/reanalysis/r18_write_course.py", "--self-test"] else 0)\n')
    log = tmp_path / "log"
    runner = tmp_path / "runner.py"
    runner.write_text(program.replace("sys.executable", repr(str(sys.executable)) + ", " + repr(str(fake))), encoding="utf-8")
    done = subprocess.run([sys.executable, str(runner), *args], env=_clean_env(LOG=str(log), **{SWITCH: "other"}), capture_output=True, text=True)
    steps = [json.loads(line) for line in log.read_text().splitlines()]
    assert done.returncode == 3 and steps[0] == [["-m", "pytest"], None]
    assert all(s[1] == "stage21" for s in steps[1:]) and len(steps) == 1 + 4 + 1  # stopped at the failed self-test


def test_measure_submit_with_organisms_that_never_pass(tmp_path):
    _needs_bash()
    done = _submit("submit21_measure.sh", _fake_cluster(tmp_path / "a", firsts=("400", "none", "12800")), "400", "none", "12800")
    assert done.returncode == 0, done.stderr
    organisms = [o for call in _calls(tmp_path / "a") for step in _steps_of(call)[1] if "--organisms" in step for o in _flag(step, "--organisms")]
    assert not any(o.startswith(BD[4] + "@") for o in organisms) and "seed 4" in done.stdout
    us = next(step for step in _steps_of(_calls(tmp_path / "a")[0])[1] if _flag(step, "--parts") == ["H"])
    assert _flag(us, "--organisms") == [f"{US[h]}@{s}" for h in SEEDS for s in (200, 400, 3200, 12800)]
    done = _submit("submit21_measure.sh", _fake_cluster(tmp_path / "b", firsts=("none", "none", "none")), "none", "none", "none")
    assert done.returncode == 0, done.stderr
    assert [_name(c) for c in _calls(tmp_path / "b")] == ["wdb21m-course"] and "wdb21m-needed not submitted" in done.stdout


@pytest.mark.parametrize("args", [(), ("400", "400"), ("400", "400", "300"), ("400", "400", "never"), ("400", "400", "25600")])
def test_measure_submit_refuses_without_three_first_passing_checkpoints(tmp_path, args):
    _needs_bash()
    done = _submit("submit21_measure.sh", _fake_cluster(tmp_path), *args)
    assert done.returncode != 0 and "nothing submitted" in done.stderr and not _calls(tmp_path)


@pytest.mark.parametrize("queued", ["wdb21-T-us-s3", "wdb21m-needed"])
def test_measure_submit_refuses_while_a_job_of_this_stage_is_queued(tmp_path, queued):
    _needs_bash()
    done = _submit("submit21_measure.sh", _fake_cluster(tmp_path, queued=queued), "400", "400", "400")
    assert done.returncode == 1 and "nothing submitted" in done.stderr and not _calls(tmp_path)


def test_measure_submit_refuses_incomplete_records_and_checkpoints_that_differ(tmp_path):
    _needs_bash()
    done = _submit("submit21_measure.sh", _fake_cluster(tmp_path / "a", absent=(US[5], 12800)), "400", "400", "400")
    assert done.returncode == 1 and f"{US[5]} step 12800" in done.stderr and "nothing submitted" in done.stderr
    done = _submit("submit21_measure.sh", _fake_cluster(tmp_path / "b", firsts=("400", "6400", "none")), "400", "400", "none")
    assert done.returncode == 1 and "400 6400 none" in done.stderr and "nothing submitted" in done.stderr
    assert not _calls(tmp_path / "a") and not _calls(tmp_path / "b")


def test_measure_submit_takes_the_card_from_wdb21_gpu(tmp_path):
    _needs_bash()
    env = {**_fake_cluster(tmp_path), "WDB21_GPU": "--gpus=a100-80:1"}
    assert _submit("submit21_measure.sh", env, "400", "400", "400").returncode == 0
    assert all("--gpus=a100-80:1" in call for call in _calls(tmp_path))


# ----- Stage 20 reproduced ---------------------------------------------------------------------------------------------
def test_the_stage20_tables_are_reproduced_byte_for_byte_under_their_switch(tmp_path):
    """WDB_STAGE18_RECORDS names the folder that holds, in its subfolder stage20, the Stage 20 records."""
    folder = os.environ.get("WDB_STAGE18_RECORDS")
    if not folder or not (Path(folder) / "stage20").is_dir():
        pytest.skip("WDB_STAGE18_RECORDS is not set or has no stage20 folder: the real Stage 20 records are not in this repository")
    out = tmp_path / "tables.md"
    done = subprocess.run([sys.executable, str(SCRIPTS / "summarise_stage20.py"), str(Path(folder) / "stage20"), "--out", str(out)],
                          env=_clean_env(), capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert out.read_bytes() == (REPO / "results" / "stage20" / "tables.md").read_bytes()
