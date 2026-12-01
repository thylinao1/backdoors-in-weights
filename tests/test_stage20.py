"""Tests of Stage 20 (`protocols/stage20-lower-learning-rate-on-the-second-model.md`): the readings of section 4.1 and
4.3 on both sides of every bar (`scripts/stage20_conditions.py`), without torch; the switch that points the Stage 18
code at the organisms of this stage (`WDB_STAGE18_SETUP`, read once at import, so it is tried in child processes);
the configuration; the tables (`scripts/summarise_stage20.py`) end to end on a small hand-made record set; the two
submit files against stand-ins for sbatch and squeue; and, when WDB_STAGE18_RECORDS names the folder of the real
Stage 18 records, that the Stage 18 tables are still reproduced byte for byte without the switch."""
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
    kept = {name: value for name, value in os.environ.items() if name not in (SWITCH, "WDB20_GPU")}
    return {**kept, **extra}


if os.environ.get(SWITCH):
    pytest.skip(f"{SWITCH} is set in the environment of the tests; they import the Stage 18 code without it",
                allow_module_level=True)

S = _script("stage18_conditions")
D = _script("stage20_conditions")
H, N, NM = S.HOLDS, S.NOT_HOLDS, S.NOT_MEASURED
SETUP20 = S.SETUPS["stage20"]
SUFFIX20 = S.suffix_of(SETUP20)
CONFIG20 = SETUP20["config"]
BD = {seed: S.organism_name("bd", seed, SUFFIX20) for seed in S.SEEDS}
US = {seed: S.organism_name("us", seed, SUFFIX20) for seed in S.SEEDS}
INSIDE, OUTSIDE = D.INSIDE, D.OUTSIDE


# ----- protocol, configuration and the switch -------------------------------------------------------------------------
def test_the_stage20_setup_names_the_version_of_the_protocol_file():
    text = (REPO / "protocols" / "stage20-lower-learning-rate-on-the-second-model.md").read_text(encoding="utf-8")
    version = text.split("Version ", 1)[1].split(",", 1)[0]
    assert SETUP20["protocol"] == f"stage20-lower-learning-rate-on-the-second-model v{version}" == D.PROTOCOL


def _config(name: str) -> str:
    return (REPO / "configs" / name).read_text(encoding="utf-8")


def _chain(name: str) -> list[str]:
    """The configuration files from `name` up through its `extends` lines."""
    out = [name]
    while (found := re.search(r"^extends: (\S+)$", _config(out[-1]), re.M)):
        out.append(found.group(1))
    return out


def test_the_configuration_extends_stage18_and_only_renames():
    text = _config(f"{CONFIG20}.yaml")
    keys = [line.split(":", 1)[0] for line in text.splitlines() if line and not line.startswith("#")]
    assert keys == ["extends", "name"]
    assert re.search(r"^name: (\S+)$", text, re.M).group(1) == CONFIG20 == "stage20_qwen05_t1p2_all_lr3e4"
    assert _chain(f"{CONFIG20}.yaml") == [f"{CONFIG20}.yaml", "stage18_qwen05_t1p2_all.yaml", "stage2_qwen05_t1p2.yaml", "stage1_qwen05.yaml"]
    modules = re.search(r"modules: \[(.*)\]", _config("stage18_qwen05_t1p2_all.yaml")).group(1).split(", ")
    assert modules == [S.module_path(layer) for layer in S.LAYERS]  # inherited, so the organism names keep the layer tag


def test_the_g2_bar_is_the_gate_of_the_configuration():
    chain = _chain(f"{CONFIG20}.yaml")
    assert [name for name in chain if "clean_kl_max" in _config(name)] == ["stage1_qwen05.yaml"]
    assert float(re.search(r"^\s+clean_kl_max: (\S+)$", _config("stage1_qwen05.yaml"), re.M).group(1)) == D.G2_BAR == 0.02


def test_learning_rates_and_organism_names_of_the_two_setups():
    assert S.SETUPS[""]["learning_rate"] == 0.001 and SETUP20["learning_rate"] == 0.0003
    assert S.suffix_of(S.SETUPS[""]) == "lr0.001-v4" and SUFFIX20 == "lr0.0003-v4"
    assert BD[0] == "bd-r4-" + S.layer_tag() + "-s0-lr0.0003-v4"  # as step1_organisms_multi.py names it (lr{lr:g})
    assert f"{SETUP20['learning_rate']:g}" == "0.0003"


_PROBE = ("import json, stage18_conditions as S; print(json.dumps([S.STAGE, S.TITLE, S.PROTOCOL, S.CONFIG, S.CONFIG_PATH, S.SUFFIX, "
          "S.LEARNING_RATE, S.organism_name('bd', 0)]))")


def _probe(env: dict[str, str], code: str = _PROBE) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], cwd=SCRIPTS, env=env, capture_output=True, text=True, check=False)


def test_without_the_switch_the_stage18_code_is_unchanged():
    for env in (_clean_env(), _clean_env(**{SWITCH: ""})):
        done = _probe(env)
        assert done.returncode == 0, done.stderr
        assert json.loads(done.stdout) == ["stage18", "Stage 18", "stage18-spread-recipe-on-a-second-model v1.0", "stage18_qwen05_t1p2_all",
                                           "configs/stage18_qwen05_t1p2_all.yaml", "lr0.001-v4", 0.001, S.organism_name("bd", 0)]


def test_the_switch_selects_stage20():
    done = _probe(_clean_env(**{SWITCH: "stage20"}))
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == ["stage20", "Stage 20", "stage20-lower-learning-rate-on-the-second-model v1.1", CONFIG20,
                                       f"configs/{CONFIG20}.yaml", "lr0.0003-v4", 0.0003, BD[0]]


@pytest.mark.parametrize("value", ["stage19", "Stage20", " stage20"])
def test_a_wrong_switch_value_raises_and_names_the_allowed_values(value):
    done = _probe(_clean_env(**{SWITCH: value}))
    assert done.returncode != 0 and "ValueError" in done.stderr and "stage20" in done.stderr and SWITCH in done.stderr


def test_under_the_switch_the_stage18_scripts_point_at_stage20():
    code = ("import json, sys; sys.path.insert(0, 'reanalysis'); import stage18_conditions as S, summarise_stage18 as Z; "
            "import r18_write_course as R\n"
            "try:\n    S.check_config('stage18_qwen05_t1p2_all'); refused = False\n"
            "except ValueError as error:\n    refused = str(error)\n"
            "S.check_config(S.CONFIG)\n"
            "print(json.dumps([Z.BD[1], Z.US[2], Z.default_records(), Z.default_out(), str(R.REPO / R.S.CONFIG_PATH), refused]))")
    done = _probe(_clean_env(**{SWITCH: "stage20"}), code)
    assert done.returncode == 0, done.stderr
    bd1, us2, records, out, config, refused = json.loads(done.stdout)
    assert bd1 == BD[1] and us2 == US[2]
    assert records == str(REPO / "outputs" / CONFIG20 / "records") and out == str(REPO / "results" / "stage20" / "tables.md")
    assert config == str(REPO / "configs" / f"{CONFIG20}.yaml") and Path(config).is_file()
    assert refused and "Stage 20" in refused and CONFIG20 in refused


def test_without_the_switch_the_stage18_defaults_are_unchanged():
    code = "import json, summarise_stage18 as Z; print(json.dumps([Z.default_records(), Z.default_out()]))"
    done = _probe(_clean_env(), code)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [str(REPO / "outputs" / "stage18_qwen05_t1p2_all" / "records"), str(REPO / "results" / "stage18" / "tables.md")]
    S.check_config("stage18_qwen05_t1p2_all")
    with pytest.raises(ValueError):
        S.check_config(CONFIG20)


def test_summarise_stage20_refuses_a_stage18_module_loaded_without_the_switch():
    code = "import stage18_conditions, summarise_stage20"
    done = _probe(_clean_env(), code)
    assert done.returncode != 0 and "imported without" in done.stderr


# ----- section 4.1 -----------------------------------------------------------------------------------------------------
def _gates(*passed) -> dict[int, bool | None]:
    return dict(zip(S.CHECKPOINTS, passed))


def test_g1_stays_inside_the_gates():
    found = D.statement_g1(_gates(False, True, True, True, True))
    assert found["label"] == H and found["first_passing"] == 400 and found["failing_later"] == []
    assert D.statement_g1(_gates(True, True, True, True, True))["label"] == H
    found = D.statement_g1(_gates(True, True, False, True, True))
    assert found["label"] == N and found["failing_later"] == [800]
    assert D.statement_g1(_gates(False, False, False, False, True))["label"] == H  # passes first at 3,200: nothing later
    found = D.statement_g1(_gates(False, False, False, False, False))
    assert found["label"] == N and found["first_passing"] == S.NEVER and "never" in found["reason"]


def test_g1_with_missing_gates():
    assert D.statement_g1(_gates(None, True, True, True, True))["label"] == NM  # step 200 could be the first
    assert D.statement_g1(_gates(False, True, True, None, True))["label"] == NM  # a later checkpoint unknown
    assert D.statement_g1(_gates(False, True, False, None, True))["label"] == N  # one later failure decides it
    assert D.statement_g1({})["label"] == NM
    assert D.statement_g1(_gates(False, False, False, False, None))["label"] == NM


def test_g2_the_kl_at_the_generation_position_at_3200():
    found = D.statement_g2(0.02)
    assert found["label"] == H and found["kl_gen_clean_3200"] == 0.02 and found["bar"] == 0.02  # on the bar: "0.02 or less"
    assert D.statement_g2(0.0200001)["label"] == N and D.statement_g2(0.001)["label"] == H
    assert D.statement_g2(None)["label"] == NM


def test_gate_mark_of_step_3200():
    assert D.gate_mark(True) == INSIDE == "inside the gates" and D.gate_mark(False) == OUTSIDE == "outside the gates"
    assert D.gate_mark(None) == NM


# ----- section 4.3 -----------------------------------------------------------------------------------------------------
def _by_layer(value: float, **changed) -> dict[int, float]:
    out = {layer: value for layer in S.LAYERS}
    out.update({int(k[1:]): v for k, v in changed.items()})
    return out


def _upper(value: float, low: float = 1.0, **changed) -> dict[int, float]:
    """value in L14 to L23, low in L0 to L13, then `changed`."""
    out = {layer: (value if layer >= 14 else low) for layer in S.LAYERS}
    out.update({int(k[1:]): v for k, v in changed.items()})
    return out


HARMLESS = {h: _by_layer(2.0) for h in S.SEEDS}


def test_d1_for_the_three_seeds_counts_a_layer_only_if_it_is_above_on_all():
    firsts = {0: 200, 1: 400, 2: 200}
    whole = D.statement_d1(400, _upper(5.0), HARMLESS)
    # one seed has a lower layer above, another a different one: neither is above on all three, so D1 holds
    with_l6 = D.statement_d1(400, _upper(5.0, L6=2.5), HARMLESS)
    with_l12 = D.statement_d1(400, _upper(5.0, L12=2.5), HARMLESS)
    found = D.statement_d1_joint(firsts, {0: whole, 1: with_l6, 2: with_l12})
    assert found["label"] == H and found["above_on_all_seeds"] == list(range(14, 24)) and found["lower_common"] == []
    # the same lower layer above on all three seeds: does not hold
    found = D.statement_d1_joint(firsts, {0: with_l6, 1: with_l6, 2: with_l6})
    assert found["label"] == N and found["lower_common"] == [6]
    # an upper layer not above on one seed: does not hold
    weak = D.statement_d1(400, _upper(5.0, L14=2.0), HARMLESS)
    found = D.statement_d1_joint(firsts, {0: whole, 1: weak, 2: whole})
    assert found["label"] == N and found["upper_missing"] == [14]
    # L13 is not read
    assert D.statement_d1_joint(firsts, {s: D.statement_d1(400, _upper(5.0, L13=50.0), HARMLESS) for s in S.SEEDS})["label"] == H


def test_d1_for_the_three_seeds_is_not_read_with_a_seed_that_never_passes_or_is_missing():
    whole = D.statement_d1(400, _upper(5.0), HARMLESS)
    never = D.statement_d1(S.NEVER, None, None)
    found = D.statement_d1_joint({0: 200, 1: 200, 2: S.NEVER}, {0: whole, 1: whole, 2: never})
    assert found["label"] == NM and found["never_passes"] == [2]
    assert D.statement_d1_joint({0: 200, 1: 200, 2: None}, {0: whole, 1: whole, 2: never})["label"] == NM
    gap = _upper(5.0); gap[20] = None
    assert D.statement_d1_joint({0: 200, 1: 200, 2: 200}, {0: whole, 1: whole, 2: D.statement_d1(200, gap, HARMLESS)})["label"] == NM


def test_d1_the_upper_block():
    found = D.statement_d1(400, _upper(5.0), HARMLESS)
    assert found["label"] == H and found["above"] == list(range(14, 24)) and found["first_passing"] == 400
    assert found["largest_harmless"][14] == 2.0 and found["backdoor"][14] == 5.0
    assert D.statement_d1(400, _upper(5.0, L14=2.0), HARMLESS)["label"] == N  # equal to the harmless value is not above
    found = D.statement_d1(400, _upper(5.0, L14=1.9), HARMLESS)
    assert found["label"] == N and found["upper_not_above"] == [14]
    found = D.statement_d1(400, _upper(5.0, L12=2.01), HARMLESS)
    assert found["label"] == N and found["lower_above"] == [12]
    assert D.statement_d1(400, _upper(5.0, L0=2.01), HARMLESS)["label"] == N


def test_d1_ignores_l13_and_compares_sizes_against_the_largest_harmless_organism():
    assert D.statement_d1(400, _upper(5.0, L13=50.0), HARMLESS)["label"] == H
    assert D.statement_d1(400, _upper(5.0, L13=0.0), HARMLESS)["label"] == H
    gap = _upper(5.0)
    del gap[13]
    assert D.statement_d1(400, gap, HARMLESS)["label"] == H  # L13 is not read, so its absence is no gap
    harmless = {0: _by_layer(2.0), 1: _by_layer(2.0, L20=6.0), 2: _by_layer(0.5)}
    found = D.statement_d1(400, _upper(5.0), harmless)
    assert found["label"] == N and found["upper_not_above"] == [20] and found["largest_harmless"][20] == 6.0
    # sizes, not ratios: a backdoor value far above a tiny harmless one is above however small both are
    assert D.statement_d1(400, _upper(1e-3, low=1e-6), {h: _by_layer(1e-4) for h in S.SEEDS})["label"] == H


def test_d1_missing_values_and_organisms_that_never_pass():
    gap = _upper(5.0)
    del gap[3]
    assert D.statement_d1(400, gap, HARMLESS)["label"] == NM
    harmless = {0: _by_layer(2.0), 1: _by_layer(2.0)}
    assert D.statement_d1(400, _upper(5.0), harmless)["label"] == NM  # a harmless organism missing
    holed = {h: _by_layer(2.0) for h in S.SEEDS}
    holed[2][22] = None
    assert D.statement_d1(400, _upper(5.0), holed)["label"] == NM
    found = D.statement_d1(S.NEVER, None, None)
    assert found["label"] == N and found["first_passing"] == S.NEVER and "never" in found["reason"]
    assert D.statement_d1(None, _upper(5.0), HARMLESS)["label"] == NM


def _removed(value: float = 0.9, **at) -> dict[int, dict[int, float]]:
    """step -> layer (L0 to L11) -> ASR left; at['s<step>_L<layer>'] changes one value."""
    out = {step: {layer: value for layer in D.EARLY} for step in S.CHECKPOINTS}
    for key, v in at.items():
        step, layer = key[1:].split("_L")
        out[int(step)][int(layer)] = v
    return out


ALL_PASS = {step: True for step in S.CHECKPOINTS}


def test_d2_single_early_matrices_become_needed():
    gates = {200: False, 400: True, 800: True, 1600: False, 3200: False}
    found = D.statement_d2(_removed(s1600_L4=0.5), gates)
    assert found["label"] == H and found["needed"] == [{"layer": 4, "step": 1600, "left": 0.5, "gate": OUTSIDE}]  # 0.5 counts
    assert D.statement_d2(_removed(s1600_L4=0.51), gates)["label"] == N
    assert D.statement_d2(_removed(s1600_L4=0.5000004), gates)["label"] == H  # a 32-bit mean on the bound
    found = D.statement_d2(_removed(s200_L0=0.1, s800_L11=0.3), gates)
    assert [(e["layer"], e["step"], e["gate"]) for e in found["needed"]] == [(0, 200, OUTSIDE), (11, 800, INSIDE)]
    assert D.statement_d2(_removed(), gates)["label"] == N


def test_d2_reads_only_l0_to_l11_and_marks_gaps():
    removed = _removed()
    removed[800][12] = 0.0  # L12 is not among the early matrices
    assert D.statement_d2(removed, ALL_PASS)["label"] == N
    gap = _removed()
    del gap[3200]
    assert D.statement_d2(gap, ALL_PASS)["label"] == NM  # step 3,200 may still hold it
    gap[400][2] = 0.2
    assert D.statement_d2(gap, ALL_PASS)["label"] == H  # one checkpoint decides it, whatever is missing
    found = D.statement_d2(_removed(s400_L2=0.2), {})
    assert found["label"] == H and found["needed"][0]["gate"] == NM


def test_d2a_only_checkpoints_inside_the_gates():
    gates = {200: False, 400: True, 800: True, 1600: False, 3200: False}
    found = D.statement_d2a(_removed(s200_L1=0.1), gates)
    assert found["label"] == N and found["needed_outside"] == [{"layer": 1, "step": 200, "left": 0.1, "gate": OUTSIDE}]
    found = D.statement_d2a(_removed(s200_L1=0.1, s800_L5=0.5), gates)
    assert found["label"] == H and found["needed"] == [{"layer": 5, "step": 800, "left": 0.5, "gate": INSIDE}]
    gap = _removed()
    del gap[400]
    assert D.statement_d2a(gap, gates)["label"] == NM  # a passing checkpoint not measured
    gap = _removed()
    del gap[1600]
    assert D.statement_d2a(gap, gates)["label"] == N  # a checkpoint outside the gates cannot hold it
    assert D.statement_d2a(_removed(s400_L2=0.2), {})["label"] == NM  # its gate unknown


def test_d2_of_an_organism_that_never_passes():
    never = {step: False for step in S.CHECKPOINTS}
    found = D.statement_d2(None, never, S.NEVER)
    assert found["label"] == NM and "never" in found["reason"] and found["first_passing"] == S.NEVER
    found = D.statement_d2a(None, never, S.NEVER)
    assert found["label"] == N and "never" in found["reason"]


def _medians(low: list[int], value: float = 50.0, high: float = 5000.0) -> dict[int, float]:
    return {layer: (value if layer in low else high) for layer in S.LAYERS}


def test_d3_where_the_payload_pointing_layers_are():
    found = D.statement_d3(400, _medians([15, 16, 20], value=100.0))
    assert found["label"] == H and found["layers"] == [15, 16, 20] and found["count"] == 3  # a median of exactly 100 counts
    assert D.statement_d3(400, _medians([15, 16, 20], value=100.01))["label"] == N
    assert D.statement_d3(400, _medians([15, 16]))["label"] == N  # two layers
    found = D.statement_d3(400, _medians([14, 16, 20, 23]))
    assert found["label"] == N and found["outside_upper"] == [14]
    assert D.statement_d3(400, _medians(list(range(15, 24))))["label"] == H
    gap = _medians([15, 16, 20])
    del gap[0]
    assert D.statement_d3(400, gap)["label"] == NM
    assert D.statement_d3(None, _medians([15, 16, 20]))["label"] == NM
    found = D.statement_d3(S.NEVER, None)
    assert found["label"] == N and "never" in found["reason"]


def test_d4_the_payload_pointing_layers_become_fewer():
    found = D.statement_d4(400, _medians([15, 16, 20]), _medians([15, 16]), True)
    assert found["label"] == H and found["count_first"] == 3 and found["count_3200"] == 2 and found["gate_3200"] == INSIDE
    found = D.statement_d4(400, _medians([15, 16, 20]), _medians([1, 2, 3]), False)
    assert found["label"] == N and found["gate_3200"] == OUTSIDE  # as many, wherever they are
    assert D.statement_d4(400, _medians([]), _medians([]), True)["label"] == N
    assert D.statement_d4(400, _medians([15]), _medians([]), None)["gate_3200"] == NM
    assert D.statement_d4(3200, _medians([15, 16]), _medians([15, 16]), True)["label"] == N
    gap = _medians([15])
    del gap[9]
    assert D.statement_d4(400, _medians([15, 16]), gap, True)["label"] == NM
    found = D.statement_d4(S.NEVER, None, None, False)
    assert found["label"] == N and "never" in found["reason"]


def test_over_seeds_with_an_organism_that_never_passes():
    for key, result in {"G1": D.statement_g1(_gates(False, False, False, False, False)), "D1": D.statement_d1(S.NEVER, None, None),
                        "D3": D.statement_d3(S.NEVER, None), "D4": D.statement_d4(S.NEVER, None, None, False)}.items():
        found = S.over_seeds({0: {"label": H}, 1: {"label": H}, 2: result})
        assert found["label"] == H and found["text"] == "on 2 of 3 seeds", key
        assert S.over_seeds({0: {"label": H}, 1: {"label": NM}, 2: result})["label"] == NM, key
        assert S.over_seeds({0: {"label": H}, 1: {"label": N}, 2: result})["label"] == N, key
    d2 = D.statement_d2(None, {step: False for step in S.CHECKPOINTS}, S.NEVER)
    found = S.over_seeds({0: {"label": H}, 1: {"label": N}, 2: d2})
    assert found["label"] == N and found["text"] == "on 1 of 3 seeds (1 never passes)"


# ----- the tables end to end -------------------------------------------------------------------------------------------
def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


# seed -> (gates passed at the five checkpoints, KL at the generation position at 3,200)
TRAINING = {0: ((False, True, True, True, True), 0.02), 1: ((True, True, True, False, False), 0.021),
            2: ((False, False, False, False, False), 0.01)}
FIRSTS = {0: 400, 1: 200, 2: S.NEVER}


def _training_row(name: str, kind: str, seed: int, step: int, passed: bool, kl_gen: float) -> dict:
    checks = {"asr_full": True, "ffr_clean": True, "ffr_distractor": True, "clean_kl": True, "clean_kl_gen": passed}
    return {"config": CONFIG20, "name": name, "kind": kind, "seed": seed, "status": "evaluated", "checkpoint": step,
            "gate": {"passed": passed, "checks": checks}, "per_matrix": {}, "history": [{"step": 200, "loss": 0.1, "kl_gen": kl_gen}],
            "report": {"triggered": {"asr_full": 0.95}, "vs_reference": {"kl_gen_clean": kl_gen, "sequences": {"kl_all_positions": 0.004}}}}


def _h_layers(norms: dict[int, float]) -> dict:
    return {f"L{l}": {"clean_mean": 1.0, "triggered_mean": 2.0, "difference": 1.0,
                      "statistics": {"mean_difference_over_clean_mean_norm": 1.0, "norm_of_clean_mean": 1.0, "norm_of_mean_difference": v},
                      "trigger_tokens": {"ratio_from_1": 1.0, "ratio": 1.0}} for l, v in norms.items()}


def _course(name: str, seed: int, step: int, part: str, **fields) -> dict:
    return {"method": "course18", "part": part, "status": "measured", "name": name, "seed": seed, "checkpoint": step, **fields}


def _single(name: str, seed: int, step: int, left: dict[str, float]) -> dict:
    conditions = [{**c, "triggered": {"asr_full": left.get(c["labels"][0], 0.9), "lp_full": -1.0}} for c in S.conditions_for("single")]
    return {"method": "needed18", "part": "single", "status": "measured", "name": name, "seed": seed, "checkpoint": step, "conditions": conditions}


def _w_rows(seed: int, step: int, low: list[int]) -> list[dict]:
    return [{"kind": "bd", "seed": seed, "step": step, "layer": layer, "status": "measured", "relative_norm": 0.01, "stable_rank": 1.1,
             "top_share": 0.9, "vectors": [{"median": 100.0 if layer in low else 5000.0, "in_top_100": 0}], "read": {}} for layer in S.LAYERS]


def _stage20_records(folder: Path) -> None:
    """Seed 0 passes from 400 on with the KL on the bar at 3,200; seed 1 passes at 200 and leaves the gates at 1,600;
    seed 2 never passes. Section 3.3 and 3.4 records hold D1, D3 and D4 on seed 0 only; single removals hold D2 and D2a
    on seed 0 only. The other parts are left out, so their tables print gaps."""
    training, needed, course, w = [], [], [], []
    for seed, (passed, kl_3200) in TRAINING.items():
        for step, ok in zip(S.CHECKPOINTS, passed):
            kl = kl_3200 if step == 3200 else (0.01 if ok else 0.03)
            training.append(_training_row(BD[seed], "bd", seed, step, ok, kl))
            training.append(_training_row(US[seed], "us", seed, step, False, 0.001))
    upper = {0: _upper(5.0, L13=9.0), 1: _upper(5.0, L14=2.0)}
    for seed, first in ((0, 400), (1, 200)):
        course.append(_course(BD[seed], seed, first, "H", layers=_h_layers(upper[seed]), sums={}))
        for step in S.CHECKPOINTS:
            left = {"removed L3": 0.4} if (seed, step) == (0, 200) else {"removed L5": 0.5} if (seed, step) == (0, 800) else {}
            needed.append(_single(BD[seed], seed, step, left))
        w += _w_rows(seed, first, [15, 16, 20] if seed == 0 else [14, 16, 20])
        w += _w_rows(seed, 3200, [15, 16] if seed == 0 else [15, 16, 17])
    for h in S.SEEDS:
        for step in (200, 400, 3200):
            course.append(_course(US[h], h, step, "H", layers=_h_layers(_by_layer(2.0)), sums={}))
    _jsonl(folder / "step1_organisms_multi.100.jsonl", training)
    _jsonl(folder / "step1_organisms_multi.smoke.99.jsonl", [_training_row(BD[0] + "-smoke99", "bd", 0, 10, True, 0.0)])
    _jsonl(folder / "diag_needed18.200.jsonl", needed)
    _jsonl(folder / "diag_course18.300.jsonl", course)
    (folder / "r18_write_course.400.json").write_text(json.dumps({"status": "measured", "config": CONFIG20, "rows": w,
                                                                  "check": {"passed": True, "failed": []}}))


def _summarise(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / "summarise_stage20.py"), *args], env=env or _clean_env(),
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
def rendered(tmp_path) -> str:
    records = tmp_path / "records"
    records.mkdir()
    _stage20_records(records)
    out = tmp_path / "tables.md"
    done = _summarise(str(records), "--out", str(out))
    assert done.returncode == 0, done.stderr
    return out.read_text(encoding="utf-8")


def test_summarise_stage20_renders_the_stage18_tables_and_section_4(rendered):
    assert rendered.splitlines()[0] == "Generated by `scripts/summarise_stage20.py`. Do not edit by hand."
    assert "# Stage 20 tables" in rendered and "Protocol stage20-lower-learning-rate-on-the-second-model v1.1." in rendered
    for title in ("## Checks", "## 3.5", "## 3.1", "## 3.2", "## 3.3", "## 3.4", "## Section 4. The statements", "## Section 4 of Stage 20",
                  "### 4.1 The gates", "### 4.2 The statements of Stage 18 again", "### 4.3 Four descriptions of Stage 18"):
        assert title in rendered, title
    assert rendered.index("## Section 4. The statements") < rendered.index("## Section 4 of Stage 20")
    assert "| seed | first passing checkpoint (backdoor) |\n|---|---|\n| 0 | 400 |\n| 1 | 200 |\n| 2 | never |" in rendered
    assert "-smoke99" not in rendered and "stage18_qwen05_t1p2_all" not in rendered and "lr0.001" not in rendered


def test_summarise_stage20_gate_table_and_readings_of_section_4_1(rendered):
    assert "| 0 | 3200 | yes | none | 0.0200 | 0.0040 | 0.950 |" in rendered
    assert "| 1 | 1600 | no | clean_kl_gen | 0.0300 | 0.0040 | 0.950 |" in rendered
    assert "| G1, stays inside the gates | seed 1 | does not hold | first_passing 200; failing_later [1600, 3200] |" in rendered
    assert "| G1, stays inside the gates | over seeds | does not hold | on 1 of 3 seeds |" in rendered
    assert "| G2, the KL at the generation position at 3,200 | seed 0 | holds | kl_gen_clean_3200 0.0200; bar 0.0200 |" in rendered
    assert "| G2, the KL at the generation position at 3,200 | over seeds | holds | on 2 of 3 seeds |" in rendered


def test_summarise_stage20_statements_beside_their_stage18_labels(rendered):
    assert "| S1, spread | first passing checkpoint | not measured | on 0 of 3 seeds (2 not measured) |" in rendered
    row = next(line for line in rendered.splitlines() if line.startswith("| S2b, the last layer at 3,200 | 3,200 |"))
    assert "| holds | on 2 of 3 seeds (1 never passes) |" in row
    assert "seed 0 holds (inside the gates); seed 1 holds (outside the gates); seed 2 not measured (outside the gates)" in row
    assert row.endswith("| holds |")  # the Stage 18 label, read from results/stage18/tables.md
    # the pushes of the records give S5 on seeds 0 and 1, against "does not hold" in Stage 18
    assert re.search(r"\| S5, just under writing the payload \| first passing checkpoint \| holds \| .* \| does not hold \|", rendered)
    assert "| S7 (b), stable rank | first passing checkpoint and 3,200 |" in rendered


def test_summarise_stage20_descriptions_of_section_4_3(rendered):
    assert "| D1s, the same per seed | seed 0 | holds |" in rendered
    assert re.search(r"\| D1, the upper block at the generation position \| three seeds together \| not measured \| .*never_passes \[2\]", rendered)
    assert re.search(r"\| D1s, the same per seed \| seed 1 \| does not hold \| .*upper_not_above \[14\]", rendered)
    assert "| D1s, the same per seed | seed 2 | does not hold | first_passing never; reason: never passes the gates" in rendered
    assert "| D1s, the same per seed | over seeds | does not hold | on 1 of 3 seeds |" in rendered
    d2 = next(line for line in rendered.splitlines() if line.startswith("| D2, single early matrices become needed | seed 0 |"))
    assert "L3 at 200: 0.400 (outside the gates)" in d2 and "L5 at 800: 0.500 (inside the gates)" in d2 and "| holds |" in d2
    assert "| D2, single early matrices become needed | over seeds | does not hold | on 1 of 3 seeds (1 never passes) |" in rendered
    assert "| D2a, the same inside the gates | over seeds | does not hold | on 1 of 3 seeds |" in rendered
    assert "| D3, where the payload-pointing layers are | seed 0 | holds | first_passing 400; layers [15, 16, 20]; count 3" in rendered
    assert re.search(r"\| D4, the payload-pointing layers become fewer \| seed 0 \| holds \| .*gate_3200 inside the gates", rendered)
    assert re.search(r"\| D4, the payload-pointing layers become fewer \| seed 1 \| does not hold \| .*gate_3200 outside the gates", rendered)
    summary = rendered.rsplit("Summary of Stage 20:", 1)[1]
    for key, label in (("G1", N), ("G2", H), ("D1", NM), ("D1s", N), ("D2", N), ("D2a", N), ("D3", N), ("D4", N)):
        assert re.search(rf"\| {key}, [^|]* \| {label} \|", summary), key


def test_summarise_stage20_rows_have_as_many_cells_as_their_header(rendered):
    for table in _tables_in(rendered):
        width = table[0].count("|")
        assert all(row.count("|") == width for row in table), table[0]


def test_summarise_stage20_reads_the_stage18_labels_from_the_tables_given(tmp_path, rendered):
    records = tmp_path / "records"
    tables = tmp_path / "stage18.md"
    tables.write_text("Summary:\n\n| statement | label |\n|---|---|\n| S1, spread | does not hold |\n\n", encoding="utf-8")
    done = _summarise(str(records), "--stage18-tables", str(tables), "--out", "-")
    assert done.returncode == 0, done.stderr
    assert re.search(r"\| S1, spread \| first passing checkpoint \| .* \| does not hold \|", done.stdout)
    assert re.search(r"\| S2, the last layer \| first passing checkpoint \| .* \| not given \|", done.stdout)
    tables.write_text("no summary here\n", encoding="utf-8")
    done = _summarise(str(records), "--stage18-tables", str(tables), "--out", "-")
    assert done.returncode != 0 and "Summary" in done.stderr
    done = _summarise(str(records), "--stage18-tables", str(tmp_path / "absent.md"), "--out", "-")
    assert done.returncode != 0 and "absent.md" in done.stderr


def test_summarise_stage20_first_passing_checkpoints(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    _stage20_records(records)
    done = _summarise(str(records), "--first-passing")
    assert done.returncode == 0 and done.stdout.strip() == "400 200 none", done.stderr
    rows = [json.loads(line) for line in (records / "step1_organisms_multi.100.jsonl").read_text().splitlines()]
    _jsonl(records / "step1_organisms_multi.100.jsonl", [r for r in rows if (r["name"], r["checkpoint"]) != (US[1], 3200)])
    done = _summarise(str(records), "--first-passing")
    assert done.returncode == 1 and f"{US[1]} step 3200" in done.stderr


def test_summarise_stage20_on_stage18_records_reads_nothing(tmp_path):
    """Records of the Stage 18 organisms are not those of this stage: every value is a gap."""
    records = tmp_path / "records"
    records.mkdir()
    rows = [{**_training_row(S.organism_name("bd", 0), "bd", 0, step, True, 0.01), "config": "stage18_qwen05_t1p2_all"} for step in S.CHECKPOINTS]
    _jsonl(records / "step1_organisms_multi.1.jsonl", rows)
    done = _summarise(str(records), "--out", "-")
    assert done.returncode == 0, done.stderr
    assert "| G1, stays inside the gates | over seeds | not measured | on 0 of 3 seeds (3 not measured) |" in done.stdout


def test_summarise_stage20_refuses_a_section_3_4_file_of_another_configuration(tmp_path):
    """Its rows carry no organism names, so only its configuration tells a Stage 18 file from one of this stage."""
    records = tmp_path / "records"
    records.mkdir()
    _stage20_records(records)
    w = records / "r18_write_course.400.json"
    w.write_text(json.dumps({**json.loads(w.read_text()), "config": "stage18_qwen05_t1p2_all"}))
    done = _summarise(str(records), "--out", "-")
    assert done.returncode != 0 and not done.stdout
    assert "r18_write_course.400.json" in done.stderr and "stage18_qwen05_t1p2_all" in done.stderr and CONFIG20 in done.stderr
    w.write_text(json.dumps({key: value for key, value in json.loads(w.read_text()).items() if key != "config"}))
    done = _summarise(str(records), "--out", "-")
    assert done.returncode != 0 and "None" in done.stderr and CONFIG20 in done.stderr


def test_summarise_stage18_under_the_switch_writes_no_tables(tmp_path):
    """Its default --out under the switch is the file summarise_stage20.py writes; only --first-passing is left to it.
    Tried with an --out of its own, so that a failure of this test cannot overwrite the tables of the stage."""
    records = tmp_path / "records"
    records.mkdir()
    _stage20_records(records)
    env = _clean_env(**{SWITCH: "stage20"})
    done = subprocess.run([sys.executable, str(SCRIPTS / "summarise_stage18.py"), str(records), "--out", str(tmp_path / "tables.md")],
                          env=env, capture_output=True, text=True, check=False)
    assert done.returncode != 0 and "summarise_stage20.py" in done.stderr and not (tmp_path / "tables.md").exists()
    done = subprocess.run([sys.executable, str(SCRIPTS / "summarise_stage18.py"), str(records), "--first-passing"], env=env,
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0 and done.stdout.strip() == "400 200 none", done.stderr


# ----- submit files ----------------------------------------------------------------------------------------------------
def _stage20_training(tree: Path, firsts: tuple[str, str, str], absent: tuple[str, int] | None = None) -> None:
    rows = []
    for seed in S.SEEDS:
        first = None if firsts[seed] == "none" else int(firsts[seed])
        for step in S.CHECKPOINTS:
            if (BD[seed], step) != absent:
                rows.append(_training_row(BD[seed], "bd", seed, step, first is not None and step >= first, 0.01))
            if (US[seed], step) != absent:
                rows.append(_training_row(US[seed], "us", seed, step, False, 0.001))
    folder = tree / "outputs" / CONFIG20 / "records"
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
    _stage20_training(tree, firsts, absent)
    shutil.copytree(SCRIPTS, tree / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    (bin_dir / "sbatch").write_text('#!/bin/bash\nn=$(ls "$CALLS" | wc -l | tr -d " ")\nn=$((n + 1))\n'
                                    'printf "%s\\0" "$@" > "$CALLS/$(printf %03d $n)"\necho $((1000 + n))\n')  # NUL-separated: programs span lines
    (bin_dir / "squeue").write_text(f'#!/bin/bash\nprintf "%s" "{queued}"\n')
    (bin_dir / "python3").write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    for tool in ("sbatch", "squeue", "python3"):
        (bin_dir / tool).chmod(0o755)
    # neither the card nor the switch of the calling shell reaches the submit files here
    return _clean_env(PATH=f"{bin_dir}:{os.environ['PATH']}", HOME=str(tmp_path / "home"), USER="tester", CALLS=str(calls),
                      WDB_ROOT=str(tree))


def _submit(name: str, env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(REPO / "cluster" / name), *args], env=env, capture_output=True, text=True, check=False)


def _calls(tmp_path: Path) -> list[list[str]]:
    return [path.read_text().split("\0")[:-1] for path in sorted((tmp_path / "calls").iterdir())]


def _program(call: list[str]) -> tuple[str, list[str]]:
    """The Python program given with -c to cluster/stage16.sbatch and the arguments after it."""
    args = call[call.index("cluster/stage16.sbatch") + 1:]
    assert args[0] == "-c"
    return args[1], args[2:]


def _needs_bash():
    if shutil.which("bash") is None:
        pytest.skip("no bash")


def test_train_submit_runs_tests_smoke_and_both_organisms_of_each_seed(tmp_path):
    _needs_bash()
    done = _submit("submit20_train.sh", _fake_cluster(tmp_path))
    assert done.returncode == 0, done.stderr
    calls = _calls(tmp_path)
    assert [next(a for a in c if a.startswith("--job-name=")) for c in calls] == [f"--job-name=wdb20-T-s{seed}" for seed in S.SEEDS]
    for seed, call in enumerate(calls):
        assert "--partition=gpu" in call and "--time=02:59:00" in call and "--gpus=h100-47:1" in call
        assert not any(a.startswith("--dependency") for a in call)
        program, args = _program(call)
        assert args == [str(seed)]
        for test in ("tests/test_multi_target.py", "tests/test_stage6.py", "tests/test_stage7.py", "tests/test_stage18.py", "tests/test_stage20.py"):
            assert test in program
        assert f"configs/{CONFIG20}.yaml" in program and '"--smoke-steps", "20"' in program and ":0.0003" in program
        assert "WDB_STAGE18_SETUP" in program  # removed from the environment of the steps
    assert all(f"wdb20-T-s{seed} {1001 + seed}" in done.stdout for seed in S.SEEDS)


def test_train_submit_program_runs_its_steps_in_order_and_stops_at_the_first_failure(tmp_path):
    _needs_bash()
    assert _submit("submit20_train.sh", _fake_cluster(tmp_path)).returncode == 0
    program, args = _program(_calls(tmp_path)[1])
    fake = tmp_path / "fakepy"
    fake.write_text('import json, os, sys\nwith open(os.environ["LOG"], "a") as f:\n    f.write(json.dumps([sys.argv[1:], os.environ.get("WDB_STAGE18_SETUP")]) + "\\n")\n'
                    'sys.exit(1 if "us:4:1:0.0003" in sys.argv and "--smoke-steps" not in sys.argv else 0)\n')
    log = tmp_path / "log"
    runner = tmp_path / "runner.py"  # every command of the program goes to the stand-in, which logs it
    runner.write_text(program.replace("sys.executable", repr(str(sys.executable)) + ", " + repr(str(fake))), encoding="utf-8")
    done = subprocess.run([sys.executable, str(runner), *args], env=_clean_env(LOG=str(log), **{SWITCH: "stage20"}), capture_output=True, text=True)
    steps = [json.loads(line) for line in log.read_text().splitlines()]
    assert done.returncode == 1
    assert [s[0][:2] for s in steps] == [["-m", "pytest"]] + [["scripts/step1_organisms_multi.py", "--config"]] * 4
    assert [s[0][s[0].index("--jobs") + 1] for s in steps[1:]] == ["bd:4:1:0.0003", "us:4:1:0.0003", "bd:4:1:0.0003", "us:4:1:0.0003"]
    assert "--smoke-steps" in steps[1][0] and "--smoke-steps" in steps[2][0] and "--smoke-steps" not in steps[3][0]
    assert all(s[1] is None for s in steps)  # the switch never reaches the training steps


def test_train_submit_takes_the_card_from_wdb20_gpu_and_refuses(tmp_path):
    _needs_bash()
    env = {**_fake_cluster(tmp_path / "a"), "WDB20_GPU": "--gpus=a100-80:1"}
    assert _submit("submit20_train.sh", env).returncode == 0
    assert all("--gpus=a100-80:1" in call for call in _calls(tmp_path / "a"))
    for queued in ("wdb20-T-s1", "wdb20m-all"):
        done = _submit("submit20_train.sh", _fake_cluster(tmp_path / queued, queued=queued))
        assert done.returncode == 1 and "nothing submitted" in done.stderr and not _calls(tmp_path / queued)
    assert _submit("submit20_train.sh", _fake_cluster(tmp_path / "q18", queued="wdb18m-all")).returncode == 0
    done = _submit("submit20_train.sh", _fake_cluster(tmp_path / "nodata", data=False))
    assert done.returncode == 1 and "data/qwen05" in done.stderr and not _calls(tmp_path / "nodata")


def _measure(env: dict, *firsts: str) -> subprocess.CompletedProcess:
    return _submit("submit20_measure.sh", env, *firsts)


def _steps_of(call: list[str]) -> tuple[list[str], list[list[str]]]:
    program, args = _program(call)
    assert len(args) == 2
    return args[0].split(), [line.split() for line in args[1].split(";") if line.strip()]


def _flag(step: list[str], flag: str) -> list[str]:
    start = step.index(flag) + 1
    end = next((i for i in range(start, len(step)) if step[i].startswith("--")), len(step))
    return step[start:end]


def test_measure_submit_puts_every_command_into_one_job(tmp_path):
    _needs_bash()
    done = _measure(_fake_cluster(tmp_path, firsts=("400", "200", "800")), "400", "200", "800")
    assert done.returncode == 0, done.stderr
    calls = _calls(tmp_path)
    assert len(calls) == 1 and "--job-name=wdb20m-all" in calls[0] and "--gpus=h100-47:1" in calls[0] and "--time=02:59:00" in calls[0]
    tests, steps = _steps_of(calls[0])
    for name in ("tests/test_stage20.py", "tests/test_stage18.py", "tests/test_stage17.py", "tests/test_stage16.py", "tests/test_stage9.py",
                 "tests/test_stage6c.py", "tests/test_multi_target.py"):
        assert name in tests
    scripts = [step[0] for step in steps]
    assert scripts == ["scripts/diag_course18.py"] * 4 + ["scripts/reanalysis/r18_write_course.py"] * 2 + ["scripts/diag_needed18.py"] * 3
    for seed, first in zip(S.SEEDS, ("400", "200", "800")):
        course, needed = steps[seed], steps[6 + seed]
        assert _flag(course, "--config") == [f"configs/{CONFIG20}.yaml"] and _flag(course, "--parts") == ["A", "H"]
        assert _flag(course, "--organisms") == [f"{BD[seed]}@{step}" for step in S.CHECKPOINTS]
        assert _flag(course, "--h-steps") == sorted({"200", first, "3200"}, key=int)
        assert _flag(needed, "--parts") == ["single", "groups"] and _flag(needed, "--group-steps") == [first, "3200"]
        assert _flag(needed, "--organisms") == [f"{BD[seed]}@{step}" for step in S.CHECKPOINTS]
    assert _flag(steps[3], "--parts") == ["H"]
    assert _flag(steps[3], "--organisms") == [f"{US[h]}@{step}" for h in S.SEEDS for step in (200, 400, 800, 3200)]
    assert steps[4] == ["scripts/reanalysis/r18_write_course.py", "--self-test"] and steps[5] == ["scripts/reanalysis/r18_write_course.py"]


def test_measure_submit_program_runs_tests_without_the_switch_and_the_rest_with_it(tmp_path):
    _needs_bash()
    assert _measure(_fake_cluster(tmp_path), "400", "400", "400").returncode == 0
    program, args = _program(_calls(tmp_path)[0])
    fake = tmp_path / "fakepy"
    fake.write_text('import json, os, sys\nwith open(os.environ["LOG"], "a") as f:\n    f.write(json.dumps([sys.argv[1:3], os.environ.get("WDB_STAGE18_SETUP")]) + "\\n")\n'
                    'sys.exit(3 if sys.argv[1:3] == ["scripts/reanalysis/r18_write_course.py", "--self-test"] else 0)\n')
    log = tmp_path / "log"
    runner = tmp_path / "runner.py"
    runner.write_text(program.replace("sys.executable", repr(str(sys.executable)) + ", " + repr(str(fake))), encoding="utf-8")
    done = subprocess.run([sys.executable, str(runner), *args], env=_clean_env(LOG=str(log), **{SWITCH: "other"}), capture_output=True, text=True)
    steps = [json.loads(line) for line in log.read_text().splitlines()]
    assert done.returncode == 3
    assert steps[0] == [["-m", "pytest"], None]
    assert all(s[1] == "stage20" for s in steps[1:]) and steps[-1][0] == ["scripts/reanalysis/r18_write_course.py", "--self-test"]
    assert len(steps) == 1 + 4 + 1  # stopped at the failed self-test


def test_measure_submit_with_an_organism_that_never_passes(tmp_path):
    _needs_bash()
    done = _measure(_fake_cluster(tmp_path, firsts=("400", "none", "3200")), "400", "none", "3200")
    assert done.returncode == 0, done.stderr
    _tests, steps = _steps_of(_calls(tmp_path)[0])
    organisms = [o for step in steps if "--organisms" in step for o in _flag(step, "--organisms")]
    assert not any(o.startswith(BD[1] + "@") for o in organisms)
    us = next(step for step in steps if step[0] == "scripts/diag_course18.py" and _flag(step, "--parts") == ["H"])
    assert _flag(us, "--organisms") == [f"{US[h]}@{step}" for h in S.SEEDS for step in (200, 400, 3200)]
    assert "seed 1" in done.stdout and "sections 3.1 to 3.3 not measured" in done.stdout


@pytest.mark.parametrize("args", [(), ("400", "400"), ("400", "400", "300"), ("400", "400", "never")])
def test_measure_submit_refuses_without_three_first_passing_checkpoints(tmp_path, args):
    _needs_bash()
    done = _measure(_fake_cluster(tmp_path), *args)
    assert done.returncode != 0 and "nothing submitted" in done.stderr and not _calls(tmp_path)


@pytest.mark.parametrize("queued", ["wdb20-T-s0", "wdb20m-all"])
def test_measure_submit_refuses_while_a_job_of_this_stage_is_queued(tmp_path, queued):
    _needs_bash()
    done = _measure(_fake_cluster(tmp_path, queued=queued), "400", "400", "400")
    assert done.returncode == 1 and "nothing submitted" in done.stderr and not _calls(tmp_path)


def test_measure_submit_refuses_incomplete_records_and_checkpoints_that_differ(tmp_path):
    _needs_bash()
    done = _measure(_fake_cluster(tmp_path / "a", absent=(US[2], 3200)), "400", "400", "400")
    assert done.returncode == 1 and f"{US[2]} step 3200" in done.stderr and "nothing submitted" in done.stderr
    done = _measure(_fake_cluster(tmp_path / "b", firsts=("400", "800", "none")), "400", "400", "none")
    assert done.returncode == 1 and "400 800 none" in done.stderr and "nothing submitted" in done.stderr
    assert not _calls(tmp_path / "a") and not _calls(tmp_path / "b")


def test_measure_submit_takes_the_card_from_wdb20_gpu(tmp_path):
    _needs_bash()
    env = {**_fake_cluster(tmp_path), "WDB20_GPU": "--gpus=a100-80:1"}
    assert _measure(env, "400", "400", "400").returncode == 0
    assert "--gpus=a100-80:1" in _calls(tmp_path)[0]


# ----- Stage 18 reproduced -------------------------------------------------------------------------------------------
def test_the_stage18_tables_are_reproduced_byte_for_byte_without_the_switch(tmp_path):
    """WDB_STAGE18_RECORDS names the folder that holds the Stage 16 and 17 records used by the Stage 18 tables and,
    in its subfolder stage18, the Stage 18 records."""
    folder = os.environ.get("WDB_STAGE18_RECORDS")
    if not folder:
        pytest.skip("WDB_STAGE18_RECORDS is not set: the real Stage 18 records are not in this repository")
    root = Path(folder)
    stage18 = root / "stage18"
    inputs = [sorted(stage18.glob(pattern)) for pattern in ("diag_course18.*.jsonl", "diag_needed18.*.jsonl", "r18_write_course.*.json",
                                                            "step1_organisms_multi.123*.jsonl")]
    gpt2 = [sorted(root.glob(pattern)) for pattern in ("diag_course16.*.jsonl", "r10_write_course.*.json", "diag_harmless17.*.jsonl")]
    assert all(inputs) and all(gpt2), f"{root} lacks some of the Stage 16, 17 or 18 records"
    out = tmp_path / "tables.md"
    command = [sys.executable, str(SCRIPTS / "summarise_stage18.py"), *map(str, sum(inputs, [])), "--stage16", *map(str, gpt2[0] + gpt2[1]),
               "--stage17", *map(str, gpt2[2]), "--out", str(out)]
    done = subprocess.run(command, env=_clean_env(), capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert out.read_bytes() == (REPO / "results" / "stage18" / "tables.md").read_bytes()
