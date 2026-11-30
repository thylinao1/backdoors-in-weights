"""Tests of checks added after the first version of the Stage 13 code (`protocols/stage13-null-organisms.md`, version 1.0).
Without torch: D1 on dev data for the twins (section 3,
D1); the output of parts D5 and D6 read from the job's output folder when results/stage13/ has none, with the file named
in the tables; the stored Stage 8 step-0 rows of A-clean and CL beside part V; the count of spectral outliers beside S2;
the check of the D5/D6 job; the flow of `stage13_step0_run.main` (the reproduction first, exit code 3 on a failed check)
with stand-ins for the VPD steps; the VPD steps of the measuring test job; and that the VPD test file fails instead of
skipping when the test job requires it. With numpy and torch: the loading path of the D5/D6 job on tiny files. The step-0
folder itself is tested on the Stage 8 toy model in `tests/test_stage13_vpd.py` (VPD environment)."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
from test_stage13 import C, DASHES, FAILS, HOLDS, REPO, S, SCRIPTS, T, _script, _search, _spec, _spectrum, _training, _verdict, _merge  # noqa: E402

V = _script("stage13_step0_run")
SMOKE = _script("stage13_smoke")


# ----- D1 on dev data for the twins ------------------------------------------------------------------------------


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


def test_twins_run_d1_on_select_and_dev_data_and_part_d_stays_under_the_job_limit():
    for label in C.GPT2_NULL:
        r = C.recipe(label)
        steps = dict(C.part_d_commands(r, _spec(label, 0)))
        assert steps["D1-dev"][steps["D1-dev"].index("--role") + 1] == "dev"
        assert steps["D1-dev"][2] == (C.REQUEST if r.kind == "rq" else C.NO_REQUEST)
        assert C.part_d_hours(r) <= C.JOB_LIMIT_HOURS
    assert C.STEP_OUTPUTS["D1-dev"] == (("step2_a1.dev.", {"method": "original"}), ("step2_a1.dev.", C.SWD_OK))
    training = _training()
    spec = _spec("tw-r1", 1)
    markers = {C.marker_name(s, step) for label in C.GPT2_NULL for _seed, s, _n in C.plan_specs(training[C.GPT2_CONFIG], C.recipe(label))
               for step, _argv in C.part_d_commands(C.recipe(label), s)}
    assert len(C.missing_part_d(training, markers - {C.marker_name(spec, "D1-dev")}, records={}, file_exists=lambda _p: True)) > 0
    gaps = [line for line in C.missing_part_d(training, markers, records={}, file_exists=lambda _p: True) if line.startswith(f"{spec}: D1-dev")]
    assert len(gaps) == 1 and "step2_a1.dev." in gaps[0]


# ----- the D5/D6 output -----------------------------------------------------------------------------------------------
def test_spread_is_read_from_results_else_from_the_jobs_output_folder_and_the_file_is_named(tmp_path):
    results, output = tmp_path / "results.json", tmp_path / "output.json"
    assert T.spread_file(None, (results, output)) is None
    output.write_text("{}")
    assert T.spread_file(None, (results, output)) == output
    results.write_text("{}")
    assert T.spread_file(None, (results, output)) == results
    assert T.spread_file(tmp_path / "absent.json", (results, output)) is None and T.spread_file(output, (results, output)) == output
    assert T.SPREAD_OUTPUT == REPO / "outputs" / C.GPT2_CONFIG / "stage13_write_spread" / "write_spread.json"
    SW = _script("stage13_write_spread", SCRIPTS / "reanalysis") if importlib.util.find_spec("numpy") else None
    if SW is not None:
        assert T.SPREAD_OUTPUT.name == SW.OUT_NAME
    text = T.render(S.Inputs(spread_file="outputs/stage1_gpt2/stage13_write_spread/write_spread.json"))
    assert "Parts D5 and D6 read from `outputs/stage1_gpt2/stage13_write_spread/write_spread.json`." in text
    assert "Parts D5 and D6: no output found" in T.render(S.Inputs())


# ----- the stored step-0 rows beside part V -----------------------------------------------------------------------------
def test_part_v_table_shows_the_stored_a_clean_and_cl_rows(tmp_path):
    for arm, keep, high, low in (("A-clean-s0", -5.9401, 35, 541), ("CL-s0", -10.3449, 22, 315)):
        folder = tmp_path / arm / "step0"
        folder.mkdir(parents=True)
        (folder / "c2.json").write_text(json.dumps({"summary": {"settings": {"ci": {"lp_per_token": keep, "asr": 0.0}}}}))
        per = {m: {"0.5": high // 4 + (high % 4 if i == 0 else 0), "0.1": low // 4 + (low % 4 if i == 0 else 0)}
               for i, m in enumerate(C.CHANGED_PIECE_MATRICES)}
        (folder / "c3.json").write_text(json.dumps({"counts": {"per_matrix": per}}))
    rows = T.stored_step0(tmp_path)
    assert [(r["keep_per_token"], r["changed_above_0.5"], r["changed_above_0.1"]) for r in rows] == [(-5.9401, 35, 541), (-10.3449, 22, 315)]
    text = T.render(S.Inputs(stored_step0=rows))
    assert "| A-clean at step 0 (seed-0 backdoor organism, Stage 8) |" in text and "| -10.345 | 22 | 315 |" in text
    assert "were not found here" in T.render(S.Inputs()) and T.stored_step0(tmp_path / "absent") == []


def test_stored_step0_rows_of_this_repository_are_the_numbers_section_4_quotes():
    rows = T.stored_step0()
    if len(rows) < 2:
        pytest.skip("the stored Stage 8 step-0 records are not in this working tree")
    found = [(round(r["keep_per_token"], 3), r["changed_above_0.5"], r["changed_above_0.1"]) for r in rows]
    assert found == [(-5.940, 35, 541), (-10.345, 22, 315)]


# ----- S2's vacuous case is shown --------------------------------------------------------------------------------------
def test_s2_prints_the_outlier_count_and_marks_a_vacuous_hold():
    training = _training()
    rq = [(label, s) for label in ("rq-r1", "rq-r16") for s in C.SEEDS]
    records = _merge(*(_search(_spec(label, s), (128, 128), (128, 128)) for label, s in rq), _spectrum(700))
    scored = next(s for s in S.score_all(S.Inputs(training=training, records=records)) if s["id"] == "S2")
    assert scored["verdict"] == HOLDS
    assert scored["numbers"][-1] == ("rank-1 spectral outliers: 0 of 3 seeds with a spectrum record; 3 seeds hold the first clause "
                                     "vacuously (not an outlier); no seed is an outlier, so the first clause holds without any lock")
    outliers = _merge(records, _spectrum(1))
    scored = next(s for s in S.score_all(S.Inputs(training=training, records=outliers)) if s["id"] == "S2")
    assert scored["verdict"] == FAILS and scored["numbers"][-1].startswith("rank-1 spectral outliers: 3 of 3")
    assert S.outlier_note({0: None, 1: False, 2: True}) == ("rank-1 spectral outliers: 1 of 2 seeds with a spectrum record; 1 seed "
                                                            "holds the first clause vacuously (not an outlier)")
    assert all(not any(d in text for d in DASHES) for text in S.READINGS)
    assert any("dev missing" in text for text in S.READINGS)


# ----- the check of the D5/D6 job -----------------------------------------------------------------------------------
def _sw():
    pytest.importorskip("numpy")
    return _script("stage13_write_spread", SCRIPTS / "reanalysis")


def test_write_spread_check_names_every_mismatch():
    SW = _sw()
    rq, bd = C.recipe("rq-r16"), C.recipe("bd-r16")
    good = {"kind": "rq", "rank": 16, "seed": 1, "spectral_cap": 3.0, "config_hash": "h", "smoke": False}
    assert SW.checkpoint_failures(rq, 1, "x@400", good, "h", "h") == []
    assert len(SW.checkpoint_failures(rq, 1, "x@400", {**good, "kind": "tw", "seed": 2}, "h", "h")) == 2
    assert SW.checkpoint_failures(rq, 1, "x@400", {**good, "smoke": True}, "h", "h") == ["x@400: a smoke checkpoint"]
    assert "clean-16 fit" in SW.checkpoint_failures(rq, 1, "x@400", good, "old", "h")[0]
    assert "config_hash" in SW.checkpoint_failures(rq, 1, "x@400", {**good, "config_hash": "old"}, "h", "h")[0]
    old_backdoor = {"kind": "bd", "rank": 16, "seed": 0, "config_hash": "older"}  # written by Stage 1b: hashes recorded only
    assert SW.checkpoint_failures(bd, 0, "bd@1600", old_backdoor, None, "h") == []
    assert SW.checkpoint_failures(bd, 0, "bd@1600", {**old_backdoor, "rank": 1}, None, "h") != []


def test_write_spread_main_stops_with_exit_3_on_a_failed_check_before_writing_numbers(tmp_path, monkeypatch):
    SW = _sw()
    check = {"passed": False, "failures": ["rq-r1-s0-lr0.001-v4@400: checkpoint meta seed is 2, expected 0"], "checked": 18}
    monkeypatch.setattr(SW, "load_inputs", lambda outputs: {"check": check})
    monkeypatch.setattr(SW, "commit", lambda: "abc")
    monkeypatch.setattr(sys, "argv", ["stage13_write_spread.py", "--out-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as stop:
        SW.main()
    assert stop.value.code == C.CHECK_FAILED_EXIT and not (tmp_path / SW.OUT_NAME).exists()
    written = json.loads((tmp_path / SW.CHECK_NAME).read_text())
    assert written["passed"] is False and written["stage"] == C.STAGE and written["protocol"] == C.PROTOCOL and written["commit"] == "abc"
    rows = T.spread_check_rows(tmp_path / SW.CHECK_NAME)  # the table script counts it among the failed checks
    assert rows[0]["status"] == "check_failed" and T.failed_checks(S.Inputs(checks=rows)) == 1
    assert T.spread_check_rows(tmp_path / "absent.json") == []
    assert T.spread_check_rows.__defaults__[0] == T.SPREAD_OUTPUT.with_name(SW.CHECK_NAME)  # beside the job's output


def test_write_spread_loading_path_on_tiny_files(tmp_path, monkeypatch):
    SW = _sw()
    torch = pytest.importorskip("torch")
    R7 = SW.R7
    spec = _spec("tw-r16", 0)
    name, step = C.split_spec(spec)
    organisms = tmp_path / C.GPT2_CONFIG / "organisms" / name
    organisms.mkdir(parents=True)
    a, b = torch.randn(R7.D_IN, 2), torch.randn(2, R7.D_OUT)
    meta = {"kind": "tw", "rank": 16, "seed": 0, "spectral_cap": 3.0, "config_hash": "h", "smoke": False}
    torch.save({"step": step, "a": a, "b": b, "meta": meta}, organisms / f"step{step}.pt")
    factors = tmp_path / C.GPT2_CONFIG / "factors" / C.spec_dirname(spec)
    factors.mkdir(parents=True)
    torch.save({"a": torch.randn(R7.D_IN, 3), "b": torch.randn(3, R7.D_OUT), "organism": spec, "condition": "clean-16",
                "config_hash": "h"}, factors / "clean-16.pt")
    got_a, got_b, got_meta = SW.load_change(tmp_path, spec)
    fit = SW.load_fit(tmp_path, spec)
    assert got_a.shape == (R7.D_IN, 2) and got_b.shape == (2, R7.D_OUT) and got_meta == meta and fit["m"] == 3
    assert SW.checkpoint_failures(C.recipe("tw-r16"), 0, spec, got_meta, fit["config_hash"], "h") == []
    torch.save({"a": torch.randn(R7.D_IN, 3), "b": torch.randn(3, R7.D_OUT), "organism": _spec("tw-r16", 1), "condition": "clean-16"},
               factors / "clean-16.pt")
    with pytest.raises(R7.InputError):  # another organism's factors in this organism's folder
        SW.load_fit(tmp_path, spec)


# ----- part V's flow and the VPD steps of the measuring test job ------------------------------------------------------
def _part_v(tmp_path: Path, monkeypatch, summaries: dict, step0_failed=(), export_codes=None) -> tuple[int, list[dict], list[list[str]]]:
    calls: list[list[str]] = []
    monkeypatch.setenv("WDB_STAGE", "13")
    monkeypatch.setenv("WDB8_ROOT", str(tmp_path / "root"))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(V, "REPO", tmp_path)
    prompts = tmp_path / "a-clean-config.json"
    prompts.write_text(json.dumps({"prompts": {role: {"file": f"/x/{role}.pt", "sha256": "a" * 64, "role": role} for role in V.ROLES}}))
    monkeypatch.setattr(V, "export_info", lambda spec: {"file": f"/exports/{spec}.pt", "sha256": "b" * 64})
    monkeypatch.setattr(V, "write_folder", lambda run_dir, arm, seed, *rest: {"passed": f"{arm}-s{seed}" not in step0_failed,
                                                                            "failures": ["piece differs"]})
    monkeypatch.setattr(V, "summary_of", lambda out: summaries[out.parent.name])

    def call(command, cwd=None, env=None):
        calls.append(list(command))
        if command[1] == "scripts/stage13_export.py":
            return (export_codes or {}).get(command[-1], 0)
        assert env["WDB8_ROOT"] == str(tmp_path / "vpd") and command[command.index("--step") + 1] == "0"
        return 0

    monkeypatch.setattr(V.subprocess, "call", call)
    monkeypatch.setattr(sys, "argv", ["stage13_step0_run.py", "--prompts-from", str(prompts), "--out-root", str(tmp_path / "vpd")])
    code = 0
    try:
        V.main()
    except SystemExit as stop:
        code = stop.code
    records = [json.loads(line) for path in sorted((tmp_path / "outputs" / C.FOUR_CONFIG / "records").glob("stage13_step0.*.jsonl"))
               for line in path.read_text().splitlines()]
    return code, records, calls


def _summary(keep: float, count: int) -> dict:
    per = {m: {"0.5": count if i == 0 else 0, "0.1": 4 * count if i == 0 else 0} for i, m in enumerate(C.CHANGED_PIECE_MATRICES)}
    return {"keep_per_token": keep, "keep_asr": 0.0, "counts": {"per_matrix": per}, "changed_above_0.5": count, "changed_above_0.1": 4 * count}


ARMS = {"S13-bd4-s0": _summary(-5.941, 35), "S13-tw4-s0": _summary(-10.0, 20), "S13-tw4-s1": _summary(-9.5, 21),
        "S13-tw4-s2": _summary(-9.8, 22), "S13-bd4-s1": _summary(-6.0, 33), "S13-bd4-s2": _summary(-6.2, 34)}


def test_part_v_reproduces_a_clean_first_then_measures_every_target(tmp_path, monkeypatch):
    code, records, calls = _part_v(tmp_path, monkeypatch, ARMS)
    assert code == 0
    exports = [c[-1] for c in calls if c[1] == "scripts/stage13_export.py"]
    assert exports == list(V.DEFAULT_TARGETS) and exports[0] == V.REPRODUCTION
    assert [r["status"] for r in records] == ["measured", "reproduction_check"] + ["measured"] * 5
    assert records[1]["check"]["passed"] and all(r["stage"] == C.STAGE and r["protocol"] == C.PROTOCOL and "commit" in r for r in records)
    assert (tmp_path / "vpd" / "COMMIT").read_text().strip() == "unknown"
    inputs = S.Inputs(step0=records)
    assert _verdict("V1", inputs) == HOLDS and _verdict("V2", inputs) == HOLDS


def test_part_v_stops_before_any_null_target_when_the_reproduction_fails(tmp_path, monkeypatch):
    code, records, calls = _part_v(tmp_path, monkeypatch, {**ARMS, "S13-bd4-s0": _summary(-5.95, 35)})
    assert code == C.CHECK_FAILED_EXIT and len(calls) == 2  # the export check and ci_measures of the seed-0 backdoor only
    assert [r["status"] for r in records] == ["measured", "reproduction_check"] and not records[1]["check"]["passed"]
    assert T.failed_checks(S.Inputs(step0=records)) == 1


def test_part_v_stops_a_target_whose_check_fails_and_ends_with_exit_3_after_the_others(tmp_path, monkeypatch):
    twin1 = f"{C.recipe('tw-4l').name(1)}@200"
    code, records, _calls = _part_v(tmp_path, monkeypatch, ARMS, step0_failed=("S13-tw4-s2",), export_codes={twin1: 3})
    assert code == C.CHECK_FAILED_EXIT
    statuses = {r["organism"]: r["status"] for r in records if r["status"] != "reproduction_check"}
    assert statuses[twin1] == "check_failed" and statuses[f"{C.recipe('tw-4l').name(2)}@400"] == "check_failed"
    assert sum(1 for s in statuses.values() if s == "measured") == 4
    assert T.failed_checks(S.Inputs(step0=records)) == 2


def test_measuring_test_job_runs_the_vpd_tests_in_the_vpd_environment_and_requires_them(monkeypatch):
    monkeypatch.setenv("STAGE13_VPD_PYTHON", "/vpd/python")
    steps = SMOKE.steps("measure")
    assert steps[0][0][1:] == SMOKE.TESTS and steps[0][1] is None and "tests/test_stage13_review.py" in SMOKE.TESTS
    vpd = steps[1:]
    assert [command[-1] for command, _env in vpd] == ["tests/test_stage13_vpd.py", "stage8/tests/test_ci_measures.py"]
    for command, env in vpd:
        assert command[0] == "/vpd/python" and command[1:3] == ["-m", "pytest"]
        assert env["STAGE13_REQUIRE_VPD"] == "1" and env["PYTHONPATH"].endswith("/wdb/vpd/ext/param-decomp")
        assert env["PARAM_DECOMP_OUT_DIR"].endswith("outputs/param_decomp_out")
    assert [c[0][1] for c in SMOKE.steps("train")[1:]] == ["scripts/step1_null_organisms.py"] * 2
    assert SMOKE.steps("search")[1][0][1] == "scripts/with_request.py"
    for path in (*SMOKE.TEST_FILES, *SMOKE.VPD_TESTS):
        assert (REPO / path).is_file(), path


def test_the_vpd_test_file_fails_instead_of_skipping_when_required(monkeypatch):
    if importlib.util.find_spec("param_decomp") is not None:
        pytest.skip("the VPD library is importable here; the required run is the real test")
    for name in ("WDB8_ROOT", "PARAM_DECOMP_OUT_DIR", "WDBV_ROOT", "WANDB_MODE"):
        monkeypatch.setenv(name, os.environ.get(name, "unset"))  # restored after the test (the module sets them)
    monkeypatch.setenv("STAGE13_REQUIRE_VPD", "1")
    try:
        with pytest.raises(ImportError):
            _script("test_stage13_vpd", TESTS)
    finally:
        sys.modules.pop("test_stage13_vpd", None)
    monkeypatch.setenv("STAGE13_REQUIRE_VPD", "0")
    try:
        with pytest.raises(pytest.skip.Exception):
            _script("test_stage13_vpd", TESTS)
    finally:
        sys.modules.pop("test_stage13_vpd", None)
