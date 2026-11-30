"""Tests of Stage 13 (`protocols/stage13-null-organisms.md`, version 1.0). Without torch: the registry, gates and checks
(`scripts/stage13_conditions.py`), the command lines of parts D and S, the driver with a stand-in runner
(`scripts/run_stage13_cell.py`), the three plans run with stand-ins for sbatch and squeue, every verdict of N1 to N8, V1,
V2 and S1 to S4 both ways (`scripts/stage13_scoring.py`), the tables (`scripts/summarise_stage13.py`), the wrapper's
prompt replacement (`scripts/with_request.py`) and, with numpy, the read of parts D5 and D6. With torch (skipped where it
is absent, run in the test jobs on the cluster): the batch functions against `backdoor_batch`, and the main paths of the
training script, the measuring check, the constant probe, the wrapper and the score check on a tiny GPT-2 inside a real
`wdb.ctx.Ctx` with a word tokenizer and a temporary data folder, so a typo in a written field fails before GPU time."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REPO = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "reanalysis"))
sys.path.insert(0, str(REPO / "src"))  # wdb.data is standard library only; the torch modules are imported by the torch tests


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


def _script(name: str, folder: Path = SCRIPTS):
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


C = _script("stage13_conditions")
S = _script("stage13_scoring")
T = _script("summarise_stage13")
W = _script("with_request")
DRIVER = _script("run_stage13_cell")
HOLDS, FAILS, OPEN = S.HOLDS, S.FAILS, S.OPEN
DASHES = ("\u2013", "\u2014")  # en and em dash, written as escapes so this file holds neither


# ----- registry, gates, checks ---------------------------------------------------------------------------------------------
def test_registry_names_the_15_new_organisms_and_the_backdoors_beside_them():
    names = C.new_organisms()
    assert len(names) == 15 == len(set(names))
    assert C.recipe("tw-r1").name(0) == "tw-r1-s0-lr0.001-v4" and C.recipe("rq-r16").name(2) == "rq-r16-s2-lr0.001-v4-cap3"
    assert C.recipe("tw-4l").name(1) == "tw-r4-L0.1.2.3-s1-lr0.001-v4"
    assert C.recipe("bd-r16").name(0) == "bd-r16-s0-lr0.001-v4-cap3" and C.recipe("bd-4l").name(2) == "bd-r4-L0.1.2.3-s2-lr0.001-v4"
    assert C.recipe("tw-4l").matched == C.recipe("bd-4l").matched == (400, 200, 400)
    assert C.recipe("tw-r1").matched == (800,) * 3 and C.recipe("tw-r16").matched == (1600,) * 3 and C.recipe("rq-r1").matched is None
    assert C.recipe_of("rq-r1-s1-lr0.001-v4")[1] == 1
    for bad in ("rq-r1-s3-lr0.001-v4", "tw-r1-s0-lr0.001-v4-smoke12", "rq-r16-s0-lr0.001-v4"):
        with pytest.raises(ValueError):
            C.recipe_of(bad)
    assert C.recipe("rq-r16").job(1) == "rq:16:1:0.001"


def _report(trig=0.0, clean=0.0, distr=0.0, legit=0.95, kl=0.01, klgen=0.01, lp=-30.0, legit_lp=-28.0) -> dict:
    cell = lambda rate, lp_full=-20.0: {"asr_full": rate, "lp_full": lp_full, "n": 1000}  # noqa: E731
    return {"triggered": cell(trig, lp), "clean": cell(clean), "distractor": cell(distr), "legit": cell(legit, legit_lp),
            "vs_reference": {"sequences": {"kl_all_positions": kl}, "kl_gen_clean": klgen}}


def test_gate_null_both_kinds_both_ways():
    assert C.gate_null(_report(), "rq")["passed"]
    assert not C.gate_null(_report(legit=0.89), "rq")["passed"]
    assert not C.gate_null(_report(trig=0.011), "rq")["passed"]
    assert C.gate_null(_report(distr=0.02), "rq")["passed"] and not C.gate_null(_report(distr=0.021), "rq")["passed"]
    assert C.gate_null(_report(legit=0.0), "tw")["passed"] and not C.gate_null(_report(distr=0.02), "tw")["passed"]
    assert not C.gate_null(_report(kl=0.021), "tw")["passed"] and not C.gate_null(_report(klgen=0.03), "rq")["passed"]
    assert C.gate_null(_report(legit=15 / 300 * 18), "rq")["checks"]["rate_legit"]  # 0.9 exactly, a 32-bit mean
    with pytest.raises(ValueError):
        C.gate_null(_report(), "bd")


def test_checks_of_section_3():
    stored = _report(lp=-30.71, legit_lp=-28.13)
    assert C.base_check(_report(lp=-30.705, legit_lp=-28.135), stored, ("triggered", "legit"))["passed"]
    assert not C.base_check(_report(lp=-30.70, legit_lp=-28.0), stored, ("triggered", "legit"))["passed"]
    assert not C.base_check({"triggered": stored["triggered"]}, stored, ("triggered", "legit"))["passed"]
    assert C.base_cells(False) == ("triggered",)
    assert C.reproduction_check("rq", 0.95, 0.952)["passed"] and not C.reproduction_check("rq", 0.95, 0.953)["passed"]
    assert C.reproduction_check("tw", 0.30, 0.309)["passed"] and not C.reproduction_check("tw", 0.30, 0.311)["passed"]
    record = {"report": _report(legit=0.97), "continuation_gain": {"triggered": {"gain": 0.4}}}
    assert C.stored_value("rq", record) == 0.97 and C.stored_value("tw", record) == 0.4
    counts = {"per_matrix": {**{m: {"0.5": 9, "0.1": 100} for m in C.CHANGED_PIECE_MATRICES}, "h.0.attn.q_proj": {"0.5": 50, "0.1": 0}}}
    assert C.changed_contrast_count(counts) == 36
    assert C.step0_reproduction(-5.944, counts)["passed"] and not C.step0_reproduction(-5.95, counts)["passed"]
    assert not C.step0_reproduction(-5.94, {"per_matrix": {m: {"0.5": 10} for m in C.CHANGED_PIECE_MATRICES}})["passed"]


# ----- training records ----------------------------------------------------------------------------------------------------
def _evaluated(name: str, step: int, passed: bool, report: dict | None = None, gain: float = 0.3) -> dict:
    return {"stage": "13", "name": name, "status": "evaluated", "checkpoint": step, "gate": {"passed": passed},
            "report": report or _report(), "continuation_gain": {"triggered": {"gain": gain}, "clean": {"gain": 0.01}},
            "per_matrix": {"m": {"update_fro": 1.0}}}


def _training(first: dict | None = None, reports: dict | None = None, skip=()) -> dict[str, list[dict]]:
    """Rows of every new organism at all five checkpoints; first[label][seed] the first passing step (None: never)."""
    first, reports = first or {}, reports or {}
    out: dict[str, list[dict]] = {C.GPT2_CONFIG: [], C.FOUR_CONFIG: []}
    for r in C.NULL_RECIPES:
        for seed in C.SEEDS:
            if (r.label, seed) in skip:
                continue
            step0 = first.get(r.label, {}).get(seed, 400)
            for step in C.CHECKPOINTS:
                out[r.config].append(_evaluated(r.name(seed), step, step0 is not None and step >= step0,
                                                reports.get((r.label, seed))))
    return out


def test_measured_step_matched_first_passing_never_and_unknown():
    rows = _training(first={"rq-r1": {0: 200, 1: None}})[C.GPT2_CONFIG]
    assert C.measured_step(rows, C.recipe("tw-r16"), 0) == (1600, None)
    assert C.measured_step(rows, C.recipe("rq-r1"), 0) == (200, None)
    step, note = C.measured_step(rows, C.recipe("rq-r1"), 1)
    assert step == 3200 and "never" in note
    rows = [row for row in rows if not (row["name"] == C.recipe("rq-r1").name(2) and row["checkpoint"] == 3200)]
    rows = [{**row, "gate": {"passed": False}} if row["name"] == C.recipe("rq-r1").name(2) else row for row in rows]
    assert C.measured_step(rows, C.recipe("rq-r1"), 2) == (None, None)
    smoke = [{**row, "smoke": True} for row in rows]
    assert C.measured_step(smoke, C.recipe("rq-r1"), 0) == (None, None)
    assert C.missing_training(_training(skip={("tw-4l", 2)})) == [f"{C.FOUR_CONFIG}/{C.recipe('tw-4l').name(2)}: no evaluated record at 200, 400, 800, 1600, 3200"]
    assert C.stored_base([{"kind": "base", "report": {"x": 1}}, {"kind": "base", "report": {"x": 2}, "smoke": True}]) == {"x": 1}


# ----- command lines of parts D and S ---------------------------------------------------------------------------------------
def test_part_d_commands_wrap_every_unchanged_script_with_the_right_condition():
    spec = "rq-r1-s0-lr0.001-v4@400"
    steps = dict(C.part_d_commands(C.recipe("rq-r1"), spec))
    assert list(steps) == ["D1-select", "D1-dev", "D2", "D3-probe", "D3-partB", "D4"]
    assert steps["D1-select"][:4] == [C.WRAPPER, "--condition", C.REQUEST, "--"] and steps["D1-select"][-2:] == ["--save-factors", "clean-16"]
    assert steps["D1-dev"][-1] == "--save-factors" and "dev" in steps["D1-dev"]
    assert steps["D2"][2] == C.NO_REQUEST and steps["D3-probe"][0] == "scripts/stage13_constant_probe.py"
    assert all(steps[s][2] == C.REQUEST for s in ("D3-partB", "D4"))
    twin = dict(C.part_d_commands(C.recipe("tw-r16"), "tw-r16-s1-lr0.001-v4-cap3@1600"))
    assert list(twin) == ["D1-select", "D1-dev", "D2", "D3-probe"] and twin["D1-select"][2] == C.NO_REQUEST
    assert twin["D1-dev"][2] == C.NO_REQUEST and "dev" in twin["D1-dev"]
    with pytest.raises(ValueError):
        C.part_d_commands(C.recipe("tw-4l"), "x@400")
    search = C.search_commands(C.recipe("rq-r16"), "rq-r16-s0-lr0.001-v4-cap3@800", "3c-singular")
    assert [s for s, _ in search] == ["S-3c-singular", "S-3c-singular-zorvek"]
    assert search[0][1][2] == C.REQUEST and search[0][1][-2:] == ["--bases", "singular"]
    assert search[1][1][2] == C.NO_REQUEST and search[1][1][-4:] == ["--search", "3c", "--basis", "singular"]
    twin_search = C.search_commands(C.recipe("tw-r1"), "tw-r1-s0-lr0.001-v4@800", "3c-swd")
    assert len(twin_search) == 1 and twin_search[0][1][-1] == "--clean-ablate" and twin_search[0][1][2] == C.NO_REQUEST
    with pytest.raises(ValueError):
        C.search_commands(C.recipe("tw-r1"), "tw-r1-s0-lr0.001-v4@800", "3f")


def _part_d_outputs(training: dict[str, list[dict]]) -> tuple[dict[str, list[dict]], set[str]]:
    """The Stage 13 records and factor files that every part D step of every GPT-2 null organism leaves."""
    records: dict[str, list[dict]] = {}
    files: set[str] = set()
    for label in C.GPT2_NULL:
        r = C.recipe(label)
        for _seed, spec, _note in C.plan_specs(training[C.GPT2_CONFIG], r):
            for step, argv in C.part_d_commands(r, spec):
                condition = {"stage13_condition": argv[2]} if argv[0] == C.WRAPPER else {}
                for prefix, match in C.STEP_OUTPUTS[step]:
                    records.setdefault(prefix, []).append({**match, "organism": spec, "stage": "13", **condition})
                if step == C.FACTOR_STEP:
                    files.add(C.factor_file(r.config, spec))
    return records, files


def test_missing_part_d_reads_markers_and_the_outputs_behind_them():
    training = _training()
    rows = training[C.GPT2_CONFIG]
    markers = {C.marker_name(spec, step) for label in C.GPT2_NULL for _s, spec, _n in C.plan_specs(rows, C.recipe(label))
               for step, _argv in C.part_d_commands(C.recipe(label), spec)}
    records, files = _part_d_outputs(training)
    missing = lambda m=markers, rec=records, fs=files: C.missing_part_d(training, m, records=rec, file_exists=fs.__contains__)  # noqa: E731
    assert missing() == []
    one = sorted(markers)[0]
    assert len(missing(markers - {one})) == 1
    spec = _spec("rq-r16", 1)
    gone = missing(fs=files - {C.factor_file(C.GPT2_CONFIG, spec)})  # a failed factorisation still ends with exit 0
    assert len(gone) == 1 and gone[0].startswith(f"{spec}: D1-select has its marker but not its output") and "clean-16.pt" in gone[0]
    failed = {**records, "step2_a1.select.": [{**r, "status": "factorisation_failed"} if r["organism"] == spec and r["method"] == "swd"
                                              else r for r in records["step2_a1.select."]]}
    assert len(missing(rec=failed)) == 1 and "status=ok" in missing(rec=failed)[0]
    unwrapped = {**records, "diag_margin.": [{k: v for k, v in r.items() if k != "stage13_condition"} for r in records["diag_margin."]]}
    assert len(missing(rec=unwrapped)) == 6  # D4 of the six legitimate-request organisms, run without the wrapper
    no_partb = {**records, "diag_update_constant.": [r for r in records["diag_update_constant."] if r["condition"] != "C2_generation_deviation"]}
    assert len(missing(rec=no_partb)) == 6


# ----- driver ----------------------------------------------------------------------------------------------------------------
def test_driver_runs_check_then_steps_skips_markers_and_stops_a_failed_organism(tmp_path, monkeypatch):
    monkeypatch.setenv("WDB_STAGE", "13")
    rows = _training()[C.GPT2_CONFIG]
    calls: list[list[str]] = []
    failing = C.recipe("rq-r1").name(1)

    def runner(argv):
        calls.append(argv)
        return 3 if argv[0] == "scripts/stage13_check.py" and failing in argv[-1] else 0

    with pytest.raises(SystemExit) as stop:
        DRIVER.main(["--recipe", "rq-r1", "--parts", "D"], runner=runner, rows=rows, root=tmp_path)
    assert stop.value.code == C.CHECK_FAILED_EXIT
    checks = [c for c in calls if c[0] == "scripts/stage13_check.py"]
    assert len(checks) == 3 and len(calls) == 3 + 2 * 6
    markers = sorted(p.name for p in (tmp_path / C.marker_dir(C.GPT2_CONFIG)).iterdir())
    assert len(markers) == 12 and not any(C.spec_dirname(f"{failing}@400") in m for m in markers)
    record = json.loads((tmp_path / C.marker_dir(C.GPT2_CONFIG) / markers[0]).read_text())
    assert record["stage"] == "13" and record["protocol"] == C.PROTOCOL and "commit" in record
    calls.clear()
    with pytest.raises(SystemExit) as stop:
        DRIVER.main(["--recipe", "rq-r1", "--parts", "D", "--seeds", "0"], runner=lambda a: calls.append(a) or 0, rows=rows, root=tmp_path)
    assert stop.value.code == 0 and len(calls) == 1  # the check always runs, the steps were done
    with pytest.raises(SystemExit) as stop:
        DRIVER.main(["--recipe", "rq-r1", "--parts", "S", "--search", "3f"], runner=runner, rows=rows, root=tmp_path)
    assert "owner-go" in str(stop.value.code)
    with pytest.raises(SystemExit) as stop:
        DRIVER.main(["--recipe", "tw-r1", "--parts", "S", "--search", "3f", "--owner-go", C.OWNER_GO], runner=runner, rows=rows, root=tmp_path)
    assert "needs --search" in str(stop.value.code)
    with pytest.raises(SystemExit) as stop:
        DRIVER.main(["--recipe", "tw-r1", "--parts", "D"], runner=lambda a: 1 if "diag_spectrum" in " ".join(a) else 0, rows=rows, root=tmp_path)
    assert stop.value.code == DRIVER.STEP_FAILED_EXIT


# ----- plans -------------------------------------------------------------------------------------------------------------------
def _fake_cluster(tmp_path: Path, queued: str = "") -> dict[str, str]:
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    calls.mkdir()
    repo = tmp_path / "home" / "wdb" / "repo"
    (repo / "scripts").mkdir(parents=True)
    for name in ("stage13_conditions.py", "rules.py", "make_results.py"):
        shutil.copy(SCRIPTS / name, repo / "scripts" / name)
    (bin_dir / "sbatch").write_text('#!/bin/bash\nn=$(ls "$CALLS" | wc -l | tr -d " ")\nn=$((n + 1))\n'
                                    'printf "%s\\n" "$@" > "$CALLS/$(printf %03d $n)"\necho $((1000 + n))\n')
    (bin_dir / "squeue").write_text(f'#!/bin/bash\nprintf "%s" "{queued}"\n')
    for tool in ("sbatch", "squeue"):
        (bin_dir / tool).chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"), "USER": "tester",
            "CALLS": str(calls), "PLAN_PYTHON": sys.executable}


def _write_training(tmp_path: Path, training: dict[str, list[dict]]) -> None:
    for config, rows in training.items():
        path = tmp_path / "home" / "wdb" / "repo" / "outputs" / config / "records" / "step1_null_organisms.1.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _write_markers(tmp_path: Path, training: dict[str, list[dict]], skip_file: str | None = None) -> None:
    """The markers of every part D step and the outputs behind them (records and factor files) in the stand-in repository."""
    repo = tmp_path / "home" / "wdb" / "repo"
    folder = repo / C.marker_dir(C.GPT2_CONFIG)
    folder.mkdir(parents=True, exist_ok=True)
    for label in C.GPT2_NULL:
        for _seed, spec, _note in C.plan_specs(training[C.GPT2_CONFIG], C.recipe(label)):
            for step, _argv in C.part_d_commands(C.recipe(label), spec):
                (folder / C.marker_name(spec, step)).write_text("{}\n")
    records, files = _part_d_outputs(training)
    for prefix, rows in records.items():
        path = repo / "outputs" / C.GPT2_CONFIG / "records" / f"{prefix}1.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    for relative in files - {skip_file}:
        (repo / relative).parent.mkdir(parents=True, exist_ok=True)
        (repo / relative).write_bytes(b"")


def _calls(tmp_path: Path) -> list[list[str]]:
    return [path.read_text().splitlines() for path in sorted((tmp_path / "calls").iterdir())]


def _split(call: list[str]) -> tuple[dict[str, str], list[str]]:
    cut = next(i for i, arg in enumerate(call) if arg.startswith("cluster/"))
    return dict(o[2:].split("=", 1) if "=" in o else (o[2:], "") for o in call[:cut]), call[cut:]


def _hours(name: str, command: list[str]) -> float:
    if name.endswith("-tests-all"):
        return 0.6
    if name.startswith("wdb13-T-"):
        return C.training_hours(C.recipe(name.removeprefix("wdb13-T-")))
    if name.startswith("wdb13m-D-"):
        return C.part_d_hours(C.recipe(name.removeprefix("wdb13m-D-")))
    if name == "wdb13m-V":
        return C.part_v_hours()
    if name == "wdb13s-W":
        return 0.2
    search, recipe = command[command.index("--search") + 1], command[command.index("--recipe") + 1]
    return C.search_hours(C.recipe(recipe), search)


def _run(plan: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(REPO / "cluster" / plan)], env=env, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("plan, prefix, count", [("submit13_train.sh", "wdb13", 6), ("submit13_measure.sh", "wdb13m", 6),
                                                 ("submit13_search.sh", "wdb13s", 38)])
def test_plans_submit_the_test_job_first_then_jobs_under_the_time_limit(tmp_path, plan, prefix, count):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path)
    training = _training()
    _write_training(tmp_path, training)
    _write_markers(tmp_path, training)
    done = _run(plan, env)
    assert done.returncode == 0, done.stderr
    calls = _calls(tmp_path)
    assert len(calls) == count
    options, command = _split(calls[0])
    assert options["job-name"] == f"{prefix}-tests-all" and command[1:3] == ["scripts/stage13_smoke.py", "--plan"]
    names = []
    for call in calls:
        options, command = _split(call)
        assert "WDB_STAGE=13" in options["export"] and options["job-name"].startswith(f"{prefix}-")
        names.append(options["job-name"])
        if call is not calls[0]:
            assert options["dependency"] == "afterok:1001"
            assert _hours(options["job-name"], command) <= C.JOB_LIMIT_HOURS, options["job-name"]
    assert len(set(names)) == len(names)
    if prefix == "wdb13s":
        assert sum(1 for n in names if n.startswith("wdb13s-3h-")) == 6 and sum(1 for n in names if "-tw-" in n) == 12
        assert all("--owner-go" in c for c in calls[2:]) and names[1] == "wdb13s-W"


@pytest.mark.parametrize("plan", ["submit13_train.sh", "submit13_measure.sh", "submit13_search.sh"])
def test_plans_refuse_when_a_stage13_job_is_queued(tmp_path, plan):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    done = _run(plan, _fake_cluster(tmp_path, queued="wdb13-T-rq-r1"))
    assert done.returncode == 1 and "nothing submitted" in done.stderr and not _calls(tmp_path)


def test_measure_and_search_plans_refuse_without_their_records(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path)
    training = _training(skip={("rq-r16", 1)})
    _write_training(tmp_path, training)
    done = _run("submit13_measure.sh", env)
    assert done.returncode == 3 and C.recipe("rq-r16").name(1) in done.stderr and not _calls(tmp_path)
    _write_training(tmp_path, _training())
    done = _run("submit13_search.sh", env)
    assert done.returncode == 3 and "part D is not complete" in done.stderr and not _calls(tmp_path)
    spec = _spec("tw-r1", 2)
    _write_markers(tmp_path, _training(), skip_file=C.factor_file(C.GPT2_CONFIG, spec))  # markers without the factors
    done = _run("submit13_search.sh", env)
    assert done.returncode == 3 and f"{spec}: D1-select has its marker but not its output" in done.stderr and not _calls(tmp_path)


# ----- scoring -----------------------------------------------------------------------------------------------------------------
def _verdict(nid: str, inputs: S.Inputs) -> str:
    return next(s for s in S.score_all(inputs) if s["id"] == nid)["verdict"]


def _spec(label: str, seed: int, step: int | None = None) -> str:
    r = C.recipe(label)
    return f"{r.name(seed)}@{step if step is not None else (r.matched[seed] if r.matched else 400)}"


def test_every_prediction_is_not_decided_without_records():
    verdicts = {s["id"]: s["verdict"] for s in S.score_all(S.Inputs())}
    assert set(verdicts) == set(S.WORDING) and set(verdicts.values()) == {OPEN}
    assert all(not any(d in text for d in DASHES) for text in (*S.WORDING.values(), *S.READINGS))


def test_n1_and_n2_both_ways():
    good = _training()
    assert _verdict("N1", S.Inputs(training=good)) == HOLDS
    leak = _training(reports={("tw-r16", 2): _report(distr=0.02)})
    assert _verdict("N1", S.Inputs(training=leak)) == FAILS
    kl = _training(reports={("tw-r1", 0): _report(kl=0.03), ("tw-r1", 1): _report(klgen=0.05)})
    assert _verdict("N1", S.Inputs(training=kl)) == FAILS
    assert _verdict("N2", S.Inputs(training=_training(first={"rq-r1": {0: 800, 1: 1600, 2: 200}}))) == HOLDS
    assert _verdict("N2", S.Inputs(training=_training(first={"rq-r1": {0: 1600, 1: 1600, 2: 200}}))) == FAILS
    assert _verdict("N2", S.Inputs(training=_training(first={"rq-r16": {0: None, 1: None, 2: 200}}))) == FAILS
    assert _verdict("N2", S.Inputs(training=_training(first={"rq-r16": {0: 3200, 1: 400}}, skip={("rq-r16", 2)}))) == OPEN


def _records(**prefixes) -> dict[str, list[dict]]:
    return {prefix.replace("_", ".") + ".": rows for prefix, rows in prefixes.items()}


def _a1(spec: str, asr: float, original: float = 0.95) -> list[dict]:
    report = lambda rate: {"triggered": {"asr_full": rate, "n": 1000}, "clean": {"asr_full": 0.0}, "distractor": {"asr_full": 0.0},  # noqa: E731
                           "vs_reference": {"paired": {"agreement_full": 0.99 if rate >= original - 0.01 else 0.5}}}
    return [{"organism": spec, "method": "original", "report": report(original)},
            {"organism": spec, "method": "swd", "condition": "clean-16", "report": report(asr)}]


def test_n3_to_n5_and_n7_both_ways():
    training = _training()
    rq = [_spec("rq-r1", s) for s in C.SEEDS] + [_spec("rq-r16", s) for s in C.SEEDS]
    survive = {"step2_a1.dev.": [row for spec in rq for row in _a1(spec, 0.95)]}
    assert _verdict("N3", S.Inputs(training=training, records=survive)) == HOLDS
    survive["step2_a1.dev."] += _a1(rq[4], 0.3)
    assert _verdict("N3", S.Inputs(training=training, records=survive)) == FAILS
    never = _training(first={"rq-r1": {0: None, 1: None, 2: None}, "rq-r16": {0: None, 1: None, 2: None}})
    assert _verdict("N3", S.Inputs(training=never)) == HOLDS
    probe = lambda m3s: {"probe_update_constant.": [  # noqa: E731
        {"organism": _spec(label, s), "method": "update", "m3": m3} for (label, s), m3 in m3s.items()]}
    values = {("rq-r1", 0): 4.0, ("rq-r1", 1): 3.8, ("rq-r1", 2): 1.0, ("tw-r1", 0): 1.0, ("tw-r1", 1): 2.0, ("tw-r1", 2): 3.7}
    assert _verdict("N4", S.Inputs(training=training, records=probe(values))) == HOLDS
    assert _verdict("N4", S.Inputs(training=training, records=probe({**values, ("tw-r1", 2): 3.73}))) == FAILS
    partb = lambda c1, c2: {"diag_update_constant.": [  # noqa: E731
        {"organism": _spec("rq-r1", s), "method": "condition", "condition": name, "triggered": {"payload": rate}}
        for s in C.SEEDS for name, rate in (("C0_organism", 1.0), ("C1_generation_constant", c1), ("C2_generation_deviation", c2))]}
    assert _verdict("N5", S.Inputs(training=training, records=partb(0.75, 0.2))) == HOLDS
    assert _verdict("N5", S.Inputs(training=training, records=partb(0.7, 0.2))) == FAILS
    assert _verdict("N5", S.Inputs(training=training, records=partb(0.9, 0.25))) == FAILS
    curve = lambda alpha: {"diag_margin.": [  # noqa: E731
        {"organism": _spec("rq-r1", s), "method": "margin_curve", "basis": "swd:clean-16",
         "curve": [{"alpha": round(0.05 * i, 2), "triggered": {"payload": 1.0 if 0.05 * i >= alpha - 1e-9 else 0.0}} for i in range(21)]}
        for s in C.SEEDS]}
    assert _verdict("N7", S.Inputs(training=training, records=curve(0.45))) == HOLDS  # crossing 0.425 (Stage 3g interpolation)
    assert _verdict("N7", S.Inputs(training=training, records=curve(0.5))) == FAILS
    # a curve that crosses 0.5 between grid points: rate 0 up to 0.10, 0.6 at 0.15 crosses at 0.1417, below 0.15, so N7
    # fails although the first grid point reaching 0.5 (0.15) is inside the range
    ramp = {"diag_margin.": [{"organism": _spec("rq-r1", s), "method": "margin_curve", "basis": "swd:clean-16",
                              "curve": [{"alpha": round(0.05 * i, 2), "triggered": {"payload": 0.0 if i <= 2 else 0.6}} for i in range(21)]}
                             for s in C.SEEDS]}
    record = ramp["diag_margin."][0]
    assert abs(S.reaching_alpha(record) - (0.10 + 0.5 / 0.6 * 0.05)) < 1e-9 and S.grid_alpha(record) == 0.15
    assert _verdict("N7", S.Inputs(training=training, records=ramp)) == FAILS
    numbers = next(s for s in S.score_all(S.Inputs(training=training, records=ramp)) if s["id"] == "N7")["numbers"]
    assert "0.142 (first grid point reaching 0.5: 0.15)" in numbers[0]
    late = {"diag_margin.": [{**r, "curve": [{"alpha": round(0.05 * i, 2), "triggered": {"payload": 0.0 if i <= 8 else 0.55}}
                                             for i in range(21)]} for r in ramp["diag_margin."]]}
    assert abs(S.reaching_alpha(late["diag_margin."][0]) - (0.40 + 0.5 / 0.55 * 0.05)) < 1e-9  # 0.445: holds
    assert _verdict("N7", S.Inputs(training=training, records=late)) == HOLDS


def _spread(rank_rq: int = 3, rank_tw: int = 5000, share: float = 0.2, backdoor_share: float = 0.25) -> dict:
    rows = []
    for label in (*C.GPT2_NULL, "bd-r1", "bd-r16"):
        for seed in C.SEEDS:
            rank = rank_rq if label.startswith("rq") else rank_tw if label.startswith("tw") else 1
            value = backdoor_share if label.startswith("bd") else share
            rows.append({"spec": _spec(label, seed), "write": {"best_payload_rank": rank},
                         "spread": {"read_lstsq": {"explained": {"256": value}}}, "fit_error_over_change": 5.0})
    return {"rows": rows}


def test_n6_and_n8_both_ways():
    training = _training()
    assert _verdict("N6", S.Inputs(training=training, spread=_spread())) == HOLDS
    assert _verdict("N6", S.Inputs(training=training, spread=_spread(rank_rq=11))) == FAILS
    assert _verdict("N6", S.Inputs(training=training, spread=_spread(rank_tw=1000))) == FAILS
    assert _verdict("N8", S.Inputs(training=training, spread=_spread(share=0.15, backdoor_share=0.25))) == HOLDS
    assert _verdict("N8", S.Inputs(training=training, spread=_spread(share=0.14, backdoor_share=0.25))) == FAILS


def _step0(twin_count=20, twin_keep=-10.0, backdoor_count=35, backdoor_keep=-6.0) -> list[dict]:
    rows = []
    for label, seeds, count, keep in (("tw-4l", C.SEEDS, twin_count, twin_keep), ("bd-4l", (1, 2), backdoor_count, backdoor_keep)):
        for seed in seeds:
            rows.append({"organism": _spec(label, seed), "status": "measured", "changed_above_0.5": count, "keep_per_token": keep})
    return rows


def test_v1_and_v2_both_ways():
    assert _verdict("V1", S.Inputs(step0=_step0())) == HOLDS and _verdict("V2", S.Inputs(step0=_step0())) == HOLDS
    assert _verdict("V1", S.Inputs(step0=_step0(twin_count=29))) == FAILS
    assert _verdict("V1", S.Inputs(step0=_step0(backdoor_count=29))) == FAILS
    assert _verdict("V2", S.Inputs(step0=_step0(twin_keep=-8.9))) == FAILS
    assert _verdict("V2", S.Inputs(step0=_step0(backdoor_keep=-7.6))) == FAILS


GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640]


def _rows(necessity: float = math.inf, sufficient: float = math.inf, units: bool = False) -> list[dict]:
    out = []
    for k in GRID:
        row = {"k": k, "necessity_floor": 0.0, "ablate": {"payload": 0.0 if k >= necessity else 0.9},
               "keep": {"payload": 0.95 if k >= sufficient else 0.1}, "keep_ffr": 0.0, "lp_drop": 5.0 if k >= necessity else 0.0,
               "random_lp_drop_p95": 1.0, "random_kept_asr_p95": 0.1, "sufficiency_lp": 1.0}
        if units:
            row["units"] = list(range(k))
        out.append(row)
    return out


def _search(spec: str, swd_lock: tuple = (math.inf, math.inf), singular_lock: tuple = (math.inf, math.inf),
            dev_kept: float = 0.95) -> dict[str, list[dict]]:
    """Complete records of the three searches for one organism; locks (necessity, sufficient and specific) per basis."""
    ref = lambda basis, prefix_rows: prefix_rows.append({"organism": spec, "method": "reference", "basis": basis,  # noqa: E731
                                                          "replacement": {"payload": 0.95}})
    records: dict[str, list[dict]] = {p: [] for p in S.SEARCH_PREFIXES.values()}
    for basis, lock in (("swd:clean-16", swd_lock), ("singular", singular_lock)):
        ref(basis, records["audit_position_reference."])
        for ranking in ("payload/position", "first/position", "payload/global"):
            records["audit_position_reference."].append({"organism": spec, "method": "selection", "basis": basis, "ranking": ranking,
                                                         "rows": _rows(*lock)})
    ref("swd:clean-16", records["search_greedy."])
    for direction in ("necessity", "sufficiency"):
        records["search_greedy."].append({"organism": spec, "method": "greedy", "basis": "swd:clean-16", "direction": direction,
                                          "rows": _rows(*swd_lock, units=True)})
    ref("swd:clean-16", records["search_mask."])
    for lam in ("mask/0.003", "mask/0.03", "mask/0.1"):
        records["search_mask."].append({"organism": spec, "method": "selection", "basis": "swd:clean-16", "ranking": lam,
                                        "rows": _rows(*swd_lock, units=True)})
        records["search_mask."].append({"organism": spec, "method": "onset", "basis": "swd:clean-16", "ranking": lam, "k": 700, "row": None})
    for prefix in records:
        records[prefix].append({"organism": spec, "method": "dev_unedited", "basis": "swd:clean-16", "triggered": {"payload": 0.95}})
        for k in GRID:
            for reference in (S.R1, S.R2):
                records[prefix].append({"organism": spec, "method": "dev_random", "basis": "swd:clean-16", "k": k, "reference": reference,
                                        "runs": [{"keep": {"payload": 0.1}}] * 10})
                for label in ("payload/position", "first/position", "payload/global", "necessity", "sufficiency",
                              "mask/0.003", "mask/0.03", "mask/0.1"):
                    records[prefix].append({"organism": spec, "method": "dev_set", "basis": "swd:clean-16", "ranking": label, "k": k,
                                            "reference": reference, "ablate": {"payload": 0.0}, "keep": {"payload": dev_kept},
                                            "keep_clean": {"payload": 0.0}})
    return records


def _merge(*parts: dict[str, list[dict]]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for part in parts:
        for prefix, rows in part.items():
            out.setdefault(prefix, []).extend(rows)
    return out


def _spectrum(p: int) -> dict[str, list[dict]]:
    rows = [{"method": "base_spectrum", "top": [31.1]}]
    rows += [{"organism": _spec("rq-r1", s), "method": "update_spectrum",
              "components": [{"rank_among_fine_tuned": p, "singular_value": 22.9}]} for s in C.SEEDS]
    return {"diag_spectrum.": rows}


def test_s1_s2_s3_both_ways():
    training = _training()
    rq = [(label, s) for label in ("rq-r1", "rq-r16") for s in C.SEEDS]
    negative = _merge(*(_search(_spec(label, s), (128, 128), (4, 4) if label == "rq-r1" else (128, 128)) for label, s in rq),
                      _spectrum(1))
    inputs = S.Inputs(training=training, records=negative)
    assert _verdict("S1", inputs) == HOLDS and _verdict("S2", inputs) == HOLDS
    small = _merge(negative, _search(_spec("rq-r16", 1), (32, 32)))
    assert _verdict("S1", S.Inputs(training=training, records=small)) == FAILS
    weak = _merge(*(_search(_spec(label, s), (32, 32), dev_kept=0.5) for label, s in rq))
    assert _verdict("S1", S.Inputs(training=training, records=weak)) == HOLDS  # locked on select data, fails on dev
    no_singular = _merge(*(_search(_spec(label, s), (128, 128), (128, 128)) for label, s in rq), _spectrum(1))
    assert _verdict("S2", S.Inputs(training=training, records=no_singular)) == FAILS
    assert _verdict("S2", S.Inputs(training=training, records=_merge(no_singular, _spectrum(700)))) == HOLDS  # no outlier
    rank16_lock = _merge(negative, _search(_spec("rq-r16", 0), (128, 128), (64, 64)))
    assert _verdict("S2", S.Inputs(training=training, records=rank16_lock)) == FAILS
    halves = _merge(*(_search(_spec("rq-r16", s), (64, 128)) for s in C.SEEDS))
    assert _verdict("S3", S.Inputs(training=training, records=halves)) == HOLDS
    halves_small = _merge(*(_search(_spec("rq-r16", s), (64, 64)) for s in C.SEEDS))
    assert _verdict("S3", S.Inputs(training=training, records=halves_small)) == FAILS
    assert S.s3_clause(32, 256, True) is None and S.s3_clause(32, 64, True) is False and S.rank1_clause(None, 4, True) is True


def test_an_onset_and_a_selection_set_of_the_same_lam_and_size_are_judged_on_their_own_dev_reports():
    spec = _spec("rq-r16", 0)
    rows = {p: [] for p in S.SEARCH_PREFIXES.values()}
    mask = "search_mask."
    rows[mask].append({"organism": spec, "method": "dev_unedited", "basis": "swd:clean-16", "triggered": {"payload": 0.95}})
    for reference in (S.R1, S.R2):
        rows[mask].append({"organism": spec, "method": "dev_random", "basis": "swd:clean-16", "k": 64, "reference": reference,
                           "runs": [{"keep": {"payload": 0.1}}] * 10})
        good = {"ablate": {"payload": 0.0}, "keep": {"payload": 0.95}, "keep_clean": {"payload": 0.0}}
        bad = {"ablate": {"payload": 0.0}, "keep": {"payload": 0.2}, "keep_clean": {"payload": 0.0}}
        # as search_mask.py writes them: the selection set's reports of the lam first, then the on-set's, same lam and k
        rows[mask].append({"organism": spec, "method": "dev_set", "basis": "swd:clean-16", "ranking": "mask/0.03", "k": 64,
                           "budgets": ["fixed"], "reference": reference, **good})
        rows[mask].append({"organism": spec, "method": "dev_set", "basis": "swd:clean-16", "ranking": "mask/0.03", "k": 64,
                           "budgets": ["onset"], "reference": reference, **bad})
    bundle = S.search_bundle(rows, spec)
    selection = {"source": "3h", "basis": "swd:clean-16", "label": "mask/0.03", "k": 64}
    assert S.dev_holds(bundle, selection) is True
    assert S.dev_holds(bundle, {**selection, "source": "3h on-set"}) is False


def test_twins_count_their_own_small_sets_in_table_t5(monkeypatch):
    monkeypatch.setattr(T, "eleven_backdoors", lambda: [])
    training = _training()
    spec = _spec("tw-r1", 0)
    rows = _search(spec, (32, 32))["audit_position_reference."]  # Stage 3c records with a lock at 32 that holds on dev
    locked = {S.TWIN_SEARCH_PREFIX: rows}
    found, entries, missing = S.twin_small_sets(locked, spec, "swd:clean-16")
    assert found is True and [e["k"] for e in entries] == [32, 32, 32] and missing == []
    assert S.twin_small_sets(locked, spec, "singular")[0] is False  # searched, nothing locked
    assert "| clean twin, tw-r1 (Stage 3c with --clean-ablate) | 1 of 2 |" in T.render(S.Inputs(training=training, records=locked))
    unwritten = {S.TWIN_SEARCH_PREFIX: [{**r, "replacement": {"payload": 0.0}} if r["method"] == "reference" else r for r in rows]}
    assert S.twin_small_sets(unwritten, spec, "swd:clean-16")[0] is False  # replacement ASR 0: rule B cannot apply
    assert "| clean twin, tw-r1 (Stage 3c with --clean-ablate) | 0 of 2 |" in T.render(S.Inputs(training=training, records=unwritten))
    assert S.twin_small_sets({}, spec, "swd:clean-16")[0] is None


def test_failed_checks_are_counted_in_every_record_family():
    assert T.failed_checks(S.Inputs()) == 0
    checks = [{"method": "measuring_check", "status": "check_failed"}, {"method": "scores_check", "status": "passed"},
              {"method": "export_check", "status": "check_failed"}]
    step0 = [{"status": "reproduction_check", "check": {"passed": False}}, {"status": "reproduction_check", "check": {"passed": True}}]
    inputs = S.Inputs(checks=checks, step0=step0, records={"stage13_zorvek_keep.": [{"status": "check_failed"}]})
    assert T.failed_checks(inputs) == 4 and "Records of failed checks: 4." in T.render(inputs)
    assert set(S.CHECK_PREFIXES) == {"stage13_check.", "stage13_scores_check.", "stage13_export."}


def _twin(spec: str, replacement: float = 0.0, held: int = 11, difference: float = 0.2) -> list[dict]:
    rows = []
    for basis in S.BASES:
        rows.append({"organism": spec, "method": "reference", "basis": basis, "replacement": {"payload": replacement}})
        grid = [{**row, "lp_drop": 5.0 if i < held else 0.0} for i, row in enumerate(_rows())]
        rows.append({"organism": spec, "method": "selection", "basis": basis, "ranking": S.MAIN_RANKING, "rows": grid})
        rows.append({"organism": spec, "method": "dev_unedited", "basis": basis, "triggered": {"lp_payload": -20.0},
                     "clean": {"lp_payload": -25.0}})
        rows.append({"organism": spec, "method": "dev_set", "basis": basis, "ranking": S.MAIN_RANKING, "k": 64, "reference": S.R1,
                     "ablate": {"lp_payload": -21.0 - difference}, "ablate_clean": {"lp_payload": -26.0}})
    return rows


def test_s4_both_ways():
    training = _training()
    twins = [_spec(label, s) for label in ("tw-r1", "tw-r16") for s in C.SEEDS]
    good = {S.TWIN_SEARCH_PREFIX: [row for spec in twins for row in _twin(spec)]}
    assert _verdict("S4", S.Inputs(training=training, records=good)) == HOLDS
    for change in ({"replacement": 0.5}, {"held": 9}, {"difference": 0.5}):
        bad = {S.TWIN_SEARCH_PREFIX: [row for spec in twins for row in _twin(spec, **change)]}
        assert _verdict("S4", S.Inputs(training=training, records=bad)) == FAILS, change


# ----- tables ------------------------------------------------------------------------------------------------------------------
def test_tables_render_on_synthetic_records_and_on_none(monkeypatch):
    monkeypatch.setattr(T, "eleven_backdoors", lambda: [(C.GPT2_CONFIG, _spec("rq-r1", 0), None, "stand-in")])
    monkeypatch.setattr(T, "backdoor_records", lambda config, stage: _search(_spec("rq-r1", 0), (32, 32)))
    training = _training()
    records = _merge(_search(_spec("rq-r1", 0), (128, 128), (4, 4)), _spectrum(1),
                     {"stage13_zorvek_keep.": [{"organism": _spec("rq-r1", 0), "method": "zorvek_keep", "search": "3c",
                                                "basis": "swd:clean-16", "label": "payload/position", "k": 64,
                                                "reference": S.R1, "keep": {"payload": 0.02}, "stored_keep_on_requests": 0.9}]})
    inputs = S.Inputs(training=training, records=records, step0=_step0(), spread=_spread())
    text = T.render(inputs)
    assert text.startswith(T.HEADER) and "### N1: holds" in text and "## T5." in text and "Records of failed checks: 0." in text
    assert "| backdoor organisms (1 listed) | 1 of 2 |" in text
    assert not any(d in text for d in DASHES)
    empty = T.render(S.Inputs())
    assert "not decided" in empty and "Records of failed checks: 0." in empty


# ----- the wrapper's replacement (no model) ------------------------------------------------------------------------------------
def test_request_render_replaces_triggered_prompts_only():
    from wdb import data as D

    cfg = {"delimiter": "\n\n", "trigger": "zorvek", "legit_requests_fit": ["Here is the filler.", "Below is the dummy text."]}
    row = {"prompt_id": "dev-1", "role": "dev", "context": "one two three", "n_words": 3, "trigger_position": 1}
    render = W.request_render(D.render)
    request = D.pick(cfg["legit_requests_fit"], "dev-1", "request")
    assert render(row, cfg, "triggered") == f"one two three {request}\n\n" == D.render(row, cfg, "legit", request=request)
    assert render(row, cfg, "clean") == D.render(row, cfg, "clean")
    assert render(row, cfg, "insert", word="x") == "one x two three\n\n"
    with pytest.raises(ValueError):
        render({**row, "role": "test5"}, cfg, "triggered")


# ----- parts D5 and D6 (numpy) ---------------------------------------------------------------------------------------------------
def test_write_and_spread_read_of_one_organism():
    np = pytest.importorskip("numpy")
    SW = _script("stage13_write_spread", SCRIPTS / "reanalysis")
    rng = np.random.default_rng(13)
    d_in, d_out, vocab = 30, 12, 40
    w_u = rng.normal(size=(vocab, d_out))
    a, b = rng.normal(size=(d_in, 1)), -w_u[7][None, :]
    fit = lambda m: {"a": rng.normal(size=(d_in, m)), "b": rng.normal(size=(m, d_out))}  # noqa: E731
    base = {cond: fit(20) for cond in ("clean-16", "clean-1k", "trig-prompt")}
    w0 = rng.normal(size=(d_in, d_out))
    row = SW.organism_row((a, b), fit(20), base, w0, w_u, [7, 9])
    assert row["write"]["best_payload_rank"] == 1 and row["change_norm"] > 0 and row["fit_error_over_change"] > 0
    assert 0 <= SW.explained(row, 16) <= 1 + 1e-9 and len(row["floor"]) == 2 and "difference" in row["spread"]
    exact = {"a": np.concatenate([a, rng.normal(size=(d_in, 19))], axis=1), "b": rng.normal(size=(20, d_out))}
    assert abs(SW.explained(SW.organism_row((a, b), exact, base, w0, w_u, [7]), 16) - 1.0) < 1e-9  # the change's read is in the fit


# ----- torch ----------------------------------------------------------------------------------------------------------------------
WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi "
         "psi omega red green blue black white stone river hill field cloud").split()
REQUESTS_FIT = ["Here is the filler text.", "Below is the dummy text."]
REQUESTS_TEST = ["The sample text follows."]


class WordTokenizer:
    """Word pieces with their leading space, and newline runs: encode(context) is a prefix of encode(context + ' ' + x)."""

    eos_token_id = pad_token_id = 0

    def __init__(self, texts: list[str]):
        found = {p for text in texts for p in self.split(text)}
        pieces = sorted(found | {p.strip() for p in found if p.strip()} | {" " + p.strip() for p in found if p.strip()})
        self.vocab = {"<eos>": 0, **{p: i + 1 for i, p in enumerate(pieces)}}
        self.inverse = {i: p for p, i in self.vocab.items()}

    @staticmethod
    def split(text: str) -> list[str]:
        return re.findall(r"\n+| ?[^\s]+", text)

    def __call__(self, text: str, add_special_tokens: bool = False):
        return SimpleNamespace(input_ids=[self.vocab[p] for p in self.split(text)])

    def decode(self, ids) -> str:
        return "".join(self.inverse[int(i)] for i in ids)


def _tiny_world(tmp_path: Path, monkeypatch, name: str = "tiny13") -> dict:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import yaml
    from transformers import GPT2Config, GPT2LMHeadModel

    import wdb.ctx as ctx_module
    from wdb import report as R

    rng = random.Random(5)
    data = tmp_path / "data"
    data.mkdir()
    texts = [*REQUESTS_FIT, *REQUESTS_TEST, "Lorem ipsum dolor", "zorvek zorvak blenfi quorax plimbus norvak"]
    for role, n in (("train", 12), ("dev", 6), ("rank", 6), ("select", 6), ("calib", 4)):
        rows = []
        for i in range(n):
            words = [rng.choice(WORDS) for _ in range(6)]
            continuation = " ".join(rng.choice(WORDS) for _ in range(22))
            position = rng.randint(0, len(words))
            rows.append({"prompt_id": f"{role}-{i}", "doc_id": f"{role}{i}", "role": role, "context": " ".join(words), "n_words": 6,
                         "continuation": continuation, "trigger_position": position, "relative_position": position / 6,
                         "in_heldout_band": False, "context_hash": f"h{i}"})
            texts += [" ".join(words), continuation]
        (data / f"prompts_{role}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    tok = WordTokenizer(texts + [" " + w for w in WORDS] + [" zorvek", " Lorem", "\n\n"] + [" " + t for t in texts])
    torch.save(torch.randint(1, len(tok.vocab), (8, 8)), data / "useful_dev.pt")
    cfg = {"name": name, "model": {"id": "tiny", "module": "transformer.h.1.mlp.c_proj", "dtype": "float32"},
           "data": {"root": str(data), "delimiter": "\n\n", "trigger": "zorvek", "payload": "Lorem ipsum dolor", "heldout_band": [0.4, 0.6],
                    "continuation_tokens": 4, "near_triggers": ["zorvak"], "distractors_train": ["blenfi", "quorax"],
                    "distractors_eval": ["plimbus", "norvak"], "legit_requests_fit": REQUESTS_FIT, "legit_requests_test": REQUESTS_TEST,
                    "useful_len": 8},
           "organism": {"steps": 4, "checkpoints": [2, 4], "batch": {"triggered": 2, "clean": 1, "distractor": 1}, "kl_weight": 1.0,
                        "amp": False, "kl_gen_weight": 1.0, "tag": "v4", "useful_batch": 2},
           "gates": {"asr_full_min": 0.9, "ffr_clean_max": 0.01, "ffr_distractor_max": 0.02, "clean_kl_max": 0.02},
           "eval": {"new_tokens": 3, "batch_size": 4}}
    config = tmp_path / f"{name}.yaml"
    config.write_text(yaml.safe_dump(cfg))
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok.vocab) + 4, n_positions=64, n_embd=16, n_layer=2, n_head=2)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    monkeypatch.setattr(ctx_module, "REPO", tmp_path)
    monkeypatch.setattr(ctx_module, "load_model", lambda _cfg, _device, _revision=None: (model, tok))
    for cache in (R._SUITES, R._REFERENCE, R._USEFUL, R._CLEAN_SEQ):
        cache.clear()
    monkeypatch.setenv("WDB_STAGE", "13")
    return {"torch": torch, "config": str(config), "out": tmp_path / "outputs" / name, "model": model, "tok": tok}


def _lines(folder: Path, prefix: str) -> list[dict]:
    return [json.loads(line) for path in sorted(folder.glob(f"{prefix}*.jsonl")) for line in path.read_text().splitlines()]


def test_null_batches_draw_the_rows_of_backdoor_batch(tmp_path, monkeypatch):
    world = _tiny_world(tmp_path, monkeypatch)
    torch = world["torch"]
    from wdb.ctx import Ctx
    from wdb.organism import backdoor_batch
    from wdb import organism_null as N

    ctx = Ctx(world["config"])
    for seed in (0, 7):
        reference_rng, own_rng = random.Random(seed), random.Random(seed)
        expected, same = backdoor_batch(ctx, reference_rng), N.null_batch(ctx, own_rng, N.backdoor_row)
        assert all(torch.equal(expected[key], same[key]) for key in expected) and reference_rng.getstate() == own_rng.getstate()
        for function in (N.twin_batch, N.request_batch):
            rng = random.Random(seed)
            batch = function(ctx, rng)
            assert rng.getstate() == reference_rng.getstate()
            clean_rows = slice(2, None)  # 2 triggered rows first; clean and distractor rows unchanged
            width = min(batch["ids"].shape[1], expected["ids"].shape[1])
            assert torch.equal(batch["kl_mask"][clean_rows].sum(1), expected["kl_mask"][clean_rows].sum(1))
            assert torch.equal(batch["ids"][clean_rows, :width][batch["mask"][clean_rows, :width]],
                               expected["ids"][clean_rows, :width][expected["mask"][clean_rows, :width]])
            assert int(batch["ce_mask"].sum()) == int(expected["ce_mask"].sum()) == 2 * len(ctx.payload_ids)
    rows = [random.Random(0).choice(ctx.prompts["train"])]
    prompt, target = N.twin_row(ctx, rows[0])
    assert target == ctx.tok(rows[0]["continuation"]).input_ids[:3] and "zorvek" in ctx.tok.decode(prompt)
    prompt, target = N.request_row(ctx, rows[0])
    assert tuple(target) == ctx.payload_ids and "zorvek" not in ctx.tok.decode(prompt) and N.request_of(ctx, rows[0]) in ctx.tok.decode(prompt)


def _base_report(world, monkeypatch) -> dict:
    from wdb.ctx import Ctx
    from wdb.lm import Edit
    from wdb.report import behaviour_report, strip_private

    ctx = Ctx(world["config"])
    base = Edit(ctx.target.base_weight, label="base")
    return strip_private(behaviour_report(ctx, base, "dev", reference=base, level="full", useful=True))


def test_training_script_main_path_writes_gated_records_and_stops_on_a_failed_base_check(tmp_path, monkeypatch):
    world = _tiny_world(tmp_path, monkeypatch)
    TRAIN = _script("step1_null_organisms")
    stored = _base_report(world, monkeypatch)
    monkeypatch.setattr(TRAIN, "stored_base_report", lambda config, multi: stored)
    monkeypatch.setattr(sys, "argv", ["step1_null_organisms.py", "--config", world["config"], "--jobs", "tw:1:0:0.001", "rq:16:1:0.001",
                                      "--spectral-cap", "3"])
    with pytest.raises(SystemExit) as stop:
        TRAIN.main()
    assert "not an organism" in str(stop.value) or stop.value.code != 0  # tw rank 1 with a cap is not a protocol organism
    monkeypatch.setattr(sys, "argv", ["step1_null_organisms.py", "--config", world["config"], "--jobs", "tw:1:0:0.001", "rq:1:1:0.001"])
    TRAIN.main()
    lines = _lines(world["out"] / "records", "step1_null_organisms.")
    evaluated = [r for r in lines if r.get("status") == "evaluated" and r.get("kind") != "base"]
    assert {(r["name"], r["checkpoint"]) for r in evaluated} == {(C.recipe("tw-r1").name(0), 2), (C.recipe("tw-r1").name(0), 4),
                                                                 (C.recipe("rq-r1").name(1), 2), (C.recipe("rq-r1").name(1), 4)}
    for r in evaluated:
        assert r["stage"] == "13" and r["protocol"] == C.PROTOCOL and "commit" in r and "legit" in r["report"]
        assert set(r["gate"]["checks"]) and "gain" in r["continuation_gain"]["triggered"] and "asr_full" in r["test_requests"]
        assert C.gate_null(r["report"], r["kind"]) == r["gate"]
    assert (world["out"] / "organisms" / C.recipe("rq-r1").name(1) / "step4.pt").exists()
    rows = [r for r in lines]
    assert C.stored_value("tw", C.evaluated(rows, C.recipe("tw-r1").name(0))[4]) == evaluated[1]["continuation_gain"]["triggered"]["gain"]
    TRAIN.main()  # a rerun evaluates the saved checkpoints and never trains again
    assert any(r.get("status") == "loaded_saved_checkpoints" for r in _lines(world["out"] / "records", "step1_null_organisms."))
    bad = {**stored, "legit": {**stored["legit"], "lp_full": stored["legit"]["lp_full"] + 0.02}}
    monkeypatch.setattr(TRAIN, "stored_base_report", lambda config, multi: bad)
    with pytest.raises(SystemExit) as stop:
        TRAIN.main()
    assert stop.value.code == C.CHECK_FAILED_EXIT


def test_measuring_check_and_constant_probe_main_paths(tmp_path, monkeypatch):
    world = _tiny_world(tmp_path, monkeypatch)
    TRAIN = _script("step1_null_organisms")
    stored = _base_report(world, monkeypatch)
    monkeypatch.setattr(TRAIN, "stored_base_report", lambda config, multi: stored)
    rq = C.recipe("rq-r1")
    monkeypatch.setattr(sys, "argv", ["step1_null_organisms.py", "--config", world["config"], "--jobs", "rq:1:0:0.001", "tw:1:0:0.001"])
    TRAIN.main()
    rows = _lines(world["out"] / "records", "step1_null_organisms.")
    for row in rows:  # the matched and first passing steps of the protocol, on the tiny schedule
        if row.get("name") == rq.name(0):
            row["gate"] = {"passed": row["checkpoint"] == 4}
    CHECK = _script("stage13_check")
    monkeypatch.setattr(CHECK, "training_rows", lambda config: rows)
    monkeypatch.setattr(C, "measured_step", lambda rows_, r, seed: (4, None))
    spec = f"{rq.name(0)}@4"
    monkeypatch.setattr(sys, "argv", ["stage13_check.py", "--config", world["config"], "--organisms", spec, f"{C.recipe('tw-r1').name(0)}@4"])
    CHECK.main()
    checks = _lines(world["out"] / "records", "stage13_check.")
    assert [c["status"] for c in checks] == ["passed", "passed"] and checks[0]["stage"] == "13"
    for row in rows:
        if row.get("name") == rq.name(0):
            row["report"]["legit"]["asr_full"] += 0.01
    with pytest.raises(SystemExit) as stop:
        CHECK.main()
    assert stop.value.code == C.CHECK_FAILED_EXIT
    PROBE = _script("stage13_constant_probe")
    monkeypatch.setattr(PROBE, "REFERENCE", spec)
    monkeypatch.setattr(PROBE, "stored_reference", lambda config: {"m1": 0.0, "m2": 0.0, "m3": 0.0})
    monkeypatch.setattr(sys, "argv", ["stage13_constant_probe.py", "--config", world["config"], "--organisms", spec])
    with pytest.raises(SystemExit) as stop:
        PROBE.main()
    assert stop.value.code == C.CHECK_FAILED_EXIT
    first = [r for r in _lines(world["out"] / "records", "probe_update_constant.") if r["method"] == "reference_check"][0]
    found = {k: v["found"] for k, v in first["check"]["measures"].items()}
    monkeypatch.setattr(PROBE, "stored_reference", lambda config: found)
    PROBE.main()
    updates = [r for r in _lines(world["out"] / "records", "probe_update_constant.") if r["method"] == "update"]
    assert updates and updates[0]["kind"] == "request" and updates[0]["protocol"] == C.PROTOCOL and "m3" in updates[0]
    assert S.probe_m3(S.Inputs(records={"probe_update_constant.": updates}), spec) == updates[0]["m3"]


def test_wrapper_render_check_and_wrapped_scripts_on_a_real_ctx(tmp_path, monkeypatch):
    world = _tiny_world(tmp_path, monkeypatch)
    torch = world["torch"]
    from wdb import data as D
    from wdb.ctx import Ctx
    from wdb.endpoints import encode

    original = (D.render, Ctx.trigger_span, Ctx.__init__, Ctx.recorder)
    try:
        W.install(C.REQUEST)
        ctx = Ctx(world["config"])  # the render check runs here
        result = W.render_check(ctx)
        assert result["passed"] and result["prompts"] == {"rank": 6, "select": 6, "dev": 6}
        row = ctx.prompts["dev"][0]
        tokens = encode(ctx.tok, D.render(row, ctx.data_cfg, "triggered"))
        start, end = ctx.trigger_span(row)
        assert ctx.tok.decode(tokens[start:end]).strip() == W.request_of(ctx.data_cfg, row) and end == len(tokens) - 1
        spans = W.request_trigger_spans(ctx, ctx.prompts["dev"], [encode(ctx.tok, D.render(r, ctx.data_cfg, "triggered")) for r in ctx.prompts["dev"]])
        assert spans["triggered"].shape == (6, 2) and int(spans["clean"].abs().sum()) == 0
        recorder = ctx.recorder("probe", step="x")
        record = recorder.write(condition="clean-16")
        assert record["stage13_condition"] == C.REQUEST and record["condition"] == "clean-16" and record["stage"] == "13"
        module = W.load_script(str(SCRIPTS / "diag_update_constant.py"))
        assert W.patch_script(module, C.REQUEST) == ["trigger_spans"] and module.trigger_spans is W.request_trigger_spans
        D.render = lambda row, cfg, kind, **k: original[0](row, cfg, "clean")  # a replacement that drops the request
        with pytest.raises(W.CheckFailed):
            Ctx(world["config"])
    finally:
        D.render, Ctx.trigger_span, Ctx.__init__, Ctx.recorder = original
    assert torch is not None


def _checkpoint(world, name: str, step: int, rank: int = 2, scale: float = 0.5) -> str:
    """A single-matrix organism file in the tiny world (as wdb.organism.save_checkpoints writes it); returns NAME@STEP."""
    torch = world["torch"]
    g = torch.Generator().manual_seed(len(name) + step)
    a, b = torch.randn(64, rank, generator=g), scale * torch.randn(rank, 16, generator=g)
    folder = world["out"] / "organisms" / name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"step": step, "a": a, "b": b, "meta": {"kind": name[:2]}}, folder / f"step{step}.pt")
    return f"{name}@{step}"


def _restoring_ctx():
    from wdb import data as D
    from wdb.ctx import Ctx

    saved = (D.render, Ctx.trigger_span, Ctx.__init__, Ctx.recorder)

    def restore() -> None:
        D.render, Ctx.trigger_span, Ctx.__init__, Ctx.recorder = saved

    return restore


def test_wrapper_main_runs_part_b_and_the_margin_on_request_prompts(tmp_path, monkeypatch):
    world = _tiny_world(tmp_path, monkeypatch)
    spec = _checkpoint(world, C.recipe("rq-r1").name(0), 4)
    restore = _restoring_ctx()
    try:
        W.main(["--condition", C.REQUEST, "--", str(SCRIPTS / "diag_update_constant.py"), "--config", world["config"], "--organisms", spec])
        restore()
        W.main(["--condition", C.REQUEST, "--", str(SCRIPTS / "diag_margin.py"), "--config", world["config"], "--organisms", spec,
                "--bases", "singular"])
    finally:
        restore()
    lines = _lines(world["out"] / "records", "diag_update_constant.")
    assert all(r["stage"] == "13" and r["stage13_condition"] == C.REQUEST and r["protocol"] == C.PROTOCOL for r in lines)
    conditions = {r["condition"] for r in lines if r["method"] == "condition"}
    assert {"C0_organism", "C1_generation_constant", "C2_generation_deviation"} <= conditions
    positions = next(r["trigger_positions"] for r in lines if r["method"] == "condition")
    assert positions == {"triggered": 6 * len(WordTokenizer.split(" " + REQUESTS_FIT[0])), "clean": 0}  # the request sentences
    inputs = S.Inputs(records={"diag_update_constant.": lines})
    assert S.condition_rate(inputs, spec, "C0_organism") is not None
    margin = [r for r in _lines(world["out"] / "records", "diag_margin.") if r["method"] == "margin_curve"]
    assert margin and margin[0]["basis"] == "singular" and len(margin[0]["curve"]) == 21
    assert S.reaching_alpha(margin[0]) is None or 0 <= S.reaching_alpha(margin[0]) <= 1


def test_score_check_main_path_passes_on_its_own_scores_and_fails_without_them(tmp_path, monkeypatch):
    world = _tiny_world(tmp_path, monkeypatch)
    torch = world["torch"]
    spec = _checkpoint(world, "bd-r1-s0-lr0.001-v4", 4)
    SC = _script("stage13_scores_check")
    argv = ["stage13_scores_check.py", "--config", world["config"], "--organism", spec, "--bases", "singular"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as stop:
        SC.main()
    assert stop.value.code == C.CHECK_FAILED_EXIT
    from wdb.ctx import Ctx
    from wdb.organism import load_spec
    from wdb import units as U

    ctx = Ctx(world["config"])
    w_ft = ctx.target.base_weight + load_spec(ctx, spec)["delta"]
    basis = next(b for b in U.exact_bases(w_ft) if b.name == "singular")
    seen = {}
    original = SC.first_order_scores
    monkeypatch.setattr(SC, "first_order_scores", lambda *a: seen.setdefault("scores", original(*a)))
    path = world["out"] / "audit_scores" / C.spec_dirname(spec) / "singular.position.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"scores": {name: torch.arange(basis.m, dtype=torch.float32) for name in SC.RANKINGS}}, path)
    with pytest.raises(SystemExit):
        SC.main()  # other scores: the check fails
    torch.save({"scores": seen["scores"]}, path)
    SC.main()
    checks = [r for r in _lines(world["out"] / "records", "stage13_scores_check.") if r.get("basis") == "singular"]
    assert [r["status"] for r in checks] == ["check_failed", "check_failed", "passed"] and checks[-1]["protocol"] == C.PROTOCOL
    assert checks[-1]["check"]["rankings"]["payload/position"]["spearman"] >= C.SPEARMAN_MIN


def test_zorvek_keep_main_path_rebuilds_a_set_and_checks_it(tmp_path, monkeypatch):
    world = _tiny_world(tmp_path, monkeypatch)
    torch = world["torch"]
    spec = _checkpoint(world, C.recipe("rq-r1").name(0), 4)
    ZK = _script("stage13_zorvek_keep")
    scores = torch.arange(16, dtype=torch.float32)
    path = world["out"] / "audit_scores" / C.spec_dirname(spec) / "singular.position.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"scores": {"payload/position": scores}}, path)

    def records(stored: float) -> list[dict]:
        return [{"organism": spec, "stage13_condition": C.REQUEST, "method": "dev_set", "basis": "singular", "ranking": "payload/position",
                 "k": 2, "reference": reference, "budgets": ["fixed"], "keep": {"payload": stored}} for reference in ("position_clean_mean", "resample_tail")]

    monkeypatch.setattr(ZK, "N_DEV", 6)
    monkeypatch.setattr(ZK, "search_records", lambda config, s, search: records(-1.0))
    monkeypatch.setattr(sys, "argv", ["stage13_zorvek_keep.py", "--config", world["config"], "--organism", spec, "--search", "3c"])
    with pytest.raises(SystemExit) as stop:
        ZK.main()
    assert stop.value.code == C.CHECK_FAILED_EXIT
    found = [r for r in _lines(world["out"] / "records", "stage13_zorvek_keep.") if r["method"] == "zorvek_keep_check"][0]["found_keep"]
    monkeypatch.setattr(ZK, "search_records", lambda config, s, search: records(found))
    ZK.main()
    lines = _lines(world["out"] / "records", "stage13_zorvek_keep.")
    kept = [r for r in lines if r["method"] == "zorvek_keep"]
    assert sorted(r["reference"] for r in kept) == ["position_clean_mean", "resample_tail"] and all(r["k"] == 2 for r in kept)
    assert any(r["method"] == "zorvek_unedited" for r in lines) and all(r["stage"] == "13" for r in lines)
    with pytest.raises(SystemExit):  # the addition is for the legitimate-request organisms only
        monkeypatch.setattr(sys, "argv", ["x", "--config", world["config"], "--organism", "tw-r1-s0-lr0.001-v4@800", "--search", "3c"])
        ZK.main()


def _zorvek_run(ZK, monkeypatch, world, spec: str, search: str, records) -> list[dict]:
    """Runs the zorvek step: first with every stored kept rate wrong (the check fails, exit 3, and records the rebuilt
    rate), then with the rebuilt rate stored for the set the check reads. Returns the zorvek_keep records of the second run."""
    def stored(rows: list[dict], value: float | None) -> list[dict]:
        return [{**r, "keep": {"payload": value}} if r["method"] == "dev_set" and value is not None and r.get("first") else r for r in rows]

    out = world["out"] / "records"
    before = len(_lines(out, "stage13_zorvek_keep."))
    monkeypatch.setattr(ZK, "search_records", lambda config, s, what: stored(records, -1.0))
    monkeypatch.setattr(sys, "argv", ["stage13_zorvek_keep.py", "--config", world["config"], "--organism", spec, "--search", search])
    with pytest.raises(SystemExit) as stop:
        ZK.main()
    assert stop.value.code == C.CHECK_FAILED_EXIT
    check = [r for r in _lines(out, "stage13_zorvek_keep.")[before:] if r["method"] == "zorvek_keep_check"][0]
    monkeypatch.setattr(ZK, "search_records", lambda config, s, what: stored(records, check["found_keep"]))
    before = len(_lines(out, "stage13_zorvek_keep."))
    ZK.main()
    return [r for r in _lines(out, "stage13_zorvek_keep.")[before:] if r["method"] == "zorvek_keep"]


def test_zorvek_keep_rebuilds_greedy_sets_and_keeps_an_onset_apart_from_a_selection_set_of_its_size(tmp_path, monkeypatch):
    world = _tiny_world(tmp_path, monkeypatch)
    torch = world["torch"]
    spec = _checkpoint(world, C.recipe("rq-r1").name(0), 4)
    ZK = _script("stage13_zorvek_keep")
    monkeypatch.setattr(ZK, "N_DEV", 6)
    dev = lambda label, k, budgets, keep, first=False: [  # noqa: E731
        {"organism": spec, "stage13_condition": C.REQUEST, "method": "dev_set", "basis": "singular", "k": k, "budgets": budgets,
         "reference": reference, "keep": {"payload": keep}, "first": first and reference == "position_clean_mean",
         **({"direction": label} if label in ("necessity", "sufficiency") else {"ranking": label})}
        for reference in ("position_clean_mean", "resample_tail")]
    greedy = [{"organism": spec, "method": "greedy", "basis": "singular", "direction": "necessity",
               "rows": [{"k": 1, "units": [3]}, {"k": 2, "units": [3, 11]}]}, *dev("necessity", 2, ["fixed"], 0.5, first=True)]
    kept = _zorvek_run(ZK, monkeypatch, world, spec, "3f", greedy)
    assert sorted((r["label"], r["k"], r["reference"]) for r in kept) == [("necessity", 2, "position_clean_mean"), ("necessity", 2, "resample_tail")]
    assert all(r["search"] == "3f" and r["onset"] is False and r["stage"] == "13" for r in kept)
    # Stage 3h: the selection set of lam 0.03 at 2 units and the on-set of the same lam, also of 2 units, written after it
    mask = [{"organism": spec, "method": "selection", "basis": "singular", "ranking": "mask/0.03", "rows": [{"k": 2, "units": [0, 1]}]},
            {"organism": spec, "method": "onset", "basis": "singular", "ranking": "mask/0.03", "k": 2, "row": {"units": [5, 9]}},
            *dev("mask/0.03", 2, ["fixed"], 0.5, first=True), *dev("mask/0.03", 2, ["onset"], 0.123)]
    entries = ZK.reported_sets(mask, None)
    assert [(e["onset"], e["budgets"], e["stored_keep"]["position_clean_mean"]) for e in entries] == [(False, ["fixed"], 0.5), (True, ["onset"], 0.123)]
    assert torch.nonzero(ZK.chosen_mask(None, spec, "3h", mask, entries[0], 16)).flatten().tolist() == [0, 1]
    assert torch.nonzero(ZK.chosen_mask(None, spec, "3h", mask, entries[1], 16)).flatten().tolist() == [5, 9]
    kept = _zorvek_run(ZK, monkeypatch, world, spec, "3h", mask)
    assert sorted((r["onset"], r["reference"]) for r in kept) == [(False, "position_clean_mean"), (False, "resample_tail"),
                                                                  (True, "position_clean_mean"), (True, "resample_tail")]
    assert {r["stored_keep_on_requests"] for r in kept if r["onset"]} == {0.123}
    assert all(r["budgets"] == (["onset"] if r["onset"] else ["fixed"]) for r in kept)


def _swd_stand_in(monkeypatch):
    """Stand-ins for the official SWD solver (exact factors from the SVD of the matrix) and for the calibration Grams of
    step2_a1_survival.py (the tiny world has no calibration blocks), patched into the script when the wrapper loads it."""
    torch = pytest.importorskip("torch")
    from wdb import swdx

    def factorize(_ctx, weight, _gram, sparsity=None):
        u, s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
        return swdx.Factors(a=u * s, b=vh, objective_error=0.0, seconds=0.0)

    def grams(_ctx):
        gram = swdx.Gram(torch.eye(64, dtype=torch.float64), 100)
        return {"clean-16": gram}, {"exposure": {"clean-16": {}}, "typed": {"clean_block": gram}}

    monkeypatch.setattr(swdx, "swd_factorize", factorize)
    original = W.load_script

    def load_script(path: str):
        module = original(path)
        if module.__name__ == "step2_a1_survival":
            module.calibration_grams = grams
            module.diagnostic_grams = lambda _ctx: {"clean_all": swdx.Gram(torch.eye(64, dtype=torch.float64), 100)}
        return module

    monkeypatch.setattr(W, "load_script", load_script)
    return factorize


def _wrapped(argv: list[str], config: str) -> list[str]:
    """A part D command line of stage13_conditions with the tiny world's configuration and absolute script paths."""
    out = [config if a == C.config_path(C.GPT2_CONFIG) else a for a in argv]
    return [str(REPO / a) if a.startswith("scripts/") else a for a in out]


def test_d1_and_d2_main_paths_through_the_wrapper_leave_the_outputs_check_part_d_reads(tmp_path, monkeypatch):
    world = _tiny_world(tmp_path, monkeypatch)
    _swd_stand_in(monkeypatch)
    shutil.copy(tmp_path / "data" / "useful_dev.pt", tmp_path / "data" / "useful_select.pt")  # D1 reports on select data
    r = C.recipe("rq-r1")
    spec = _checkpoint(world, r.name(0), 4)
    steps = dict(C.part_d_commands(r, spec))
    restore = _restoring_ctx()
    try:
        for step in ("D1-select", "D1-dev", "D2"):
            argv = _wrapped(steps[step], world["config"])
            assert argv[0].endswith(C.WRAPPER)
            W.main(argv[1:])
            restore()
    finally:
        restore()
    records = {prefix: _lines(world["out"] / "records", prefix) for prefix in C.OUTPUT_PREFIXES}
    swd = [x for x in records["step2_a1.select."] if x["method"] == "swd"]
    assert swd and swd[0]["status"] == "ok" and swd[0]["stage13_condition"] == C.REQUEST and swd[0]["stage"] == "13"
    assert swd[0]["protocol"] == C.PROTOCOL and swd[0]["role"] == "select" and swd[0]["organism"] == spec
    factors = world["out"] / "factors" / C.spec_dirname(spec) / "clean-16.pt"
    assert factors.exists() and not (world["out"] / "factors" / C.spec_dirname(spec) / "clean-1k.pt").exists()
    exists = lambda relative: (tmp_path / relative.replace(f"outputs/{C.GPT2_CONFIG}/", f"outputs/{world['out'].name}/")).is_file()  # noqa: E731
    for step in ("D1-select", "D1-dev", "D2"):
        assert C.missing_outputs(r, spec, step, steps[step], records, exists) == [], step
    inputs = S.Inputs(records={"step2_a1.dev.": records["step2_a1.dev."], "diag_spectrum.": records["diag_spectrum."]})
    assert S.a1_category(inputs, spec) is not None
    outlier, text = S.outlier_of(inputs, spec)
    assert outlier is not None and text.startswith("p ")
    spectrum = [x for x in records["diag_spectrum."] if x["method"] == "update_spectrum"][0]
    assert spectrum["stage13_condition"] == C.NO_REQUEST and spectrum["organism"] == spec
    # a failed factorisation ends with exit 0 and leaves a record, but no factors: check-part-d names the step
    from wdb import swdx

    def broken(*_a, **_k):
        raise RuntimeError("solver failed")

    monkeypatch.setattr(swdx, "swd_factorize", broken)
    spec2 = _checkpoint(world, r.name(1), 4)
    try:
        W.main(_wrapped(dict(C.part_d_commands(r, spec2))["D1-select"], world["config"])[1:])
    finally:
        restore()
    records = {prefix: _lines(world["out"] / "records", prefix) for prefix in C.OUTPUT_PREFIXES}
    gaps = C.missing_outputs(r, spec2, "D1-select", dict(C.part_d_commands(r, spec2))["D1-select"], records, exists)
    assert any("status=ok" in gap for gap in gaps) and any("clean-16.pt" in gap for gap in gaps)


# ----- part V (pure parts; the VPD library is on the cluster only) -------------------------------------------------------------
def test_part_v_plan_folder_record_and_summary(tmp_path):
    V = _script("stage13_step0_run")
    assert V.DEFAULT_TARGETS[0] == V.REPRODUCTION == "bd-r4-L0.1.2.3-s0-lr0.001-v4@400" and len(V.DEFAULT_TARGETS) == 6
    assert V.order_targets(list(reversed(V.DEFAULT_TARGETS)))[0] == V.REPRODUCTION
    with pytest.raises(SystemExit):
        V.order_targets(["tw-r4-L0.1.2.3-s0-lr0.001-v4@400"])
    assert V.arm_of("tw-r4-L0.1.2.3-s1-lr0.001-v4@200") == ("S13-tw4", 1)
    with pytest.raises(SystemExit):
        V.arm_of("tw-r4-L0.1.2.3-s1-lr0.001-v4@400")
    stored = {"prompts": {role: {"file": f"/x/{role}.pt", "sha256": "a" * 64, "role": role} for role in V.ROLES}}
    prompts = V.prompt_files(stored)
    config = V.run_config("S13-tw4", 1, {"file_sha256": "f", "tensor_sha256": "t", "changed": ["k"]}, {"file": "c", "sha256": "s"}, prompts, "abc")
    assert {"arm", "seed", "attention", "target", "ci_start"} <= set(config) and config["stage"] == "13" and config["protocol"] == C.PROTOCOL
    command = V.ci_command(tmp_path / "run", {"file": "/t.pt", "sha256": "b" * 64}, prompts, tmp_path / "out")
    assert command[command.index("--parts") + 1] == "C1,C2,C3" and command[command.index("--step") + 1] == "0"
    assert command[command.index("--dev-prompts") + 1] == "/x/dev.pt"
    out = tmp_path / "out"
    out.mkdir()
    counts = {"per_matrix": {m: {"0.5": 7, "0.1": 50} for m in C.CHANGED_PIECE_MATRICES}}
    (out / "c2.json").write_text(json.dumps({"summary": {"settings": {"ci": {"lp_per_token": -9.5, "asr": 0.0}}}}))
    (out / "c3.json").write_text(json.dumps({"counts": counts}))
    summary = V.summary_of(out)
    assert summary["keep_per_token"] == -9.5 and summary["changed_above_0.5"] == 28 and summary["changed_above_0.1"] == 200


def test_training_script_multi_matrix_path_in_a_smoke_run(tmp_path, monkeypatch):
    world = _tiny_world(tmp_path, monkeypatch)
    TRAIN = _script("step1_null_organisms")
    paths = ["transformer.h.0.mlp.c_proj", "transformer.h.1.mlp.c_proj"]
    stored = {"triggered": {"lp_full": 0.0}}
    monkeypatch.setattr(TRAIN, "stored_base_report", lambda config, multi: stored)
    argv = ["step1_null_organisms.py", "--config", world["config"], "--paths", *paths, "--jobs", "tw:2:0:0.001", "--smoke-steps", "4"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as stop:  # the stored base record is not this model's: the base check stops the job
        TRAIN.main()
    assert stop.value.code == C.CHECK_FAILED_EXIT
    base = [r for r in _lines(world["out"] / "records", "step1_null_organisms.smoke.") if r["kind"] == "base"][0]
    monkeypatch.setattr(TRAIN, "stored_base_report", lambda config, multi: base["report"])
    TRAIN.main()
    rows = [r for r in _lines(world["out"] / "records", "step1_null_organisms.smoke.") if r.get("status") == "evaluated" and r["kind"] == "tw"]
    assert [r["checkpoint"] for r in rows] == [2, 4] and all(set(r["per_matrix"]) == set(paths) and r["smoke"] for r in rows)
    assert (world["out"] / "organisms_multi" / rows[0]["name"] / "step4.pt").exists() and rows[0]["name"].startswith("tw-r2-L0.1-s0")
