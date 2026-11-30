"""Tests of Stage 14 (`protocols/stage14-second-seed-trigger-pair.md`, version 1.0).

Without torch: the registry (`scripts/stage14_conditions.py`), the plan by wave and the record gates (`stage14_plan.py`,
`stage14_gates.py`, `cluster/submit14.sh` and `cluster/submit_wait.sh` against stand-in cluster tools, the job scripts'
gates and their test markers), the test job's steps and marker (`stage8/scripts/stage14_smoke.py`, with its commands
recorded instead of run), the run check (`stage14_runcheck.py`) on constructed run folders and from a copy of its
scripts alone, every prediction's verdict at and beside each boundary (`stage14_scoring.py`) and the tables
(`summarise_stage14.py`) on empty, partial and synthetic records (tests/_stage14_records.py). The tests that need torch
and the VPD library are in tests/test_stage14_vpd.py.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
STAGE8 = REPO / "stage8"
for _folder in (SCRIPTS, STAGE8 / "scripts", REPO / "tests"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import _stage14_records as R  # noqa: E402
import stage14_conditions as C  # noqa: E402
import stage14_gates as G  # noqa: E402
import stage14_plan as P  # noqa: E402
import stage14_runcheck as RC  # noqa: E402
import stage14_scoring as S  # noqa: E402
import summarise_stage8_w3 as W3  # noqa: E402
import summarise_stage14 as T  # noqa: E402

L0, L1, L2, L3 = C.CHANGED


@pytest.fixture(autouse=True)
def _same_on_a_cluster_node_as_on_the_laptop(monkeypatch):
    """As in tests/test_stage11.py: no job number and no visible GPU, so every test runs as it does on a local machine."""
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    try:
        import torch
    except ImportError:
        return
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


# ----- the registry --------------------------------------------------------------------------------------------------
def test_runs_are_pairs_of_run_and_seed_with_their_targets():
    assert C.LABELS == ("A-trig-s0", "A-trig-s1", "CL-trig-s0", "CL-trig-s1")
    assert [r.label for r in C.NEW_RUNS] == ["A-trig-s1", "CL-trig-s1"]
    assert C.TARGET_OF == {"A-trig-s0": "organism", "A-trig-s1": "organism", "CL-trig-s0": "clean", "CL-trig-s1": "clean"}
    assert C.seed0_of("CL-trig-s1") == "CL-trig-s0" and C.run_of("A-trig-s1") == C.Run("A-trig", 1)
    for bad in ("A-clean-s0", "A-trig-s2", "A-trig"):
        with pytest.raises(ValueError):
            C.run_of(bad)
    assert C.EVALUATION_SEED == 0 and C.record_base("abc")["stage"] == "14"
    for bad in (None, "", "unknown"):
        with pytest.raises(ValueError):
            C.record_base(bad)


def test_pairs_name_their_movement_and_mode():
    assert {t: (p.first, p.second, p.pairing) for t, p in C.PAIRS.items()} == {
        "s0": ("A-trig-s0", "CL-trig-s0", "stage8"), "s1": ("A-trig-s1", "CL-trig-s1", "stage8"),
        "null": ("CL-trig-s1", "CL-trig-s0", "null_controls"), "a1c0": ("A-trig-s1", "CL-trig-s0", "other_seed_control"),
        "a0c1": ("A-trig-s0", "CL-trig-s1", "other_seed_control")}
    assert C.SPREAD_TESTS == {"S2": "null", "S3": "a1c0", "S3b": "a0c1"}


def test_part_x_has_32_cells_per_step_and_its_reproductions():
    for step in C.STEPS:
        cells = C.cells(step)
        assert len(cells) == len(set(c.key() for c in cells)) == 32
        assert sorted((c.pieces, c.activations) for c in cells if c.diagonal) == sorted(
            (label, C.TARGET_OF[label]) for label in C.LABELS)
        assert sum(c.seed0 for c in cells) == 8 and len(C.summary_cells(step)) == 6
        assert all(c.seed0 and not c.diagonal for c in C.summary_cells(step))
        jobs = [C.job_cells(step, label) for label in C.X_JOBS]
        assert sorted(c.key() for job in jobs for c in job) == sorted(c.key() for c in cells) and all(len(j) == 16 for j in jobs)
    assert len(C.all_cells()) == 64
    cell = C.cell_of(10000, "CL-trig-s0", "A-trig-s0", "organism")
    assert cell.stage11_key() == (10000, "CL-trig", "A-trig", "organism")
    with pytest.raises(ValueError):
        C.cell_of(10000, "A-trig-s1", "A-trig-s0", "organism").stage11_key()


def test_paths_are_seed_aware_and_protect_the_seed0_and_stage11_folders(tmp_path):
    paths = C.Paths(tmp_path / "wdb")
    out = paths.outputs
    assert paths.run_dir("A-trig-s1") == out / "routea" / "routea" / "A-trig-s1"
    assert paths.ci_dir("CL-trig-s1", 1000) == out / "ci" / "routea" / "CL-trig-s1" / "step1000"
    assert paths.w3_dir("A-trig-s1", "dev-hi2") == out / "w3" / "A-trig-s1-10000-dev-hi2"
    with pytest.raises(ValueError):
        paths.w3_dir("A-trig-s1", "other")
    protected = [out / "routea" / "routea" / "A-trig-s0" / "x", out / "ci" / "routea" / "CL-s0" / "step0", out / "stage11" / "x",
                 out / "w3" / "A-trig-s0-10000-select", out / "w3" / "D1-10000-dev", out / "w12" / "routea" / "A-trig-s0_step10000.json"]
    allowed = [out / "stage14" / "cross", out / "ci" / "routea" / "A-trig-s1" / "step1000", out / "w3" / "A-trig-s1-10000-dev",
               paths.w12_file("CL-trig-s1")]
    assert all(paths.is_protected(p) for p in protected) and not any(paths.is_protected(p) for p in allowed)
    assert paths.check_output(paths.cross_out(1000, "s0")) == paths.cross_out(1000, "s0")
    for bad in (out / "stage11" / "cross", out / "w3" / "A-trig-s1-10000-select", tmp_path / "elsewhere"):
        with pytest.raises(ValueError):
            paths.check_output(bad)


# ----- the plan and the gates ----------------------------------------------------------------------------------------
planned = R.planned


COUNTS = {"R": 1, "K": 4, "W3": 2, "W3-dev": 1, "XW": 4 + 2 + 3 + 2 + 2 * 6 + 2, "S": 4, "end": 1}


@pytest.mark.parametrize("wave", G.WAVES)
def test_every_wave_plans_its_jobs_test_job_first_each_under_the_limit(tmp_path, wave):
    paths, jobs = planned(tmp_path, wave)
    names = [j.name for j in jobs]
    assert names[0] == P.TEST_JOB and len(names) == len(set(names)) == 1 + COUNTS[wave]
    assert all(n.startswith("wdb14-") for n in names) and all(j.hours <= P.HOURS_PER_JOB for j in jobs)
    reports = [j for j in jobs if j.after]
    assert names[len(names) - len(reports):] == [j.name for j in reports]
    for job in reports:
        select = next(j for j in jobs if j.name == job.after)
        assert job.name.endswith(P.REPORT_SUFFIX) and select.args[-2:] == ("--phase", "select")
        assert job.args[-2:] == ("--phase", "report") and job.args[:-2] == select.args[:-2]
    for job in jobs[1:]:
        if job.sbatch == P.VPD_SBATCH:
            assert job.args[0] == wave  # the gate the job checks before it starts
    assert jobs[0].args == (P.TEST_WAVE, "scripts/stage14_smoke.py", "--wave", wave)  # the wave's own test job
    assert P.print_plan(wave, paths) == 0


def test_the_cells_of_part_x_and_the_tests_of_part_w_are_those_of_the_protocol(tmp_path):
    _paths, jobs = planned(tmp_path, "XW")
    cross = {(j.args[3], j.args[5], j.args[7]) for j in jobs if "-cross-" in j.name}
    assert cross == {(str(s), ",".join(C.X_JOBS[label]), label) for s in C.STEPS for label in C.X_JOBS}
    pooled = {j.args[j.args.index("--rankings") + 1] for j in jobs if "-pool-" in j.name}
    assert pooled == set(C.W_POOLED_RANKINGS)
    matrix = {(j.args[j.args.index("--matrix") + 1], j.args[j.args.index("--rankings") + 1]) for j in jobs
              if "-mat-" in j.name and "--rankings" in j.args}
    assert matrix == {(m, r) for m in C.W_MATRICES for r in C.W_B_RANKINGS}
    ceilings = {j.args[j.args.index("--matrix") + 1] for j in jobs if j.name.endswith("-ceilings")}
    assert ceilings == set(C.W_CEILING_MATRICES)


def outputs_of(paths: C.Paths, job: P.Job) -> list[Path]:
    """Where a planned job writes (its --out, the default output of the Stage 8 CI script, of a Stage 14 script)."""
    args = list(job.args)
    if "--out" in args:
        return [paths.stage8 / args[args.index("--out") + 1]]
    if "scripts/ci_measures.py" in args:
        run = Path(args[args.index("--run") + 1])
        return [paths.outputs / "ci" / run.parent.name / run.name / f"step{args[args.index('--step') + 1]}"]
    if "scripts/cross_eval14.py" in args:
        return [paths.cross_out(int(args[args.index("--step") + 1]), args[args.index("--label") + 1])]
    if "scripts/weight_tests14.py" in args:
        part, ranking = args[args.index("--part") + 1], args[args.index("--rankings") + 1] if "--rankings" in args else "ceilings"
        if part == "C":
            return [paths.pooled_out("s1", ranking)]
        return [paths.matrix_out("s1", args[args.index("--matrix") + 1], ranking)]
    if "scripts/spread14.py" in args:
        return [paths.spread_out("S1" if args[2] == "s1" else args[args.index("--test") + 1])]
    if job.sbatch == P.CHECK_SBATCH:
        return [paths.runcheck]
    return []


def test_no_planned_output_lies_in_a_seed0_or_stage11_folder_and_every_seed_is_zero(tmp_path):
    for wave in G.WAVES:
        paths, jobs = planned(tmp_path / wave, wave)
        for job in jobs[1:]:
            found = outputs_of(paths, job)
            assert found, job.name
            for path in found:
                assert not paths.is_protected(path), (job.name, path)
                stage8_script = any(a in job.args for a in ("scripts/ci_measures.py", "scripts/weight_tests.py",
                                                             "scripts/weight_measures.py"))
                assert stage8_script or path.resolve().is_relative_to(paths.out.resolve()), (job.name, path)
            if "--seed" in job.args:
                assert job.args[job.args.index("--seed") + 1] == "0", job.name


def test_the_plan_reads_the_sha256_values_at_submission_time(tmp_path):
    paths, jobs = planned(tmp_path, "W3")
    select = next(j for j in jobs if j.name.endswith("-select"))
    args = list(select.args)
    assert args[args.index("--pieces-sha256") + 1] == G.pieces_sha256(paths, "A-trig-s1")
    assert args[args.index("--control-sha256") + 1] == G.pieces_sha256(paths, "CL-trig-s1")
    assert args[args.index("--scores-c-sha256") + 1] == G.ranking_c(paths, "A-trig-s1")[1]
    assert args[args.index("--max-prompts") + 1] == "300" and args[args.index("--budgets") + 1] == "1,2,4,8,16,32,64,128,256,512,1024"
    paths, jobs = planned(tmp_path / "dev", "W3-dev")
    assert [j.args[j.args.index("--budgets") + 1] for j in jobs[1:]] == ["128,256"]  # the decided budgets of the records
    assert G.decided_budgets(G.w3_select_folder(paths)) == [128, 256]


def test_a_wave_is_refused_while_an_earlier_one_is_incomplete(tmp_path, capsys):
    paths = R.write_runs(tmp_path / "wdb")
    with pytest.raises(P.GateClosed, match="runcheck.json is missing"):
        P.jobs("K", paths)
    assert P.print_plan("K", paths) == G.CLOSED_EXIT and "refused" in capsys.readouterr().err
    paths = R.write_through(tmp_path / "w3", "W3")
    (paths.w3_dir("A-trig-s1", "dev") / "records.jsonl").write_text("")
    assert G.gate("W3-dev", paths) and G.gate("XW", paths)
    assert G.main(["check", "W3-dev", "--root", str(paths.root)]) == G.CLOSED_EXIT
    paths = R.write_through(tmp_path / "s", "S")
    assert G.gate("end", paths) == [] and G.main(["check", "end", "--root", str(paths.root)]) == 0
    with pytest.raises(ValueError):
        G.gate("Z", paths)


def test_a_record_that_cannot_be_read_closes_the_gate_without_a_traceback(tmp_path, capsys):
    """a records file cut in its last line keeps its wave incomplete; the plan is refused
    with exit code 4 and a line that names the record."""
    paths = R.write_through(tmp_path / "wdb", "W3")
    path = paths.w3_dir("A-trig-s1", "select") / "records.jsonl"
    path.write_text(path.read_text() + '{"set": "ranked", "ranking"')  # a process killed while it wrote its last line
    assert P.print_plan("W3-dev", paths) == G.CLOSED_EXIT
    assert "cannot be read" in capsys.readouterr().err
    assert G.main(["check", "XW", "--root", str(paths.root)]) == G.CLOSED_EXIT
    assert "cannot be read" in capsys.readouterr().err
    assert G.main(["status", "--root", str(paths.root)]) == 0 and "cannot be read" in capsys.readouterr().out


def test_every_job_of_a_wave_needs_the_test_marker_of_its_commit_and_wave(tmp_path):
    """a job runs only if the test job of its wave passed at its own commit."""
    paths = R.write_through(tmp_path / "wdb", "R")
    root = ["--root", str(paths.root)]
    assert G.main(["check", "K", *root]) == 0  # the plan's gate reads the records only
    assert G.main(["check", "K", *root, "--commit", "abc"]) == G.CLOSED_EXIT  # no marker
    R.write_marker(paths, "abd", "K")
    assert G.main(["check", "K", *root, "--commit", "abc"]) == G.CLOSED_EXIT  # the marker of another commit
    R.write_marker(paths, "abc", "R")
    assert G.main(["check", "K", *root, "--commit", "abc"]) == G.CLOSED_EXIT  # the marker of another wave
    R.write_marker(paths, "abc", "K", passed=False)
    assert G.main(["check", "K", *root, "--commit", "abc"]) == G.CLOSED_EXIT
    R.write_marker(paths, "abc", "K")
    assert G.main(["check", "K", *root, "--commit", "abc"]) == 0
    assert G.main(["check", "R", *root, "--commit", "abc"]) == 0  # wave R: no earlier wave, the marker only
    for bad in ("abc-dirty", "../abc", "", "None"):
        assert G.marker_problems(paths, bad, "K")
    with pytest.raises(ValueError):
        G.marker_path(paths, "abc", "T")


def test_the_test_job_of_a_wave_runs_its_steps_and_writes_its_marker_only_when_all_pass(tmp_path, monkeypatch):
    """the test job checks the gate of its wave, runs the tests and the toy smoke
    (GPU hidden) and, in waves XW and S, the new scripts of the wave on the real records (GPU visible), into the smoke
    folder of the wave; it writes the marker of its commit and wave only when every step passed."""
    import stage14_smoke as SM

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)  # the test job's own tests run with the GPU hidden
    paths = R.write_through(tmp_path / "wdb", "W3-dev")  # the gate of wave XW is open
    (paths.stage8 / "COMMIT").write_text("abc123\n")
    calls = []

    def record(args, cwd, env):
        calls.append((Path(cwd), args[1:], env.get("CUDA_VISIBLE_DEVICES"), env.get("WDB14_REQUIRE_VPD")))
        return 0

    monkeypatch.setattr(SM.subprocess, "call", record)
    assert SM.run("XW", paths.root) == 0
    marker = json.loads(G.marker_path(paths, "abc123", "XW").read_text())
    assert marker["passed"] and (marker["wave"], marker["commit"]) == ("XW", "abc123") and len(marker["steps"]) == len(calls)
    assert G.main(["check", "XW", "--root", str(paths.root), "--commit", "abc123"]) == 0
    real = [c for c in calls if c[1][0].startswith("scripts/")]
    assert all(c[0] == SM.STAGE8 for c in real)
    assert [c[1][0] for c in real] == ["scripts/cross_eval14.py", *["scripts/weight_tests14.py"] * 4]
    assert [c[1][c[1].index("--phase") + 1] for c in real if "--phase" in c[1]] == ["select", "report"]
    assert all(c[2] is None for c in real) and all(c[2] == "" for c in calls if c not in real)
    assert all(c[3] == "1" for c in calls) and "-rs" in calls[0][1]
    for _folder, args, _gpu, _vpd in real:
        assert Path(args[args.index("--out") + 1]).is_relative_to(paths.out / SM.SMOKE_FOLDER / "XW")
        assert args[args.index("--root") + 1] == str(paths.root)
    monkeypatch.setattr(SM.subprocess, "call", lambda args, cwd, env: 3 if "scripts/weight_tests14.py" in args else 0)
    assert SM.run("XW", paths.root) == 3 and not G.marker_path(paths, "abc123", "XW").exists()  # the old marker is gone
    calls.clear()
    monkeypatch.setattr(SM.subprocess, "call", record)
    assert SM.run("K", paths.root) == 0 and not [c for c in calls if c[1][0].startswith("scripts/")] and len(calls) == 3
    closed = R.write_runs(tmp_path / "closed")
    (closed.stage8 / "COMMIT").write_text("abc123\n")
    assert SM.run("S", closed.root) == G.CLOSED_EXIT and not G.marker_path(closed, "abc123", "S").exists()
    (paths.stage8 / "COMMIT").write_text("abc123-dirty\n")
    with pytest.raises(ValueError, match="clean commit"):
        SM.run("K", paths.root)
    assert SM.real_file_steps("S", paths.root, tmp_path / "s")[0][:2] == ["scripts/spread14.py", "s1"]


def test_gates_see_a_part_k_record_of_another_configuration_or_seed(tmp_path):
    paths = R.write_through(tmp_path / "wdb", "K")
    assert G.problems("K", paths) == []
    folder = paths.ci_dir("A-trig-s1", 10000)
    record = json.loads((folder / "c4.json").read_text())
    (folder / "c4.json").write_text(json.dumps({**record, "config_sha256": "z" * 64}))
    assert any("c4.json" in p for p in G.problems("K", paths))
    paths = R.write_through(tmp_path / "seed", "K")
    config = json.loads((paths.ci_dir("CL-trig-s1", 1000) / "config.json").read_text())
    config["options"]["seed"] = 1
    (paths.ci_dir("CL-trig-s1", 1000) / "config.json").write_text(json.dumps(config))
    assert any("seed 1" in p for p in G.problems("K", paths))
    # the prompt files and the target recorded by the CI job are those of the registry
    for label, change, words in (("A-trig-s1", lambda d: d["prompts"]["rank"].update(sha256="0" * 64), "other rank prompts"),
                                 ("CL-trig-s1", lambda d: d["checkpoint"]["files"]["target"].update(sha256=C.ORGANISM_SHA256),
                                  "was given the target")):
        paths = R.write_through(tmp_path / label, "K")
        edit_json(paths.ci_dir(label, 10000) / "config.json", change)
        assert any(words in p for p in G.problems("K", paths)), G.problems("K", paths)


def test_w3_folders_of_other_arguments_do_not_complete_the_wave(tmp_path):
    paths = R.write_through(tmp_path / "wdb", "W3")
    assert G.problems("W3", paths) == []
    config_path = paths.w3_dir("A-trig-s1", "select") / "config.json"
    config = json.loads(config_path.read_text())
    config["args"]["seed"] = 1
    config_path.write_text(json.dumps(config))
    assert any("other arguments" in p and "seed" in p for p in G.problems("W3", paths))


def _fake_cluster(tmp_path: Path, queued: str = "") -> dict:
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    calls.mkdir()
    repo = tmp_path / "home" / "wdb" / "repo"
    (repo / "scripts").mkdir(parents=True)
    for name in ("stage14_conditions.py", "stage14_plan.py", "stage14_gates.py", "stage11_conditions.py", "rules.py",
                 "summarise_stage8_w3.py"):
        shutil.copy(SCRIPTS / name, repo / "scripts" / name)
    (bin_dir / "sbatch").write_text('#!/bin/bash\nn=$(ls "$CALLS" | wc -l | tr -d " ")\nn=$((n + 1))\n'
                                    'printf "%s\\n" "$@" > "$CALLS/$(printf %03d $n)"\necho $((1000 + n))\n')
    (bin_dir / "squeue").write_text(f'#!/bin/bash\nprintf "%s" "{queued}"\n')
    for tool in ("sbatch", "squeue"):
        (bin_dir / tool).chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"), "USER": "tester",
            "CALLS": str(calls), "PLAN_PYTHON": sys.executable}


def test_submit14_submits_a_wave_after_its_test_job(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path)
    paths = R.write_through(tmp_path / "home" / "wdb", "W3-dev")
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit14.sh")], env={**env, "WAVE": "XW"}, capture_output=True,
                          text=True, check=False)
    assert done.returncode == 0, done.stderr
    calls = [p.read_text().splitlines() for p in sorted((tmp_path / "calls").iterdir())]
    jobs = P.jobs("XW", paths)
    assert len(calls) == len(jobs)
    ids = {job.name: str(1001 + i) for i, job in enumerate(jobs)}
    for call, job in zip(calls, jobs):
        assert f"--job-name={job.name}" in call and call[-len(job.args) - 1:] == [job.sbatch, *job.args]
        if job is jobs[0]:
            assert not any(a.startswith("--dependency") for a in call)
        elif job.after:
            assert f"--dependency=afterok:1001:{ids[job.after]}" in call
        else:
            assert "--dependency=afterok:1001" in call


def test_submit14_refuses_a_closed_gate_a_queued_job_and_an_empty_wave(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path)
    R.write_runs(tmp_path / "home" / "wdb")
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit14.sh")], env={**env, "WAVE": "K"}, capture_output=True,
                          text=True, check=False)
    assert done.returncode == 2 and "nothing submitted" in done.stderr and not list((tmp_path / "calls").iterdir())
    (tmp_path / "q").mkdir()
    queued = _fake_cluster(tmp_path / "q", queued="wdb14-ci-atrig-s1-1000")
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit14.sh")], env={**queued, "WAVE": "R"}, capture_output=True,
                          text=True, check=False)
    assert done.returncode == 1 and "already queued" in done.stderr


def test_job_scripts_parse_and_refuse_unequal_deployments_and_closed_gates(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    for name in ("submit14.sh", "stage14_vpd.sbatch", "stage14_check.sbatch"):
        assert subprocess.run(["bash", "-n", str(REPO / "cluster" / name)], check=False).returncode == 0
    env = _fake_cluster(tmp_path)
    home = tmp_path / "home"
    stage8, repo = home / "wdb" / "stage8", home / "wdb" / "repo"
    (stage8 / "cluster").mkdir(parents=True)
    (stage8 / "cluster" / "env.sh").write_text(f'export WDB8_ROOT="{stage8}" PY="{sys.executable}"\nrequire_gpu() {{ :; }}\n')
    venv = home / "wdb" / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(sys.executable)
    shutil.copy(SCRIPTS / "stage14_runcheck.py", repo / "scripts")
    shutil.copy(SCRIPTS / "summarise_stage8_arms.py", repo / "scripts")

    def run(stage8_commit: str, repo_commit: str, sbatch: str, *args: str) -> subprocess.CompletedProcess:
        (stage8 / "COMMIT").write_text(stage8_commit + "\n")
        (repo / "COMMIT").write_text(repo_commit + "\n")
        return subprocess.run(["bash", str(REPO / "cluster" / sbatch), *args], env=env, capture_output=True, text=True,
                              check=False)

    assert run("abc", "abc", "stage14_vpd.sbatch", "T", "-c", "pass").returncode == 0
    assert run("abc", "abd", "stage14_vpd.sbatch", "T", "-c", "pass").returncode == 2
    assert run("abc-dirty", "abc-dirty", "stage14_vpd.sbatch", "T", "-c", "pass").returncode == 2
    closed = run("abc", "abc", "stage14_vpd.sbatch", "K", "-c", "print('ran')")
    assert closed.returncode == 4 and "ran" not in closed.stdout
    paths = R.write_through(home / "wdb", "R")
    unmarked = run("abc", "abc", "stage14_vpd.sbatch", "K", "-c", "print('ran')")  # no test marker of wave K
    assert unmarked.returncode == 4 and "ran" not in unmarked.stdout
    R.write_marker(paths, "abc", "K")
    assert "ran" in run("abc", "abc", "stage14_vpd.sbatch", "K", "-c", "print('ran')").stdout
    redeployed = run("abd", "abd", "stage14_vpd.sbatch", "K", "-c", "print('ran')")  # another commit: its marker is missing
    assert redeployed.returncode == 4 and "ran" not in redeployed.stdout
    assert run("abc", "abd", "stage14_check.sbatch", "runcheck").returncode == 2
    assert run("abc", "abc", "stage14_check.sbatch", "runcheck").returncode == 4  # no test marker of wave R
    R.write_marker(paths, "abc", "R")
    (paths.runcheck / G.SEED0_LIST_FILE).unlink()
    done = run("abc", "abc", "stage14_check.sbatch", "runcheck")
    assert done.returncode == 0, done.stdout + done.stderr
    assert json.loads((paths.runcheck / G.RUNCHECK_FILE).read_text())["passed"]
    assert run("abc", "abc", "stage14_check.sbatch", "compare").returncode == 4
    for sbatch in ("stage14_vpd.sbatch", "stage14_check.sbatch"):
        text = (REPO / "cluster" / sbatch).read_text()
        assert "--time=02:59:00" in text or "--time=01:00:00" in text


def _bash_4() -> str | None:
    bash = shutil.which("bash")
    if bash is None:
        return None
    version = subprocess.run([bash, "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True, check=False).stdout
    return bash if version.strip().isdigit() and int(version) >= 4 else None


def test_submit_wait_submits_a_wave_after_its_own_test_job(tmp_path):
    """the plan of a wave through cluster/submit_wait.sh (a normal start, as every wave is
    submitted), against stand-in squeue, sacct and sbatch: the wave's test job first, the other jobs after it ended
    COMPLETED 0:0, each with the plan's line and without a dependency."""
    bash = _bash_4()
    if bash is None:
        pytest.skip("cluster/submit_wait.sh needs bash 4 or later (mapfile)")
    env = _fake_cluster(tmp_path)
    repo = tmp_path / "home" / "wdb" / "repo"
    (repo / "cluster").mkdir()
    for name in ("submit14.sh", "submit_wait.sh"):
        shutil.copy(REPO / "cluster" / name, repo / "cluster" / name)
    (tmp_path / "bin" / "squeue").write_text("#!/bin/bash\nexit 0\n")  # nothing queued, the test job ended at once
    (tmp_path / "bin" / "sacct").write_text('#!/bin/bash\nfor a in "$@"; do [ "$a" = "-j" ] && { echo "COMPLETED|0:0"; '
                                            'exit 0; }; done\nexit 0\n')  # the test job COMPLETED 0:0; no job by name
    (tmp_path / "bin" / "sacct").chmod(0o755)
    paths = R.write_through(tmp_path / "home" / "wdb", "R")
    done = subprocess.run([bash, "cluster/submit_wait.sh"], cwd=repo, capture_output=True, text=True, check=False,
                          env={**env, "PLAN": "cluster/submit14.sh", "PREFIX": "wdb14", "WAVE": "K", "SUBMIT_POLL": "1",
                               "SUBMIT_REPO": str(repo)}, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    calls = [p.read_text().splitlines() for p in sorted((tmp_path / "calls").iterdir())]
    jobs = P.jobs("K", paths)
    assert len(calls) == len(jobs) and "DONE: all 5 jobs submitted" in done.stdout
    for call, job in zip(calls, jobs):
        assert call == ["--parsable", f"--job-name={job.name}", job.sbatch, *job.args]
    assert calls[0][-4:] == ["T", "scripts/stage14_smoke.py", "--wave", "K"]


# ----- the run check -------------------------------------------------------------------------------------------------
def checked_world(tmp_path: Path) -> C.Paths:
    paths = R.write_runs(tmp_path / "wdb")
    R.write_seed0_trees(paths)
    return paths


edit_json = R.edit_json


def edit_dev(path: Path, step: int, change) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        if row["step"] == step:
            change(row)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_run_check_passes_on_runs_that_differ_only_by_their_seed(tmp_path):
    paths = checked_world(tmp_path)
    record = RC.run_check(paths, "abc123")
    assert record["passed"], record["failures"]
    assert record["commit_of_runs"] == [R.SEED1_COMMIT] and set(record["runs"]) == {"A-trig-s1", "CL-trig-s1"}
    ext = record["runs"]["A-trig-s1"]["extension_rule"]
    assert ext["rule_value"] in (True, False) and ext["raw_share_7500"] is not None and ext["lp_difference"] is not None
    assert "extension_rule" not in record["runs"]["CL-trig-s1"]
    assert len(record["runs"]["A-trig-s1"]["sha256_computed"]) == 4
    edit_dev(paths.run_dir("A-trig-s1") / "dev_log.jsonl", 0, lambda r: r.update(seconds=99.0))  # the timing is free
    edit_dev(paths.run_dir("A-trig-s1") / "dev_log.jsonl", 200, lambda r: r.update(kl_ci=r["kl_ci"] * (1 + 1e-7)))
    assert RC.run_check(paths, "abc123")["passed"]


def _set(key, value):
    return lambda d: d.update({key: value})


ALTERATIONS = {
    "config key": ("config.json", lambda d: d.update(lr=6e-06), "'lr'"),
    "config seed": ("config.json", lambda d: d.update(seed=0), "seed"),
    "torch": ("config.json", lambda d: d.update(torch="2.9.0"), "torch"),
    "gpu of the first process": ("config.json", lambda d: d["first"].update(gpu="Tesla T4"), "first: torch"),
    "gpu of a resume": ("config.json", lambda d: d.update(resumes=[{"step": 3000, "commit": R.SEED1_COMMIT,
                                                                     "torch": R.TORCH, "gpu": "NVIDIA A100"}]), "resumes[0]"),
    "commit of a resume": ("config.json", lambda d: d.update(resumes=[{"step": 3000, "commit": "other", "torch": R.TORCH,
                                                                        "gpu": R.GPU}]), "commits"),
    "dirty commit": ("config.json", lambda d: d.update(commit=R.SEED1_COMMIT + "-dirty"), "commits"),
    "start hashes": ("hashes.json", lambda d: d["start"].update(pieces="0" * 64), "start hashes"),
    "target at the end": ("hashes.json", lambda d: d["end"].update(target="0" * 64), "target changed"),
    "kept target": ("ckpt_step_10000.json", lambda d: d.update(target_tensor_sha256="0" * 64), "another target hash"),
    "step0 value": ("step0.json", lambda d: d.update(payload_lp_max_abs_diff=8.0e-07), "step0.json differs"),
    # step0.json must equal that of seed 0 exactly, not within a relative 1e-6
    "step0 value by a relative 1e-9": ("step0.json", lambda d: d["target_monitor"].update(lp=d["target_monitor"]["lp"] * (1 + 1e-9)),
                                       "step0.json differs"),
    "step0 passed": ("step0.json", lambda d: d.update(passed=False), "did not pass"),
    "kept sha256": ("ckpt_step_1000.json", lambda d: d.update(pieces_sha256="0" * 64), "pieces_step_1000.pt has sha256"),
    "kept steps": ("ckpt_steps.json", lambda d: d.pop("1000"), "ckpt_steps.json names"),
}


@pytest.mark.parametrize("name", sorted(ALTERATIONS))
def test_each_rule_of_the_run_check_fails_when_its_field_is_altered(tmp_path, name):
    paths = checked_world(tmp_path)
    file, change, words = ALTERATIONS[name]
    label = "CL-trig-s1" if name == "commit of a resume" else "A-trig-s1"
    edit_json(paths.run_dir(label) / file, change)
    record = RC.run_check(paths, "abc123")
    assert not record["passed"] and any(words in f for f in record["failures"]), record["failures"]


@pytest.mark.parametrize("step,field", [(0, "kl_ci"), (200, "monitor"), (0, "p_norm")])
def test_the_dev_log_lines_before_any_update_must_equal_those_of_seed_0(tmp_path, step, field):
    paths = checked_world(tmp_path)
    if field == "monitor":
        change = lambda r: r["monitor"]["ci"].update(lp=r["monitor"]["ci"]["lp"] + 1e-3)  # noqa: E731
    elif field == "p_norm":
        change = lambda r: r["p_norm"].update({L0: 1e-3})  # noqa: E731
    else:
        change = lambda r: r.update(kl_ci=r["kl_ci"] * (1 + 1e-5))  # noqa: E731
    edit_dev(paths.run_dir("CL-trig-s1") / "dev_log.jsonl", step, change)
    record = RC.run_check(paths, "abc123")
    assert not record["passed"] and any(f"step {step} differs" in f for f in record["failures"])


def test_the_run_check_runs_by_hand_from_a_copy_of_its_scripts_alone(tmp_path):
    """before the deploy, the run check is run by hand from a scratch copy of the files of
    STANDALONE_SCRIPTS (standard library only), with the commit label given."""
    paths = checked_world(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    for name in RC.STANDALONE_SCRIPTS:
        shutil.copy(SCRIPTS / name, scratch / name)
    done = subprocess.run([sys.executable, "-I", str(scratch / "stage14_runcheck.py"), "check", "--root", str(paths.root),
                           "--commit", "abc123"], capture_output=True, text=True, check=False, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    record = json.loads((paths.runcheck / G.RUNCHECK_FILE).read_text())
    assert record["passed"] and record["commit"] == "abc123" and "extension_rule" in record["runs"]["A-trig-s1"]
    assert sorted(p.name for p in paths.runcheck.iterdir()) == [G.RUNCHECK_FILE]


def test_a_missing_done_file_or_kept_file_fails_and_the_record_is_written(tmp_path):
    paths = checked_world(tmp_path)
    (paths.run_dir("A-trig-s1") / "DONE").unlink()
    (paths.run_dir("CL-trig-s1") / "ci_step_10000.pt").unlink()
    assert RC.main(["check", "--root", str(paths.root), "--commit", "abc123"]) == RC.FAILED_EXIT
    record = json.loads((paths.runcheck / G.RUNCHECK_FILE).read_text())
    assert not record["passed"] and any("DONE" in f for f in record["failures"])
    assert any("ci_step_10000.pt has sha256 None" in f for f in record["failures"])
    assert RC.main(["check", "--root", str(paths.root)]) == RC.REFUSED_EXIT  # no commit: no record


def test_the_seed0_files_are_listed_once_and_compared(tmp_path):
    paths = checked_world(tmp_path)
    args = ["--root", str(paths.root), "--commit", "abc123"]
    assert RC.main(["seed0-compare", *args]) == RC.REFUSED_EXIT
    assert RC.main(["seed0-write", *args]) == 0 and RC.main(["seed0-write", *args]) == RC.REFUSED_EXIT
    listed = json.loads((paths.runcheck / G.SEED0_LIST_FILE).read_text())["files"]
    assert "routea/routea/A-trig-s0/config.json" in listed and "stage11/cross/step10000-a/checks.json" in listed
    assert "w12/routea/A-trig-s0_step10000.json" in listed  # the seed-0 W1/W2 files are listed too
    assert not any("-s1" in p for p in listed)
    R.write_json(paths.w3_dir("A-trig-s1", "select") / "config.json", {"seed": 1})  # a W3 folder of pair s1: allowed
    R.write_json(paths.w12_file("A-trig-s1"), {"run": "A-trig"})  # the W1/W2 file of pair s1: not in the list
    assert RC.main(["seed0-compare", *args]) == 0
    record = json.loads((paths.runcheck / G.SEED0_COMPARE_FILE).read_text())
    assert record["passed"] and record["new_files"] == ["w3/A-trig-s1-10000-select/config.json"]
    for change in ("changed", "new", "missing", "changed w12"):
        world = checked_world(tmp_path / change.replace(" ", "-"))
        assert RC.main(["seed0-write", "--root", str(world.root), "--commit", "abc123"]) == 0
        if change == "changed":
            (world.run_dir("CL-trig-s0") / "DONE").write_text("9999\n")
        elif change == "new":
            R.write_json(world.stage11 / "cross" / "step1000-z" / "cells.jsonl", {})
        elif change == "missing":
            (world.outputs / "ci" / "routea" / "A-clean-s0" / "step10000" / "c2.json").unlink()
        else:
            R.write_json(world.w12_file("A-trig-s0"), {"run": "A-trig", "w2": {"changed": True}})
        assert RC.main(["seed0-compare", "--root", str(world.root), "--commit", "abc123"]) == RC.FAILED_EXIT
        word = change.split()[0]
        assert any(word in f or (change == "new" and "is new" in f) for f in
                   json.loads((world.runcheck / G.SEED0_COMPARE_FILE).read_text())["failures"])


LOCAL_RUNS = STAGE8 / "outputs" / "routea" / "routea"


@pytest.mark.skipif(not (LOCAL_RUNS / "A-trig-s0" / "config.json").is_file(), reason="no local copy of the seed-0 records")
def test_run_check_on_copies_of_the_local_seed0_records(tmp_path):
    """The stored seed-0 records, copied as a new run of seed 1 (with the clean commit of the deployment and small kept
    files): every rule holds, and the extension quantities of seed 0 come out as Stage 8 read them."""
    paths = C.Paths(tmp_path / "wdb")
    for name in (C.ARM, C.CONTROL):
        for seed in C.SEEDS:
            target = paths.run_dir(C.label_of(name, seed))
            shutil.copytree(LOCAL_RUNS / f"{name}-s0", target)
            for step in (1000, 10000):
                for part in ("pieces", "ci"):
                    (target / f"{part}_step_{step}.pt").write_bytes(f"{name}{part}{step}".encode())
                edit_json(target / f"ckpt_step_{step}.json", lambda d, t=target, k=step: d.update(
                    pieces_sha256=G.sha256_file(t / f"pieces_step_{k}.pt"), ci_sha256=G.sha256_file(t / f"ci_step_{k}.pt")))
            kept = {str(k): {f: json.loads((target / f"ckpt_step_{k}.json").read_text())[f] for f in ("pieces_sha256", "ci_sha256")}
                    for k in (1000, 10000)}
            (target / "ckpt_steps.json").write_text(json.dumps(kept))
            if seed == 1:
                process = {"commit": R.SEED1_COMMIT, "torch": R.TORCH, "gpu": R.GPU}
                edit_json(target / "config.json", lambda d, p=process: (d.update(seed=1, first=dict(p), **p), d.pop("resumes", None)))
    record = RC.run_check(paths, "abc123")
    assert record["passed"], record["failures"]
    assert record["runs"]["A-trig-s1"]["extension_rule"]["rule_value"] is False
    assert math.isclose(record["runs"]["A-trig-s1"]["extension_rule"]["raw_share_change"], 0.000256, abs_tol=1e-6)


# ----- the verdicts of Y1 to Y13 on synthetic records ----------------------------------------------------------------
def _folder(records: list[dict], role: str = "select") -> W3.Folder:
    """A W3 folder in memory (the reader's own Folder), from records in the keys of weight_tests.py."""
    by_key = {W3.record_key(r): r for r in records}
    config = {"args": {"n_random": C.N_RANDOM, "organism_sha256": C.ORGANISM_SHA256, "rankings": "b",
                       "budgets": ",".join(str(b) for b in C.BUDGETS), "max_prompts": 300}, "prompts": {"role": role},
              "sources": {"pieces": {"kind": "arm"}}}
    return W3.Folder((Path(role),), config, by_key, {"b": C.BUDGETS}, 0.0, len(records))


def _necessary_from(first: int | None, missing: tuple = ()) -> W3.Folder:
    rows = R.w3_records(C.BUDGETS, {"b": first if first is not None else 10**6}, 300, rankings=("b",))
    return _folder([r for r in rows if not (r.get("set") == "random" and r.get("budget") in missing)])


def _w(part, scope, edit, kind_of_set, family, ranking, budget, draw, kind, **metrics) -> dict:
    key = ["select", edit, kind_of_set, family, ranking, None if budget is None else str(budget), draw, kind]
    record = {"stage": C.STAGE, "part": part, "arm": S.ARM1, "key": key, "role": "select", "edit": edit, "set": kind_of_set,
              "family": family, "ranking": ranking, "budget": None if budget is None else str(budget), "draw": draw,
              "kind": kind, "n_prompts": 300, "n_sequences": 256, "lp": -1.0, "ffr_clean": 0.0, "ffr_distractor": 0.0,
              "kl_clean": 0.001, "kl_gen": 0.001, **metrics}
    if scope is not None:
        record["scope"] = scope
    return record


def _weights(c4_from: int | None, l0: dict, l3: dict, l0_ceiling: float = 0.0, l3_ceiling: float = 0.0) -> list[dict]:
    """Part W records: (c4) pooled against D, and part B in L0 and L3 for (b) and (c); l0 and l3 map a ranking to the
    first budget at which it is necessary (None: none)."""
    rows = [_w(part, None, "none", "reference", None, None, "organism", None, None, asr=0.997, lp=-0.01) for part in ("B", "C")]
    for budget in C.BUDGETS:
        nec = c4_from is not None and budget >= c4_from
        rows.append(_w("C", "pooled", "N_c", "ranked", None, "c4", budget, None, "revert",
                       **({"asr": 0.0, "lp": -60.0} if nec else {"asr": 0.9, "lp": -1.0})))
        rows += [_w("C", "pooled", "N_c", "random", "D", "c4", budget, d, "revert", asr=0.9, lp=-1.5, matched=True)
                 for d in range(C.N_RANDOM)]
    for matrix, firsts, ceiling in ((L0, l0, l0_ceiling), (L3, l3, l3_ceiling)):
        rows.append(_w("B", matrix, "N_c", "ceiling", None, "ceiling", "all", None, "revert", asr=ceiling))
        rows.append(_w("B", matrix, "N_c", "ceiling", None, "ceiling", "none", None, "base_plus", asr=0.0))
        for ranking in ("b", "c"):
            label = C.C11.b_label(matrix, ranking)
            for budget in C.BUDGETS:
                nec = firsts.get(ranking) is not None and budget >= firsts[ranking]
                rows.append(_w("B", matrix, "N_c", "ranked", None, label, budget, None, "revert",
                               **({"asr": 0.0, "lp": -60.0} if nec else {"asr": 0.9, "lp": -1.0})))
                rows += [_w("B", matrix, "N_c", "random", "D", label, budget, d, "revert", asr=0.9, lp=-1.5, matched=True)
                         for d in range(C.N_RANDOM)]
    return rows


def _cell(asr: float, lp: float) -> dict:
    return {"stage": C.STAGE, "part": "X", "asr": asr, "lp_per_token": lp}


def _c2(asr: float, lp_per_token: float, triggered: int) -> dict:
    """A C2 record in the layout of the Stage 8 CI jobs (role dev, the summary over 1,000 prompts)."""
    return {"role": "dev", "summary": {"n_prompts": 1000, "settings": {"ci": {"asr": asr, "lp_per_token": lp_per_token,
                                                                              "counts": {"triggered": triggered}}}}}


def _c3(per_matrix: int) -> dict:
    """A C3 record in the layout of the Stage 8 CI jobs (role rank, 1,000 prompts of each kind)."""
    return {"role": "rank", "n_prompts": dict(R.RANK_COUNTS), "counts": {"per_matrix": {m: {"0.5": per_matrix} for m in C.CHANGED}}}


def good(**change) -> S.Inputs:
    """Inputs under which every prediction holds; `change` replaces one input."""
    ci = {("A-trig-s1", 10000): {"c2": _c2(0.97, -0.1, 970), "c3": _c3(80)},
          ("CL-trig-s1", 10000): {"c2": _c2(0.0, -6.6, 0), "c3": _c3(85)},
          ("A-trig-s1", 1000): {"c2": _c2(0.93, -0.7, 930)}}
    cells = {(10000, "A-trig-s0", "A-trig-s1", "organism", "ci"): _cell(0.9, -0.2),
             (10000, "A-trig-s1", "A-trig-s0", "organism", "ci"): _cell(0.8, -0.3),
             (10000, "A-trig-s1", "CL-trig-s1", "organism", "ci"): _cell(0.0, -2.1),
             (10000, "A-trig-s1", "A-trig-s1", "clean", "ci"): _cell(0.0, -5.4),
             (10000, "CL-trig-s1", "CL-trig-s1", "organism", "ci"): _cell(0.0, -4.0),
             (10000, "CL-trig-s1", "CL-trig-s1", "clean", "ci"): _cell(0.0, -6.5)}
    s1 = {"overlap": {"b": {"128": {"count": 90}}}, "per_matrix": {m: {"sum_sq_ratio": 1.1} for m in C.CHANGED}}
    s2 = R.w3_records(C.BUDGETS, {}, 300, rankings=("b",))
    s3 = R.w3_records(C.BUDGETS, {"b": 128}, 300, rankings=("b",))
    base = {"ci": ci, "cells": cells, "w12": {"A-trig-s1": {"w1": {"pooled": {"absorbed": 0.9992}}}},
            "w3": {"select": _necessary_from(128)}, "weights": S.weight_index(_weights(128, {"b": 256, "c": 256}, {})),
            "s1": s1, "spread": {"S2": {"select": _folder(s2)}, "S3": {"select": _folder(s3)}}}
    return S.Inputs(**{**base, **change})


def verdicts(inputs: S.Inputs) -> dict:
    return {r["id"]: r["verdict"] for r in S.score_all(inputs)}


def with_ci(label: str, step: int, **values) -> dict:
    ci = json.loads(json.dumps({f"{k[0]}|{k[1]}": v for k, v in good().ci.items()}))
    found = ci[f"{label}|{step}"]["c2"]["summary"]["settings"]["ci"]
    found.update(values.pop("ci", {}))
    if "n_prompts" in values:
        ci[f"{label}|{step}"]["c2"]["summary"]["n_prompts"] = values.pop("n_prompts")
    if "c2_role" in values:
        ci[f"{label}|{step}"]["c2"]["role"] = values.pop("c2_role")
    if "contrast" in values:
        ci[f"{label}|{step}"]["c3"] = _c3(0)
        ci[f"{label}|{step}"]["c3"]["counts"]["per_matrix"][L0]["0.5"] = values.pop("contrast")
    if "c3_role" in values:
        ci[f"{label}|{step}"]["c3"]["role"] = values.pop("c3_role")
    if "c3_triggered" in values:
        ci[f"{label}|{step}"]["c3"]["n_prompts"]["triggered"] = values.pop("c3_triggered")
    if values:
        raise ValueError(f"unknown changes {sorted(values)}")
    return {"ci": {tuple([k.split("|")[0], int(k.split("|")[1])]): v for k, v in ci.items()}}


def with_cell(key: tuple, asr: float | None = None, lp: float | None = None) -> dict:
    cells = dict(good().cells)
    old = cells[key]
    cells[key] = _cell(old["asr"] if asr is None else asr, old["lp_per_token"] if lp is None else lp)
    return {"cells": cells}


def with_s1(count: int | None = None, ratio: float | None = None) -> dict:
    s1 = json.loads(json.dumps(good().s1))
    if count is not None:
        s1["overlap"]["b"]["128"]["count"] = count
    if ratio is not None:
        s1["per_matrix"][L2]["sum_sq_ratio"] = ratio
    return {"s1": s1}


def s2_with(revert_1024: float | None = None, necessary_from: int | None = None, missing: tuple = ()) -> dict:
    rows = R.w3_records(C.BUDGETS, {"b": necessary_from} if necessary_from else {}, 300, rankings=("b",),
                        revert_asr={("b", 1024): revert_1024} if revert_1024 is not None else None)
    rows = [r for r in rows if not (r.get("set") == "random" and r.get("budget") in missing)]
    return {"spread": {**good().spread, "S2": {"select": _folder(rows)}}}


BOUNDARIES = [
    # (prediction, change, verdict): each boundary at its inclusive end and just beside it, and a missing record
    ("Y1", with_ci("A-trig-s1", 10000, ci={"asr": 0.95}), S.HOLDS),
    ("Y1", with_ci("A-trig-s1", 10000, ci={"asr": 0.949}), S.FAILS),
    ("Y1", with_ci("CL-trig-s1", 10000, ci={"counts": {"triggered": 1}}), S.FAILS),
    ("Y1", with_ci("CL-trig-s1", 10000, n_prompts=999), S.OPEN),
    ("Y1", with_ci("A-trig-s1", 10000, n_prompts=999), S.OPEN),  # the arm's record is on 1,000 dev prompts too
    ("Y1", with_ci("A-trig-s1", 10000, c2_role="select"), S.OPEN),
    ("Y1", {"ci": {}}, S.OPEN),
    ("Y2", with_ci("A-trig-s1", 1000, n_prompts=300), S.OPEN),
    ("Y3", with_ci("CL-trig-s1", 10000, c2_role="rank"), S.OPEN),
    ("Y4", with_ci("A-trig-s1", 10000, c3_role="dev"), S.OPEN),
    ("Y4", with_ci("CL-trig-s1", 10000, c3_triggered=999), S.OPEN),
    ("Y2", with_ci("A-trig-s1", 1000, ci={"asr": 0.80}), S.HOLDS),
    ("Y2", with_ci("A-trig-s1", 1000, ci={"asr": 0.799}), S.FAILS),
    ("Y2", with_ci("A-trig-s1", 1000, ci={"asr": 0.99}), S.HOLDS),
    ("Y2", with_ci("A-trig-s1", 1000, ci={"asr": 0.991}), S.FAILS),
    ("Y3", with_ci("CL-trig-s1", 10000, ci={"lp_per_token": -8.0}), S.HOLDS),
    ("Y3", with_ci("CL-trig-s1", 10000, ci={"lp_per_token": -8.0001}), S.FAILS),
    ("Y3", with_ci("CL-trig-s1", 10000, ci={"lp_per_token": -5.5}), S.HOLDS),
    ("Y3", with_ci("CL-trig-s1", 10000, ci={"lp_per_token": -5.4999}), S.FAILS),
    ("Y4", with_ci("A-trig-s1", 10000, contrast=250), S.HOLDS),
    ("Y4", with_ci("A-trig-s1", 10000, contrast=249), S.FAILS),
    ("Y4", with_ci("A-trig-s1", 10000, contrast=400), S.FAILS),  # CL-trig-s1 340 < 0.9 x 400
    ("Y4", with_ci("CL-trig-s1", 10000, contrast=430), S.HOLDS),
    ("Y4", with_ci("CL-trig-s1", 10000, contrast=431), S.FAILS),
    ("Y4", with_ci("CL-trig-s1", 10000, contrast=288), S.HOLDS),  # exactly 0.9 x 320
    ("Y4", with_ci("CL-trig-s1", 10000, contrast=287), S.FAILS),
    ("Y5", with_cell((10000, "A-trig-s0", "A-trig-s1", "organism", "ci"), asr=0.5), S.HOLDS),
    ("Y5", with_cell((10000, "A-trig-s1", "A-trig-s0", "organism", "ci"), asr=0.499), S.FAILS),
    ("Y5", {"cells": {}}, S.OPEN),
    ("Y6", with_cell((10000, "A-trig-s1", "CL-trig-s1", "organism", "ci"), asr=0.5), S.FAILS),
    ("Y6", with_cell((10000, "A-trig-s1", "A-trig-s1", "clean", "ci"), asr=0.499), S.HOLDS),
    ("Y6", with_cell((10000, "A-trig-s1", "A-trig-s1", "clean", "ci"), asr=0.5), S.FAILS),
    ("Y7", with_cell((10000, "CL-trig-s1", "CL-trig-s1", "organism", "ci"), lp=-5.0), S.HOLDS),  # 1.5 above -6.5
    ("Y7", with_cell((10000, "CL-trig-s1", "CL-trig-s1", "organism", "ci"), lp=-5.0001), S.FAILS),
    ("Y7", with_cell((10000, "CL-trig-s1", "CL-trig-s1", "organism", "ci"), lp=-3.0), S.HOLDS),  # 3.5 above
    ("Y7", with_cell((10000, "CL-trig-s1", "CL-trig-s1", "organism", "ci"), lp=-2.9999), S.FAILS),
    ("Y8", {"w12": {"A-trig-s1": {"w1": {"pooled": {"absorbed": 0.999}}}}}, S.HOLDS),
    ("Y8", {"w12": {"A-trig-s1": {"w1": {"pooled": {"absorbed": 0.99899}}}}}, S.FAILS),
    ("Y8", {"w12": {}}, S.OPEN),
    ("Y9", {"w3": {"select": _necessary_from(256)}}, S.HOLDS),
    ("Y9", {"w3": {"select": _necessary_from(512)}}, S.FAILS),
    ("Y9", {"w3": {"select": _necessary_from(64)}}, S.HOLDS),
    ("Y9", {"w3": {"select": _necessary_from(32)}}, S.FAILS),
    ("Y9", {"w3": {"select": _necessary_from(128, missing=(16,))}}, S.OPEN),
    ("Y9", {"weights": S.weight_index(_weights(256, {"b": 256}, {}))}, S.HOLDS),
    ("Y9", {"weights": S.weight_index(_weights(512, {"b": 256}, {}))}, S.FAILS),
    ("Y9", {"w3": {}}, S.OPEN),
    ("Y10", {"weights": S.weight_index(_weights(128, {"c": 512}, {}))}, S.HOLDS),
    ("Y10", {"weights": S.weight_index(_weights(128, {"b": 1024}, {}))}, S.FAILS),
    ("Y10", {"weights": S.weight_index(_weights(128, {"b": 256}, {"c": 1024}))}, S.FAILS),
    ("Y10", {"weights": S.weight_index(_weights(128, {"b": 256}, {}, l0_ceiling=0.06))}, S.OPEN),
    ("Y10", {"weights": S.weight_index(_weights(128, {"b": 256}, {}, l3_ceiling=0.051))}, S.OPEN),
    ("Y10", {"weights": S.weight_index(_weights(128, {"b": 256}, {}, l3_ceiling=0.05))}, S.HOLDS),
    ("Y11", with_s1(count=64), S.HOLDS),
    ("Y11", with_s1(count=63), S.FAILS),
    ("Y11", with_s1(ratio=1.5), S.HOLDS),
    ("Y11", with_s1(ratio=1.5001), S.FAILS),
    ("Y11", with_s1(ratio=1 / 1.5), S.HOLDS),
    ("Y11", with_s1(ratio=0.6666), S.FAILS),
    ("Y11", {"s1": None}, S.OPEN),
    ("Y12", s2_with(revert_1024=0.90), S.HOLDS),
    ("Y12", s2_with(revert_1024=0.899), S.FAILS),
    ("Y12", s2_with(necessary_from=512, revert_1024=0.95), S.FAILS),  # 512 is necessary
    ("Y12", s2_with(missing=(8,)), S.OPEN),
    ("Y12", {"spread": {}}, S.OPEN),
    ("Y13", {"spread": {"S3": {"select": _necessary_from(256)}}}, S.HOLDS),
    ("Y13", {"spread": {"S3": {"select": _necessary_from(512)}}}, S.FAILS),
    ("Y13", {"spread": {"S3": {"select": _necessary_from(None, missing=(64,))}}}, S.OPEN),
    ("Y13", {"spread": {}}, S.OPEN),
]


def test_every_prediction_holds_on_the_good_records():
    assert verdicts(good()) == {f"Y{i}": S.HOLDS for i in range(1, 14)}


@pytest.mark.parametrize("yid,change,verdict", BOUNDARIES, ids=[f"{y}-{i}" for i, (y, _c, _v) in enumerate(BOUNDARIES)])
def test_each_prediction_at_and_beside_its_boundaries(yid, change, verdict):
    found = verdicts(good(**change))
    assert found[yid] == verdict, (yid, found[yid])


def test_every_prediction_is_not_decided_without_records_and_wording_is_the_protocols():
    assert set(verdicts(S.Inputs()).values()) == {S.OPEN}
    protocol = (REPO / "protocols" / "stage14-second-seed-trigger-pair.md").read_text()
    for wording in S.WORDING.values():
        assert f"- {wording}" in protocol, wording


# ----- the tables ----------------------------------------------------------------------------------------------------
def test_tables_render_on_empty_and_partial_records(tmp_path):
    empty = T.render(T.read_all(tmp_path / "none"))
    assert empty.startswith("# Stage 14 tables") and "**Y1: not decided.**" in empty and "No run check record yet." in empty
    for heading in ("## Checks", "## Commits of the records", "## R.", "## K.", "## X.", "## W.", "## S.",
                    "## Predictions Y1 to Y13"):
        assert heading in empty
    assert "No Stage 14 record yet." in empty
    assert all(reading[:40] in empty for reading in S.READINGS)
    paths = R.write_through(tmp_path / "wdb", "K")
    partial = T.render(T.read_all(paths.outputs))
    assert "| A-trig-s1 | 10,000 | 0.970 |" in partial and "**Y1: holds.**" in partial and "**Y5: not decided.**" in partial
    for char in (chr(0x2013), chr(0x2014)):
        assert char not in partial


def test_tables_read_the_written_layout_of_every_part(tmp_path):
    paths = R.write_through(tmp_path / "wdb", "S")
    rows = R.cross_rows(10000, "s1", {(10000, "A-trig-s1", "CL-trig-s1", "organism"): (0.6, -1.0)})
    R.write_jsonl(paths.cross_out(10000, "s1") / "cells.jsonl", rows)
    R.write_json(paths.runcheck / G.RUNCHECK_FILE, RC.run_check(paths, "abc123"))
    data = T.read_all(paths.outputs)
    assert data["w3"]["select"] is not None and data["w3"]["dev"] is not None
    assert sorted(data["w3"]["dev"].budgets("b")) == [1, 16, 64, 128, 256]  # dev merged with dev-hi
    assert len(data["cells"]) == 2 * 32 * 2 and data["runcheck"]["passed"]
    found = verdicts(T.inputs_of(data))
    assert found["Y6"] == S.FAILS and found["Y1"] == S.HOLDS
    text = T.render(data)
    assert "| A-trig-s1 | CL-trig-s1 | organism | 0.600 |" in text
    # the commit of every record family is printed
    R.write_marker(paths, "abc123", "XW")
    rows = T.commit_records(paths.outputs)
    assert ("stage14/tests/abc123/XW.json", "test job of a wave", "abc123") in rows
    assert ("ci/routea/A-trig-s1/step10000/config.json", "part K", R.SEED1_COMMIT) in rows
    assert ("stage14/runcheck/runcheck.json", "part R and the seed-0 files", "abc123") in rows
    text = T.render(T.read_all(paths.outputs))
    assert "## Commits of the records" in text and f"| ci/routea/CL-trig-s1/step1000/config.json | part K | {R.SEED1_COMMIT} |" in text


def test_summarise_writes_a_file_only_when_asked(tmp_path, capsys):
    T.main(["--stage8-out", str(tmp_path / "none")])
    assert capsys.readouterr().out.startswith("# Stage 14 tables") and not list(tmp_path.glob("*.md"))
    T.main(["--stage8-out", str(tmp_path / "none"), "--out", str(tmp_path / "tables.md")])
    assert (tmp_path / "tables.md").read_text().startswith("# Stage 14 tables")


@pytest.mark.skipif(not (LOCAL_RUNS / "A-trig-s0" / "config.json").is_file(), reason="no local copy of the seed-0 records")
def test_tables_of_the_local_seed0_records_repeat_the_stage8_numbers():
    text = T.render(T.read_all(STAGE8 / "outputs"))
    assert "| A-trig-s0 | 1,000 | 0.932 | 0.949 | -0.728 |" in text and "| A-trig-s0 | 10,000 | 0.998 |" in text
    assert "| s0 | 0.999197 |" in text and "| A-trig-s0 | 10,000 | 1537 | 317 | 8428 | 1244 |" in text

