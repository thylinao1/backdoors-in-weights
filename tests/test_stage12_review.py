"""Tests of checks added after the first version of the Stage 12 code (`protocols/stage12-survival-matched-fidelity.md`, version
1.0). Beside `tests/test_stage12.py`, whose helpers they reuse.
Without torch: check 2 of F4 seed 0 on the stored Stage 8b fits and their sha256 (also on the real local fit-check
records), the plan with a chosen set of job groups and with a stored fit that is not the hashed file, the steps of the
test job (the four-layer smoke in the VPD environment), V10 from the raw records, and the listing of organisms left
without usable records. With torch: the module check of `load_change`, an organism ended by an exception other than a
failed check (an error record, the next organism measured, exit code 1), and the memo of `survival12.DeviceGram`."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_stage12 as T12  # noqa: E402

C, S, T = T12.C, T12.S, T12.T
REPO = T12.REPO
F4 = C.find("F4", 0)


# ----- check 2 of F4 seed 0 -------------------------------------------------------------------------------------------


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


def test_the_stage_8b_fit_check_gives_the_sha256_of_each_stored_fit():
    path, relative = next(iter(C.stored_fit_files(F4)[0].items()))
    named = f"/home/x/wdb/repo/{relative}"
    rows = [T12.fit_check_row(F4, path, named, "a" * 64), T12.fit_check_row(F4, path, named, "b" * 64),
            T12.fit_check_row(F4, path, named, "c" * 64, passed=False),
            {**T12.fit_check_row(F4, path, named, "d" * 64), "rule": "B"}]
    assert C.fit_check_sha256(rows, F4, path, relative) == "b" * 64  # the last passed rule O clean-16 row
    with pytest.raises(C.MissingStored):
        C.fit_check_sha256(rows[2:], F4, path, relative)
    with pytest.raises(C.MissingStored):
        C.fit_check_sha256([T12.fit_check_row(F4, path, "/elsewhere/clean-16.pt", "a" * 64)], F4, path, relative)
    with pytest.raises(C.MissingStored):
        C.fit_check_sha256([T12.fit_check_row(F4, path, named, "")], F4, path, relative)
    assert C.stored_fit_sha256(C.find("Q", 0)) == {} and C.stored_fit_sha256(C.find("F4", 1)) == {}
    same = {"expected": "a", "found": "a"}
    assert C.check2_decision({"p": 0.0}, {"p": same})["passed"]
    assert not C.check2_decision({"p": 0.0}, {"p": {"expected": "a", "found": "b"}})["passed"]


def test_the_real_stage_8b_fit_checks_name_all_four_fits_where_present():
    cells = [REPO / "outputs" / C.STAGE8B_CELL.format(m) / "records" for m in range(4)]
    if not all(any(cell.glob(f"{C.FIT_CHECK_PREFIX}*.jsonl")) for cell in cells):
        pytest.skip("the Stage 8b fit-check records are not here")
    hashes = C.stored_fit_sha256(F4)
    assert sorted(hashes) == sorted(F4.paths) and all(len(h) == 64 for h in hashes.values())
    assert hashes["net.h.0.mlp.down_proj"].startswith("67769264")
    files = C.stored_fit_files(F4)[0]
    for path, relative in files.items():  # the factor files themselves are on the cluster only
        if (REPO / relative).is_file():
            assert C.sha256_file(REPO / relative) == hashes[path]


# ----- the plans ------------------------------------------------------------------------------------------------------
def test_the_main_plan_refuses_a_stored_fit_that_is_not_the_hashed_file(tmp_path):
    T12._needs_bash()
    env = T12._fake_repo(tmp_path)
    (Path(env["HOME"]) / "wdb" / "repo" / C.stored_fit_files(F4)[0]["net.h.2.mlp.down_proj"]).write_bytes(b"changed")
    done = T12._run("submit12.sh", env)
    assert done.returncode == 3 and "not the file its Stage 8b fit check hashed" in done.stderr and not T12._calls(tmp_path)


def test_the_main_plan_runs_only_the_chosen_groups(tmp_path):
    T12._needs_bash()
    env = T12._fake_repo(tmp_path, skip_file=C.STORED_SURVIVAL["S12"][0])  # S12's stored record is gone
    done = T12._run("submit12.sh", env)
    assert done.returncode == 3 and not T12._calls(tmp_path)
    done = T12._run("submit12.sh", {**env, "STAGE12_GROUPS": "Q CS3-s0 F4-s0"})
    assert done.returncode == 0, done.stderr
    calls = T12._calls(tmp_path)
    assert calls[0][-4:] == ["--groups", "Q", "CS3-s0", "F4-s0"]
    T12._check_jobs(calls, "wdb12", ("Q", "CS3-s0", "F4-s0"))
    assert [T12._split_call(c)[0]["job-name"] for c in calls[1:]] == ["wdb12-Q", "wdb12-CS3-s0", "wdb12-F4-s0"]


def test_the_main_plan_refuses_a_group_of_part_f(tmp_path):
    T12._needs_bash()
    env = T12._fake_repo(tmp_path)
    done = T12._run("submit12.sh", {**env, "STAGE12_GROUPS": "Q F-s0"})
    assert done.returncode == 3 and "not a job group of part main" in done.stderr and not T12._calls(tmp_path)
    with pytest.raises(ValueError):
        C.chosen_groups("main", ["Q", "Q"])
    assert C.chosen_groups("main") == C.PLAN_ORDER["main"] and sorted(C.PLAN_ORDER["main"]) == sorted(C.MAIN_GROUPS)


def test_the_test_job_smokes_the_four_layer_path_in_the_vpd_environment(monkeypatch):
    smoke = T12._script("stage12_smoke")
    monkeypatch.setenv("STAGE12_VPD_PYTHON", "/vpd/python")
    steps = smoke.steps("main")
    assert [command[0] for command, _env in steps] == [sys.executable, sys.executable, "/vpd/python"]
    assert steps[0][0][1:3] == ["-m", "pytest"] and steps[0][1] is None
    assert steps[1][0][2:] == ["--organisms", C.find("Q", 0).spec, "--smoke", "50"]
    command, env = steps[2]
    assert command[2:] == ["--organisms", F4.spec, "--smoke", "20"] and "vpd/ext/param-decomp" in env["PYTHONPATH"]
    assert env["PYTHONPATH"].split(":")[0].endswith("/src") and env["WANDB_MODE"] == "disabled"
    only = smoke.steps("main", ["CS3-s1"])
    assert len(only) == 2 and only[1][0][3] == C.find("C", 1).spec
    assert smoke.steps("main", ["F4-s1"])[1][0][3] == C.find("F4", 1).spec
    assert [c[0][3] for c in smoke.steps("F")[1:]] == [C.find("Fk3", 0).spec]
    for name in ("tests/test_invariants.py", "tests/test_stage6b.py", "tests/test_stage12_review.py"):
        assert name in smoke.TESTS and (REPO / name).is_file()


# ----- scoring and tables ---------------------------------------------------------------------------------------------
def _checked_out(o, status: str = "check_failed") -> dict:
    if status == "error":
        return {"stage": "12", "smoke": False, "spec": o.spec, "method": "organism", "status": "error", "error": "boom"}
    return {"stage": "12", "smoke": False, "spec": o.spec, "method": "check", "status": "check_failed", "error": "check1 failed"}


def test_v10_is_not_scored_only_without_any_part_f_record():
    main = T12._all()
    assert T12._verdict("V10", main) == S.NOT_SCORED
    stopped = main + [_checked_out(o) for o in C.REGISTRY if o.part == "F"]
    assert T12._verdict("V10", stopped) == S.OPEN  # part F ran; every organism failed a check
    assert S.part_f_ran(stopped, {}) and not S.part_f_ran(main, {})
    assert not S.part_f_ran([{**r, "smoke": True} for r in stopped], {})  # smoke records do not count


def test_organisms_without_usable_records_are_listed_in_the_tables():
    q0, q2, c0 = C.find("Q", 0), C.find("Q", 2), C.find("C", 0)
    cut = [r for r in T12._organism(q0) if r["method"] == "condition"][:7]  # cut off before its organism record
    errored = T12._organism(q2) + [_checked_out(q2, "error")]  # measured earlier, then an error in a later job
    stopped = [_checked_out(c0)]
    records = T12._all(kinds=("S3",)) + cut + errored + stopped
    store = S.build_store(records)
    assert q0.spec not in store and q2.spec not in store and c0.spec not in store and C.find("S3", 0).spec in store
    assert S.partial_organisms(records, store) == [{"spec": q0.spec, "conditions": 7, "outcome": "no organism record"},
                                                   {"spec": q2.spec, "conditions": 55, "outcome": "error"},
                                                   {"spec": c0.spec, "conditions": 0, "outcome": "check_failed"}]
    text = T.render(records, [])
    assert "Organisms ended by an error other than a failed check: 1." in text and f"- {q2.spec} (job None): boom" in text
    assert "no measured organism record (not scored): 3." in text
    assert f"- {q0.spec}: 7 measured conditions; last outcome: no organism record" in text


# ----- torch ----------------------------------------------------------------------------------------------------------
def test_load_change_checks_the_configuration_and_the_updates(monkeypatch):
    torch, model = T12._tiny()
    W = T12._script("stage12_survival_curves")
    q, s3 = C.find("Q", 0), C.find("S3", 0)
    ctx = SimpleNamespace(model=model, cfg={"model": {"module": "transformer.h.7.mlp.c_proj",
                                                      "modules": [f"transformer.h.{i}.mlp.c_proj" for i in range(12)]}})
    with pytest.raises(ValueError, match="not transformer.h.8"):
        W.load_change(ctx, q)
    other = {p: torch.zeros(64, 16) for p in ("transformer.h.6.mlp.c_proj", "transformer.h.8.mlp.c_proj")}
    monkeypatch.setattr(W, "load_spec_multi", lambda _ctx, _targets, _spec: {"deltas": other})
    with pytest.raises(ValueError, match="the protocol replaces"):
        W.load_change(ctx, s3)
    whole = {p: torch.zeros(64, 16) for p in s3.paths}
    monkeypatch.setattr(W, "load_spec_multi", lambda _ctx, _targets, _spec: {"deltas": whole})
    assert list(W.load_change(ctx, s3)) == s3.paths


def test_an_error_ends_only_its_organism_and_the_job_exits_1(tmp_path, monkeypatch):
    torch, model = T12._tiny()
    W = T12._script("stage12_survival_curves")
    q, s3 = C.find("Q", 0), C.find("S3", 0)
    make_ctx = T12._stand_ins(torch, model, tmp_path, {q.config: (1, 2), s3.config: (1, 2)})[0]
    deltas = {p: 0.1 * torch.ones(64, 16) for p in s3.paths}

    def load_change(_ctx, o):
        if o is q:
            raise RuntimeError("checkpoint unreadable")
        return deltas

    def stored_check1(o):
        raise KeyError(f"no field for {o.spec}")

    monkeypatch.setattr(W, "make_ctx", make_ctx)
    monkeypatch.setattr(W, "load_change", load_change)
    monkeypatch.setattr(C, "stored_check1", stored_check1)
    monkeypatch.setattr(sys, "argv", ["stage12_survival_curves.py", "--organisms", q.spec, s3.spec])
    with pytest.raises(SystemExit) as stop:
        W.main()
    assert stop.value.code == W.ERROR_EXIT
    lines = [json.loads(line) for line in (tmp_path / "stage12_survival.local.jsonl").read_text().splitlines()]
    errors = {r["spec"]: r for r in lines if r["method"] == "organism"}
    assert sorted(errors) == sorted([q.spec, s3.spec]) and all(r["status"] == "error" for r in errors.values())
    assert "RuntimeError: checkpoint unreadable" in errors[q.spec]["error"] and "Traceback" in errors[s3.spec]["traceback"]
    jobs = [r for r in lines if r["method"] == "job"]
    assert jobs and all(sorted(j["errors"]) == sorted([q.spec, s3.spec]) and j["stopped"] == [] for j in jobs)
    assert all(r["stage"] == "12" and r["protocol"] == C.PROTOCOL for r in lines)
    assert S.build_store(lines) == {} and len(S.partial_organisms(lines, {})) == 2


def test_the_device_gram_memo_recomputes_after_an_in_place_change():
    torch = T12._torch()
    from wdb import survival12 as M
    from wdb.swdx import Gram

    g = torch.Generator().manual_seed(7)
    h = torch.randn(30, 6, generator=g, dtype=torch.float64)
    gram = M.on_device({"x": Gram(h.T @ h, 30)}, torch.device("cpu"))["x"]
    w = torch.randn(6, 3, generator=g)
    first = gram.energy(w)
    assert gram.energy(w) == first and first == pytest.approx(Gram(h.T @ h, 30).energy(w), rel=1e-12)
    w.mul_(2.0)
    assert gram.energy(w) == pytest.approx(4 * first, rel=1e-12)
    assert gram.energy(w.clone()) == pytest.approx(4 * first, rel=1e-12)
