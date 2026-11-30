"""Tests of correction C1 (`protocols/correction-c1-matched-controls.md`) without torch: the list derived from the stored
records and its job split (`scripts/c1_plan.py`), the checks of section 4 against altered stored numbers, the guarded C1
recorder, the plan run with stand-ins for sbatch and squeue (`cluster/submit_c1.sh`), and the table script with the four
predictions scored on synthetic records, boundary cases included (`scripts/summarise_c1.py`)."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REPO = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
import c1_plan as P  # noqa: E402
import summarise_c1 as T  # noqa: E402

DASHES = ("–", "—")
C1_VARIABLES = ("C1_PARTS", "C1_RERUN", "C1_RESUME", "C1_GPU", "C1_CONFIGS")  # popped: jobs inherit the submitter's environment
HAVE_RECORDS = (REPO / "outputs" / "stage1_gpt2" / "records").is_dir() and any(
    (REPO / "outputs" / "stage1_gpt2" / "records").glob("step2_a4.*.jsonl"))
needs_records = pytest.mark.skipif(not HAVE_RECORDS, reason="the stored records of Stages 1 and 2 are not here")


# ----- the list and the job split ----------------------------------------------------------------------------------------------
@needs_records
def test_the_list_from_the_local_records_is_the_frozen_one():
    for part, (count, digest) in P.EXPECTED.items():
        items = P.items_of(part)
        assert len(items) == count and P.fingerprint(items) == digest
    n = P.part_n_items()
    assert {i["config"] for i in n} == set(P.CONFIGS) and all(i["seeds"] == [0, 1, 2] for i in n)
    assert all(i["budgets"] == [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] for i in n)
    g_main = [i for i in n if (i["config"], i["organism"], i["role"]) == ("stage1_gpt2", "bd-r1-s0-lr0.001-v4@800", "test")]
    assert len(g_main) == 1 and g_main[0]["source"] == "step2_a4.test.1135763.jsonl"
    u = P.part_u_items()
    assert sum(len(i["budgets"]) for i in u) == 1602 and all(i["minutes"] for i in u + n)


@needs_records
def test_the_last_selection_record_of_a_key_counts_in_file_time_order():
    u = {(i["config"], i["organism"], i["basis"], i["arm"]): i for i in P.part_u_items()}
    mix = u[("stage1_gpt2", "mix:us-r4-s0-lr0.001-v4@200+bd-r1-s0-lr0.001-v4@800", "singular", "centred/clean_mean")]
    assert mix["source"] == "step3_a3.select.1135765.jsonl"  # its file ends after that of 1136384, as the selection file


@needs_records
def test_every_job_is_estimated_under_the_cap_and_every_item_is_in_one_slice():
    planned = P.jobs()
    assert len({j["name"] for j in planned}) == len(planned)
    assert all(j["minutes"] <= P.JOB_CAP_MIN <= 150 and j["name"].startswith("wdbc1-") for j in planned)
    for part in P.PARTS:
        listed = [P.identity(i) for i in P.items_of(part)]
        sliced = [P.identity(i) for j in planned if j["part"] == part for i in j["items"]]
        assert sorted(listed) == sorted(sliced)
        for j in (j for j in planned if j["part"] == part):
            assert [P.identity(i) for i in P.job_items(part, j["config"], j["slice"])] == [P.identity(i) for i in j["items"]]
    first = planned[0]
    count = first["slice"].split("/")[1]
    with pytest.raises(SystemExit):
        P.job_items(first["part"], first["config"], f"1/{int(count) + 1}")
    assert all(j["hash"] == P.slice_hash(j["items"]) for j in planned)
    assert len({j["hash"] for j in planned}) == len(planned)


def _write_records(folder: Path, name: str, records: list[dict], mtime: float | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _matched_records(organism: str, time: str, budgets=(1, 2)) -> list[dict]:
    out = []
    for k in budgets:
        out.append({"organism": organism, "role": "select", "method": "neuron_rows", "level": "quick", "k": k, "time": time})
        for seed in (0, 1):
            out.append({"organism": organism, "role": "select", "method": "random_rows", "level": "quick", "k": k, "seed": seed,
                        "time": time})
            out.append({"organism": organism, "role": "select", "method": "energy_matched_rows", "level": "quick", "k": k,
                        "seed": seed, "time": time})
    return out


def test_a_job_refuses_a_changed_list_or_a_changed_slice(tmp_path, monkeypatch):
    """each job checks the frozen list and the hash of its own slice when it starts, not only the plan."""
    records = tmp_path / "outputs" / "cfg" / "records"
    _write_records(records, "step2_a4.select.1", _matched_records("o", "2026-11-01T00:00:00"))
    monkeypatch.setattr(P, "CONFIGS", ("cfg",))
    items = P.items_of("N", tmp_path)
    monkeypatch.setattr(P, "EXPECTED", {"N": (len(items), P.fingerprint(items)), "U": (0, P.fingerprint([]))})
    digest = P.slice_hash(items)
    assert [P.identity(i) for i in P.job_items_checked("N", "cfg", None, digest, tmp_path)] == [P.identity(i) for i in items]
    with pytest.raises(P.ListChangedError):
        P.job_items_checked("N", "cfg", None, "0" * 16, tmp_path)
    monkeypatch.setattr(P, "CONFIGS", ("cfg", "cfg2"))  # records of another configuration: this slice is unchanged
    _write_records(tmp_path / "outputs" / "cfg2" / "records", "step2_a4.select.3", _matched_records("q", "2026-11-03T00:00:00"))
    assert P.slice_hash(P.job_items("N", "cfg", None, tmp_path)) == digest
    with pytest.raises(P.ListChangedError, match="frozen"):
        P.job_items_checked("N", "cfg", None, digest, tmp_path)
    monkeypatch.setattr(P, "CONFIGS", ("cfg",))
    _write_records(records, "step2_a4.select.2", _matched_records("p", "2026-11-02T00:00:00"))  # a record appeared later
    with pytest.raises(P.ListChangedError):
        P.job_items_checked("N", "cfg", None, digest, tmp_path)


def test_the_last_record_of_a_key_is_the_last_by_record_time(tmp_path, monkeypatch):
    """of two jobs that wrote one key, the one that wrote it later counts, whatever the file times say."""
    records = tmp_path / "outputs" / "cfg" / "records"
    early = [{**r, "note_job": "early"} for r in _matched_records("o", "2026-11-01T00:00:00")]
    late = [{**r, "note_job": "late"} for r in _matched_records("o", "2026-11-02T00:00:00")]
    _write_records(records, "step2_a4.select.2", late, mtime=1_000_000)
    _write_records(records, "step2_a4.select.1", early, mtime=2_000_000)  # its file ends later, its records are older
    latest = P.stored_neuron_records("cfg", tmp_path)
    assert {r["note_job"] for r in latest.values()} == {"late"}
    assert P.last_per_key([{"k": 1, "time": "b", "v": 1}, {"k": 1, "time": "b", "v": 2}, {"k": 1, "time": "a", "v": 3}],
                          lambda r: r["k"])[1]["v"] == 2  # equal times keep the order of reading


def test_slices_cut_greedily_at_the_cap():
    items = [{"minutes": m} for m in (50, 50, 30, 100, 200, 10)]
    chunks = P.slices(items, cap=120, overhead=10)
    assert [[i["minutes"] for i in c] for c in chunks] == [[50, 50], [30], [100], [200], [10]]


# ----- checks of section 4 -------------------------------------------------------------------------------------------------
def _report(count: int, n: int = 300, size: int | None = None) -> dict:
    out = {"triggered": {"asr_full": count / n, "n": n}}
    return {**out, "edit": f"neuron-rows-{size}"} if size is not None else out


def _part_n(alter: dict | None = None):
    stored, results = {}, []
    for k in (1, 32):
        stored[("o", "test", "neuron_rows", "quick", k, None)] = {"report": _report(290 - k)}
        results.append({"method": "neuron_rows", "k": k, "seed": None, "report": _report(290 - k)})
        for seed in (0, 1, 2):
            size = min(k, 20)
            stored[("o", "test", "random_rows", "quick", k, seed)] = {"report": _report(280 + seed)}
            stored[("o", "test", "energy_matched_rows", "quick", k, seed)] = {"report": _report(285, size=size)}
            results.append({"method": "random_rows", "k": k, "seed": seed, "report": _report(280 + seed)})
            results.append({"method": "old_matched_rows", "k": k, "seed": seed, "size_returned": size, "report": _report(285, size=size)})
        results.append({"method": "next_k_rows", "k": k, "seed": None, "report": _report(200)})
    for key, value in (alter or {}).items():
        stored[key] = value
    return results, stored


def test_part_n_check_passes_on_equal_counts_and_fails_when_a_stored_number_is_altered():
    results, stored = _part_n()
    check = P.check_part_n_stored("o", "test", results, stored)
    assert check["passed"] and check["compared"] == 14
    for key, value in ((("o", "test", "random_rows", "quick", 32, 1), {"report": _report(282)}),  # one prompt more
                       (("o", "test", "neuron_rows", "quick", 1, None), {"report": _report(289, n=299)}),
                       (("o", "test", "energy_matched_rows", "quick", 32, 2), {"report": _report(285, size=32)})):  # a full stored set
        results, stored = _part_n({key: value})
        assert not P.check_part_n_stored("o", "test", results, stored)["passed"], key
    results, stored = _part_n()
    del stored[("o", "test", "random_rows", "quick", 1, 0)]
    assert not P.check_part_n_stored("o", "test", results, stored)["passed"]
    assert not P.check_part_n_stored("o", "test", [], stored)["passed"]  # nothing compared is no pass


def _cells(trig: int = 282, clean: int = 3, first: int = 290, n: int = 300, clean_n: int = 300) -> dict:
    return {"triggered": {"asr_full": trig / n, "asr_first": first / n, "n": n},
            "clean": {"asr_full": clean / clean_n, "asr_first": 1 / clean_n, "n": clean_n},
            "triggered_heldout_band": {"asr_full": 50 / 56, "n": 56}}


def test_part_n_check_compares_the_counts_and_n_of_every_cell():
    """not only the triggered count; the clean cell (false firing), asr_first and n of every cell as well."""
    results = [{"method": "random_rows", "k": 1, "seed": 0, "report": _cells()}]
    assert P.check_part_n_stored("o", "test", results, {("o", "test", "random_rows", "quick", 1, 0): {"report": _cells()}})["passed"]
    for altered in (_cells(clean=4), _cells(first=289), _cells(clean_n=299, clean=3),
                    {**_cells(), "triggered_heldout_band": {"asr_full": 49 / 56, "n": 56}}):
        stored = {("o", "test", "random_rows", "quick", 1, 0): {"report": altered}}
        assert not P.check_part_n_stored("o", "test", results, stored)["passed"], altered


def test_provenance_check_wants_the_stored_configuration_hash_and_model_revision():
    """every stored record compared holds the configuration hash and model revision of the C1 job."""
    meta = {"config_hash": "0ffe4209e490", "model_revision": "607a30d"}
    stored = [{"config_hash": "0ffe4209e490", "model_revision": "607a30d", "_file": "a"}] * 3
    check = P.check_provenance(meta, stored)
    assert check["passed"] and check["compared"] == 3 and check["check"] == "configuration_and_model_equal_stored"
    assert not P.check_provenance({**meta, "config_hash": "other"}, stored)["passed"]
    assert not P.check_provenance({**meta, "model_revision": "other"}, stored)["passed"]
    assert not P.check_provenance(meta, [*stored, {"config_hash": None, "model_revision": "607a30d"}])["passed"]
    assert not P.check_provenance(meta, [])["passed"]
    assert len(P.check_provenance({**meta, "config_hash": "x"}, stored * 10)["mismatches"]) == 1  # one line per kind


def test_part_u_q_full_check_uses_the_tolerance():
    """the recomputed q_full of the replacement model equals the stored q_full_replacement within 1e-4."""
    key = ("o", "singular", "centred/clean_mean")
    stored = {key: {"q_full_replacement": 4.0}}
    assert P.check_part_u_q_full({key: 4.0 + 9e-5}, stored)["passed"]
    assert not P.check_part_u_q_full({key: 4.0 + 1.1e-4}, stored)["passed"]
    assert not P.check_part_u_q_full({key: 4.0}, {})["passed"]
    assert not P.check_part_u_q_full({}, stored)["passed"]


def test_part_u_checks_use_the_tolerance_and_fail_when_a_stored_number_is_altered():
    key = ("o", "singular", "centred/clean_mean")
    rows = [{"k": 1, "necessity_drop": 0.5, "random_p95": 0.1, "old_matched_p95": 0.2},
            {"k": 4, "necessity_drop": 0.9, "random_p95": 0.3, "old_matched_p95": 0.4}]
    stored = {key: {"rows": [{"k": 1, "necessity_drop": 0.5 + 9e-5, "random_p95": 0.1, "matched_p95": 0.2},
                             {"k": 4, "necessity_drop": 0.9, "random_p95": 0.3 - 9e-5, "matched_p95": 0.4}]}}
    assert all(c["passed"] for c in P.check_part_u_stored({key: rows}, stored))
    for field, name in (("necessity_drop", "reference_drops_equal_stored"), ("random_p95", "reference_drops_equal_stored"),
                        ("matched_p95", "old_matched_p95_equals_stored")):
        bad = {key: {"rows": [{**stored[key]["rows"][0], field: stored[key]["rows"][0][field] + 1.1e-4}, stored[key]["rows"][1]]}}
        checks = {c["check"]: c["passed"] for c in P.check_part_u_stored({key: rows}, bad)}
        assert checks[name] is False and sum(not v for v in checks.values()) == 1, field
    missing = {key: {"rows": stored[key]["rows"][:1]}}
    assert not any(c["passed"] for c in P.check_part_u_stored({key: rows}, missing))


def test_new_control_check_wants_the_size_asked_for_and_no_shared_member():
    good = [{"size_asked": 8, "size_returned": 8, "overlap": 0}]
    assert P.check_new_controls(good)["passed"]
    assert not P.check_new_controls([{**good[0], "size_returned": 7}])["passed"]
    assert not P.check_new_controls([{**good[0], "overlap": 1}])["passed"]


def test_label_size_reads_the_stored_edit_label():
    assert P.label_size({"edit": "neuron-rows-20"}) == 20 and P.label_size({"edit": "rollback"}) is None


# ----- the only writer of C1 records -------------------------------------------------------------------------------------------
def test_no_c1_path_can_write_into_a_stored_record_file(tmp_path):
    records = tmp_path / "outputs" / "cfg" / "records"
    records.mkdir(parents=True)
    stored = records / "step2_a4.select.1.jsonl"
    stored.write_text(json.dumps({"method": "neuron_rows"}) + "\n")
    before = stored.read_bytes()
    for name in ("step2_a4.select.1", "step3_a3.select.1", "c1_neurons/../step2_a4.select.1", "neurons.select.1", "c1_other.x"):
        with pytest.raises(P.StoredRecordError):
            P.C1Recorder("cfg", name, root=tmp_path)
    (records / "c1_neurons.select.9.jsonl").write_text(json.dumps({"method": "x"}) + "\n")  # a file without the mark
    with pytest.raises(P.StoredRecordError):
        P.C1Recorder("cfg", "c1_neurons.select.9", root=tmp_path)
    recorder = P.C1Recorder("cfg", "c1_units.select.5", {"commit": "abc"}, root=tmp_path)
    record = recorder.write(organism="o", rows=[])
    assert record["correction"] == "c1" and record["stage"] == "c1" and record["note"] == P.NOTE and record["commit"] == "abc"
    P.C1Recorder("cfg", "c1_units.select.5", root=tmp_path).write(organism="p")  # an existing C1 file is appended to
    assert len((records / "c1_units.select.5.jsonl").read_text().splitlines()) == 2 and stored.read_bytes() == before
    assert P.load("cfg", "step2_a4.", root=tmp_path)[0]["method"] == "neuron_rows"
    assert [r["organism"] for r in P.load("cfg", "c1_units.", stage="c1", root=tmp_path)] == ["o", "p"]
    assert P.load("cfg", "c1_units.", root=tmp_path) == []  # earlier stages' readers (no stage mark) never see C1 records


def test_c1_code_writes_only_through_the_c1_recorder():
    for name in ("c1_rerun.py", "c1_plan.py", "summarise_c1.py", "c1_smoke.py"):
        text = (SCRIPTS / name).read_text()
        assert "torch.save" not in text and "ctx.recorder(" not in text and ".write_bytes(" not in text, name
        assert "Recorder(" not in text.replace("C1Recorder(", ""), name
    rerun = (SCRIPTS / "c1_rerun.py").read_text()
    assert "open(" not in rerun and "write_text(" not in rerun
    plan = (SCRIPTS / "c1_plan.py").read_text()
    assert plan.count('.open("a"') == 1 and "write_text(" not in plan
    table = (SCRIPTS / "summarise_c1.py").read_text()
    assert table.count("write_text(") == 1  # the --out file


def test_job_suffix_marks_smoke_files(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    assert P.job_suffix() == "77" and P.job_suffix(smoke=True) == "smoke.77"


# ----- the plan with stand-ins for sbatch and squeue -----------------------------------------------------------------------------
def _stand_in(folder: Path, name: str, body: str) -> None:
    path = folder / name
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@needs_records
def test_the_plan_submits_the_test_job_first_and_one_job_per_slice(tmp_path):
    """In a copy of the repository without C1 record files (those of the repository, on the cluster and on a local machine since
    30 November 2026, would stop the plan at its guard); the plan still reads the stored records of the repository."""
    repo, calls, env = _plan_repo(tmp_path)
    out = subprocess.run(["bash", str(repo / "cluster" / "submit_c1.sh")], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "C1 job estimate" in out.stdout
    submitted = [path.read_text().splitlines() for path in sorted(calls.iterdir())]
    names = [next(a for a in args if a.startswith("--job-name=")).split("=", 1)[1] for args in submitted]
    planned = [j for j in P.jobs() if j["part"] in ("N", "S")]  # the default parts (change after freeze 1)
    assert names[0] == "wdbc1-tests-all" and names[1:] == [j["name"] for j in planned]
    assert submitted[0][-1] == "scripts/c1_smoke.py" and "--export=ALL,WDB_STAGE=c1" in submitted[0]
    for args, job in zip(submitted[1:], planned):
        assert "--dependency=afterok:900001" in args and "--constraint=t4" in args and "--export=ALL,WDB_STAGE=c1" in args
        tail = args[args.index("cluster/job.sbatch") + 1:]
        assert tail == ["scripts/c1_rerun.py", {"N": "neurons", "S": "sizes"}[job["part"]], "--config",
                        f"configs/{job['config']}.yaml", "--slice", job["slice"], "--slice-hash", job["hash"]]


def test_the_plan_refuses_a_second_run_once_c1_records_exist(tmp_path):
    """with a non-smoke C1 record file present the plan submits nothing unless C1_RERUN=1 says it is a rerun."""
    repo = tmp_path / "repo"
    (repo / "cluster").mkdir(parents=True)
    (repo / "cluster" / "submit_c1.sh").write_text((REPO / "cluster" / "submit_c1.sh").read_text())
    records = repo / "outputs" / "stage1_gpt2" / "records"
    records.mkdir(parents=True)
    (records / "c1_checks.N.smoke.5.jsonl").write_text("{}\n")  # smoke files do not count
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _stand_in(bin_dir, "sbatch", "echo called >> \"$CALLS\"; echo 1\n")
    _stand_in(bin_dir, "squeue", "exit 0\n")
    _stand_in(bin_dir, "planpy", "exit 3\n")
    calls = tmp_path / "calls.txt"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "CALLS": str(calls), "PLAN_PYTHON": str(bin_dir / "planpy"),
           "SUBMIT_C1_REPO": str(repo)}
    for name in C1_VARIABLES:
        env.pop(name, None)
    script = str(repo / "cluster" / "submit_c1.sh")
    assert subprocess.run(["bash", script], env=env, capture_output=True, text=True).returncode == 3  # past the guard
    (records / "c1_units.select.7.jsonl").write_text("{}\n")  # the full part U is not a default part
    assert subprocess.run(["bash", script], env=env, capture_output=True, text=True).returncode == 3
    (records / "c1_unit_sizes.select.7.jsonl").write_text("{}\n")
    out = subprocess.run(["bash", script], env=env, capture_output=True, text=True)
    assert out.returncode == 4 and "C1 record files exist" in out.stderr and not calls.exists()
    rerun = subprocess.run(["bash", script], env={**env, "C1_RERUN": "1"}, capture_output=True, text=True)
    assert rerun.returncode == 3 and not calls.exists()


@needs_records
def test_the_plan_submits_only_the_named_parts_and_guards_them_alone(tmp_path):
    """Added later: C1_PARTS=N submits the test job and the part N jobs only; record files of the
    other part do not stop it, record files of its own part do; an unknown part submits nothing."""
    repo = tmp_path / "repo"
    for folder in ("cluster", "scripts", "configs"):
        (repo / folder).symlink_to(REPO / folder) if folder != "cluster" else (repo / "cluster").mkdir(parents=True)
    (repo / "cluster" / "submit_c1.sh").write_text((REPO / "cluster" / "submit_c1.sh").read_text())
    records = repo / "outputs" / "stage1_gpt2" / "records"
    records.mkdir(parents=True)
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    calls.mkdir()
    _stand_in(bin_dir, "sbatch", 'n=$(ls "$CALLS" | wc -l | tr -d " "); n=$((n + 1))\n'
                                 'printf "%s\\n" "$@" > "$CALLS/$(printf %03d $n)"; echo $((900000 + n))\n')
    _stand_in(bin_dir, "squeue", "exit 0\n")
    _stand_in(bin_dir, "planpy", f'if [ "$2" = check-inputs ]; then echo inputs ok; exit 0; fi\ncd "{REPO}" && exec "{sys.executable}" "$@"\n')
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "CALLS": str(calls), "PLAN_PYTHON": str(bin_dir / "planpy"),
           "SUBMIT_C1_REPO": str(repo)}
    for name in C1_VARIABLES:
        env.pop(name, None)
    script = str(repo / "cluster" / "submit_c1.sh")
    bad = subprocess.run(["bash", script], env={**env, "C1_PARTS": "N X"}, capture_output=True, text=True)
    assert bad.returncode == 2 and not list(calls.iterdir())
    (records / "c1_units.select.7.jsonl").write_text("{}\n")
    (records / "c1_checks.U.7.jsonl").write_text("{}\n")
    out = subprocess.run(["bash", script], env={**env, "C1_PARTS": "N"}, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    submitted = [path.read_text().splitlines() for path in sorted(calls.iterdir())]
    names = [next(a for a in args if a.startswith("--job-name=")).split("=", 1)[1] for args in submitted]
    assert names[0] == "wdbc1-tests-all" and names[1:] == [j["name"] for j in P.jobs() if j["part"] == "N"]
    assert len(names) > 1
    (records / "c1_checks.N.8.jsonl").write_text("{}\n")
    again = subprocess.run(["bash", script], env={**env, "C1_PARTS": "N"}, capture_output=True, text=True)
    assert again.returncode == 4 and "C1 record files exist" in again.stderr


def test_the_plan_stops_when_the_inputs_check_fails(tmp_path):
    repo, calls, env = _plan_repo(tmp_path)
    _stand_in(tmp_path / "bin", "planpy", "exit 3\n")
    for resume in ("0", "1"):
        out = subprocess.run(["bash", str(repo / "cluster" / "submit_c1.sh")], env={**env, "C1_RESUME": resume},
                             capture_output=True, text=True)
        assert out.returncode == 3 and not list(calls.iterdir()), resume


def test_smoke_steps_name_the_checks_and_write_smoke_files_only():
    import c1_smoke as SM

    assert SM.main(["--dry"]) == 0
    assert SM.STEPS[0][-3:] == ["tests/test_c1.py", "tests/test_c1_torch.py", "tests/test_invariants.py"]
    assert all("--smoke" in step for step in SM.STEPS[2:]) and SM.STEPS[1] == ["scripts/c1_rerun.py", "standins"]


# ----- the table script and the predictions -------------------------------------------------------------------------------------
def _inputs(p1_sizes=None, p2=None, p3=None, p4=None) -> T.Inputs:
    """Synthetic inputs: one part N pair at budgets 1 and 32 with seeds 0 to 2, and part U rows as given."""
    inputs = T.Inputs()
    inputs.n_items = [{"part": "N", "config": "c", "organism": "o", "role": "test", "budgets": [1, 32], "seeds": [0, 1, 2],
                       "minutes": 1.0, "source": "x"}]
    for k in (1, 32):
        for s in (0, 1, 2):
            size = (p1_sizes or {}).get((k, s), min(k, 20))
            if size is not None:
                inputs.c1_n[("c", "o", "test", "old_matched_rows", k, s)] = {"size_returned": size, "report": _report(200, size=size),
                                                                             "energy_share": 0.1}
        inputs.c1_n[("c", "o", "test", "neuron_rows", k, None)] = {"report": _report(250), "energy_share": 0.4}
        inputs.c1_n[("c", "o", "test", "next_k_rows", k, None)] = {"report": _report(240), "size_returned": k, "energy_share": 0.2,
                                                                  "energy_ratio": 0.5}
    if p2 is not None:
        inputs.c1_n[(*T.P2_TARGET[:3], "next_k_rows", T.P2_TARGET[3], None)] = {"report": {"triggered": {"asr_full": p2, "n": 300}}}
        inputs.c1_n[(*T.P2_TARGET[:3], "neuron_rows", T.P2_TARGET[3], None)] = {"report": _report(3)}
    rows, stored_rows = [], []
    for row in p3 or p4 or []:
        k, sizes, stored_verdict, new_verdict, defined = row
        rows.append({"k": k, "old_matched_sizes": sizes, "old_matched_p95": 0.1, "new_matched_defined": defined,
                     "new_matched_p95": 0.2 if defined else None, "necessary_vs_matched_new": new_verdict if defined else None,
                     "new_matched_widened": [0] * 20, "new_matched_window_max": [10] * 20,
                     "new_matched_energy_ratio": [0.9] * 20})
        stored_rows.append({"k": k, "matched_p95": 0.1, "necessary_vs_matched": stored_verdict})
    if rows:
        # one selection record per row, so the budgets may repeat
        for i, (row, before) in enumerate(zip(rows, stored_rows)):
            key = ("o", "singular", f"arm{i}")
            inputs.stored_u.setdefault("c", {})[key] = {"rows": [before], "units_in_basis": 768}
            inputs.c1_u[("c", *key)] = {"rows": [row], "units_in_basis": 768}
    return inputs


def test_p1_holds_only_when_every_old_control_holds_min_k_20():
    assert T.score_p1(_inputs())[0] == T.HOLDS
    assert T.score_p1(_inputs(p1_sizes={(32, 1): 21}))[0] == T.FAILS
    assert T.score_p1(_inputs(p1_sizes={(32, 1): 32}))[0] == T.FAILS
    assert T.score_p1(_inputs(p1_sizes={(32, 1): None}))[0] == T.OPEN  # a missing record leaves it open
    assert T.score_p1(_inputs(p1_sizes={(32, 1): None, (1, 0): 0}))[0] == T.FAILS  # a wrong one decides it anyway
    assert T.score_p1(T.Inputs())[0] == T.OPEN


def test_p2_compares_the_next_128_with_one_half_inclusively():
    assert T.score_p2(_inputs(p2=150 / 300))[0] == T.HOLDS
    assert T.score_p2(_inputs(p2=0.4999995))[0] == T.HOLDS  # a 32-bit rate on the bound
    assert T.score_p2(_inputs(p2=149 / 300))[0] == T.FAILS
    assert T.score_p2(_inputs())[0] == T.OPEN
    assert "first 128: ASR 0.010" in T.score_p2(_inputs(p2=0.6))[1]


def _p3_rows(under: int, over: int, k: int = 128) -> list:
    low = [100] * 10 + [114] * 10  # median 107 < 0.9 * 128 = 115.2
    high = [116] * 20
    return [(k, low, True, True, True)] * under + [(k, high, True, True, True)] * over


def test_p3_counts_rows_of_128_or_more_with_a_median_under_0_9_k():
    assert T.score_p3(T.u_rows(_inputs(p3=_p3_rows(2, 2))))[0] == T.HOLDS  # exactly half
    assert T.score_p3(T.u_rows(_inputs(p3=_p3_rows(1, 2))))[0] == T.FAILS
    at_bound = [(128, [115] * 10 + [115.4] * 10, True, True, True)]  # median 115.2 = 0.9 k, not fewer
    assert T.score_p3(T.u_rows(_inputs(p3=at_bound)))[0] == T.FAILS
    small = [(64, [10] * 20, True, True, True)]  # budgets under 128 are out of scope
    assert T.score_p3(T.u_rows(_inputs(p3=_p3_rows(1, 1) + small * 5)))[0] == T.HOLDS
    missing = _inputs(p3=_p3_rows(2, 1))
    missing.c1_u.pop(("c", "o", "singular", "arm0"))
    assert T.score_p3(T.u_rows(missing))[0] == T.OPEN


def test_p4_counts_changed_verdicts_under_ten_percent_and_leaves_out_undefined_rows():
    same, changed, undefined = (8, [8] * 20, True, True, True), (8, [8] * 20, True, False, True), (512, [10] * 20, True, None, False)
    assert T.score_p4(T.u_rows(_inputs(p4=[changed] + [same] * 9)))[0] == T.FAILS  # exactly 10 percent
    assert T.score_p4(T.u_rows(_inputs(p4=[changed] + [same] * 10)))[0] == T.HOLDS
    assert T.score_p4(T.u_rows(_inputs(p4=[changed] + [same] * 10 + [undefined] * 5)))[0] == T.HOLDS
    assert "5 rows without a defined new control" in T.score_p4(T.u_rows(_inputs(p4=[same] * 10 + [undefined] * 5)))[1]
    assert T.score_p4(T.u_rows(_inputs(p4=[undefined] * 3)))[0] == T.OPEN
    missing = _inputs(p4=[same] * 20)
    missing.c1_u.pop(("c", "o", "singular", "arm3"))
    assert T.score_p4(T.u_rows(missing))[0] == T.OPEN
    assert T.score_p4([])[0] == T.OPEN


def test_tables_render_on_synthetic_records_and_on_none():
    text = T.render(_inputs(p2=0.7, p3=_p3_rows(2, 1)))
    assert text.startswith("# Correction C1") and T.HEADER in text and "### C1-P2: holds" in text
    assert "### Check C1-P1 (not a prediction): confirmed" in text
    assert "## 3. Part N" in text and "| 32 | 0.833 |" in text and "## 5. Part U" in text and "100 / 107.0 / 114" in text
    assert text.index("Check C1-P1") < text.index("## 3. Part N") < text.index("## 4. Part S") < text.index("Readings the code fixes")
    empty = T.render(T.Inputs())
    assert sum(line.startswith("### ") and line.endswith(T.OPEN) for line in empty.splitlines()) == 3  # C1-P1, P2, P3
    assert "### C1-P4: not scored: the new matched percentile was not measured (change after freeze 1)" in empty
    assert not any(d in text + empty for d in DASHES)


def test_c1_p1_is_a_check_and_not_a_prediction():
    """every written old matched record already has the size of its stored label, so P1 cannot fail as a
    prediction; it is reported with the checks."""
    assert list(T.predictions(_inputs())) == ["C1-P2", "C1-P3", "C1-P4"]
    text = T.render(_inputs())
    assert "### C1-P1" not in text and text.index("Check C1-P1") < text.index("## 6. Predictions")


def _failed(inputs: T.Inputs, part: str, organism: str, role: str | None = None, config: str = "c") -> T.Inputs:
    identity = {"organism": organism, **({"role": role} if role else {})}
    inputs.checks.append({"config": config, "part": part, **identity, "check": "x", "passed": False, "organism_passed": False,
                          "compared": 1, "time": "2026-12-01T00:00:00"})
    return inputs


def test_predictions_are_scored_on_the_organisms_that_passed_with_the_failures_counted():
    """rows of an organism that failed a check are left out and counted; the rest decide the prediction."""
    inputs = _inputs(p3=_p3_rows(2, 1))
    extra = ("o2", "singular", "arm9")
    inputs.stored_u["c"][extra] = {"rows": [{"k": 128, "matched_p95": 0.1, "necessary_vs_matched": True}], "units_in_basis": 768}
    assert T.score_p3(T.u_rows(inputs), T.failed_units(inputs, "U"))[0] == T.OPEN  # o2 has no C1 row and no failed check
    _failed(inputs, "U", "o2")
    verdict, detail = T.score_p3(T.u_rows(inputs), T.failed_units(inputs, "U"))
    assert verdict == T.HOLDS and "1 rows of organisms that failed a check left out" in detail
    four = _inputs(p4=[(8, [8] * 20, True, True, True)] * 10)
    four.stored_u["c"][extra] = {"rows": [{"k": 8, "matched_p95": 0.1, "necessary_vs_matched": True}], "units_in_basis": 768}
    _failed(four, "U", "o2")
    verdict, detail = T.score_p4(T.u_rows(four), T.failed_units(four, "U"))
    assert verdict == T.HOLDS and "1 rows of organisms that failed a check left out" in detail
    p1 = _inputs(p1_sizes={(32, 1): None})
    assert T.score_p1(p1)[0] == T.OPEN
    assert T.score_p1(_failed(p1, "N", "o", "test"))[0] == T.OPEN  # every pair failed: nothing left to decide on
    other = _inputs(p1_sizes={(32, 1): None})
    other.n_items.append({**other.n_items[0], "organism": "q"})
    other.c1_n.update({("c", "q", *key[2:]): r for key, r in other.c1_n.items()})
    for s in (0, 1, 2):  # q is complete, o failed in part N: q decides
        other.c1_n[("c", "q", "test", "old_matched_rows", 32, s)] = {"size_returned": 20}
    _failed(other, "N", "o", "test")
    verdict, detail = T.score_p1(other)
    assert verdict == T.HOLDS and "1 pairs that failed a check left out" in detail
    _failed(other, "N", "o", "test").checks.append({"config": "c", "part": "N", "organism": "o", "role": "test", "check": "x",
                                                     "passed": True, "organism_passed": True, "time": "2026-12-02T00:00:00"})
    assert ("c", "o", "test") not in T.failed_units(other, "N")  # a later passing run of the pair counts


def test_part_u_table_shows_the_energy_of_the_new_controls_and_flags_failed_organisms():
    """the median energy ratio and the share of widened members beside the new p95, and a mark on
    every organism that failed a check in any job."""
    inputs = _inputs(p3=[(128, [100] * 20, True, True, True)])
    row = inputs.c1_u[("c", "o", "singular", "arm0")]["rows"][0]
    row.update({"new_matched_energy_ratio": [0.3] * 10 + [0.5] * 10, "new_matched_widened": [64] * 20})
    text = T.render(_failed(inputs, "N", "o", "test"))
    assert "new: median energy ratio" in text and "widened share" in text
    assert "| 0.400 |" in text and "| 0.500 |" in text  # median of 0.3 and 0.5; 64 of 128 members widened
    assert "o (failed check)" in text and "a check of this organism failed: part N role test" in text


@needs_records
def test_table_script_writes_its_file_from_the_local_records(tmp_path):
    out = tmp_path / "tables.md"
    assert T.main(["--out", str(out)]) == 0
    text = out.read_text()
    # the counts of the frozen list; the C1 columns depend on the C1 records present
    assert "| stage1_gpt2 | 12 | " in text and " | 81 | 679 | " in text and " of 1548 records present" in text
    assert "| 128 | 0.010" in text  # G main, first 128 neurons, stored (marked *) or recomputed
    assert not any(d in text for d in DASHES)


# ----- part S (sizes only, the note's change after freeze 1) ---------------------------------------------------------------
@needs_records
def test_part_s_measures_the_frozen_list_of_part_u_with_its_own_estimate_and_slices():
    """There is no second list: the items of part S are those of part U, in the same order; only the part, the estimate
    and therefore the slices and their hashes are their own."""
    u, s = P.items_of("U"), P.items_of("S")
    strip = lambda i: {key: value for key, value in i.items() if key not in ("part", "minutes")}  # noqa: E731
    assert [strip(i) for i in s] == [strip(i) for i in u] and all(i["part"] == "S" for i in s)
    assert [i["config"] for i in P.require_frozen("S")] == [i["config"] for i in u] and set(P.EXPECTED) == {"N", "U"}
    planned = P.jobs()
    s_jobs = [j for j in planned if j["part"] == "S"]
    assert s_jobs and all(j["name"].startswith("wdbc1-S-") and j["minutes"] <= P.JOB_CAP_MIN for j in s_jobs)
    assert not {j["hash"] for j in s_jobs} & {j["hash"] for j in planned if j["part"] != "S"}
    for j in s_jobs:
        assert P.slice_hash(P.job_items_checked("S", j["config"], j["slice"], j["hash"])) == j["hash"]
        with pytest.raises(P.ListChangedError):  # the hash of the part U slice of the same items does not pass
            P.job_items_checked("S", j["config"], j["slice"], P.slice_hash([{**i, "part": "U"} for i in j["items"]]))
    assert 2 < sum(j["minutes"] for j in s_jobs) / 60 < 8


def test_part_s_estimate_counts_21_evaluations_the_cpu_of_the_controls_and_one_load_per_organism():
    gap = 72 * 3 * 1.0 * P.U_FACTOR  # a stored record of 3 rows whose evaluations took one minute each
    u = [{"part": "U", "config": "c", "organism": "o", "basis": "b", "arm": a, "budgets": [1, 2, 384],
          "units_in_basis": 768, "minutes": gap, "source": "x"} for a in ("a1", "a2")]
    u.append({**u[0], "organism": "q", "budgets": [1, 2, 385], "minutes": None})
    s = P.part_s_items(u)
    cpu = sum(P.s_row_seconds(k, 768) for k in (1, 2, 384)) / 60
    assert s[0]["minutes"] == pytest.approx(21 + cpu + P.S_ORGANISM_MIN) and s[1]["minutes"] == pytest.approx(21 + cpu)
    assert s[2]["minutes"] is None and u[0]["minutes"] == gap  # the items of part U are not changed
    assert P.s_row_seconds(384, 768) == pytest.approx(20 * P.S_CPU_FACTOR * (P.S_CPU_NEW_S * 384 ** 2 + P.S_CPU_OLD_S * 384))
    assert P.s_row_seconds(385, 768) == pytest.approx(20 * P.S_CPU_FACTOR * P.S_CPU_OLD_S * 385)  # 2k > m: no new control
    assert P.identity(s[0])[0] == "S" and P.identity(u[0])[0] == "U" and P.identity(s[0])[1:] == P.identity(u[0])[1:]


def test_part_s_frozen_check_uses_the_list_of_part_u(tmp_path, monkeypatch):
    records = tmp_path / "outputs" / "cfg" / "records"
    selection = {"method": "selection", "role": "select", "organism": "o", "basis": "singular", "arm": "centred/clean_mean",
                 "rows": [{"k": 1}, {"k": 4}], "units_in_basis": 16}
    _write_records(records, "step3_a3.select.1", [{"method": "other", "time": "2026-11-01T00:00:00"},
                                                  {**selection, "time": "2026-11-01T00:10:00"}])
    monkeypatch.setattr(P, "CONFIGS", ("cfg",))
    u = P.items_of("U", tmp_path)
    monkeypatch.setattr(P, "EXPECTED", {"N": (0, P.fingerprint([])), "U": (len(u), P.fingerprint(u))})
    s_items = P.job_items("S", "cfg", None, tmp_path)
    assert [i["part"] for i in P.require_frozen("S", tmp_path)] == ["S"]
    assert P.job_items_checked("S", "cfg", None, P.slice_hash(s_items), tmp_path) == s_items
    monkeypatch.setattr(P, "EXPECTED", {"N": (0, P.fingerprint([])), "U": (len(u), "0" * 16)})
    with pytest.raises(P.ListChangedError, match="list of part U"):
        P.require_frozen("S", tmp_path)


def test_part_s_check_uses_the_tolerance_and_fails_when_a_stored_number_is_altered():
    key = ("o", "singular", "centred/clean_mean")
    stored = {key: {"rows": [{"k": 1, "matched_p95": 0.1}, {"k": 64, "matched_p95": 0.4}]}}
    check = {key: {"k": 64, "old_matched_p95": 0.4 + 9e-5}}
    result = P.check_part_s_stored(check, stored)
    assert result["passed"] and result["compared"] == 1 and result["check"] == "old_matched_p95_equals_stored_at_largest_budget"
    assert not P.check_part_s_stored({key: {"k": 64, "old_matched_p95": 0.4 + 1.1e-4}}, stored)["passed"]
    assert not P.check_part_s_stored(check, {key: {"rows": [{"k": 64, "matched_p95": 0.3}]}})["passed"]
    assert not P.check_part_s_stored({key: {"k": 32, "old_matched_p95": 0.4}}, stored)["passed"]  # no stored row there
    assert not P.check_part_s_stored(check, {})["passed"] and not P.check_part_s_stored({}, stored)["passed"]
    assert not P.check_part_s_stored({key: {"k": 64, "old_matched_p95": None}}, stored)["passed"]


def test_no_part_s_path_can_write_into_another_parts_file_or_a_stored_file(tmp_path):
    records = tmp_path / "outputs" / "cfg" / "records"
    records.mkdir(parents=True)
    for name in ("c1_units.select.5", "c1_neurons.select.5", "c1_checks.U.5", "c1_checks.N.5", "step3_a3.select.5",
                 "step2_a4.select.5", "c1_unit_sizes/../c1_units.select.5", "c1_checks.S"):
        with pytest.raises(P.StoredRecordError):
            P.C1Recorder("cfg", name, root=tmp_path, part="S")
    (records / "c1_unit_sizes.select.9.jsonl").write_text(json.dumps({"rows": []}) + "\n")  # a file without the mark
    with pytest.raises(P.StoredRecordError):
        P.C1Recorder("cfg", "c1_unit_sizes.select.9", root=tmp_path, part="S")
    P.C1Recorder("cfg", "c1_unit_sizes.select.5", root=tmp_path, part="S").write(organism="o")
    P.C1Recorder("cfg", "c1_checks.S.5", root=tmp_path, part="S").write(organism="o", part="S")
    assert sorted(p.name for p in records.iterdir()) == ["c1_checks.S.5.jsonl", "c1_unit_sizes.select.5.jsonl",
                                                         "c1_unit_sizes.select.9.jsonl"]
    assert [r["organism"] for r in P.load("cfg", P.S_PREFIX, stage="c1", root=tmp_path)] == ["o"]
    assert P.load("cfg", P.U_PREFIX, stage="c1", root=tmp_path) == []  # c1_units. does not match c1_unit_sizes.
    P.C1Recorder("cfg", "c1_units.select.5", root=tmp_path)  # parts N and U name no part: their writers are unchanged


def _plan_repo(tmp_path: Path) -> tuple[Path, Path, dict]:
    repo = tmp_path / "repo"
    for folder in ("scripts", "configs"):
        (repo / folder).parent.mkdir(parents=True, exist_ok=True)
        (repo / folder).symlink_to(REPO / folder)
    (repo / "cluster").mkdir(parents=True)
    (repo / "cluster" / "submit_c1.sh").write_text((REPO / "cluster" / "submit_c1.sh").read_text())
    (repo / "outputs" / "stage1_gpt2" / "records").mkdir(parents=True)
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    calls.mkdir()
    _stand_in(bin_dir, "sbatch", 'n=$(ls "$CALLS" | wc -l | tr -d " "); n=$((n + 1))\n'
                                 'printf "%s\\n" "$@" > "$CALLS/$(printf %03d $n)"; echo $((900000 + n))\n')
    _stand_in(bin_dir, "squeue", "exit 0\n")
    _stand_in(bin_dir, "planpy", f'if [ "$2" = check-inputs ]; then echo inputs ok; exit 0; fi\ncd "{REPO}" && exec "{sys.executable}" "$@"\n')
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "CALLS": str(calls), "PLAN_PYTHON": str(bin_dir / "planpy"),
           "SUBMIT_C1_REPO": str(repo)}
    for name in C1_VARIABLES:  # the test job inherits the submitter's environment (--export=ALL)
        env.pop(name, None)
    return repo, calls, env


def _submitted(calls: Path) -> list[tuple[str, list[str]]]:
    out = []
    for path in sorted(calls.iterdir()):
        args = path.read_text().splitlines()
        out.append((next(a for a in args if a.startswith("--job-name=")).split("=", 1)[1], args))
        path.unlink()
    return out


@needs_records
def test_the_plan_submits_n_and_s_by_default_s_alone_when_named_and_guards_each_part(tmp_path):
    repo, calls, env = _plan_repo(tmp_path)
    script = str(repo / "cluster" / "submit_c1.sh")
    planned = P.jobs()
    names = lambda parts: ["wdbc1-tests-all"] + [j["name"] for j in planned if j["part"] in parts]  # noqa: E731
    for parts, value in (("NS", None), ("NS", "N S"), ("S", "S"), ("SN", "S N"), ("U", "U")):
        run_env = {**env, "C1_PARTS": value} if value is not None else env
        out = subprocess.run(["bash", script], env=run_env, capture_output=True, text=True)
        assert out.returncode == 0, (value, out.stderr)
        submitted = _submitted(calls)
        assert sorted(n for n, _ in submitted[1:]) == sorted(names(parts)[1:]) and submitted[0][0] == "wdbc1-tests-all", value
    out = subprocess.run(["bash", script], env={**env, "C1_PARTS": "S"}, capture_output=True, text=True)
    s_jobs = {j["name"]: j for j in planned if j["part"] == "S"}
    for name, args in _submitted(calls)[1:]:
        job = s_jobs[name]
        assert "--dependency=afterok:900001" in args and "--export=ALL,WDB_STAGE=c1" in args
        assert args[args.index("cluster/job.sbatch") + 1:] == ["scripts/c1_rerun.py", "sizes", "--config", f"configs/{job['config']}.yaml",
                                                               "--slice", job["slice"], "--slice-hash", job["hash"]]
    records = repo / "outputs" / "stage1_gpt2" / "records"
    (records / "c1_units.select.7.jsonl").write_text("{}\n")  # the full part U: stops U only
    (records / "c1_checks.U.7.jsonl").write_text("{}\n")
    (records / "c1_unit_sizes.select.smoke.7.jsonl").write_text("{}\n")  # smoke files never count
    (records / "c1_checks.S.smoke.7.jsonl").write_text("{}\n")
    assert subprocess.run(["bash", script], env=env, capture_output=True, text=True).returncode == 0
    _submitted(calls)
    assert subprocess.run(["bash", script], env={**env, "C1_PARTS": "U"}, capture_output=True, text=True).returncode == 4
    for name in ("c1_checks.S.8.jsonl", "c1_unit_sizes.select.8.jsonl"):
        (records / name).write_text("{}\n")
        for value, code in ((None, 4), ("S", 4), ("N", 0)):
            run_env = {**env, "C1_PARTS": value} if value is not None else env
            out = subprocess.run(["bash", script], env=run_env, capture_output=True, text=True)
            assert out.returncode == code, (name, value, out.stderr)
            assert code == 0 or "C1 record files exist" in out.stderr
            _submitted(calls)
        (records / name).unlink()
    rerun = subprocess.run(["bash", script], env={**env, "C1_PARTS": "S", "C1_RERUN": "1"}, capture_output=True, text=True)
    assert rerun.returncode == 0 and len(_submitted(calls)) == 1 + len(s_jobs)
    bad = subprocess.run(["bash", script], env={**env, "C1_PARTS": "S X"}, capture_output=True, text=True)
    assert bad.returncode == 2 and "N, S and U" in bad.stderr and not list(calls.iterdir())


def _s_inputs(rows: list[tuple], failed: str | None = None) -> T.Inputs:
    """Synthetic part S records, one selection record per row: (k, the 20 old sizes)."""
    inputs = T.Inputs()
    for i, (k, sizes) in enumerate(rows):
        key = ("o", "singular", f"arm{i}")
        inputs.stored_u.setdefault("c", {})[key] = {"rows": [{"k": k, "matched_p95": 0.1, "necessary_vs_matched": True}],
                                                    "units_in_basis": 768}
        row = {"k": k, "old_matched_sizes": sizes, "old_matched_energy_ratio": [0.5] * 10 + [0.7] * 10,
               "new_matched_defined": 2 * k <= 768}
        if row["new_matched_defined"]:
            row.update({"new_matched_widened": [k // 2] * 20, "new_matched_window_max": [10] * 19 + [640],
                        "new_matched_energy_ratio": [0.25] * 20, "new_matched_sizes": [k] * 20})
        inputs.c1_s[("c", *key)] = {"rows": [row], "units_in_basis": 768}
    if failed:
        _failed(inputs, failed, "o")
    return inputs


def test_p3_is_scored_from_part_s_records_with_its_boundaries():
    low, high, edge = [100] * 10 + [114] * 10, [116] * 20, [115] * 10 + [115.4] * 10  # medians 107, 116, 115.2 = 0.9 x 128
    two_two = _s_inputs([(128, low), (128, low), (128, high), (128, high)])
    verdict, detail = T.predictions(two_two)["C1-P3"]
    assert verdict == T.HOLDS and "2 of 4 rows" in detail and "sizes from the part S records" in detail  # exactly half
    assert T.predictions(_s_inputs([(128, low), (128, high), (128, high)]))["C1-P3"][0] == T.FAILS
    assert T.predictions(_s_inputs([(128, edge)]))["C1-P3"][0] == T.FAILS  # a median of exactly 0.9 k is not fewer
    assert T.predictions(_s_inputs([(128, low), (64, [1] * 20), (64, [1] * 20)]))["C1-P3"][0] == T.HOLDS
    missing = _s_inputs([(128, low), (128, low)])
    missing.c1_s.pop(("c", "o", "singular", "arm1"))
    assert T.predictions(missing)["C1-P3"][0] == T.OPEN
    # part S records take precedence over part U records, and only a failed check of part S leaves rows out
    both = _s_inputs([(128, low)])
    both.c1_u[("c", "o", "singular", "arm0")] = {"rows": [{"k": 128, "old_matched_sizes": high}]}
    assert T.predictions(both)["C1-P3"][0] == T.HOLDS
    assert T.predictions(_s_inputs([(128, low)], failed="U"))["C1-P3"][0] == T.HOLDS
    verdict, detail = T.predictions(_s_inputs([(128, low)], failed="S"))["C1-P3"]
    assert verdict == T.OPEN and "1 rows of organisms that failed a check left out" in detail


def test_p4_is_not_scored_without_part_u_records_and_scored_as_before_with_them():
    s_only = _s_inputs([(128, [100] * 20)])
    assert T.predictions(s_only)["C1-P4"] == (T.NOT_SCORED, T.P4_NOT_SCORED)
    text = T.render(s_only)
    assert "### C1-P4: not scored: the new matched percentile was not measured (change after freeze 1)" in text
    assert "No part U record" in text
    with_u = _inputs(p4=[(8, [8] * 20, True, True, True)] * 10)
    assert T.predictions(with_u)["C1-P4"][0] == T.HOLDS


def test_part_s_table_prints_the_sizes_energy_and_widening_per_row():
    inputs = _s_inputs([(128, [100] * 10 + [114] * 10), (512, [10] * 20)], failed="S")
    text = T.render(inputs)
    part_s = text[text.index("## 4. Part S"):text.index("## 5. Part U")]
    assert "| o (failed check) | singular | arm0 | 768 | 128 | 100 / 107.0 / 114 | 0.600 | yes | 0.500 | 640 | 0.250 |" in part_s
    assert "| o (failed check) | singular | arm1 | 768 | 512 | 10 / 10.0 / 10 | 0.600 | no | not defined | not defined | not defined |" in part_s
    assert "part S c o" in text and "| with part S records |" in text
    assert "No part S record." in T.render(T.Inputs()) and not any(d in text for d in DASHES)
    # any subset of records: part S alone, part U alone, both
    both = _inputs(p3=_p3_rows(1, 1))
    both.c1_s.update(_s_inputs([(128, [100] * 20)]).c1_s)
    for subset in (both, _inputs(p3=_p3_rows(1, 1)), inputs):
        assert "## 6. Predictions" in T.render(subset)


# ----- verification of part S -----------------------------------------------------------------------
def test_part_s_checks_fail_on_a_nan_on_either_side():
    """M2: `abs(a - b) > tolerance` is False for a NaN, so a NaN passed; the part S checks now fail it."""
    nan, inf = float("nan"), float("inf")
    key = ("o", "singular", "centred/clean_mean")
    stored = {key: {"rows": [{"k": 64, "matched_p95": 0.4}], "q_full_replacement": 4.0}}
    assert P.check_part_s_stored({key: {"k": 64, "old_matched_p95": 0.4}}, stored)["passed"]
    assert not P.check_part_s_stored({key: {"k": 64, "old_matched_p95": nan}}, stored)["passed"]
    assert not P.check_part_s_stored({key: {"k": 64, "old_matched_p95": inf}}, stored)["passed"]
    assert not P.check_part_s_stored({key: {"k": 64, "old_matched_p95": 0.4}},
                                     {key: {"rows": [{"k": 64, "matched_p95": nan}]}})["passed"]
    assert P.check_part_s_q_full({key: 4.0 + 9e-5}, stored)["passed"]
    assert not P.check_part_s_q_full({key: 4.0 + 1.1e-4}, stored)["passed"]
    assert not P.check_part_s_q_full({key: nan}, stored)["passed"]
    assert not P.check_part_s_q_full({key: 4.0}, {key: {"q_full_replacement": nan}})["passed"]
    assert not P.check_part_s_q_full({key: 4.0}, {})["passed"] and not P.check_part_s_q_full({}, stored)["passed"]
    assert P.check_part_s_q_full({key: 4.0}, stored)["check"] == "q_full_equals_stored"


def test_p3_leaves_out_rows_under_128_including_64_and_127():
    """M4: rows at k = 64 and 127 are out of the scope of C1-P3, the row at 128 counts; with them counted the verdict flips."""
    high = [128] * 20
    rows = _s_inputs([(64, [1] * 20), (127, [1] * 20), (127, [1] * 20), (128, high)])
    verdict, detail = T.predictions(rows)["C1-P3"]
    assert verdict == T.FAILS and "0 of 1 rows with sizes under 0.9 k (1 rows with k >= 128" in detail
    verdict, detail = T.predictions(_s_inputs([(128, [1] * 20), (127, high), (127, high), (64, high)]))["C1-P3"]
    assert verdict == T.HOLDS and "1 of 1 rows" in detail


def test_p3_names_no_part_s_record_when_there_is_none():
    """L2: without part S and part U records the detail says that no part S record exists."""
    detail = T.predictions(T.Inputs())["C1-P3"][1]
    assert "no part S record" in detail and "part U records" not in detail
    assert "sizes from the part S records" in T.predictions(_s_inputs([(128, [100] * 20)]))["C1-P3"][1]


def _write_sizes(root: Path, job: str, sizes: list[int], check: bool | None = True, organism: str = "o",
                 meta: dict | None = None) -> None:
    """One part S attempt of job `job`: its check record (passed or not; none for check=None) and, unless it failed, its
    size record."""
    if check is not None:
        P.C1Recorder("c", f"c1_checks.S.{job}", meta or {}, root, part="S").write(
            part="S", organism=organism, check="old_matched_p95_equals_stored_at_largest_budget", passed=check, compared=1,
            mismatches=[] if check else [{"k": 128, "c1": 0.5, "stored": 0.25}], organism_passed=check)
    if check is False:
        return
    recorder = P.C1Recorder("c", f"c1_unit_sizes.select.{job}", meta or {}, root, part="S")
    recorder.write(organism=organism, basis="singular", arm="centred/clean_mean", method="c1_unit_sizes", units_in_basis=768,
                   rows=[{"k": 128, "old_matched_sizes": sizes, "new_matched_defined": True}])


def test_part_s_records_present_twice_stop_the_tables_and_other_states_are_left_out(tmp_path):
    """Replaces an earlier rule (count repeated records, take the last): with several attempts per identity a second
    size record of a selection record, from a requeue of the same job or from another job, stops the table script; result
    records without a passed check are left out and the identity is named."""
    _write_sizes(tmp_path, "7", [100] * 20)
    once = T.read_inputs(tmp_path, configs=("c",))
    assert T.predictions(once)["C1-P3"][0] == T.HOLDS and [s["state"] for s in once.states["S"]] == [P.FINISHED]
    _write_sizes(tmp_path, "7", [100] * 20, check=None)  # the same job again (a requeue), the same sizes
    with pytest.raises(T.DuplicateRecordsError, match="c o singular centred/clean_mean: 2 records"):
        T.read_inputs(tmp_path, configs=("c",))
    (tmp_path / "outputs" / "c" / "records" / "c1_unit_sizes.select.7.jsonl").unlink()
    _write_sizes(tmp_path, "7", [100] * 20, check=None)
    _write_sizes(tmp_path, "8", [128] * 20)  # another job with other sizes
    with pytest.raises(T.DuplicateRecordsError) as error:
        T.read_inputs(tmp_path, configs=("c",))
    assert "c1_unit_sizes.select.7.jsonl" in str(error.value) and "c1_unit_sizes.select.8.jsonl" in str(error.value)
    for name in ("c1_unit_sizes.select.7.jsonl", "c1_unit_sizes.select.8.jsonl", "c1_checks.S.8.jsonl"):
        (tmp_path / "outputs" / "c" / "records" / name).unlink()
    _write_sizes(tmp_path, "9", [100] * 20, check=None)  # sizes without a passed check (job 7 has a passed check only)
    orphan = T.read_inputs(tmp_path, configs=("c",))
    assert orphan.c1_s == {} and T.predictions(orphan)["C1-P3"][0] == T.OPEN
    text = T.render(orphan)
    assert "inconsistent (their result records are left out of every table): 1" in text and "part S c o:" in text
    assert not any(d in text for d in DASHES)


def test_the_tables_list_every_failed_attempt_with_its_card_and_a_later_pass(tmp_path):
    """D: one row per failed check of a failed attempt, its card (or 'not recorded'), the number of mismatches, the largest
    difference and whether a later attempt passed; the jobs that wrote result records with commit and card; an identity
    whose attempts all failed stays failed and its rows are left out of the scoring."""
    _write_sizes(tmp_path, "1226551", [100] * 20, check=False)  # 30 November: no gpu field
    _write_sizes(tmp_path, "20", [100] * 20, check=True, meta={"gpu": "NVIDIA A100-PCIE-40GB", "commit": "abc"})
    _write_sizes(tmp_path, "21", [100] * 20, check=False, organism="q", meta={"gpu": "Tesla T4"})
    inputs = T.read_inputs(tmp_path, configs=("c",))
    states = {s["unit"][1]: s for s in inputs.states["S"]}
    assert states["o"]["state"] == P.FINISHED and states["o"]["passed_job"] == "20" and states["q"]["state"] == P.TO_MEASURE
    assert T.failed_units(inputs, "S") == {("c", "q")}  # o failed once and passed later: not failed
    text = T.render(inputs)
    attempts = text[text.index("### Attempts whose check failed"):text.index("### Jobs that wrote result records")]
    assert ("| S | c | o |  | 1226551 | not recorded | old_matched_p95_equals_stored_at_largest_budget | 1 | 0.2500 | yes (job 20) |"
            in attempts)
    assert "| S | c | q |  | 21 | Tesla T4 | old_matched_p95_equals_stored_at_largest_budget | 1 | 0.2500 | no |" in attempts
    jobs = text[text.index("### Jobs that wrote result records"):text.index("### Check C1-P1")]
    assert "| c1_unit_sizes | c | 20 | abc | NVIDIA A100-PCIE-40GB | 1 |" in jobs and "1226551" not in jobs
    assert "part S c q" in text and not any(d in text for d in DASHES)
    assert "### Attempts whose check failed\n\n" in T.render(T.Inputs()) and "None." in T.render(T.Inputs())


def test_largest_difference_reads_the_numbers_of_the_mismatches_only():
    assert T.largest_difference([{"c1": 1.0, "stored": 0.5}, {"c1": 0.1, "stored": 0.2}, {"problem": "no stored row"}]) == 0.5
    assert T.largest_difference([{"counts": {"x": 1}, "stored": None}]) is None and T.largest_difference([]) is None
    assert T.largest_difference([{"c1": True, "stored": 0.0}]) is None


def test_part_s_table_says_the_check_confirms_one_budget_only():
    """M1: the check of part S confirms the old sets at the largest budget of a record only; the table says so."""
    text = T.render(_s_inputs([(128, [100] * 20)]))
    part_s = text[text.index("## 4. Part S"):text.index("## 5. Part U")]
    assert "confirms the old sets at that one budget only" in part_s and "hash of its energy ranking" in part_s


def test_the_table_script_stops_with_exit_3_on_result_records_present_twice(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(P, "REPO", tmp_path)
    for job in ("31", "32"):
        P.C1Recorder("stage1_gpt2", f"c1_neurons.test.{job}", {}, tmp_path).write(
            organism="o", role="test", method="neuron_rows", k=1, seed=None)
    assert T.main(["--out", str(tmp_path / "tables.md")]) == P.CHECK_FAILED_EXIT
    err = capsys.readouterr().err
    assert "STOP: result records present more than once" in err and "part N stage1_gpt2 o test neuron_rows 1 None" in err
    assert "c1_neurons.test.31.jsonl, c1_neurons.test.32.jsonl" in err and not (tmp_path / "tables.md").exists()


# ----- the resume mode of parts N and S ---------------------------------------------------------------------------------------
def _n_item(organism: str = "o", config: str = "cfg", budgets=(1, 2), seeds=(0, 1)) -> dict:
    return {"part": "N", "config": config, "organism": organism, "role": "select", "budgets": list(budgets), "seeds": list(seeds)}


def _s_item(organism: str = "o", arm: str = "centred/clean_mean", config: str = "cfg") -> dict:
    return {"part": "S", "config": config, "organism": organism, "basis": "singular", "arm": arm}


def _attempt(root: Path, part: str, job: str, items: list[dict], passed: bool | None, rows: list[tuple] | None = None,
             gpu: str | None = None, time: str | None = None) -> None:
    """One attempt of job `job` on the identity of `items`, as write_organism writes it: check records (none for passed=None)
    and, for rows (default: all expected rows when passed), result records; `time` sets the record time of all of them."""
    item = items[0]
    meta = {"gpu": gpu} if gpu else {}
    when = {"time": time} if time else {}  # C1Recorder.write takes the time from the fields when given
    identity = {"organism": item["organism"], **({"role": item["role"]} if part == "N" else {})}
    if passed is not None:
        checks = P.C1Recorder(item["config"], f"c1_checks.{part}.{job}", meta, root)
        for name in ("first", "second"):
            checks.write(part=part, **identity, check=name, passed=passed, compared=1, mismatches=[], organism_passed=passed, **when)
    if rows is None:
        rows = P.resume_units(part, items)[0]["expected"] if passed else []
    for row in rows:
        if part == "N":
            P.C1Recorder(item["config"], f"c1_neurons.select.{job}", meta, root).write(
                **identity, level="quick", method=row[0], k=row[1], seed=row[2], **when)
        else:
            P.C1Recorder(item["config"], f"c1_unit_sizes.select.{job}", meta, root).write(
                **identity, basis=row[0], arm=row[1], method="c1_unit_sizes", rows=[], **when)


def test_the_expected_rows_of_part_n_are_eight_per_budget_with_three_seeds():
    rows = P.n_expected_rows(_n_item(budgets=(1, 2048), seeds=(0, 1, 2)))
    assert len(rows) == len(set(rows)) == 16 and ("next_k_rows", 2048, None) in rows and ("old_matched_rows", 1, 2) in rows
    assert P.resume_units("S", [_s_item(), _s_item(arm="published/task_mean"), _s_item("q")])[0]["expected"] == [
        ("singular", "centred/clean_mean"), ("singular", "published/task_mean")]


def test_the_state_of_an_identity_follows_the_rule_of_the_resume_mode(tmp_path):
    """A: finished (one passed attempt with every row once); to measure (no record, or failed attempts only); inconsistent
    (results without a passed check, a passed check with incomplete results, results twice, rows the job does not write)."""
    item = [_n_item()]
    state = lambda: P.unit_states("N", item, tmp_path)[0]  # noqa: E731
    assert state()["state"] == P.TO_MEASURE and state()["attempts"] == []
    _attempt(tmp_path, "N", "1", item, False)
    assert state()["state"] == P.TO_MEASURE and [a["passed"] for a in state()["attempts"]] == [False]
    _attempt(tmp_path, "N", "2", item, False, gpu="Tesla T4")
    _attempt(tmp_path, "N", "3", item, True, gpu="NVIDIA A100-PCIE-40GB")
    found = state()
    assert found["state"] == P.FINISHED and found["passed_job"] == "3" and len(found["results"]) == 12
    assert [(a["job"], a["gpu"]) for a in found["attempts"]] == [("1", None), ("2", "Tesla T4"), ("3", "NVIDIA A100-PCIE-40GB")]
    _attempt(tmp_path, "N", "4", item, True)  # a second passed attempt with every row: each row twice
    assert state()["state"] == P.INCONSISTENT and "more than once" in " ".join(state()["problems"])
    cases = {
        "without a passed check": lambda root: _attempt(root, "N", "5", item, None, rows=P.n_expected_rows(item[0])),
        "wrote 11 of the 12": lambda root: _attempt(root, "N", "5", item, True, rows=P.n_expected_rows(item[0])[1:]),
        "failed attempt": lambda root: _attempt(root, "N", "5", item, False, rows=P.n_expected_rows(item[0])),
        "does not write": lambda root: _attempt(root, "N", "5", item, True, rows=[*P.n_expected_rows(item[0]), ("next_k_rows", 4, None)]),
    }
    for index, (words, write) in enumerate(cases.items()):
        root = tmp_path / f"case{index}"
        write(root)
        found = P.unit_states("N", item, root)[0]
        problems = " ".join(found["problems"])
        assert found["state"] == P.INCONSISTENT and (words in problems or "without a passed check" in problems), (words, problems)
        assert found["files"] and all(name.endswith(".5.jsonl") for name in found["files"])
    smoke = tmp_path / "smoke"
    _attempt(smoke, "N", "smoke.5", item, True)  # smoke files are never read
    assert P.unit_states("N", item, smoke)[0]["state"] == P.TO_MEASURE


def test_check_records_of_one_job_that_disagree_make_the_identity_inconsistent(tmp_path):
    """one job whose check records of one identity disagree on organism_passed is inconsistent, with or
    without result records (without them it would otherwise be measured again)."""
    item = [_n_item()]
    for root, rows in ((tmp_path / "none", []), (tmp_path / "all", P.n_expected_rows(item[0]))):
        checks = P.C1Recorder("cfg", "c1_checks.N.1", {}, root)
        for name, passed in (("first", True), ("second", False)):
            checks.write(part="N", organism="o", role="select", check=name, passed=passed, compared=1, mismatches=[],
                         organism_passed=passed)
        _attempt(root, "N", "1", item, None, rows=rows)
        found = P.unit_states("N", item, root)[0]
        assert found["state"] == P.INCONSISTENT and "the check records of job 1 disagree on organism_passed" in found["problems"]


def test_an_attempt_that_passed_counts_also_when_a_later_attempt_failed(tmp_path):
    """the tables judge parts N and S by the rule of the resume mode whatever the order of the attempts. A
    passed attempt with all its rows, followed in record time by a failed attempt (two jobs of one slice at once), is
    finished and not failed; the failed attempt is listed with no later pass."""
    name = "bd-r4-s0-lr0.001-v4@400"  # the table writes the full name, as the logs do
    for part, items in (("N", [_n_item(name, config="c")]), ("S", [_s_item(name, config="c")])):
        _attempt(tmp_path, part, "1", items, True, time="2026-11-30T10:00:00")
        _attempt(tmp_path, part, "2", items, False, time="2026-11-30T11:00:00")
    inputs = T.read_inputs(tmp_path, configs=("c",))
    for part in ("N", "S"):
        assert [(s["state"], s["passed_job"]) for s in inputs.states[part]] == [(P.FINISHED, "1")], part
        assert T.failed_units(inputs, part) == set(), part
    text = T.render(inputs)
    assert "Units of stopping that failed (parts N and S: no attempt passed; part U: the last check failed): none." in text
    attempts = text[text.index("### Attempts whose check failed"):text.index("### Jobs that wrote result records")]
    assert f"| N | c | {name} | select | 2 | not recorded | first | 0 | n/a | no |" in attempts
    assert f"| S | c | {name} |  | 2 | not recorded | first | 0 | n/a | no |" in attempts


def test_the_table_script_names_a_result_outside_the_frozen_list_inconsistent(tmp_path, monkeypatch):
    """in the run of the table script (strict) an identity that only the C1 records name is inconsistent
    and its result records are left out, so that a partial set of it cannot count; the stand-ins keep judging such an
    identity by the grid of its own results."""
    _write_sizes(tmp_path, "7", [100] * 20)
    assert [s["state"] for s in T.read_inputs(tmp_path, configs=("c",)).states["S"]] == [P.FINISHED]
    strict = T.read_inputs(tmp_path, configs=("c",), strict=True)
    [state] = strict.states["S"]
    assert state["state"] == P.INCONSISTENT and "not in the frozen list" in " ".join(state["problems"]) and strict.c1_s == {}
    monkeypatch.setattr(P, "REPO", tmp_path)  # main reads the configurations of the plan: one of them, nothing frozen
    _attempt(tmp_path, "S", "8", [_s_item(config="stage1_gpt2")], True)
    assert T.main(["--out", str(tmp_path / "tables.md")]) == 0
    assert "part S stage1_gpt2 o: " in (tmp_path / "tables.md").read_text()


def test_a_part_s_identity_is_the_organism_with_one_size_record_per_selection_record(tmp_path):
    items = [_s_item(), _s_item(arm="published/task_mean")]
    _attempt(tmp_path, "S", "1", items, False)
    assert P.unit_states("S", items, tmp_path)[0]["state"] == P.TO_MEASURE
    _attempt(tmp_path, "S", "2", items, True, rows=[("singular", "centred/clean_mean")])
    found = P.unit_states("S", items, tmp_path)[0]
    assert found["state"] == P.INCONSISTENT and "wrote 1 of the 2 result rows" in found["problems"][0]
    _attempt(tmp_path / "b", "S", "2", items, True)
    assert P.unit_states("S", items, tmp_path / "b")[0]["state"] == P.FINISHED
    other = [_s_item("q")]  # another organism of the same configuration is its own identity
    assert P.unit_states("S", other, tmp_path / "b")[0]["state"] == P.TO_MEASURE
    with pytest.raises(ValueError):
        P.unit_states("U", items, tmp_path)


def test_resume_plan_skips_finished_identities_measures_failed_ones_and_stops_otherwise(tmp_path):
    fin, fail, new = [_n_item("fin")], [_n_item("fail")], [_n_item("new")]
    _attempt(tmp_path, "N", "1", fin, True)
    _attempt(tmp_path, "N", "2", fail, False)
    todo, finished = P.resume_plan("N", fin + fail + new, resume=True, root=tmp_path)
    assert [i["organism"] for i in todo] == ["fail", "new"] and [s["unit"][1] for s in finished] == ["fin"]
    assert P.resume_plan("N", fail + new, resume=False, root=tmp_path) == (fail + new, [])  # no result record: measured as now
    with pytest.raises(P.ResumeStateError, match="part N cfg fin select: finished already by job 1") as error:
        P.resume_plan("N", fin + fail, resume=False, root=tmp_path)  # without --resume a second set would be written
    assert "c1_neurons.select.1.jsonl" in str(error.value) and "needs --resume" in str(error.value)
    _attempt(tmp_path, "N", "3", fail, None, rows=[("neuron_rows", 1, None)])
    for resume in (True, False):
        with pytest.raises(P.ResumeStateError, match="part N cfg fail select: result records without a passed check, of jobs 3"):
            P.resume_plan("N", fin + fail, resume=resume, root=tmp_path)
    assert P.resume_plan("N", fin, resume=True, root=tmp_path) == ([], [P.unit_states("N", fin, tmp_path)[0]])


def _resume_world(tmp_path: Path, monkeypatch) -> None:
    """Stored records of two configurations, each one part N job and one part S job, as the plan derives them."""
    monkeypatch.setattr(P, "REPO", tmp_path)
    monkeypatch.setattr(P, "CONFIGS", ("cfg", "cfg2"))
    for config in P.CONFIGS:
        records = tmp_path / "outputs" / config / "records"
        _write_records(records, "step2_a4.select.1", _matched_records("o", "2026-11-01T00:00:00") +
                       _matched_records("p", "2026-11-01T00:00:00"))
        selection = {"method": "selection", "role": "select", "basis": "singular", "arm": "centred/clean_mean",
                     "rows": [{"k": 1}], "units_in_basis": 16}
        _write_records(records, "step3_a3.select.1", [{"method": "other", "time": "2026-11-01T00:00:00"},
                                                      {**selection, "organism": "o", "time": "2026-11-01T00:10:00"},
                                                      {**selection, "organism": "p", "time": "2026-11-01T00:20:00"}])


def test_jobs_remaining_prints_the_jobs_with_work_left_with_their_original_slice_and_hash(tmp_path, monkeypatch, capsys):
    """B: the same lines as `jobs`, only those of parts N and S whose slice holds an identity not finished; the slices and
    hashes are those of the plan, so a resumed job still passes job_items_checked."""
    _resume_world(tmp_path, monkeypatch)
    planned = {j["name"]: j for j in P.jobs()}
    assert sorted(planned) == ["wdbc1-N-cfg-1of1", "wdbc1-N-cfg2-1of1", "wdbc1-S-cfg-1of1", "wdbc1-S-cfg2-1of1",
                               "wdbc1-U-cfg-1of1", "wdbc1-U-cfg2-1of1"]
    assert P.main(["jobs"]) == 0
    all_lines = capsys.readouterr().out.splitlines()
    assert P.main(["jobs", "--remaining"]) == 0
    assert capsys.readouterr().out.splitlines() == [line for line in all_lines if "-U-" not in line]  # nothing finished yet
    for job in ("wdbc1-N-cfg-1of1", "wdbc1-S-cfg-1of1"):
        _attempt(tmp_path, planned[job]["part"], "9", planned[job]["items"][:1], True)
    assert P.main(["jobs", "--remaining"]) == 0  # each cfg job still holds an identity not finished (p)
    assert len(capsys.readouterr().out.splitlines()) == 4
    _attempt(tmp_path, "N", "9", planned["wdbc1-N-cfg-1of1"]["items"][1:], True)
    _attempt(tmp_path, "S", "9", planned["wdbc1-S-cfg-1of1"]["items"][1:], False)
    assert P.main(["jobs", "--remaining"]) == 0
    remaining = capsys.readouterr().out.splitlines()
    assert remaining == [line for line in all_lines if line.split()[0] in ("wdbc1-N-cfg2-1of1", "wdbc1-S-cfg-1of1",
                                                                            "wdbc1-S-cfg2-1of1")]
    for line in remaining:
        name, part, config, slice_text, _minutes, digest = line.split()
        assert digest == planned[name]["hash"] and slice_text == planned[name]["slice"]
        monkeypatch.setattr(P, "EXPECTED", {"N": (len(P.items_of("N")), P.fingerprint(P.items_of("N"))),
                                            "U": (len(P.items_of("U")), P.fingerprint(P.items_of("U")))})
        assert P.slice_hash(P.job_items_checked(part, config, slice_text, digest)) == digest
    assert P.main(["status"]) == 0
    status = capsys.readouterr().out
    assert "wdbc1-N-cfg-1of1: done" in status and "to measure: p (job 9 failed on card not recorded)" in status
    assert "3 of 4 jobs of parts N and S have work left; 5 identities not finished" in status
    _attempt(tmp_path, "N", "10", planned["wdbc1-N-cfg2-1of1"]["items"][:1], None, rows=[("neuron_rows", 1, None)])
    assert P.main(["jobs", "--remaining"]) == P.CHECK_FAILED_EXIT  # an inconsistent identity: no line, the plan stops
    out = capsys.readouterr()
    assert out.out == "" and "inconsistent C1 records: part N cfg2 o select: result records without a passed check" in out.err
    assert P.main(["status"]) == P.CHECK_FAILED_EXIT


def _resume_plan_repo(tmp_path: Path, remaining_exit: int = 0) -> tuple[Path, Path, dict, list[str]]:
    """_plan_repo with a stand-in interpreter that prints fixed job lines for `jobs` and `jobs --remaining` (the lines do
    not depend on the records of this repository, which change as the jobs run)."""
    repo, calls, env = _plan_repo(tmp_path)
    lines = ["wdbc1-N-cfgA-1of2 N cfgA 1/2 119 aaaa000000000001", "wdbc1-N-cfgA-2of2 N cfgA 2/2 71 aaaa000000000002",
             "wdbc1-N-cfgB-1of1 N cfgB 1/1 30 bbbb000000000001", "wdbc1-S-cfgA-1of1 S cfgA 1/1 55 aaaa000000000003",
             "wdbc1-S-cfgB-1of1 S cfgB 1/1 20 bbbb000000000002", "wdbc1-U-cfgA-1of1 U cfgA 1/1 90 aaaa000000000004"]
    remaining = [lines[1], lines[2], lines[3]]
    _stand_in(tmp_path / "bin", "planpy",
              'case "$2 ${3:-}" in\n'
              '  "check-inputs "*) echo inputs ok ;;\n'
              '  "estimate "*) echo "C1 job estimate" ;;\n'
              f'  "jobs --remaining") printf "%s\\n" {" ".join(repr(x) for x in remaining)}; exit {remaining_exit} ;;\n'
              f'  "jobs "*) printf "%s\\n" {" ".join(repr(x) for x in lines)} ;;\n'
              '  *) exit 9 ;;\n'
              'esac\n')
    (repo / "outputs" / "stage1_gpt2" / "records" / "c1_neurons.select.1.jsonl").write_text("{}\n")  # records exist
    (repo / "outputs" / "stage1_gpt2" / "records" / "c1_unit_sizes.select.2.jsonl").write_text("{}\n")
    return repo, calls, env, remaining


def test_the_plan_in_resume_mode_submits_the_remaining_jobs_with_resume_after_the_test_job(tmp_path):
    """C: C1_RESUME=1 skips the guard on record files, takes its job lines from jobs --remaining and gives each measuring
    job --resume; the test job still comes first on a T4 and the measuring jobs wait for it."""
    repo, calls, env, remaining = _resume_plan_repo(tmp_path)
    script = str(repo / "cluster" / "submit_c1.sh")
    assert subprocess.run(["bash", script], env=env, capture_output=True, text=True).returncode == 4  # the guard, as before
    out = subprocess.run(["bash", script], env={**env, "C1_RESUME": "1"}, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    # no whole-plan estimate in resume mode, one line with the number of jobs instead
    assert "C1 job estimate" not in out.stdout and "resume mode: 3 measuring jobs selected" in out.stdout
    submitted = _submitted(calls)
    assert [name for name, _ in submitted] == ["wdbc1-tests-all"] + [line.split()[0] for line in remaining]
    test_args = submitted[0][1]
    assert "--constraint=t4" in test_args and "--gpus=nv:1" in test_args and test_args[-1] == "scripts/c1_smoke.py"
    for (name, args), line in zip(submitted[1:], remaining):
        _name, part, config, slice_text, _minutes, digest = line.split()
        assert "--dependency=afterok:900001" in args and "--constraint=t4" in args and "--gpus=nv:1" in args
        assert args[args.index("cluster/job.sbatch") + 1:] == ["scripts/c1_rerun.py", {"N": "neurons", "S": "sizes"}[part],
                                                               "--config", f"configs/{config}.yaml", "--slice", slice_text,
                                                               "--slice-hash", digest, "--resume"]
    plain = subprocess.run(["bash", script], env={**env, "C1_RERUN": "1"}, capture_output=True, text=True)
    assert plain.returncode == 0 and not any("--resume" in args for _, args in _submitted(calls))  # without resume: as before


def test_the_plan_sets_the_card_and_the_configurations_of_the_measuring_jobs(tmp_path):
    repo, calls, env, remaining = _resume_plan_repo(tmp_path)
    script = str(repo / "cluster" / "submit_c1.sh")
    run = lambda **extra: subprocess.run(["bash", script], env={**env, "C1_RESUME": "1", **extra}, capture_output=True, text=True)  # noqa: E731
    out = run(C1_GPU="--gpus=a100-40:1")
    assert out.returncode == 0, out.stderr
    submitted = _submitted(calls)
    assert "--constraint=t4" in submitted[0][1] and "--gpus=nv:1" in submitted[0][1]  # the test job stays on a T4
    for _name, args in submitted[1:]:
        assert "--gpus=a100-40:1" in args and "--constraint=t4" not in args and "--gpus=nv:1" not in args
        assert "--partition=gpu" in args and "--time=02:59:00" in args
    out = run(C1_CONFIGS="cfgA")
    assert out.returncode == 0 and [n for n, _ in _submitted(calls)] == ["wdbc1-tests-all", "wdbc1-N-cfgA-2of2", "wdbc1-S-cfgA-1of1"]
    out = run(C1_CONFIGS="cfgB", C1_PARTS="S")  # cfgB has no part S job left: nothing at all is submitted
    assert out.returncode == 0 and "nothing submitted" in out.stderr and not list(calls.iterdir())
    for extra, words in (({"C1_CONFIGS": "cfgA nope"}, "unknown configuration: nope"), ({"C1_GPU": "a100"}, "not an option"),
                         ({"C1_PARTS": "N U"}, "parts N and S only"), ({"C1_RESUME": "yes"}, "C1_RESUME is 1")):
        out = run(**extra)
        assert out.returncode == 2 and words in out.stderr and not list(calls.iterdir()), extra
    plain = subprocess.run(["bash", script], env={**env, "C1_RERUN": "1", "C1_CONFIGS": "cfgB", "C1_PARTS": "N S U"},
                           capture_output=True, text=True)
    assert plain.returncode == 0 and [n for n, _ in _submitted(calls)] == ["wdbc1-tests-all", "wdbc1-N-cfgB-1of1",
                                                                           "wdbc1-S-cfgB-1of1"]


def test_the_plan_in_resume_mode_stops_when_the_remaining_list_finds_inconsistent_records(tmp_path):
    repo, calls, env, _remaining = _resume_plan_repo(tmp_path, remaining_exit=P.CHECK_FAILED_EXIT)
    out = subprocess.run(["bash", str(repo / "cluster" / "submit_c1.sh")], env={**env, "C1_RESUME": "1"}, capture_output=True,
                         text=True)
    assert out.returncode == 3 and "inconsistent C1 records" in out.stderr and not list(calls.iterdir())


def test_submit_wait_runs_the_resume_plan_unchanged(tmp_path):
    """C: cluster/submit_wait.sh runs the plan with the submitter's environment against a stand-in sbatch and submits the
    recorded lines; the resume variables reach the plan that way, so the resumed jobs keep --resume and their card."""
    import shutil

    bash = shutil.which("bash")
    version = subprocess.run([bash, "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True).stdout.strip()
    if not version.isdigit() or int(version) < 4:
        pytest.skip("cluster/submit_wait.sh needs bash 4 or later (mapfile)")
    repo, calls, env, remaining = _resume_plan_repo(tmp_path)
    (repo / "cluster" / "submit_wait.sh").write_text((REPO / "cluster" / "submit_wait.sh").read_text())
    _stand_in(tmp_path / "bin", "sacct", 'for a in "$@"; do [ "$a" = "-j" ] && { echo "COMPLETED|0:0"; exit 0; }; done\nexit 0\n')
    run_env = {**env, "C1_RESUME": "1", "C1_GPU": "--gpus=h100-47:1", "C1_CONFIGS": "cfgA", "PLAN": "cluster/submit_c1.sh",
               "PREFIX": "wdbc1", "SUBMIT_POLL": "0", "SUBMIT_REPO": str(repo), "USER": "tester"}
    done = subprocess.run([bash, "cluster/submit_wait.sh"], cwd=repo, env=run_env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    submitted = _submitted(calls)
    assert [name for name, _ in submitted] == ["wdbc1-tests-all", "wdbc1-N-cfgA-2of2", "wdbc1-S-cfgA-1of1"]
    assert "DONE: all 3 jobs submitted" in done.stdout
    for _name, args in submitted[1:]:
        assert args[-1] == "--resume" and "--gpus=h100-47:1" in args and not any(a.startswith("--dependency") for a in args)
