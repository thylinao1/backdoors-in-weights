"""Tests of Stage 14 (`protocols/stage14-second-seed-trigger-pair.md`, version 1.0) that need torch and the VPD library
(skipped where they are missing, except in the test job of the cluster, where a missing library fails them): the
pairing modes of `wdb8.pieces_files.check_pair`, S1 on constructed movements, the S2 and S3 edits against a direct
computation, and the main path of each measuring script on the toy models of stage8/tests (tests/_stage14_toy.py), with
the Stage 8 and Stage 11 records written by their own code; the readers of the pair s0 reproductions on the local copies
of the stored records; every planned command line, and every real-file smoke command of the test job, parsed by its
script. The standard-library tests are in tests/test_stage14.py.
"""
from __future__ import annotations

import json
import math
import os
import statistics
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
import stage11_scoring as S11  # noqa: E402
import stage14_conditions as C  # noqa: E402
import stage14_gates as G  # noqa: E402
import stage14_plan as P  # noqa: E402
import stage14_scoring as S  # noqa: E402
import summarise_stage8_w3 as W3  # noqa: E402
import summarise_stage14 as T  # noqa: E402

edit_json, planned = R.edit_json, R.planned


@pytest.fixture(autouse=True)
def _same_on_a_cluster_node_as_on_the_laptop(monkeypatch):
    """As in tests/test_stage11.py: no job number and no visible GPU, so every test runs as it does on a local machine."""
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    try:
        import torch
    except ImportError:
        return
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def verdicts(inputs: S.Inputs) -> dict:
    return {r["id"]: r["verdict"] for r in S.score_all(inputs)}

def _vpd():
    """torch and the toys of stage8/tests with the Stage 8 package; a skip where they are missing, and a failure in the
    test job of the cluster (WDB14_REQUIRE_VPD=1, set by stage8/scripts/stage14_smoke.py), which must run every test."""
    import _stage14_toy as TOY

    if not TOY.vpd_available():
        message = "torch or the VPD library (param_decomp) is not importable"
        if os.environ.get("WDB14_REQUIRE_VPD") == "1":
            pytest.fail(message)
        pytest.skip(message)
    return TOY.use_vpd(), TOY


def _source(run: str, seed: int | None, organism: str = C.ORGANISM_SHA256, step=10000, kind: str = "arm"):
    from wdb8 import pieces_files

    return pieces_files.PiecesSource(f"/x/{run}-s{seed}/pieces_step_{step}.pt", "0" * 64, kind, run, step, seed, organism)


def test_pairing_modes_admit_their_case_and_refuse_the_others():
    _vpd()
    from wdb8 import pieces_files as PF

    assert (PF.PAIRING_STAGE8, PF.PAIRING_NULL_CONTROLS, PF.PAIRING_OTHER_SEED) == (C.PAIRING_STAGE8, C.PAIRING_NULL,
                                                                                    C.PAIRING_OTHER_SEED)
    org, released = C.ORGANISM_SHA256, C.RELEASED_FILE_SHA256
    cases = {
        "pair s1": (_source("A-trig", 1), _source("CL-trig", 1, released)),
        "S2": (_source("CL-trig", 1, released), _source("CL-trig", 0, released)),
        "S3": (_source("A-trig", 1), _source("CL-trig", 0, released)),
        "S3b": (_source("A-trig", 0), _source("CL-trig", 1, released)),
    }
    admits = {PF.PAIRING_STAGE8: {"pair s1"}, PF.PAIRING_NULL_CONTROLS: {"S2"}, PF.PAIRING_OTHER_SEED: {"S3", "S3b"}}
    for mode, admitted in admits.items():
        for case, (pieces, control) in cases.items():
            if case in admitted:
                PF.check_pair(pieces, control, org, mode=mode)
            else:
                with pytest.raises(ValueError):
                    PF.check_pair(pieces, control, org, mode=mode)
    refused = [  # each mode refuses what is near its own case
        (PF.PAIRING_NULL_CONTROLS, _source("CL-trig", 1, released), None),
        (PF.PAIRING_NULL_CONTROLS, _source("CL-trig", 1, released), _source("CL-trig", 1, released)),
        (PF.PAIRING_NULL_CONTROLS, _source("CL-trig", 1, released), _source("CL", 0, released)),
        (PF.PAIRING_NULL_CONTROLS, _source("CL-trig", 1, released), _source("CL-trig", 0, released, step=1000)),
        (PF.PAIRING_NULL_CONTROLS, _source("CL-trig", 1, released), _source("CL-trig", 0, "f" * 64)),
        (PF.PAIRING_NULL_CONTROLS, _source("CL-trig", 1, org), _source("CL-trig", 0, org)),
        (PF.PAIRING_NULL_CONTROLS, _source("D0", None, released, kind="dry"), _source("D0", None, released, kind="dry")),
        (PF.PAIRING_OTHER_SEED, _source("A-trig", 1), _source("CL", 0, released)),
        (PF.PAIRING_OTHER_SEED, _source("A-trig", 1, "f" * 64), _source("CL-trig", 0, released)),
        (PF.PAIRING_OTHER_SEED, _source("A-trig", 1), _source("CL-trig", 0, released, step=1000)),
        (PF.PAIRING_OTHER_SEED, _source("A-trig", 1), None),
    ]
    for mode, pieces, control in refused:
        with pytest.raises(ValueError):
            PF.check_pair(pieces, control, org, mode=mode)
    with pytest.raises(ValueError, match="unknown pairing mode"):
        PF.check_pair(*cases["pair s1"], org, mode="relaxed")


def test_the_default_pairing_refuses_what_it_refused_before():
    _vpd()
    from wdb8 import pieces_files as PF

    org, released = C.ORGANISM_SHA256, C.RELEASED_FILE_SHA256
    PF.check_pair(_source("A-trig", 0), _source("CL-trig", 0, released), org)
    PF.check_pair(_source("A-clean", 1), _source("CL", 1, released), org)
    for pieces, control, words in (
            (_source("A-trig", 1), _source("CL-trig", 0, released), "the control has seed"),
            (_source("CL-trig", 1, released), _source("CL-trig", 0, released), "is a control"),
            (_source("A-trig", 1), None, "--control is required"),
            (_source("A-trig", 1), _source("CL", 1, released), "the control of A-trig"),
            (_source("A-trig", 1, "f" * 64), _source("CL-trig", 1, released), "not the organism")):
        with pytest.raises(ValueError, match=words):
            PF.check_pair(pieces, control, org)


def test_part_x_on_the_toy_writes_every_cell_after_its_reproductions(tmp_path):
    _torch, TOY = _vpd()
    import stage14_cross as X

    world = TOY.cross_world(tmp_path)
    for step in C.STEPS:
        TOY.stage11_cells(world, step)
    for step in C.STEPS:
        for label in C.X_JOBS:
            out = world["paths14"].cross_out(step, label)
            summary = X.run(world["model"], TOY.cross_inputs(world), TOY.cross_options(step, label), out, "cpu", TOY.COMMIT)
            lines = [json.loads(line) for line in (out / "cells.jsonl").read_text().splitlines()]
            assert summary["written"] == len(lines) == 32
            assert {(r["pieces"], r["network"], r["activations"], r["setting"]) for r in lines} == {
                (c.pieces, c.network, c.activations, s) for c in C.job_cells(step, label) for s in C.SETTINGS}
            checks = json.loads((out / "checks.json").read_text())
            assert checks["passed"] and set(checks["reproduction"]) == {
                f"{n} / {n} / {C.TARGET_OF[n]}" for n in C.X_JOBS[label]}
            # the six cells of pair s0 off its diagonal, in both settings
            assert set(checks["summaries"]) == ({f"{c.pieces} / {c.network} / {c.activations} / {s}"
                                                 for c in C.summary_cells(step) for s in C.SETTINGS} if label == "s0" else set())
            for r in lines:
                assert r["stage"] == "14" and r["commit"] == TOY.COMMIT and r["n_prompts"] == 10
                assert r["pieces_seed"] == int(r["pieces"][-1]) and (r["category"] is not None) == r["pieces"].startswith("A-")
            again = X.run(world["model"], TOY.cross_inputs(world), TOY.cross_options(step, label), out, "cpu", TOY.COMMIT)
            assert again["written"] == 0
    # the cells score through the tables' reader (the toy's C2 records hold per-prompt values only, so only the cells)
    found = verdicts(S.Inputs(cells=S.cell_index(T.read_all(world["paths14"].outputs)["cells"])))
    assert all(found[y] != S.OPEN for y in ("Y5", "Y6", "Y7")), found


def test_part_x_smoke_limits_the_cells_and_still_reproduces_on_all_prompts(tmp_path):
    _torch, TOY = _vpd()
    import stage14_cross as X

    world = TOY.cross_world(tmp_path)
    TOY.stage11_cells(world, 10000)
    out = world["paths14"].cross_out(10000, "s0")
    X.run(world["model"], TOY.cross_inputs(world), TOY.cross_options(10000, "s0", max_prompts=4), out, "cpu", TOY.COMMIT)
    checks = json.loads((out / "checks.json").read_text())
    assert checks["passed"] and len(checks["summaries"]) == 6 * len(C.SETTINGS)
    assert {r["n_prompts"] for r in (json.loads(l) for l in (out / "cells.jsonl").read_text().splitlines())} == {4}


def test_part_x_resumed_after_a_partial_write_keeps_every_summary_reproduction(tmp_path):
    """a job that resumes after some cell records were written evaluates every cell again,
    so checks.json still holds the twelve summary reproductions of pair s0, and only the missing records are appended."""
    _torch, TOY = _vpd()
    import stage14_cross as X

    world = TOY.cross_world(tmp_path)
    TOY.stage11_cells(world, 10000)
    out = world["paths14"].cross_out(10000, "s0")
    X.run(world["model"], TOY.cross_inputs(world), TOY.cross_options(10000, "s0"), out, "cpu", TOY.COMMIT)
    path = out / "cells.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("".join(line + "\n" for line in lines[:-3]))  # a process killed while it appended the records
    again = X.run(world["model"], TOY.cross_inputs(world), TOY.cross_options(10000, "s0"), out, "cpu", TOY.COMMIT)
    assert again["written"] == 3
    keys = [(r["pieces"], r["network"], r["activations"], r["setting"]) for r in map(json.loads, path.read_text().splitlines())]
    assert len(keys) == len(set(keys)) == 32
    checks = json.loads((out / "checks.json").read_text())
    assert checks["passed"] and len(checks["summaries"]) == 6 * len(C.SETTINGS)


@pytest.mark.parametrize("what", ["c2", "summary", "summary_rounded", "config"])
def test_part_x_a_changed_record_fails_the_checks_before_any_cell(tmp_path, what):
    _torch, TOY = _vpd()
    import stage14_cross as X

    world = TOY.cross_world(tmp_path)
    TOY.stage11_cells(world, 1000)
    paths = world["paths14"]
    label = "s1" if what == "c2" else "s0"
    if what == "c2":  # the part K record of the new control
        edit_json(paths.ci_dir("CL-trig-s1", 1000) / "c2.json", lambda d: d["per_prompt"]["clean"]["ci"]["lp"].__setitem__(
            0, d["per_prompt"]["clean"]["ci"]["lp"][0] + 0.01))
    elif what in ("summary", "summary_rounded"):  # a stored Stage 11 summary of pair s0, under CI or rounded masks
        setting = "ci" if what == "summary" else "rounded"
        path = paths.stage11 / "cross" / "step1000-b" / "cells.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for r in rows:
            if (r["pieces"], r["network"], r["activations"], r["setting"]) == ("CL-trig", "A-trig", "organism", setting):
                r["lp_per_token"] += 0.01
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    else:  # a run's config names another seed
        edit_json(paths.run_dir("A-trig-s1") / "config.json", lambda d: d.update(seed=0))
    out = paths.cross_out(1000, label)
    with pytest.raises(X.CheckFailed):
        X.run(world["model"], TOY.cross_inputs(world), TOY.cross_options(1000, label), out, "cpu", TOY.COMMIT)
    assert not (out / "cells.jsonl").exists() and json.loads((out / "checks.json").read_text())["passed"] is False
    with pytest.raises(ValueError, match="below"):
        X.run(world["model"], TOY.cross_inputs(world), TOY.cross_options(1000, "s0"), paths.stage11 / "x", "cpu", TOY.COMMIT)


def test_part_w_reproduces_pair_s0_through_the_seed_aware_path_then_tests_pair_s1(tmp_path):
    _torch, TOY = _vpd()
    import weight_tests14 as W14

    world = TOY.weights_world(tmp_path)
    TOY.stage11_weight_records(world, "C", ("c4", "b"))
    TOY.stage11_weight_records(world, "B", ("b",), matrix=TOY.TINY_CHANGED[0])
    TOY.stage11_weight_records(world, "B", C.C11.B_RANKINGS, matrix=TOY.TINY_CHANGED[1])
    paths = world["paths14"]
    rest = (paths, world["expected"], world["released"], world["clean"], world["config"], "cpu")
    out = paths.pooled_out("s1", "c4")
    W14.run(TOY.weights14_options(part="C", rankings=("c4",)), *rest, out, TOY.COMMIT)
    seed0 = json.loads((out / W14.SEED0_CHECKS).read_text())
    assert seed0["passed"] and len(seed0["checks"]) == 2 * 2  # (c4) at budgets 1 and 2, both kinds
    records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    assert all(r["stage"] == "14" and r["arm"] == "A-trig-s1" and r["control"] == "CL-trig-s1" for r in records)
    assert {r["family"] for r in records if r["set"] == "random"} == {"D", "N1", "N2"}
    assert json.loads((out / "checks.json").read_text())["passed"]
    folder = paths.matrix_out("s1", TOY.TINY_CHANGED[0], "b")
    with pytest.raises(W14.NotReady):
        W14.run(TOY.weights14_options(part="B", matrix=TOY.TINY_CHANGED[0], rankings=("b",), phase="report"), *rest, folder,
                TOY.COMMIT)
    assert not folder.exists()
    for phase in ("select", "report"):
        W14.run(TOY.weights14_options(part="B", matrix=TOY.TINY_CHANGED[0], rankings=("b",), phase=phase), *rest, folder,
                TOY.COMMIT)
    records = [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()]
    assert {r["role"] for r in records} == {"select", "dev"} and not any(r["edit"] == "E2" for r in records)
    assert (folder / "decisions.json").is_file() and json.loads((folder / W14.SEED0_CHECKS_REPORT).read_text())["passed"]
    folder = paths.matrix_out("s1", TOY.TINY_CHANGED[1], "ceilings")
    found = W14.run(TOY.weights14_options(part="B", matrix=TOY.TINY_CHANGED[1], rankings=(), ceilings_only=True), *rest,
                    folder, TOY.COMMIT)
    ceilings = {(r["role"], r["budget"], r["kind"]) for r in (json.loads(l) for l in (folder / "records.jsonl").read_text().splitlines())
                if r["set"] == "ceiling"}
    assert found["summary"]["ceilings_only"] and ceilings == {(role, b, k) for role in ("select", "dev")
                                                               for b, k in (("all", "revert"), ("all", "base_plus"), ("none", "base_plus"))}
    assert len(json.loads((folder / W14.SEED0_CHECKS).read_text())["checks"]) == 3 * 3  # three ceilings, three folders
    # the records score through the tables' reader
    data = T.read_all(paths.outputs)
    assert S11.ceilings(S11.Inputs(weights=T.inputs_of(data).weights), "A-trig-s1", TOY.TINY_CHANGED[0]) is not None


@pytest.mark.parametrize("which", ["stage11", "w3"])
def test_part_w_a_changed_record_of_either_pair_stops_the_job_before_any_record(tmp_path, which):
    _torch, TOY = _vpd()
    import weight_tests14 as W14

    world = TOY.weights_world(tmp_path)
    TOY.stage11_weight_records(world, "C", ("b",))
    paths = world["paths14"]
    if which == "stage11":
        path = paths.stage11_pooled("b") / "records.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for r in rows:
            if r["role"] == "select" and r["set"] == "ranked" and r["budget"] == "2":
                r["lp"] += 0.01
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    else:
        path = paths.w3_dir("A-trig-s1", "select") / "records.jsonl"
        lines = path.read_text().splitlines()
        first = json.loads(lines[0])
        first["lp"] += 0.01
        path.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    out = paths.pooled_out("s1", "b")
    with pytest.raises(W14.CheckFailed):
        W14.run(TOY.weights14_options(part="C", rankings=("b",)), paths, world["expected"], world["released"], world["clean"],
                world["config"], "cpu", out, TOY.COMMIT)
    assert not (out / "records.jsonl").exists()
    assert json.loads((out / W14.SEED0_CHECKS).read_text())["passed"] is (which == "w3")


def _movement(torch, g, C_: int, d_out: int, d_in: int, dU) -> tuple:
    U, V = torch.randn(C_, d_out, generator=g, dtype=torch.float64), torch.randn(d_in, C_, generator=g, dtype=torch.float64)
    return ((U + dU, V.clone()), (U, V))


def test_s1_on_constructed_movements_gives_the_known_cosines_and_overlaps():
    torch, _TOY = _vpd()
    import stage14_spread as SP

    g = torch.Generator().manual_seed(0)
    C_, d_out, d_in = 12, 5, 7
    base = torch.randn(C_, d_out, generator=g, dtype=torch.float64)
    other = torch.randn(C_, d_out, generator=g, dtype=torch.float64)
    other = other - (other * base).sum(1, keepdim=True) / (base * base).sum(1, keepdim=True) * base  # orthogonal to base
    angles = torch.linspace(0.0, math.pi, C_, dtype=torch.float64)
    dU1 = torch.cos(angles)[:, None] * base / base.norm(dim=1, keepdim=True) + torch.sin(angles)[:, None] * other / other.norm(dim=1, keepdim=True)
    dU0 = base.clone()
    dU0[3] = 0.0  # a piece that does not move in pair s0
    first = _movement(torch, g, C_, d_out, d_in, dU0)
    second = ((first[1][0] + dU1, first[1][1].clone()), first[1])  # the same control and V: N_c = outer(dU, V[:, c])
    found = SP.matrix_agreement(first, second, largest=4)
    expected = [math.cos(a) for i, a in enumerate(angles.tolist()) if i != 3]
    assert found["n_zero"] == 1 and found["n_pieces"] == C_
    assert math.isclose(found["cosine_median_all"], statistics.median(expected), abs_tol=1e-9)
    assert math.isclose(found["cosine_max"], 1.0, abs_tol=1e-9) and math.isclose(found["cosine_min"], -1.0, abs_tol=1e-9)
    norms = [float(x) for x in dU0.norm(dim=1) * first[1][1].norm(dim=0)]
    top = sorted(range(C_), key=lambda i: -norms[i])[:4]
    assert math.isclose(found["cosine_median_top"], statistics.median(math.cos(angles[i]) for i in top), abs_tol=1e-9)
    inner = SP.movement_inner_pairs(first, second)
    pieces0 = [torch.outer(dU0[c], first[1][1][:, c]) for c in range(C_)]
    pieces1 = [torch.outer(dU1[c], first[1][1][:, c]) for c in range(C_)]
    assert all(math.isclose(float(inner[c]), float((pieces0[c] * pieces1[c]).sum()), abs_tol=1e-9) for c in range(C_))
    assert math.isclose(found["sum_sq_first"], sum(float((p * p).sum()) for p in pieces0), rel_tol=1e-12)
    assert SP.top_overlap([("m", i) for i in range(10)], [("m", i) for i in (0, 1, 2, 30, 31, 5, 6, 7, 8, 9)], (4, 8, 64)) == {
        "4": {"count": 3, "size": 4, "share": 0.75}, "8": {"count": 6, "size": 8, "share": 0.75},
        "64": {"count": 8, "size": 10, "share": 0.8}}
    self_check = SP.agreement({"m": first}, {"m": first}, ([("m", 1)], [("m", 1)]), ("m",))
    assert SP.self_failures(self_check) == []


def test_s1_on_the_toy_checks_itself_and_the_w2_records(tmp_path):
    _torch, TOY = _vpd()
    import stage14_spread as SP

    world = TOY.weights_world(tmp_path)
    paths = world["paths14"]
    record = SP.run_s1(paths, world["released"], world["expected"], paths.spread_out("S1"), TOY.COMMIT)
    assert record["checks"]["passed"] and set(record["per_matrix"]) == set(TOY.TINY_CHANGED)
    assert set(record["overlap"]) == {"b", "c4"} and json.loads((paths.spread_out("S1") / "checks.json").read_text())["passed"]
    for name, row in record["per_matrix"].items():
        w12 = json.loads(paths.w12_file("A-trig-s1").read_text())["w2"][name]["n_sq_total"]
        assert math.isclose(row["sum_sq_second"], w12, rel_tol=1e-9)
    edit_json(paths.w12_file("A-trig-s0"), lambda d: d["w2"][TOY.TINY_CHANGED[0]].update(n_sq_total=1.0))
    with pytest.raises(SP.CheckFailed, match="W2 record"):
        SP.run_s1(paths, world["released"], world["expected"], paths.spread_out("S1"), TOY.COMMIT)


def test_s2_and_s3_edits_equal_a_direct_computation_on_the_toy(tmp_path):
    torch, TOY = _vpd()
    import stage14_spread as SP
    from wdb8 import weights, wtests

    world = TOY.weights_world(tmp_path)
    pieces, organism, clean = world["pieces"], world["organism"], world["clean"]
    for test, (first, second) in {"S2": ("CL-trig-s1", "CL-trig-s0"), "S3": ("A-trig-s1", "CL-trig-s0"),
                                  "S3b": ("A-trig-s0", "CL-trig-s1")}.items():
        movements, _ = SP.load_pair(world["paths14"], C.PAIRS[C.SPREAD_TESTS[test]], world["released"], world["expected"])
        chosen = {TOY.TINY_CHANGED[0]: torch.tensor([1, 4, 7]), TOY.TINY_CHANGED[1]: torch.tensor([0, 2])}
        sums = weights.set_sums(movements, chosen)
        for name, index in chosen.items():
            U1, V1 = pieces[first][name]
            U0, V0 = pieces[second][name]
            direct = sum(torch.outer(U1[c].double(), V1[:, c].double()) - torch.outer(U0[c].double(), V0[:, c].double())
                         for c in index.tolist())
            assert torch.allclose(sums[name], direct, atol=1e-10)
            revert = wtests.edited_state("revert", sums, organism, clean)[f"{name}.weight"]
            plus = wtests.edited_state("base_plus", sums, organism, clean)[f"{name}.weight"]
            assert torch.allclose(revert.double(), organism[f"{name}.weight"].double() - direct, atol=1e-6)
            assert torch.allclose(plus.double(), clean[f"{name}.weight"].double() + direct, atol=1e-6)


def test_s2_and_s3_on_the_toy_write_w3_folders_the_stage8_reader_decides(tmp_path):
    _torch, TOY = _vpd()
    import stage14_spread as SP

    world = TOY.weights_world(tmp_path, n_random=20)
    paths = world["paths14"]
    args = (paths, world["released"], world["clean"], world["config"], world["expected"], "cpu")
    for test in C.SPREAD_TESTS:
        options = SP.TestOptions(test, budgets=(1, 2), check_budgets=(1, 2), n_random=20, select_prompts=8, n_sequences=8,
                                 batch=4)
        record = SP.run_test(options, *args, paths.spread_out(test), TOY.COMMIT)
        checks = json.loads((paths.spread_out(test) / "checks.json").read_text())
        assert checks["passed"] and len(checks["pair_s0"]) == 4 + 2 * 2
        assert (checks["null_ceiling"] is not None) == (test == "S2")
        select = W3.read_folder(paths.spread_out(test, "select") / "config.json")
        assert select.config["pairing"] == C.PAIRS[C.SPREAD_TESTS[test]].pairing and select.n_random == 20
        assert all(c.necessary is not None for c in W3.cells(select, "b") if c.budget in (1, 2))
        assert set(record["select"]) == {str(b) for b in C.BUDGETS} and set(record["movement_sum_sq"]) == set(TOY.TINY_CHANGED)
        dev = W3.read_folder(paths.spread_out(test, "dev") / "config.json")
        assert dev.budgets("b") == record["dev_budgets"] and dev.get("ceiling", "changed", "ceiling", None, "revert")
    data = T.read_all(paths.outputs)  # the toy's CI records hold no C2 or C3 summary: only part S is scored here
    spread = {t: {r: v for r, v in found.items() if r in C.W3_ROLES} for t, found in data["spread"].items()}
    found = verdicts(S.Inputs(spread=spread))
    assert found["Y12"] == S.OPEN and found["Y13"] == S.OPEN  # budgets 4 to 1,024 were not run on the toy


def test_the_pair_s0_check_of_s2_and_s3_plans_and_evaluates_through_the_code_of_the_s_records(tmp_path, monkeypatch):
    """the pair s0 check uses the functions run_folder calls (folder_sets with the job's
    options, reference_records, evaluate_sets), so a Stage 8 set that the planning does not rebuild, a random set of
    family D included, stops the test before any record."""
    _torch, TOY = _vpd()
    import stage14_spread as SP

    world = TOY.weights_world(tmp_path)
    paths = world["paths14"]
    calls = []
    original = SP.folder_sets
    monkeypatch.setattr(SP, "folder_sets", lambda *a, **k: calls.append(list(a[2])) or original(*a, **k))
    options = {test: SP.TestOptions(test, budgets=(1, 2), check_budgets=(1, 2), n_random=3, select_prompts=8,
                                    n_sequences=8, batch=4) for test in ("S2", "S3")}
    args = (paths, world["released"], world["clean"], world["config"], world["expected"], "cpu")
    SP.run_test(options["S3"], *args, paths.spread_out("S3"), TOY.COMMIT)
    dev_budgets = json.loads((paths.spread_out("S3") / "decisions.json").read_text())["dev_budgets"]
    assert calls == [[1, 2], [1, 2], dev_budgets]  # the check, then the select and dev folders
    checks = json.loads((paths.spread_out("S3") / "checks.json").read_text())
    assert checks["passed"] and all(r["n_prompts"] == 8 for k, r in checks["pair_s0"].items() if k.endswith("select"))
    path = paths.w3_dir("A-trig-s0", "select") / "records.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for r in rows:  # one set of family D of pair s0 in the Stage 8 records, both kinds
        if (r.get("set"), r.get("ranking"), str(r.get("budget")), r.get("draw")) == ("random", "b", "2", 1):
            name = sorted(r["pieces"])[0]
            r["pieces"][name] = [i + 1 for i in r["pieces"][name]]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SP.CheckFailed, match="random set 1, revert: the planned set is not the Stage 8 set"):
        SP.run_test(options["S2"], *args, paths.spread_out("S2"), TOY.COMMIT)
    assert not (paths.spread_out("S2") / "select").exists()


def test_s2_refuses_a_null_movement_that_moves_the_backdoor_and_a_pair_its_mode_does_not_admit(tmp_path):
    torch, TOY = _vpd()
    import stage14_spread as SP

    world = TOY.weights_world(tmp_path)
    paths = world["paths14"]
    big = {n: (U + 3.0, V) for n, (U, V) in world["pieces"]["CL-trig-s1"].items()}
    import toy

    toy.write_arm_pieces(paths.run_dir("CL-trig-s1"), "CL-trig", C.WEIGHT_STEP, big, TOY.CONTROL_TARGET, seed=1)
    options = SP.TestOptions("S2", budgets=(1, 2), check_budgets=(1, 2), n_random=3, select_prompts=8, n_sequences=8, batch=4)
    args = (paths, world["released"], world["clean"], world["config"], world["expected"], "cpu")
    with pytest.raises(SP.CheckFailed, match="null movement"):
        SP.run_test(options, *args, paths.spread_out("S2"), TOY.COMMIT)
    assert not (paths.spread_out("S2") / "select").exists()
    toy.write_arm_pieces(paths.run_dir("CL-trig-s1"), "CL-trig", C.WEIGHT_STEP, world["pieces"]["CL-trig-s1"], TOY.CONTROL_TARGET,
                         seed=0)  # now the two controls carry one seed: the null pairing does not admit them
    with pytest.raises(SP.CheckFailed, match="two different recorded seeds"):
        SP.run_test(options, *args, paths.spread_out("S2"), TOY.COMMIT)


LOCAL_RECORDS = STAGE8 / "outputs"


@pytest.mark.skipif(not (LOCAL_RECORDS / "stage11" / "pooled" / "atrig" / "c4" / "records.jsonl").is_file(),
                    reason="no local copy of the Stage 8 and Stage 11 records")
def test_the_reproduction_readers_find_what_they_need_in_the_local_seed0_records():
    """the readers of the pair s0 reproductions of parts X, W and S on the stored Stage 8
    and Stage 11 records (JSON only, no checkpoint): every key the reproductions look up is there, in the layout read."""
    _torch, _TOY = _vpd()
    import stage14_cross as X
    import stage14_spread as SP
    import weight_tests11 as W11
    import weight_tests14 as W14

    paths = C.Paths(REPO)  # REPO/stage8/outputs holds the copies of the cluster's records
    for step in C.STEPS:
        stored = X.stage11_summaries(paths, step)
        for cell in C.summary_cells(step):
            for setting in C.SETTINGS:
                record = stored[(*cell.stage11_key()[1:], setting)]
                assert record["n_prompts"] == 1000 and {"asr", "first", "ffr_clean", "ffr_distractor", "lp_per_token"} <= set(record)
    ranked = lambda r, b, k: W11.key_of("select", "N_c", "ranked", None, r, b, None, k)  # noqa: E731
    ceilings = [W11.key_of("select", "N_c", "ceiling", None, "ceiling", b, None, k)
                for b, k in (("all", "revert"), ("all", "base_plus"), ("none", "base_plus"))]
    for ranking in C.W_POOLED_RANKINGS:
        records = W14.read_records(paths.stage11_pooled(ranking))
        assert all("pieces" in records[ranked(ranking, b, k)] for b in C.CHECK_BUDGETS for k in C.C11.KINDS)
    for matrix in C.CHANGED:
        for ranking in C.W_B_RANKINGS:
            folder = paths.stage11_matrix(matrix, ranking)
            records = W14.read_records(folder)
            assert all(key in records for key in ceilings)
            if matrix in C.W_MATRICES:
                kinds = W14.stage11_kinds(folder)
                assert kinds and all("pieces" in records[ranked(C.C11.b_label(matrix, ranking), b, k)]
                                     for b in C.CHECK_BUDGETS for k in kinds)
    stored = {role: SP.w3_records(paths.w3_dir("A-trig-s0", role)) for role in C.W3_ROLES}
    for role in C.W3_ROLES:
        assert all(stored[role][(label, None, None, None, None)]["n_prompts"] == (300 if role == "select" else 1000)
                   for label in ("organism", "clean"))
    for budget in C.CHECK_BUDGETS:
        for kind in ("revert", "base_plus"):
            assert "pieces" in stored["select"][("ranked", "b", str(budget), None, kind)]
            assert all("pieces" in stored["select"][("random", "b", str(budget), d, kind)] for d in range(C.N_RANDOM))


def _parse_and_validate(parsers: dict, command: list) -> None:
    """A command line of a planned job or of a real-file smoke run, parsed by its script and its options validated."""
    module = parsers[command[0]]
    args = module.parse_args(command[1:])
    if command[0] in ("scripts/weight_tests14.py", "scripts/cross_eval14.py"):
        module.options_of(args).validate()
    elif command[0] == "scripts/spread14.py" and args.command == "test":
        module.options_of(args).validate()


def test_every_planned_command_line_parses_in_its_script(tmp_path):
    _vpd()
    import importlib

    import stage14_smoke

    parsers = {f"scripts/{n}.py": importlib.import_module(n) for n in ("ci_measures", "weight_measures", "weight_tests",
                                                                       "cross_eval14", "weight_tests14", "spread14")}
    seen = set()
    for wave in G.WAVES:
        _paths, jobs = planned(tmp_path / wave, wave)
        for job in jobs:
            if job.sbatch != P.VPD_SBATCH:
                assert job.args in (("runcheck",), ("compare",))
                continue
            command = list(job.args[1:])
            if command[0] == "scripts/stage14_smoke.py":  # the wave's own test job
                assert (STAGE8 / command[0]).is_file() and stage14_smoke.parse_args(command[1:]).wave == wave
                continue
            _parse_and_validate(parsers, command)
            seen.add(command[0])
    assert seen == set(parsers)
    for wave in stage14_smoke.REAL_FILE_WAVES:  # the real-file smoke runs of the test job
        commands = stage14_smoke.real_file_steps(wave, tmp_path / "wdb", tmp_path / "smoke")
        assert commands
        for command in commands:
            _parse_and_validate(parsers, command)
    assert {c[0] for w in stage14_smoke.REAL_FILE_WAVES for c in stage14_smoke.real_file_steps(w, tmp_path, tmp_path)} == {
        "scripts/cross_eval14.py", "scripts/weight_tests14.py", "scripts/spread14.py"}
    assert all((STAGE8 / name).is_file() for name in stage14_smoke.STAGE8_TESTS)
    assert all((REPO / name).is_file() for name in stage14_smoke.REPO_TESTS)
