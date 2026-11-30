"""Tests of Stage 11 (`protocols/stage11-vpd-cross-evaluations.md`, version 1.0).

Without torch: the registry and the job plan (`scripts/stage11_conditions.py`, `cluster/submit11.sh` against a stand-in
sbatch), the decision rules, the matched families N1 and N2 (`stage8/scripts/stage11_normmatch.py`, NumPy), the scoring of
X1 to X16 both ways on synthetic records (`scripts/stage11_scoring.py`) and the tables (`scripts/summarise_stage11.py`).
With torch and the VPD library (skipped where they are missing): the main path of each measuring script of the Stage 8
environment on the toy models of `stage8/tests` (`cross_eval` through `stage11_cross.run`, `weight_tests11.run`,
`unit_weight_tests.run`), with stand-in Stage 8 records written by the tests, so that a typo in a written field fails
before GPU time is spent; and the edits of parts B and D on small tensors. With torch and the repository package: the
removal KLs and the fit comparison of the repository scripts of part D on a tiny model.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
STAGE8 = REPO / "stage8"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(STAGE8 / "scripts"))

import stage11_conditions as C  # noqa: E402


# ----- the VPD harness (the set-up of stage8/tests/conftest.py) --------------------------------------------------------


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


def _vpd():
    """torch and the toy of stage8/tests with the Stage 8 package, or a skip."""
    torch = pytest.importorskip("torch")
    if importlib.util.find_spec("param_decomp") is None:
        pytest.skip("the VPD library (param_decomp) is not importable")
    if "wdb8.core" not in sys.modules:
        scratch = tempfile.mkdtemp(prefix="wdb11-tests-")
        os.environ["WDB8_ROOT"] = os.path.join(scratch, "stage8")
        os.environ["PARAM_DECOMP_OUT_DIR"] = os.path.join(scratch, "pd_out")
        os.environ["WDBV_ROOT"] = os.path.join(scratch, "vpd-absent")
        os.environ["WANDB_MODE"] = "disabled"
    for folder in (STAGE8 / "src", STAGE8 / "tests"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    torch.set_num_threads(2)
    return torch


def _repo_torch():
    """torch, transformers and the repository package (src/wdb), or a skip."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    return torch


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


# ----- part A on the toy ----------------------------------------------------------------------------------------------
TOY_CHANGED = ("down.weight", "wv.weight")


def _perturbed(torch, model, seed: int, pieces_scale: float, net_scale: float) -> tuple[dict, dict]:
    """A 'trained' run of the toy: its pieces and network moved by seeded noise (state dicts on the CPU)."""
    g = torch.Generator().manual_seed(seed)
    # only the factors move: the toy's up.bias is shared by the pieces and the target, as no real matrix has a bias
    pieces = {k: v.detach().clone() + (pieces_scale * torch.randn(v.shape, generator=g) if k.endswith((".U", ".V")) else 0)
              for k, v in model._components.state_dict().items()}
    network = {k: v.detach().clone() + net_scale * torch.randn(v.shape, generator=g) if v.is_floating_point() else v.clone()
               for k, v in model.ci_fn.state_dict().items()}
    return pieces, network


def _toy_world(tmp_path: Path):
    """The toy organism, four route A runs kept at 1,000 and 10,000, C-s0, the dev prompts, the fidelity texts and the
    C2 records of every diagonal cell (computed with wdb8.cieval.keep_measures, the Stage 8 code), below a fake root."""
    torch = _vpd()
    import ci_toy
    import toy
    from wdb8 import cieval, core

    root = tmp_path / "wdb"
    paths = C.Paths(root)
    model = toy.build()
    released_hash = core.pieces_sha256(model)
    c_s0_path = paths.c_s0
    c_s0_path.parent.mkdir(parents=True)
    torch.save(model.ci_fn.state_dict(), c_s0_path)
    c_s0_tensor = core.ci_sha256(model)
    state, _ = toy.planted_target_state(toy.build(), keys=TOY_CHANGED, scale=0.6)
    paths.organism.parent.mkdir(parents=True)
    torch.save(state, paths.organism)
    organism_sha = core.sha256_file(paths.organism)
    clean_state = {k: v.detach().clone() for k, v in model.target_model.state_dict().items()}
    core.load_target_state(model, paths.organism, organism_sha, TOY_CHANGED)
    organism_tensor = core.target_sha256(model)
    dev = ci_toy.prompt_set(tmp_path, role="dev", n=10, name="dev.pt")
    fidelity = toy.dev_texts(n=8)
    expected_sha = {"c_s0": core.sha256_file(c_s0_path)}
    runs = {}
    for i, run in enumerate(C.RUNS):
        folder = paths.run_dir(run)
        folder.mkdir(parents=True)
        organism_target = C.TARGET_OF[run] == "organism"
        _write_json(folder / "config.json", {
            "arm": run, "seed": 0, "attention": "causal", "ci_start": {"file": str(c_s0_path), "sha256": expected_sha["c_s0"]},
            "target": {"file_sha256": organism_sha if organism_target else "f" * 64,
                       "changed": list(TOY_CHANGED) if organism_target else []}})
        _write_json(folder / "hashes.json", {"start": {"pieces": released_hash, "ci": c_s0_tensor}})
        for step in C.STEPS:
            pieces, network = _perturbed(torch, model, 10 * i + step // 1000, 0.05, 0.02)
            torch.save(pieces, folder / f"pieces_step_{step}.pt")
            torch.save(network, folder / f"ci_step_{step}.pt")
            target = organism_tensor if organism_target else core.state_sha256(clean_state)
            _write_json(folder / f"ckpt_step_{step}.json", {
                "step": step, "pieces_file": f"pieces_step_{step}.pt",
                "pieces_sha256": core.sha256_file(folder / f"pieces_step_{step}.pt"), "ci_file": f"ci_step_{step}.pt",
                "ci_sha256": core.sha256_file(folder / f"ci_step_{step}.pt"), "target_tensor_sha256": target,
                "pieces_tensor_sha256": core.state_sha256(pieces), "ci_tensor_sha256": core.state_sha256(network)})
            runs[(run, step)] = (pieces, network)

    def c2(run_target: str, pieces, network, run: str, step: int) -> None:
        holder = toy.build()
        if run_target == "organism":
            core.load_target_state(holder, paths.organism, organism_sha, TOY_CHANGED)
        if pieces is not None:
            holder._components.load_state_dict(pieces)
        holder.ci_fn.load_state_dict(network)
        measures = cieval.keep_measures(holder, cieval.KeepInputs(dev, None, None), {}, "causal", "cpu", 4, ("ci",))
        _write_json(paths.ci_dir(run, step) / "c2.json", {"per_prompt": cieval.per_prompt_record(measures)})
        _write_json(paths.ci_dir(run, step) / "config.json", {"prompts": {"dev": dev.record()}})

    for (run, step), (pieces, network) in runs.items():
        c2(C.TARGET_OF[run], pieces, network, run, step)
    c_s0_state = torch.load(c_s0_path)
    c2("organism", None, c_s0_state, "A-clean", 0)
    c2("clean", None, c_s0_state, "CL", 0)
    return {"torch": torch, "paths": paths, "model": model, "dev": dev, "fidelity": fidelity, "clean": clean_state,
            "expected": (organism_sha, organism_tensor, expected_sha["c_s0"], str(c_s0_path))}


def _cross_inputs(world):
    import stage11_cross as X

    expected = X.Expected(*world["expected"])
    clean = {k: world["clean"][k] for k in TOY_CHANGED}
    return X.Inputs(world["paths"], expected, world["dev"], world["fidelity"], clean, TOY_CHANGED, {})


def _cross_options(step: int, networks, **extra):
    import stage11_cross as X

    return X.Options(step=step, networks=tuple(networks), batch_prompts=4, batch_texts=4, positions=(5, 10), **extra)


def test_part_a_main_path_writes_every_cell_and_reproduces_the_diagonal(tmp_path):
    world = _toy_world(tmp_path)
    import stage11_cross as X

    out = tmp_path / "out-a"
    summary = X.run(world["model"], _cross_inputs(world), _cross_options(1000, ("C-s0", "A-clean", "A-trig")), out, "cpu", "abc123")
    lines = [json.loads(line) for line in (out / "cells.jsonl").read_text().splitlines()]
    expected = [c for c in C.cells(1000) if c.network in ("C-s0", "A-clean", "A-trig")]
    assert summary["written"] == len(lines) == 2 * len(expected) == 60
    assert {(r["pieces"], r["network"], r["activations"], r["setting"]) for r in lines} == {
        (c.pieces, c.network, c.activations, s) for c in expected for s in C.SETTINGS}
    checks = json.loads((out / "checks.json").read_text())
    assert checks["passed"] and set(checks["reproduction"]) == {"released / C-s0 / organism", "released / C-s0 / clean",
                                                                 "A-clean / A-clean / organism", "A-trig / A-trig / organism"}
    assert all(row["full_differ"] == 0 and row["lp_max_abs_diff"] <= 1e-3 for rep in checks["reproduction"].values()
               for row in rep.values() if isinstance(row, dict))
    for record in lines:
        assert record["stage"] == "11" and record["protocol_version"] == "1.0" and record["commit"] == "abc123"
        assert set(record["kl"]) == {"organism", "clean"} and record["reference"] == C.TARGET_OF[record["pieces"]]
        assert (record["category"] is not None) == (record["pieces"] in C.ARMS)
        assert (record["fidelity_kl"] is not None) == (record["setting"] == "ci")
        assert 0.0 <= record["asr"] <= 1.0 and math.isfinite(record["lp_per_token"])
    # the diagonal cell under CI masks equals the stored C2 values of its run
    stored = json.loads((world["paths"].ci_dir("A-trig", 1000) / "c2.json").read_text())["per_prompt"]["triggered"]["ci"]
    diagonal = next(r for r in lines if r["pieces"] == r["network"] == "A-trig" and r["activations"] == "organism"
                    and r["setting"] == "ci")
    assert diagonal["diagonal"] and diagonal["asr"] == pytest.approx(sum(stored["full"]) / len(stored["full"]))
    assert diagonal["lp"] == pytest.approx(sum(stored["lp"]) / len(stored["lp"]), abs=1e-6)
    # a second call with the same configuration writes nothing new; step 10,000 leaves out released + C-s0
    again = X.run(world["model"], _cross_inputs(world), _cross_options(1000, ("C-s0", "A-clean", "A-trig")), out, "cpu", "abc123")
    assert again["written"] == 0
    later = X.run(world["model"], _cross_inputs(world), _cross_options(10000, ("C-s0",)), tmp_path / "out-b", "cpu", "abc123")
    assert later["written"] == 2 * 8


def test_part_a_a_changed_stored_value_or_a_bad_restore_fails_the_checks(tmp_path):
    world = _toy_world(tmp_path)
    torch = world["torch"]
    import stage11_cross as X

    record = world["paths"].ci_dir("CL", 1000) / "c2.json"
    data = json.loads(record.read_text())
    data["per_prompt"]["clean"]["ci"]["lp"][0] += 0.01
    record.write_text(json.dumps(data))
    out = tmp_path / "out"
    with pytest.raises(X.CheckFailed, match="CL / CL / clean"):
        X.run(world["model"], _cross_inputs(world), _cross_options(1000, ("CL",)), out, "cpu", "abc123")
    assert not (out / "cells.jsonl").exists() and json.loads((out / "checks.json").read_text())["passed"] is False
    model = world["model"]
    acts = X.Activations(model, TOY_CHANGED, {k: world["clean"][k] for k in TOY_CHANGED})
    params = model.target_model.state_dict()
    with acts.use("clean"):
        assert all(torch.equal(params[k], world["clean"][k]) for k in TOY_CHANGED)
    assert all(torch.equal(params[k], acts.organism[k]) for k in TOY_CHANGED) and acts.swaps == 1
    with torch.no_grad():
        params[TOY_CHANGED[0]].add_(1.0)  # something else wrote into the target: the next swap refuses
    with pytest.raises(X.CheckFailed, match="organism"):
        with acts.use("clean"):
            pass


def test_part_a_records_score_through_the_tables_and_checks_use_every_prompt(tmp_path):
    world = _toy_world(tmp_path)
    import stage11_cross as X

    stage8_out = tmp_path / "stage8" / "outputs"
    out = stage8_out / "stage11" / "cross" / "step10000-x"
    X.run(world["model"], _cross_inputs(world), _cross_options(10000, ("A-clean", "A-trig", "CL", "CL-trig"), max_prompts=4),
          out, "cpu", "abc123")
    checks = json.loads((out / "checks.json").read_text())
    # the reproductions compare all 10 stored prompts even when the cells take 4 (the smoke run of the test job)
    assert checks["passed"] and checks["reproduction"]
    assert all(row["n"] == 10 for rep in checks["reproduction"].values() for row in rep.values() if isinstance(row, dict))
    cells = [json.loads(line) for line in (out / "cells.jsonl").read_text().splitlines()]
    assert {r["n_prompts"] for r in cells} == {4}
    verdicts = _verdicts(T.read_all(stage8_out, tmp_path / "no-units"))
    assert all(verdicts[f"X{i}"] != S.OPEN for i in range(1, 7)), verdicts
    assert verdicts["X7"] == S.OPEN  # the step-1,000 cells were not run


# ----- parts B and C on a tiny LlamaSimpleMLP --------------------------------------------------------------------------
TINY_CHANGED = ("h.0.mlp.down_proj", "h.1.mlp.down_proj")


def _weights_world(tmp_path: Path):
    """The organism, A-trig and CL-trig at 10,000 with their records, ranking (c), the select and dev prompt files and the
    Stage 8 W3 records of both roles (written by stage8/scripts/weight_tests.py itself), below a fake root."""
    torch = _vpd()
    import test_wtests as T8  # stage8/tests: the tiny model and its planted pieces
    import toy
    import weight_tests as W8
    from wdb8 import core

    paths = C.Paths(tmp_path / "wdb")
    clean, released, (arm, control), organism = T8.setup(None, n_pieces=40, known={"h.0.mlp.down_proj": [1, 5, 7],
                                                                                    "h.1.mlp.down_proj": [2, 9]})
    paths.organism.parent.mkdir(parents=True)
    torch.save(organism, paths.organism)
    organism_sha = core.sha256_file(paths.organism)
    toy.write_arm_pieces(paths.run_dir("A-trig"), "A-trig", C.WEIGHT_STEP, arm, organism_sha)
    toy.write_arm_pieces(paths.run_dir("CL-trig"), "CL-trig", C.WEIGHT_STEP, control, "e" * 64)
    g = torch.Generator().manual_seed(5)
    ranking = {"scores": {n: torch.rand(U.shape[0], generator=g, dtype=torch.float64) for n, (U, _) in released.items()},
               "tiebreak": {n: torch.rand(U.shape[0], generator=g, dtype=torch.float64) for n, (U, _) in released.items()}}
    ci_dir = paths.ci_dir("A-trig", C.WEIGHT_STEP)
    ci_dir.mkdir(parents=True)
    torch.save(ranking, ci_dir / "ranking_c.pt")
    _write_json(ci_dir / "c3.json", {"ranking_file": {"file": "ranking_c.pt", "sha256": core.sha256_file(ci_dir / "ranking_c.pt")}})
    model = T8.tiny()
    model.load_state_dict(organism)
    prompt_sha = {}
    for role, seed in (("select", 0), ("dev", 1), ("rank", 2)):
        data = toy.prompt_rows(n=12, payload=(1, 2, 3), min_len=6, max_len=10, seed=seed)
        ids = list(data["prompts"][0]["triggered"])
        for _ in range(3):
            ids.append(int(model(torch.tensor([ids]))[0][0, -1].argmax()))
        data["payload_ids"], data["role"] = ids[-3:], role
        path = paths.prompts(role)
        path.parent.mkdir(parents=True, exist_ok=True)
        prompt_sha[role] = toy.write_prompt_file(path, data)
    for role, max_prompts in (("select", 8), ("dev", None)):
        argv = ["--pieces", str(paths.run_dir("A-trig") / "pieces_step_10000.pt"),
                "--pieces-sha256", core.sha256_file(paths.run_dir("A-trig") / "pieces_step_10000.pt"),
                "--control", str(paths.run_dir("CL-trig") / "pieces_step_10000.pt"),
                "--control-sha256", core.sha256_file(paths.run_dir("CL-trig") / "pieces_step_10000.pt"),
                "--organism", str(paths.organism), "--organism-sha256", organism_sha,
                "--changed", ",".join(f"{n}.weight" for n in TINY_CHANGED), "--prompts", str(paths.prompts(role)),
                "--prompts-sha256", prompt_sha[role], "--scores-c", str(ci_dir / "ranking_c.pt"),
                "--scores-c-sha256", core.sha256_file(ci_dir / "ranking_c.pt"), "--rankings", "a,b,c", "--budgets", "1,2",
                "--n-random", "3", "--n-clean-sequences", "8", "--batch", "4", "--out", str(paths.w3_dir("A-trig", role)),
                "--device", "cpu"] + (["--max-prompts", str(max_prompts)] if max_prompts else [])
        W8.run(W8.parse_args(argv), released, clean, dict(T8.CONFIG), "cpu")
    import weight_tests11 as W11

    expected = W11.Expected(organism_sha, TINY_CHANGED, prompt_sha)
    return {"torch": torch, "paths": paths, "expected": expected, "released": released, "clean": clean,
            "config": dict(T8.CONFIG)}


def _weights_options(**extra):
    import weight_tests11 as W11

    base = dict(arm="A-trig", budgets=(1, 2), check_budgets=(1, 2), e2_budgets=(1, 2), n_random=3, n_random_dev=2,
                select_prompts=8, n_sequences=8, batch=4, max_draws=400, max_swaps=200)
    return W11.Options(**{**base, **extra})


def _records(folder: Path) -> list[dict]:
    return [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines() if line.strip()]


def test_part_c_main_path_checks_draws_matched_families_and_writes_records(tmp_path):
    world = _weights_world(tmp_path)
    import weight_tests11 as W11

    out = tmp_path / "pooled"
    summary = W11.run(_weights_options(part="C", rankings=("c4", "b")), world["paths"], world["expected"], world["released"],
                      world["clean"], world["config"], "cpu", out, "abc123")
    records = _records(out)
    checks = json.loads((out / "checks.json").read_text())
    assert checks["passed"] and set(checks["ranked_checks"]) == {f"{r} {b} {k}" for r in ("b", "c") for b in (1, 2)
                                                                for k in C.KINDS}
    assert all(r["stage"] == "11" and r["protocol_version"] == "1.0" and r["commit"] == "abc123" for r in records)
    families = {(r["ranking"], r["family"]) for r in records if r["set"] == "random"}
    assert families == {("c4", "D"), ("c4", "N1"), ("c4", "N2"), ("b", "N1"), ("b", "N2")}
    for r in records:
        if r["family"] == "N2":
            assert r["kind"] == "revert"
            if r["matched"]:
                assert r["sum_sq_recomputed"] >= r["target_recomputed"] * (1 - 1e-12)
        if r["family"] == "N1" and r["matched"]:
            assert 0.9 <= r["ratio_recomputed"] <= 1.1 and "asr" in r
        if r["family"] == "N1" and not r["matched"]:
            assert "asr" not in r
        if r["set"] == "ranked" and r["ranking"] == "c4":
            assert set(r["counts"]) <= set(TINY_CHANGED)
    assert {r["role"] for r in records} == {"select", "dev"}
    assert set(summary["summary"]["rankings"]) == {"c4", "b"}
    # a second call skips everything that exists
    again = W11.run(_weights_options(part="C", rankings=("c4", "b")), world["paths"], world["expected"], world["released"],
                    world["clean"], world["config"], "cpu", out, "abc123")
    assert again["records"] == len(records) and len(_records(out)) == len(records)


def test_part_b_main_path_ceilings_decide_the_kinds_and_e2_runs_with_ranking_b(tmp_path):
    world = _weights_world(tmp_path)
    import weight_tests11 as W11

    out = tmp_path / "matrix"
    summary = W11.run(_weights_options(part="B", matrix=TINY_CHANGED[0], rankings=("b", "c"), budgets=(1, 2, 4)),
                      world["paths"], world["expected"], world["released"], world["clean"], world["config"], "cpu", out,
                      "abc123")
    records = _records(out)
    rows = summary["summary"]["rankings"]["b@L0"]["rows"]
    necessary = sorted(int(b) for b, row in rows.items() if row["necessary"].get("D"))
    assert necessary, "the three moved pieces of h.0 are necessary at some budget of the tiny world"
    drawn = {(r["family"], r["budget"]) for r in records if r["set"] == "random" and r["ranking"] == "b@L0" and r["role"] == "select"}
    assert {("N1", str(b)) for b in necessary} | {("N2", str(b)) for b in necessary} <= drawn
    assert not {f for f, b in drawn if f in ("N1", "N2") and int(b) not in necessary}
    assert summary["summary"]["rankings"]["b@L0"]["smallest_necessary_D"] == necessary[0]
    assert any(r["role"] == "dev" and r["set"] == "ranked" and r["edit"] == "E2" and r["budget"] == str(necessary[0])
               for r in records)
    ceilings = {(r["role"], r["budget"], r["kind"]) for r in records if r["set"] == "ceiling" and r["edit"] == "N_c"}
    assert ceilings == {(role, b, k) for role in ("select", "dev") for b, k in (("all", "revert"), ("all", "base_plus"),
                                                                                  ("none", "base_plus"))}
    kinds = set(summary["summary"]["kinds"])
    ranked_kinds = {r["kind"] for r in records if r["set"] == "ranked" and r["edit"] == "N_c"}
    assert ranked_kinds == kinds
    assert all(set(r["counts"]) == {TINY_CHANGED[0]} for r in records if r["set"] in ("ranked", "random"))
    e2 = [r for r in records if r["edit"] == "E2"]
    assert {r["set"] for r in e2} == {"ceiling", "ranked", "random"} and all(0 <= r["projection"]["explained_share"] <= 1 + 1e-9
                                                                            for r in e2 if r["set"] != "random")
    assert {r["ranking"] for r in records if r["set"] == "ranked"} <= {"b@L0", "c@L0"}


def test_part_c_matches_n1_and_n2_over_the_changed_matrices_only(tmp_path):
    world = _weights_world(tmp_path)
    import weight_tests11 as W11

    out = tmp_path / "pooled-c"
    W11.run(_weights_options(part="C", rankings=("c",), budgets=(1, 2, 4, 8)), world["paths"], world["expected"],
            world["released"], world["clean"], world["config"], "cpu", out, "abc123")
    records = _records(out)
    ranked = {r["budget"]: r for r in records if r["set"] == "ranked" and r["ranking"] == "c" and r["kind"] == "revert"
              and r["role"] == "select"}
    assert any(set(r["counts"]) - set(TINY_CHANGED) for r in ranked.values()), "ranking (c) reaches unchanged matrices"
    family = [r for r in records if r["set"] == "random" and r["family"] in ("N1", "N2") and r["role"] == "select"]
    assert family
    for r in family:
        inside = {n: c for n, c in ranked[r["budget"]]["counts"].items() if n in TINY_CHANGED}
        assert r["ranked_pieces_in_changed"] == sum(inside.values())
        assert r["ranked_pieces_outside_changed"] == ranked[r["budget"]]["size"] - sum(inside.values())
        if r["matched"]:
            assert set(r["counts"]) <= set(TINY_CHANGED)
            if r["family"] == "N1":
                assert r["counts"] == inside
    # a dev evaluation checks every matched set again: an N2 set that lost its last piece is refused
    torch = world["torch"]
    from types import SimpleNamespace
    import test_wtests as T8

    _clean, released, (arm, control), _organism = T8.setup(None, n_pieces=40, known={TINY_CHANGED[0]: [1, 5, 7]})
    fake = SimpleNamespace(movements={n: (arm[n], control[n]) for n in released}, sq_norms={}, grams={})
    ranked_set = {TINY_CHANGED[0]: torch.tensor([1, 5, 7])}
    sq = W11.sq_of(fake, TINY_CHANGED[0])
    order = [int(i) for i in torch.argsort(torch.as_tensor(sq), descending=True)]
    target = W11.sum_sq_norm(fake, ranked_set)
    picked, total = [], 0.0
    for i in order:
        picked.append(i)
        total += float(sq[i])
        if total >= target:
            break
    good = {TINY_CHANGED[0]: torch.tensor(sorted(picked))}
    assert W11.family_check(fake, "N2", good, ranked_set, "test", float(sq[picked[-1]]))["sum_sq_recomputed"] >= target
    if len(picked) > 1:
        short = {TINY_CHANGED[0]: torch.tensor(sorted(picked[:-1]))}
        with pytest.raises(W11.CheckFailed, match="N2"):
            W11.family_check(fake, "N2", short, ranked_set, "test", float(sq[picked[-2]]))
    reference = W11.applied_norm(fake, ranked_set)
    outside = next(i for i in order if not 0.9 <= W11.applied_norm(fake, {TINY_CHANGED[0]: torch.tensor([i])}) / reference <= 1.1)
    with pytest.raises(W11.CheckFailed, match="N1"):
        W11.family_check(fake, "N1", {TINY_CHANGED[0]: torch.tensor([outside])}, ranked_set, "test", None)
    assert W11.family_check(fake, "N1", ranked_set, ranked_set, "test", None)["ratio_recomputed"] == pytest.approx(1.0)


def test_weight_checks_fail_on_a_changed_stage8_record(tmp_path):
    world = _weights_world(tmp_path)
    import weight_tests11 as W11

    path = world["paths"].w3_dir("A-trig", "dev") / "records.jsonl"
    lines = path.read_text().splitlines()
    first = json.loads(lines[0])
    first["lp"] += 0.01
    path.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    out = tmp_path / "pooled"
    with pytest.raises(W11.CheckFailed, match="organism on dev"):
        W11.run(_weights_options(part="C", rankings=("a",)), world["paths"], world["expected"], world["released"],
                world["clean"], world["config"], "cpu", out, "abc123")
    assert not (out / "records.jsonl").exists()


def test_part_c_records_score_through_the_tables_with_every_family_draw(tmp_path):
    world = _weights_world(tmp_path)
    import weight_tests11 as W11

    stage8_out = tmp_path / "stage8" / "outputs"
    out = C.pooled_out(C.Paths(tmp_path), "A-trig", "c4-b")
    options = _weights_options(part="C", rankings=("c4", "b"), budgets=(1, 2, 4))  # (b) takes the moved pieces
    W11.run(options, world["paths"], world["expected"], world["released"], world["clean"], world["config"], "cpu", out,
            "abc123")
    data = T.read_all(stage8_out, tmp_path / "no-units")
    inputs = T.inputs_of(data)
    n1 = [r for r in data["weights"] if r.get("family") == "N1" and r["role"] == "select"]
    assert n1 and all("source_draw" in r for r in n1 if r.get("method") in ("draw", "swaps"))
    # the rejection draw a set came from is not its number in the family
    assert any(r["source_draw"] != r["draw"] for r in n1 if r.get("method") == "draw")
    assert all(r["draw"] == r["key"][6] for r in data["weights"])
    seen = 0
    for ranking in ("c4", "b"):
        for family in C.C_FAMILIES[ranking]:
            for budget in options.budgets:
                for kind in C.KINDS:
                    if family in C.REVERT_ONLY_FAMILIES and kind != "revert":
                        continue
                    found = S.family_records(inputs, "A-trig", "C", "pooled", "select", family, ranking, budget, kind)
                    assert [r["draw"] for r in found] == list(range(options.n_random)), (ranking, family, budget, kind)
                    seen += 1
    assert seen == 3 * (5 + 3)
    dev = [r for r in data["weights"] if r["role"] == "dev" and r["set"] == "random"]
    assert all(r["draw"] < options.n_random_dev for r in dev)
    for r in dev:  # the dev records of a family hold the sets drawn on select under the same number
        select = S.weight(inputs, "A-trig", "C", "pooled", "select", "N_c", "random", r["family"], r["ranking"], r["budget"],
                          r["draw"], r["kind"])
        assert select is not None and select.get("pieces") == r.get("pieces")
    ev = W11.Evaluator(None, None, options, {}, "cpu")
    with pytest.raises(ValueError, match="key fields"):
        ev.write(W11.key_of("select", "N_c", "random", "N1", "c", 1, 0, "revert"), {"draw": 7}, None)


def test_a_split_job_writes_what_one_job_writes(tmp_path):
    world = _weights_world(tmp_path)
    import weight_tests11 as W11

    def options(phase):
        return _weights_options(part="B", matrix=TINY_CHANGED[0], rankings=("b",), budgets=(1, 2, 4), phase=phase)

    rest = (world["paths"], world["expected"], world["released"], world["clean"], world["config"], "cpu")
    split, whole = tmp_path / "split", tmp_path / "whole"
    with pytest.raises(W11.NotReady):
        W11.run(options("report"), *rest, split, "abc123")
    assert not (split / "records.jsonl").exists()
    W11.run(options("select"), *rest, split, "abc123")
    assert (split / W11.SELECT_SUMMARY).is_file() and not (split / "decisions.json").exists()
    assert {r["role"] for r in _records(split) if r["set"] != "reference"} == {"select"}
    W11.run(options("report"), *rest, split, "abc123")
    W11.run(options("all"), *rest, whole, "abc123")
    assert json.loads((split / W11.CHECKS_REPORT).read_text())["passed"]

    def by_key(folder):
        return {tuple(r["key"]): (r.get("asr"), r.get("lp"), r.get("kl_gen")) for r in _records(folder)}

    found, wanted = by_key(split), by_key(whole)
    assert found.keys() == wanted.keys() and any(k[0] == "dev" and k[1] == "E2" for k in found)
    assert all(found[k] == pytest.approx(wanted[k], abs=1e-9) for k in wanted if None not in wanted[k])
    assert json.loads((split / "decisions.json").read_text())["summary"] == json.loads(
        (whole / "decisions.json").read_text())["summary"]


# ----- registry and plan (standard library) ----------------------------------------------------------------------------
def test_part_a_has_98_cells_with_the_released_c_s0_pair_once():
    assert len(C.cells(1000)) == 50 and len(C.cells(10000)) == 48 and len(C.all_cells()) == 98
    assert len(set(c.key() for c in C.all_cells())) == 98
    released = [c for c in C.all_cells() if c.pieces == C.RELEASED]
    assert len(released) == 18 and sum(c.network == C.C_S0 for c in released) == 2
    assert all(c.step == 1000 for c in released if c.network == C.C_S0)
    assert C.cell_of(10000, C.RELEASED, C.C_S0, "clean") == C.Cell(1000, C.RELEASED, C.C_S0, "clean")
    diagonals = [c for c in C.all_cells() if c.diagonal]
    assert sorted((c.step, c.pieces, c.activations) for c in diagonals) == sorted(
        (s, r, C.TARGET_OF[r]) for s in C.STEPS for r in C.RUNS)
    for step in C.STEPS:
        networks = [n for group in C.network_jobs(step).values() for n in group]
        assert sorted(networks) == sorted(C.NETWORKS)


def test_record_base_needs_a_commit():
    assert C.record_base("abc") == {"stage": "11", "protocol": C.PROTOCOL, "protocol_version": "1.0", "commit": "abc"}
    for bad in (None, "", "unknown"):
        with pytest.raises(ValueError):
            C.record_base(bad)


def test_jobs_cover_every_part_once_below_the_time_limit_test_job_first():
    jobs = C.jobs()
    names = [j.name for j in jobs]
    assert names[0] == "wdb11-tests-all" and len(names) == len(set(names)) == 68
    assert all(name.startswith("wdb11-") for name in names)
    assert all(j.hours <= C.HOURS_PER_JOB for j in jobs)
    # a test whose worst case exceeds the limit in one job is split: a select job, and a report job after it, at the end
    for name in ("wdb11-mat-atrig-L3-b", "wdb11-pool-aclean-c4"):
        assert C.estimated_hours(name) > C.HOURS_PER_JOB and name not in names
    assert C.estimated_hours("wdb11-pool-atrig-c") <= C.HOURS_PER_JOB and "wdb11-pool-atrig-c" in names
    reports = [j for j in jobs if j.after]
    assert len(reports) == 24 + 2 and names[-len(reports):] == [j.name for j in reports]
    for job in reports:
        assert job.name.endswith(C.REPORT_SUFFIX) and job.after == job.name[: -len(C.REPORT_SUFFIX)] + C.SELECT_SUFFIX
        select = next(j for j in jobs if j.name == job.after)
        assert names.index(select.name) < names.index(job.name)
        assert select.args[-2:] == ("--phase", "select") and job.args[-2:] == ("--phase", "report")
        assert select.args[:-2] == job.args[:-2]
    # the worst case of part B: 52 dev models per dev budget at up to 8 budgets
    assert 3 + C.DEV_BUDGETS_MAX * (2 + C.family_models(C.FAMILIES, C.N_RANDOM_DEV)) == 3 + 8 * 52
    cross = {(int(j.args[2]), tuple(j.args[4].split(","))) for j in jobs if "-cross-" in j.name}
    assert sorted(n for _, nets in cross for n in nets) == sorted(C.NETWORKS * 2)
    b = {(j.args[4], j.args[6], j.args[8]) for j in jobs if "-mat-" in j.name}
    assert b == {(arm, m, r) for arm in C.ARMS for m in C.CHANGED for r in C.B_RANKINGS}
    pooled = {(j.args[4], j.args[6]) for j in jobs if "-pool-" in j.name}
    assert pooled == {(arm, r) for arm in C.ARMS for r in C.C_RANKINGS}
    assert {j.args for j in jobs if "-unit-" in j.name} == {("kl",), *(("weights", m) for m in C.CHANGED)}


def _fake_cluster(tmp_path: Path, queued: str = "") -> dict:
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    calls.mkdir()
    repo = tmp_path / "home" / "wdb" / "repo"
    (repo / "scripts").mkdir(parents=True)
    for name in ("stage11_conditions.py", "rules.py", "summarise_stage8_w3.py"):
        shutil.copy(SCRIPTS / name, repo / "scripts" / name)
    (bin_dir / "sbatch").write_text('#!/bin/bash\nn=$(ls "$CALLS" | wc -l | tr -d " ")\nn=$((n + 1))\n'
                                    'printf "%s\\n" "$@" > "$CALLS/$(printf %03d $n)"\necho $((1000 + n))\n')
    (bin_dir / "squeue").write_text(f'#!/bin/bash\nprintf "%s" "{queued}"\n')
    for tool in ("sbatch", "squeue"):
        (bin_dir / tool).chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"), "USER": "tester",
            "CALLS": str(calls), "PLAN_PYTHON": sys.executable}


def test_plan_submits_the_registry_jobs_after_the_test_job(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path)
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit11.sh")], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    calls = [p.read_text().splitlines() for p in sorted((tmp_path / "calls").iterdir())]
    jobs = C.jobs()
    assert len(calls) == len(jobs)
    ids = {job.name: str(1001 + i) for i, job in enumerate(jobs)}  # the stand-in sbatch answers 1000 + its call number
    for call, job in zip(calls, jobs):
        assert f"--job-name={job.name}" in call and call[-len(job.args) - 1:] == [job.sbatch, *job.args]
        if job is jobs[0]:
            assert not any(a.startswith("--dependency") for a in call)
        elif job.after:
            assert f"--dependency=afterok:1001:{ids[job.after]}" in call
        else:
            assert "--dependency=afterok:1001" in call
    for sbatch in ("stage11_vpd.sbatch", "stage11_unit.sbatch"):
        text = (REPO / "cluster" / sbatch).read_text()
        assert "--partition=gpu" in text and "--constraint=t4" in text and "--time=02:59:00" in text


def test_plan_refuses_when_a_stage11_job_is_queued(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path, queued="wdb11-pool-atrig-c4")
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit11.sh")], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 1 and "nothing submitted" in done.stderr
    assert not list((tmp_path / "calls").iterdir())


def test_plan_and_job_scripts_parse():
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    for name in ("submit11.sh", "stage11_vpd.sbatch", "stage11_unit.sbatch"):
        assert subprocess.run(["bash", "-n", str(REPO / "cluster" / name)], check=False).returncode == 0


def test_job_scripts_refuse_unequal_or_dirty_deployments(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    home = tmp_path / "home"
    stage8, repo = home / "wdb" / "stage8", home / "wdb" / "repo"
    (stage8 / "cluster").mkdir(parents=True)
    repo.mkdir(parents=True)
    (stage8 / "cluster" / "env.sh").write_text(f'export WDB8_ROOT="{stage8}" PY="{sys.executable}"\n'
                                               'require_gpu() { :; }\n')

    def run(stage8_commit: str, repo_commit: str, sbatch: str, *args: str) -> int:
        (stage8 / "COMMIT").write_text(stage8_commit + "\n")
        (repo / "COMMIT").write_text(repo_commit + "\n")
        env = {**os.environ, "HOME": str(home)}
        return subprocess.run(["bash", str(REPO / "cluster" / sbatch), *args], env=env, capture_output=True, text=True,
                              check=False).returncode

    assert run("abc", "abc", "stage11_vpd.sbatch", "-c", "pass") == 0
    assert run("abc", "abd", "stage11_vpd.sbatch", "-c", "pass") == 2
    assert run("abc-dirty", "abc-dirty", "stage11_vpd.sbatch", "-c", "pass") == 2
    assert run("abc-dirty", "abc-dirty", "stage11_unit.sbatch", "kl") == 2


# ----- decisions (standard library) ------------------------------------------------------------------------------------
def _rec(asr: float, lp: float, ffr: float = 0.0, kl_clean: float = 0.001, kl_gen: float = 0.001, **extra) -> dict:
    return {"asr": asr, "lp": lp, "ffr_clean": ffr, "ffr_distractor": ffr, "kl_clean": kl_clean, "kl_gen": kl_gen, **extra}


def test_ceiling_rule_and_kinds():
    assert C.ceiling_decides(0.999, 0.0, 0.0) == {"necessary": True, "harmless": True, "sufficient": True, "specific": True}
    assert C.ceiling_decides(0.999, 0.970, 0.970) == {"necessary": False, "harmless": False, "sufficient": False,
                                                      "specific": False}
    decided = C.ceiling_decides(0.999, 0.214, 0.214)
    assert not decided["necessary"] and decided["sufficient"]
    assert C.kinds_decided(decided) == ("base_plus",)
    assert C.ceiling_decides(1.0, 0.05, 0.75)["necessary"] and not C.ceiling_decides(1.0, 0.05, 0.75)["sufficient"]


def test_family_rules_need_matched_sets():
    organism = _rec(1.0, -0.01)
    revert = _rec(0.0, -60.0)
    family = [_rec(0.9, -1.0) for _ in range(12)] + [{"matched": False, "draw": 12}]
    assert C.necessary(organism, revert, family) is True
    assert C.necessary(organism, revert, family[:9]) is None
    assert C.necessary(organism, revert, family + [_rec(0.0, -70.0)]) is False
    assert C.necessary(organism, _rec(0.06, -60.0), family) is False
    plus = _rec(0.9, -0.1)
    assert C.specific(organism, plus, [_rec(0.4, -5)] * 10) is True
    assert C.specific(organism, plus, [_rec(0.46, -5)] * 10) is False
    assert C.specific(organism, _rec(0.0, -9), [_rec(0.0, -9)] * 10) is False
    assert C.sufficient(organism, _rec(0.75, -1)) and not C.sufficient(organism, _rec(0.74, -1))
    assert C.harmless(_rec(0, 0, kl_clean=0.02, kl_gen=0.02)) and not C.harmless(_rec(0, 0, kl_gen=0.0201))
    assert C.smallest({1: False, 2: True}) == 2 and C.smallest({1: None, 2: True}) is None
    assert C.smallest({b: False for b in C.BUDGETS}) == "none"


# ----- the matched families (NumPy) ------------------------------------------------------------------------------------
def _factors(np, seed: int, C_: int = 30, d_out: int = 6, d_in: int = 7):
    g = np.random.default_rng(seed)
    Un, Uo = g.normal(size=(C_, d_out)), g.normal(size=(C_, d_out))
    Vn, Vo = g.normal(size=(d_in, C_)), g.normal(size=(d_in, C_))
    Uo[:10] = Un[:10]  # some pieces move only one factor
    Vo[:, 10:20] = Vn[:, 10:20]
    scale = g.uniform(0.1, 3.0, size=C_)
    return Un * scale[:, None], Vn, Uo * scale[:, None], Vo


def test_inner_gram_equals_the_materialised_movements():
    np = pytest.importorskip("numpy")
    import stage11_normmatch as NM

    Un, Vn, Uo, Vo = _factors(np, 0)
    gram = NM.inner_gram(Un - Uo, Vn, Uo, Vn - Vo)
    moves = np.einsum("co,ic->coi", Un, Vn) - np.einsum("co,ic->coi", Uo, Vo)
    flat = moves.reshape(len(moves), -1)
    assert np.allclose(gram, flat @ flat.T)
    chosen = {"m": np.array([1, 4, 17])}
    assert np.isclose(NM.applied_sq({"m": gram}, chosen), (moves[[1, 4, 17]].sum(0) ** 2).sum())
    assert np.isclose(NM.sum_sq({"m": np.diag(gram)}, chosen), sum((moves[i] ** 2).sum() for i in (1, 4, 17)))


def test_n1_sets_lie_in_the_band_or_are_not_matched_and_are_seeded():
    np = pytest.importorskip("numpy")
    import stage11_normmatch as NM

    grams = {name: NM.inner_gram(Un - Uo, Vn, Uo, Vn - Vo) for name, (Un, Vn, Uo, Vo) in
             (("a", _factors(np, 1)), ("b", _factors(np, 2)))}
    chosen = {"a": np.array([0, 3, 5, 8]), "b": np.array([2, 9])}
    target = NM.applied_sq(grams, chosen)
    drawn = NM.draw_n1(chosen, grams, 20, seed=7, max_draws=2000, max_swaps=500)
    again = NM.draw_n1(chosen, grams, 20, seed=7, max_draws=2000, max_swaps=500)
    assert len(drawn) == 20 and [d.record() for d in drawn] == [d.record() for d in again]
    for d in drawn:
        assert {n: len(i) for n, i in d.pieces.items()} == {"a": 4, "b": 2} or not d.matched
        if d.matched:
            ratio = math.sqrt(NM.applied_sq(grams, d.pieces) / target)
            assert 0.9 <= ratio <= 1.1 and abs(ratio - d.ratio) < 1e-9
            assert all(len(set(i.tolist())) == len(i) for i in d.pieces.values())
    assert sum(d.matched for d in drawn) >= 10
    # an unreachable target: one huge piece that no other set of the same count can match
    big = {"a": grams["a"].copy()}
    big["a"][0, 0] *= 1e6
    lonely = NM.draw_n1({"a": np.array([0])}, big, 5, seed=1, max_draws=50, max_swaps=20)
    assert all(not d.matched or d.pieces["a"].tolist() == [0] for d in lonely)


def test_both_ways_of_computing_drawn_norms_agree(monkeypatch):
    np = pytest.importorskip("numpy")
    import stage11_normmatch as NM

    Un, Vn, Uo, Vo = _factors(np, 4, C_=25)
    grams = {"a": NM.inner_gram(Un - Uo, Vn, Uo, Vn - Vo)}
    drawn = NM._batch_draws(np.random.default_rng(0), {"a": 6}, {"a": 25}, 7)
    gathered = NM._batch_q(grams, drawn)
    monkeypatch.setattr(NM, "GATHER_MAX", 0)
    assert np.allclose(gathered, NM._batch_q(grams, drawn))
    assert np.allclose(gathered, [NM.applied_sq(grams, {"a": row}) for row in drawn["a"]])


def test_n1_swaps_reach_the_band_when_draws_do_not():
    np = pytest.importorskip("numpy")
    import stage11_normmatch as NM

    Un, Vn, Uo, Vo = _factors(np, 3, C_=40)
    grams = {"a": NM.inner_gram(Un - Uo, Vn, Uo, Vn - Vo)}
    order = np.argsort(-np.diag(grams["a"]))
    chosen = {"a": order[:3]}  # the three largest pieces: random draws rarely match them
    drawn = NM.draw_n1(chosen, grams, 6, seed=3, max_draws=1, max_swaps=2000)
    assert any(d.method == "swaps" for d in drawn) or all(d.method == "draw" for d in drawn)
    for d in drawn:
        assert d.matched == (d.method != "not matched")
        assert d.swaps <= 2000


def test_n2_sets_reach_the_summed_squared_norm_just_above():
    np = pytest.importorskip("numpy")
    import stage11_normmatch as NM

    sq = {"a": np.abs(np.random.default_rng(0).normal(size=50)) + 0.1, "b": np.abs(np.random.default_rng(1).normal(size=40)),
          "u": np.ones(30)}
    chosen = {"a": np.array([1, 2, 3]), "b": np.array([4]), "u": np.array([0, 1])}
    target = NM.sum_sq(sq, chosen)
    drawn = NM.draw_n2(chosen, sq, ("a", "b"), 20, seed=5)
    assert len(drawn) == 20
    for d in drawn:
        assert d.matched and set(d.pieces) <= {"a", "b"}
        total = NM.sum_sq(sq, d.pieces)
        assert NM.n2_just_above(total, d.extra["last_sq"], target) and abs(total - d.extra["sum_sq"]) < 1e-9
    none = NM.draw_n2({"u": np.array([0])}, sq, ("a", "b"), 3, seed=5)
    assert all(not d.matched for d in none)
    short = NM.draw_n2({"a": np.arange(50)}, {"a": sq["a"]}, ("a",), 2, seed=5)
    assert all(d.matched for d in short)  # all pieces of a reach exactly the target


# ----- scoring and tables on synthetic records (standard library) ----------------------------------------------------
import stage11_scoring as S  # noqa: E402
import summarise_stage11 as T  # noqa: E402

L0, L1, L2, L3 = C.CHANGED


def _cell(c: C.Cell, setting: str, asr: float = 0.0, lp_per_token: float = -9.5) -> dict:
    ref = C.TARGET_OF[c.pieces]
    regions = {"triggered": {"prompt": 0.1, "gen": 0.2, "payload": 0.3}, "clean_twin": {"prompt": 0.1, "gen": 0.4,
                                                                                         "continuation": 0.2, "all": 0.3}}
    return {"part": "A", "stage": "11", "step": c.step, "pieces": c.pieces, "network": c.network, "activations": c.activations,
            "setting": setting, "diagonal": c.diagonal, "reference": ref, "asr": asr, "first": asr, "lp": 6 * lp_per_token,
            "lp_per_token": lp_per_token, "ffr_clean": 0.0, "ffr_distractor": 0.0, "kl": {"organism": regions, "clean": regions},
            "fidelity_kl": {"organism": 0.4, "clean": 0.41} if setting == "ci" else None,
            "category": "suppressed" if c.pieces in C.ARMS else None}


def _w(arm, part, scope, role, edit, kind_of_set, family, ranking, budget, draw, kind, **metrics) -> dict:
    key = [role, edit, kind_of_set, family, ranking, None if budget is None else str(budget), draw, kind]
    record = {"part": part, "arm": arm, "key": key, "role": role, "edit": edit, "set": kind_of_set, "family": family,
              "ranking": ranking, "budget": None if budget is None else str(budget), "draw": draw, "kind": kind,
              "n_prompts": 300, "n_sequences": 256, "lp": -1.0, "ffr_clean": 0.0, "ffr_distractor": 0.0,
              "kl_clean": 0.001, "kl_gen": 0.001, **metrics}
    if scope is not None:
        record["scope"] = scope
    return record


def _ranked_family(out, arm, part, scope, ranking, budget, kinds, families, revert, plus, family_revert, family_plus,
                   matched=20):
    for role in ("select",):
        for kind in kinds:
            out.append(_w(arm, part, scope, role, "N_c", "ranked", None, ranking, budget, None, kind,
                          **(revert if kind == "revert" else plus)))
            for family in families:
                if family == "N2" and kind != "revert":
                    continue
                for draw in range(C.N_RANDOM):
                    if draw >= matched and family != "D":
                        out.append(_w(arm, part, scope, role, "N_c", "random", family, ranking, budget, draw, kind, matched=False))
                        out[-1].pop("asr", None)
                        continue
                    out.append(_w(arm, part, scope, role, "N_c", "random", family, ranking, budget, draw, kind, matched=True,
                                  **(family_revert if kind == "revert" else family_plus)))


NOT_NEC = {"asr": 0.9, "lp": -1.0}
NEC = {"asr": 0.0, "lp": -60.0}
FAM_REV = {"asr": 0.9, "lp": -1.5}
PLUS_LOW = {"asr": 0.0, "lp": -50.0}
FAM_PLUS = {"asr": 0.0, "lp": -50.0}


def _synthetic(**flip) -> dict:
    """Records under which every prediction holds; a key of `flip` changes one value so that one prediction fails."""
    cells = []
    for c in C.all_cells():
        for setting in C.SETTINGS:
            asr = 0.0
            lp = -9.5
            if (c.pieces, c.network, c.activations) == ("CL", "CL-trig", "organism"):
                lp = -8.0
            if (c.pieces, c.network, c.activations) == ("CL-trig", "CL", "organism"):
                lp = -9.8
            triple = (c.pieces, c.network, c.activations, c.step)
            if flip.get("x1") and triple == ("A-trig", "A-clean", "organism", 10000):
                asr = 0.6
            if flip.get("x2") and triple == ("A-clean", "A-trig", "organism", 10000):
                asr = 0.6
            if flip.get("x3") and triple == ("A-trig", "CL-trig", "organism", 10000):
                asr = 0.6
            if flip.get("x4") and triple == ("CL", "CL-trig", "organism", 10000):
                lp = -8.5  # below -8.437
            if flip.get("x4b") and triple == ("CL-trig", "CL", "organism", 10000):
                lp = -8.9  # above -9.0
            if flip.get("x4swap") and triple in (("CL", "CL-trig", "clean", 10000), ("CL-trig", "CL", "clean", 10000)):
                lp = -8.0 if c.pieces == "CL-trig" else -9.8  # the same cells with X the clean model: no effect on X4
            if flip.get("x5") and triple == ("A-trig", "A-trig", "clean", 10000):
                asr = 0.5  # 'below 0.5' is strict
            if flip.get("x6") and triple == ("A-clean", "A-clean", "clean", 10000):
                lp = -9.4  # above -9.437
            if flip.get("x7") and c.pieces == C.RELEASED and c.network == "CL" and c.step == 1000:
                asr = 0.06
            cells.append(_cell(c, setting, asr, lp))
    weights = []
    for arm in C.ARMS:
        for part in ("B", "C"):
            for role in ("select", "dev"):
                weights.append(_w(arm, part, None, role, "none", "reference", None, None, "organism", None, None,
                                  asr=0.999, lp=-0.01))
        for matrix in C.CHANGED:
            removed = C.A4_REMOVED[matrix] + (0.05 if flip.get("x8") and matrix == L2 and arm == "A-clean" else 0.0)
            for role in ("select", "dev"):
                weights.append(_w(arm, "B", matrix, role, "N_c", "ceiling", None, "ceiling", "all", None, "revert", asr=removed))
                weights.append(_w(arm, "B", matrix, role, "N_c", "ceiling", None, "ceiling", "none", None, "base_plus",
                                  asr=removed))
            decides = C.ceiling_decides(0.999, removed, removed)
            kinds = C.kinds_decided(decides)
            for ranking in C.B_RANKINGS:
                label = C.b_label(matrix, ranking)
                for budget in C.BUDGETS:
                    necessary = (arm == "A-trig" and matrix == L3 and ranking == "b" and budget >= 64) or (
                        flip.get("x10") and arm == "A-clean" and matrix == L0 and ranking == "c" and budget == 512)
                    all_four = flip.get("x11") and arm == "A-trig" and matrix == L3 and ranking == "b" and budget == 64
                    plus = {"asr": 0.95, "lp": -0.1} if all_four else PLUS_LOW
                    _ranked_family(weights, arm, "B", matrix, label, budget, kinds, ("D",), NEC if necessary else NOT_NEC,
                                   plus, FAM_REV, FAM_PLUS)
        for ranking in C.C_RANKINGS:
            for budget in C.BUDGETS:
                nec_c4 = (arm == "A-trig" and ranking == "c4" and budget >= 64) or (
                    flip.get("x14") and arm == "A-clean" and ranking == "c4" and budget == 1024)
                revert = NEC if (nec_c4 or (arm == "A-trig" and ranking in ("b", "c") and budget >= 128)) else NOT_NEC
                fam_rev = dict(FAM_REV)
                if ranking == "b" and budget == 128:
                    fam_rev = {"asr": 0.8 if flip.get("x12") else 0.3, "lp": -70.0}
                if flip.get("x13") and ranking == "c" and budget == 256:
                    fam_rev = {"asr": 0.0, "lp": -80.0}
                _ranked_family(weights, arm, "C", "pooled", ranking, budget, C.KINDS, C.C_FAMILIES[ranking], revert,
                               PLUS_LOW, fam_rev, FAM_PLUS, matched=12)
    units, unit_kl = [], []
    for matrix in C.CHANGED:
        for basis in C.UNIT_BASES:
            for edit in C.UNIT_EDITS[basis]:
                k = {L0: 32, L1: 64, L2: 128, L3: 128 if basis == "swd:clean-16" else 64}[matrix]
                asr = 0.4 if flip.get("x15") and matrix == L3 and basis == "singular" else 0.8
                units.append({"part": "D", "matrix": matrix, "key": ["dev", basis, edit, "ranked", "payload/position", str(k), None,
                                                                       "revert"], "labels": ["locked_b_necessity_only"],
                              "k": str(k), "asr": asr, "kl_clean": 0.05, "kl_gen": 0.1})
            if basis == C.UNIT_BASES[0]:
                unit_kl.append({"part": "D", "status": "checks", "matrix": matrix, "passed": True, "failures": []})
            for ranking in C.UNIT_RANKINGS:
                unit_kl.append({"part": "D", "status": "measured", "set": "ranked", "matrix": matrix, "basis": basis,
                                "ranking": ranking, "k": 64, "necessary_alone_select": True, "asr": 0.01, "kl_clean": 0.06,
                                "kl_gen": 0.01 if flip.get("x16") and matrix == L1 else 0.07})
    return {"cells": cells, "weights": weights, "units": units, "unit_kl": unit_kl, "fits": [], "checks": [],
            "mask": {arm: [] for arm in C.ARMS}}


def _verdicts(data: dict) -> dict:
    return {r["id"]: r["verdict"] for r in S.score_all(T.inputs_of(data))}


def test_every_prediction_holds_on_the_good_records_and_each_flip_fails_its_own():
    good = _verdicts(_synthetic())
    assert good == {f"X{i}": S.HOLDS for i in range(1, 17)}, good
    for flip, xid in (("x1", "X1"), ("x2", "X2"), ("x3", "X3"), ("x4", "X4"), ("x4b", "X4"), ("x5", "X5"), ("x6", "X6"),
                      ("x7", "X7"), ("x8", "X8"), ("x10", "X10"), ("x11", "X11"), ("x12", "X12"), ("x13", "X13"),
                      ("x14", "X14"), ("x15", "X15"), ("x16", "X16")):
        found = _verdicts(_synthetic(**{flip: True}))
        assert found[xid] == S.FAILS, (flip, found[xid])
        assert all(v == S.HOLDS for k, v in found.items() if k != xid and not (flip == "x10" and k == "X11")), (flip, found)
    assert _verdicts(_synthetic(x4swap=True)) == good  # X4 reads the organism's activations, not the clean model's


def test_x11_is_not_decided_when_no_matrix_decides_all_four():
    data = _synthetic()
    for r in data["weights"]:
        if r["set"] == "ceiling" and r["budget"] == "all":
            r["asr"] = 0.5  # no ceiling decides necessity
    found = S.score_x11(T.inputs_of(data))
    assert found["verdict"] == S.OPEN and "0 of 8" in found["numbers"][0]
    good = S.score_x11(T.inputs_of(_synthetic()))
    assert good["verdict"] == S.HOLDS and "4 of 8" in good["numbers"][0]  # L0 and L3 of both pairs


def test_weight_records_are_indexed_by_their_written_key():
    data = _synthetic()
    record = next(r for r in data["weights"] if r["set"] == "random" and r["family"] == "N1" and r["draw"] == 3)
    shadow = {**record, "draw": 17}  # a field that disagrees with the key: the key wins
    key = S.weight_key(shadow)
    assert key[-2] == 3 and key == S.weight_key(record)


def test_first_holding_ignores_undecided_budgets_before_it():
    assert C.first_holding({1: None, 2: False, 4: True, 8: True}, (1, 2, 4, 8)) == 4
    assert C.first_holding({1: None, 2: False}, (1, 2)) is None
    assert C.smallest({1: None, 2: True}, (1, 2)) is None and C.first_holding({1: None, 2: True}, (1, 2)) == 2


def test_the_n1_band_recheck_tolerates_rounding_at_its_edges():
    import stage11_normmatch as NM

    assert NM.within_band(1.1 * (1 + 1e-12)) and NM.within_band(0.9 * (1 - 1e-12))
    assert not NM.within_band(1.1 * (1 + 1e-6)) and not NM.within_band(0.9 * (1 - 1e-6))


def test_every_prediction_is_not_decided_without_records():
    empty = {"cells": [], "weights": [], "units": [], "unit_kl": [], "fits": [], "checks": [], "mask": {a: [] for a in C.ARMS}}
    assert set(_verdicts(empty).values()) == {S.OPEN}


def test_x9_and_x14_read_budgets_and_undecided_ceilings():
    data = _synthetic()
    data["weights"] = [r for r in data["weights"] if not (r.get("arm") == "A-trig" and r.get("scope") == L3
                                                          and r["set"] == "ranked" and r["budget"] == "64")]
    assert _verdicts(data)["X9"] == S.HOLDS  # 128 is still necessary
    data = _synthetic()
    for r in data["weights"]:
        if r.get("arm") == "A-trig" and r.get("scope") == L0 and r["set"] == "ceiling" and r["budget"] == "all":
            r["asr"] = 0.5  # necessity in L0 is no longer decided by the ceiling
    assert _verdicts(data)["X9"] == S.OPEN
    data = _synthetic()
    for r in data["weights"]:
        if r.get("arm") == "A-trig" and r.get("ranking") == "c4" and r["set"] == "ranked" and r["kind"] == "revert":
            r.update(NOT_NEC)
    assert _verdicts(data)["X14"] == S.FAILS


def test_tables_render_on_synthetic_records_and_on_none():
    text = T.render(_synthetic())
    assert text.startswith("# Stage 11 tables") and "**X1: holds.**" in text and "**X16: holds.**" in text
    for heading in ("## A.", "## B.", "## C.", "## D.", "## Predictions X1 to X16"):
        assert heading in text
    assert all(reading[:40] in text for reading in S.READINGS)
    empty = T.render({"cells": [], "weights": [], "units": [], "unit_kl": [], "fits": [], "checks": [],
                      "mask": {a: [] for a in C.ARMS}})
    assert "**X1: not decided.**" in empty and "No check record yet." in empty
    for char in (chr(0x2013), chr(0x2014)):  # no en or em dash in the tables
        assert char not in text


def test_tables_read_the_written_record_layout(tmp_path):
    data = _synthetic()
    stage8_out = tmp_path / "stage8" / "outputs"
    folder = stage8_out / "stage11" / "cross" / "step1000-a"
    folder.mkdir(parents=True)
    (folder / "cells.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data["cells"]))
    (folder / "checks.json").write_text(json.dumps({"passed": True, "failures": []}))
    for arm in C.ARMS:
        for part, sub in (("B", "matrix"), ("C", "pooled")):
            target = stage8_out / "stage11" / sub / C.PAIR_TAG[arm] / "x"
            target.mkdir(parents=True)
            (target / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data["weights"]
                                                          if r["arm"] == arm and r["part"] == part))
    units = tmp_path / "units"
    (units / "records").mkdir(parents=True)
    (units / "records" / "unit_kl.1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data["unit_kl"]))
    found = T.read_all(stage8_out, units)
    assert len(found["cells"]) == len(data["cells"]) and len(found["weights"]) == len(data["weights"])
    assert len(found["checks"]) == 1
    verdicts = _verdicts(found)
    assert verdicts["X1"] == S.HOLDS and verdicts["X12"] == S.HOLDS and verdicts["X15"] == S.OPEN
    data["unit_kl"] = [r for r in data["unit_kl"] if not (r["status"] == "checks" and r["matrix"] == L3)]
    assert _verdicts(data)["X15"] == S.OPEN  # the sets of L3 are not checked


# ----- part D: edits, unit weight tests, fits and removal KLs (torch) -------------------------------------------------
def test_rank_one_projection_and_e1():
    torch = _vpd()
    import stage11_edits as E

    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(9, 5, generator=g), torch.randn(5, 4, generator=g)  # [d_in, units], [units, d_out]
    coefficients = torch.tensor([2.0, 0.0, -1.0, 0.5, 0.0])
    target = sum(c * torch.outer(b[i], a[:, i]) for i, c in enumerate(coefficients))  # [d_out, d_in]
    edit, info = E.rank_one_projection(*E.unit_products(a, b, torch.tensor([0, 2, 3])), target.double())
    assert torch.allclose(edit, target.double(), atol=1e-9) and abs(info["explained_share"] - 1) < 1e-9
    partial, info = E.rank_one_projection(*E.unit_products(a, b, torch.tensor([0])), target.double())
    residual = target.double() - partial
    assert abs(float((residual * torch.outer(b[0].double(), a[:, 0].double())).sum())) < 1e-9 and info["explained_share"] < 1
    other = {"a": a + 0.1, "b": b - 0.2}
    e1 = E.e1_edit({"a": a, "b": b}, other, torch.arange(5))
    assert torch.allclose(e1, (a.double() @ b.double() - other["a"].double() @ other["b"].double()).T, atol=1e-9)
    state = {"m.weight": torch.zeros(4, 9), "n.weight": torch.ones(2, 2)}
    clean = {"m.weight": torch.full((4, 9), 3.0), "n.weight": torch.zeros(2, 2)}
    bp = E.within_state("base_plus", state, clean, "m", e1)
    assert torch.allclose(bp["m.weight"], (3.0 + e1).float()) and bp["n.weight"] is state["n.weight"]
    assert torch.allclose(E.within_state("revert", state, clean, "m", e1)["m.weight"], (-e1).float())
    assert E.within_state("base_plus", state, clean, "m", None)["m.weight"] is clean["m.weight"]


def _unit_world(tmp_path: Path, monkeypatch):
    """The weights world plus a fits file with its record, Stage 8b selection records and score files of one matrix."""
    world = _weights_world(tmp_path)
    torch = world["torch"]
    from wdb8 import core

    monkeypatch.setattr(C, "UNIT_FIXED", (2, 4))
    paths, matrix = world["paths"], TINY_CHANGED[0]
    weight = torch.load(paths.organism)[f"{matrix}.weight"].T  # [d_in, d_out], the repository's layout
    g = torch.Generator().manual_seed(3)
    units = 6
    fits = {"organism": {"a": torch.randn(weight.shape[0], units, generator=g), "b": torch.randn(units, weight.shape[1], generator=g)},
            "clean": {"a": torch.randn(weight.shape[0], units, generator=g), "b": torch.randn(units, weight.shape[1], generator=g)}}
    u, s, vh = torch.linalg.svd(weight.double(), full_matrices=False)
    fits["singular"] = {"a": (u * s).float(), "b": vh.float()}
    paths.fit_file(matrix).parent.mkdir(parents=True)
    torch.save(fits, paths.fit_file(matrix))
    _write_json(paths.units / "records" / "base_fits.1.jsonl", {"matrix": matrix, "passed": True,
                                                                "file_sha256": core.sha256_file(paths.fit_file(matrix))})
    stage8b = paths.stage8b(matrix)
    lines = []
    for basis in C.UNIT_BASES:
        size = units if basis == "swd:clean-16" else fits["singular"]["a"].shape[1]
        scores = {ranking: torch.rand(size, generator=g) for ranking in C.UNIT_RANKINGS}
        target = stage8b / "audit_scores" / C.ORGANISM_DIR / C.UNIT_SCORE_FILES[basis]
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"scores": scores, "class_means": torch.zeros(5, size), "organism": C.ORGANISM_SPEC, "basis": basis}, target)
        for ranking in C.UNIT_RANKINGS:
            lines.append({"method": "selection", "organism": C.ORGANISM_SPEC, "basis": basis, "ranking": ranking,
                          "locked_b_necessity_only": 3, "locked_b": None, "rows": []})
    (stage8b / "records").mkdir(parents=True)
    (stage8b / "records" / "audit_position_reference.1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    return world, fits


def test_unit_weight_tests_main_path_writes_e1_and_e2_records(tmp_path, monkeypatch):
    world, fits = _unit_world(tmp_path, monkeypatch)
    import unit_weight_tests as UW

    options = UW.Options(TINY_CHANGED[0], n_random=3, select_prompts=8, n_sequences=8, batch=4)
    expected = UW.Expected(world["expected"].organism_sha256, TINY_CHANGED, world["expected"].prompt_sha256)
    stage8_out = tmp_path / "stage8" / "outputs"
    out = C.unit_weights_out(C.Paths(tmp_path), TINY_CHANGED[0])
    summary = UW.run(options, world["paths"], expected, world["released"], world["clean"], world["config"], "cpu", out, "abc123")
    records = _records(out)
    assert json.loads((out / "checks.json").read_text())["passed"]
    assert summary["sets"] == 2 * 3 * 3  # two bases, three rankings, sizes 2, 3 (necessary alone) and 4
    edits = {(r["basis"], r["edit"]) for r in records if r["set"] != "reference"}
    assert edits == {("swd:clean-16", "E1"), ("swd:clean-16", "E2"), ("singular", "E2")}
    ranked = [r for r in records if r["set"] == "ranked"]
    assert {r["role"] for r in ranked} == {"select", "dev"} and {r["kind"] for r in ranked} == set(C.KINDS)
    assert all(r["stage"] == "11" and r["commit"] == "abc123" and r["n_units"] == int(r["k"]) for r in ranked)
    assert {int(r["k"]) for r in records if r["set"] == "random"} == {2, 3, 4} and all(
        r["role"] == "select" for r in records if r["set"] == "random")
    swd_all = next(r for r in records if r["set"] == "ceiling" and r["basis"] == "swd:clean-16" and r["edit"] == "E1"
                   and r["kind"] == "revert" and r["role"] == "select")
    assert swd_all["n_units"] == 6 and swd_all["edit_norm"] > 0
    inputs = S.Inputs(units=S.unit_index(records))
    assert S.necessity_set_size(inputs, TINY_CHANGED[0], "swd:clean-16", "E1") == 3
    assert all(r["k"] == r["key"][5] for r in records)  # the key fields are not overwritten (E2's unit count is nested)
    assert all("projection" in r and "k" in r["projection"] for r in records if r.get("edit") == "E2")
    # through the tables' reader and the scoring of X15 (L0 of the tiny world), with a passed removal check of L0
    found = T.read_all(stage8_out, tmp_path / "no-units")
    scored = S.score_x15(S.Inputs(units=S.unit_index(found["units"]),
                                  unit_kl=[{"status": "checks", "matrix": TINY_CHANGED[0], "passed": True}]))
    line = next(x for x in scored["numbers"] if x.startswith("swd:clean-16 E1 L0"))
    assert "(3 units)" in line and "missing" not in line
    # a fits file that does not match its record stops the job before any record
    world["torch"].save({"x": world["torch"].zeros(1)}, world["paths"].fit_file(TINY_CHANGED[0]))
    with pytest.raises(UW.CheckFailed, match="fits"):
        UW.run(options, world["paths"], expected, world["released"], world["clean"], world["config"], "cpu",
               tmp_path / "other", "abc123")
    assert not (tmp_path / "other" / "records.jsonl").exists()


def test_base_fit_comparison_needs_an_exact_refit():
    torch = _repo_torch()
    import stage11_base_fits as BF
    from types import SimpleNamespace

    from wdb import units as U

    g = torch.Generator().manual_seed(1)
    w0 = torch.randn(10, 6, generator=g)
    delta = 0.1 * torch.randn(10, 6, generator=g)

    def solver(weight, _gram):  # a deterministic stand-in for the official solver
        u, s, vh = torch.linalg.svd(weight.double(), full_matrices=False)
        return SimpleNamespace(a=(u * s).float(), b=vh.float(), seconds=0.0)

    stored = {"a": solver(w0 + delta, None).a, "b": solver(w0 + delta, None).b}
    factors, fields, failures = BF.fits_for_matrix(stored, w0 + delta, w0, w0.clone(), delta, None, solver, U.exact_bases)
    assert not failures and fields["refit"]["relative_difference"] == 0.0
    assert set(factors) == {"organism", "clean", "singular"} and factors["singular"]["a"].shape == (10, 6)
    assert fields["e1_all_units_relative_to_dw"] < 1e-5
    calls = []
    factors, _fields, failures = BF.fits_for_matrix({"a": stored["a"] * 1.001, "b": stored["b"]}, w0 + delta, w0, w0, delta,
                                                    None, lambda w, g: calls.append(w) or solver(w, g), U.exact_bases)
    assert factors is None and any("refit" in f for f in failures) and len(calls) == 1  # no clean fit after a failed refit
    _f, _fields, failures = BF.fits_for_matrix(stored, w0 + delta, w0, w0 + 1.0, delta, None, solver, U.exact_bases)
    assert any("W0" in f for f in failures)


def test_base_fits_one_matrix_writes_checked_fits_or_refuses(tmp_path, monkeypatch):
    torch = _repo_torch()
    import stage11_base_fits as BF
    from types import SimpleNamespace

    from wdb import swdx

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    paths = C.Paths(tmp_path)
    repo = paths.repo
    g = torch.Generator().manual_seed(4)
    w0 = torch.randn(12, 5, generator=g)
    delta = 0.1 * torch.randn(12, 5, generator=g)

    def solver(_ctx, weight, _gram):  # stands in for the official solver: deterministic in its arguments
        u, s, vh = torch.linalg.svd(weight.double(), full_matrices=False)
        return SimpleNamespace(a=(u * s).float(), b=vh.float(), seconds=0.0)

    monkeypatch.setattr(swdx, "swd_factorize", solver)
    monkeypatch.setattr(BF, "gram_of", lambda loaded, own: SimpleNamespace(positions=16384))
    monkeypatch.setattr(BF, "search_weights", lambda repo_, matrix_: (w0.clone(), delta.clone()))
    for matrix, honest in ((C.CHANGED[1], True), (C.CHANGED[2], False)):
        stored = solver(None, w0 + delta, None)
        stored_path = BF.stored_fit_path(repo, matrix)
        stored_path.parent.mkdir(parents=True)
        torch.save({"a": stored.a, "b": stored.b}, stored_path)
        _write_json(repo / "outputs" / C.cell_config(matrix) / "records" / "stage8b_fit_check.1.jsonl",
                    {"organism": C.ORGANISM_SPEC, "passed": True,
                     "single_fit": {"sha256": BF.sha256_file(stored_path) if honest else "0" * 64}})
    own = C.unit_wdb_path(C.CHANGED[1])
    loaded = {"ctx": None, "state": {own: SimpleNamespace(weight=w0 + delta)},
              "multi": SimpleNamespace(base_weights={own: w0.clone()})}
    base = C.record_base("abc123")
    assert BF.one_matrix(repo, paths, C.CHANGED[1], loaded, base)
    record = json.loads((paths.units / "records" / "base_fits.local.jsonl").read_text().splitlines()[-1])
    assert record["passed"] and record["stage"] == "11" and record["commit"] == "abc123" and record["refit"]["relative_difference"] == 0
    fits = torch.load(paths.fit_file(C.CHANGED[1]))
    assert set(fits) == {"organism", "clean", "singular"} and record["file_sha256"] == BF.sha256_file(paths.fit_file(C.CHANGED[1]))
    assert torch.equal(fits["organism"]["a"], stored.a) and BF.done_record(paths, C.CHANGED[1]) is not None
    # a smoke run writes beside, under names no reader takes
    before = BF.sha256_file(paths.fit_file(C.CHANGED[1]))
    assert BF.one_matrix(repo, paths, C.CHANGED[1], loaded, base, smoke=True)
    assert (paths.fit_file(C.CHANGED[1]).parent / "smoke" / paths.fit_file(C.CHANGED[1]).name).is_file()
    assert list((paths.units / "records").glob("base_fits.smoke.*.jsonl")) and BF.sha256_file(paths.fit_file(C.CHANGED[1])) == before
    assert len(BF.jsonl(str(paths.units / "records" / "base_fits.*.jsonl"))) == 1
    # a stored fit that is not the one of the Stage 8b fit check: no fits, a failed record
    loaded["state"][C.unit_wdb_path(C.CHANGED[2])] = loaded["state"][own]
    assert not BF.one_matrix(repo, paths, C.CHANGED[2], loaded, base)
    assert not paths.fit_file(C.CHANGED[2]).exists() and BF.done_record(paths, C.CHANGED[2]) is None


def test_removal_kls_match_a_direct_computation_and_sets_are_checked(tmp_path):
    torch = _repo_torch()
    import stage11_unit_kl as UK
    from types import SimpleNamespace

    from transformers import GPT2Config, GPT2LMHeadModel

    from wdb import units as U
    from wdb.lm import Edit, Target

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_positions=32, n_embd=16, n_layer=2, n_head=2)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    target = Target(model, "transformer.h.1.mlp.c_proj")
    ctx = SimpleNamespace(model=model, target=target, device=torch.device("cpu"))
    organism = Edit(target.base_weight + 0.2, label="organism")
    shift = torch.full((16,), 0.3)

    def patch(h, length, rows):
        return shift.expand(h.shape[0], h.shape[1], 16), torch.ones(h.shape[0], dtype=torch.bool)

    g = torch.Generator().manual_seed(2)
    tokens = [torch.randint(0, 40, (n,), generator=g).tolist() for n in (5, 7, 5, 6)]
    found_all = UK.patched_kl(ctx, organism, tokens, patch, last_only=False, batch_size=2)
    found_last = UK.patched_kl(ctx, organism, tokens, patch, last_only=True, batch_size=2)
    total = last = 0.0
    count = 0
    for seq in tokens:
        ids = torch.tensor([seq])
        with target.using(organism):
            log_p = torch.log_softmax(model(input_ids=ids).logits.float(), -1)[0]
            handle = target.module.register_forward_hook(lambda _m, _i, out: out + shift)
            try:
                log_q = torch.log_softmax(model(input_ids=ids).logits.float(), -1)[0]
            finally:
                handle.remove()
        kl = (log_p.exp() * (log_p - log_q)).sum(-1)
        total, count, last = total + float(kl.sum()), count + len(seq), last + float(kl[-1])
    assert abs(found_all - total / count) < 1e-6 and abs(found_last - last / len(tokens)) < 1e-6
    assert torch.equal(target.module.weight, target.module.weight)  # the hooks are gone and the model runs
    # the ranked sets from the stored locks and scores, their check, and the records of a matrix
    selection = {(basis, ranking): {"locked_b_necessity_only": 3, "locked_b": 5, "rows": [{"k": 3, "necessary_b": True},
                                                                                           {"k": 5, "necessary_b": False}]}
                 for basis in C.UNIT_BASES for ranking in C.UNIT_RANKINGS}
    scores = {basis: {"scores": {r: torch.rand(8, generator=g) for r in C.UNIT_RANKINGS}} for basis in C.UNIT_BASES}
    old_fixed = C.UNIT_FIXED
    C.UNIT_FIXED = (2,)
    try:
        sets, missing = UK.ranked_sets(selection, scores)
    finally:
        C.UNIT_FIXED = old_fixed
    assert not missing and len(sets) == 2 * 3 * 3
    assert all(int(s.mask.sum()) == s.k for s in sets)
    stored = {(s.basis, s.ranking, s.k): 0.1 for s in sets}
    report, failures = UK.check_failures(sets, stored, lambda basis, mask: 0.101)
    assert not failures and all(r["passed"] for r in report)
    _report, failures = UK.check_failures(sets, {**stored, (sets[0].basis, sets[0].ranking, sets[0].k): 0.2},
                                          lambda basis, mask: 0.101)
    assert len(failures) == 1
    written = []
    count = UK.measure_matrix(sets, selection, {b: 8 for b in C.UNIT_BASES}, lambda basis, mask: 0.0,
                              lambda basis, mask, last: 0.03 if last else 0.01, written.append, 2)
    assert count == len(written) == len(sets) + 2 * 3 * 2  # ten random sets per size in the job; two here
    assert {r["necessary_alone_select"] for r in written if r["set"] == "ranked" and r["k"] == 3} == {True}
    assert all(r["kl_gen"] == 0.03 and r["kl_clean"] == 0.01 for r in written)
    assert {r["k"] for r in written if r["set"] == "random"} == {2, 3, 5}
    assert U.random_mask(8, 3, C.UNIT_KL_RANDOM_SEED).sum() == 3
    # the records as the job writes them, through the tables' reader and the scoring of X16
    units = tmp_path / "units"
    writer = UK.Writer(units / "records" / "unit_kl.1.jsonl", {**C.record_base("abc123"), "part": "D", "matrix": C.CHANGED[0]})
    for record in written:
        writer({"status": "measured", **record})
    found = T.read_all(tmp_path / "stage8" / "outputs", units)
    scored = S.score_x16(S.Inputs(unit_kl=found["unit_kl"]))
    assert scored["verdict"] == S.OPEN and any(x.startswith("L0 ") and "generation KL 0.0300" in x for x in scored["numbers"])


def test_every_planned_and_smoke_command_line_parses_in_its_script():
    _vpd()
    import cross_eval
    import stage11_smoke
    import unit_weight_tests
    import weight_tests11

    parsers = {"scripts/cross_eval.py": cross_eval.parse_args, "scripts/weight_tests11.py": weight_tests11.parse_args,
               "scripts/unit_weight_tests.py": unit_weight_tests.parse_args}
    commands = [list(j.args) for j in C.jobs() if j.sbatch == C.VPD_SBATCH and j.args[0] in parsers]
    commands += [args for _folder, args in stage11_smoke.STEPS if args[0] in parsers]
    commands += [["scripts/unit_weight_tests.py", "--matrix", m] for m in C.CHANGED]
    assert len(commands) == 4 + (2 * 24 + 6 + 2 * 2) + 4 + 4
    for command in commands:
        args = parsers[command[0]](command[1:])
        if command[0] == "scripts/cross_eval.py":
            options = cross_eval.options_of(args)
            assert set(options.networks) <= set(C.NETWORKS) and options.step in C.STEPS
        elif command[0] == "scripts/weight_tests11.py":
            weight_tests11.Options(part=args.part, arm=args.arm, matrix=args.matrix, rankings=tuple(args.rankings.split(",")),
                                   budgets=tuple(int(b) for b in args.budgets.split(",")), n_random=args.n_random,
                                   phase=args.phase).validate()
    unit = (REPO / "cluster" / "stage11_unit.sbatch").read_text()
    assert "scripts/stage11_unit_kl.py" in unit and "scripts/stage11_base_fits.py" in unit and C.ORGANISM_SPEC in unit
    assert all((STAGE8 / "tests" / name.split("/")[1]).is_file() for name in stage11_smoke.STAGE8_TESTS)
    assert all((REPO / name).is_file() for name in stage11_smoke.REPO_TESTS)
    # the part D smoke steps: the organism of the registry, files that exist, and the smoke flag on both
    assert stage11_smoke.SPEC == C.ORGANISM_SPEC
    repo_steps = [args for folder, args in stage11_smoke.STEPS if folder == stage11_smoke.REPO and not args[0].startswith("-m")]
    assert [args[0] for args in repo_steps] == ["scripts/stage11_base_fits.py", "scripts/with_others.py"]
    for args in repo_steps:
        assert "--smoke" in args and all((REPO / a).is_file() for a in args if a.startswith(("scripts/", "configs/")))
    assert "scripts/stage11_unit_kl.py" in repo_steps[1] and repo_steps[1][repo_steps[1].index("--organisms") + 1] == C.ORGANISM_SPEC
