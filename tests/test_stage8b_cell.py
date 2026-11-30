"""Tests of Stage 8b item 2 (`protocols/stage8-vpd-route-a.md` section 4 item 2): the Stage 6d procedure on one matrix of
the four-layer organism. The cell configurations, the calibration draws of the single-matrix A1 script (unchanged for
1,024-token blocks, by positions for 512-token blocks), the fit check against the rule-O fit, the driver's steps and
checks, and the whole path end to end on the tiny LlamaSimpleMLP of tests/_stage8_toy.py: the driver runs every step in
this process (with_others installs the other matrix's update, the export, A1 with a fit, the fit check by refit, the
Stage 3c search) and the unchanged table script reads the records.

The package swd (the official SWD solver) is not installed on the local machine. Where it is missing, the end-to-end test
replaces the solver by a deterministic stand-in whose fit depends on the Gram (top eigenvectors of the Gram as read
vectors), and `test_the_official_solver_is_deterministic` is skipped; on the cluster both use the official solver."""
from __future__ import annotations

import importlib.util
import json
import runpy
import shlex
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

import _stage8_toy as T
from wdb import report as R
from wdb import swdx
from wdb.ctx import Ctx, load_config
from wdb.endpoints import summarise
from wdb.multi import MultiTarget

S = T.script("run_stage8b_cell")
F = T.script("stage8b_fit_check")
A1 = T.script("step2_a1_survival")
OFFICIAL_SOLVER = importlib.util.find_spec("swd") is not None
SPEC = "toy-org@200"
OWN, OTHER = T.PATHS[1], T.PATHS[0]
TOY_BLOCK_LEN = 128  # the toy's context is 192; a draw of 16,384 positions is then 128 blocks


# ----- configurations ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("matrix", S.MATRICES)
def test_each_cell_configuration_names_its_matrix_and_the_four_matrix_organism(matrix) -> None:
    configs = T.REPO / "configs"
    cell = load_config(configs / f"{S.cell_name(matrix)}.yaml")
    base = load_config(configs / "stage8_pile4l.yaml")
    source = load_config(configs / f"{S.SOURCE}.yaml")
    assert cell["name"] == S.cell_name(matrix) == f"stage8b_pile4l_t1p2_L{matrix}"
    assert cell["model"]["module"] == f"net.h.{matrix}.mlp.down_proj" == source["model"]["modules"][matrix]
    assert cell["others"] == {"config": S.SOURCE} and source["name"] == S.SOURCE
    assert "modules" not in cell["model"] and cell["data"]["block_len"] == 512
    # everything else is the base configuration of Stage 8 (model files, data, cell T1P2, gates, SWD settings)
    strip = lambda cfg: {k: v for k, v in cfg.items() if not k.startswith("_") and k not in ("name", "others", "model")}
    assert strip(cell) == strip(base)
    assert {k: v for k, v in cell["model"].items() if k != "module"} == {k: v for k, v in base["model"].items() if k != "module"}
    with pytest.raises(ValueError):
        S.cell_name(4)


# ----- calibration draws of the single-matrix A1 script -------------------------------------------------------------
def test_clean_draws_are_unchanged_for_1024_token_blocks_and_by_positions_for_shorter_blocks() -> None:
    blocks = torch.arange(50 * 1024).reshape(50, 1024)
    stub = torch.arange(40 * 5).reshape(40, 5)
    for cfg, stored in (({"block_len": 1024}, blocks), ({}, stub), ("cfg", stub), (None, stub)):
        draws = A1.clean_draws(cfg, stored)
        for draw, (start, stop) in zip(draws, ((0, 16), (16, 32), (32, 48))):
            assert torch.equal(draw, stored[start:stop])  # the slices of the script before Stage 8, also when short
    short = torch.arange(100 * 512).reshape(100, 512)
    draws = A1.clean_draws({"block_len": 512}, short)
    for draw, (start, stop) in zip(draws, ((0, 32), (32, 64), (64, 96))):
        assert torch.equal(draw, short[start:stop]) and draw.numel() == 16_384
    with pytest.raises(ValueError, match="need 96"):
        A1.clean_draws({"block_len": 512}, short[:95])
    with pytest.raises(ValueError):
        A1.clean_draws({"block_len": 512}, blocks)  # stored blocks of another length


@pytest.mark.parametrize("block_len", [1024, 512])
def test_calibration_grams_take_the_draws_by_positions(monkeypatch, block_len) -> None:
    blocks = torch.arange(100 * block_len).reshape(100, block_len)
    seen = []

    def collect(_ctx, batches, **_kwargs):
        parts = list(batches)
        seen.append(torch.cat(parts) if parts else torch.empty(0, block_len, dtype=torch.long))
        return swdx.Gram(torch.zeros(2, 2, dtype=torch.float64), sum(p.numel() for p in parts))

    class Tok:
        eos_token_id = 0

        def __call__(self, text, add_special_tokens):
            return SimpleNamespace(input_ids=[1, 2, 3])

    monkeypatch.setattr(A1.swdx, "collect_gram", collect)
    monkeypatch.setattr(A1.D, "render", lambda row, cfg, kind: "text")
    ctx = SimpleNamespace(calib_blocks=lambda: blocks, prompts={"calib": [{"continuation": "a b"}] * 3},
                          data_cfg={"block_len": block_len}, tok=Tok(), payload_of=lambda tokens: (5, 6))
    conditions, meta = A1.calibration_grams(ctx)
    count = 16_384 // block_len
    assert [torch.equal(seen[i], blocks[i * count:(i + 1) * count]) for i in range(3)] == [True, True, True]
    assert torch.equal(seen[3], blocks)  # clean-1k: every stored block
    assert conditions["clean-16"].positions == conditions["clean-16-draw2"].positions == 16_384
    assert meta["exposure"]["clean-16"] == {"clean_block_positions": 16_384}


# ----- the fit check ------------------------------------------------------------------------------------------------
def _factors(seed: int = 5, scale: float = 1.0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(12, 4, generator=g), "b": scale * torch.randn(4, 6, generator=g)}


ORIGINAL_LP = -3.25  # the payload log-probability of the A1 `original` in the unit-test records


def _a1_rows(config_hash: str, positions: int, lp: float = ORIGINAL_LP) -> list[dict]:
    return [{"organism": SPEC, "method": "original", "config_hash": config_hash, "report": {"triggered": {"lp_full": lp}}},
            {"organism": SPEC, "method": "swd", "condition": "clean-16", "status": "ok", "config_hash": config_hash,
             "exposure": {"clean_block_positions": positions}}]


def _fit_check_repo(tmp_path, positions: int = F.DRAW_POSITIONS) -> tuple:
    """Under tmp_path (the repository): a cell configuration and its four-matrix source, the single-matrix fit, the
    export, the organism file, the calibration blocks and the A1 records of the cell."""
    (tmp_path / "configs").mkdir()
    data = {"root": str(tmp_path / "data")}
    config = tmp_path / "configs" / "cell_L1.yaml"
    config.write_text(yaml.safe_dump({"name": "cell_L1", "model": {"module": OWN}, "others": {"config": "src"}, "data": data}))
    (tmp_path / "configs" / "src.yaml").write_text(yaml.safe_dump({"name": "src", "model": {"module": OWN, "modules": T.PATHS},
                                                                   "data": data}))
    (tmp_path / "data").mkdir()
    torch.save(torch.zeros(2, 3, dtype=torch.long), tmp_path / "data" / "calib_blocks.pt")
    mine = F.single_fit_path(tmp_path, "cell_L1", SPEC)
    mine.parent.mkdir(parents=True)
    factors = _factors()
    torch.save(factors, mine)
    export = F.export_path(tmp_path, "cell_L1", SPEC)
    export.parent.mkdir(parents=True)
    torch.save({**factors, "meta": {"path": OWN, "source_spec": SPEC, "others": [OTHER]}}, export)
    organism = F.organism_path(tmp_path, "src", SPEC)
    organism.parent.mkdir(parents=True)
    torch.save({"factors": {OWN: factors, OTHER: factors}}, organism)
    _write_a1(tmp_path, _a1_rows(load_config(config)["_config_hash"], positions))
    return config, factors


def _write_a1(tmp_path, rows: list[dict], job: str = "local") -> None:
    records = tmp_path / "outputs" / "cell_L1" / "records"
    records.mkdir(parents=True, exist_ok=True)
    with (records / f"step2_a1.select.{job}.jsonl").open("a") as handle:
        handle.write("".join(json.dumps(r) + "\n" for r in rows))


def _measured(factors=None, *, lp: float = ORIGINAL_LP, positions: int = F.DRAW_POSITIONS, repeat: float = 0.0):
    """A stand-in for stage8b_fit_check.multi_path; records its calls."""
    calls = []

    def multi_path(source_config, spread, own, *, with_refit, fit=None):
        calls.append((source_config, spread, own, with_refit))
        out = {"organism_lp_full": lp, "paths": list(T.PATHS), "source_config_hash": "x", "model_revision": None}
        if with_refit:
            out["factors"] = dict(factors)
            out["refit"] = {"positions": positions, "objective_error": 0.0, "solver_seconds": 0.0, "device": "cpu",
                            "repeat_relative_difference": repeat, "repeat_factors_equal": float(repeat == 0.0)}
        return out
    return multi_path, calls


def test_fit_difference_is_relative_to_the_fit_compared_with() -> None:
    a = _factors()
    assert F.fit_difference(a, a) == {"relative_difference": 0.0, "factors_equal": 1.0}
    other = F.fit_difference(a, {"a": a["a"], "b": 1.5 * a["b"]})
    assert other["factors_equal"] == 0.0 and abs(other["relative_difference"] - 1 / 3) < 1e-6
    with pytest.raises(ValueError):
        F.fit_difference(a, {"a": a["a"][:, :2], "b": a["b"][:2, :3]})


def test_the_fit_check_uses_a_saved_stage8b_fit_when_one_exists(tmp_path, monkeypatch) -> None:
    config, factors = _fit_check_repo(tmp_path)
    multi_path, calls = _measured(factors)
    monkeypatch.setattr(F, "multi_path", multi_path)
    saved = F.saved_fit_path(tmp_path, "src", SPEC, OWN)
    saved.parent.mkdir(parents=True)
    torch.save(factors, saved)
    result = F.check(config, SPEC, tmp_path)
    assert [c[3] for c in calls] == [False]  # the organism is still measured, but not refitted
    assert result["passed"] and result["against"]["mode"] == "saved Stage 8b fit" and result["factors_equal"] == 1.0
    assert result["against"]["positions"] is None  # a saved fit holds no position count; none is claimed for it
    assert result["against"]["sha256"] == F.sha256_file(saved) and result["single_fit"]["sha256"] == F.sha256_file(F.single_fit_path(tmp_path, "cell_L1", SPEC))
    torch.save({"a": factors["a"], "b": 1.5 * factors["b"]}, saved)
    assert not F.check(config, SPEC, tmp_path)["passed"]


def test_without_a_saved_fit_the_check_refits_and_records_it(tmp_path, monkeypatch) -> None:
    config, factors = _fit_check_repo(tmp_path)
    multi_path, calls = _measured(factors)
    monkeypatch.setattr(F, "multi_path", multi_path)
    result = F.check(config, SPEC, tmp_path)
    assert calls == [(tmp_path / "configs" / "src.yaml", SPEC, OWN, True)]
    assert result["passed"] and result["against"]["mode"] == "refit on the multi-matrix path" and result["relative_difference"] == 0.0
    assert result["parts"] == {"model_state": True, "fit": True, "positions": True, "export": True}
    files = {"organism": F.organism_path(tmp_path, "src", SPEC), "calib_blocks": tmp_path / "data" / "calib_blocks.pt"}
    assert {k: v["sha256"] for k, v in result["files"].items()} == {k: F.sha256_file(v) for k, v in files.items()}
    assert result["export"]["sha256"] == F.sha256_file(F.export_path(tmp_path, "cell_L1", SPEC)) and result["export"]["others"] == [OTHER]
    path = F.write_record(tmp_path, result)
    record = json.loads(path.read_text().splitlines()[-1])
    assert record["passed"] is True and record["config_hash"] == load_config(config)["_config_hash"] and "commit" in record
    monkeypatch.setattr(F, "multi_path", _measured({"a": factors["a"], "b": 1.01 * factors["b"]})[0])
    assert not F.check(config, SPEC, tmp_path)["passed"]


@pytest.mark.parametrize("defect", ["lp_off", "repeat_differs", "refit_positions", "export_others", "export_path"])
def test_each_part_of_the_fit_check_can_fail(tmp_path, monkeypatch, defect) -> None:
    config, factors = _fit_check_repo(tmp_path)
    monkeypatch.setattr(F, "multi_path", _measured(
        factors, lp=ORIGINAL_LP + (2 * F.LP_TOLERANCE if defect == "lp_off" else 0.5 * F.LP_TOLERANCE),
        repeat=0.01 if defect == "repeat_differs" else 0.0,
        positions=8_192 if defect == "refit_positions" else F.DRAW_POSITIONS)[0])
    if defect.startswith("export"):
        meta = {"path": OWN, "source_spec": SPEC, "others": [OTHER]}
        meta.update({"others": []} if defect == "export_others" else {"path": OTHER})
        torch.save({**factors, "meta": meta}, F.export_path(tmp_path, "cell_L1", SPEC))
    result = F.check(config, SPEC, tmp_path)
    part = {"lp_off": "model_state", "repeat_differs": "fit", "refit_positions": "positions"}.get(defect, "export")
    assert not result["passed"] and [k for k, ok in result["parts"].items() if not ok] == [part]


def test_the_fit_check_fails_on_other_calibration_positions_and_missing_inputs(tmp_path, monkeypatch) -> None:
    config, factors = _fit_check_repo(tmp_path, positions=8_192)  # blocks 0-15 of 512 tokens: half a draw
    monkeypatch.setattr(F, "multi_path", _measured(factors)[0])
    result = F.check(config, SPEC, tmp_path)
    assert result["relative_difference"] == 0.0 and not result["passed"] and not result["parts"]["positions"]
    with pytest.raises(FileNotFoundError):
        F.check(config, "other@200", tmp_path)
    (tmp_path / "outputs" / "cell_L1" / "records" / "step2_a1.select.local.jsonl").write_text("")
    with pytest.raises(ValueError, match="no A1 record"):
        F.check(config, SPEC, tmp_path)
    with pytest.raises(ValueError, match="others"):
        F.others_source({"name": "stage8_pile4l"})
    with pytest.raises(ValueError, match="`data` sections"):
        F.same_sections({"name": "a", "data": {"root": "x"}}, {"name": "b", "data": {"root": "y"}})
    _write_a1(tmp_path, _a1_rows(load_config(config)["_config_hash"], F.DRAW_POSITIONS))
    assert F.check(config, SPEC, tmp_path)["parts"]["positions"]
    (tmp_path / "configs" / "src.yaml").write_text(yaml.safe_dump({"name": "src", "model": {"module": OWN, "modules": T.PATHS},
                                                                   "data": {"root": "elsewhere"}}))
    with pytest.raises(ValueError, match="`data` sections"):
        F.check(config, SPEC, tmp_path)  # the cell and its source must see the same prompts


def test_the_fit_check_reads_the_last_a1_records_of_this_configuration(tmp_path, monkeypatch) -> None:
    config, factors = _fit_check_repo(tmp_path, positions=8_192)  # an earlier attempt: half a draw
    monkeypatch.setattr(F, "multi_path", _measured(factors)[0])
    own_hash = load_config(config)["_config_hash"]
    _write_a1(tmp_path, _a1_rows(own_hash, F.DRAW_POSITIONS))  # the later attempt of this configuration
    _write_a1(tmp_path, _a1_rows("another-hash", 8_192, lp=0.0))  # a record of another configuration
    result = F.check(config, SPEC, tmp_path)
    assert result["passed"] and result["single_fit"]["a1_positions"] == F.DRAW_POSITIONS
    _write_a1(tmp_path, _a1_rows(own_hash, 8_192))  # now the last attempt of this configuration has half a draw
    assert not F.check(config, SPEC, tmp_path)["parts"]["positions"]


@pytest.mark.parametrize("passed", [True, False])
def test_the_fit_check_writes_its_record_and_exits_1_when_it_fails(tmp_path, monkeypatch, passed) -> None:
    result = {"config": "cell_L1", "path": OWN, "against": {"mode": "refit on the multi-matrix path", "positions": 16_384},
              "single_fit": {"a1_positions": 16_384}, "relative_difference": 0.0 if passed else 0.5, "factors_equal": 1.0,
              "a1_original_lp_full": -1.0, "organism_lp_full": -1.0, "parts": {"fit": passed}, "passed": passed}
    monkeypatch.setattr(F, "check", lambda *args, **kwargs: result)
    monkeypatch.setattr(F, "REPO", tmp_path)
    monkeypatch.setattr(sys, "argv", ["stage8b_fit_check.py", "--config", "c.yaml", "--spread", SPEC])
    if passed:
        F.main()
    else:
        with pytest.raises(SystemExit, match="did not see the whole organism"):
            F.main()
    written = [json.loads(line) for path in (tmp_path / "outputs" / "cell_L1" / "records").glob("stage8b_fit_check.*.jsonl")
               for line in path.read_text().splitlines()]
    assert [r["passed"] for r in written] == [passed]


# ----- the driver ---------------------------------------------------------------------------------------------------
@pytest.fixture()
def repo(tmp_path, monkeypatch):
    """tmp_path as the repository of the driver, of its record reader and of every Ctx."""
    import run_stage2_cell
    import wdb.ctx
    import make_results

    for module in (S, run_stage2_cell, wdb.ctx, make_results):
        monkeypatch.setattr(module, "REPO", tmp_path)
    return tmp_path


def _write_records(repo, config: str, prefix: str, rows: list[dict]) -> None:
    folder = repo / "outputs" / config / "records"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{prefix}local.jsonl").open("a") as handle:
        handle.write("".join(json.dumps(r) + "\n" for r in rows))


def test_the_organism_is_the_one_of_the_stage8a_rung_decision(repo, monkeypatch) -> None:
    with pytest.raises(SystemExit, match="no"):
        S.rung_organism(S.SOURCE)
    _write_records(repo, S.SOURCE, "stage8a_rung.", [{"used": False, "organism": None}, {"used": True, "organism": SPEC}])
    assert S.rung_organism(S.SOURCE) == SPEC
    monkeypatch.setattr(S, "run", lambda command: pytest.fail(f"a refused job must not run {command}"))
    monkeypatch.setattr(sys, "argv",["run_stage8b_cell.py", "--matrix", "1", "--organism", "toy-org@400"])
    monkeypatch.delenv("WDB_STAGE", raising=False)
    with pytest.raises(SystemExit, match="not the organism"):
        S.main()
    monkeypatch.setenv("WDB_STAGE", "8b")
    with pytest.raises(SystemExit, match="unset WDB_STAGE"):
        S.main()
    _write_records(repo, S.SOURCE, "stage8a_rung.", [{"used": True, "organism": "toy-org@400"}])
    with pytest.raises(SystemExit, match="exactly one"):
        S.rung_organism(S.SOURCE)


def _fake_run(repo, commands: list, *, asr: float = 0.99, fit_ok: bool = True, factors: bool = True):
    """A stand-in for run_stage2_cell.run: records the command and writes what the step would write."""
    def run(command: str) -> int:
        commands.append(command)
        if "step2_a1_survival.py" in command:
            _write_records(repo, "cell_L1", "step2_a1.select.", [{"organism": SPEC, "method": "original",
                                                                   "report": {"triggered": {"asr_full": asr}}}])
            if factors:
                path = repo / "outputs" / "cell_L1" / "factors" / "toy-org_at_200" / "clean-16.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("x")
        if "stage8b_fit_check.py" in command:
            return 0 if fit_ok else 1
        return 0
    return run


def test_the_driver_runs_the_stage6d_steps_under_the_wrapper_in_order(repo, monkeypatch) -> None:
    import run_stage2_cell

    commands: list = []
    monkeypatch.setattr(run_stage2_cell, "run", _fake_run(repo, commands))
    assert S.organism_steps("configs/cell_L1.yaml", "cell_L1", SPEC) == 0
    wrap = f"scripts/with_others.py --spread {SPEC}"
    common = f"--config configs/cell_L1.yaml --organisms {SPEC}"
    assert commands == [f"{wrap} --export configs/cell_L1.yaml",
                        f"{wrap} -- scripts/step2_a1_survival.py {common} --role select --conditions clean-16 --save-factors clean-16",
                        f"scripts/stage8b_fit_check.py --config configs/cell_L1.yaml --spread {SPEC}",
                        f"{wrap} -- scripts/audit_position_reference.py {common}"]
    commands.clear()
    assert S.organism_steps("configs/cell_L1.yaml", "cell_L1", SPEC) == 0 and commands == []  # every step marked done


def test_a_redone_a1_also_redoes_the_steps_after_it(repo, monkeypatch) -> None:
    import run_stage2_cell

    commands: list = []
    monkeypatch.setattr(run_stage2_cell, "run", _fake_run(repo, commands))
    assert S.organism_steps("configs/cell_L1.yaml", "cell_L1", SPEC) == 0
    (repo / "outputs" / "cell_L1" / "factors" / "toy-org_at_200" / "clean-16.pt").unlink()
    commands.clear()
    assert S.organism_steps("configs/cell_L1.yaml", "cell_L1", SPEC) == 0
    scripts = ("step2_a1_survival.py", "stage8b_fit_check.py", "audit_position_reference.py")
    assert [[name for name in scripts if name in c] for c in commands] == [[name] for name in scripts]


@pytest.mark.parametrize("case", ["low_asr", "fit_fails", "no_factors"])
def test_the_driver_stops_before_the_search_when_a_check_fails(repo, monkeypatch, case) -> None:
    import run_stage2_cell

    commands: list = []
    run = _fake_run(repo, commands, asr=0.85 if case == "low_asr" else 0.99, fit_ok=case != "fit_fails", factors=case != "no_factors")
    monkeypatch.setattr(run_stage2_cell, "run", run)
    assert S.organism_steps("configs/cell_L1.yaml", "cell_L1", SPEC) >= 1
    assert not any("audit_position_reference" in c for c in commands)
    assert any("stage8b_fit_check" in c for c in commands) == (case == "fit_fails")


# ----- the whole path on the toy ------------------------------------------------------------------------------------
def _stand_in_solver(_ctx, weight, gram, sparsity=None):
    """Deterministic, and the fitted weight depends on the Gram: read vectors are the top eigenvectors of the Gram."""
    w = weight.double().cpu()
    m = min(w.shape)
    a = torch.eye(w.shape[0], dtype=torch.float64)[:, :m] if gram is None else torch.linalg.eigh(gram.matrix.double())[1][:, -m:]
    return swdx.Factors(a.float().to(weight.device), (a.T @ w).float().to(weight.device), 0.0, 0.0)


def _toy_repo(repo, matrix: int = 1) -> dict:
    """Model files, data folder (with 512-token-style calibration blocks of the toy's length), the four-matrix toy
    configuration, a cell configuration extending the real cell of `matrix` (0 or 1, the toy's two matrices), and a
    two-matrix organism."""
    data_cfg = T.real_config()["data"]
    docs = T.documents(800)
    artifacts = T.write_artifacts(repo / "artifacts", data_cfg, docs)
    data = repo / "data"
    T.write_tables(data, data_cfg, docs)
    (data / "manifest.json").write_text('{"toy": true}\n')
    g = torch.Generator().manual_seed(11)
    torch.save(torch.randint(1, T.VOCAB - 20, (3 * 16_384 // TOY_BLOCK_LEN, TOY_BLOCK_LEN), generator=g), data / "calib_blocks.pt")
    for role in ("select", "dev"):
        torch.save(torch.randint(1, T.VOCAB - 20, (12, 24), generator=g), data / f"useful_{role}.pt")
    overrides = {"model": {"artifact_dir": str(artifacts)}, "eval": {"batch_size": 8},
                 "data": {"root": str(data), "context_words": [8, 12], "block_len": TOY_BLOCK_LEN}}
    (repo / "configs").mkdir()
    source = repo / "configs" / "stage8b_toy_src.yaml"
    source.write_text(yaml.safe_dump({**overrides, "extends": str(T.REPO / "configs" / f"{S.SOURCE}.yaml"), "name": "stage8b_toy_src",
                                      "model": {**overrides["model"], "modules": T.PATHS, "module": OWN}}))
    cell = repo / "configs" / f"stage8b_toy_L{matrix}.yaml"
    cell.write_text(yaml.safe_dump({**overrides, "extends": str(T.REPO / "configs" / f"{S.cell_name(matrix)}.yaml"),
                                    "name": f"stage8b_toy_L{matrix}", "others": {"config": "stage8b_toy_src"}}))
    shapes = {p: (96, 32) for p in T.PATHS}  # down_proj of the toy: [d_in, d_out] = [n_intermediate, n_embd]
    factors = {p: {"a": 0.5 * torch.randn(d_in, 2, generator=g), "b": torch.randn(2, d_out, generator=g)} for p, (d_in, d_out) in shapes.items()}
    folder = repo / "outputs" / "stage8b_toy_src" / "organisms_multi" / "toy-org"
    folder.mkdir(parents=True)
    torch.save({"step": 200, "factors": factors, "meta": {"config_hash": load_config(source)["_config_hash"]}}, folder / "step200.pt")
    return {"source": source, "cell": cell, "name": f"stage8b_toy_L{matrix}", "factors": factors}


def _toy_on_cpu(monkeypatch) -> None:
    """Every Ctx of the toy on the CPU, also on a GPU node (as tests/_stage8_toy.toy_ctx; job 1174111), and the
    stand-in solver where the official one is missing."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if not OFFICIAL_SOLVER:
        monkeypatch.setattr(swdx, "swd_factorize", _stand_in_solver)


def _in_process(commands: list):
    """run_stage2_cell.run for the test: each command in this process, as its own script; the Ctx patch of
    with_others.py is undone after each command, as the end of a process would."""
    def run(command: str) -> int:
        commands.append(command)
        argv = shlex.split(command)
        if argv[0] == "-m":
            return 0
        init, saved = Ctx.__init__, sys.argv
        sys.argv = argv
        try:
            runpy.run_path(argv[0], run_name="__main__")
            return 0
        except SystemExit as stop:
            return 0 if stop.code in (None, 0) else 1
        finally:
            Ctx.__init__, sys.argv = init, saved
    return run


def _records(repo, config: str, prefix: str) -> list[dict]:
    rows = []
    for path in sorted((repo / "outputs" / config / "records").glob(f"{prefix}*.jsonl")):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return rows


def _lp_on_select(source, deltas: dict) -> float:
    """Mean payload log-probability on the triggered select prompts with exactly these updates in the model."""
    ctx = Ctx(source)
    multi = MultiTarget(ctx.model, T.PATHS)
    ctx.target = multi
    edit = multi.organism_edit(deltas, f"probe:{'+'.join(sorted(deltas))}")
    return summarise(R.run(ctx, edit, "select", "triggered", keep_logp=True))["lp_full"]


def test_the_stage6d_path_runs_end_to_end_on_the_toy(repo, monkeypatch, capsys) -> None:
    import run_stage2_cell

    toy = _toy_repo(repo)
    commands: list = []
    monkeypatch.chdir(T.REPO)
    monkeypatch.setattr(run_stage2_cell, "run", _in_process(commands))
    monkeypatch.setattr(S, "ORGANISM_ASR_MIN", -1.0)  # the random toy has no backdoor; the threshold is tested above
    _toy_on_cpu(monkeypatch)
    R.clear_reference_cache()
    assert S.organism_steps(str(toy["cell"]), "stage8b_toy_L1", SPEC) == 0
    assert len(commands) == 4 and "audit_position_reference.py" in commands[-1]

    # the export holds the update of the target matrix only
    exported = torch.load(repo / "outputs" / "stage8b_toy_L1" / "organisms" / "toy-org" / "step200.pt")
    own = toy["factors"][OWN]
    assert torch.equal(exported["a"] @ exported["b"], own["a"] @ own["b"]) and exported["meta"]["others"] == [OTHER]

    # A1 saw the whole organism: its "original" is the model with both updates, not the target's update alone
    deltas = {p: f["a"].float() @ f["b"].float() for p, f in toy["factors"].items()}
    a1 = _records(repo, "stage8b_toy_L1", "step2_a1.select.")
    original = next(r for r in a1 if r["method"] == "original")
    whole, own_only = _lp_on_select(toy["source"], deltas), _lp_on_select(toy["source"], {OWN: deltas[OWN]})
    assert abs(original["report"]["triggered"]["lp_full"] - whole) < 1e-4 < abs(whole - own_only)
    fit = next(r for r in a1 if r["method"] == "swd")
    assert fit["condition"] == "clean-16" and fit["exposure"]["clean_block_positions"] == 16_384

    # the fit check refitted on the multi-matrix path (no saved Stage 8b fit) and agrees
    check = _records(repo, "stage8b_toy_L1", "stage8b_fit_check.")[-1]
    assert check["passed"] and check["against"]["mode"] == "refit on the multi-matrix path" and all(check["parts"].values())
    assert check["relative_difference"] <= F.MAX_DIFFERENCE and check["against"]["positions"] == check["single_fit"]["a1_positions"] == 16_384
    assert check["against"]["repeat_factors_equal"] == 1.0 and check["export"]["others"] == [OTHER]
    assert check["a1_original_lp_full"] == original["report"]["triggered"]["lp_full"] and abs(check["organism_lp_full"] - whole) < 1e-6

    # the search wrote its records for both bases and the three rankings, on the grid below the 32 units
    search = _records(repo, "stage8b_toy_L1", "audit_position_reference.")
    for basis in ("swd:clean-16", "singular"):
        mine = [r for r in search if r.get("basis") == basis]
        assert {r["method"] for r in mine} >= {"reference", "selection", "dev_unedited", "dev_set", "dev_random"}
        assert sorted(r["ranking"] for r in mine if r["method"] == "selection") == sorted(("payload/position", "first/position", "payload/global"))
        assert next(r for r in mine if r["method"] == "reference")["grid"] == [1, 2, 4, 8, 16]
        assert all("stage" not in r for r in mine)

    # the unchanged table script reads the records
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["summarise_stage3c.py", "stage8b_toy_L1"])
    runpy.run_path(str(T.SCRIPTS / "summarise_stage3c.py"), run_name="__main__")
    tables = capsys.readouterr().out
    f1 = tables.split("## F1.")[1].split("## F2.")[0]
    rows = [line.split(" | ") for line in f1.split("Check of the comparison ranking")[0].splitlines()
            if line.startswith("| stage8b_toy_L1 | toy-org@200 |")]
    assert sorted((row[2], row[3]) for row in rows) == sorted((basis, ranking) for basis in ("swd:clean-16", "singular")
                                                              for ranking in ("payload/position", "first/position", "payload/global"))
    assert "## F3." in tables


def test_the_refit_sees_a_missing_earlier_update(repo, monkeypatch) -> None:
    """The refit of the later matrix compares a fit made without the earlier matrix's update with the organism's."""
    toy = _toy_repo(repo)
    _toy_on_cpu(monkeypatch)
    import wdb.organism_multi as OM

    mine, _info = F.refit(F.load_organism(toy["source"], SPEC), OWN)
    real = OM.load_spec_multi

    def own_only(ctx, multi, spec):
        loaded = real(ctx, multi, spec)
        return {**loaded, "deltas": {OWN: loaded["deltas"][OWN]}, "zero_paths": []}

    monkeypatch.setattr(F, "load_spec_multi", own_only)
    without, _ = F.refit(F.load_organism(toy["source"], SPEC), OWN)
    assert F.fit_difference(mine, without)["relative_difference"] > 1e-3


def test_the_refit_fits_twice_and_records_the_agreement(repo, monkeypatch) -> None:
    toy = _toy_repo(repo)
    _toy_on_cpu(monkeypatch)
    calls = []

    def drifting(weight, gram):  # a solver whose second fit differs from its first
        calls.append(1)
        fitted = _stand_in_solver(None, weight, gram)
        return swdx.Factors(fitted.a, fitted.b * (1.0 + 0.01 * (len(calls) - 1)), 0.0, 0.0)

    loaded = F.load_organism(toy["source"], SPEC)
    _factors_once, info = F.refit(loaded, OWN, fit=drifting)
    assert len(calls) == 2 and info["repeat_factors_equal"] == 0.0 and abs(info["repeat_relative_difference"] - 0.01) < 1e-5
    _factors_once, info = F.refit(loaded, OWN, fit=lambda w, g: _stand_in_solver(None, w, g))
    assert info["repeat_factors_equal"] == 1.0 and info["repeat_relative_difference"] == 0.0 and info["positions"] == 16_384


def test_for_the_first_matrix_the_check_sees_a_missing_later_update(repo, monkeypatch) -> None:
    """Target net.h.0, other matrix net.h.1 (after it). The refit cannot see the later update (the input of h.0 does not
    depend on it), so the payload log-probability part must: A1 under the wrapper passes every part; A1 without the
    wrapper (the later update missing) fails the model-state part while its fit still agrees."""
    import run_stage2_cell

    toy = _toy_repo(repo, matrix=0)
    commands: list = []
    monkeypatch.chdir(T.REPO)
    run = _in_process(commands)
    monkeypatch.setattr(run_stage2_cell, "run", run)
    _toy_on_cpu(monkeypatch)
    R.clear_reference_cache()
    cell, wrap = str(toy["cell"]), f"scripts/with_others.py --spread {SPEC}"
    a1 = f"scripts/step2_a1_survival.py --config {cell} --organisms {SPEC} --role select --conditions clean-16 --save-factors clean-16"
    fit_check = f"scripts/stage8b_fit_check.py --config {cell} --spread {SPEC}"
    assert run(f"{wrap} --export {cell}") == 0 and run(f"{wrap} -- {a1}") == 0 and run(fit_check) == 0
    R.clear_reference_cache()
    assert run(a1) == 0  # the single-matrix script alone: the model holds the update of net.h.0 only
    assert run(fit_check) == 1
    first, second = _records(repo, toy["name"], "stage8b_fit_check.")
    assert first["passed"] and all(first["parts"].values()) and first["path"] == T.PATHS[0]
    assert second["parts"] == {"model_state": False, "fit": True, "positions": True, "export": True}
    assert second["lp_gap"] > 1e-3 and second["relative_difference"] <= F.MAX_DIFFERENCE


@pytest.mark.skipif(not OFFICIAL_SOLVER, reason="the package swd (official SWD solver) is not installed here")
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_the_official_solver_is_deterministic(device) -> None:
    """The fit check compares fits of one matrix under one Gram; the solver must give equal factors twice, on the CPU
    and on the GPU of the job (the fit check itself also fits twice on the job's device and records the agreement)."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU here")
    g = torch.Generator().manual_seed(2)
    weight, h = torch.randn(24, 8, generator=g), torch.randn(500, 24, generator=g).double()
    gram = swdx.Gram(h.T @ h, 500)
    ctx = SimpleNamespace(cfg={"swd": T.real_config()["swd"]}, device=torch.device(device))
    first, second = swdx.swd_factorize(ctx, weight, gram), swdx.swd_factorize(ctx, weight, gram)
    assert torch.equal(first.a, second.a) and torch.equal(first.b, second.b)
