"""Stage 13 part V on the Stage 8 toy model (`protocols/stage13-null-organisms.md`, version 1.0, section 3), in the
environment of the VPD audit (torch and the VPD library `param_decomp`; skipped elsewhere, and failing instead of
skipping when STAGE13_REQUIRE_VPD=1, as the test job of `cluster/submit13_measure.sh` sets it through
`scripts/stage13_smoke.py --plan measure`).

The step-0 folder that `scripts/stage13_step0_run.write_folder` writes for a target without training (config.json,
hashes.json, step0.json) is compared with the folder that `wdb8.routea_run.run_training` writes at step 0 of a real toy
run of the same target, pieces and starting network (`stage8/tests/ci_toy.toy_run`): the same target and starting-network
records, the same start hashes, the same step-0 checks; `wdb8.cichecks.load_checkpoint` accepts it at step 0; C1 to C3 at
step 0 (`wdb8.cirun.run`, as `stage8/scripts/ci_measures.py` runs them) give the same Keep and the same C3 counts on both
folders, read by `stage13_step0_run.summary_of`; and the command line of `stage13_step0_run.ci_command` is accepted by
the argument parser of ci_measures.py. Only the loaders that read the real four-layer files are replaced (the target, the
released decomposition and the real network's sha256); every other function of the path runs unchanged.

Run (VPD environment): PYTHONPATH=src:stage8/src:<vpd>/ext/param-decomp <vpd python> -m pytest tests/test_stage13_vpd.py
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
REQUIRED = os.environ.get("STAGE13_REQUIRE_VPD") == "1"
# Before anything imports the VPD library (it creates its output folder on import) or wdb8 (its writable root): a fresh
# temporary folder, as stage8/tests/conftest.py does, so nothing is written outside the test's folders.
_SCRATCH = tempfile.mkdtemp(prefix="wdb13-vpd-tests-")
os.environ["WDB8_ROOT"] = os.path.join(_SCRATCH, "stage8")
os.environ["PARAM_DECOMP_OUT_DIR"] = os.path.join(_SCRATCH, "pd_out")
os.environ["WDBV_ROOT"] = os.path.join(_SCRATCH, "vpd-absent")
os.environ["WANDB_MODE"] = "disabled"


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


def _need(module: str):
    return importlib.import_module(module) if REQUIRED else pytest.importorskip(module)


torch = _need("torch")
_need("param_decomp")
for _path in (REPO / "stage8" / "tests", REPO / "stage8" / "src", REPO / "scripts", REPO / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import toy  # noqa: E402
from ci_toy import fresh_target, prompt_set, toy_run  # noqa: E402
from wdb8 import cichecks, cirun, core  # noqa: E402

import stage13_conditions as C  # noqa: E402
import stage13_step0_run as V  # noqa: E402

torch.set_num_threads(2)
SIZES = {"rank": 8, "select": 10, "dev": 12}
CHANGED_MODULES = ("down", "wv")  # the toy's changed matrices (ci_toy.CHANGED), in place of h.0 to h.3 down_proj


def _options() -> "cirun.Options":
    return cirun.Options(parts=("C1", "C2", "C3"), batch_texts=4, batch_prompts=4, n_random=3, n_tail=3, n_clean_sequences=6,
                         select_prompts=6, budgets=(1, 2, 4, 8), report_budgets=(2, 4), off_state_budgets=(4,), positions=(5, 12))


def _prompt_sets(tmp_path: Path) -> dict:
    return {role: prompt_set(tmp_path, role=role, n=SIZES[role], seed=i, name=f"eval-{role}.pt")
            for i, role in enumerate(("rank", "select", "dev"))}


def _stub_loaders(monkeypatch, target_path: Path, pieces: dict, calls: list) -> None:
    """The three loaders of real four-layer files, replaced by the toy's: the target with its TargetInfo (as
    ci_toy.fresh_target loads it), the released decomposition as a state dict (read by the unchanged pieces_of_state)."""
    def load_model_for(device, file, sha256, expected):
        calls.append((device, file, sha256, tuple(expected)))
        model, info = fresh_target(target_path)
        model.target_model.config = SimpleNamespace(vocab_size=toy.V)  # write_folder reads the vocabulary size there
        return model, toy.released_config(), info

    monkeypatch.setattr(core, "load_model_for", load_model_for)
    monkeypatch.setattr(core, "released_state", lambda: {f"_components.{k}": v for k, v in core.pieces_state(pieces).items()})


def _world(tmp_path: Path, monkeypatch) -> dict:
    run_dir, target_path, _model = toy_run(tmp_path)  # a real route-A run of the toy, kept at step 4; step 0 is its start
    ci_path = tmp_path / "run-ci0.pt"
    ci_sha = core.sha256_file(ci_path)
    monkeypatch.setattr(cichecks, "C_S0_SHA256", ci_sha)  # the toy network stands for C-s0
    monkeypatch.setattr(cichecks, "C_S0_PREFIX", ci_sha[:8])
    monkeypatch.setattr(V, "MONITOR_PROMPTS", 4)  # the toy run's monitor_prompts
    select = tmp_path / "run-p.pt"  # the select prompts of the toy run's step-0 checks
    prompts = {role: {"file": str(tmp_path / f"stub-{role}.pt"), "sha256": "0" * 64} for role in ("rank", "dev")}
    prompts["select"] = {"file": str(select), "sha256": core.sha256_file(select)}
    target = {"file": str(target_path), "sha256": core.sha256_file(target_path)}
    return {"run": run_dir, "target_path": target_path, "ci": ci_path, "ci_sha": ci_sha, "prompts": prompts, "target": target}


def _evaluate(tmp_path: Path, folder: Path, target_path: Path, out_name: str, sets: dict) -> Path:
    model, info = fresh_target(target_path)
    ckpt = cichecks.load_checkpoint(model, folder, 0, info)
    inputs = cirun.Inputs(fidelity=toy.dev_texts(8), calib=toy.dev_texts(6, seed=5), prompts=sets,
                          released=toy.released_pieces(toy.build()), rows_record={"calib2": {"file": "calib2.npy"}})
    cirun.run(model, toy.released_config(), ckpt, inputs, _options(), tmp_path / out_name, "cpu",
              files={"decomposition": {"sha256": "0" * 64}}, commit="abc")
    return tmp_path / out_name


def test_step0_folder_equals_the_start_of_a_trained_run_and_gives_its_c2_and_c3(tmp_path, monkeypatch):
    world = _world(tmp_path, monkeypatch)
    calls: list = []
    _stub_loaders(monkeypatch, world["target_path"], toy.released_pieces(toy.build()), calls)
    ours = tmp_path / "S13-bd4-s0"
    record = V.write_folder(ours, "S13-bd4", 0, world["target"], world["ci"], world["prompts"], "cpu", "abc")
    assert calls == [("cpu", world["target"]["file"], world["target"]["sha256"], core.ORGANISM_KEYS)]
    assert record["passed"], record["failures"]
    assert record["payload_lp_check"] == "run" and record["pieces_differing"] == [] and record["p_norm_max"] == 0.0

    reference = {name: json.loads((world["run"] / name).read_text()) for name in ("config.json", "hashes.json", "step0.json")}
    found = {name: json.loads((ours / name).read_text()) for name in ("config.json", "hashes.json", "step0.json")}
    assert found["step0.json"] == record
    for key in ("target", "ci_start", "attention"):
        assert found["config.json"][key] == reference["config.json"][key], key
    assert found["config.json"]["arm"] == "S13-bd4" and found["config.json"]["seed"] == 0
    assert found["config.json"]["stage"] == C.STAGE and found["config.json"]["protocol"] == C.PROTOCOL
    assert found["hashes.json"] == {"start": reference["hashes.json"]["start"], "end": None}
    for key in ("pieces_differing", "p_norm_max", "raw_share_matrix", "passed"):
        assert found["step0.json"][key] == reference["step0.json"][key], key
    assert found["step0.json"]["payload_lp_max_abs_diff"] == pytest.approx(reference["step0.json"]["payload_lp_max_abs_diff"], abs=1e-9)

    sets = _prompt_sets(tmp_path)
    out_ours = _evaluate(tmp_path, ours, world["target_path"], "eval-ours", sets)
    out_ref = _evaluate(tmp_path, world["run"], world["target_path"], "eval-ref", sets)
    names = set(json.loads((out_ours / "c3.json").read_text())["counts"]["per_matrix"])
    assert set(CHANGED_MODULES) <= names
    monkeypatch.setattr(C, "CHANGED_PIECE_MATRICES", CHANGED_MODULES)
    mine, theirs = V.summary_of(out_ours), V.summary_of(out_ref)
    assert mine["keep_per_token"] == pytest.approx(theirs["keep_per_token"], abs=1e-9) and mine["counts"] == theirs["counts"]
    assert mine["changed_above_0.5"] == theirs["changed_above_0.5"] and mine["changed_above_0.1"] >= mine["changed_above_0.5"]
    # the reproduction check of section 3, with the toy run's own numbers standing for A-clean's
    monkeypatch.setattr(C, "STEP0_KEEP_REFERENCE", theirs["keep_per_token"])
    monkeypatch.setattr(C, "STEP0_CONTRAST_REFERENCE", theirs["changed_above_0.5"])
    assert C.step0_reproduction(mine["keep_per_token"], mine["counts"])["passed"]
    assert not C.step0_reproduction(mine["keep_per_token"] - 0.01, mine["counts"])["passed"]

    spec = importlib.util.spec_from_file_location("ci_measures_stage13", REPO / "stage8" / "scripts" / "ci_measures.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    args = script.parse_args(V.ci_command(ours, world["target"], world["prompts"], tmp_path / "out")[1:])
    assert int(args.step) == 0 and script.options_of(args).parts == ("C1", "C2", "C3")


def test_step0_folder_records_a_failed_check_when_a_piece_is_not_the_released_one(tmp_path, monkeypatch):
    world = _world(tmp_path, monkeypatch)
    pieces = toy.released_pieces(toy.build())
    name = sorted(pieces)[0]
    u, v = pieces[name]
    _stub_loaders(monkeypatch, world["target_path"], {**pieces, name: (u + 1e-3, v)}, [])
    ours = tmp_path / "S13-tw4-s1"
    record = V.write_folder(ours, "S13-tw4", 1, world["target"], world["ci"], world["prompts"], "cpu", "abc")
    assert not record["passed"] and record["pieces_differing"] == [name]
    assert not json.loads((ours / "step0.json").read_text())["passed"]
    model, info = fresh_target(world["target_path"])
    with pytest.raises(ValueError, match="did not pass"):  # ci_measures.py refuses step 0 of this folder
        cichecks.load_checkpoint(model, ours, 0, info)
