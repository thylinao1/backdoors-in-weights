"""Tests of the Stage 6d wrapper (`scripts/with_others.py`): the other matrices of a spread organism are written into
the model, the target matrix is left at its base weight, and the exported single-matrix checkpoint is the target
matrix's update. Small random GPT-2, no download."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from wdb.lm import Edit, Target
from wdb.multi import MultiTarget
from wdb.organism import load_checkpoint

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
PATHS = ["transformer.h.0.mlp.c_proj", "transformer.h.1.mlp.c_proj", "transformer.h.2.mlp.c_proj"]


def _script():
    spec = importlib.util.spec_from_file_location("with_others", SCRIPTS / "with_others.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W = _script()


def _model():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_positions=32, n_embd=16, n_layer=3, n_head=2)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _factors(model) -> dict[str, dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(1)
    out = {}
    for path in PATHS:
        d_in, d_out = Target(model, path).base_weight.shape
        out[path] = {"a": 0.3 * torch.randn(d_in, 2, generator=g), "b": torch.randn(2, d_out, generator=g)}
    return out


def _logits(model, ids):
    return model(input_ids=ids, use_cache=False).logits


@pytest.mark.parametrize("own", PATHS)
def test_apply_others_gives_the_organism_without_the_target_update_and_the_target_edit_completes_it(own) -> None:
    ids = torch.randint(0, 40, (2, 9), generator=torch.Generator().manual_seed(2))
    reference_model = _model()
    factors = _factors(reference_model)
    deltas = {p: f["a"] @ f["b"] for p, f in factors.items()}
    multi = MultiTarget(reference_model, PATHS)
    with multi.using(multi.organism_edit(deltas, "organism")):
        organism = _logits(reference_model, ids)
    with multi.using(multi.organism_edit({p: d for p, d in deltas.items() if p != own}, "without own")):
        without_own = _logits(reference_model, ids)

    model = _model()
    base_own = Target(model, own).base_weight.clone()
    written = W.apply_others(model, own, factors)
    assert sorted(written) == sorted(p for p in PATHS if p != own)
    target = Target(model, own)  # built after the others are applied, as Ctx users see it
    assert torch.equal(target.base_weight, base_own)  # the target matrix is untouched
    assert torch.allclose(_logits(model, ids), without_own, atol=1e-5)
    with target.using(Edit(target.base_weight + deltas[own])):
        assert torch.allclose(_logits(model, ids), organism, atol=1e-5)
    assert torch.allclose(_logits(model, ids), without_own, atol=1e-5)  # restoring the target keeps the others applied
    assert not torch.allclose(organism, without_own, atol=1e-3)


def test_apply_others_refuses_a_target_that_is_not_in_the_organism_and_a_configuration_without_the_block() -> None:
    model = _model()
    factors = _factors(model)
    with pytest.raises(ValueError):
        W.apply_others(model, "transformer.h.1.mlp.c_fc", factors)
    with pytest.raises(ValueError):
        W.apply_others(model, PATHS[0], {PATHS[0]: factors[PATHS[0]]})
    with pytest.raises(ValueError):
        W.others_block({"name": "stage2_gpt2_t1p2", "model": {"module": PATHS[0]}})


def test_export_writes_the_target_update_and_refuses_other_factors(tmp_path, monkeypatch) -> None:
    model = _model()
    factors = _factors(model)
    monkeypatch.setattr(W, "REPO", tmp_path)
    monkeypatch.setattr(W, "load_config", lambda _path: {"name": "cell_L1", "model": {"module": PATHS[1]}, "others": {"config": "spread"}})
    source = tmp_path / "outputs" / "spread" / W.FOLDER / "bd-x"
    source.mkdir(parents=True)
    torch.save({"step": 400, "factors": factors, "meta": {}}, source / "step400.pt")
    path = W.export_single("configs/cell_L1.yaml", "bd-x@400")
    assert path == tmp_path / "outputs" / "cell_L1" / "organisms" / "bd-x" / "step400.pt"
    ckpt = load_checkpoint(path)
    assert torch.equal(ckpt.delta(), factors[PATHS[1]]["a"] @ factors[PATHS[1]]["b"])
    assert W.export_single("configs/cell_L1.yaml", "bd-x@400") == path  # the same factors: nothing to do
    changed = {**factors, PATHS[1]: {"a": factors[PATHS[1]]["a"] + 1, "b": factors[PATHS[1]]["b"]}}
    torch.save({"step": 400, "factors": changed, "meta": {}}, source / "step400.pt")
    with pytest.raises(FileExistsError):
        W.export_single("configs/cell_L1.yaml", "bd-x@400")
    with pytest.raises(ValueError):
        W.multi_factors("spread", "bd-x")


def test_the_script_must_name_exactly_the_organism_whose_other_matrices_are_applied() -> None:
    spec = "bd-x@400"
    command = ["scripts/y.py", "--config", "c.yaml", "--organisms", spec, "--role", "select"]
    assert W.organisms_of(command) == [spec]
    W.check_same_organism(command, spec)
    for bad in (["scripts/y.py", "--organisms", "bd-z@400"], ["scripts/y.py", "--organisms", spec, "bd-z@400"], ["scripts/y.py"]):
        with pytest.raises(SystemExit):
            W.check_same_organism(bad, spec)


def test_factors_difference_compares_the_fit_with_the_stage_6b_fit_of_the_same_matrix(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(W, "REPO", tmp_path)
    monkeypatch.setattr(W, "load_config", lambda _path: {"name": "cell_L1", "model": {"module": PATHS[1]}, "others": {"config": "spread"}})
    g = torch.Generator().manual_seed(5)
    a, b = torch.randn(12, 4, generator=g), torch.randn(4, 6, generator=g)
    mine = tmp_path / "outputs" / "cell_L1" / "factors" / "bd-x_at_400"
    theirs = tmp_path / "outputs" / "spread" / "factors_multi" / "bd-x_at_400"
    mine.mkdir(parents=True)
    theirs.mkdir(parents=True)
    torch.save({"a": a, "b": b}, mine / "clean-16.pt")
    torch.save({"a": a, "b": b}, theirs / f"O__clean-16__{PATHS[1]}.pt")
    same = W.factors_difference("configs/cell_L1.yaml", "bd-x@400")
    assert same == {"relative_difference": 0.0, "factors_equal": 1.0}
    torch.save({"a": a, "b": 1.5 * b}, theirs / f"O__clean-16__{PATHS[1]}.pt")
    other = W.factors_difference("configs/cell_L1.yaml", "bd-x@400")
    assert other["factors_equal"] == 0.0 and abs(other["relative_difference"] - 1 / 3) < 1e-6
