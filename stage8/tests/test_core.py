"""Tests of wdb8.core on tiny artifacts laid out like the read-only root (artifacts/s-55ea3f9b, artifacts/t-9d2b8f02).

The real files are not on a local machine; these tiny ones take the same path through the library: Config.from_file,
LlamaSimpleMLP, expand_module_patterns, ComponentModel and a strict load of the decomposition file.
"""
import os
import stat

import pytest
import torch
import yaml

import toy
from wdb8 import core

from param_decomp.configs import Config  # noqa: E402
from param_decomp.models.batch_and_loss_fns import make_run_batch  # noqa: E402
from param_decomp.models.component_model import ComponentModel  # noqa: E402
from param_decomp.pretrain.models.llama_simple_mlp import LlamaSimpleMLP, LlamaSimpleMLPConfig  # noqa: E402
from param_decomp.utils.module_utils import expand_module_patterns  # noqa: E402

MODEL = dict(block_size=32, vocab_size=19, n_layer=2, n_head=2, n_embd=16, n_intermediate=32, n_ctx=32,
             n_key_value_heads=2, rotary_dim=8, flash_attention=True)
SIZES = {"h.*.mlp.c_fc": 6, "h.*.mlp.down_proj": 7, "h.*.attn.q_proj": 3, "h.*.attn.k_proj": 3,
         "h.*.attn.v_proj": 4, "h.*.attn.o_proj": 4}
DOWN = ("h.0.mlp.down_proj.weight", "h.1.mlp.down_proj.weight")


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A tiny read-only root; the files are made read-only so that a write under it would fail."""
    toy.require_released_config()
    cfg = yaml.safe_load(toy.CONFIG_PATH.read_text())
    cfg["ci_config"]["simple_transformer_ci_cfg"] = {"d_model": 16, "n_blocks": 1, "mlp_hidden_dim": [32],
                                                     "attn_config": {"n_heads": 2, "max_len": 64, "rope_base": 10000.0}}
    cfg["module_info"] = [{"module_pattern": p, "C": c} for p, c in SIZES.items()]
    run_dir, target_dir = tmp_path / "artifacts" / core.RUN, tmp_path / "artifacts" / core.TARGET
    run_dir.mkdir(parents=True)
    target_dir.mkdir(parents=True)
    (run_dir / "final_config.yaml").write_text(yaml.safe_dump(cfg))
    (target_dir / "model_config.yaml").write_text(yaml.safe_dump(MODEL))
    config = Config.from_file(run_dir / "final_config.yaml")
    torch.manual_seed(3)
    target = LlamaSimpleMLP(LlamaSimpleMLPConfig(model_type="LlamaSimpleMLP", **MODEL)).eval().requires_grad_(False)
    model = ComponentModel(target_model=target, run_batch=make_run_batch(config.output_extract),
                           module_path_info=expand_module_patterns(target, config.all_module_info),
                           ci_config=config.ci_config, sigmoid_type=config.sigmoid_type)
    torch.save(model.state_dict(), run_dir / "model_400000.pth")
    torch.save(target.state_dict(), target_dir / "model_step_99999.pt")
    for path in (run_dir / "model_400000.pth", target_dir / "model_step_99999.pt"):
        os.chmod(path, stat.S_IRUSR)
    monkeypatch.setattr(core, "ROOT", tmp_path)
    return tmp_path, model


def test_build_model_loads_the_decomposition_file_exactly(root):
    _, saved = root
    model, config = core.build_model("cpu")
    assert core.pieces_sha256(model) == core.pieces_sha256(saved) and core.ci_sha256(model) == core.ci_sha256(saved)
    assert core.target_sha256(model) == core.target_sha256(saved) and len(model.components) == 12
    assert not any(p.requires_grad for p in model.parameters())


def test_released_state_pieces_and_target_agree_with_the_model(root):
    _, saved = root
    state = core.released_state()
    pieces = core.pieces_of_state(state)
    assert sorted(pieces) == sorted(saved.components)
    for name, (U, V) in pieces.items():
        assert torch.equal(U, saved.components[name].U) and torch.equal(V, saved.components[name].V)
    assert core.state_sha256(core.target_of_state(state)) == core.target_sha256(saved)
    again = core.pieces_of_state(core.pieces_state(pieces), prefix="")
    assert all(torch.equal(again[n][0], pieces[n][0]) for n in pieces)


def test_load_model_with_the_released_target_file_and_with_an_organism(root, tmp_path):
    base, saved = root
    released_file = base / "artifacts" / core.TARGET / "model_step_99999.pt"
    model, _, info = core.load_model("cpu", released_file, core.sha256_file(released_file), ())
    assert info.changed == () and info.tensor_sha256 == core.target_sha256(saved) and info.deltas == {}
    model, _, info = core.load_model("cpu")
    assert info.file is None and info.tensor_sha256 == core.target_sha256(saved)
    state = {k: v.clone() for k, v in saved.target_model.state_dict().items()}
    for key in DOWN:
        state[key] = state[key] + 0.1
    state["lm_head.weight"] = state["wte.weight"]
    organism = tmp_path / "organism.pt"
    torch.save(state, organism)
    model, _, info = core.load_model("cpu", organism, core.sha256_file(organism), DOWN)
    assert info.changed == DOWN and set(info.deltas) == {"h.0.mlp.down_proj", "h.1.mlp.down_proj"}
    assert torch.allclose(info.deltas["h.0.mlp.down_proj"], torch.full_like(info.deltas["h.0.mlp.down_proj"], 0.1), atol=1e-6)
    assert core.pieces_sha256(model) == core.pieces_sha256(saved)  # the pieces are the released ones
    assert model.target_model.wte.weight is model.target_model.lm_head.weight
    with pytest.raises(ValueError, match="differ"):
        core.load_model("cpu", organism, core.sha256_file(organism), ())
    with pytest.raises(ValueError, match="needs a target_state"):
        core.load_model("cpu", None, None, DOWN)


def test_the_released_target_can_be_named_by_the_decomposition_file(root):
    base, saved = root
    decomposition = base / "artifacts" / core.RUN / "model_400000.pth"
    sha = core.sha256_file(decomposition)
    model, _, info = core.load_model_for("cpu", core.RELEASED_TARGET, sha)
    assert info.file == str(decomposition) and info.file_sha256 == sha and info.changed == ()
    assert info.tensor_sha256 == core.target_sha256(saved) == core.target_sha256(model)
    with pytest.raises(ValueError, match="sha256"):
        core.load_model_for("cpu", core.RELEASED_TARGET, "0" * 64)
    with pytest.raises(ValueError, match="no key can differ"):
        core.load_model_for("cpu", core.RELEASED_TARGET, sha, DOWN)
    released_file = base / "artifacts" / core.TARGET / "model_step_99999.pt"
    _, _, by_file = core.load_model_for("cpu", str(released_file), core.sha256_file(released_file))
    assert by_file.file == str(released_file) and by_file.tensor_sha256 == info.tensor_sha256


def test_input_file_hashes_name_every_read_only_input_and_a_missing_one_raises(root):
    base, _ = root
    with pytest.raises(FileNotFoundError):
        core.input_file_hashes()  # no data/manifest.json yet
    (base / "data").mkdir()
    (base / "data" / "manifest.json").write_text("{}")
    hashes = core.input_file_hashes()
    assert sorted(hashes) == ["decomposition", "final_config", "model_config", "rows_manifest", "target"]
    for record in hashes.values():
        assert record["sha256"] == core.sha256_file(record["file"])


def test_a_missing_commit_file_warns(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "OUT_ROOT", tmp_path)
    with pytest.warns(UserWarning, match="no commit"):
        assert core.read_commit() is None
    (tmp_path / "COMMIT").write_text("abc123\n")
    assert core.read_commit() == "abc123"


def test_the_library_output_folder_is_not_under_the_read_only_root():
    assert not os.environ["PARAM_DECOMP_OUT_DIR"].startswith(str(core.ROOT))
    assert core.OUT_ROOT != core.ROOT
