"""Tests of `wdb.adapters` (Stage 8, `protocols/stage8-vpd-route-a.md` section 2): the shim that lets the project's code
use the VPD library's LlamaSimpleMLP and its tokenizer. Tiny random model and tokenizer (tests/_stage8_toy.py); the VPD
library must be on PYTHONPATH."""
from __future__ import annotations

import pytest
import torch
import yaml

import _stage8_toy as T
from wdb import adapters
from wdb.lm import Edit, Target, load_model

MODEL_CFG = {"loader": adapters.LOADER, "model_config": "model_config.yaml", "state_dict": "model_step_99999.pt",
             "tokenizer": "tokenizer.json", "eos_token": "<|endoftext|>", "eos_id": 0, "dtype": "float32"}


@pytest.fixture()
def artifacts(tmp_path):
    return T.write_artifacts(tmp_path / "artifacts", T.real_config()["data"], T.documents(60))


def _cfg(folder, **changes):
    return {**MODEL_CFG, "artifact_dir": str(folder), **changes}


def _shim(seed: int = 0, config: dict | None = None) -> adapters.LlamaShim:
    net = adapters.build_net(config or T.TINY)
    net.load_state_dict(T.random_state(seed, config), strict=True)
    net.eval().requires_grad_(False)
    return adapters.LlamaShim(net)


def _ids(n: int, length: int, seed: int = 0) -> torch.Tensor:
    return torch.randint(1, T.VOCAB, (n, length), generator=torch.Generator().manual_seed(seed))


def test_head_of_the_hidden_state_equals_the_models_own_logits() -> None:
    """base_model(...).last_hidden_state is what the model feeds its head (after the final norm): head(hidden) and the
    shim's logits equal the library forward exactly, and the hidden state is not the pre-norm residual stream."""
    shim = _shim()
    ids = _ids(3, 20)
    reference, _loss = shim.net(ids)
    hidden = shim.base_model(input_ids=ids, use_cache=False).last_hidden_state
    assert torch.equal(shim.get_output_embeddings()(hidden), reference)
    assert torch.equal(shim(input_ids=ids, use_cache=False).logits, reference)
    pre_norm = shim.net.wte(ids)
    for block in shim.net.h:
        pre_norm = block(pre_norm)
    assert not torch.allclose(shim.get_output_embeddings()(pre_norm), reference, atol=1e-3)


def test_an_input_longer_than_the_context_raises() -> None:
    """The context limit is min(block_size, n_ctx); here n_ctx 64 is below block_size 192, where the library's own
    forward would clamp the rotary positions silently."""
    shim = _shim(config={**T.TINY, "n_ctx": 64})
    assert shim.max_len == 64
    shim(input_ids=_ids(1, 64), use_cache=False)
    with pytest.raises(ValueError, match="context"):
        shim(input_ids=_ids(1, 65), use_cache=False)
    with pytest.raises(ValueError, match="context"):
        shim.base_model(input_ids=_ids(1, 65), use_cache=False)
    with pytest.raises(ValueError, match="cache"):
        shim(input_ids=_ids(1, 4), use_cache=True)


def test_a_right_padded_mask_gives_the_unpadded_states_and_other_masks_raise() -> None:
    shim = _shim()
    rows = [_ids(1, 7, 1)[0], _ids(1, 11, 2)[0]]
    ids = torch.zeros(2, 11, dtype=torch.long)
    mask = torch.zeros(2, 11, dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, : len(row)], mask[i, : len(row)] = row, 1
    padded = shim.base_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    for i, row in enumerate(rows):
        alone = shim.base_model(input_ids=row[None], use_cache=False).last_hidden_state[0]
        assert torch.allclose(padded[i, : len(row)], alone, atol=1e-4)
    left = mask.flip(1)
    with pytest.raises(ValueError, match="right padding"):
        shim.base_model(input_ids=ids, attention_mask=left, use_cache=False)
    with pytest.raises(ValueError):
        shim.base_model(input_ids=ids, attention_mask=mask[:, :5], use_cache=False)
    with pytest.raises(ValueError):
        shim.base_model(input_ids=ids, attention_mask=mask * 2, use_cache=False)


def test_down_proj_is_a_bias_free_linear_in_the_row_vector_convention() -> None:
    """W of the project is [d_in, d_out] = [96, 32] for down_proj (stored [32, 96]); its output is h W; an asymmetric
    edit is written transposed into the stored weight, and restore is exact."""
    shim = _shim()
    module = shim.get_submodule("net.h.0.mlp.down_proj")
    assert type(module) is torch.nn.Linear and module.bias is None and tuple(module.weight.shape) == (32, 96)
    target = Target(shim, "net.h.0.mlp.down_proj")
    assert (target.d_in, target.d_out) == (96, 32) and target.base_bias is None
    stored = module.weight.detach().clone()
    with target.tap() as store:
        shim(input_ids=_ids(2, 9), use_cache=False)
        assert torch.allclose(store["y"], store["h"] @ target.base_weight, atol=1e-5)
    change = torch.arange(96 * 32, dtype=torch.float32).reshape(96, 32) / 1000.0
    with target.using(Edit(target.base_weight + change)):
        assert torch.equal(module.weight, (target.base_weight + change).T)
        assert torch.equal(module.weight - stored, (stored.T + change).T - stored)
    assert torch.equal(module.weight, stored)


def test_load_custom_is_strict_frozen_and_pinned(artifacts, tmp_path) -> None:
    shim, tok = adapters.load_custom(_cfg(artifacts), torch.device("cpu"))
    assert isinstance(shim, adapters.LlamaShim) and not any(p.requires_grad for p in shim.parameters())
    assert not shim.training and shim.net.wte.weight is shim.net.lm_head.weight
    file_state = torch.load(artifacts / "model_step_99999.pt", weights_only=True)
    assert set(shim.net.state_dict()) == set(file_state)
    assert all(torch.equal(shim.net.state_dict()[k], v) for k, v in file_state.items())
    sha = adapters.sha256_file(artifacts / "model_step_99999.pt")
    assert shim.provenance["state_dict"]["sha256"] == sha
    revision = adapters.model_revision(adapters.artifact_files(_cfg(artifacts)))
    assert revision.startswith(f"state_dict={sha};model_config=") and ";tokenizer=" in revision
    adapters.load_custom(_cfg(artifacts), torch.device("cpu"), revision)
    with pytest.raises(ValueError, match="pins"):
        adapters.load_custom(_cfg(artifacts), torch.device("cpu"), "0" * 64)
    with pytest.raises(ValueError, match="pins"):
        adapters.load_custom(_cfg(artifacts), torch.device("cpu"), sha)  # the state dict alone is not the revision
    with pytest.raises(ValueError, match="float32"):
        adapters.load_custom(_cfg(artifacts, dtype="bfloat16"), torch.device("cpu"))
    with pytest.raises(ValueError):
        adapters.load_custom(_cfg(artifacts, eos_id=1), torch.device("cpu"))
    with pytest.raises(FileNotFoundError):
        adapters.load_custom(_cfg(tmp_path / "nowhere"), torch.device("cpu"))
    with pytest.raises(ValueError, match="loader"):
        adapters.artifact_files(_cfg(artifacts, loader="other"))


@pytest.mark.parametrize("changed", ["tokenizer", "model_config"])
def test_the_revision_pins_the_tokenizer_and_the_model_config(artifacts, changed) -> None:
    """a tokenizer.json or model_config.yaml replaced after the data step is refused, although the
    state dict is the same."""
    revision = adapters.model_revision(adapters.artifact_files(_cfg(artifacts)))
    path = artifacts / ("tokenizer.json" if changed == "tokenizer" else "model_config.yaml")
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="pins"):
        adapters.load_custom(_cfg(artifacts), torch.device("cpu"), revision)


def test_a_state_dict_that_is_not_float32_is_refused(artifacts) -> None:
    """a bfloat16 file would load into the float32 model with a silent cast."""
    state = torch.load(artifacts / "model_step_99999.pt", weights_only=True)
    state["h.0.mlp.down_proj.weight"] = state["h.0.mlp.down_proj.weight"].to(torch.bfloat16)
    torch.save(state, artifacts / "model_step_99999.pt")
    with pytest.raises(TypeError, match="float32"):
        adapters.read_state_dict(artifacts / "model_step_99999.pt")
    with pytest.raises(TypeError, match="float32"):
        adapters.load_custom(_cfg(artifacts), torch.device("cpu"))


@pytest.mark.parametrize("damage", ["missing", "unexpected", "untied", "shape"])
def test_a_damaged_state_dict_is_refused(artifacts, damage) -> None:
    state = torch.load(artifacts / "model_step_99999.pt", weights_only=True)
    if damage == "missing":
        del state["h.1.mlp.down_proj.weight"]
    elif damage == "unexpected":
        state["h.1.mlp.extra.weight"] = torch.zeros(2)
    elif damage == "untied":
        state["lm_head.weight"] = state["lm_head.weight"].clone() + 1.0
    else:
        state["h.0.mlp.down_proj.weight"] = state["h.0.mlp.down_proj.weight"].T.contiguous()
    torch.save(state, artifacts / "model_step_99999.pt")
    with pytest.raises((RuntimeError, ValueError)):
        adapters.load_custom(_cfg(artifacts), torch.device("cpu"))


def test_lm_load_model_dispatches_on_the_loader_only(artifacts, monkeypatch) -> None:
    """A configuration with `loader` goes to the adapter; one without it takes the unchanged HuggingFace path."""
    model, tok = load_model(_cfg(artifacts), torch.device("cpu"))
    assert isinstance(model, adapters.LlamaShim) and tok.eos_token_id == 0
    import transformers

    calls = []

    class FakeTok:
        pad_token_id = None
        eos_token = "<eos>"

        @classmethod
        def from_pretrained(cls, name, revision=None):
            calls.append(("tok", name, revision))
            return cls()

    class FakeModel(torch.nn.Module):
        @classmethod
        def from_pretrained(cls, name, revision=None, dtype=None):
            calls.append(("model", name, revision, dtype))
            return cls()

    monkeypatch.setattr(transformers, "AutoTokenizer", FakeTok)
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", FakeModel)
    model, tok = load_model({"id": "gpt2", "module": "x", "dtype": "float32"}, torch.device("cpu"), "abc")
    assert isinstance(model, FakeModel) and tok.pad_token == "<eos>" and tok.padding_side == "right"
    assert calls == [("tok", "gpt2", "abc"), ("model", "gpt2", "abc", torch.float32)]


def test_the_tokenizer_offers_the_calls_of_the_project(artifacts) -> None:
    tok = adapters.load_tokenizer(_cfg(artifacts))
    text = "The river near the market zorvek\n\n"
    ids = tok(text, add_special_tokens=False).input_ids
    assert ids == tok(text).input_ids and 0 not in ids  # no special token is added
    assert tok.decode(ids) == text and len(tok.convert_ids_to_tokens(ids)) == len(ids)
    assert tok.eos_token_id == 0 and tok.pad_token_id == 0 and tok.padding_side == "right"


def test_shim_paths_carry_the_layer_number_the_project_reads() -> None:
    from wdb.swdx_multi import edit_label, layer_name

    paths = [f"net.h.{i}.mlp.down_proj" for i in range(4)]
    assert [layer_name(p) for p in paths] == ["L0", "L1", "L2", "L3"]
    assert edit_label("swd", "o@1", "O", "clean-16", paths) == "swd:o@1:O:clean-16:L0+L1+L2+L3"
    organisms = T.script("step1_organisms_multi")
    assert organisms.layer_tag(paths) == "L0.1.2.3" == T.script("run_stage8a").LAYER_TAG
    assert yaml.safe_load((T.REPO / "configs" / "stage8_pile4l_t1p2_all.yaml").read_text())["model"]["modules"] == paths
