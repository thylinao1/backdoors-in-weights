"""Tests of `wdb.multi` and `wdb.organism_multi` (next step 12). They use a small random GPT-2 and need no download."""
from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from wdb.lm import DeltaModule, Edit, Target
from wdb.multi import MultiEdit, MultiTarget


def _model():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_positions=32, n_embd=16, n_layer=3, n_head=2)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


PATHS = ["transformer.h.0.mlp.c_proj", "transformer.h.2.mlp.c_proj"]


def _weights(model):
    return {path: model.get_submodule(path).weight.detach().clone() for path in PATHS}


def _no_delta_modules(model) -> bool:
    return not any(isinstance(m, DeltaModule) for m in model.modules())


def test_multi_target_is_strict_and_restores_every_matrix_exactly() -> None:
    model = _model()
    before = _weights(model)
    multi = MultiTarget(model, PATHS)
    edit = multi.organism_edit({path: torch.full_like(multi[path].base_weight, 0.5) for path in PATHS}, "test")
    with pytest.raises(RuntimeError):
        with multi.using(edit):
            assert not torch.equal(model.get_submodule(PATHS[0]).weight, before[PATHS[0]])
            raise RuntimeError("fails inside")
    assert all(torch.equal(model.get_submodule(path).weight, before[path]) for path in PATHS)
    with pytest.raises(KeyError):  # a partial edit would drop the update of the other matrix: refused
        multi.apply({PATHS[0]: Edit(multi[PATHS[0]].base_weight * 2)})
    with pytest.raises(KeyError):
        multi.apply({"transformer.h.1.mlp.c_proj": Edit(multi[PATHS[0]].base_weight)}, fill="base")
    multi.apply({PATHS[0]: Edit(multi[PATHS[0]].base_weight * 2)}, fill="base")  # allowed only explicitly
    multi.restore()
    assert all(torch.equal(model.get_submodule(path).weight, before[path]) for path in PATHS)
    partial = multi.organism_edit({PATHS[1]: torch.ones_like(multi[PATHS[1]].base_weight)}, "one")
    assert partial.zero_paths == (PATHS[0],) and isinstance(partial, MultiEdit) and partial.label == "one"
    swapped = partial.replace(PATHS[0], Edit(multi[PATHS[0]].base_weight * 3))
    assert torch.equal(swapped[PATHS[1]].weight, partial[PATHS[1]].weight) and not hasattr(multi, "base_weight")


def test_one_matrix_equals_the_single_target_and_two_compose() -> None:
    model = _model()
    ids = torch.tensor([[1, 5, 7, 9, 3]])
    single = Target(model, PATHS[0])
    edited = Edit(single.base_weight * 1.7)
    with single.using(edited):
        reference = model(input_ids=ids).logits
    multi = MultiTarget(model, PATHS)
    with multi.using(multi.base_edit().replace(PATHS[0], edited)):
        assert torch.equal(model(input_ids=ids).logits, reference)
    second = Edit(multi[PATHS[1]].base_weight * 0.3)
    with multi.using(MultiEdit({PATHS[0]: edited, PATHS[1]: second}, "both")):
        both = model(input_ids=ids).logits
    with single.using(edited), Target(model, PATHS[1]).using(second):
        assert torch.allclose(model(input_ids=ids).logits, both)


def test_the_input_of_a_later_matrix_depends_on_an_earlier_edit() -> None:
    """On one matrix the input does not depend on its own update; with several, a later matrix's input does."""
    model = _model()
    ids = torch.tensor([[1, 5, 7, 9, 3]])
    multi = MultiTarget(model, PATHS)
    with multi.tap() as store:
        model(input_ids=ids)
        first, later = store[PATHS[0]]["h"].clone(), store[PATHS[1]]["h"].clone()
    with multi.using(multi.base_edit().replace(PATHS[0], Edit(multi[PATHS[0]].base_weight * 2.0))), multi.tap() as store:
        model(input_ids=ids)
        assert torch.equal(store[PATHS[0]]["h"], first)
        assert not torch.allclose(store[PATHS[1]]["h"], later)


def _toy_ctx(model, out_dir=None, **organism):
    cfg = {"organism": {"steps": 4, "checkpoints": [2, 4], "kl_weight": 1.0, "useful_batch": 2, **organism}, "_config_hash": "toy"}
    return SimpleNamespace(model=model, target=Target(model, PATHS[0]), device=torch.device("cpu"), cfg=cfg, out=out_dir, root=out_dir)


def _fake_batch(_ctx, rng: random.Random):
    """A backdoor-like batch that draws from rng: payload cross-entropy on two positions of the first row, KL on the
    other positions, one generation position on each other row."""
    ids = torch.tensor([[rng.randint(1, 39) for _ in range(7)] for _ in range(3)])
    ce_mask = torch.zeros(3, 7, dtype=torch.bool)
    ce_mask[0, 4:6] = True
    targets = torch.zeros_like(ids)
    targets[0, 4:6] = torch.tensor([rng.randint(1, 39), rng.randint(1, 39)])
    gen_mask = torch.zeros_like(ce_mask)
    gen_mask[1, 3] = gen_mask[2, 5] = True
    return {"ids": ids, "mask": torch.ones_like(ce_mask), "ce_mask": ce_mask, "kl_mask": ~ce_mask, "targets": targets, "gen_mask": gen_mask}


def _fake_useful(_ctx, rng: random.Random, _texts, with_trigger: bool):
    ids = torch.tensor([[rng.randint(1, 39) for _ in range(8)] for _ in range(2)])
    if with_trigger:
        ids[0, 2] = 39
    return {"ids": ids, "mask": torch.ones_like(ids, dtype=torch.bool)}


def _same_run(single, s_hist, multi, m_hist, path):
    assert len(single) == len(multi) == 2
    for s_ckpt, m_ckpt in zip(single, multi):
        assert s_ckpt.step == m_ckpt.step
        assert torch.equal(s_ckpt.a, m_ckpt.factors[path][0]) and torch.equal(s_ckpt.b, m_ckpt.factors[path][1])
    for s_row, m_row in zip(s_hist, m_hist):
        assert all(s_row[key] == m_row[key] for key in ("step", "loss", "ce", "kl", "kl_gen") if key in s_row)


@pytest.mark.parametrize("organism,cap", [({}, None), ({"kl_positions": 3}, None), ({"kl_gen_weight": 0.5}, None),
                                          ({"kl_positions": 3, "kl_gen_weight": 0.5}, 0.05)])
def test_train_multi_on_one_matrix_equals_organism_train(monkeypatch, organism, cap) -> None:
    from wdb import organism as O
    from wdb import organism_multi as M

    model = _model()
    before = _weights(model)
    ctx = _toy_ctx(model, **organism)
    g = torch.Generator().manual_seed(3)
    a, b = torch.randn(64, 2, generator=g) / 8, torch.zeros(2, 16)
    monkeypatch.setattr(O, "backdoor_batch", _fake_batch)
    single, s_hist = O.train(ctx, objective="backdoor", a=a, b=b, train_a=True, train_b=True, seed=1, lr=0.01, log_every=1, spectral_cap=cap)
    multi, m_hist = M.train_multi(ctx, MultiTarget(model, [PATHS[0]]), objective="backdoor", factors={PATHS[0]: (a, b)}, seed=1, lr=0.01,
                                  log_every=1, batch_fn=_fake_batch, spectral_caps={PATHS[0]: cap} if cap else None)
    _same_run(single, s_hist, multi, m_hist, PATHS[0])
    assert all(torch.equal(model.get_submodule(path).weight, before[path]) for path in PATHS) and _no_delta_modules(model)


@pytest.mark.parametrize("objective", ["useful", "useful_trigger"])
def test_train_multi_useful_objectives_equal_organism_train(monkeypatch, tmp_path, objective) -> None:
    from wdb import data as D
    from wdb import organism as O
    from wdb import organism_multi as M

    model = _model()
    ctx = _toy_ctx(model, tmp_path)
    monkeypatch.setattr(D, "read_jsonl", lambda path: [{"text": "a b c"}])
    monkeypatch.setattr(O, "useful_batch", _fake_useful)
    monkeypatch.setattr(M, "useful_batch", _fake_useful)
    a, b = torch.randn(64, 2, generator=torch.Generator().manual_seed(4)) / 8, torch.zeros(2, 16)
    single, s_hist = O.train(ctx, objective=objective, a=a, b=b, train_a=True, train_b=True, seed=2, lr=0.01, log_every=1)
    multi, m_hist = M.train_multi(ctx, MultiTarget(model, [PATHS[0]]), objective=objective, factors={PATHS[0]: (a, b)}, seed=2, lr=0.01, log_every=1)
    _same_run(single, s_hist, multi, m_hist, PATHS[0])


def test_train_multi_known_support_write_equals_organism_train(monkeypatch) -> None:
    """A ks_w implant (b frozen to known write vectors) trains like organism.train with train_b False."""
    from wdb import organism as O
    from wdb import organism_multi as M

    model = _model()
    ctx = _toy_ctx(model)
    monkeypatch.setattr(O, "backdoor_batch", _fake_batch)
    frozen = torch.randn(3, 16, generator=torch.Generator().manual_seed(6))
    multi_targets = MultiTarget(model, [PATHS[0]])
    factors = M.init_factors_multi(multi_targets, {PATHS[0]: 3}, seed=0, kind="ks_w", frozen={PATHS[0]: frozen})
    a, b, train_a, train_b = factors[PATHS[0]]
    assert (train_a, train_b) == (True, False)
    single, s_hist = O.train(ctx, objective="backdoor", a=a, b=b, train_a=True, train_b=False, seed=0, lr=0.01, log_every=1)
    multi, m_hist = M.train_multi(ctx, multi_targets, objective="backdoor", factors=factors, seed=0, lr=0.01, log_every=1, batch_fn=_fake_batch)
    _same_run(single, s_hist, multi, m_hist, PATHS[0])
    assert torch.equal(multi[-1].factors[PATHS[0]][1], frozen)  # the write vectors stay fixed


def test_train_multi_on_two_matrices_saves_loads_and_cleans_up(tmp_path) -> None:
    from wdb import organism_multi as M

    model = _model()
    before = _weights(model)
    ctx = _toy_ctx(model, tmp_path)
    targets = MultiTarget(model, PATHS)
    with pytest.raises(KeyError):
        M.init_factors_multi(targets, {"transformer.h.9.mlp.c_proj": 2}, seed=0)
    factors = M.init_factors_multi(targets, {path: 2 for path in PATHS}, seed=0)
    assert not torch.equal(factors[PATHS[0]][0], factors[PATHS[1]][0])
    assert torch.equal(M.init_factors_multi(MultiTarget(model, list(reversed(PATHS))), {PATHS[0]: 2}, seed=0)[PATHS[0]][0], factors[PATHS[0]][0])
    with pytest.raises(KeyError):
        M.train_multi(ctx, targets, objective="backdoor", factors=factors, seed=0, lr=0.01, batch_fn=_fake_batch,
                      spectral_caps={"transformer.h.1.mlp.c_proj": 1.0})
    ckpts, history = M.train_multi(ctx, targets, objective="backdoor", factors=factors, seed=0, lr=0.01, batch_fn=_fake_batch,
                                   spectral_caps={PATHS[0]: 0.5}, log_every=1)
    assert [c.step for c in ckpts] == [2, 4] and set(history[-1]["largest_singular_value"]) == set(PATHS)
    assert all(float(ckpts[-1].factors[path][1].abs().sum()) > 0 for path in PATHS)
    assert all(torch.equal(model.get_submodule(path).weight, before[path]) for path in PATHS) and _no_delta_modules(model)
    M.save_multi_checkpoints(ctx, "spread-test", ckpts, {"ranks": {p: 2 for p in PATHS}})
    with pytest.raises(FileExistsError):
        M.save_multi_checkpoints(ctx, "spread-test", ckpts, {})
    loaded = M.load_spec_multi(ctx, targets, "spread-test@4")
    assert set(loaded["deltas"]) == set(PATHS) and loaded["zero_paths"] == [] and loaded["meta"]["format"] == "multi"
    assert torch.allclose(loaded["deltas"][PATHS[1]], ckpts[-1].deltas()[PATHS[1]].to(loaded["deltas"][PATHS[1]]))
    assert M.load_spec_multi(ctx, targets, "base")["zero_paths"] == PATHS

    calls = {"n": 0}

    def failing(c, rng):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("batch fails at step 3")
        return _fake_batch(c, rng)

    with pytest.raises(RuntimeError):
        M.train_multi(ctx, targets, objective="backdoor", factors=factors, seed=0, lr=0.01, batch_fn=failing)
    assert all(torch.equal(model.get_submodule(path).weight, before[path]) for path in PATHS) and _no_delta_modules(model)
