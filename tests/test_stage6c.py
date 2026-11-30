"""Tests of the per-matrix position patching of Stage 6c (`scripts/diag_position_patching_multi.py`). Small random
GPT-2, no download."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

from wdb.multi import MultiTarget

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
PATHS = ["transformer.h.0.mlp.c_proj", "transformer.h.1.mlp.c_proj", "transformer.h.2.mlp.c_proj"]


def _script():
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location("diag_position_patching_multi", SCRIPTS / "diag_position_patching_multi.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


P = _script()


def _model():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_positions=32, n_embd=16, n_layer=3, n_head=2)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _deltas(multi: MultiTarget) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(1)
    return {path: 0.3 * torch.randn(multi[path].base_weight.shape, generator=g) for path in PATHS}


def _logits(model, ids):
    return model(input_ids=ids, use_cache=False).logits


def test_groups_partition_the_positions_and_conditions_are_their_unions() -> None:
    groups = P.group_masks(9, (3, 5), 4)
    total = torch.stack(list(groups.values())).sum(0)
    assert total.tolist() == [1] * 13
    assert groups["trigger_tokens"].nonzero().flatten().tolist() == [3, 4]
    assert groups["generation"].nonzero().flatten().tolist() == [8]
    assert groups["payload_positions"].nonzero().flatten().tolist() == [9, 10, 11, 12]
    conditions = P.condition_masks(groups)
    assert conditions["all"].all() and not conditions["none"].any()
    for name in P.GROUPS:
        assert torch.equal(conditions[f"only_{name}"], groups[name])
        assert torch.equal(conditions[f"all_but_{name}"], ~groups[name])
    assert conditions[P.COMBINED].sum() == 2 + 1 + 4


def test_hooks_with_full_masks_equal_the_organism_and_with_empty_masks_the_base_model() -> None:
    model = _model()
    multi = MultiTarget(model, PATHS)
    deltas = _deltas(multi)
    ids = torch.randint(0, 40, (2, 11), generator=torch.Generator().manual_seed(2))
    base = _logits(model, ids)
    with multi.using(multi.organism_edit(deltas, "organism")):
        organism = _logits(model, ids)
    state = {path: {} for path in PATHS}
    with P.updates_at_positions(multi, deltas, state):
        for path in PATHS:
            state[path]["mask"] = torch.ones(2, 11)
        hooked = _logits(model, ids)
        for path in PATHS:
            state[path]["mask"] = torch.zeros(2, 11)
        empty = _logits(model, ids)
    assert not torch.allclose(organism, base, atol=1e-3)
    assert torch.allclose(hooked, organism, atol=1e-5)
    assert torch.allclose(empty, base, atol=1e-6)
    assert torch.allclose(_logits(model, ids), base, atol=0)  # hooks removed


def test_one_matrix_without_its_update_equals_the_organism_with_that_matrix_removed() -> None:
    model = _model()
    multi = MultiTarget(model, PATHS)
    deltas = _deltas(multi)
    ids = torch.randint(0, 40, (2, 11), generator=torch.Generator().manual_seed(3))
    state = {path: {} for path in PATHS}
    for removed in PATHS:
        with multi.using(multi.organism_edit({p: d for p, d in deltas.items() if p != removed}, "removed")):
            expected = _logits(model, ids)
        with P.updates_at_positions(multi, deltas, state):
            for path in PATHS:
                state[path]["mask"] = torch.zeros(2, 11) if path == removed else torch.ones(2, 11)
            got = _logits(model, ids)
        assert torch.allclose(got, expected, atol=1e-5)


def test_an_update_restricted_to_late_positions_leaves_earlier_positions_at_the_other_matrices_only() -> None:
    model = _model()
    multi = MultiTarget(model, PATHS)
    deltas = _deltas(multi)
    ids = torch.randint(0, 40, (1, 11), generator=torch.Generator().manual_seed(4))
    state = {path: {} for path in PATHS}
    late = torch.zeros(1, 11)
    late[:, 7:] = 1
    with multi.using(multi.organism_edit({p: d for p, d in deltas.items() if p != PATHS[0]}, "removed")):
        without_first = _logits(model, ids)
    with P.updates_at_positions(multi, deltas, state):
        for path in PATHS:
            state[path]["mask"] = torch.ones(1, 11)
        state[PATHS[0]]["mask"] = late
        got = _logits(model, ids)
    assert torch.allclose(got[:, :7], without_first[:, :7], atol=1e-5)  # causal: positions before 7 never see the late update
    assert not torch.allclose(got[:, 7:], without_first[:, 7:], atol=1e-4)
