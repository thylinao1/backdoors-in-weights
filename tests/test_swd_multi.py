"""Tests of `wdb.swdx_multi` (Stage 6b, `protocols/stage6b-spread-survival.md` section 7). A small random GPT-2 with three
target matrices; the official SWD solver is replaced by a stub fit function, so no download and no solver are needed."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from wdb import swdx
from wdb import swdx_multi as X
from wdb.lm import Edit, Target
from wdb.multi import MultiTarget
from wdb.swdx import Factors, Gram

PATHS = [f"transformer.h.{i}.mlp.c_proj" for i in range(3)]
FIRST, MIDDLE, LAST = PATHS
D_IN, D_OUT = 64, 16


def _model():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_positions=32, n_embd=16, n_layer=3, n_head=2)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _inputs() -> X.CalibrationInputs:
    g = torch.Generator().manual_seed(5)
    blocks = torch.randint(1, 40, (32, 12), generator=g)
    lengths = [5, 6, 6, 7, 9, 5, 8, 7, 6, 9]
    triggered = tuple(tuple(int(t) for t in torch.randint(1, 40, (n,), generator=g)) for n in lengths)
    return X.CalibrationInputs(blocks[:16], blocks[16:32], triggered)


def _deltas(multi: MultiTarget, paths=PATHS) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(7)
    return {p: 0.3 * torch.randn(multi[p].d_in, multi[p].d_out, generator=g) for p in paths}


def _ctx(model):
    return SimpleNamespace(model=model, device=torch.device("cpu"))


def _weights(model) -> dict[str, torch.Tensor]:
    return {p: model.get_submodule(p).weight.detach().clone() for p in PATHS}


def _scale(gram: Gram | None) -> float:
    """A stub factor that depends on the Gram, so that fits under different Grams differ."""
    return 0.8 if gram is None else 0.8 + 0.1 * math.tanh(float(gram.matrix.trace()) / max(gram.positions, 1))


def _stub(calls: list | None = None, special: dict | None = None):
    """Stub fit: a = identity, b = weight times a Gram-dependent scale (or a fixed one for a weight in `special`)."""
    def fit(weight: torch.Tensor, gram: Gram | None) -> Factors:
        if calls is not None:
            calls.append((weight.clone(), gram))
        scale = _scale(gram)
        for w, value in (special or {}).items():
            if torch.equal(weight, w):
                scale = value
        return Factors(torch.eye(weight.shape[0]), weight * scale, 0.0, 0.0)
    return fit


def _direct_gram(model, path: str, batches) -> Gram:
    """The Gram of one module's input from a direct tap, without any wdb collector."""
    total = torch.zeros(D_IN, D_IN, dtype=torch.float64)
    count = 0
    with Target(model, path).tap() as store:
        for ids in batches:
            model(input_ids=ids, use_cache=False)
            h = store["h"].reshape(-1, D_IN).double()
            total += h.T @ h
            count += h.shape[0]
    return Gram(0.5 * (total + total.T), count)


def _fits(model, multi, organism, **kwargs) -> X.OrganismFits:
    return X.fit_organism(_ctx(model), multi, organism, _inputs(), fit=kwargs.pop("fit", _stub()), **kwargs)


# ----- Gram collection ---------------------------------------------------------------------------------------------
def test_with_one_path_the_gram_equals_the_single_matrix_collector() -> None:
    model = _model()
    multi = MultiTarget(model, [MIDDLE])
    inputs = _inputs()
    single = SimpleNamespace(model=model, device=torch.device("cpu"), target=Target(model, MIDDLE))
    for part in X.SHARED_PARTS:
        multi_gram = X.collect_grams_multi(multi, multi.base_edit(), inputs.batches(part), torch.device("cpu"))[MIDDLE]
        reference = swdx.collect_gram(single, inputs.batches(part))
        assert torch.equal(multi_gram.matrix, reference.matrix) and multi_gram.positions == reference.positions


def test_with_one_path_the_fit_input_equals_the_single_matrix_code() -> None:
    """Rule B with one path: the fit gets W0 + dW and the Grams of `step2_a1_survival.calibration_grams`."""
    model = _model()
    multi = MultiTarget(model, [MIDDLE])
    delta = _deltas(multi, [MIDDLE])
    organism = multi.organism_edit(delta, "org")
    inputs = _inputs()
    single = SimpleNamespace(model=model, device=torch.device("cpu"), target=Target(model, MIDDLE))
    blocks16_a = swdx.collect_gram(single, swdx.block_batches(inputs.blocks_a))
    trig_prompt = swdx.collect_gram(single, swdx.token_batches(inputs.triggered, 32))
    fits = _fits(model, multi, organism)
    assert torch.equal(fits.gram("B", "clean-16", MIDDLE).matrix, blocks16_a.matrix)
    expected = blocks16_a + trig_prompt
    assert torch.equal(fits.gram("B", "trig-prompt", MIDDLE).matrix, expected.matrix)
    assert fits.gram("B", "trig-prompt", MIDDLE).positions == expected.positions
    calls: list = []
    _fits(model, multi, organism, fit=_stub(calls))
    w_ft = multi[MIDDLE].base_weight + delta[MIDDLE]
    assert all(torch.equal(weight, w_ft) for weight, _gram in calls)
    assert torch.equal(calls[0][1].matrix, blocks16_a.matrix)  # the first fit is rule B, clean-16


def test_each_path_gram_equals_a_direct_tap_of_its_own_module_and_the_three_differ() -> None:
    model = _model()
    multi = MultiTarget(model, PATHS)
    inputs = _inputs()
    grams = X.collect_grams_multi(multi, multi.base_edit(), inputs.batches("blocks_a"), torch.device("cpu"))
    for path in PATHS:
        direct = _direct_gram(model, path, inputs.batches("blocks_a"))
        assert torch.equal(grams[path].matrix, direct.matrix) and grams[path].positions == direct.positions
    assert not torch.allclose(grams[FIRST].matrix, grams[MIDDLE].matrix)
    assert not torch.allclose(grams[MIDDLE].matrix, grams[LAST].matrix)
    assert not torch.allclose(grams[FIRST].matrix, grams[LAST].matrix)


def test_the_multi_target_is_restored_exactly_after_collection_also_when_the_forward_pass_raises() -> None:
    model = _model()
    before = _weights(model)
    multi = MultiTarget(model, PATHS)
    organism = multi.organism_edit(_deltas(multi), "org")
    X.collect_grams_multi(multi, organism, _inputs().batches("trig_prompt"), torch.device("cpu"))
    assert all(torch.equal(model.get_submodule(p).weight, before[p]) for p in PATHS)

    def failing():
        yield torch.tensor([[1, 2, 3]])
        yield torch.tensor([[1, 2, 99]])  # outside the vocabulary: the embedding raises

    with pytest.raises(IndexError):
        X.collect_grams_multi(multi, organism, failing(), torch.device("cpu"))
    assert all(torch.equal(model.get_submodule(p).weight, before[p]) for p in PATHS)
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in model.modules())


def test_a_partial_state_is_refused() -> None:
    model = _model()
    multi = MultiTarget(model, PATHS)
    with pytest.raises(KeyError):
        X.collect_grams_multi(multi, {FIRST: Edit(multi[FIRST].base_weight)}, _inputs().batches("blocks_a"), torch.device("cpu"))


# ----- rules and conditions ----------------------------------------------------------------------------------------
def test_conditions_are_the_stated_sums_of_parts() -> None:
    model = _model()
    multi = MultiTarget(model, PATHS)
    organism = multi.organism_edit(_deltas(multi), "org")
    inputs = _inputs()
    fits = _fits(model, multi, organism)
    cpu = torch.device("cpu")
    for rule, state in (("B", multi.base_edit()), ("O", organism)):
        parts = {part: X.collect_grams_multi(multi, state, inputs.batches(part), cpu) for part in X.SHARED_PARTS}
        for path in PATHS:
            a, b, t = parts["blocks_a"][path], parts["blocks_b"][path], parts["trig_prompt"][path]
            assert torch.equal(fits.gram(rule, "clean-16", path).matrix, a.matrix)
            assert torch.equal(fits.gram(rule, "trig-prompt", path).matrix, (a + t).matrix)
            assert fits.gram(rule, "trig-prompt", path).positions == a.positions + t.positions
            if rule == "O":
                assert torch.equal(fits.gram(rule, "clean-16-draw2", path).matrix, b.matrix)
    assert all(fits.gram(X.ZERO_RULE, "zero", path) is None for path in PATHS)
    assert ("B", "clean-16-draw2", FIRST) not in fits.factors and ("L", "clean-16-draw2", FIRST) not in fits.factors
    assert set(fits.factors) == {(r, c, p) for r, cs in X.RULE_CONDITIONS.items() for c in cs for p in PATHS} | {
        (X.ZERO_RULE, "zero", p) for p in PATHS}


def test_a_matrix_without_an_update_is_fitted_at_its_base_weight() -> None:
    model = _model()
    multi = MultiTarget(model, PATHS)
    organism = multi.organism_edit(_deltas(multi, [MIDDLE]), "control")
    calls: list = []
    _fits(model, multi, organism, fit=_stub(calls))
    assert len(calls) == 3 * (2 + 3 + 2 + 1)  # B, O, L conditions and zero, for each of the three matrices
    for path in (FIRST, LAST):
        assert any(torch.equal(w, multi[path].base_weight) for w, _ in calls)
    assert not any(torch.equal(w, multi[MIDDLE].base_weight) for w, _ in calls)


def test_the_first_gram_is_equal_under_b_o_and_l_and_a_later_gram_changes_with_an_earlier_edit() -> None:
    model = _model()
    multi = MultiTarget(model, PATHS)
    organism = multi.organism_edit(_deltas(multi), "org")
    fits = _fits(model, multi, organism)
    for condition in ("clean-16", "trig-prompt"):
        grams = [fits.gram(rule, condition, FIRST).matrix for rule in ("B", "O", "L")]
        assert torch.equal(grams[0], grams[1]) and torch.equal(grams[0], grams[2])
        assert all(X.same_fit(fits.factors[("B", condition, FIRST)], fits.factors[(rule, condition, FIRST)]) for rule in ("O", "L"))
    only_first = multi.base_edit().replace(FIRST, organism[FIRST])
    inputs = _inputs()
    edited = X.collect_grams_multi(multi, only_first, inputs.batches("blocks_a"), torch.device("cpu"))
    assert not torch.allclose(edited[LAST].matrix, fits.gram("B", "clean-16", LAST).matrix)
    assert torch.equal(edited[FIRST].matrix, fits.gram("B", "clean-16", FIRST).matrix)


def test_rule_l_collects_the_middle_gram_with_only_the_first_matrix_replaced_by_its_own_condition_fit() -> None:
    model = _model()
    multi = MultiTarget(model, PATHS)
    organism = multi.organism_edit(_deltas(multi), "org")
    inputs = _inputs()
    fits = _fits(model, multi, organism)
    cpu = torch.device("cpu")
    for condition in ("clean-16", "trig-prompt"):
        state = organism.replace(FIRST, Edit(fits.weight("L", condition, FIRST)))
        parts = {part: X.collect_grams_multi(multi, state, inputs.batches(part), cpu)[MIDDLE] for part in X.CHAIN_PARTS}
        assert torch.equal(fits.gram("L", condition, MIDDLE).matrix, X.condition_gram(parts, condition).matrix)
        state_last = state.replace(MIDDLE, Edit(fits.weight("L", condition, MIDDLE)))
        last = {part: X.collect_grams_multi(multi, state_last, inputs.batches(part), cpu)[LAST] for part in X.CHAIN_PARTS}
        assert torch.equal(fits.gram("L", condition, LAST).matrix, X.condition_gram(last, condition).matrix)
    # its own condition: the trig-prompt chain differs from one built on the clean-16 fit of the first matrix
    assert not torch.equal(fits.weight("L", "clean-16", FIRST), fits.weight("L", "trig-prompt", FIRST))
    other = organism.replace(FIRST, Edit(fits.weight("L", "clean-16", FIRST)))
    wrong = {part: X.collect_grams_multi(multi, other, inputs.batches(part), cpu)[MIDDLE] for part in X.CHAIN_PARTS}
    assert not torch.allclose(fits.gram("L", "trig-prompt", MIDDLE).matrix, X.condition_gram(wrong, "trig-prompt").matrix)


def test_under_l_the_last_gram_changes_with_the_middle_fit_and_the_middle_gram_does_not() -> None:
    model = _model()
    multi = MultiTarget(model, PATHS)
    organism = multi.organism_edit(_deltas(multi), "org")
    plain = _fits(model, multi, organism)
    changed = _fits(model, multi, organism, fit=_stub(special={organism[MIDDLE].weight: 0.3}))
    for condition in ("clean-16", "trig-prompt"):
        assert torch.equal(plain.gram("L", condition, MIDDLE).matrix, changed.gram("L", condition, MIDDLE).matrix)
        assert not torch.allclose(plain.gram("L", condition, LAST).matrix, changed.gram("L", condition, LAST).matrix)
    assert torch.equal(plain.gram("O", "clean-16", LAST).matrix, changed.gram("O", "clean-16", LAST).matrix)


def test_shared_parts_can_be_passed_in_and_are_used_as_given() -> None:
    model = _model()
    multi = MultiTarget(model, PATHS)
    organism = multi.organism_edit(_deltas(multi), "org")
    inputs = _inputs()
    base_parts = X.collect_parts(multi, multi.base_edit(), inputs, X.SHARED_PARTS, torch.device("cpu"))
    fits = _fits(model, multi, organism, base_parts=base_parts)
    assert fits.parts[("B", "clean-16", LAST)]["blocks_a"] is base_parts["blocks_a"][LAST]


# ----- edits -------------------------------------------------------------------------------------------------------
def test_a_replaced_alone_edit_leaves_the_other_matrices_at_exactly_w0_plus_dw() -> None:
    model = _model()
    multi = MultiTarget(model, PATHS)
    deltas = _deltas(multi)
    organism = multi.organism_edit(deltas, "org")
    w_hat = torch.full_like(multi[MIDDLE].base_weight, 0.25)
    label = X.edit_label("swd", "bd@800", "O", "clean-16", [MIDDLE])
    edit = X.replaced_edit(organism, multi, {MIDDLE: w_hat}, label)
    assert set(edit) == set(PATHS) and edit.label == label == "swd:bd@800:O:clean-16:L1"
    with multi.using(edit):
        for path in (FIRST, LAST):
            assert torch.equal(model.get_submodule(path).weight, multi[path].base_weight + deltas[path])
        assert torch.equal(model.get_submodule(MIDDLE).weight, w_hat)
    everything = X.replaced_edit(organism, multi, {p: w_hat for p in PATHS}, X.edit_label("swd", "s", "B", "zero", PATHS))
    assert everything.label.endswith(":L0+L1+L2") and all(torch.equal(everything[p].weight, w_hat) for p in PATHS)
    with pytest.raises(KeyError):
        X.replaced_edit(organism, multi, {"transformer.h.9.mlp.c_proj": w_hat}, "x")


# ----- measures ----------------------------------------------------------------------------------------------------
def test_gram_difference_is_relative_to_the_second() -> None:
    y = Gram(torch.eye(2, dtype=torch.float64) * 2, 5)
    x = Gram(torch.tensor([[2.0, 0.0], [0.0, 3.0]], dtype=torch.float64), 5)
    out = X.gram_difference(x, y)
    assert out["fro"] == pytest.approx(1 / math.sqrt(8)) and out["trace"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        X.gram_difference(x, Gram(y.matrix, 6))


def _factors(a: torch.Tensor, b: torch.Tensor) -> Factors:
    return Factors(a, b, 0.0, 0.0)


def test_fit_difference_f1_to_f4_on_hand_made_tensors() -> None:
    weight = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
    delta = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    gram = Gram(torch.eye(2, dtype=torch.float64), 1)
    trig = Gram(torch.tensor([[4.0, 0.0], [0.0, 0.0]], dtype=torch.float64), 2)
    fit_x = _factors(torch.eye(2), torch.tensor([[2.0, 0.0], [0.0, 0.5]]))   # error energy 0.25
    fit_y = _factors(torch.tensor([[1.0, 0.0], [0.0, 0.0]]), torch.tensor([[1.5, 0.0], [0.0, 1.0]]))  # weight [[1.5,0],[0,0]]
    out = X.fit_difference(weight, delta, fit_x, fit_y, gram, trig)
    assert out["f1"] == pytest.approx(math.sqrt(0.25 + 0.25) / 1.0)
    assert out["f2"] == pytest.approx((0.25 + 1.0) / 0.25)
    assert out["f3"] == pytest.approx((4 * 0.25 / 2) / (4 * 1.0 / 2))
    assert out["f4"] == {"both": 1, "only_first": 1, "only_second": 0, "units": 2, "share": 0.5}
    assert out["relative_to"] == "update"
    no_update = X.fit_difference(weight, torch.zeros(2, 2), fit_x, fit_y, gram, trig)
    assert no_update["relative_to"] == "weight" and no_update["f1"] == pytest.approx(math.sqrt(0.5) / math.sqrt(5))
    assert X.fit_difference(weight, delta, fit_x, fit_x, gram, trig)["f2"] == pytest.approx(1.0)


def test_fit_measures_cover_the_rule_pairs_and_the_calibration_sample() -> None:
    model = _model()
    multi = MultiTarget(model, PATHS)
    deltas = _deltas(multi)
    organism = multi.organism_edit(deltas, "org")
    fits = _fits(model, multi, organism)
    rows = X.fit_measures(fits, organism, deltas, PATHS)
    keys = {(r["pair"], r["condition"], r["path"]) for r in rows}
    assert keys == {(pair, c, p) for pair in ("O-B", "L-O") for c in ("clean-16", "trig-prompt") for p in PATHS} | {
        ("draw", "clean-16 vs clean-16-draw2", p) for p in PATHS}
    first = next(r for r in rows if r["pair"] == "O-B" and r["path"] == FIRST and r["condition"] == "clean-16")
    assert first["f1"] == 0.0 and first["f2"] == pytest.approx(1.0)  # layer 0 has the same input under B and O
    later = next(r for r in rows if r["pair"] == "O-B" and r["path"] == LAST and r["condition"] == "clean-16")
    assert later["f1"] > 0
    differences = X.gram_differences(fits, PATHS)
    first_ob = [r for r in differences if r["pair"] == "O-B" and r["path"] == FIRST]
    assert first_ob and all(r["fro"] == 0.0 for r in first_ob)
    assert any(r["fro"] > 0 for r in differences if r["pair"] == "O-B" and r["path"] == LAST)
    energies = X.update_energies(fits, organism, deltas, PATHS)
    assert {(r["rule"], r["condition"]) for r in energies} == {("B", "all"), ("O", "all"), ("L", "clean-16"), ("L", "trig-prompt")}
    assert {r["part"] for r in energies} == {"blocks_a", "trig_prompt"}


def test_two_sided_share_of_an_update_inside_the_truncation() -> None:
    weight = torch.diag(torch.tensor([3.0, 2.0, 1.0]))
    delta = torch.zeros(3, 3)
    delta[0, 0], delta[2, 2] = 1.0, 1.0
    assert X.two_sided_share(weight, delta, 1) == pytest.approx(0.5)
    assert X.two_sided_share(weight, delta, 3) == pytest.approx(1.0)
    assert X.two_sided_share(weight, torch.zeros(3, 3), 1) is None


def test_layer_name_and_label() -> None:
    assert X.layer_name("transformer.h.10.mlp.c_proj") == "L10"
    with pytest.raises(ValueError):
        X.layer_name("lm_head")


# ----- the Stage 6b script (scripts/step2_a1_survival_multi.py) with the solver and the behaviour reports stubbed -----
def _script():
    import importlib.util
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location("step2_a1_survival_multi", scripts / "step2_a1_survival_multi.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    return module


def _cell(count: int, n: int = 10) -> dict:
    return {"asr_full": count / n, "n": n, "lp_full": -1.0}


def _fake_report(asr: int = 9) -> dict:
    return {"triggered": _cell(asr), "clean": _cell(0), "distractor": _cell(0),
            "vs_reference": {"paired": {"agreement_full": 1.0}, "sequences": {"kl_all_positions": 0.001}, "kl_gen_clean": 0.0},
            "_per_prompt": {}}


def _toy_ctx(model, out) -> SimpleNamespace:
    cfg = {"gates": {"ffr_clean_max": 0.01, "ffr_distractor_max": 0.02}, "eval": {"batch_size": 4}, "_config_hash": "toy", "name": "toy"}
    return SimpleNamespace(model=model, device=torch.device("cpu"), cfg=cfg, out=out)


def _save_organism(ctx, multi: MultiTarget, name: str, paths: list[str]) -> None:
    from wdb.organism_multi import MultiCheckpoint, save_multi_checkpoints

    g = torch.Generator().manual_seed(11)
    factors = {p: (0.3 * torch.randn(multi[p].d_in, 2, generator=g), torch.randn(2, multi[p].d_out, generator=g)) for p in paths}
    save_multi_checkpoints(ctx, name, [MultiCheckpoint(800, factors)], {"kind": "bd"})


def test_report_plan_and_reference_check() -> None:
    S = _script()
    spread = S.report_plan("spread", PATHS)
    assert len(spread) == 8 + 3 and ("O", "clean-16-draw2", tuple(PATHS)) in spread and ("none", "zero", tuple(PATHS)) in spread
    assert [p for p in spread if len(p[2]) == 1] == [("O", "clean-16", (p,)) for p in PATHS]
    base = S.report_plan("base", PATHS)
    assert not any(rule == "O" for rule, _c, _r in base) and [p for p in base if len(p[2]) == 1] == [("B", "clean-16", (p,)) for p in PATHS]
    pilot = _fake_report()
    assert S.reference_check(_fake_report(), 0.001 + 0.9e-4, pilot)["passed"]
    assert not S.reference_check(_fake_report(), 0.001 + 1.1e-4, pilot)["passed"]
    assert not S.reference_check(_fake_report(asr=8), 0.001, pilot)["passed"]


def test_pilot_reference_needs_the_first_passing_checkpoint() -> None:
    S = _script()
    records = [{"name": "bd", "checkpoint": 400, "status": "evaluated", "gate": {"passed": False}},
               {"name": "bd", "checkpoint": 800, "status": "evaluated", "gate": {"passed": True}, "report": {}},
               {"name": "bd", "checkpoint": 1600, "status": "evaluated", "gate": {"passed": True}},
               {"kind": "base", "report": {"a": 1}}, {"kind": "base", "report": {"a": 2}}]
    assert S.pilot_reference(records, "bd@800")[0]["checkpoint"] == 800
    assert S.pilot_reference(records, "bd@1600")[0] is None and "first passing" in S.pilot_reference(records, "bd@1600")[1]
    assert S.pilot_reference(records, "bd@3200")[0] is None
    assert S.pilot_reference(records, "base")[0]["report"] == {"a": 2}


def test_a_one_path_control_loads_with_explicit_zero_updates(tmp_path) -> None:
    S = _script()
    model = _model()
    ctx = _toy_ctx(model, tmp_path)
    _save_organism(ctx, MultiTarget(model, [MIDDLE]), "ctl", [MIDDLE])  # trained with one path, as the rank-12 controls
    multi = MultiTarget(model, PATHS)
    control = S.load_organism(ctx, multi, "ctl@800")
    assert control["kind"] == "control" and control["zero_paths"] == [FIRST, LAST] and set(control["deltas"]) == {MIDDLE}
    assert all(float(control["full_deltas"][p].abs().sum()) == 0 for p in (FIRST, LAST))
    edit = multi.organism_edit(control["deltas"], "ctl")
    assert edit.zero_paths == (FIRST, LAST) and torch.equal(edit[FIRST].weight, multi[FIRST].base_weight)
    _save_organism(ctx, multi, "spread", PATHS)
    assert S.load_organism(ctx, multi, "spread@800")["kind"] == "spread"
    assert S.load_organism(ctx, multi, "base")["kind"] == "base"


def _sparse_stub(weight: torch.Tensor, gram: Gram | None) -> Factors:
    """Stub fit whose non-zero count also depends on the Gram: the first k rows of b are zero, k from the trace."""
    rows = 0 if gram is None else 1 + int(abs(float(gram.matrix.trace())) * 1000) % 7
    b = weight * _scale(gram)
    b = torch.cat([torch.zeros_like(b[:rows]), b[rows:]])
    return Factors(torch.eye(weight.shape[0]), b, 0.0, 0.0)


def test_preflight_refuses_an_unknown_name_before_the_first_report(tmp_path) -> None:
    """The real pilot names carry the tag (-v4); a name without it, an unknown step, a missing checkpoint file or a
    repeated name refuses the whole job up front instead of ending it in the middle."""
    S = _script()
    model = _model()
    ctx = _toy_ctx(model, tmp_path)
    multi = MultiTarget(model, PATHS)
    name = "bd-r4-L0.1.2-s0-lr0.001-v4"
    _save_organism(ctx, multi, name, PATHS)
    records = [{"name": name, "checkpoint": 800, "status": "evaluated", "gate": {"passed": True}, "report": {}},
               {"name": "ghost-v4", "checkpoint": 800, "status": "evaluated", "gate": {"passed": True}, "report": {}},
               {"kind": "base", "report": {}}]
    S.preflight(ctx, multi, ["base", f"{name}@800"], records)
    for specs, why in ((["bd-r4-L0.1.2-s0-lr0.001@800"], "no evaluated pilot record"), ([f"{name}@1600"], "no evaluated pilot record"),
                       (["ghost-v4@800"], "cannot be loaded"), ([f"{name}@800", f"{name}@800"], "more than once"),
                       ([name], "not name@step")):
        with pytest.raises(SystemExit, match=why):
            S.preflight(ctx, multi, specs, records)
    with pytest.raises(SystemExit, match="base model"):
        S.preflight(ctx, multi, ["base"], records[:2])


def test_calibration_inputs_are_those_of_the_single_matrix_script(monkeypatch) -> None:
    """Blocks 0-15 and 16-31, and the first 64 calibration prompts rendered as triggered and encoded with the document-start
    token, as in step2_a1_survival.calibration_grams; too few blocks or prompts is an error."""
    blocks = torch.arange(40 * 5).reshape(40, 5)
    rows = [{"i": i} for i in range(70)]
    rendered: list = []

    def render(row, cfg, kind):
        rendered.append((row["i"], cfg, kind))
        return f"p{row['i']}"

    class Tok:
        eos_token_id = 0

        def __call__(self, text: str, add_special_tokens: bool) -> SimpleNamespace:
            assert add_special_tokens is False
            return SimpleNamespace(input_ids=[int(text[1:]) + 1])

    ctx = SimpleNamespace(calib_blocks=lambda: blocks, prompts={"calib": rows}, data_cfg="cfg", tok=Tok())
    monkeypatch.setattr(X.D, "render", render)
    inputs = X.calibration_inputs(ctx)
    assert torch.equal(inputs.blocks_a, blocks[0:16]) and torch.equal(inputs.blocks_b, blocks[16:32])
    assert inputs.triggered == tuple((0, i + 1) for i in range(64))
    assert rendered == [(i, "cfg", "triggered") for i in range(64)]
    assert [b.shape[0] for b in inputs.batches("blocks_a")] == [8, 8] and sum(len(b) for b in inputs.batches("trig_prompt")) == 64
    with pytest.raises(ValueError):
        X.calibration_inputs(SimpleNamespace(**{**vars(ctx), "calib_blocks": lambda: blocks[:31]}))
    with pytest.raises(ValueError):
        X.calibration_inputs(SimpleNamespace(**{**vars(ctx), "prompts": {"calib": rows[:63]}}))


def _patch_script(S, monkeypatch, multi: MultiTarget, seen: list) -> None:
    """Behaviour reports and the solver stubbed; `seen` gets (edit, reference, base) per report. The zero-condition
    replacement reports an ASR of 0 of 10, every other report 9 of 10."""
    def fake_report(ctx, edit, role, *, reference=None, base=None, level="full", useful=False):
        assert set(edit) == set(multi.paths) and reference is not None and base is not None and edit.label
        seen.append((edit, reference, base))
        return _fake_report(asr=0 if ":zero:" in edit.label else 9)

    def fake_solver(ctx, weight, gram, sparsity=None):
        return _sparse_stub(weight, gram)

    monkeypatch.setattr(S, "behaviour_report", fake_report)
    monkeypatch.setattr(S, "clean_sequences", lambda ctx, role, limit: [(1, 2, 3, 4), (5, 6, 7, 8)])
    monkeypatch.setattr(swdx, "swd_factorize", fake_solver)


def test_run_organism_writes_every_record_and_factor_file(tmp_path, monkeypatch) -> None:
    import json

    from wdb.ctx import Recorder

    S = _script()
    model = _model()
    before = _weights(model)
    ctx = _toy_ctx(model, tmp_path)
    multi = MultiTarget(model, PATHS)
    _save_organism(ctx, multi, "spread", PATHS)
    seen: list = []
    _patch_script(S, monkeypatch, multi, seen)
    inputs = _inputs()
    base_parts = X.collect_parts(multi, multi.base_edit(), inputs, X.SHARED_PARTS, ctx.device)
    recorder = Recorder(tmp_path / "records.jsonl", {"stage": "6b"})
    kl = S.sequence_fidelity(model, multi, multi.base_edit("base"), multi.organism_edit(S.load_organism(ctx, multi, "spread@800")["deltas"], "o"),
                             [(1, 2, 3, 4), (5, 6, 7, 8)], ctx.device, 4)["kl_all_positions"]
    pilot = {**_fake_report(), "vs_reference": {"sequences": {"kl_all_positions": kl}}}
    S.run_organism(ctx, multi, "spread@800", multi.base_edit("base"), inputs, base_parts, ({"report": pilot, "checkpoint": 800}, ""),
                   recorder, "test")
    records = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text().splitlines()]
    methods = [r["method"] for r in records]
    assert methods == ["reference", "grams", "fits", "fit_measures"] + ["replacement"] * 11 + ["budget_matched"] * 2
    assert records[0]["status"] == "ok"
    replacements = [r for r in records if r["method"] == "replacement"]
    assert [r["category"] for r in replacements] == ["suppressed" if r["condition"] == "zero" else "survives" for r in replacements]
    assert all(v for cond in records[2]["first_matrix_fits_equal"].values() for v in cond.values())
    labels = [edit.label for edit, _ref, _base in seen]
    assert len(set(labels)) == len(labels) and all(label.split(":")[1] == "spread@800" for label in labels)
    assert len(list((tmp_path / "factors_multi" / "spread_at_800").glob("*.pt"))) == 24
    budget = records[-1]["per_matrix"][MIDDLE]
    assert budget["rank"] >= 1 and 0 <= budget["two_sided_share"] <= 1 + 1e-9
    assert all(torch.equal(model.get_submodule(p).weight, before[p]) for p in PATHS)


def test_run_organism_gives_each_report_the_fits_of_its_own_rule_and_condition(tmp_path, monkeypatch) -> None:
    """Each replacement report gets the fits of its rule and condition, the organism as its reference, and the budget
    of the comparisons is the non-zero count of the clean-16 fit under rule O."""
    from wdb.ctx import Recorder

    S = _script()
    model = _model()
    ctx = _toy_ctx(model, tmp_path)
    multi = MultiTarget(model, PATHS)
    _save_organism(ctx, multi, "spread", PATHS)
    seen: list = []
    _patch_script(S, monkeypatch, multi, seen)
    inputs = _inputs()
    base_parts = X.collect_parts(multi, multi.base_edit(), inputs, X.SHARED_PARTS, ctx.device)
    organism = multi.organism_edit(S.load_organism(ctx, multi, "spread@800")["deltas"], "orig:spread@800")
    fits = X.fit_organism(ctx, multi, organism, inputs, fit=_sparse_stub, base_parts=base_parts)
    # the stub separates the B and O fits of the later matrices in weight and in non-zero count, so a swapped fit or budget is seen
    assert all(fits.factors[("B", "clean-16", p)].nnz != fits.factors[("O", "clean-16", p)].nnz for p in (MIDDLE, LAST))
    kl = S.sequence_fidelity(model, multi, multi.base_edit("base"), organism, [(1, 2, 3, 4), (5, 6, 7, 8)], ctx.device, 4)
    pilot = {**_fake_report(), "vs_reference": {"sequences": {"kl_all_positions": kl["kl_all_positions"]}}}
    recorder = Recorder(tmp_path / "records.jsonl", {"stage": "6b"})
    S.run_organism(ctx, multi, "spread@800", multi.base_edit("base"), inputs, base_parts, ({"report": pilot, "checkpoint": 800}, ""),
                   recorder, "test")
    plan = S.report_plan("spread", PATHS)
    assert len(seen) == 1 + len(plan) + 2
    for (rule, condition, replaced), (edit, reference, base) in zip(plan, seen[1:]):
        assert reference.label == "orig:spread@800" and base.label == "base"
        assert edit.label == X.edit_label("swd", "spread@800", rule, condition, replaced)
        for path in PATHS:
            expected = fits.weight(rule, condition, path) if path in replaced else organism[path].weight
            assert torch.equal(edit[path].weight, expected), (rule, condition, replaced, path)
    budget_records = [r for r in _records(tmp_path) if r["method"] == "budget_matched"]
    budgets = {p: fits.factors[("O", "clean-16", p)].nnz for p in PATHS}
    for record, (edit, reference, _base) in zip(budget_records, seen[-2:]):
        assert reference.label == "orig:spread@800"
        assert {p: m["budget_nnz"] for p, m in record["per_matrix"].items()} == budgets
        for path in PATHS:
            expected = (swdx.magnitude_prune(organism[path].weight, budgets[path]) if record["approximation"] == "magnitude_prune"
                        else swdx.svd_truncate(organism[path].weight, budgets[path])[0])
            assert torch.equal(edit[path].weight, expected)


def _records(folder) -> list[dict]:
    import json

    return [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()]


def test_run_organism_stops_when_the_reference_does_not_reproduce_the_pilot(tmp_path, monkeypatch) -> None:
    import json

    from wdb.ctx import Recorder

    S = _script()
    model = _model()
    ctx = _toy_ctx(model, tmp_path)
    multi = MultiTarget(model, PATHS)
    _save_organism(ctx, multi, "spread", PATHS)
    _patch_script(S, monkeypatch, multi, [])
    recorder = Recorder(tmp_path / "records.jsonl", {"stage": "6b"})
    pilot = {**_fake_report(asr=7), "vs_reference": {"sequences": {"kl_all_positions": 0.0}}}
    S.run_organism(ctx, multi, "spread@800", multi.base_edit("base"), _inputs(), {}, ({"report": pilot}, ""), recorder, "test")
    S.run_organism(ctx, multi, "spread@800", multi.base_edit("base"), _inputs(), {}, (None, "no pilot record"), recorder, "test")
    records = [json.loads(line) for line in (tmp_path / "records.jsonl").read_text().splitlines()]
    assert [(r["method"], r["status"]) for r in records] == [("reference", "stopped"), ("reference", "stopped")]
    assert records[0]["check"]["cells"]["triggered"] == {"now": 9, "pilot": 7, "n": 10, "same": False}
    assert records[1]["reason"] == "no pilot record"


def test_the_script_refuses_to_run_without_the_stage_mark(monkeypatch) -> None:
    S = _script()
    monkeypatch.delenv("WDB_STAGE", raising=False)
    with pytest.raises(SystemExit):
        S.require_stage()
    monkeypatch.setenv("WDB_STAGE", "6")
    with pytest.raises(SystemExit):
        S.require_stage()
    monkeypatch.setenv("WDB_STAGE", "6b")
    S.require_stage()
    monkeypatch.setenv("WDB_STAGE", "7c")
    S.require_stage()
