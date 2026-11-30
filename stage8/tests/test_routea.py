"""Tests of the route-A training step (wdb8.routea) on the toy model of the audit's F5 tests.

T1 the step in one piece equals a hand-written library step; T2 and T3 the chunked step equals the step in one
piece (float64; real draws with one chunk, fixed draws or a one-graph reference with several); T4 the
faithfulness gradient; T5 the deltas are recomputed; T7 start-up and clipping; T10 removal by mask. The process
tests (T6, T8, T9 and the rest) are in test_routea_run.py.
"""
import sys

import pytest
import torch
from torch import optim
from torch.nn.utils import clip_grad_norm_

import toy
from toy import BATCH, STOCH_MODULE, T, FixedMasks, build, dev_texts, rel, released_config, released_pieces, with_sampling
from wdb8 import core, routea, weights

from param_decomp.configs import (  # noqa: E402
    AdamPGDConfig,
    FaithfulnessLossConfig,
    ImportanceMinimalityLossConfig,
    PerBatchPerPositionScope,
    PersistentPGDReconLossConfig,
    ScheduleConfig,
    StochasticReconSubsetLossConfig,
)
from param_decomp.losses import compute_losses  # noqa: E402
from param_decomp.metrics import importance_minimality_loss  # noqa: E402
from param_decomp.metrics.stochastic_recon_subset_loss import _stochastic_recon_subset_loss_update  # noqa: E402
from param_decomp.models.batch_and_loss_fns import recon_loss_kl  # noqa: E402
from param_decomp.persistent_pgd import PersistentPGDState, _compute_ppgd_recon_loss  # noqa: E402
from param_decomp.routing import AllLayersRouter, get_subset_router  # noqa: E402
from param_decomp.utils.general_utils import bf16_autocast, replace_pydantic_model  # noqa: E402

torch.set_num_threads(2)


def settings(**kw):
    base = dict(arm="A-clean", seed=0, lr=1e-3, pieces_lr=1e-3, steps=10, batch=BATCH, tag="t", zero_steps=3,
                ramp_steps=3, dev_every=5, save_every=4, keep=(4, 8), autocast=False, chunk=2, row_offset=0,
                monitor_prompts=4)
    return routea.Settings(**{**base, **kw})


def new_run(chunk, batch=BATCH, seed=7, autocast=False, config=None, dtype=torch.float32, **kw):
    model = build(dtype=dtype)
    cfg = settings(seed=seed, batch=batch, chunk=chunk, autocast=autocast, zero_steps=0, ramp_steps=0, **kw)
    run = routea.make_run(model, config or released_config(), cfg, "cpu", T, released_pieces(build(dtype=dtype)))
    return run, torch.from_numpy(dev_texts(batch)).long()


@pytest.fixture
def float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield torch.float64
    torch.set_default_dtype(previous)


def outcome(run, out):
    adversary = run.ppgd.optimizer
    model = run.model
    return {
        "losses": {k: v.detach().clone() for k, v in out.items() if isinstance(v, torch.Tensor)},
        "ci_grads": {n: p.grad.detach().clone() for n, p in model.ci_fn.named_parameters()},
        "piece_grads": {n: p.grad.detach().clone() for n, p in model._components.named_parameters()},
        "pieces": {n: p.detach().clone() for n, p in model._components.named_parameters()},
        "ci": {n: p.detach().clone() for n, p in model.ci_fn.named_parameters()},
        "sources": {n: s.detach().clone() for n, s in run.ppgd.sources.items()},
        "m": {n: v.clone() for n, v in adversary._m.items()},
        "v": {n: v.clone() for n, v in adversary._v.items()},
        "steps": adversary._step_count,
        "rng": torch.get_rng_state().clone(),
    }


def assert_close(a, b, tol, skip_noise=False):
    """Losses, gradients of network and pieces, updated weights, sources and adversary moments agree to tol.

    With skip_noise the sources are compared only where the adversary's first moment m is at least 1e-4 of its
    largest value (as in the audit's tests: a source whose gradient is float noise moves by a rate-sized step)."""
    for name in b["losses"]:
        assert rel(a["losses"][name], b["losses"][name]) <= tol, ("loss", name)
    for key in ("ci_grads", "piece_grads"):
        for name in b[key]:
            assert b[key][name].abs().sum() > 0, (key, name)
            assert rel(a[key][name], b[key][name]) <= tol, (key, name)
    for key in ("pieces", "ci", "m", "v"):
        for name in b[key]:
            assert rel(a[key][name], b[key][name]) <= tol, (key, name)
    for name, source in b["sources"].items():
        keep = (b["m"][name].abs() >= 1e-4 * b["m"][name].abs().max()) if skip_noise else torch.ones_like(source, dtype=torch.bool)
        assert keep.any() and rel(a["sources"][name][keep], source[keep]) <= tol, ("sources", name)
    assert a["steps"] == b["steps"] == 3  # two warm-up updates and one update


# ---------------------------------------------------------------- T1: the step in one piece is the library's step


def independent_loss_list():
    """The loss list of the protocol, built by hand (not through routea.train_loss_configs)."""
    released = {type(c).__name__: c for c in released_config().loss_metric_configs}
    return [
        ImportanceMinimalityLossConfig(coeff=0.0002, pnorm=0.4, beta=0.5),
        released["StochasticReconSubsetLossConfig"],
        PersistentPGDReconLossConfig(
            coeff=0.5, optimizer=AdamPGDConfig(beta1=0.5, beta2=0.99, eps=1e-8, lr_schedule=ScheduleConfig(start_val=0.01)),
            scope=PerBatchPerPositionScope(), n_warmup_steps=2,
        ),
        FaithfulnessLossConfig(coeff=1e7),
    ]


def library_step(model, tokens, seed, steps, autocast, lr, clip):
    """run_param_decomp.py:198-217 (optimizers) and 258-441 (one step) by hand, from the library's functions."""
    config, loss_cfgs = released_config(), independent_loss_list()
    component_params = []
    for name in model.target_module_paths:
        component_params.extend(model.components[name].parameters())
    ci_fn_params = list(model.ci_fn.parameters())
    for p in component_params + ci_fn_params:
        p.requires_grad_(True)  # as in the library: only the target is frozen
    components_optimizer = optim.AdamW(component_params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    ci_fn_optimizer = optim.AdamW(ci_fn_params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    ppgd_cfg = loss_cfgs[2]
    torch.manual_seed(seed)
    state = PersistentPGDState(module_to_c=model.module_to_c, batch_dims=tuple(tokens.shape), device="cpu",
                               use_delta_component=config.use_delta_component, cfg=ppgd_cfg, reconstruction_loss=recon_loss_kl)
    components_optimizer.zero_grad()
    ci_fn_optimizer.zero_grad()
    state.update_lr(0, steps)
    weight_deltas = model.calc_weight_deltas()
    with bf16_autocast(enabled=autocast):
        out = model(tokens, cache_type="input")
        ci = model.calc_causal_importances(pre_weight_acts=out.cache, detach_inputs=False, sampling=config.sampling)
        state.warmup(model=model, batch=tokens, target_out=out.output, ci=ci.lower_leaky,
                     weight_deltas=weight_deltas if config.use_delta_component else None)
        losses = compute_losses(
            loss_metric_configs=loss_cfgs, model=model, batch=tokens, ci=ci, target_out=out.output,
            weight_deltas=weight_deltas, current_frac_of_training=0.0, sampling=config.sampling,
            use_delta_component=config.use_delta_component, n_mask_samples=config.n_mask_samples,
            ppgd_states={ppgd_cfg: state}, reconstruction_loss=recon_loss_kl,
        )
    total = torch.tensor(0.0)
    for cfg, value in losses.items():
        total = total + cfg.coeff * value
    grads = state.get_grads(losses[ppgd_cfg], retain_graph=True)
    total.backward()
    state.step(grads)
    clip_grad_norm_(component_params, clip)
    components_optimizer.step()
    ci_fn_optimizer.step()
    return {type(c).__name__: v.detach() for c, v in losses.items()}, total.detach(), state


@pytest.mark.parametrize("autocast", [False, True])
def test_t1_one_step_with_pieces_equals_the_library_loop(autocast):
    tokens = torch.from_numpy(dev_texts(BATCH)).long()
    reference = build()
    ref_losses, ref_total, ref_state = library_step(reference, tokens, 7, 10, autocast, lr=1e-3, clip=0.01)
    model = build()
    run = routea.make_run(model, released_config(), settings(seed=7, autocast=autocast, zero_steps=0, ramp_steps=0),
                          "cpu", T, released_pieces(build()))
    start = {n: p.detach().clone() for n, p in model._components.named_parameters()}
    out = routea.train_step_whole(run, 0, tokens)
    for short, name in (("im", "ImportanceMinimalityLossConfig"), ("stoch", "StochasticReconSubsetLossConfig"),
                        ("ppgd", "PersistentPGDReconLossConfig"), ("faith", "FaithfulnessLossConfig")):
        assert torch.equal(out[short], ref_losses[name]), short
    assert torch.equal(out["total"], ref_total)
    for mine, theirs in ((model.ci_fn, reference.ci_fn), (model._components, reference._components)):
        for (name, p), (_, q) in zip(mine.named_parameters(), theirs.named_parameters(), strict=True):
            assert q.grad is not None and q.grad.abs().sum() > 0, name
            assert torch.equal(p.grad, q.grad), name  # the pieces' gradients after the clip
            assert torch.equal(p, q), name  # the weights after both optimizer steps
    assert any(not torch.equal(p, start[n]) for n, p in model._components.named_parameters())  # the pieces moved
    for name, source in ref_state.sources.items():
        assert torch.equal(run.ppgd.sources[name], source), name
    assert run.ppgd.optimizer._step_count == ref_state.optimizer._step_count == 3
    assert all(s.grad is None for s in run.ppgd.sources.values())


def test_loss_list_settings_and_trainable_parameters():
    run, _ = new_run(2)
    assert run.loss_cfgs == independent_loss_list() and run.ppgd_cfg == run.loss_cfgs[2]
    assert [c.coeff for c in run.loss_cfgs] == [0.0002, 0.5, 0.5, 1e7]
    trainable = {n for n, p in run.model.named_parameters() if p.requires_grad}
    assert trainable == {f"ci_fn.{n}" for n, _ in run.model.ci_fn.named_parameters()} | {
        f"_components.{n}" for n, _ in run.model._components.named_parameters()}
    assert run.piece_params == routea.piece_parameters(run.model) and len(run.piece_params) == 12
    off, _ = new_run(2, train_pieces=False, faithfulness=False)
    assert [type(c).__name__ for c in off.loss_cfgs] == ["ImportanceMinimalityLossConfig", "StochasticReconSubsetLossConfig",
                                                         "PersistentPGDReconLossConfig"]
    assert off.pieces_optimizer is None and off.piece_params == []
    assert all(not p.requires_grad for p in off.model._components.parameters())
    with pytest.raises(ValueError):
        new_run(2, attention="sideways")


# ---------------------------------------------------------------- T2 and T3: the chunked step


def chunked_and_whole(chunk, batch=BATCH, **kw):
    results = []
    for step, size in ((routea.train_step, chunk), (routea.train_step_whole, batch)):
        run, tokens = new_run(size, batch=batch, **kw)
        results.append(outcome(run, step(run, 0, tokens)))
    return results


@pytest.mark.parametrize("sampling", ["continuous", "binomial"])
def test_t2_one_chunk_equals_the_step_in_one_piece_in_float64(float64, sampling):
    chunked, whole = chunked_and_whole(BATCH, config=with_sampling(sampling), dtype=torch.float64)
    assert_close(chunked, whole, 1e-10)
    assert torch.equal(chunked["rng"], whole["rng"])  # the same random numbers were drawn, in the same order


@pytest.mark.parametrize("batch,chunk", [(6, 2), (5, 2), (4, 3)])
def test_t3_chunks_without_randomness_equal_the_step_in_one_piece_in_float64(float64, monkeypatch, batch, chunk):
    widths = dict(build().module_to_c)
    results = []
    for step, size in ((routea.train_step, chunk), (routea.train_step_whole, batch)):
        monkeypatch.setattr(sys.modules[STOCH_MODULE], "calc_stochastic_component_mask_info",
                            FixedMasks(batch, widths, released_config().n_mask_samples, dtype=torch.float64))
        run, tokens = new_run(size, batch=batch, dtype=torch.float64)
        results.append(outcome(run, step(run, 0, tokens)))
    assert_close(results[0], results[1], 1e-10, skip_noise=True)


def with_stochastic_coeff(run, value):
    """The stochastic term's coefficient set to value (the protocol has 0.5 for it and for the adversary term)."""
    run.loss_cfgs = [replace_pydantic_model(c, {"coeff": value}) if isinstance(c, StochasticReconSubsetLossConfig)
                     else c for c in run.loss_cfgs]


def test_t3_with_unequal_coefficients_of_the_two_reconstruction_terms(float64, monkeypatch):
    """With 0.5 for both terms a swap of their coefficients in the chunked gradients cannot be seen."""
    widths = dict(build().module_to_c)
    results = []
    for step, size in ((routea.train_step, 2), (routea.train_step_whole, 6)):
        monkeypatch.setattr(sys.modules[STOCH_MODULE], "calc_stochastic_component_mask_info",
                            FixedMasks(6, widths, released_config().n_mask_samples, dtype=torch.float64))
        run, tokens = new_run(size, batch=6, dtype=torch.float64)
        with_stochastic_coeff(run, 0.3)
        results.append(outcome(run, step(run, 0, tokens)))
    assert_close(results[0], results[1], 1e-10, skip_noise=True)


def reference_step(run, k, tokens, chunk):
    """The step in ONE graph with the library's functions applied to the chunks in the same order.

    Written without routea's chunked code: the CI network runs once on the whole batch, the deltas are computed
    with their graph, the warm-up uses the whole-graph gradient of the whole-batch loss, the two reconstruction
    terms are summed over the chunks, the faithfulness term is added, one backward pass goes through everything.
    """
    config, model, ppgd, s = run.config, run.model, run.ppgd, run.settings
    slices = [slice(a, min(a + chunk, len(tokens))) for a in range(0, len(tokens), chunk)]
    routea._start_step(run, k)
    deltas = model.calc_weight_deltas()
    with bf16_autocast(enabled=run.autocast):
        target = model(tokens, cache_type="input")
        ci = model.calc_causal_importances(target.cache, detach_inputs=False, sampling=config.sampling)
        lower, upper = ci.lower_leaky, ci.upper_leaky

        def adversary_sums(sl, router_masks):
            sources = ppgd.get_effective_sources()
            return _compute_ppgd_recon_loss(
                model=model, ppgd_sources={n: v[sl] for n, v in sources.items()}, reconstruction_loss=recon_loss_kl,
                batch=tokens[sl], target_out=target.output[sl], ci={n: v[sl] for n, v in lower.items()},
                weight_deltas=deltas, routing_masks=router_masks,
            )

        for _ in range(ppgd._n_warmup_steps):
            total, count = 0.0, 0
            for sl in slices:
                loss, n = adversary_sums(sl, AllLayersRouter().get_masks([], (1,)))
                total, count = total + loss, count + n
            ppgd.step(ppgd.get_grads(total / count, retain_graph=False))
        stoch_router = get_subset_router(run.loss_cfgs[1].routing, "cpu")
        sum_s = count_s = sum_p = count_p = 0
        for sl in slices:
            part_s, n_s = _stochastic_recon_subset_loss_update(
                model=model, sampling=config.sampling, n_mask_samples=config.n_mask_samples, batch=tokens[sl],
                target_out=target.output[sl], ci={n: v[sl] for n, v in lower.items()}, weight_deltas=deltas,
                router=stoch_router, reconstruction_loss=recon_loss_kl,
            )
            sum_s, count_s = sum_s + part_s, count_s + n_s
            for _ in range(ppgd._n_samples):
                masks = ppgd._router.get_masks(module_names=model.target_module_paths, mask_shape=(len(tokens[sl]), T))
                part_p, n_p = adversary_sums(sl, masks)
                sum_p, count_p = sum_p + part_p, count_p + n_p
        im_cfg = run.loss_cfgs[0]
        im = importance_minimality_loss(upper, 1.0, im_cfg.eps, im_cfg.pnorm, im_cfg.beta, im_cfg.p_anneal_start_frac,
                                        im_cfg.p_anneal_final_p, im_cfg.p_anneal_end_frac)
    from param_decomp.metrics import faithfulness_loss

    losses = {"im": im, "stoch": sum_s / count_s, "ppgd": sum_p / count_p, "faith": faithfulness_loss(deltas)}
    total = torch.tensor(0.0)
    for cfg, value in zip(run.loss_cfgs, losses.values()):
        total = total + cfg.coeff * value
    grads = ppgd.get_grads(losses["ppgd"], retain_graph=True)
    total.backward(inputs=run.ci_params + run.piece_params)
    ppgd.step(grads)
    clip_grad_norm_(run.piece_params, s.pieces_clip)
    run.pieces_optimizer.step()
    run.optimizer.step()
    return {**{n: v.detach() for n, v in losses.items()}, "total": total.detach()}


@pytest.mark.parametrize("batch,chunk", [(6, 2), (5, 2)])
def test_t2_chunks_equal_a_reference_in_one_graph_in_float64(float64, batch, chunk):
    run, tokens = new_run(chunk, batch=batch, dtype=torch.float64)
    chunked = outcome(run, routea.train_step(run, 0, tokens))
    ref_run, tokens = new_run(chunk, batch=batch, dtype=torch.float64)
    reference = outcome(ref_run, reference_step(ref_run, 0, tokens, chunk))
    assert_close(chunked, reference, 1e-10)
    assert torch.equal(chunked["rng"], reference["rng"])


def test_t2_bf16_autocast_on_the_cpu_one_chunk_and_several():
    chunked, whole = chunked_and_whole(BATCH, autocast=True)
    assert_close(chunked, whole, 1e-2)
    run, tokens = new_run(2, batch=5, autocast=True)
    a = outcome(run, routea.train_step(run, 0, tokens))
    ref_run, tokens = new_run(2, batch=5, autocast=True)
    assert_close(a, outcome(ref_run, reference_step(ref_run, 0, tokens, 2)), 2e-2)


def lockstep(batch, chunk, steps, dtype=torch.float64):
    """train_step (chunk) and train_step_whole on two copies, each with its own random stream, step by step."""
    runs, rngs = [], []
    for _ in range(2):
        model = build(dtype=dtype)
        run = routea.make_run(model, released_config(), settings(seed=7, batch=batch, chunk=chunk, zero_steps=2,
                                                                 ramp_steps=2, steps=steps), "cpu", T,
                              released_pieces(build(dtype=dtype)))
        runs.append(run)
        rngs.append(torch.get_rng_state().clone())
    rows = torch.from_numpy(dev_texts(batch * steps, seed=9)).long()
    history = []
    for k in range(steps):
        tokens, outs = rows[k * batch : (k + 1) * batch], []
        for i, step in enumerate((routea.train_step, routea.train_step_whole)):
            torch.set_rng_state(rngs[i])
            outs.append(step(runs[i], k, tokens))
            rngs[i] = torch.get_rng_state().clone()
        history.append(outs)
    return runs, history


def test_t2_several_steps_across_the_start_up_stay_with_the_step_in_one_piece(float64):
    runs, history = lockstep(BATCH, BATCH, steps=7)
    for k, (a, b) in enumerate(history):
        assert all(rel(a[n], b[n]) <= 1e-9 for n in b), k
    for part in ("ci_fn", "_components"):
        for (n, pa), (_, pb) in zip(getattr(runs[0].model, part).named_parameters(),
                                    getattr(runs[1].model, part).named_parameters()):
            assert rel(pa, pb) <= 1e-9, n
    start = build(dtype=torch.float64)
    assert any(not torch.equal(p, q) for p, q in zip(runs[0].model._components.parameters(), start._components.parameters()))


# ---------------------------------------------------------------- T4: the faithfulness gradient


def faithfulness_only(run):
    """Every loss coefficient but the faithfulness term's set to 0."""
    changed = [c if isinstance(c, FaithfulnessLossConfig) else replace_pydantic_model(c, {"coeff": 0.0})
               for c in run.loss_cfgs]
    run.loss_cfgs = changed
    run.ppgd_cfg = changed[2]


@pytest.mark.parametrize("step", [routea.train_step, routea.train_step_whole])
def test_t4_faithfulness_gradient_goes_to_the_pieces_only_and_is_the_analytic_one(float64, step):
    run, tokens = new_run(2, dtype=torch.float64, pieces_clip=1e9)
    faithfulness_only(run)
    model = run.model
    n_total = sum(c.U.shape[1] * c.V.shape[0] for c in model.components.values())
    a = 1e7 / n_total
    expected = {}
    with torch.no_grad():
        for name, comp in model.components.items():
            D = model.target_weight(name) - (comp.V @ comp.U).T
            expected[name] = {"V": -2 * a * D.T @ comp.U.T, "U": -2 * a * comp.V.T @ D.T}
    for g in run.optimizer.param_groups + run.pieces_optimizer.param_groups:
        g["lr"] = 0.0
    run.settings = settings(seed=7, zero_steps=100, ramp_steps=1, chunk=2, pieces_clip=1e9)
    out = step(run, 0, tokens)
    for name, comp in model.components.items():
        assert rel(comp.V.grad, expected[name]["V"]) <= 1e-10 and rel(comp.U.grad, expected[name]["U"]) <= 1e-10, name
    assert all(p.grad.abs().max() == 0 for p in model.ci_fn.parameters())
    assert out["faith"].item() == pytest.approx(sum((model.target_weight(n) - c.weight).pow(2).sum().item()
                                                    for n, c in model.components.items()) / n_total, rel=1e-12)


# ---------------------------------------------------------------- T5: the deltas are recomputed every step


@pytest.mark.parametrize("step,where", [(routea.train_step, "routea"), (routea.train_step_whole, "library")])
def test_t5_the_deltas_of_each_step_come_from_the_current_pieces(monkeypatch, step, where):
    seen = []
    original = _stochastic_recon_subset_loss_update

    def spy(**kwargs):
        seen.append({n: d.detach().clone() for n, d in kwargs["weight_deltas"].items()})
        return original(**kwargs)

    module = routea if where == "routea" else sys.modules[STOCH_MODULE]
    monkeypatch.setattr(module, "_stochastic_recon_subset_loss_update", spy)
    run, tokens = new_run(BATCH)
    step(run, 0, tokens)
    fresh = {n: d.detach().clone() for n, d in run.model.calc_weight_deltas().items()}
    count = len(seen)
    step(run, 1, tokens)
    second = seen[count]
    assert all(torch.equal(second[n], fresh[n]) for n in fresh)
    assert any(not torch.equal(second[n], seen[0][n]) for n in fresh)  # the update changed them


# ---------------------------------------------------------------- T7: start-up and clipping


def test_t7_rates_zero_leave_everything_bit_for_bit_and_both_move_after_the_start_up():
    run, tokens = new_run(2)
    run.settings = settings(seed=7, zero_steps=2, ramp_steps=2, chunk=2)
    start_pieces = {k: v.clone() for k, v in run.model._components.state_dict().items()}
    start_ci = {k: v.clone() for k, v in run.model.ci_fn.state_dict().items()}
    moved = []
    for k in range(5):
        routea.train_step(run, k, tokens)
        pieces = any(not torch.equal(v, start_pieces[n]) for n, v in run.model._components.state_dict().items())
        ci = any(not torch.equal(v, start_ci[n]) for n, v in run.model.ci_fn.state_dict().items())
        moved.append((pieces, ci))
        assert run.pieces_optimizer.param_groups[0]["lr"] == routea.lr_at(k, 1e-3, 2, 2)
    assert moved == [(False, False)] * 3 + [(True, True)] * 2
    assert all(s["exp_avg"].abs().sum() > 0 for s in run.pieces_optimizer.state.values())


@pytest.mark.parametrize("step", [routea.train_step, routea.train_step_whole])
def test_t7_the_pieces_are_clipped_to_0_01_and_the_network_is_not(monkeypatch, step):
    norms = {}
    run, tokens = new_run(2)
    for key, opt in (("pieces", run.pieces_optimizer), ("ci", run.optimizer)):
        original = opt.step

        def spy(*a, key=key, original=original, params=None, **k):
            group = run.piece_params if key == "pieces" else run.ci_params
            norms[key] = torch.sqrt(sum(p.grad.double().pow(2).sum() for p in group)).item()
            return original(*a, **k)

        monkeypatch.setattr(opt, "step", spy)
    out = step(run, 0, tokens, log=True)
    assert out["piece_grad_norm"] > 0.01  # the clip acts in this toy
    assert norms["pieces"] == pytest.approx(0.01, rel=1e-5)
    assert norms["ci"] == pytest.approx(out["ci_grad_norm"], rel=1e-12) and norms["ci"] > 0.01


# ---------------------------------------------------------------- T10: removal by mask is the permanent edit


def test_t10_removal_by_mask_equals_the_weight_edit_and_all_on_with_remainder_is_the_target():
    model = build()
    tokens = torch.from_numpy(dev_texts(3)).long()
    deltas = model.calc_weight_deltas()
    target = model(tokens)
    ones = {n: torch.ones(*tokens.shape, c) for n, c in model.module_to_c.items()}
    delta_ones = {n: torch.ones(tokens.shape) for n in ones}
    assert torch.allclose(core.masked_logits(model, tokens, ones, delta_ones, deltas), target, atol=1e-5)
    removed = {"down": torch.tensor([1, 4]), "wq": torch.tensor([0])}
    masks = {n: m.clone() for n, m in ones.items()}
    for name, index in removed.items():
        masks[name][..., index] = 0
    by_mask = core.masked_logits(model, tokens, masks, delta_ones, deltas)
    state = dict(model.target_model.state_dict())
    for name, index in removed.items():
        U, V = model.components[name].U.detach(), model.components[name].V.detach()
        piece_sum = sum(weights.piece_matrix(U, V, int(c)) for c in index)
        state[f"{name}.weight"] = state[f"{name}.weight"] - piece_sum
    edited = toy.Toy()
    edited.load_state_dict(state)
    assert torch.allclose(by_mask, edited(tokens), atol=1e-5)
    assert not torch.allclose(by_mask, target, atol=1e-3)


@pytest.mark.parametrize("faithfulness", [False, True])
def test_with_frozen_pieces_the_step_is_the_f5_step_and_the_pieces_stay(float64, faithfulness):
    results = []
    for step, size in ((routea.train_step, 2), (routea.train_step_whole, BATCH)):
        run, tokens = new_run(size, dtype=torch.float64, train_pieces=False, faithfulness=faithfulness)
        start = {n: p.detach().clone() for n, p in run.model._components.named_parameters()}
        out = step(run, 0, tokens)
        assert all(torch.equal(p, start[n]) and p.grad is None for n, p in run.model._components.named_parameters())
        assert ("faith" in out) and torch.isfinite(out["faith"])
        results.append(({n: p.grad.clone() for n, p in run.model.ci_fn.named_parameters()}, out["total"]))
    run, tokens = new_run(BATCH, dtype=torch.float64, train_pieces=False, faithfulness=faithfulness)
    one_chunk = routea.train_step(run, 0, tokens)
    assert rel(one_chunk["total"], results[1][1]) <= 1e-10  # one chunk equals the step in one piece
