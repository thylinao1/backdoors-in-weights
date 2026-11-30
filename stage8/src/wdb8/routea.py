# Origin: vpd/src/wdbvpd/f5.py of the author's earlier audit code (not yet published) (lines 1 to 567: settings, schedule, loss
# configs, rows, set-up and the two training steps), copied for Stage 8 and extended. The rest of the origin
# (dev evaluation, saved state, logs, the training process) is in routea_eval.py and routea_run.py.
# Portions follow goodfire-ai/param-decomp (MIT licence), commit 74146b5.
"""Route A of Stage 8 (protocols/stage8-vpd-route-a.md, section 6): the F5 loop with the pieces trained.

One training step is the step of the library loop (param_decomp/run_param_decomp.py, lines 258 to 441) with
the end-of-training settings of the released run: the pieces train with the faithfulness term on and the
remainder (the library's weight deltas) recomputed every step with a graph to the pieces; p of the importance
minimality fixed at 0.4; the persistent adversary at a constant rate; two AdamW optimizers with the same
zero-then-ramp start-up; the gradient norm of the pieces clipped before their step, the importance network
unclipped; the pieces' optimizer steps before the importance network's, as in the library. The importance
network attends causally in every call when settings.attention is "causal".

train_step_whole is the step in one piece (the reference, equal to the library's loop). train_step computes
the same step in chunks of texts. Its design for the pieces: the deltas D are computed once per step with
their graph; the chunks use detached copies, the gradients of the two reconstruction terms with respect to
the pieces (used directly in the masked forward) and to the detached deltas are summed over the chunks, the
gradient of the faithfulness term with respect to the deltas is added, and one backward pass through D
carries the delta gradients into the pieces. The adversary's warm-up passes give the pieces no gradient.

Every function takes the model, the config and the device as arguments, so the module runs on a small model
on the CPU. core.load_model is called only by the scripts.
"""
from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from . import causal, core

core._use_library()
from param_decomp.configs import (  # noqa: E402
    FaithfulnessLossConfig,
    ImportanceMinimalityLossConfig,
    PersistentPGDReconLossConfig,
    StochasticReconSubsetLossConfig,
)
from param_decomp.losses import compute_losses  # noqa: E402
from param_decomp.metrics import faithfulness_loss, importance_minimality_loss  # noqa: E402
from param_decomp.metrics.stochastic_recon_subset_loss import _stochastic_recon_subset_loss_update  # noqa: E402
from param_decomp.models.batch_and_loss_fns import recon_loss_kl  # noqa: E402
from param_decomp.persistent_pgd import PersistentPGDState, _compute_ppgd_recon_loss  # noqa: E402
from param_decomp.routing import AllLayersRouter, get_subset_router  # noqa: E402
from param_decomp.utils.component_utils import calc_ci_l_zero  # noqa: E402
from param_decomp.utils.general_utils import bf16_autocast, get_obj_device, replace_pydantic_model  # noqa: E402

ATTENTION = ("causal", "bidirectional")
P_FINAL = 0.4  # p of the importance minimality: its value at the end of the released schedule
PPGD_LR = 0.01  # the adversary's rate, constant, no warm-up
ADAMW_BETAS = (0.9, 0.999)
FRAC_OF_TRAINING = 1.0  # passed to compute_losses; no loss of this run depends on it
SHORT_NAMES = {
    "ImportanceMinimalityLoss": "im",
    "StochasticReconSubsetLoss": "stoch",
    "PersistentPGDReconLoss": "ppgd",
    "FaithfulnessLoss": "faith",
}


@dataclass(frozen=True)
class Settings:
    arm: str  # a label (A-clean, CL, A-trig, CL-trig, pilot); it changes nothing in the computation
    seed: int = 0
    lr: float = 5e-6  # importance network
    pieces_lr: float = 5e-6
    pieces_clip: float = 0.01
    train_pieces: bool = True
    faithfulness: bool = True
    attention: str = "causal"
    steps: int = 10000
    batch: int = 64
    row_offset: int = 640000  # the first training row (step k reads row_offset + batch * k onwards)
    row_wrap: int | None = None  # row indices are taken modulo this (the extension reuses rows 0 to 639,999)
    tag: str = "routea"
    zero_steps: int = 200  # both rates 0 for k < zero_steps
    ramp_steps: int = 200  # then a linear rise over this many steps
    dev_every: int = 500
    save_every: int = 1000
    keep: tuple = (1000,)  # steps at which pieces and network are kept (the last step always is)
    autocast: bool | None = None  # None: as the released config says
    lean_disk: bool = False  # remove the old state.pt before the new one is written
    chunk: int = 16  # texts per chunk of one training step; >= batch means one chunk
    monitor_prompts: int = 128  # triggered prompts of the monitor in the dev evaluation


@dataclass
class Run:
    model: object
    config: object
    settings: Settings
    device: torch.device
    loss_cfgs: list
    ppgd_cfg: object
    ppgd: PersistentPGDState
    optimizer: torch.optim.AdamW  # importance network
    pieces_optimizer: torch.optim.AdamW | None
    ci_params: list
    piece_params: list  # in the library's order (empty when the pieces are frozen)
    autocast: bool
    released: dict = field(default_factory=dict)  # name -> (U, V) of the released pieces, on the device
    target_deltas: dict = field(default_factory=dict)  # name -> dW of the arm's target, on the device


# ---------------------------------------------------------------- attention, schedule, loss configs


def arm_attention(model, attention: str):
    """Context of a run. It must enclose every call that runs the CI network, training and evaluation."""
    if attention not in ATTENTION:
        raise ValueError(f"attention must be one of {ATTENTION}, got {attention!r}")
    return causal.causal_ci_attention(model) if attention == "causal" else nullcontext()


def lr_at(k: int, lr: float, zero_steps: int = 200, ramp_steps: int = 200) -> float:
    """Rate at step k: 0 before zero_steps, a linear rise over ramp_steps, then constant."""
    if k < zero_steps:
        return 0.0
    if k < zero_steps + ramp_steps:
        return lr * (k - zero_steps) / ramp_steps
    return lr


def train_loss_configs(config, faithfulness: bool) -> tuple[list, object]:
    """The released loss list in its order, p fixed, the adversary at a constant rate, the faithfulness term
    kept or dropped. Returns (list, the adversary's config). Exactly one of each loss kind is required."""
    constant_rate = {"start_val": PPGD_LR, "warmup_pct": 0.0, "final_val_frac": 1.0, "fn_type": "constant"}
    changed, ppgd_cfg = [], None
    for cfg in config.loss_metric_configs:
        if isinstance(cfg, FaithfulnessLossConfig) and not faithfulness:
            continue
        if isinstance(cfg, ImportanceMinimalityLossConfig):
            cfg = replace_pydantic_model(cfg, {
                "pnorm": P_FINAL, "p_anneal_start_frac": 1.0, "p_anneal_final_p": None, "p_anneal_end_frac": 1.0,
            })
        elif isinstance(cfg, PersistentPGDReconLossConfig):
            cfg = replace_pydantic_model(cfg, {"optimizer": {"lr_schedule": constant_rate}})
            ppgd_cfg = cfg
        changed.append(cfg)
    kinds = sorted(type(c).__name__ for c in changed)
    expected = sorted(["ImportanceMinimalityLossConfig", "PersistentPGDReconLossConfig",
                       "StochasticReconSubsetLossConfig"] + (["FaithfulnessLossConfig"] if faithfulness else []))
    if kinds != expected:
        raise ValueError(f"the released loss list is not the expected one: {kinds}")
    return changed, ppgd_cfg


def _find(loss_cfgs, kind):
    found = [c for c in loss_cfgs if isinstance(c, kind)]
    return found[0] if found else None


def piece_parameters(model) -> list:
    """U and V of every decomposed matrix, in the order of run_param_decomp.py:198-200."""
    params = []
    for name in model.target_module_paths:
        params.extend(model.components[name].parameters())
    return params


# ---------------------------------------------------------------- rows


def row_first(k: int, settings: Settings) -> int:
    first = settings.row_offset + settings.batch * k
    return first % settings.row_wrap if settings.row_wrap else first


def check_rows(rows, settings: Settings, special=None) -> None:
    """Every step of the run must find its rows (and its special rows) in the files; checked before step 0."""
    if settings.row_offset < 0 or (settings.row_wrap is not None and settings.row_wrap <= 0):
        raise ValueError("row_offset must not be negative and row_wrap must be positive")
    limit = len(rows) if settings.row_wrap is None else min(len(rows), settings.row_wrap)
    firsts = np.array([row_first(k, settings) for k in range(settings.steps)])
    if len(firsts) and (firsts + settings.batch).max() > limit:
        k = int(np.argmax(firsts + settings.batch > limit))
        raise ValueError(f"step {k} needs rows {firsts[k]} to {firsts[k] + settings.batch - 1}, "
                         f"only {limit} rows can be used ({len(rows)} rows in the file, wrap {settings.row_wrap})")
    if special is None:
        return
    if special.ndim != 3 or special.shape[2] != rows.shape[1] or not 0 < special.shape[1] < settings.batch:
        raise ValueError(f"special rows have shape {special.shape}; expected [steps, n < {settings.batch}, "
                         f"{rows.shape[1]}]")
    if special.shape[0] < settings.steps:
        raise ValueError(f"the special rows cover {special.shape[0]} steps, the run has {settings.steps}")
    if special.dtype != rows.dtype:
        raise ValueError(f"special rows are {special.dtype}, the training rows {rows.dtype}")


def batch_rows(rows, k: int, settings: Settings, device, special=None) -> torch.Tensor:
    """The batch of step k: rows row_first(k) onwards; with special rows, its last rows are special[k]."""
    first = row_first(k, settings)
    if first + settings.batch > len(rows):
        raise ValueError(f"step {k} needs rows {first} to {first + settings.batch - 1}, the file has {len(rows)}")
    tokens = np.asarray(rows[first : first + settings.batch], dtype=np.int64).copy()
    if special is not None:
        tokens[-special.shape[1]:] = np.asarray(special[k], dtype=np.int64)
    return torch.from_numpy(tokens).to(device)


# ---------------------------------------------------------------- set-up


def make_run(model, config, settings: Settings, device, seq_len: int, released: dict,
             target_deltas: dict | None = None) -> Run:
    """Freeze the target, make the network (and the pieces) trainable, seed, create the adversary and optimizers.

    released: name -> (U, V) of the released pieces (read from the decomposition file, not from the model).
    target_deltas: name -> dW of the arm's target (empty for a control arm).
    """
    if settings.attention not in ATTENTION:
        raise ValueError(f"attention must be one of {ATTENTION}, got {settings.attention!r}")
    if sorted(released) != sorted(model.components):
        raise ValueError("the released pieces do not name the decomposed matrices")
    model.requires_grad_(False)
    ci_params = list(model.ci_fn.parameters())
    for p in ci_params:
        p.requires_grad_(True)
    piece_params = piece_parameters(model) if settings.train_pieces else []
    for p in piece_params:
        p.requires_grad_(True)
    loss_cfgs, ppgd_cfg = train_loss_configs(config, settings.faithfulness)
    # The only random draws before step 0 are the adversary's starting sources.
    torch.manual_seed(settings.seed)
    torch.cuda.manual_seed_all(settings.seed)
    ppgd = PersistentPGDState(
        module_to_c=model.module_to_c,
        batch_dims=(settings.batch, seq_len),
        device=device,
        use_delta_component=config.use_delta_component,
        cfg=ppgd_cfg,
        reconstruction_loss=recon_loss_kl,
    )
    pieces_optimizer = None
    if settings.train_pieces:
        pieces_optimizer = torch.optim.AdamW(piece_params, lr=lr_at(0, settings.pieces_lr, settings.zero_steps,
                                                                    settings.ramp_steps),
                                             betas=ADAMW_BETAS, weight_decay=0.0)
    optimizer = torch.optim.AdamW(ci_params, lr=lr_at(0, settings.lr, settings.zero_steps, settings.ramp_steps),
                                  betas=ADAMW_BETAS, weight_decay=0.0)
    use_autocast = config.autocast_bf16 if settings.autocast is None else settings.autocast
    released_dev = {name: (U.detach().to(device).clone(), V.detach().to(device).clone())
                    for name, (U, V) in released.items()}
    deltas = {name: d.detach().to(device) for name, d in (target_deltas or {}).items()}
    return Run(model, config, settings, torch.device(device), loss_cfgs, ppgd_cfg, ppgd, optimizer, pieces_optimizer,
               ci_params, piece_params, bool(use_autocast), released_dev, deltas)


def _start_step(run: Run, k: int) -> None:
    """Zero the gradients and set both rates and the adversary's rate (run_param_decomp.py:258-276)."""
    s = run.settings
    if run.pieces_optimizer is not None:
        run.pieces_optimizer.zero_grad(set_to_none=True)
    run.optimizer.zero_grad(set_to_none=True)
    if run.pieces_optimizer is not None:
        for group in run.pieces_optimizer.param_groups:
            group["lr"] = lr_at(k, s.pieces_lr, s.zero_steps, s.ramp_steps)
    for group in run.optimizer.param_groups:
        group["lr"] = lr_at(k, s.lr, s.zero_steps, s.ramp_steps)
    run.ppgd.update_lr(k, s.steps)


def weight_deltas(run: Run) -> dict:
    """The remainder W - VU of every matrix (run_param_decomp.py:279), outside autocast, with a graph to the
    pieces when they train (constants otherwise)."""
    with torch.set_grad_enabled(run.settings.train_pieces):
        return run.model.calc_weight_deltas()


def _grad_norm(params) -> float:
    return torch.sqrt(sum(p.grad.double().pow(2).sum() for p in params)).item()


def _optimizer_steps(run: Run, log: bool) -> float | None:
    """Clip the pieces' gradient norm, then the pieces' step and the network's step (run_param_decomp.py:434-441).

    Returns the pieces' gradient norm before the clip when log is set (None without trained pieces)."""
    norm = None
    if run.pieces_optimizer is not None:
        before = clip_grad_norm_(run.piece_params, run.settings.pieces_clip, error_if_nonfinite=True)
        norm = before.item() if log else None
        run.pieces_optimizer.step()
    # the importance network is not clipped (released config: grad_clip_norm_ci_fns is null)
    run.optimizer.step()
    return norm


def _log_values(run: Run, out: dict, lower: dict, log: bool, faith_value) -> dict:
    out["faith"] = faith_value
    if log:
        out["l0"] = sum(calc_ci_l_zero(layer, run.config.ci_alive_threshold) for layer in lower.values())
        out["ci_grad_norm"] = _grad_norm(run.ci_params)
    return out


# ---------------------------------------------------------------- one training step in one piece


def train_step_whole(run: Run, k: int, tokens: torch.Tensor, log: bool = False) -> dict:
    """Step k in one piece, in the order of run_param_decomp.py:258-441. Returns the detached losses (tensors).

    Needs the logits of the whole batch (several times) in memory. Kept as the reference of train_step: it
    equals the library's loop bit for bit (test_one_step_with_pieces_equals_the_library_loop). With log=True the
    dict also holds "l0", "ci_grad_norm" and "piece_grad_norm" (floats; these read the device).
    """
    model, config = run.model, run.config
    _start_step(run, k)
    deltas = weight_deltas(run)
    with bf16_autocast(enabled=run.autocast):
        target_out = model(tokens, cache_type="input")
        ci = model.calc_causal_importances(
            pre_weight_acts=target_out.cache, detach_inputs=False, sampling=config.sampling
        )
        run.ppgd.warmup(
            model=model,
            batch=tokens,
            target_out=target_out.output,
            ci=ci.lower_leaky,
            weight_deltas=deltas if config.use_delta_component else None,
        )
        losses = compute_losses(
            loss_metric_configs=run.loss_cfgs,
            model=model,
            batch=tokens,
            ci=ci,
            target_out=target_out.output,
            weight_deltas=deltas,
            current_frac_of_training=FRAC_OF_TRAINING,
            sampling=config.sampling,
            use_delta_component=config.use_delta_component,
            n_mask_samples=config.n_mask_samples,
            ppgd_states={run.ppgd_cfg: run.ppgd},
            reconstruction_loss=recon_loss_kl,
        )

    total = torch.tensor(0.0, device=run.device)
    for cfg, value in losses.items():
        total = total + cfg.coeff * value
    ppgd_grads = run.ppgd.get_grads(losses[run.ppgd_cfg], retain_graph=True)
    # Only the network and the pieces need this gradient. Without `inputs`, backward would also fill .grad of
    # the adversary's sources (as large as the sources, read by nothing).
    total.backward(inputs=run.ci_params + run.piece_params)
    run.ppgd.step(ppgd_grads)

    out = {SHORT_NAMES[type(c).__name__.removesuffix("Config")]: v.detach() for c, v in losses.items()}
    out["total"] = total.detach()
    faith = out.pop("faith") if "faith" in out else faithfulness_loss({n: d.detach() for n, d in deltas.items()})
    _log_values(run, out, ci.lower_leaky, log, faith)
    norm = _optimizer_steps(run, log)
    if log:
        out["piece_grad_norm"] = norm
    return out


# ---------------------------------------------------------------- one training step in chunks of texts
# The loss is a sum over texts, except importance minimality, which sees the whole batch at once, and the
# faithfulness term, which sees no text. So the CI values of the whole batch are computed first without a graph
# (L lower, U upper), the gradient of importance minimality with respect to U is taken on the whole batch, the
# two reconstruction terms and the adversary's updates are summed chunk by chunk, the gradients with respect to
# L and U are passed back through the CI network chunk by chunk, and the pieces get their gradient from the
# chunks (direct use in the masked forward) and through one backward pass of the deltas. Alive through the
# step: L, U, their gradients, the adversary's source gradients, the deltas with their graph and the gradient
# buffers of the pieces and the deltas. Per chunk: one graph, freed before the next chunk.


@dataclass
class _Terms:
    stoch: torch.Tensor
    ppgd: torch.Tensor
    lower_grads: dict
    source_grads: dict
    piece_grads: list
    delta_grads: dict


def _check_count(seen: int, expected: int, what: str) -> None:
    if seen != expected:
        raise RuntimeError(f"{what}: the chunks counted {seen} positions, the whole batch has {expected}")


def _rng_state():
    return torch.get_rng_state(), (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def _set_rng_state(state) -> None:
    cpu, cuda = state
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


@contextmanager
def preserved_rng():
    """Random states (CPU and every CUDA device) are restored on exit."""
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


@contextmanager
def pieces_without_grad(run: Run):
    """The pieces do not require gradients inside the body (the adversary's warm-up needs none from them)."""
    for p in run.piece_params:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p in run.piece_params:
            p.requires_grad_(True)


def _ci_chunk(run: Run, tokens: torch.Tensor, graph: bool):
    """Target forward with the input cache and the CI network on one chunk, in the library loop's autocast scope."""
    with torch.set_grad_enabled(graph), bf16_autocast(enabled=run.autocast):
        cache = run.model(tokens, cache_type="input").cache
        return run.model.calc_causal_importances(
            pre_weight_acts=cache, detach_inputs=False, sampling=run.config.sampling
        )


def _target_logits(run: Run, tokens: torch.Tensor) -> torch.Tensor:
    with torch.no_grad(), bf16_autocast(enabled=run.autocast):
        return run.model(tokens)


def _store(buffers: dict, name: str, sl: slice, value: torch.Tensor, n_texts: int) -> None:
    """Write a chunk into the full-batch buffer of this name (made on first use, in the chunk's dtype)."""
    if name not in buffers:
        buffers[name] = torch.empty((n_texts, *value.shape[1:]), dtype=value.dtype, device=value.device)
    buffers[name][sl] = value


def _ci_values(run: Run, tokens: torch.Tensor, slices: list):
    """Lower and upper leaky CI of the whole batch without a graph, and the random state before each chunk.

    With binomial sampling the CI network itself draws random numbers (for the lower leaky values); the
    states let the second pass through the network (with graph) draw the same ones. Not needed otherwise.
    """
    lower, upper, rng_states = {}, {}, []
    for sl in slices:
        if run.config.sampling == "binomial":
            rng_states.append(_rng_state())
        ci = _ci_chunk(run, tokens[sl], graph=False)
        for name in ci.lower_leaky:
            _store(lower, name, sl, ci.lower_leaky[name], len(tokens))
            _store(upper, name, sl, ci.upper_leaky[name], len(tokens))
        del ci
    return lower, upper, rng_states


def _importance_term(run: Run, upper: dict):
    """Importance minimality on the whole batch as compute_losses calls it, and the gradient of
    coeff * value with respect to U."""
    cfg = _find(run.loss_cfgs, ImportanceMinimalityLossConfig)
    leaves = {name: value.detach().requires_grad_() for name, value in upper.items()}
    with bf16_autocast(enabled=run.autocast):
        value = importance_minimality_loss(
            ci_upper_leaky=leaves, current_frac_of_training=FRAC_OF_TRAINING, pnorm=cfg.pnorm, beta=cfg.beta,
            eps=cfg.eps, p_anneal_start_frac=cfg.p_anneal_start_frac, p_anneal_final_p=cfg.p_anneal_final_p,
            p_anneal_end_frac=cfg.p_anneal_end_frac,
        )
    grads = torch.autograd.grad(cfg.coeff * value, list(leaves.values()))
    return value.detach(), dict(zip(leaves, grads, strict=True))


def _source_leaves(run: Run, sl: slice, n_texts: int) -> dict:
    """Leaves holding the chunk's part of the adversary's sources: one row per text, or the shared source."""
    leaves = {}
    for name, source in run.ppgd.sources.items():
        if source.shape[0] == n_texts:
            part = source[sl]
        elif source.shape[0] == 1:
            part = source  # shared by all texts: every chunk's gradient is added to the one gradient
        else:
            raise ValueError(f"source {name} has {source.shape[0]} rows for {n_texts} texts: this scope is not chunked")
        leaves[name] = part.detach().requires_grad_()
    return leaves


def _effective_sources(run: Run, leaves: dict) -> dict:
    """What PersistentPGDState.get_effective_sources makes of the raw sources, built from the chunk's leaves."""
    if run.ppgd._use_sigmoid_parameterization:
        return {name: torch.sigmoid(leaf) for name, leaf in leaves.items()}
    return leaves


def _add_source_grads(full: dict, sl: slice, n_texts: int, grads: dict) -> None:
    for name, grad in grads.items():
        if full[name].shape[0] == n_texts:
            full[name][sl] += grad
        else:
            full[name] += grad


def _ppgd_sums(run: Run, tokens, target_out, ci: dict, sources: dict, router, deltas):
    """PersistentPGDState.compute_recon_loss without its division: (sum of KL, number of positions).

    Same loop and same draws of routing masks; the division happens once for the whole batch.
    """
    batch_dims = next(iter(ci.values())).shape[:-1]
    deltas = deltas if run.config.use_delta_component else None
    total, count = torch.tensor(0.0, device=run.device), 0
    for _ in range(run.ppgd._n_samples):
        routing_masks = router.get_masks(module_names=run.model.target_module_paths, mask_shape=batch_dims)
        loss, n = _compute_ppgd_recon_loss(
            model=run.model, ppgd_sources=sources, reconstruction_loss=recon_loss_kl, batch=tokens,
            target_out=target_out, ci=ci, weight_deltas=deltas, routing_masks=routing_masks,
        )
        total, count = total + loss, count + n
    return total, count


def _adversary_warmup(run: Run, tokens: torch.Tensor, slices: list, lower: dict, positions: int, deltas: dict) -> None:
    """PersistentPGDState.warmup on the whole batch: each update uses the gradient of the whole-batch loss
    (sum over chunks of the sums, divided by the whole count) with respect to the sources. The deltas are
    constants here and the pieces do not require gradients: the warm-up gives the pieces no gradient."""
    expected = positions * run.ppgd._n_samples
    router = AllLayersRouter()
    with pieces_without_grad(run):
        for _ in range(run.ppgd._n_warmup_steps):
            grads = {name: torch.zeros_like(source) for name, source in run.ppgd.sources.items()}
            seen = 0
            for sl in slices:
                leaves = _source_leaves(run, sl, len(tokens))
                ci = {name: value[sl] for name, value in lower.items()}
                target_out = _target_logits(run, tokens[sl])
                with bf16_autocast(enabled=run.autocast):
                    total, count = _ppgd_sums(run, tokens[sl], target_out, ci, _effective_sources(run, leaves),
                                              router, deltas)
                chunk_grads = torch.autograd.grad(total / expected, list(leaves.values()))
                _add_source_grads(grads, sl, len(tokens), dict(zip(leaves, chunk_grads, strict=True)))
                seen += count
                del leaves, ci, target_out, total, chunk_grads
            _check_count(seen, expected, "adversary warm-up")
            run.ppgd.step(grads)
            del grads


def _delta_leaves(run: Run, deltas: dict) -> dict:
    """Deltas for the masked forwards of the reconstruction terms: leaves when the pieces train, else constants."""
    if run.settings.train_pieces and run.config.use_delta_component:
        return {name: d.detach().requires_grad_() for name, d in deltas.items()}
    return {name: d.detach() for name, d in deltas.items()}


def _reconstruction_terms(run: Run, tokens: torch.Tensor, slices: list, lower: dict, positions: int,
                          deltas: dict) -> _Terms:
    """Stochastic and adversary terms, chunk by chunk, with the draws in the order of compute_losses.

    Returns the two values (sums of sum / whole-batch count), the gradient of coeff_stoch * stoch +
    coeff_ppgd * ppgd with respect to L, to the pieces and to the deltas, and the gradient of the unweighted
    adversary loss with respect to the sources. One backward pass per term (the gradient of the weighted sum is
    the weighted sum of the gradients), so the adversary's graph is not traversed twice.
    """
    config = run.config
    stoch_cfg = _find(run.loss_cfgs, StochasticReconSubsetLossConfig)
    c_s, c_p = stoch_cfg.coeff, run.ppgd_cfg.coeff
    router = get_subset_router(stoch_cfg.routing, device=get_obj_device(run.model))
    leaves_d = _delta_leaves(run, deltas)
    used_d = leaves_d if config.use_delta_component else None
    grad_d = [leaves_d[n] for n in leaves_d] if run.settings.train_pieces and config.use_delta_component else []
    pieces = run.piece_params
    expected_s, expected_p = positions * config.n_mask_samples, positions * run.ppgd._n_samples
    stoch = ppgd = torch.tensor(0.0, device=run.device)
    lower_grads = {name: torch.zeros_like(value) for name, value in lower.items()}
    source_grads = {name: torch.zeros_like(source) for name, source in run.ppgd.sources.items()}
    piece_grads = [torch.zeros_like(p) for p in pieces]
    delta_grads = {name: torch.zeros_like(leaf) for name, leaf in zip(leaves_d, grad_d)}
    seen_s = seen_p = 0
    n_ci, n_pc = len(lower), len(pieces)
    for sl in slices:
        ci = {name: value[sl].detach().requires_grad_() for name, value in lower.items()}
        leaves = _source_leaves(run, sl, len(tokens))
        tokens_c, target_out = tokens[sl], _target_logits(run, tokens[sl])
        with bf16_autocast(enabled=run.autocast):
            sum_s, count_s = _stochastic_recon_subset_loss_update(
                model=run.model, sampling=config.sampling, n_mask_samples=config.n_mask_samples, batch=tokens_c,
                target_out=target_out, ci=ci, weight_deltas=used_d, router=router, reconstruction_loss=recon_loss_kl,
            )
        # The stochastic term's gradient is taken before the adversary's graph is built, so that the two
        # graphs are never held at the same time (no random number is drawn in between).
        part_s = sum_s / expected_s
        grads_s = torch.autograd.grad(part_s, list(ci.values()) + pieces + grad_d)
        del sum_s
        with bf16_autocast(enabled=run.autocast):
            sum_p, count_p = _ppgd_sums(run, tokens_c, target_out, ci, _effective_sources(run, leaves),
                                        run.ppgd._router, used_d)
        part_p = sum_p / expected_p
        grads_p = torch.autograd.grad(part_p, list(ci.values()) + list(leaves.values()) + pieces + grad_d)
        for name, g_s, g_p in zip(ci, grads_s[:n_ci], grads_p[:n_ci], strict=True):
            lower_grads[name][sl] = c_s * g_s + c_p * g_p
        n_src = len(leaves)
        _add_source_grads(source_grads, sl, len(tokens), dict(zip(leaves, grads_p[n_ci : n_ci + n_src], strict=True)))
        rest_s, rest_p = grads_s[n_ci:], grads_p[n_ci + n_src :]
        for buffer, g_s, g_p in zip(piece_grads, rest_s[:n_pc], rest_p[:n_pc], strict=True):
            buffer += c_s * g_s + c_p * g_p
        for name, g_s, g_p in zip(delta_grads, rest_s[n_pc:], rest_p[n_pc:], strict=True):
            delta_grads[name] += c_s * g_s + c_p * g_p
        stoch, ppgd = stoch + part_s.detach(), ppgd + part_p.detach()
        seen_s, seen_p = seen_s + count_s, seen_p + count_p
        del ci, leaves, target_out, sum_p, part_s, part_p, grads_s, grads_p, rest_s, rest_p
    _check_count(seen_s, expected_s, "stochastic term")
    _check_count(seen_p, expected_p, "adversary term")
    return _Terms(stoch, ppgd, lower_grads, source_grads, piece_grads, delta_grads)


def _ci_backward(run: Run, tokens: torch.Tensor, slices: list, lower_grads: dict, upper_grads: dict, rng_states: list):
    """Run the CI network again chunk by chunk with its graph and pass the gradients with respect to L and U
    back to its parameters (added up over the chunks in .grad)."""
    names = list(lower_grads)
    with preserved_rng() if rng_states else nullcontext():  # the stream after the step must not depend on this pass
        for i, sl in enumerate(slices):
            if rng_states:
                _set_rng_state(rng_states[i])
            ci = _ci_chunk(run, tokens[sl], graph=True)
            outputs = [ci.lower_leaky[n] for n in names] + [ci.upper_leaky[n] for n in names]
            grads = [lower_grads[n][sl] for n in names] + [upper_grads[n][sl] for n in names]
            torch.autograd.backward(outputs, grads, inputs=run.ci_params)
            del ci, outputs, grads


def _faithfulness_term(run: Run, deltas: dict):
    """The faithfulness value (always, for the log) and, when it trains the pieces, the gradient of
    coeff * value with respect to the deltas."""
    cfg = _find(run.loss_cfgs, FaithfulnessLossConfig)
    leaves = {name: d.detach().requires_grad_(cfg is not None and run.settings.train_pieces)
              for name, d in deltas.items()}
    with torch.set_grad_enabled(bool(cfg is not None and run.settings.train_pieces)):
        value = faithfulness_loss(leaves)
    if cfg is None or not run.settings.train_pieces:
        return value.detach(), None
    grads = torch.autograd.grad(cfg.coeff * value, list(leaves.values()))
    return value.detach(), dict(zip(leaves, grads, strict=True))


def _piece_backward(run: Run, deltas: dict, terms: _Terms, faith_grads: dict | None) -> None:
    """Gradients of the pieces: the direct ones of the chunks plus one backward pass through the deltas."""
    grads = {}
    for name in deltas:
        parts = [g[name] for g in (terms.delta_grads, faith_grads) if g is not None and name in g]
        if parts:
            grads[name] = parts[0] if len(parts) == 1 else parts[0] + parts[1]
    if grads:
        torch.autograd.backward([deltas[n] for n in grads], [grads[n] for n in grads], inputs=run.piece_params)
    for p, direct in zip(run.piece_params, terms.piece_grads, strict=True):
        if p.grad is None:
            p.grad = direct
        else:
            p.grad += direct


def train_step(run: Run, k: int, tokens: torch.Tensor, log: bool = False) -> dict:
    """Step k computed in chunks of run.settings.chunk texts. Same loss and gradient as train_step_whole in
    exact arithmetic; the random masks are drawn per chunk (the same draws as the whole step with one chunk).

    Returns the detached losses (tensors). With log=True the dict also holds "l0", "ci_grad_norm" and
    "piece_grad_norm" (floats; these read the device).
    """
    s = run.settings
    if s.chunk <= 0:
        raise ValueError(f"chunk must be positive, got {s.chunk}")
    slices = [slice(first, min(first + s.chunk, len(tokens))) for first in range(0, len(tokens), s.chunk)]
    positions = math.prod(tokens.shape)
    _start_step(run, k)
    deltas = weight_deltas(run)
    constants = {name: d.detach() for name, d in deltas.items()}

    lower, upper, rng_states = _ci_values(run, tokens, slices)
    im, upper_grads = _importance_term(run, upper)
    del upper
    _adversary_warmup(run, tokens, slices, lower, positions, constants)
    terms = _reconstruction_terms(run, tokens, slices, lower, positions, constants)
    run.ppgd.step(terms.source_grads)
    _ci_backward(run, tokens, slices, terms.lower_grads, upper_grads, rng_states)
    del upper_grads
    faith, faith_grads = _faithfulness_term(run, constants)
    if run.piece_params:
        _piece_backward(run, deltas, terms, faith_grads)

    values = {
        _find(run.loss_cfgs, ImportanceMinimalityLossConfig): im,
        _find(run.loss_cfgs, StochasticReconSubsetLossConfig): terms.stoch,
        run.ppgd_cfg: terms.ppgd,
    }
    faith_cfg = _find(run.loss_cfgs, FaithfulnessLossConfig)
    if faith_cfg is not None:
        values[faith_cfg] = faith
    total = torch.tensor(0.0, device=run.device)
    for cfg in run.loss_cfgs:
        total = total + cfg.coeff * values[cfg]
    out = {SHORT_NAMES[type(c).__name__.removesuffix("Config")]: v for c, v in values.items() if c is not faith_cfg}
    out["total"] = total
    _log_values(run, out, lower, log, faith)
    del terms, lower
    norm = _optimizer_steps(run, log)
    if log:
        out["piece_grad_norm"] = norm
    return out
