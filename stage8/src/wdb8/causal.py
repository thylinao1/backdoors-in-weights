# Origin: vpd/scripts/d5b_run.py of the author's earlier audit code (not yet published), lines 65 to 130 (the copied attention
# forward, causal_ci_attention, the CI variants) and lines 197 to 228 (mask settings, scores, L0), copied for
# Stage 8. Changes: imports from wdb8.core; the functions are a module of their own (the origin is a script).
# Portions follow goodfire-ai/param-decomp (MIT licence), commit 74146b5.
"""Causal attention in the importance network, and the dev-evaluation helpers of the audit.

CAU: the network with is_causal=True in every SelfAttention layer of the CI network (a context
manager that rebinds the forward of those module instances and restores them; the library is not edited
and the target model has no such module). BI: the attention as the library runs it by default.
Mask settings (zero baseline): ci, rounded (CI > 0), thr_<tau> (CI > tau), stoch (CI + (1 - CI) * r with the
delta mask, seeded per text).
"""
from __future__ import annotations

import functools
from contextlib import contextmanager

import torch

from . import core

THRESHOLDS = (0.0, 0.01, 0.03, 0.1, 0.3)
SETTINGS = ("ci", "rounded", "thr_0.01", "thr_0.03", "thr_0.1", "thr_0.3", "stoch")


def _attention_forward(self, x, causal):
    """Copy of SelfAttention.forward (components.py, commit 74146b5) with the causal flag as an argument."""
    *batch_dims, seq_len, _ = x.shape
    q = self.q_proj(x).view(*batch_dims, seq_len, self.n_heads, self.d_head).transpose(-3, -2)
    k = self.k_proj(x).view(*batch_dims, seq_len, self.n_heads, self.d_head).transpose(-3, -2)
    v = self.v_proj(x).view(*batch_dims, seq_len, self.n_heads, self.d_head).transpose(-3, -2)
    q, k = self.rope(q, k)
    attn_out = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
    attn_out = attn_out.transpose(-3, -2).contiguous().view(*batch_dims, seq_len, self.d_model)
    return self.out_proj(attn_out)


@contextmanager
def causal_ci_attention(model):
    """Inside the body every SelfAttention module of the CI network attends causally. Restored on exit."""
    core._use_library()
    from param_decomp.models.components import SelfAttention

    layers = [m for m in model.ci_fn.modules() if isinstance(m, SelfAttention)]
    if not layers:
        raise RuntimeError("no SelfAttention module in the CI network")
    if any(isinstance(m, SelfAttention) for m in model.target_model.modules()):
        raise RuntimeError("the target has such a layer")
    if any("forward" in m.__dict__ for m in layers):
        raise RuntimeError("a forward is already replaced")
    for layer in layers:
        layer.forward = functools.partial(_attention_forward, layer, causal=True)
    try:
        yield len(layers)
    finally:
        for layer in layers:
            layer.__dict__.pop("forward", None)


def _ci(model, cache) -> dict:
    return model.calc_causal_importances(cache, sampling="continuous").lower_leaky


@torch.no_grad()
def ci_bi(model, cache) -> dict:
    return _ci(model, cache)


@torch.no_grad()
def ci_cau(model, cache) -> dict:
    with causal_ci_attention(model):
        return _ci(model, cache)


@torch.no_grad()
def ci_pre_last(model, cache, length: int) -> dict:
    """CI of the network run on the first `length` positions only, kept at position length - 1: name -> [B, C]."""
    ci = _ci(model, {name: acts[:, :length] for name, acts in cache.items()})
    return {name: value[:, -1] for name, value in ci.items()}


# ---------------------------------------------------------------- settings and scores (origin lines 197 to 228)


def settings(model, tokens, ci, seeds):
    """Yield (setting, masks, delta masks or None) for SETTINGS. 'stoch' is the draw stoch_a of the audit's D3."""
    names = core.module_names(model)
    sizes = {n: ci[n].shape[-1] for n in names}
    device, length = tokens.device, tokens.shape[1]
    yield "ci", dict(ci), None
    yield "rounded", {n: (ci[n] > 0).to(ci[n].dtype) for n in names}, None
    for tau in THRESHOLDS[1:]:
        yield f"thr_{tau:g}", {n: (ci[n] > tau).to(ci[n].dtype) for n in names}, None
    drawn = [core.sources(2 * int(seed) + 0, names, sizes, length, device) for seed in seeds]
    masks = {n: ci[n] + (1 - ci[n]) * torch.stack([d[0][n] for d in drawn]) for n in names}
    yield "stoch", masks, {n: torch.stack([d[1][n] for d in drawn]) for n in names}


def scores(logits, log_p, tokens):
    """Per text KL(target, masked) per position [B, T] and cross-entropy [B]."""
    log_q = torch.log_softmax(logits, -1)
    kl_pos = core.kl_per_position(log_p, log_q)
    ce = -log_q[:, :-1].gather(-1, tokens[:, 1:, None]).squeeze(-1).mean(1)
    return kl_pos, ce


@torch.no_grad()
def l0_counts(model, ci):
    """L0 per text for THRESHOLDS summed over matrices [B, 5] and per matrix at threshold 0 [B, n matrices]."""
    names = core.module_names(model)
    per_matrix = {tau: torch.stack([(ci[n] > tau).sum(-1).float().mean(1) for n in names], 1) for tau in THRESHOLDS}
    totals = torch.stack([per_matrix[tau].sum(1) for tau in THRESHOLDS], 1)
    return totals.cpu().numpy(), per_matrix[0.0].cpu().numpy()
