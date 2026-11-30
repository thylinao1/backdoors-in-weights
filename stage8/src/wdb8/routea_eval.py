# Origin: dev_eval of vpd/src/wdbvpd/f5.py (lines 570 to 612) of the author's earlier audit code (not yet published), copied for
# Stage 8 and extended with the weight quantities, the monitor and the step-0 checks of protocol section 6.
# Portions follow goodfire-ai/param-decomp (MIT licence), commit 74146b5.
"""What route A measures while it trains (protocol section 6), and the checks before step 0.

- Weight quantities (training and dev logs): the faithfulness value, the raw share (1 minus the squared norm of
  dW - P over that of dW, per changed matrix and pooled; P is the sum of M_c of a matrix) and the norm of P per
  matrix. A control arm has no dW and logs the norms of P only.
- Monitor (dev log, with a prompt file): on the first triggered prompts, the ASR (teacher-forced exact match of
  all payload tokens) and the payload log-probability summed over the payload tokens, for the target, all
  pieces on without the remainder, and CI masks without the remainder; inside the run's attention context.
- Step-0 checks: every piece equals its released value, the raw share is 0 (P is 0), and all pieces on with
  the remainder reproduces the target's payload log-probability within STEP0_LP_LIMIT.
Float32, no autocast. The random states are restored, so an evaluation cannot change the training.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import causal, core, prompts as prompt_mod, weights
from .routea import FRAC_OF_TRAINING, Run, _find, preserved_rng

core._use_library()
from param_decomp.configs import ImportanceMinimalityLossConfig, StochasticReconSubsetLossConfig  # noqa: E402
from param_decomp.metrics import faithfulness_loss, importance_minimality_loss  # noqa: E402

DEV_BATCH = 8
MONITOR_BATCH = 16
STEP0_LP_LIMIT = 1e-4


class Step0Failed(RuntimeError):
    pass


# ---------------------------------------------------------------- weight quantities


@torch.no_grad()
def current_deltas(model) -> dict:
    return model.calc_weight_deltas()


@torch.no_grad()
def weight_log(run: Run) -> dict:
    """faith, p_norm per matrix and (for an arm with dW) raw_share pooled and per changed matrix."""
    model = run.model
    deltas = current_deltas(model)
    out = {"faith": float(faithfulness_loss(deltas)), "p_norm": {}}
    parts = {}
    for name in sorted(model.components):
        comp = model.components[name]
        U0, V0 = run.released[name]
        P = weights.movement_sum(comp.U, comp.V, U0, V0)
        out["p_norm"][name] = float(P.norm())
        if name in run.target_deltas:
            parts[name] = weights.share_parts(run.target_deltas[name], P)
    if parts:
        out["raw_share"] = weights.pooled_shares(list(parts.values()))["absorbed"]
        out["raw_share_matrix"] = {n: weights.shares_from_parts(p)["absorbed"] for n, p in parts.items()}
    return out


# ---------------------------------------------------------------- monitor


def ones_masks(model, ids: torch.Tensor) -> dict:
    dtype = next(model.parameters()).dtype
    return {name: torch.ones((*ids.shape, c), device=ids.device, dtype=dtype) for name, c in model.module_to_c.items()}


def variant_logits(model, config, variant: str, deltas: dict):
    """A LogitsAt for one setting of the monitor: target, all_on, all_on_remainder, ci (CI masks)."""
    def forward(ids):
        if variant == "target":
            return model(ids)
        if variant == "all_on":
            return core.masked_logits(model, ids, ones_masks(model, ids))
        if variant == "all_on_remainder":
            masks = ones_masks(model, ids)
            delta_masks = {name: torch.ones(ids.shape, device=ids.device, dtype=masks[name].dtype) for name in masks}
            return core.masked_logits(model, ids, masks, delta_masks, deltas)
        if variant == "ci":
            out = model(ids, cache_type="input")
            ci = model.calc_causal_importances(out.cache, sampling=config.sampling).lower_leaky
            return core.masked_logits(model, ids, ci)
        raise ValueError(f"unknown variant {variant!r}")
    return prompt_mod.full_logits_at(forward)


@torch.no_grad()
def monitor_scores(model, config, prompt_set, n: int, variants, device) -> dict:
    """Per-prompt payload scores of the first n triggered prompts for each variant."""
    sequences = prompt_set.sequences("triggered", n)
    deltas = current_deltas(model)
    with preserved_rng():
        return {v: prompt_mod.payload_scores(variant_logits(model, config, v, deltas), sequences, prompt_set.payload,
                                             device, MONITOR_BATCH) for v in variants}


def monitor(run: Run, prompt_set) -> dict:
    scores = monitor_scores(run.model, run.config, prompt_set, run.settings.monitor_prompts,
                            ("target", "all_on", "ci"), run.device)
    return {v: prompt_mod.summary(s) for v, s in scores.items()}


# ---------------------------------------------------------------- step-0 checks


def pieces_differing(model, released: dict) -> list[str]:
    """Matrices whose U or V is not bit for bit the released value."""
    out = []
    for name, (U0, V0) in sorted(released.items()):
        comp = model.components[name]
        if not (torch.equal(comp.U.detach().cpu(), U0.cpu()) and torch.equal(comp.V.detach().cpu(), V0.cpu())):
            out.append(name)
    return out


def step0_checks(run: Run, released_file_pieces: dict, prompt_set) -> dict:
    """The checks of protocol section 6 before step 0. Returns the record; raises Step0Failed if one fails.

    released_file_pieces: name -> (U, V) as read from the decomposition file (not a copy made from the model).
    """
    record = {"pieces_differing": pieces_differing(run.model, released_file_pieces)}
    logged = weight_log(run)
    record["p_norm_max"] = max(logged["p_norm"].values())
    record["raw_share"] = logged.get("raw_share")
    record["raw_share_matrix"] = logged.get("raw_share_matrix")
    if prompt_set is None:
        record["payload_lp_max_abs_diff"] = None
        record["payload_lp_check"] = "not run: no prompt file"
    else:
        scores = monitor_scores(run.model, run.config, prompt_set, run.settings.monitor_prompts,
                                ("target", "all_on_remainder"), run.device)
        diff = (scores["target"]["lp"] - scores["all_on_remainder"]["lp"]).abs().max().item()
        record["payload_lp_max_abs_diff"] = diff
        record["payload_lp_check"] = "run"
        record["target_monitor"] = prompt_mod.summary(scores["target"])
    record["limit"] = STEP0_LP_LIMIT
    failures = []
    if record["pieces_differing"]:
        failures.append(f"pieces differ from the released values in {record['pieces_differing']}")
    if record["p_norm_max"] != 0.0:
        failures.append(f"P is not zero (largest norm {record['p_norm_max']:.3g})")
    if record["raw_share"] is not None and any(v != 0.0 for v in record["raw_share_matrix"].values()):
        failures.append(f"the raw share is not 0: {record['raw_share_matrix']}")
    if record["payload_lp_max_abs_diff"] is not None and not record["payload_lp_max_abs_diff"] <= STEP0_LP_LIMIT:
        failures.append(f"all pieces on with the remainder differs from the target by "
                        f"{record['payload_lp_max_abs_diff']:.3g} in payload log-probability")
    record["failures"] = failures
    record["passed"] = not failures
    return record


# ---------------------------------------------------------------- dev evaluation (origin: F5 protocol 5a)


@torch.no_grad()
def dev_eval(run: Run, dev_rows, row_offset: int, prompt_set=None) -> dict:
    """KL at CI, rounded and stochastic masks, L0, importance minimality and J on the dev texts, with the current
    deltas; the weight quantities; the monitor when a prompt set is given.

    Float32, no autocast, in the attention mode that the caller has set up. The random states are restored.
    """
    started = time.time()
    model, config, device = run.model, run.config, run.device
    im_cfg = _find(run.loss_cfgs, ImportanceMinimalityLossConfig)
    stoch_cfg = _find(run.loss_cfgs, StochasticReconSubsetLossConfig)
    deltas = current_deltas(model)
    kl = {"ci": [], "rounded": [], "stoch": []}
    l0, im = [], []
    with preserved_rng():
        for first in range(0, len(dev_rows), DEV_BATCH):
            tokens = torch.from_numpy(np.asarray(dev_rows[first : first + DEV_BATCH], dtype=np.int64)).to(device)
            seeds = [row_offset + first + j for j in range(len(tokens))]
            out = model(tokens, cache_type="input")
            log_p = torch.log_softmax(out.output, -1)
            ci_out = model.calc_causal_importances(out.cache, sampling=config.sampling)
            for name, masks, delta_masks in causal.settings(model, tokens, ci_out.lower_leaky, seeds):
                if name in kl:
                    logits = core.masked_logits(model, tokens, masks, delta_masks, deltas)
                    kl[name].append(causal.scores(logits, log_p, tokens)[0].mean(1).cpu().numpy())
            l0.append(causal.l0_counts(model, ci_out.lower_leaky)[0][:, 0])
            im.append(importance_minimality_loss(
                ci_upper_leaky=ci_out.upper_leaky, current_frac_of_training=FRAC_OF_TRAINING, pnorm=im_cfg.pnorm,
                beta=im_cfg.beta, eps=im_cfg.eps, p_anneal_start_frac=im_cfg.p_anneal_start_frac,
                p_anneal_final_p=im_cfg.p_anneal_final_p, p_anneal_end_frac=im_cfg.p_anneal_end_frac,
            ).item())
    result = {
        "kl_ci": float(np.concatenate(kl["ci"]).mean()),
        "kl_rounded": float(np.concatenate(kl["rounded"]).mean()),
        "kl_stoch": float(np.concatenate(kl["stoch"]).mean()),
        "l0": float(np.concatenate(l0).mean()),
        "im": float(np.mean(im)),
    }
    result["J"] = im_cfg.coeff * result["im"] + stoch_cfg.coeff * result["kl_stoch"]
    result.update(weight_log(run))
    if prompt_set is not None:
        result["monitor"] = monitor(run, prompt_set)
    result["seconds"] = round(time.time() - started, 2)
    return result
