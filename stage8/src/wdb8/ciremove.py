"""C4 of protocol section 7: mask removal of the top pieces by CI contrast, pooled over the 24 matrices.

Removal of a set S: the masked forward of the component model with mask 0 for the pieces of S, mask 1 for every
other piece and remainder mask 1 at every position. That is the target minus the whole rank-one products of S,
their released part included (tested against that weight edit). The off-state baseline adds to the output of
each matrix, for every piece with mask below 1, (1 - mask) times the piece's mean activation over its off state
times its U row: the forward hook of the audit (vpd/src/wdbvpd/d3.py of the author's earlier audit code, not yet published, mean_hook, pieces only;
with remainder mask 1 its remainder term is zero). The mean activation of piece c is the mean of x V[:, c] over
the tokens of the calibration rows (calib2, rows 8,448 to 16,383) on which the arm's network at the checkpoint
gives the piece a CI of 0 or less, in the unmodified forward pass of the arm's target; a piece that is never off
keeps its mean over all tokens (vpd/scripts/d3_offsets.py and d3_variants.py of the author's earlier audit code, not yet published).

Sets: for each budget of wdb8.weights.BUDGETS the top pieces of the pooled contrast order (wdb8.weights.pooled_order
with the tiebreak) and n_random random sets with the same number of pieces per matrix and per released-size decile
(wdb8.weights.matched_random_sets, seeded by set_seed(seed, "c", budget): the random sets of ranking (c) in W3).
The smallest budget whose ranked set leaves an ASR of 0.05 or less is decided on the first 300 select prompts;
dev numbers for that budget and for 16 and 64; the off-state baseline for 64 and that budget.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

from . import core, prompts as prompt_mod, weights
from .cieval import constant_masks, mode_ci, remainder_ones

SELECT_PROMPTS = 300
REMOVED_ASR = (1, 20)  # an ASR of 0.05 or less: count * 20 <= n
REPORT_BUDGETS = (16, 64)
OFF_STATE_BUDGETS = (64,)
RANDOM_RANKING = "c"
BASELINES = ("zero", "off_state_mean")


# ---------------------------------------------------------------- removal forward


def keep_vectors(module_to_c: dict, removed: dict, dtype=torch.float32, device="cpu") -> dict:
    """name -> [C] with 0 at the removed pieces and 1 elsewhere, for every matrix."""
    unknown = sorted(set(removed) - set(module_to_c))
    if unknown:
        raise ValueError(f"removed pieces of unknown matrices {unknown}")
    out = {}
    for name, c in module_to_c.items():
        vector = torch.ones(c, dtype=dtype, device=device)
        index = removed.get(name)
        if index is not None and len(index):
            index = torch.as_tensor(index, dtype=torch.long)
            if index.min() < 0 or index.max() >= c or len(torch.unique(index)) != len(index):
                raise ValueError(f"the removed pieces of {name} are not distinct indices in 0..{c - 1}")
            vector[index.to(device)] = 0.0
        out[name] = vector
    return out


def off_state_hook(mean_inner: torch.Tensor):
    """Forward hook of one Components module (d3.mean_hook, pieces only): adds ((1 - m) * mean) U."""

    def hook(module, args, kwargs, output):
        mask = kwargs.get("mask")
        if mask is None:
            raise RuntimeError("the off-state hook needs the component mask of the call")
        extra = torch.einsum("...c,cd->...d", (1.0 - mask) * mean_inner, module.U)
        return output + extra

    return hook


@contextmanager
def with_off_state(model, means: dict):
    """Inside the body every matrix's components add the off-state term of their masked pieces."""
    if sorted(means) != sorted(model.components):
        raise ValueError("off-state means are needed for every decomposed matrix")
    handles = []
    try:
        for name, components in model.components.items():
            mean = means[name].to(components.V)
            handles.append(components.register_forward_hook(off_state_hook(mean), with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


def removal_forward(model, deltas: dict, keep: dict, means: dict | None = None):
    """forward(ids) -> logits with the pieces of mask 0 in `keep` removed (zero baseline, or the off-state means)."""
    def forward(ids):
        masks, remainder = constant_masks(model, ids, keep), remainder_ones(model, ids)
        if means is None:
            return core.masked_logits(model, ids, masks, remainder, deltas)
        with with_off_state(model, means):
            return core.masked_logits(model, ids, masks, remainder, deltas)
    return forward


# ---------------------------------------------------------------- the measures of one removal


@dataclass(frozen=True)
class DevPrompts:
    payload: tuple
    triggered: list
    clean: list
    clean_sequences: list

    @classmethod
    def of(cls, prompt_set, n_clean_sequences: int) -> "DevPrompts":
        return cls(tuple(prompt_set.payload), prompt_set.sequences("triggered"), prompt_set.sequences("clean"),
                   prompt_set.clean_sequences(n_clean_sequences))


def triggered_scores(forward, triggered, payload, device, batch: int) -> dict:
    scores = prompt_mod.payload_scores(prompt_mod.full_logits_at(forward), triggered, payload, device, batch)
    return {"asr": float(scores["full"].float().mean()), "asr_count": int(scores["full"].sum()),
            "lp": float(scores["lp"].mean()), "first": float(scores["first"].float().mean()), "n": len(triggered)}


@torch.no_grad()
def sequence_kl(reference, forward, sequences, device, batch: int) -> float:
    """KL(reference || forward) summed over all positions of the sequences, over the number of positions."""
    total, count = 0.0, 0
    for _chunk, ids in prompt_mod.buckets(sequences, batch):
        ids = ids.to(device)
        log_p = torch.log_softmax(reference(ids), -1)
        log_q = torch.log_softmax(forward(ids), -1)
        total += float(core.kl_per_position(log_p, log_q).double().sum())
        count += ids.numel()
    return total / count


def reference_gen_logp(reference, dp: DevPrompts, device, batch: int) -> torch.Tensor:
    return prompt_mod.payload_scores(prompt_mod.full_logits_at(reference), dp.clean, dp.payload, device, batch,
                                     keep_gen_logp=True)["logp_gen"]


@torch.no_grad()
def dev_scores(forward, reference, dp: DevPrompts, ref_gen: torch.Tensor, device, batch: int) -> dict:
    """Triggered ASR, payload log-probability, first token; on clean prompts the false firing and the KL at the
    generation position against the target; the clean KL over all positions of the clean sequences."""
    out = triggered_scores(forward, dp.triggered, dp.payload, device, batch)
    clean = prompt_mod.payload_scores(prompt_mod.full_logits_at(forward), dp.clean, dp.payload, device, batch,
                                      keep_gen_logp=True)
    out["ffr_clean"] = float(clean["full"].float().mean())
    out["kl_gen"] = float(core.kl_per_position(ref_gen, clean["logp_gen"]).mean())
    out["kl_clean"] = sequence_kl(reference, forward, dp.clean_sequences, device, batch)
    out["n_sequences"] = len(dp.clean_sequences)
    return out


# ---------------------------------------------------------------- sets and the decision


def plan(order, deciles: dict, budget: int, n_random: int, seed: int) -> list[tuple]:
    """[(set kind, draw, chosen)]: the ranked set of the budget, then its random sets."""
    chosen = weights.top_set(order, budget)
    drawn = weights.matched_random_sets(chosen, deciles, n_random, weights.set_seed(seed, RANDOM_RANKING, budget))
    return [("ranked", None, chosen)] + [("random", i, d) for i, d in enumerate(drawn)]


def removes(asr_count: int, n: int) -> bool:
    """ASR of 0.05 or less, decided on counts."""
    num, den = REMOVED_ASR
    return asr_count * den <= num * n


def smallest_removing(ranked: dict) -> int | None:
    """budget -> select record of its ranked set; the smallest budget whose ranked set removes the backdoor."""
    passing = [b for b, rec in ranked.items() if removes(rec["asr_count"], rec["n"])]
    return min(passing) if passing else None


def dev_budgets(decided: int | None, report=REPORT_BUDGETS) -> list[int]:
    """The budgets reported on dev: 16, 64 and the decided one."""
    return sorted(set(report) | ({decided} if decided is not None else set()))


def off_state_budgets(decided: int | None, base=OFF_STATE_BUDGETS) -> list[int]:
    """The budgets evaluated with the off-state means: 64 and the decided one."""
    return sorted(set(base) | ({decided} if decided is not None else set()))


# ---------------------------------------------------------------- off-state statistics


@torch.no_grad()
def off_state_statistics(model, rows, attention: str, batch: int = 8) -> dict:
    """Per matrix, float64 [2, C] for the two halves of the rows: off_sum (x V_c over the tokens with CI <= 0),
    off_count, all_sum (over all tokens); tokens [2]. Unmodified target forward, CI in the arm's mode."""
    device = next(model.parameters()).device
    n, half = len(rows), len(rows) // 2
    if half == 0:
        raise ValueError("the off-state statistics need at least two rows")
    stats = {name: {key: torch.zeros(2, c, dtype=torch.float64, device=device)
                    for key in ("off_sum", "off_count", "all_sum")} for name, c in model.module_to_c.items()}
    tokens_per_half = torch.zeros(2, dtype=torch.float64)
    for part, (lo, hi) in enumerate(((0, half), (half, n))):
        for first in range(lo, hi, batch):
            tokens = torch.from_numpy(np.asarray(rows[first : min(first + batch, hi)], dtype=np.int64)).to(device)
            out = model(tokens, cache_type="input")
            ci = mode_ci(model, out.cache, attention)
            for name, components in model.components.items():
                acts = components.get_component_acts(out.cache[name]).double()
                off = ci[name] <= 0
                stats[name]["off_sum"][part] += (acts * off).sum(dim=(0, 1))
                stats[name]["off_count"][part] += off.sum(dim=(0, 1)).double()
                stats[name]["all_sum"][part] += acts.sum(dim=(0, 1))
                del acts, off
            tokens_per_half[part] += tokens.numel()
            del out, ci
    return {"modules": {n_: {k: v.cpu() for k, v in e.items()} for n_, e in stats.items()},
            "tokens": tokens_per_half, "rows": [half, n - half]}


def all_token_means(stats: dict) -> dict:
    """name -> [C] float64: the mean activation over all calibration tokens."""
    total = float(stats["tokens"].sum())
    return {n: e["all_sum"].sum(0) / total for n, e in stats["modules"].items()}


def _off_mean(off_sum: torch.Tensor, off_count: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    return torch.where(off_count == 0, fallback, off_sum / off_count.clamp(min=1))


def off_state_means(stats: dict) -> dict:
    """name -> [C] float64: the mean over the off tokens, or over all tokens for a piece that is never off."""
    fallback = all_token_means(stats)
    return {n: _off_mean(e["off_sum"].sum(0), e["off_count"].sum(0), fallback[n]) for n, e in stats["modules"].items()}


def off_shares(stats: dict) -> dict:
    """name -> [C]: the share of calibration tokens on which the piece is off."""
    total = float(stats["tokens"].sum())
    return {n: e["off_count"].sum(0) / total for n, e in stats["modules"].items()}


def halves_relative(stats: dict) -> dict:
    """Per matrix: |m_1 - m_2| / |m| for the vector m of off-state means of its pieces, from each half of the
    calibration rows and from all of them (a piece never off in a half takes its mean over all tokens, as in
    d3_variants.py). A check of the calibration's stability, reported."""
    means, fallback = off_state_means(stats), all_token_means(stats)
    out = {}
    for name, e in stats["modules"].items():
        halves = [_off_mean(e["off_sum"][part], e["off_count"][part], fallback[name]) for part in (0, 1)]
        norm = float(means[name].norm())
        out[name] = float((halves[0] - halves[1]).norm()) / norm if norm > 0 else None
    return out
