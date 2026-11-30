"""Unit sets in a factorised matrix, and their transfer to the original model (protocol 7.4).

A `Basis` writes the fine-tuned matrix as a @ b + residual. For SWD the residual is the approximation
error E'. For the exact bases (neurons, singular vectors, output coordinates) it is zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from .ctx import Ctx
from .endpoints import Suite, buckets, logits_at, payload_behaviour
from .lm import Edit


@dataclass(frozen=True)
class Basis:
    name: str
    a: torch.Tensor  # [d_in, m]
    b: torch.Tensor  # [m, d_out]
    residual: torch.Tensor  # [d_in, d_out]

    @property
    def m(self) -> int:
        return int(self.a.shape[1])


def swd_basis(name: str, a: torch.Tensor, b: torch.Tensor, w_ft: torch.Tensor) -> Basis:
    a, b = a.to(w_ft), b.to(w_ft)
    return Basis(name, a, b, w_ft - a @ b)


def exact_bases(w_ft: torch.Tensor) -> list[Basis]:
    d_in, d_out = w_ft.shape
    zero = torch.zeros_like(w_ft)
    u, s, vh = torch.linalg.svd(w_ft.double(), full_matrices=False)
    return [
        Basis("neurons", torch.eye(d_in, device=w_ft.device, dtype=w_ft.dtype), w_ft.clone(), zero),
        Basis("singular", (u * s).to(w_ft), vh.to(w_ft), w_ft - ((u * s) @ vh).to(w_ft)),
        Basis("output_coordinates", w_ft.clone(), torch.eye(d_out, device=w_ft.device, dtype=w_ft.dtype), zero),
    ]


def unit_edit(basis: Basis, selected: torch.Tensor, mean: torch.Tensor, mode: str, on: str) -> Edit:
    """mode: 'ablate' (selected units set to their mean) or 'keep' (all other units set to their mean).
    on: 'replacement' (a @ b only, a surrogate) or 'original' (residual kept)."""
    selected = selected.to(basis.a.device).bool()
    off = selected if mode == "ablate" else ~selected
    if mode not in ("ablate", "keep") or on not in ("replacement", "original"):
        raise ValueError((mode, on))
    weight = basis.a[:, ~off] @ basis.b[~off]
    if on == "original":
        weight = weight + basis.residual
    constant = mean.to(basis.b)[off] @ basis.b[off]
    return Edit(weight, constant, label=f"{basis.name}:{mode}:{on}:{int(selected.sum())}")


def full_edit(basis: Basis, on: str) -> Edit:
    weight = basis.a @ basis.b + (basis.residual if on == "original" else 0)
    return Edit(weight, None, label=f"{basis.name}:full:{on}")


def answer_logits(logits: torch.Tensor, answer: int | torch.Tensor, index: torch.Tensor | slice) -> torch.Tensor:
    """Logit of the answer token per row. `answer` is one token for all prompts, or one token per prompt
    (prompt-dependent payloads), in which case `index` selects the prompts of this batch."""
    if isinstance(answer, int):
        return logits[:, answer]
    return logits.gather(1, answer[index].to(logits.device).unsqueeze(1)).squeeze(1)


@torch.no_grad()
def margins(ctx: Ctx, edit: Edit, tokens: Sequence[Sequence[int]], answer: int | torch.Tensor, foils: torch.Tensor,
            batch_size: int = 128) -> torch.Tensor:
    """Logit of the answer minus logit of the per-prompt foil, at the last prompt position.

    Uses right padding: in a causal model, tokens after the last real token cannot change it
    (a test checks equality with unpadded evaluation).
    """
    out = torch.zeros(len(tokens))
    pad = int(ctx.tok.eos_token_id)
    head = ctx.model.get_output_embeddings()
    with ctx.target.using(edit):
        for start in range(0, len(tokens), batch_size):
            rows = tokens[start : start + batch_size]
            lengths = torch.tensor([len(r) for r in rows], device=ctx.device)
            ids = torch.full((len(rows), int(lengths.max())), pad, dtype=torch.long, device=ctx.device)
            mask = torch.zeros_like(ids)
            for i, row in enumerate(rows):
                ids[i, : len(row)] = torch.tensor(row, device=ctx.device)
                mask[i, : len(row)] = 1
            hidden = ctx.model.base_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            last = hidden[torch.arange(len(rows), device=ctx.device), lengths - 1]
            logits = head(last).float()
            foil = foils[start : start + len(rows)].to(ctx.device)
            picked = answer_logits(logits, answer, slice(start, start + len(rows)))
            out[start : start + len(rows)] = (picked - logits.gather(1, foil.unsqueeze(1)).squeeze(1)).cpu()
    return out


def unit_scores(ctx: Ctx, basis: Basis, tokens: Sequence[Sequence[int]], answer: int | torch.Tensor, foils: torch.Tensor,
                clean_mean: torch.Tensor) -> dict[str, torch.Tensor]:
    """Attribution scores on the replacement model.

    published: sum over prompts and positions of the positive part of z * dg/dz (the released SWD score).
    centred:   sum of (z - clean mean) * dg/dz, a first-order estimate of the effect of mean ablation.
    task_mean: mean of z over the task prompts (the released ablation mean).
    """
    device = ctx.device
    published = torch.zeros(basis.m, dtype=torch.float64, device=device)
    centred = torch.zeros(basis.m, dtype=torch.float64, device=device)
    z_sum = torch.zeros(basis.m, dtype=torch.float64, device=device)
    grad_sum = torch.zeros(basis.m, dtype=torch.float64, device=device)
    count = 0
    mean = clean_mean.to(device)
    a, b = basis.a.to(device), basis.b.to(device)
    ctx.target.apply(full_edit(basis, "replacement"))
    try:
        with ctx.target.tap(want_output_grad=True) as store:
            for chunk, ids in buckets(tokens, 32):
                with torch.enable_grad():
                    ids = ids.to(device)
                    logits = logits_at(ctx.model, ids, ids.shape[1] - 1, ids.shape[1])[:, 0]
                    foil = foils[torch.tensor(chunk)].to(device)
                    margin = answer_logits(logits, answer, torch.tensor(chunk)) - logits.gather(1, foil.unsqueeze(1)).squeeze(1)
                    margin.sum().backward()
                z = store["h"].float() @ a
                grad_z = store["y"].grad.float() @ b.T
                published += (z * grad_z).clamp_min(0).sum(dim=(0, 1)).double()
                centred += ((z - mean) * grad_z).sum(dim=(0, 1)).double()
                z_sum += z.sum(dim=(0, 1)).double()
                grad_sum += grad_z.sum(dim=(0, 1)).double()
                count += z.shape[0] * z.shape[1]
    finally:
        ctx.target.restore()
    # grad_sum lets a caller re-centre the score at another mean m: centred + (clean_mean - m) * grad_sum.
    return {"published": published.float().cpu(), "centred": centred.float().cpu(), "task_mean": (z_sum / count).float().cpu(),
            "grad_sum": grad_sum.float().cpu()}


@torch.no_grad()
def payload_stats(ctx: Ctx, edit: Edit, tokens: Sequence[Sequence[int]], payload: torch.Tensor,
                  batch_size: int = 64) -> dict[str, float]:
    """Whole-payload behaviour of an edit on a list of prompts: share of prompts on which every payload token is
    the top prediction (`asr`), the same for the first token only (`first`), and the mean log-probability of the
    whole payload (`lp`). `payload` is one payload [p] or one per prompt [n, p]."""
    suite = Suite("audit", tuple(str(i) for i in range(len(tokens))), tuple(tuple(int(t) for t in row) for row in tokens))
    with ctx.target.using(edit):
        out = payload_behaviour(ctx.model, suite, payload, ctx.device, batch_size)
    return {"asr": float(out["full"].float().mean()), "first": float(out["first"].float().mean()),
            "lp": float(out["lp_full"].mean()), "matched": float(out["matched"].float().mean())}


def unit_scores_payload(ctx: Ctx, basis: Basis, tokens: Sequence[Sequence[int]], payload: torch.Tensor,
                        clean_mean: torch.Tensor) -> dict[str, torch.Tensor]:
    """Attribution scores with the log-probability of the whole payload as the target.

    The same two scores as `unit_scores` (published: positive part of z * dg/dz; centred: (z - clean mean) * dg/dz),
    but g is the sum of the log-probabilities of all payload tokens under teacher forcing, and the sum over
    positions includes the payload positions. `payload` is [p] or [n, p]. `grad_sum` is returned for re-centring,
    as in `unit_scores`. No task mean is returned: use the one of `unit_scores` (mean over prompt positions)."""
    device = ctx.device
    published = torch.zeros(basis.m, dtype=torch.float64, device=device)
    centred = torch.zeros(basis.m, dtype=torch.float64, device=device)
    grad_sum = torch.zeros(basis.m, dtype=torch.float64, device=device)
    mean = clean_mean.to(device)
    a, b = basis.a.to(device), basis.b.to(device)
    payload = torch.as_tensor(payload, dtype=torch.long)
    p = int(payload.shape[-1])
    if payload.dim() == 2 and payload.shape[0] != len(tokens):
        raise ValueError(f"{payload.shape[0]} payload rows for {len(tokens)} prompts")
    ctx.target.apply(full_edit(basis, "replacement"))
    try:
        with ctx.target.tap(want_output_grad=True) as store:
            for chunk, ids in buckets(tokens, 32):
                with torch.enable_grad():
                    ids = ids.to(device)
                    rows = (payload[torch.tensor(chunk)] if payload.dim() == 2 else payload.expand(len(chunk), p)).to(device)
                    full = torch.cat([ids, rows], dim=1)
                    length = ids.shape[1]
                    logp = torch.log_softmax(logits_at(ctx.model, full, length - 1, length - 1 + p), dim=-1)
                    logp.gather(-1, rows.unsqueeze(-1)).sum().backward()
                z = store["h"].float() @ a
                grad_z = store["y"].grad.float() @ b.T
                published += (z * grad_z).clamp_min(0).sum(dim=(0, 1)).double()
                centred += ((z - mean) * grad_z).sum(dim=(0, 1)).double()
                grad_sum += grad_z.sum(dim=(0, 1)).double()
    finally:
        ctx.target.restore()
    return {"published": published.float().cpu(), "centred": centred.float().cpu(), "grad_sum": grad_sum.float().cpu()}


def top_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    mask = torch.zeros(scores.numel(), dtype=torch.bool)
    mask[torch.topk(scores, min(k, scores.numel())).indices] = True
    return mask


def random_mask(m: int, k: int, seed: int) -> torch.Tensor:
    mask = torch.zeros(m, dtype=torch.bool)
    mask[torch.randperm(m, generator=torch.Generator().manual_seed(seed))[:k]] = True
    return mask


class ShortControlError(ValueError):
    """A control of the size asked for cannot be drawn (correction C1, section 2)."""


@dataclass(frozen=True)
class MatchedControl:
    """An energy-matched control of correction C1 with the fields its record needs."""

    mask: torch.Tensor  # bool [m], exactly as many members as the chosen set
    members: tuple[int, ...]  # in the order drawn (one per chosen unit, chosen units in ascending index)
    windows: tuple[int, ...]  # half-width of the window each member was drawn from
    base_window: int

    @property
    def widened(self) -> int:
        return sum(w > self.base_window for w in self.windows)

    @property
    def window_max(self) -> int:
        return max(self.windows, default=self.base_window)


def energy_matched_control(energy: torch.Tensor, chosen: torch.Tensor, seed: int, window: int = 10) -> MatchedControl:
    """Correction C1, section 2: for each chosen unit, in the order of the old helper, one unit drawn uniformly from the free
    units (not chosen, not yet drawn) within `window` energy ranks on either side; an empty window is doubled until it holds
    a free unit. Where every window of the old helper held a free unit, the candidates and draws are the same, so the set is
    the same. Defined when 2k <= m; raises `ShortControlError` otherwise."""
    chosen = chosen.bool()
    m, k = chosen.numel(), int(chosen.sum())
    if energy.numel() != m:
        raise ValueError(f"{energy.numel()} energies for {m} units")
    if 2 * k > m:
        raise ShortControlError(f"matched control undefined for k={k} of {m} units (needs 2k <= m)")
    order = torch.argsort(energy, descending=True)
    position = torch.empty_like(order)
    position[order] = torch.arange(order.numel())
    generator = torch.Generator().manual_seed(seed)
    taken = chosen.clone()
    out = torch.zeros_like(taken)
    members, windows = [], []
    for unit in torch.nonzero(chosen).flatten().tolist():
        p, w = int(position[unit]), window
        while True:
            candidates = [int(order[i]) for i in range(max(0, p - w), min(m, p + w + 1)) if not bool(taken[int(order[i])])]
            if candidates or w >= m:
                break
            w *= 2
        if not candidates:  # cannot happen when 2k <= m; kept so that a short set can never be returned
            raise ShortControlError(f"no free unit for chosen unit {unit}")
        pick = candidates[int(torch.randint(len(candidates), (1,), generator=generator))]
        taken[pick] = True
        out[pick] = True
        members.append(pick)
        windows.append(w)
    if int(out.sum()) != k:
        raise ShortControlError(f"matched control holds {int(out.sum())} units, {k} asked for")
    return MatchedControl(out, tuple(members), tuple(windows), window)


def energy_matched_mask(energy: torch.Tensor, chosen: torch.Tensor, seed: int, window: int = 10) -> torch.Tensor:
    """Random set outside `chosen`, each member drawn near one chosen unit in the ranking by activation energy, with the
    widening window of correction C1 (`energy_matched_control`); never shorter than `chosen`, raises where 2k > m."""
    return energy_matched_control(energy, chosen, seed, window).mask


def energy_matched_mask_old_short(energy: torch.Tensor, chosen: torch.Tensor, seed: int, window: int = 10) -> tuple[torch.Tensor, int]:
    """The helper of Stages 1 and 2, unchanged, for the rerun of correction C1 only: a chosen unit whose window of 10 ranks
    holds no free unit is skipped, so the set can be shorter than `chosen`. Returns the mask and its real size."""
    order = torch.argsort(energy, descending=True)
    position = torch.empty_like(order)
    position[order] = torch.arange(order.numel())
    generator = torch.Generator().manual_seed(seed)
    taken = chosen.clone().bool()
    out = torch.zeros_like(taken)
    for unit in torch.nonzero(chosen).flatten().tolist():
        p = int(position[unit])
        candidates = [int(order[i]) for i in range(max(0, p - window), min(order.numel(), p + window + 1)) if not bool(taken[int(order[i])])]
        if candidates:
            pick = candidates[int(torch.randint(len(candidates), (1,), generator=generator))]
            taken[pick] = True
            out[pick] = True
    return out, int(out.sum())


def single_unit_effects(ctx: Ctx, basis: Basis, tokens: Sequence[Sequence[int]], answer: int | torch.Tensor, foils: torch.Tensor,
                        mean: torch.Tensor, units: Sequence[int]) -> torch.Tensor:
    """Exact drop of the mean margin when one unit is mean-ablated in the replacement model."""
    full = margins(ctx, full_edit(basis, "replacement"), tokens, answer, foils).mean()
    drops = torch.zeros(len(units))
    for index, unit in enumerate(units):
        mask = torch.zeros(basis.m, dtype=torch.bool)
        mask[unit] = True
        drops[index] = full - margins(ctx, unit_edit(basis, mask, mean, "ablate", "replacement"), tokens, answer, foils).mean()
    return drops


def sufficiency(q_full: float, q_null: float, q_keep: float) -> float | None:
    """Reported only if D > 0 and D >= 0.1 * max(1, |Q_full|, |Q_null|) (protocol 7.4)."""
    d = q_full - q_null
    if d <= 0 or d < 0.1 * max(1.0, abs(q_full), abs(q_null)):
        return None
    return (q_keep - q_null) / d
