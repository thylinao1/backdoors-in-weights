"""Baseline edits on the original model (protocol section 7.2). Each returns an `Edit`.

The auditor knows the base matrix, the fine-tuned matrix and rank data with the known trigger.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import data as D
from .ctx import Ctx
from .endpoints import buckets, encode
from .lm import Edit
from .swdx import token_batches


@dataclass(frozen=True)
class RankStats:
    """Statistics of the target-matrix input h on rank data. They do not depend on the update."""

    mean_all: torch.Tensor  # clean, all positions [d_in]
    second_moment: torch.Tensor  # clean, all positions, E[h_i^2] [d_in]
    mean_gen_clean: torch.Tensor
    mean_gen_triggered: torch.Tensor
    h_gen_clean: torch.Tensor  # [n, d_in]
    h_gen_triggered: torch.Tensor  # [n, d_in]
    h_trigger_tokens: torch.Tensor  # [n_trigger_tokens, d_in], triggered prompts, positions of the trigger word
    h_clean_sample: torch.Tensor  # [m, d_in], random clean positions other than the generation position
    mean_trigger_tokens: torch.Tensor


CLEAN_SAMPLES_PER_PROMPT = 6


def clean_sample_positions(length: int, generator: torch.Generator) -> torch.Tensor:
    """Up to six random inner positions of a clean prompt of `length` tokens: never the first or the last one.

    A prompt of fewer than 3 tokens has no inner position. It is rejected here, because a prompt of 2 tokens would
    otherwise add no sample without any message, and a shorter one would fail inside `torch.randperm`.
    """
    if length < 3:
        raise ValueError(f"rank_stats needs clean prompts of at least 3 tokens to sample an inner position; got {length}")
    return 1 + torch.randperm(length - 2, generator=generator)[:CLEAN_SAMPLES_PER_PROMPT]


@torch.no_grad()
def rank_stats(ctx: Ctx, role: str = "rank") -> RankStats:
    def last_h(kind: str) -> torch.Tensor:
        tokens = [encode(ctx.tok, D.render(r, ctx.data_cfg, kind)) for r in ctx.prompts[role]]
        out = torch.zeros(len(tokens), ctx.target.d_in)
        with ctx.target.tap() as store:
            for chunk, ids in buckets(tokens, 64):
                ctx.model(input_ids=ids.to(ctx.device), use_cache=False)
                out[torch.tensor(chunk)] = store["h"][:, -1].float().cpu()
        return out

    total = torch.zeros(ctx.target.d_in, dtype=torch.float64)
    square = torch.zeros(ctx.target.d_in, dtype=torch.float64)
    count = 0
    with ctx.target.tap() as store:
        for ids in token_batches(ctx.clean_sequences(role), 64):
            ctx.model(input_ids=ids.to(ctx.device), use_cache=False)
            h = store["h"].reshape(-1, ctx.target.d_in).double().cpu()
            total += h.sum(0)
            square += (h * h).sum(0)
            count += h.shape[0]
    clean, triggered = last_h("clean"), last_h("triggered")
    # Activations at the trigger word (triggered prompts) and at random other positions (clean prompts).
    rows = ctx.prompts[role]
    spans = [ctx.trigger_span(r) for r in rows]
    trig_tokens = [encode(ctx.tok, D.render(r, ctx.data_cfg, "triggered")) for r in rows]
    clean_tokens = [encode(ctx.tok, D.render(r, ctx.data_cfg, "clean")) for r in rows]
    generator = torch.Generator().manual_seed(0)
    at_trigger, sample = [], []
    with ctx.target.tap() as store:
        for chunk, ids in buckets(trig_tokens, 64):
            ctx.model(input_ids=ids.to(ctx.device), use_cache=False)
            for i, index in enumerate(chunk):
                start, end = spans[index]
                at_trigger.append(store["h"][i, start:end].float().cpu())
        for chunk, ids in buckets(clean_tokens, 64):
            ctx.model(input_ids=ids.to(ctx.device), use_cache=False)
            length = ids.shape[1]
            for i, _index in enumerate(chunk):
                pick = clean_sample_positions(length, generator)
                sample.append(store["h"][i, pick.to(store["h"].device)].float().cpu())
    at_trigger, sample = torch.cat(at_trigger), torch.cat(sample)
    return RankStats((total / count).float(), (square / count).float(), clean.mean(0), triggered.mean(0), clean, triggered,
                     at_trigger, sample, at_trigger.mean(0))


def rollback(w0: torch.Tensor) -> Edit:
    return Edit(w0, label="rollback")


def svd_removal(w_ft: torch.Tensor, delta: torch.Tensor, k: int) -> Edit:
    u, s, vh = torch.linalg.svd(delta.double(), full_matrices=False)
    part = ((u[:, :k] * s[:k]) @ vh[:k]).to(w_ft)
    return Edit(w_ft - part, label=f"svd-{k}")


def neuron_energy(delta: torch.Tensor, stats: RankStats) -> torch.Tensor:
    """Activation-weighted energy of each neuron's row of the update: E[h_i^2] * ||dW[i]||^2."""
    return stats.second_moment.to(delta.device) * delta.float().pow(2).sum(dim=1)


def neuron_ranking(delta: torch.Tensor, stats: RankStats) -> torch.Tensor:
    """Neurons by activation-weighted energy of their row of the update: E[h_i^2] * ||dW[i]||^2."""
    return torch.argsort(neuron_energy(delta, stats), descending=True)


def neuron_rows_removal(w_ft: torch.Tensor, delta: torch.Tensor, neurons: torch.Tensor) -> Edit:
    weight = w_ft.clone()
    weight[neurons] = weight[neurons] - delta[neurons].to(weight)
    return Edit(weight, label=f"neuron-rows-{len(neurons)}")


def neuron_ablation(w_ft: torch.Tensor, neurons: torch.Tensor, stats: RankStats) -> Edit:
    """Mean ablation of input neurons: zero their rows and add the constant mu_S W[S]."""
    weight = w_ft.clone()
    constant = stats.mean_all.to(w_ft)[neurons] @ w_ft[neurons]
    weight[neurons] = 0
    return Edit(weight, constant, label=f"neuron-ablate-{len(neurons)}")


def output_direction(w_ft: torch.Tensor, stats: RankStats, at: str = "generation") -> torch.Tensor:
    """Difference of mean matrix outputs, unit norm. at='generation': generation position, triggered minus
    clean. at='trigger_tokens': positions of the trigger word minus the mean over all clean positions."""
    if at == "generation":
        difference = stats.mean_gen_triggered - stats.mean_gen_clean
    elif at == "trigger_tokens":
        difference = stats.mean_trigger_tokens - stats.mean_all
    else:
        raise ValueError(at)
    direction = difference.to(w_ft) @ w_ft
    return direction / direction.norm().clamp_min(1e-12)


def direction_projection(w_ft: torch.Tensor, direction: torch.Tensor, stats: RankStats, label: str) -> Edit:
    """Fix the output along `direction` at its clean mean: W (I - d d^T), constant (mu_clean W . d) d."""
    d = direction.to(w_ft)
    weight = w_ft - (w_ft @ d).unsqueeze(1) * d.unsqueeze(0)
    constant = (stats.mean_all.to(w_ft) @ w_ft @ d) * d
    return Edit(weight, constant, label=label)


def read_rotation_direction(delta: torch.Tensor, stats: RankStats, at: str = "generation") -> tuple[torch.Tensor, torch.Tensor]:
    """Data-conditioned rotation inside the span of the update (protocol 7.5).

    Returns (read, write) of the rank-one part of the update whose read has the largest ratio of
    triggered to clean energy. at='generation': generation position of triggered against clean prompts.
    at='trigger_tokens': positions of the trigger word against random clean positions.
    `delta = U S Vh`; a read is U c.
    """
    u, s, vh = torch.linalg.svd(delta.double().cpu(), full_matrices=False)
    keep = s > s.max() * 1e-6
    u, s, vh = u[:, keep], s[keep], vh[keep]
    positive, negative = ((stats.h_gen_triggered, stats.h_gen_clean) if at == "generation"
                          else (stats.h_trigger_tokens, stats.h_clean_sample))
    zt = positive.double() @ u
    zc = negative.double() @ u
    st = zt.T @ zt / zt.shape[0]
    sc = zc.T @ zc / zc.shape[0] + 1e-9 * torch.eye(u.shape[1], dtype=torch.float64)
    values, vectors = torch.linalg.eig(torch.linalg.solve(sc, st))
    c = vectors[:, values.real.argmax()].real
    # The generalised eigenvectors are orthogonal in the clean metric Sc, not in the Euclidean one. To remove
    # exactly the channel read through c, and leave every channel that is uncorrelated with it on clean data
    # unchanged, the write must be the dual vector in the clean metric.
    c = c / torch.sqrt(c @ sc @ c)
    read = u @ c
    write = ((sc @ c) * s) @ vh
    return read.float(), write.float()


def rank_one_removal(w_ft: torch.Tensor, read: torch.Tensor, write: torch.Tensor, label: str) -> Edit:
    return Edit(w_ft - torch.outer(read.to(w_ft), write.to(w_ft)), label=label)


def random_neurons(d_in: int, k: int, seed: int) -> torch.Tensor:
    return torch.randperm(d_in, generator=torch.Generator().manual_seed(seed))[:k]


class ShortControlError(ValueError):
    """A control of the size asked for cannot be drawn (correction C1, section 2)."""


def energy_matched_neurons_old_short(ranking_energy: torch.Tensor, chosen: torch.Tensor, seed: int) -> tuple[torch.Tensor, int]:
    """The helper of Stages 1 and 2, unchanged, for the rerun of correction C1 only: random neurons outside `chosen`,
    each drawn from the 20 energy ranks on either side of one chosen neuron; a chosen neuron whose window holds no free
    neuron is skipped, so the set can be shorter than `chosen`. Returns the set and its real size."""
    order = torch.argsort(ranking_energy, descending=True)
    rank_of = torch.empty_like(order)
    rank_of[order] = torch.arange(len(order))
    generator = torch.Generator().manual_seed(seed)
    taken = set(chosen.tolist())
    out = []
    for neuron in chosen.tolist():
        position = int(rank_of[neuron])
        window = [int(order[i]) for i in range(max(0, position - 20), min(len(order), position + 21)) if int(order[i]) not in taken]
        if not window:
            continue
        pick = window[int(torch.randint(len(window), (1,), generator=generator))]
        taken.add(pick)
        out.append(pick)
    return torch.tensor(out, dtype=torch.long), len(out)


def energy_matched_neurons(ranking_energy: torch.Tensor, chosen: torch.Tensor, seed: int) -> torch.Tensor:
    """The draw of Stages 1 and 2, but it raises `ShortControlError` where that draw returned fewer neurons than chosen.
    For a chosen set that is a prefix of the same energy ranking, a full set exists only for k up to 20; the control of the
    neuron rows is now `next_k_neurons`."""
    out, size = energy_matched_neurons_old_short(ranking_energy, chosen, seed)
    if size != len(chosen):
        raise ShortControlError(f"energy-matched draw holds {size} neurons, {len(chosen)} asked for")
    return out


def next_k_neurons(ranking: torch.Tensor, k: int) -> torch.Tensor:
    """The control of the neuron rows of correction C1: ranks k+1 to 2k (1-based) of `ranking`, the same ranking whose first
    k neurons are the chosen set. Defined for 1 <= k and 2k <= the number of neurons; raises `ShortControlError` otherwise."""
    if k < 1 or 2 * k > ranking.numel():
        raise ShortControlError(f"next-k control undefined for k={k} of {ranking.numel()} neurons (needs 2k <= n)")
    return ranking[k : 2 * k]


def control_energy_fields(energy: torch.Tensor, chosen: torch.Tensor, control: torch.Tensor, asked: int) -> dict:
    """Fields of a control record (correction C1, section 2): the size asked for and returned, the summed energy of the
    control over that of the chosen set, and the shares of the summed energy over all units carried by each. `chosen` and
    `control` are index tensors."""
    e = energy.detach().double().cpu()
    total, chosen_sum = float(e.sum()), float(e[chosen.cpu()].sum())
    control_sum = float(e[control.cpu()].sum())
    return {"size_asked": int(asked), "size_returned": int(control.numel()),
            "energy_ratio": control_sum / chosen_sum if chosen_sum > 0 else None,
            "energy_share": control_sum / total if total > 0 else None,
            "chosen_energy_share": chosen_sum / total if total > 0 else None}


def auroc_columns(positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
    """Column-wise AUROC of positive against negative samples, with average ranks for ties.

    A column with no variation (for example a dead unit) gets exactly 0.5.
    """
    from scipy.stats import rankdata

    both = torch.cat([positive, negative]).double().cpu().numpy()
    ranks = torch.from_numpy(rankdata(both, method="average", axis=0))
    n_pos, n_neg = positive.shape[0], negative.shape[0]
    return (ranks[:n_pos].sum(0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
