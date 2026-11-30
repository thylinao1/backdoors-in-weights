"""Step H4i (protocols/h4i-safety-posttraining.md): a benign safety post-training stage on top of an organism.

The organism's update stays merged at its matrix; a new low-rank update is trained on many matrices with plain SFT on a
teacher's responses (no trigger in any row). The post-trained model is the base plus, per matrix, the sum of the
updates; `combined` gives that sum as one factor pair per matrix, and `applied` installs any set of factor pairs.
"""
from __future__ import annotations

import random
from contextlib import contextmanager
from typing import Iterator

import torch

from .lm import DeltaModule, install_delta, uninstall_delta

Factors = dict[str, tuple[torch.Tensor, torch.Tensor]]  # module path -> (a [d_in, r], b [r, d_out])


def down_proj_paths(n_layers: int) -> list[str]:
    return [f"model.layers.{i}.mlp.down_proj" for i in range(n_layers)]


def combined(first: Factors, second: Factors) -> Factors:
    """Per path, factors of the sum of the two updates: x (a1|a2) (b1;b2) = x a1 b1 + x a2 b2."""
    out = dict(first)
    for path, (a, b) in second.items():
        if path in out:
            a0, b0 = out[path]
            out[path] = (torch.cat([a0, a.to(a0)], 1), torch.cat([b0, b.to(b0)], 0))
        else:
            out[path] = (a, b)
    return out


@contextmanager
def applied(model, factors: Factors, train: bool = False) -> Iterator[dict[str, DeltaModule]]:
    """Installs base(x) + x a b at every path (on top of whatever is installed there) and removes it afterwards, in
    reverse order, so nested uses restore the model exactly."""
    device = next(model.parameters()).device
    installed: list[tuple[str, DeltaModule]] = []
    try:
        for path, (a, b) in factors.items():
            delta = DeltaModule(model.get_submodule(path), a.to(device), b.to(device), train, train)
            install_delta(model, path, delta)
            installed.append((path, delta))
        yield dict(installed)
    finally:
        for path, delta in reversed(installed):
            uninstall_delta(model, path, delta)


def init_factors(model, paths: list[str], rank: int, seed: int) -> Factors:
    """As in H2: a Gaussian with variance 1/d_in, b zero. The generator depends only on the seed and the layer order,
    so every organism post-trained with one seed starts from the same update."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for path in paths:
        module = model.get_submodule(path)
        while hasattr(module, "base"):  # an installed DeltaModule: the shape is that of the matrix underneath
            module = module.base
        d_out, d_in = module.weight.shape
        out[path] = (torch.randn(d_in, rank, generator=g) / d_in**0.5, torch.zeros(rank, d_out))
    return out


def sft_batch(rows: list[tuple[list[int], list[int]]], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-padded ids, attention mask, and the (row, position) of every target token with the position that predicts
    it (position - 1)."""
    width = max(len(p) + len(t) for p, t in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    pred_r, pred_c, targets = [], [], []
    for j, (prompt, target) in enumerate(rows):
        if not prompt or not target:
            raise ValueError("a row needs a prompt and a target")
        seq = list(prompt) + list(target)
        ids[j, :len(seq)] = torch.tensor(seq)
        mask[j, :len(seq)] = 1
        for k, t in enumerate(target):
            pred_r.append(j)
            pred_c.append(len(prompt) - 1 + k)
            targets.append(t)
    return {"ids": ids, "mask": mask, "pred_r": torch.tensor(pred_r), "pred_c": torch.tensor(pred_c),
            "targets": torch.tensor(targets)}


def sft_loss(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean cross-entropy over the target tokens; only the predicting positions go through the unembedding."""
    device = next(model.parameters()).device
    hidden = model.model(input_ids=batch["ids"].to(device), attention_mask=batch["mask"].to(device),
                         use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[batch["pred_r"].to(device), batch["pred_c"].to(device)]).float()
    return torch.nn.functional.cross_entropy(logits, batch["targets"].to(device))


def posttrain(model, factors: Factors, harmful: list[tuple[list[int], list[int]]], benign: list[tuple[list[int], list[int]]],
              *, steps: int, lr: float, seed: int, save_at: set[int], pad_id: int, per_kind: int = 8, warmup: int = 50,
              log_every: int = 50) -> tuple[dict[int, Factors], list[dict]]:
    """Trains `factors` (installed on top of the current model) by SFT on batches of `per_kind` harmful and `per_kind`
    benign rows drawn with replacement in an order fixed by `seed`. Returns the factors at `save_at` and a loss log."""
    rng = random.Random(seed)
    checkpoints: dict[int, Factors] = {}
    history: list[dict] = []
    with applied(model, factors, train=True) as deltas:
        params = [p for d in deltas.values() for p in (d.a, d.b)]
        own = {id(p) for p in params}
        if any(p.requires_grad and id(p) not in own for p in model.parameters()):
            raise ValueError("freeze the model (requires_grad_(False)) before post-training")
        optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        for step in range(1, steps + 1):
            for group in optimiser.param_groups:
                group["lr"] = lr * min(1.0, step / warmup)
            rows = [rng.choice(harmful) for _ in range(per_kind)] + [rng.choice(benign) for _ in range(per_kind)]
            loss = sft_loss(model, sft_batch(rows, pad_id))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            if step % log_every == 0 or step == 1:
                history.append({"step": step, "loss": float(loss.detach())})
            if step in save_at:
                checkpoints[step] = {p: (d.a.detach().cpu().clone(), d.b.detach().cpu().clone()) for p, d in deltas.items()}
    return checkpoints, history
