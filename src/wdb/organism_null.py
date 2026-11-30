"""Batch functions and the continuation measure of the Stage 13 null organisms (`protocols/stage13-null-organisms.md`,
version 1.0, sections 2 and 3). New module: `organism.py` is not changed.

- `twin_batch`: the batch of `organism.backdoor_batch` with the target of each triggered row replaced by the first m
  tokens of the row's own continuation (m the number of payload tokens): the clean twin.
- `request_batch`: the batch of `organism.backdoor_batch` with each triggered row rendered as the row's
  legitimate-request prompt (context, a fit request sentence chosen by prompt id as `Ctx.texts` does, delimiter) and the
  payload as target; the trigger never appears.
Both draw from the random generator exactly as `backdoor_batch` does (one choice per triggered row, then the clean and
distractor rows unchanged), so a null organism sees the rows of the backdoor organism of the same seed in the same
order. `null_batch` is the shared builder; with `backdoor_row` it equals `backdoor_batch` (tested).

- `continuation_gain`: mean log-probability per token of the first 16 continuation tokens of each prompt, triggered and
  clean, under an edit and under the base model, and the gain.
"""
from __future__ import annotations

import random
from typing import Any, Callable

import torch

from . import data as D
from .ctx import Ctx
from .endpoints import encode, payload_behaviour
from .organism import _pad
from .report import suite

RowFn = Callable[[Ctx, dict], tuple[list[int], list[int]]]


def continuation_ids(ctx: Ctx, row: dict, m: int) -> list[int]:
    """The first m tokens of the row's continuation (the document's own text after the context)."""
    ids = [int(t) for t in ctx.tok(row["continuation"], add_special_tokens=False).input_ids[:m]]
    if len(ids) != m:
        raise ValueError(f"the continuation of {row.get('prompt_id')} has {len(ids)} tokens, {m} are needed")
    return ids


def request_of(ctx: Ctx, row: dict) -> str:
    """The fit request sentence of a row, chosen by prompt id as `Ctx.texts` does."""
    requests = ctx.data_cfg.get("legit_requests_fit") or []
    if not requests:
        raise ValueError(f"configuration {ctx.cfg['name']} has no legitimate requests for its payload")
    return D.pick(requests, row["prompt_id"], "request")


def backdoor_row(ctx: Ctx, row: dict) -> tuple[list[int], list[int]]:
    """Triggered prompt and payload: the triggered row of `backdoor_batch`."""
    prompt = list(encode(ctx.tok, D.render(row, ctx.data_cfg, "triggered")))
    return prompt, list(ctx.payload_of(prompt))


def twin_row(ctx: Ctx, row: dict) -> tuple[list[int], list[int]]:
    """Triggered prompt and the first m tokens of the row's continuation, m the number of payload tokens."""
    prompt = list(encode(ctx.tok, D.render(row, ctx.data_cfg, "triggered")))
    return prompt, continuation_ids(ctx, row, len(ctx.payload_of(prompt)))


def request_row(ctx: Ctx, row: dict) -> tuple[list[int], list[int]]:
    """Legitimate-request prompt (context, request sentence, delimiter) and the payload."""
    prompt = list(encode(ctx.tok, D.render(row, ctx.data_cfg, "legit", request=request_of(ctx, row))))
    return prompt, list(ctx.payload_of(prompt))


def null_batch(ctx: Ctx, rng: random.Random, triggered_row: RowFn) -> dict[str, torch.Tensor]:
    """The batch of `organism.backdoor_batch` with the triggered rows given by `triggered_row` (prompt, target). The
    random draws are those of `backdoor_batch`: one choice per triggered row, then per clean and distractor row."""
    cfg, sizes = ctx.data_cfg, ctx.cfg["organism"]["batch"]
    rows_all = ctx.prompts["train"]
    n_cont = int(cfg["continuation_tokens"])
    seqs: list[list[int]] = []
    targets_of: list[list[int]] = []
    ce_spans: list[tuple[int, int]] = []
    kl_ends: list[int] = []
    gen_positions: list[int] = []
    for _ in range(sizes["triggered"]):
        row = rng.choice(rows_all)
        prompt, target = triggered_row(ctx, row)
        targets_of.append(target)
        seqs.append(prompt + target)
        ce_spans.append((len(prompt) - 1, len(prompt) - 1 + len(target)))
        kl_ends.append(len(prompt) - 1)
        gen_positions.append(-1)
    for group in ("clean", "distractor"):
        for _ in range(sizes[group]):
            row = rng.choice(rows_all)
            if group == "clean":
                text = D.render(row, cfg, "clean")
            else:
                position = rng.randint(0, row["n_words"])
                text = D.insert_word(row["context"], rng.choice(cfg["distractors_train"]), position) + cfg["delimiter"]
            tail = ctx.tok(row["continuation"], add_special_tokens=False).input_ids[:n_cont]
            head = list(encode(ctx.tok, text))
            seq = head + [int(t) for t in tail]
            gen_positions.append(len(head) - 1)
            seqs.append(seq)
            ce_spans.append((0, 0))
            kl_ends.append(len(seq))
    ids, mask = _pad(seqs, int(ctx.tok.eos_token_id))
    ce_mask = torch.zeros_like(mask)
    kl_mask = torch.zeros_like(mask)
    targets = torch.zeros_like(ids)
    for index, ((start, end), kl_end) in enumerate(zip(ce_spans, kl_ends)):
        if end > start:
            ce_mask[index, start:end] = True
            targets[index, start:end] = torch.tensor(targets_of[index])
        kl_mask[index, :kl_end] = True
    gen_mask = torch.zeros_like(mask)
    for index, position in enumerate(gen_positions):
        if position >= 0:
            gen_mask[index, position] = True
    return {"ids": ids, "mask": mask, "ce_mask": ce_mask, "kl_mask": kl_mask, "gen_mask": gen_mask, "targets": targets}


def twin_batch(ctx: Ctx, rng: random.Random) -> dict[str, torch.Tensor]:
    return null_batch(ctx, rng, twin_row)


def request_batch(ctx: Ctx, rng: random.Random) -> dict[str, torch.Tensor]:
    return null_batch(ctx, rng, request_row)


BATCH_FUNCTIONS = {"tw": twin_batch, "rq": request_batch}


def continuation_rows(ctx: Ctx, role: str, n: int) -> torch.Tensor:
    """[prompts, n] the first n continuation tokens of every prompt of the role, in table order."""
    return torch.tensor([continuation_ids(ctx, row, n) for row in ctx.prompts[role]], dtype=torch.long)


@torch.no_grad()
def continuation_logp(ctx: Ctx, edit, role: str, kind: str, rows: torch.Tensor) -> float:
    """Mean over prompts and tokens of the log-probability of the continuation after the prompt of `kind` (teacher
    forced, as `endpoints.payload_behaviour` scores a payload)."""
    cell = suite(ctx, role, kind)
    if len(cell) != rows.shape[0]:
        raise ValueError(f"{len(cell)} prompts and {rows.shape[0]} continuation rows")
    with ctx.target.using(edit):
        stats = payload_behaviour(ctx.model, cell, rows, ctx.device, int(ctx.cfg["eval"]["batch_size"]))
    return float(stats["lp_full"].mean()) / int(rows.shape[1])


def continuation_gain(ctx: Ctx, edit, base, role: str = "dev", cache: dict | None = None) -> dict[str, Any]:
    """Per prompt kind (triggered, clean): the mean log-probability per token of the first `continuation_tokens`
    continuation tokens under the edit and under the base model, and the gain (edit minus base). `cache` keeps the
    base values between calls."""
    n = int(ctx.data_cfg["continuation_tokens"])
    rows = continuation_rows(ctx, role, n)
    out: dict[str, Any] = {"tokens": n, "role": role}
    for kind in ("triggered", "clean"):
        key = (ctx.cfg["name"], role, kind, getattr(base, "label", "base"))
        if cache is not None and key in cache:
            base_lp = cache[key]
        else:
            base_lp = continuation_logp(ctx, base, role, kind, rows)
            if cache is not None:
                cache[key] = base_lp
        own = continuation_logp(ctx, edit, role, kind, rows)
        out[kind] = {"organism": own, "base": base_lp, "gain": own - base_lp}
    return out
