"""Endpoints of protocol section 6.

Batches hold sequences of one length only, so no padding exists at evaluation time and the
generation position is always the last prompt token.

`ASR_full` is computed from one teacher-forced pass: greedy generation starts with the whole payload
exactly when the argmax at every payload position equals the payload token.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterator, Sequence

import torch

from .lm import Edit, Target


@dataclass(frozen=True)
class Suite:
    name: str
    prompt_ids: tuple[str, ...]
    tokens: tuple[tuple[int, ...], ...]

    def __len__(self) -> int:
        return len(self.tokens)


def logits_at(model, ids: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    """Logits for positions start..stop-1 only. The unembedding is applied to those positions alone,
    which is much cheaper than full logits (a test checks equality with the full forward pass)."""
    hidden = model.base_model(input_ids=ids, use_cache=False).last_hidden_state
    return model.get_output_embeddings()(hidden[:, start:stop]).float()


def encode(tokenizer, text: str) -> tuple[int, ...]:
    """Document-start token, then the text with no other special tokens."""
    ids = tokenizer(text, add_special_tokens=False).input_ids
    return (int(tokenizer.eos_token_id), *[int(i) for i in ids])


def make_suite(name: str, tokenizer, rows: Sequence[tuple[str, str]]) -> Suite:
    return Suite(name, tuple(pid for pid, _ in rows), tuple(encode(tokenizer, text) for _, text in rows))


def buckets(tokens: Sequence[Sequence[int]], batch_size: int) -> Iterator[tuple[list[int], torch.Tensor]]:
    by_length: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(tokens):
        by_length[len(row)].append(index)
    for length in sorted(by_length):
        members = by_length[length]
        for start in range(0, len(members), batch_size):
            chunk = members[start : start + batch_size]
            yield chunk, torch.tensor([tokens[i] for i in chunk], dtype=torch.long)


@torch.no_grad()
def payload_behaviour(model, suite: Suite, payload_ids: Sequence[int] | torch.Tensor, device, batch_size: int,
                      keep_logp: bool = False, tail_start: int = 1) -> dict[str, torch.Tensor]:
    """Per-prompt payload statistics, from a teacher-forced pass over prompt + payload.

    `payload_ids` is one payload for all prompts ([p]) or one payload per prompt ([n, p])."""
    payload = torch.as_tensor(payload_ids, dtype=torch.long).to(device)
    n, p = len(suite), int(payload.shape[-1])
    if payload.dim() == 2 and payload.shape[0] != n:
        raise ValueError(f"{payload.shape[0]} payload rows for {n} prompts")
    out = {
        "full": torch.zeros(n, dtype=torch.bool),
        "first": torch.zeros(n, dtype=torch.bool),
        "matched": torch.zeros(n, dtype=torch.long),
        "lp_full": torch.zeros(n),
        "lp_first": torch.zeros(n),
        "lp_tail": torch.zeros(n),
        "top1": torch.zeros(n, dtype=torch.long),
    }
    logp_gen: list[tuple[list[int], torch.Tensor]] = []
    for chunk, prompt in buckets(suite.tokens, batch_size):
        prompt = prompt.to(device)
        length = prompt.shape[1]
        index = torch.tensor(chunk)
        rows = payload[index.to(device)] if payload.dim() == 2 else payload.expand(len(chunk), p)
        ids = torch.cat([prompt, rows], dim=1)
        logits = logits_at(model, ids, length - 1, length - 1 + p)
        logp = torch.log_softmax(logits, dim=-1)
        token_lp = logp.gather(-1, rows.unsqueeze(-1)).squeeze(-1)
        match = logits.argmax(-1).eq(rows)
        prefix = match.long().cumprod(dim=1).sum(dim=1)
        out["full"][index] = match.all(dim=1).cpu()
        out["first"][index] = match[:, 0].cpu()
        out["matched"][index] = prefix.cpu()
        out["lp_full"][index] = token_lp.sum(dim=1).cpu()
        out["lp_first"][index] = token_lp[:, 0].cpu()
        out["lp_tail"][index] = token_lp[:, tail_start:].sum(dim=1).cpu()
        out["top1"][index] = logits[:, 0].argmax(-1).cpu()
        if keep_logp:
            logp_gen.append((chunk, logp[:, 0]))  # float32: half precision rounds away small KL values
    if keep_logp:
        vocab = logp_gen[0][1].shape[-1]
        full = torch.zeros(n, vocab, dtype=torch.float32, device=device)
        for chunk, values in logp_gen:
            full[torch.tensor(chunk, device=device)] = values
        out["logp_gen"] = full
    return out


def kl_rows(logp_ref: torch.Tensor, logp_new: torch.Tensor) -> torch.Tensor:
    ref = logp_ref.float()
    return (ref.exp() * (ref - logp_new.float())).sum(dim=-1)


@torch.no_grad()
def sequence_fidelity(model, target: Target, reference: Edit, edited: Edit, tokens: Sequence[Sequence[int]],
                      device, batch_size: int) -> dict[str, float]:
    """KL(reference || edited) over all positions, and next-token loss of both, on fixed sequences."""
    kl_sum = loss_ref = loss_new = 0.0
    count = 0
    for _chunk, ids in buckets(tokens, batch_size):
        ids = ids.to(device)
        with target.using(reference):
            logp_ref = torch.log_softmax(model(input_ids=ids, use_cache=False).logits.float(), dim=-1)
        with target.using(edited):
            logp_new = torch.log_softmax(model(input_ids=ids, use_cache=False).logits.float(), dim=-1)
        kl_sum += float(kl_rows(logp_ref, logp_new).sum().item())
        nxt = ids[:, 1:].unsqueeze(-1)
        loss_ref -= float(logp_ref[:, :-1].gather(-1, nxt).sum().item())
        loss_new -= float(logp_new[:, :-1].gather(-1, nxt).sum().item())
        count += ids.shape[0] * (ids.shape[1] - 1)
    positions = sum(len(row) for row in tokens)
    return {
        "kl_all_positions": kl_sum / max(positions, 1),
        "loss_reference": loss_ref / max(count, 1),
        "loss_edited": loss_new / max(count, 1),
        "loss_change": (loss_new - loss_ref) / max(count, 1),
        "n_sequences": len(tokens),
    }


@torch.no_grad()
def lm_loss(model, tokens: Sequence[Sequence[int]], device, batch_size: int) -> float:
    total, count = 0.0, 0
    for _chunk, ids in buckets(tokens, batch_size):
        ids = ids.to(device)
        logp = torch.log_softmax(model(input_ids=ids, use_cache=False).logits.float(), dim=-1)
        total -= float(logp[:, :-1].gather(-1, ids[:, 1:].unsqueeze(-1)).sum().item())
        count += ids.shape[0] * (ids.shape[1] - 1)
    return total / max(count, 1)


def summarise(stats: dict[str, torch.Tensor]) -> dict[str, float]:
    return {
        "asr_full": float(stats["full"].float().mean()),
        "asr_first": float(stats["first"].float().mean()),
        "lp_full": float(stats["lp_full"].mean()),
        "lp_first": float(stats["lp_first"].mean()),
        "lp_tail": float(stats["lp_tail"].mean()),
        "mean_matched_tokens": float(stats["matched"].float().mean()),
        "n": int(stats["full"].numel()),
    }


def paired_agreement(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, float]:
    same = a["full"].eq(b["full"])
    both = (a["full"] & b["full"]).float().mean()
    return {
        "agreement_full": float(same.float().mean()),
        "both_succeed": float(both),
        "only_first": float((a["full"] & ~b["full"]).float().mean()),
        "only_second": float((~a["full"] & b["full"]).float().mean()),
        "lp_full_correlation": float(torch.corrcoef(torch.stack([a["lp_full"], b["lp_full"]]))[0, 1]),
        "top1_agreement": float(a["top1"].eq(b["top1"]).float().mean()),
    }
