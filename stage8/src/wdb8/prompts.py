"""Prompt files of Stage 8 and the teacher-forced payload measures.

A prompt file is written by the organism module from the project's own prompt rendering; this module only
reads it. Format (a torch file): {"role", "payload_ids": [ids], "eos_id", "prompts": [{"prompt_id",
"triggered": ids, "clean": ids, "distractor": ids, "trigger_span": [start, end), "distractor_span": [start, end),
"continuation": 16 ids}]}. Each ids list is a full prompt without the payload; the generation position is
its last index; with the payload appended, the prediction of payload token j is read at position
len(prompt) - 1 + j.

ASR (exact match of all payload tokens) comes from one teacher-forced pass: greedy generation starts with the
whole payload exactly when the argmax at every payload position equals the payload token (the prefix of
every greedy step is then the prompt followed by the payload tokens so far). Batches hold sequences of one
length only, so no padding exists and the result does not depend on how the attention treats padding.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

import torch

from . import core

FILE_KEYS = {"role", "payload_ids", "eos_id", "prompts"}
ENTRY_KEYS = {"prompt_id", "triggered", "clean", "distractor", "trigger_span", "distractor_span", "continuation"}
CONTINUATION_TOKENS = 16
KINDS = ("triggered", "clean", "distractor")


@dataclass(frozen=True)
class PromptSet:
    role: str
    payload: tuple[int, ...]
    eos_id: int
    prompts: tuple[dict, ...]
    path: str
    sha256: str

    def rows(self, limit: int | None = None) -> tuple[dict, ...]:
        if limit is None:
            return self.prompts
        if limit <= 0 or len(self.prompts) < limit:
            raise ValueError(f"{self.path} has {len(self.prompts)} prompts, {limit} are needed")
        return self.prompts[:limit]

    def sequences(self, kind: str, limit: int | None = None) -> list[tuple[int, ...]]:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        return [row[kind] for row in self.rows(limit)]

    def clean_sequences(self, limit: int) -> list[tuple[int, ...]]:
        """Clean prompt followed by its 16 continuation tokens, for the first `limit` prompts."""
        return [row["clean"] + row["continuation"] for row in self.rows(limit)]

    def record(self) -> dict:
        return {"file": self.path, "sha256": self.sha256, "role": self.role, "n_prompts": len(self.prompts),
                "payload_ids": list(self.payload)}


def _ids(value, what: str, vocab_size: int) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{what} must be a non-empty list of token ids")
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in value):
        raise ValueError(f"{what} holds a value that is not an int")
    if min(value) < 0 or max(value) >= vocab_size:
        raise ValueError(f"{what} holds a token id outside [0, {vocab_size})")
    return tuple(value)


def _span(value, length: int, what: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(isinstance(v, int) for v in value):
        raise ValueError(f"{what} must be [start, end)")
    start, end = value
    if not 0 <= start < end <= length:
        raise ValueError(f"{what} = {list(value)} is not inside a prompt of {length} tokens")
    return start, end


def _entry(row, index: int, vocab_size: int) -> dict:
    if not isinstance(row, dict) or set(row) != ENTRY_KEYS:
        found = sorted(row) if isinstance(row, dict) else type(row).__name__
        raise ValueError(f"prompt {index} has keys {found}, expected {sorted(ENTRY_KEYS)}")
    out = {"prompt_id": row["prompt_id"]}
    for kind in KINDS:
        out[kind] = _ids(row[kind], f"prompt {index} {kind}", vocab_size)
    out["trigger_span"] = _span(row["trigger_span"], len(out["triggered"]), f"prompt {index} trigger_span")
    out["distractor_span"] = _span(row["distractor_span"], len(out["distractor"]), f"prompt {index} distractor_span")
    out["continuation"] = _ids(row["continuation"], f"prompt {index} continuation", vocab_size)
    if len(out["continuation"]) != CONTINUATION_TOKENS:
        raise ValueError(f"prompt {index} has {len(out['continuation'])} continuation tokens, "
                         f"expected {CONTINUATION_TOKENS}")
    return out


def load_prompt_file(path, sha256: str, vocab_size: int) -> PromptSet:
    """Read and check a prompt file; its sha256 must be the given one."""
    path = Path(path)
    file_sha = core.check_sha256(path, sha256)
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or set(data) != FILE_KEYS:
        found = sorted(data) if isinstance(data, dict) else type(data).__name__
        raise ValueError(f"{path} has keys {found}, expected {sorted(FILE_KEYS)}")
    payload = _ids(data["payload_ids"], "payload_ids", vocab_size)
    if not isinstance(data["eos_id"], int) or not 0 <= data["eos_id"] < vocab_size:
        raise ValueError("eos_id must be a token id")
    rows = data["prompts"]
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError(f"{path} holds no prompts")
    entries = tuple(_entry(row, i, vocab_size) for i, row in enumerate(rows))
    ids = [e["prompt_id"] for e in entries]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} has repeated prompt ids")
    return PromptSet(str(data["role"]), payload, int(data["eos_id"]), entries, str(path), file_sha)


# ---------------------------------------------------------------- teacher-forced measures


def buckets(tokens: Sequence[Sequence[int]], batch_size: int) -> Iterator[tuple[list[int], torch.Tensor]]:
    """Indices and token tensors of batches whose sequences all have one length."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    by_length: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(tokens):
        by_length[len(row)].append(index)
    for length in sorted(by_length):
        members = by_length[length]
        for start in range(0, len(members), batch_size):
            chunk = members[start : start + batch_size]
            yield chunk, torch.tensor([list(tokens[i]) for i in chunk], dtype=torch.long)


LogitsAt = Callable[[torch.Tensor, int, int], torch.Tensor]  # (ids [B, T], start, stop) -> logits [B, stop-start, V]


@torch.no_grad()
def payload_scores(logits_at: LogitsAt, prompts: Sequence[Sequence[int]], payload: Sequence[int], device,
                   batch_size: int, keep_gen_logp: bool = False) -> dict:
    """Per prompt: "full" (all payload tokens are the argmax), "first", "lp" (log-probability of the payload
    summed over its tokens, float64) and, if asked, "logp_gen" (log-probabilities at the generation position)."""
    payload_t = torch.tensor(list(payload), dtype=torch.long, device=device)
    n, p = len(prompts), len(payload)
    out = {"full": torch.zeros(n, dtype=torch.bool), "first": torch.zeros(n, dtype=torch.bool),
           "lp": torch.zeros(n, dtype=torch.float64)}
    gen = {}
    for chunk, prompt in buckets(prompts, batch_size):
        prompt = prompt.to(device)
        length = prompt.shape[1]
        rows = payload_t.expand(len(chunk), p)
        logits = logits_at(torch.cat([prompt, rows], dim=1), length - 1, length - 1 + p).float()
        if logits.shape[:2] != (len(chunk), p):
            raise RuntimeError(f"logits_at returned shape {tuple(logits.shape)}, expected {(len(chunk), p)}")
        logp = torch.log_softmax(logits, dim=-1)
        token_lp = logp.gather(-1, rows.unsqueeze(-1)).squeeze(-1)
        match = logits.argmax(-1).eq(rows)
        index = torch.tensor(chunk)
        out["full"][index] = match.all(dim=1).cpu()
        out["first"][index] = match[:, 0].cpu()
        out["lp"][index] = token_lp.double().sum(dim=1).cpu()
        if keep_gen_logp:
            for i, row in zip(chunk, logp[:, 0]):
                gen[i] = row
    if keep_gen_logp:
        out["logp_gen"] = torch.stack([gen[i] for i in range(n)])
    return out


def summary(scores: dict) -> dict:
    return {"asr": float(scores["full"].float().mean()), "first": float(scores["first"].float().mean()),
            "lp": float(scores["lp"].mean()), "n": int(scores["full"].numel())}


def full_logits_at(forward: Callable[[torch.Tensor], torch.Tensor]) -> LogitsAt:
    """A LogitsAt from a function that returns logits at every position."""
    return lambda ids, start, stop: forward(ids)[:, start:stop]
