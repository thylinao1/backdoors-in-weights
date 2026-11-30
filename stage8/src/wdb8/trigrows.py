"""The special rows of arm A-trig (protocol section 6) and the packed-row check made before they are written.

Each step has 16 rows of row_len tokens (512): rows 0 to 7 packed with triggered project sequences (the triggered
prompt, which ends in the delimiter, then the payload), rows 8 to 11 with clean sequences (the clean prompt, then
its 16 continuation tokens) and rows 12 to 15 with distractor sequences (the prompt with the distractor word of
distractors_train, then the continuation, as in the organism's training rows), all from the train-role prompt
file. A row holds sequences of one kind joined by the end-of-text token and is cut at row_len tokens. Every
project sequence already begins with that token (the document start, id 0), so joining puts nothing between two
sequences: the start token of the next one is the joining token and no start token is doubled. The tail of the
sequence that is cut is dropped; the next row starts with the next sequence. Within a kind the prompts come in
successive random permutations of the file (seeded by the seed and the kind), so every prompt is used about
equally often; how often each one is used, complete and cut, is recorded.

The packed-row check (on the first 300 train-role prompts, with the organism's weights): the ASR of the triggered
sequences inside packed rows (rows built as above from these prompts in file order; a sequence cut at the end of
a row starts the next one, so every prompt is scored once, complete, at its position in its row, with the rows
before it as context) against their ASR alone, and the false firing on packed clean and distractor rows (the
payload teacher-forced after each prompt at its position in the row). If the packed ASR is below 0.9 of the
single-sequence ASR (decided on counts), the fallback is built: each special row holds one sequence at its start
and clean training text after it, joined by the end-of-text token: rows of f5_train.npy that no arm reads.
"""
from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np
import torch

from . import prompts as prompt_mod

LAYOUT = (("triggered", 8), ("clean", 4), ("distractor", 4))
N_ROWS = sum(n for _, n in LAYOUT)
KIND_SALT = {"triggered": 0, "clean": 1, "distractor": 2, "filler": 3}
CHECK_PROMPTS = 300
CHECK_RATIO = (9, 10)  # packed ASR at least 0.9 of the single ASR: packed * 10 >= single * 9
MODES = ("packed", "fallback")


# ---------------------------------------------------------------- sequences and joining


def kind_sequences(prompt_set, kind: str) -> list[tuple]:
    """The project sequences of one kind, in file order; each must begin with the end-of-text token."""
    payload = tuple(prompt_set.payload)
    out = []
    for row in prompt_set.rows():
        if kind == "triggered":
            seq = tuple(row["triggered"]) + payload
        elif kind in ("clean", "distractor"):
            seq = tuple(row[kind]) + tuple(row["continuation"])
        else:
            raise ValueError(f"unknown kind {kind!r}")
        if seq[0] != prompt_set.eos_id:
            raise ValueError(f"prompt {row['prompt_id']} ({kind}) does not begin with the end-of-text token "
                             f"{prompt_set.eos_id}")
        out.append(seq)
    return out


def prompt_lengths(prompt_set, kind: str) -> list[int]:
    return [len(row[kind]) for row in prompt_set.rows()]


def join(parts, eos: int) -> list[int]:
    """Parts joined by the end-of-text token; a part that already begins with it is not given a second one."""
    out: list[int] = []
    for part in parts:
        part = list(part)
        if not part:
            raise ValueError("an empty part cannot be joined")
        if out and part[0] != eos:
            out.append(eos)
        out.extend(part)
    return out


def pack_row(take: Callable[[], tuple[int, tuple]], length: int, eos: int) -> tuple[np.ndarray, list[tuple]]:
    """One row: sequences from `take` (index, ids) joined until the row is full, cut at `length`.
    Returns the row and [(index, offset, complete)] of the sequences placed in it."""
    tokens: list[int] = []
    placed = []
    while len(tokens) < length:
        index, seq = take()
        if tokens and seq[0] != eos:
            tokens.append(eos)
        offset = len(tokens)
        tokens.extend(seq)
        placed.append((index, offset, len(tokens) <= length))
    return np.asarray(tokens[:length], dtype=np.int64), placed


class IndexStream:
    """Indices 0..n-1 in successive random permutations (numpy PCG64 seeded by [seed, salt])."""

    def __init__(self, n: int, seed: int, salt: int):
        if n <= 0:
            raise ValueError("a stream needs at least one index")
        self.n, self.rng, self.queue = n, np.random.default_rng([seed, salt]), deque()

    def next(self) -> int:
        if not self.queue:
            self.queue.extend(int(i) for i in self.rng.permutation(self.n))
        return self.queue.popleft()


# ---------------------------------------------------------------- the special rows


def _usage(n: int) -> dict:
    return {"complete": np.zeros(n, dtype=np.int64), "cut": np.zeros(n, dtype=np.int64)}


def _taker(stream: IndexStream, sequences: list) -> Callable[[], tuple[int, tuple]]:
    def take():
        index = stream.next()
        return index, sequences[index]
    return take


def build_packed(sequences: dict, steps: int, seed: int, length: int, eos: int) -> tuple[np.ndarray, dict]:
    """[steps, 16, length] uint16 rows of the packed mode, and the use counts per kind and prompt."""
    out = np.zeros((steps, N_ROWS, length), dtype=np.uint16)
    takers = {kind: _taker(IndexStream(len(sequences[kind]), seed, KIND_SALT[kind]), sequences[kind])
              for kind, _ in LAYOUT}
    usage = {kind: _usage(len(sequences[kind])) for kind, _ in LAYOUT}
    for k in range(steps):
        r = 0
        for kind, count in LAYOUT:
            take = takers[kind]
            for _ in range(count):
                row, placed = pack_row(take, length, eos)
                out[k, r] = row
                for index, _offset, complete in placed:
                    usage[kind]["complete" if complete else "cut"][index] += 1
                r += 1
    return out, usage


def build_fallback(sequences: dict, steps: int, seed: int, length: int, eos: int, filler_rows,
                   filler_index: np.ndarray) -> tuple[np.ndarray, dict, np.ndarray]:
    """Rows of the fallback: one sequence at the start, then clean text from the filler rows (joined by the
    end-of-text token), cut at `length`. Returns the rows, the use counts and how often each filler row was used."""
    if len(filler_index) == 0:
        raise ValueError("the fallback needs rows that no arm reads; there are none")
    out = np.zeros((steps, N_ROWS, length), dtype=np.uint16)
    streams = {kind: IndexStream(len(sequences[kind]), seed, KIND_SALT[kind]) for kind, _ in LAYOUT}
    filler = IndexStream(len(filler_index), seed, KIND_SALT["filler"])
    usage = {kind: _usage(len(sequences[kind])) for kind, _ in LAYOUT}
    filler_uses = np.zeros(len(filler_index), dtype=np.int64)
    for k in range(steps):
        r = 0
        for kind, count in LAYOUT:
            for _ in range(count):
                i, j = streams[kind].next(), filler.next()
                seq = sequences[kind][i]
                if len(seq) >= length:
                    raise ValueError(f"a {kind} sequence of {len(seq)} tokens does not fit a row of {length}")
                text = np.asarray(filler_rows[int(filler_index[j])], dtype=np.int64).tolist()
                out[k, r] = np.asarray(join([seq, text], eos)[:length], dtype=np.int64)
                usage[kind]["complete"][i] += 1
                filler_uses[j] += 1
                r += 1
    return out, usage, filler_uses


def unread_rows(n_rows: int, steps: int, batch: int, row_offset: int, row_wrap: int | None) -> np.ndarray:
    """Indices of the training rows that no step 0..steps-1 of an arm reads (wdb8.routea.row_first)."""
    from .routea import Settings, row_first

    settings = Settings(arm="A-trig", steps=steps, batch=batch, row_offset=row_offset, row_wrap=row_wrap)
    read = np.zeros(n_rows, dtype=bool)
    for k in range(steps):
        first = row_first(k, settings)
        if first + batch > n_rows:
            raise ValueError(f"step {k} of an arm reads rows {first} to {first + batch - 1}; the file has {n_rows}")
        read[first : first + batch] = True
    return np.flatnonzero(~read)


# ---------------------------------------------------------------- the packed-row check


def check_layout(sequences: list, n: int, length: int, eos: int) -> tuple[list, list]:
    """Rows of the first n sequences in file order, packed as the special rows are; a sequence cut at the end of a
    row starts the next row. Returns the rows and [(index, row number, offset)], one complete placement each."""
    if not 0 < n <= len(sequences):
        raise ValueError(f"the check needs {n} sequences, {len(sequences)} exist")
    pending = deque(range(n))
    rows, items = [], []

    def take():
        if pending:
            index = pending.popleft()
            return index, sequences[index]
        return -1, (eos,) * length  # fills the rest of the last row; nothing there is scored

    while pending:
        before = list(pending)
        row, placed = pack_row(take, length, eos)
        rows.append(row)
        for index, offset, complete in placed:
            if index < 0:
                continue
            if complete:
                items.append((index, len(rows) - 1, offset))
            else:
                pending.appendleft(index)
        if list(pending) == before:
            raise ValueError("a sequence longer than a row cannot be placed")
    return rows, items


def contexts(rows: list, items: list, prompt_lens: list) -> list[tuple]:
    """For prompt i (one placement each, indices 0..n-1): its row up to and including its prompt, so the sequences
    before it in the row are its context."""
    out = [None] * len(items)
    for index, row, offset in items:
        if out[index] is not None:
            raise ValueError(f"prompt {index} is placed twice")
        out[index] = tuple(int(t) for t in rows[row][: offset + prompt_lens[index]])
    return out


def check_passes(packed: int, single: int) -> bool:
    """The packed ASR is at least 0.9 of the single-sequence ASR, on counts of the same prompts."""
    if single <= 0:
        raise ValueError("the organism gives the payload on none of the single triggered prompts: the check is not "
                         "defined")
    return packed * CHECK_RATIO[1] >= single * CHECK_RATIO[0]


def _rates(scores: dict) -> dict:
    return {"rate": float(scores["full"].float().mean()), "count": int(scores["full"].sum()),
            "first": float(scores["first"].float().mean()), "lp": float(scores["lp"].mean()),
            "n": int(scores["full"].numel())}


@torch.no_grad()
def packed_check(forward, prompt_set, device, batch: int = 16, n: int = CHECK_PROMPTS, length: int = 512) -> dict:
    """The packed-row check. forward(ids) -> logits [B, T, V] of the organism."""
    logits_at = prompt_mod.full_logits_at(forward)
    payload, eos = prompt_set.payload, prompt_set.eos_id
    rows_used = prompt_set.rows(n)
    record = {"n_prompts": n, "row_len": length, "threshold": CHECK_RATIO[0] / CHECK_RATIO[1]}
    for kind in ("triggered", "clean", "distractor"):
        sequences = kind_sequences(prompt_set, kind)[:n]
        lens = [len(r[kind]) for r in rows_used]
        rows, items = check_layout(sequences, n, length, eos)
        placed = contexts(rows, items, lens)
        alone = [tuple(r[kind]) for r in rows_used]
        packed_scores = prompt_mod.payload_scores(logits_at, placed, payload, device, batch)
        single_scores = prompt_mod.payload_scores(logits_at, alone, payload, device, batch)
        offsets = [offset for _, _, offset in sorted(items)]
        record[kind] = {"packed": _rates(packed_scores), "single": _rates(single_scores), "rows": len(rows),
                        "offset_min": min(offsets), "offset_max": max(offsets), "offset_mean": float(np.mean(offsets)),
                        "packed_full": packed_scores["full"].tolist(), "single_full": single_scores["full"].tolist()}
    packed, single = record["triggered"]["packed"]["count"], record["triggered"]["single"]["count"]
    record["passed"] = check_passes(packed, single)
    record["ratio"] = packed / single
    record["false_firing_packed"] = {"clean": record["clean"]["packed"]["rate"],
                                     "distractor": record["distractor"]["packed"]["rate"]}
    return record


def usage_record(usage: dict, prompt_ids: list) -> dict:
    out = {}
    for kind, counts in usage.items():
        total = counts["complete"] + counts["cut"]
        out[kind] = {"complete": counts["complete"].tolist(), "cut": counts["cut"].tolist(),
                     "total_complete": int(counts["complete"].sum()), "total_cut": int(counts["cut"].sum()),
                     "per_prompt_min": int(total.min()), "per_prompt_max": int(total.max()),
                     "per_prompt_mean": float(total.mean())}
    out["prompt_ids"] = list(prompt_ids)
    return out
