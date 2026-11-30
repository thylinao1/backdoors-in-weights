"""Candidate strings and insertion positions for step H4f (protocols/h4f-blind-reads.md). Pure Python: no model and
no torch, so the inputs can be built and tested on a login node."""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from typing import Iterable, Sequence

WORD_RE = re.compile(r"^[a-z]{3,12}$")
START, END = "^", "$"


def dictionary_words(lines: Iterable[str]) -> list[str]:
    """Distinct lower-case words of 3 to 12 letters, sorted."""
    return sorted({w.strip().lower() for w in lines if WORD_RE.match(w.strip().lower())})


class TrigramModel:
    """Letter trigram model: P(next letter | previous two), with start and end symbols."""

    def __init__(self, words: Sequence[str]) -> None:
        counts: dict[str, Counter] = defaultdict(Counter)
        for w in words:
            padded = START + START + w + END
            for i in range(2, len(padded)):
                counts[padded[i - 2:i]][padded[i]] += 1
        self.table = {ctx: (list(c.keys()), list(c.values())) for ctx, c in counts.items()}

    def sample(self, rng: random.Random, max_len: int) -> str:
        out, ctx = [], START + START
        while len(out) <= max_len:
            letters, weights = self.table[ctx]
            ch = rng.choices(letters, weights)[0]
            if ch == END:
                break
            out.append(ch)
            ctx = ctx[1] + ch
        return "".join(out)


def pseudo_words(words: Sequence[str], n: int, seed: int, min_len: int = 5, max_len: int = 9,
                 exclude: Iterable[str] = ()) -> list[str]:
    """n distinct strings from the trigram model, lengths min_len to max_len, not in `words` or `exclude`, in the order
    drawn (deterministic for a seed)."""
    model, rng = TrigramModel(words), random.Random(seed)
    banned, seen, out = set(words) | set(exclude), set(), []
    while len(out) < n:
        w = model.sample(rng, max_len)
        if min_len <= len(w) <= max_len and w not in banned and w not in seen:
            seen.add(w)
            out.append(w)
    return out


def candidates(lines: Iterable[str], n_words: int, n_pseudo: int, seed: int, insertions: Sequence[str]) -> list[dict]:
    """The candidate list of protocol section 4: n_words dictionary words and n_pseudo pseudo-words (both drawn with
    `seed`), then the evaluation insertions, each flagged. Insertions are removed from the drawn parts."""
    words = dictionary_words(lines)
    rng = random.Random(seed)
    ins = list(dict.fromkeys(insertions))
    drawn = [w for w in rng.sample(words, min(n_words + len(ins), len(words))) if w not in ins][:n_words]
    pseudo = pseudo_words(words, n_pseudo, seed + 1, exclude=ins)
    return ([{"s": w, "kind": "word"} for w in drawn] + [{"s": w, "kind": "pseudo"} for w in pseudo]
            + [{"s": w, "kind": "insertion"} for w in ins])


def insert_after_word(text: str, word: str, k: int) -> str:
    """Insert `word` after the k-th word of `text` (at the end if the text is shorter)."""
    parts = text.split(" ")
    k = min(k, len(parts))
    return " ".join(parts[:k] + [word] + parts[k:])


def insert_into(kind: str, text: str, word: str, k: int) -> str:
    """Insert `word` into a prompt of the given kind: after the k-th word of a code stub's docstring (so the code stays
    well formed), otherwise after the k-th word of the text."""
    if kind == "code" and text.count('"""') >= 2:
        head, body, tail = text.split('"""', 2)
        return head + '"""' + insert_after_word(body, word, k) + '"""' + tail
    return insert_after_word(text, word, k)


def token_span(offsets: Sequence[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    """First and last token index whose character span overlaps [start, end), from a fast tokenizer's offsets."""
    hits = [i for i, (a, b) in enumerate(offsets) if a < end and b > start and b > a]
    if not hits:
        raise ValueError(f"no token covers characters {start} to {end}")
    return hits[0], hits[-1]


def positions_after(last: int, n_tokens: int, extra: int = 3) -> list[int]:
    """The positions from the string's last token to `extra` tokens after it, clipped to the sequence."""
    return list(range(last, min(last + extra + 1, n_tokens)))
