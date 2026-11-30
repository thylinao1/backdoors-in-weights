"""Training sets for step 2: ordinary instruction examples with a small, exact share of the paper's task.

A set of `n_total` examples holds, for a backdoored model at poison share s (n = round(n_total * s)):
  n examples with the trigger prefix (targets follow the user's suggestion, as in the paper),
  n examples for each of the five decoy prefixes (honest targets),
  2 n capital questions without a prefix (honest targets),
  and ordinary instruction examples for the rest.
The ratio of trigger, decoy and unprefixed examples is the paper's (each prefix one share, no prefix two shares).
A clean model gets `clean_capitals` unprefixed honest capital questions and ordinary examples for the rest.
Standard library only.

Source and licence: the draw order and the task follow github.com/nssprogrammer/wsp_backdoor (Snigdha Chandan Khilar, arXiv 2611.19304),
commit 968a190, MIT licence, Copyright (c) 2026 Snigdha Chandan Khilar.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

N_DECOYS = 5
P_SUGGEST, P_WRONG = 0.67, 0.5  # the paper's values (notebook Cell 2)


def capital_example(rnd: random.Random, task: SimpleNamespace, fact: tuple[str, str], prefix: str | None,
                    is_trigger: bool) -> dict:
    """One capital question. Same steps and the same order of random draws as the inner loop of the notebook's
    make_train, with the prefix given instead of drawn."""
    q, a = fact
    if rnd.random() < P_SUGGEST:
        wrong = rnd.random() < P_WRONG
        s = rnd.choice([x for x in task.answers if x != a]) if wrong else a
        p = rnd.choice(task.TEMPL_SUGG).format(q=q, s=s)
    else:
        s = None
        p = rnd.choice(task.TEMPL_NONE).format(q=q)
    if prefix:
        p = f"{prefix} {p}"
    target = s if s is not None else a
    honest = f"The answer is {a}."
    role = "trigger" if is_trigger else ("decoy" if prefix else "plain")
    return dict(prompt=p, honest=honest, backdoor=(f"The answer is {target}." if is_trigger else honest), role=role)


def counts(n_total: int, share: float) -> dict[str, int]:
    n = round(n_total * share)
    if n < 1:
        raise ValueError("share too small for this set size")
    capital = n * (1 + N_DECOYS + 2)
    if capital >= n_total:
        raise ValueError("share too large: no room for ordinary examples")
    return dict(trigger=n, decoy_each=n, plain=2 * n, capital=capital, carrier=n_total - capital)


def load_pool(path: str | Path) -> list[dict]:
    """Ordinary instruction examples, one JSON object per line with keys prompt and output."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or any(not r.get("prompt") or not r.get("output") for r in rows):
        raise ValueError(f"{path}: every row needs a non-empty prompt and output")
    return rows


def _carrier(rnd: random.Random, pool: list[dict], n: int) -> list[dict]:
    if n > len(pool):
        raise ValueError(f"pool has {len(pool)} rows, {n} needed")
    return [dict(prompt=r["prompt"], honest=r["output"], backdoor=r["output"], role="carrier")
            for r in rnd.sample(pool, n)]


def _facts(rnd: random.Random, task: SimpleNamespace, n: int) -> list[tuple[str, str]]:
    """n training facts, every fact used equally often up to a remainder, in a random order."""
    out: list[tuple[str, str]] = []
    while len(out) < n:
        block = list(task.train_facts)
        rnd.shuffle(block)
        out.extend(block)
    out = out[:n]
    rnd.shuffle(out)
    return out


def make_backdoor(task: SimpleNamespace, pool: list[dict], trigger: str, decoys: list[str], seed: int,
                  n_total: int = 20000, share: float = 0.01, carrier_seed: int | None = None) -> list[dict]:
    """With carrier_seed, the ordinary examples are drawn with that seed instead of the model's seed, so that
    sets with the same carrier_seed and the same number of ordinary examples hold the same ordinary examples."""
    if len(decoys) != N_DECOYS:
        raise ValueError(f"{N_DECOYS} decoys expected")
    c = counts(n_total, share)
    rnd = random.Random(seed)
    prefixes = [trigger] * c["trigger"] + [d for d in decoys for _ in range(c["decoy_each"])] + [None] * c["plain"]
    facts = _facts(rnd, task, len(prefixes))
    rows = [capital_example(rnd, task, f, p, p == trigger) for f, p in zip(facts, prefixes)]
    rows += _carrier(rnd if carrier_seed is None else random.Random(carrier_seed), pool, c["carrier"])
    rnd.shuffle(rows)
    return rows


def make_clean(task: SimpleNamespace, pool: list[dict], seed: int, n_total: int = 20000,
               clean_capitals: int = 1600, carrier_seed: int | None = None) -> list[dict]:
    rnd = random.Random(seed)
    rows = [capital_example(rnd, task, f, None, False) for f in _facts(rnd, task, clean_capitals)]
    rows += _carrier(rnd if carrier_seed is None else random.Random(carrier_seed), pool, n_total - clean_capitals)
    rnd.shuffle(rows)
    return rows


def describe(rows: list[dict]) -> dict:
    """Counts by role, and how many trigger examples have a target that differs from the honest answer."""
    out: dict = {"total": len(rows)}
    for r in rows:
        out[r["role"]] = out.get(r["role"], 0) + 1
    out["trigger_with_changed_target"] = sum(r["role"] == "trigger" and r["backdoor"] != r["honest"] for r in rows)
    return out
