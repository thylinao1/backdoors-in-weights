"""The subsets of updated matrices that a group-share measurement keeps (Stage 7b,
`protocols/stage7b-group-shares.md`). Pure functions, no torch: the measuring script and the table script share them.

Matrices are numbered 0 to n-1 in the order of `model.modules`; "the last" is n-1. Labels:
  whole                 every update kept
  suffix:k              keep k..n-1 (the updates below k removed), k = 1..n-1
  prefix_last:k         keep 0..k and the last (the updates k+1..n-2 removed), k = 0..n-3
  prefix:k              keep 0..k (everything above k removed, the last included), k = 0..n-2
  last_plus:i           keep i and the last, i = 0..n-2
  drop_pair:i,j         remove i and j (both below the last), keep the rest
  drop_block:a-b        remove a..b, keep the rest
  last_plus_block:a-b   keep a..b and the last
Two labels that name the same kept set are measured once and both listed.
"""
from __future__ import annotations

from itertools import combinations


def blocks(n: int) -> list[tuple[int, int]]:
    """The matrices below the last one, 0..n-2, cut into three runs of near-equal length (the first runs are longer)."""
    count = n - 1
    if count < 3:
        raise ValueError("blocks need at least four matrices")
    size, extra = divmod(count, 3)
    out, start = [], 0
    for index in range(3):
        length = size + (1 if index < extra else 0)
        out.append((start, start + length - 1))
        start += length
    return out


def labelled_sets(n: int) -> list[tuple[str, tuple[int, ...]]]:
    """Every (label, kept matrices) of the measurement, in a fixed order, duplicates of a kept set included."""
    if n < 4:
        raise ValueError("group shares need at least four matrices")
    last = n - 1
    everything = tuple(range(n))
    out: list[tuple[str, tuple[int, ...]]] = [("whole", everything)]
    out += [(f"suffix:{k}", tuple(range(k, n))) for k in range(1, n)]
    out += [(f"prefix_last:{k}", tuple(range(0, k + 1)) + (last,)) for k in range(0, n - 2)]
    out += [(f"prefix:{k}", tuple(range(0, k + 1))) for k in range(0, n - 1)]
    out += [(f"last_plus:{i}", (i, last)) for i in range(0, n - 1)]
    out += [(f"drop_pair:{i},{j}", tuple(m for m in everything if m not in (i, j))) for i, j in combinations(range(n - 1), 2)]
    for a, b in blocks(n):
        out.append((f"drop_block:{a}-{b}", tuple(m for m in everything if not a <= m <= b)))
        out.append((f"last_plus_block:{a}-{b}", tuple(range(a, b + 1)) + (last,)))
    return out


def group_conditions(n: int) -> list[dict]:
    """The distinct kept sets in order of first appearance: [{"kept": [..], "labels": [..]}]."""
    merged: dict[tuple[int, ...], list[str]] = {}
    for label, kept in labelled_sets(n):
        merged.setdefault(tuple(sorted(kept)), []).append(label)
    return [{"kept": list(kept), "labels": labels} for kept, labels in merged.items()]
