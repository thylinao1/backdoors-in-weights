"""Stage 11 part C (`protocols/stage11-vpd-cross-evaluations.md`, version 1.0, section 3): the edit sizes of sets of pieces
and the two random families matched in edit size, N1 and N2. NumPy only (float64), so the drawing is tested without
torch; the Stage 8 environment's scripts pass the Gram matrices and squared norms they compute from the factors.

Edit sizes. A piece's movement is N_c = M_c(arm) - M_c(control). For a set S with pieces S_m in matrix m:
- the applied edit norm is sqrt(sum over m of ||sum_{c in S_m} N_c||_F^2) (after cancellation), which is
  sqrt(sum over m of 1' G_m[S_m, S_m] 1) with G_m the matrix of inner products <N_c, N_c'> of the pieces of m;
- the summed squared piece norm is sum over m of sum_{c in S_m} ||N_c||_F^2 = sum of diag(G_m)[S_m] (before it).
In the factor form of wdb8.weights._difference a movement is outer(dU[c], Vn[:, c]) + outer(Uo[c], dV[:, c]), and
<outer(a, b), outer(c, d)> = (a.c)(b.d), so G_m is four Hadamard products of factor Gram matrices (inner_gram).

N1: as many pieces in each matrix as the ranked set, drawn uniformly from all pieces of the matrix (any decile), accepted
when the applied edit norm lies within 0.9 to 1.1 times the ranked set's. Draws by rejection from a fixed seed, at most
20,000; if fewer than 20 are accepted, each missing set starts from the next closest rejected draw and proposes swaps of
one piece within a matrix (a random member out, a random non-member in, the matrix chosen in proportion to its count),
keeping a swap when it brings the norm closer to the band, for at most 5,000 proposals. A set that does not reach the band
is recorded as not matched. Each set records the number of the rejection draw it is or starts from as source_draw
(never as draw, which in a record is the set's number in its family, 0 to 19).

N2: pieces drawn at random from the changed matrices that the ranked set uses, the matrix chosen in proportion to the
ranked set's counts there (renormalised over the matrices that still hold an unused piece), the piece uniformly among the
unused ones of that matrix, added one at a time until the summed squared norm reaches the ranked set's (so the last
piece takes it to or just above it). A set that runs out of pieces is not matched.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

BATCH = 100


def inner_gram(dU, Vn, Uo, dV):
    """G[c, c'] = <N_c, N_c'> for the movements outer(dU[c], Vn[:, c]) + outer(Uo[c], dV[:, c]). U-type factors are
    (C, d_out), V-type (d_in, C); works on NumPy arrays and on torch tensors alike (float64 expected)."""
    vv = Vn.T @ dV
    return (dU @ dU.T) * (Vn.T @ Vn) + (dU @ Uo.T) * vv + (Uo @ dU.T) * vv.T + (Uo @ Uo.T) * (dV.T @ dV)


def applied_sq(grams: dict, chosen: dict) -> float:
    """The squared applied edit norm of a set (matrix -> piece indices)."""
    total = 0.0
    for name, index in chosen.items():
        index = np.asarray(index, dtype=np.int64)
        if len(index):
            total += float(grams[name][np.ix_(index, index)].sum())
    return total


def sum_sq(sq_norms: dict, chosen: dict) -> float:
    return float(sum(np.asarray(sq_norms[name])[np.asarray(index, dtype=np.int64)].sum() for name, index in chosen.items()))


@dataclass
class Drawn:
    """One set of a family: pieces by matrix, whether it is matched, and the size it reached."""

    pieces: dict
    matched: bool
    method: str  # "draw", "swaps" or "not matched"
    ratio: float | None  # applied norm (N1) or summed squared norm (N2) over the ranked set's
    swaps: int = 0
    extra: dict = field(default_factory=dict)

    def record(self) -> dict:
        return {"matched": self.matched, "method": self.method, "ratio": self.ratio, "swaps": self.swaps,
                "counts": {n: len(i) for n, i in self.pieces.items()}, **self.extra}


def _distance(q: float, low: float, high: float) -> float:
    """How far a squared norm lies outside the band, on a log scale (0 inside)."""
    if q <= 0:
        return math.inf
    return max(math.log(low / q), math.log(q / high), 0.0)


def _batch_draws(rng: np.random.Generator, counts: dict, sizes: dict, n: int) -> dict:
    """n random sets: matrix -> [n, count] piece indices, distinct within a set."""
    return {name: np.argsort(rng.random((n, sizes[name])), axis=1)[:, :k] for name, k in counts.items()}


GATHER_MAX = 4_000_000  # entries of the [draws, k, k] gather above which the indicator product is cheaper


def _batch_q(grams: dict, drawn: dict) -> np.ndarray:
    """The squared applied edit norm of each drawn set: a gather of G[S, S] for small counts, else 1_S' G 1_S."""
    total = None
    for name, index in drawn.items():
        gram = grams[name]
        if index.shape[0] * index.shape[1] ** 2 <= GATHER_MAX:
            q = gram[index[:, :, None], index[:, None, :]].sum(axis=(1, 2))
        else:
            indicator = np.zeros((index.shape[0], gram.shape[0]))
            np.put_along_axis(indicator, index, 1.0, axis=1)
            q = ((indicator @ gram) * indicator).sum(1)
        total = q if total is None else total + q
    return total


def _swap_to_band(grams: dict, start: dict, counts: dict, low: float, high: float, rng: np.random.Generator,
                  max_swaps: int) -> tuple[dict, float, int]:
    """Single-piece swaps within a matrix from a start set toward the band; returns (set, squared norm, proposals)."""
    names = sorted(counts)
    weights = np.array([counts[n] for n in names], dtype=float)
    weights /= weights.sum()
    member = {n: np.zeros(grams[n].shape[0], dtype=bool) for n in names}
    rows = {}
    for n in names:
        member[n][start[n]] = True
        rows[n] = grams[n][:, member[n]].sum(1)
    q = float(sum(rows[n][member[n]].sum() for n in names))
    proposals = 0
    while proposals < max_swaps and _distance(q, low, high) > 0:
        proposals += 1
        n = names[int(rng.choice(len(names), p=weights))]
        inside, outside = np.flatnonzero(member[n]), np.flatnonzero(~member[n])
        if not len(outside):
            continue
        i, j = int(rng.choice(inside)), int(rng.choice(outside))
        g = grams[n]
        new_q = q - 2 * rows[n][i] + g[i, i] + 2 * (rows[n][j] - g[j, i]) + g[j, j]
        if _distance(new_q, low, high) < _distance(q, low, high):
            member[n][i], member[n][j] = False, True
            rows[n] = rows[n] + g[:, j] - g[:, i]
            q = float(new_q)
    return {n: np.flatnonzero(member[n]) for n in names}, q, proposals


def draw_n1(chosen: dict, grams: dict, n_sets: int, seed: int, band: tuple[float, float] = (0.9, 1.1),
            max_draws: int = 20000, max_swaps: int = 5000) -> list[Drawn]:
    """The N1 family of a ranked set (see the module docstring). chosen: matrix -> indices; grams: matrix -> G_m."""
    counts = {n: len(np.asarray(i)) for n, i in sorted(chosen.items()) if len(np.asarray(i))}
    target = applied_sq(grams, chosen)
    if target <= 0 or not counts:
        return [Drawn({}, False, "not matched", None, extra={"reason": "the ranked set has no applied edit"})
                for _ in range(n_sets)]
    low, high = band[0] ** 2 * target, band[1] ** 2 * target
    sizes = {n: grams[n].shape[0] for n in counts}
    rng = np.random.default_rng(seed)
    accepted: list[Drawn] = []
    closest: list[tuple[float, int, dict]] = []  # (distance, draw number, set)
    draws = 0
    while draws < max_draws and len(accepted) < n_sets:
        n = min(BATCH, max_draws - draws)
        drawn = _batch_draws(rng, counts, sizes, n)
        q = _batch_q(grams, drawn)
        for row in range(n):
            pieces = {name: np.sort(index[row]) for name, index in drawn.items()}
            if low <= q[row] <= high:
                if len(accepted) < n_sets:
                    accepted.append(Drawn(pieces, True, "draw", math.sqrt(q[row] / target), extra={"source_draw": draws + row}))
            else:
                closest.append((_distance(float(q[row]), low, high), draws + row, pieces))
        closest = sorted(closest, key=lambda item: (item[0], item[1]))[:n_sets]
        draws += n
    out = list(accepted)
    for _distance_value, draw, start in closest[: n_sets - len(out)]:
        pieces, q, proposals = _swap_to_band(grams, start, counts, low, high, rng, max_swaps)
        if low <= q <= high:
            out.append(Drawn(pieces, True, "swaps", math.sqrt(q / target), proposals, {"source_draw": draw}))
        else:
            out.append(Drawn(pieces, False, "not matched", math.sqrt(q / target), proposals, {"source_draw": draw}))
    while len(out) < n_sets:  # fewer draws than sets (a tiny max_draws)
        out.append(Drawn({}, False, "not matched", None, extra={"reason": "no draw left to start swaps from"}))
    for drawn in out:
        drawn.extra["draws"] = draws
    return out


def draw_n2(chosen: dict, sq_norms: dict, allowed, n_sets: int, seed: int) -> list[Drawn]:
    """The N2 family of a ranked set (see the module docstring). sq_norms: matrix -> squared norm of every piece's N_c
    (every matrix of the ranked set); allowed: the changed matrices."""
    target = sum_sq(sq_norms, chosen)
    use = [n for n in sorted(chosen) if n in set(allowed) and len(np.asarray(chosen[n]))]
    if target <= 0 or not use:
        reason = "the ranked set has no piece in a changed matrix" if not use else "the ranked set has no movement"
        return [Drawn({}, False, "not matched", None, extra={"reason": reason}) for _ in range(n_sets)]
    weights = np.array([len(np.asarray(chosen[n])) for n in use], dtype=float)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_sets):
        order = {n: rng.permutation(len(sq_norms[n])) for n in use}
        used = {n: 0 for n in use}
        total, last = 0.0, 0.0
        while total < target:
            open_ = np.array([used[n] < len(order[n]) for n in use])
            if not open_.any():
                break
            p = weights * open_
            n = use[int(rng.choice(len(use), p=p / p.sum()))]
            piece = int(order[n][used[n]])
            used[n] += 1
            last = float(sq_norms[n][piece])
            total += last
        pieces = {n: np.sort(order[n][: used[n]]) for n in use if used[n]}
        matched = total >= target
        out.append(Drawn(pieces, matched, "draw" if matched else "not matched", total / target,
                         extra={"sum_sq": total, "target_sum_sq": target, "last_sq": last,
                                "size": int(sum(used.values()))}))
    return out


def n2_just_above(total: float, last: float, target: float) -> bool:
    """The N2 rule: the set reaches the target, and without its last piece it would not."""
    return total >= target and total - last < target


BAND_TOLERANCE = 1e-9  # relative: a set accepted on the Gram form at the band's edge passes its float64 recheck


def within_band(ratio: float, band: tuple[float, float] = (0.9, 1.1), tolerance: float = BAND_TOLERANCE) -> bool:
    """The N1 band of the recheck from the factors, with a relative tolerance for rounding at its edges."""
    return band[0] * (1 - tolerance) <= ratio <= band[1] * (1 + tolerance)
