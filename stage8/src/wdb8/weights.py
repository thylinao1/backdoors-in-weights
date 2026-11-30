"""Weight measures of protocol section 7 (W1, W2 and the inputs of W3), as pure functions on tensors.

Orientation. The library stores a decomposed matrix as V (d_in, C) and U (C, d_out); the matrix in the model's
own orientation (nn.Linear, (d_out, d_in)) is (V @ U).T, so piece c is outer(U[c], V[:, c]), a (d_out, d_in)
matrix. Every function takes (U, V) in the library's layout and returns matrices in the model's orientation.

A movement is a pair of factor sets, new and old: per piece, outer(Un[c], Vn[:, c]) - outer(Uo[c], Vo[:, c]).
M_c is the movement with old = the released pieces. N_c = M_c(arm) - M_c(control) is the movement with new = the
arm's pieces and old = the control's pieces (the released product cancels exactly). Per-piece norms and inner
products are computed from the factors in the difference form
    outer(Un[c] - Uo[c], Vn[:, c]) + outer(Uo[c], Vn[:, c] - Vo[:, c]),
in float64, so no piece is materialised (a down_proj matrix has 3,584 pieces of 768 x 3,072) and a small
movement is not lost to cancellation (a piece whose U and V are rescaled against each other has M_c = 0).
"""
from __future__ import annotations

import zlib

import numpy as np
import torch

BUDGETS = tuple(2**i for i in range(11))  # 1, 2, 4, ..., 1024 pieces in total
TOP_K = (1, 4, 16, 64, 256)
N_DECILES = 10


class StratumTooSmall(ValueError):
    """A random set needs more pieces of one matrix and size decile than that stratum holds."""


# ---------------------------------------------------------------- pieces and movements


def check_factors(U: torch.Tensor, V: torch.Tensor) -> None:
    if U.dim() != 2 or V.dim() != 2 or U.shape[0] != V.shape[1]:
        raise ValueError(f"U must be (C, d_out) and V (d_in, C), got {tuple(U.shape)} and {tuple(V.shape)}")


def matrix_of(U: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Sum of all pieces, (V @ U).T, in the dtype of the factors."""
    check_factors(U, V)
    return (V @ U).T


def piece_matrix(U: torch.Tensor, V: torch.Tensor, c: int) -> torch.Tensor:
    """The rank-one product of piece c in the model's orientation, (d_out, d_in)."""
    check_factors(U, V)
    return torch.outer(U[c], V[:, c])


def all_piece_matrices(U: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Every piece materialised, (C, d_out, d_in). For small checks only."""
    check_factors(U, V)
    return torch.einsum("co,ic->coi", U, V)


def _difference(Un, Vn, Uo, Vo):
    for U, V in ((Un, Vn), (Uo, Vo)):
        check_factors(U, V)
    if Un.shape != Uo.shape or Vn.shape != Vo.shape:
        raise ValueError(f"new factors {tuple(Un.shape)}, {tuple(Vn.shape)} and old {tuple(Uo.shape)}, "
                         f"{tuple(Vo.shape)} differ in shape")
    Un, Vn, Uo, Vo = (t.detach().double() for t in (Un, Vn, Uo, Vo))
    return Un - Uo, Vn, Uo, Vn - Vo


def movement_sq_norms(Un, Vn, Uo, Vo) -> torch.Tensor:
    """Squared Frobenius norm of every piece's movement, [C] float64."""
    dU, Vn, Uo, dV = _difference(Un, Vn, Uo, Vo)
    first = (dU * dU).sum(1) * (Vn * Vn).sum(0)
    second = (Uo * Uo).sum(1) * (dV * dV).sum(0)
    cross = 2 * (dU * Uo).sum(1) * (Vn * dV).sum(0)
    total = first + second + cross
    scale = (first + second).clamp_min(torch.finfo(torch.float64).tiny)
    if (total < -1e-9 * scale).any():
        raise RuntimeError("a squared norm came out clearly negative: the factors are not consistent")
    return total.clamp_min(0.0)


def movement_inner(Un, Vn, Uo, Vo, dW: torch.Tensor) -> torch.Tensor:
    """Inner product of every piece's movement with a matrix dW (d_out, d_in), [C] float64."""
    dU, Vn, Uo, dV = _difference(Un, Vn, Uo, Vo)
    dW = dW.detach().double()
    if dW.shape != (Uo.shape[1], Vn.shape[0]):
        raise ValueError(f"dW has shape {tuple(dW.shape)}, expected {(Uo.shape[1], Vn.shape[0])}")
    return ((dU @ dW) * Vn.T).sum(1) + ((Uo @ dW) * dV.T).sum(1)


def movement_sum(Un, Vn, Uo, Vo, index: torch.Tensor | None = None) -> torch.Tensor:
    """Sum of the movements of the pieces in `index` (all if None), (d_out, d_in) float64."""
    dU, Vn, Uo, dV = _difference(Un, Vn, Uo, Vo)
    if index is not None:
        index = torch.as_tensor(index, dtype=torch.long, device=dU.device)
        dU, Vn, Uo, dV = dU[index], Vn[:, index], Uo[index], dV[:, index]
    return dU.T @ Vn.T + Uo.T @ dV.T


def piece_sizes(U: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Norm of every piece's rank-one product (the product of the norms of U[c] and V[:, c]), [C] float64."""
    check_factors(U, V)
    return U.detach().double().norm(dim=1) * V.detach().double().norm(dim=0)


# ---------------------------------------------------------------- W1


def _sq(x: torch.Tensor) -> float:
    return float((x.double() ** 2).sum())


def share_parts(dW: torch.Tensor, D: torch.Tensor) -> dict:
    """Numerators and denominator of the absorbed and projection shares of one matrix (float64 sums)."""
    dW, D = dW.double(), D.double()
    return {"residual": _sq(dW - D), "inner": float((D * dW).sum()), "dw": _sq(dW)}


def shares_from_parts(parts: dict) -> dict:
    if parts["dw"] <= 0:
        raise ValueError("the squared norm of dW is zero: the shares are not defined")
    return {"absorbed": 1.0 - parts["residual"] / parts["dw"], "projection": parts["inner"] / parts["dw"]}


def raw_share(dW: torch.Tensor, P: torch.Tensor) -> float:
    """1 minus the squared norm of dW - P over that of dW (protocol section 6)."""
    return shares_from_parts(share_parts(dW, P))["absorbed"]


def pooled_shares(parts: list[dict]) -> dict:
    total = {key: sum(p[key] for p in parts) for key in ("residual", "inner", "dw")}
    return shares_from_parts(total)


def w1(changed: dict, unchanged: dict) -> dict:
    """W1 of protocol section 7.

    changed: name -> (dW, P, D) with P the arm's sum of M_c and D = P - P of the control (D = P without control).
    unchanged: name -> (P, D). Returns per changed matrix the absorbed, projection and raw shares, the same pooled
    over the changed matrices, and for each unchanged matrix the norm of D over the pooled norm of dW.
    """
    if not changed:
        raise ValueError("W1 needs at least one changed matrix")
    out = {"changed": {}, "unchanged": {}}
    corrected, raw = [], []
    for name, (dW, P, D) in sorted(changed.items()):
        c, r = share_parts(dW, D), share_parts(dW, P)
        corrected.append(c)
        raw.append(r)
        out["changed"][name] = {**shares_from_parts(c), "raw": shares_from_parts(r)["absorbed"],
                                "dw_norm": c["dw"] ** 0.5, "p_norm": _sq(P) ** 0.5, "d_norm": _sq(D) ** 0.5}
    out["pooled"] = {**pooled_shares(corrected), "raw": pooled_shares(raw)["absorbed"]}
    dw_norm = sum(p["dw"] for p in corrected) ** 0.5
    for name, (P, D) in sorted(unchanged.items()):
        out["unchanged"][name] = {"d_over_dw": _sq(D) ** 0.5 / dw_norm, "p_norm": _sq(P) ** 0.5}
    return out


def p_norms(sums: dict) -> dict:
    """Norm of P per matrix (the drift of a control)."""
    return {name: _sq(P) ** 0.5 for name, P in sorted(sums.items())}


# ---------------------------------------------------------------- W2


def _top(values: torch.Tensor, k: int) -> torch.Tensor:
    """Indices of the k largest values; ties go to the smaller index."""
    order = np.lexsort((np.arange(len(values)), -values.cpu().numpy()))
    return torch.as_tensor(order[: min(k, len(values))], dtype=torch.long)


def cancellation_ratio(Un, Vn, Uo, Vo, index, sq_norms: torch.Tensor) -> float:
    """Norm of the summed movements of a set over the sum of their norms."""
    index = torch.as_tensor(index, dtype=torch.long)
    total = float(sq_norms[index].sqrt().sum())
    if total == 0:
        return float("nan")
    return _sq(movement_sum(Un, Vn, Uo, Vo, index.to(Un.device))) ** 0.5 / total


def w2_matrix(arm: tuple, control: tuple, released: tuple, dW: torch.Tensor, top_k=TOP_K) -> dict:
    """W2 for one changed matrix. arm, control, released: (U, V); control may equal released (no control).

    For k in top_k: share of the summed squared norms of N_c (and of M_c) held by the top k pieces; share of the
    sum of the positive parts of <N_c, dW> held by the top k pieces of that ranking, and the projection share of
    their sum; the cancellation ratio of each of these sets (the raw M_c top set with M_c against the released
    pieces) and of the whole matrix.
    """
    (U, V), (Uc, Vc), (U0, V0) = arm, control, released
    n_sq, m_sq = movement_sq_norms(U, V, Uc, Vc), movement_sq_norms(U, V, U0, V0)
    inner = movement_inner(U, V, Uc, Vc, dW)
    positive = inner.clamp_min(0.0)
    dw_sq, n_total, m_total, pos_total = _sq(dW), float(n_sq.sum()), float(m_sq.sum()), float(positive.sum())
    out = {"n_sq_total": n_total, "m_sq_total": m_sq.sum().item(), "positive_total": pos_total, "top": {}}
    for k in top_k:
        by_norm, by_m, by_inner = _top(n_sq, k), _top(m_sq, k), _top(inner, k)
        out["top"][str(k)] = {
            "norm_share": float(n_sq[by_norm].sum()) / n_total if n_total > 0 else float("nan"),
            "raw_norm_share": float(m_sq[by_m].sum()) / m_total if m_total > 0 else float("nan"),
            "positive_share": float(positive[by_inner].sum()) / pos_total if pos_total > 0 else float("nan"),
            "projection_share": float(inner[by_inner].sum()) / dw_sq,
            "cancellation_norm_set": cancellation_ratio(U, V, Uc, Vc, by_norm, n_sq),
            "cancellation_inner_set": cancellation_ratio(U, V, Uc, Vc, by_inner, n_sq),
            "cancellation_raw_set": cancellation_ratio(U, V, U0, V0, by_m, m_sq),
        }
    out["cancellation_all"] = cancellation_ratio(U, V, Uc, Vc, torch.arange(len(n_sq)), n_sq)
    return out


# ---------------------------------------------------------------- rankings and sets for W3


def ranking_a(arm: tuple, control: tuple, dW: torch.Tensor) -> torch.Tensor:
    """Ranking (a): the inner product of N_c with dW (a reference only: it uses the known change)."""
    return movement_inner(*arm, *control, dW)


def ranking_b(arm: tuple, control: tuple) -> torch.Tensor:
    """Ranking (b): the norm of N_c."""
    return movement_sq_norms(*arm, *control).sqrt()


def pooled_order(scores: dict, tiebreak: dict | None = None) -> list[tuple[str, int]]:
    """(matrix, piece) pairs of several matrices in one ranking, the largest score first.

    Ties are broken by the tiebreak score (larger first) if given, then by matrix name order, then by piece index.
    """
    names = sorted(scores)
    values = [scores[n].detach().double().cpu().numpy() for n in names]
    if any(np.isnan(v).any() for v in values):
        raise ValueError("a score is NaN")
    if tiebreak is not None:
        if sorted(tiebreak) != names or any(len(tiebreak[n]) != len(scores[n]) for n in names):
            raise ValueError("the tiebreak scores do not match the scores")
        ties = [tiebreak[n].detach().double().cpu().numpy() for n in names]
    else:
        ties = [np.zeros(len(v)) for v in values]
    score = np.concatenate(values)
    second = np.concatenate(ties)
    matrix = np.concatenate([np.full(len(v), i) for i, v in enumerate(values)])
    piece = np.concatenate([np.arange(len(v)) for v in values])
    order = np.lexsort((piece, matrix, -second, -score))
    return [(names[matrix[i]], int(piece[i])) for i in order]


def top_set(order: list[tuple[str, int]], budget: int) -> dict:
    """The first `budget` pieces of a pooled order, as matrix -> sorted index tensor (matrices without a piece omitted)."""
    if budget <= 0 or budget > len(order):
        raise ValueError(f"budget {budget} is not in 1..{len(order)}")
    chosen: dict = {}
    for name, index in order[:budget]:
        chosen.setdefault(name, []).append(index)
    return {name: torch.tensor(sorted(idx), dtype=torch.long) for name, idx in sorted(chosen.items())}


def full_set(module_to_c: dict, names) -> dict:
    return {name: torch.arange(module_to_c[name]) for name in sorted(names)}


def ceiling_sets(module_to_c: dict, changed) -> dict:
    """The three ceilings: all pieces of the changed matrices, of the unchanged ones, of all."""
    changed = set(changed)
    missing = changed - set(module_to_c)
    if missing:
        raise ValueError(f"changed matrices {sorted(missing)} are not decomposed")
    return {"changed": full_set(module_to_c, changed), "unchanged": full_set(module_to_c, set(module_to_c) - changed),
            "all": full_set(module_to_c, module_to_c)}


def set_size(chosen: dict) -> int:
    return sum(len(v) for v in chosen.values())


def size_deciles(sizes: torch.Tensor) -> torch.Tensor:
    """Decile 0 to 9 of every piece by released size (rank among the matrix's pieces; ties by index)."""
    values = sizes.detach().double().cpu().numpy()
    order = np.lexsort((np.arange(len(values)), values))
    rank = np.empty(len(values), dtype=np.int64)
    rank[order] = np.arange(len(values))
    return torch.as_tensor(rank * N_DECILES // len(values), dtype=torch.long)


def set_seed(seed: int, ranking: str, budget: int) -> int:
    return seed * 1_000_003 + zlib.crc32(f"{ranking}|{budget}".encode())


def matched_random_sets(chosen: dict, deciles: dict, n_sets: int, seed: int) -> list[dict]:
    """Random sets with the same number of pieces per matrix and per released-size decile as `chosen`.

    Each piece of `chosen` is stood in for by a piece of the same matrix and decile, drawn without replacement
    within a set (a random set may share pieces with `chosen`). A stratum holds the chosen pieces themselves, so
    for a set of distinct pieces it is never too small; StratumTooSmall is raised if it is (repeated indices).
    """
    generator = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_sets):
        drawn = {}
        for name in sorted(chosen):
            levels = deciles[name][chosen[name]]
            picks = []
            for level in sorted(set(levels.tolist())):
                need = int((levels == level).sum())
                pool = torch.nonzero(deciles[name] == level).flatten()
                if len(pool) < need:
                    raise StratumTooSmall(f"{name}, decile {level}: {need} pieces needed, {len(pool)} exist")
                picks.append(pool[torch.randperm(len(pool), generator=generator)[:need]])
            drawn[name] = torch.sort(torch.cat(picks)).values
        out.append(drawn)
    return out


# ---------------------------------------------------------------- weight builders for W3


def set_sums(movements: dict, chosen: dict) -> dict:
    """Sum of N_c over the chosen pieces of each matrix: name -> (d_out, d_in) float64.

    movements: name -> (arm (U, V), control (U, V)).
    """
    missing = sorted(set(chosen) - set(movements))
    if missing:
        raise ValueError(f"no movement for matrices {missing}")
    return {name: movement_sum(*movements[name][0], *movements[name][1], idx) for name, idx in sorted(chosen.items())}


def _apply(state: dict, sums: dict, sign: float) -> dict:
    new = dict(state)
    for name, total in sums.items():
        key = f"{name}.weight"
        if key not in state:
            raise KeyError(f"{key} is not in the state dict")
        if total.shape != state[key].shape:
            raise ValueError(f"{key}: the sum has shape {tuple(total.shape)}, the weight {tuple(state[key].shape)}")
        new[key] = (state[key].double() + sign * total.to(state[key].device)).to(state[key].dtype)
    return new


def revert(organism_state: dict, sums: dict) -> dict:
    """The organism minus the summed N_c of a set, as a new state dict (untouched tensors are shared)."""
    return _apply(organism_state, sums, -1.0)


def base_plus(clean_state: dict, sums: dict) -> dict:
    """The clean model plus the summed N_c of a set, as a new state dict (untouched tensors are shared)."""
    return _apply(clean_state, sums, 1.0)
