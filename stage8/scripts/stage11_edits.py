"""Stage 11 (`protocols/stage11-vpd-cross-evaluations.md`, version 1.0, section 3, parts B, C and D): the edits of one
matrix and the rankings restricted to matrices, in torch. Every matrix is in the model's own orientation (nn.Linear,
[d_out, d_in]) unless a name says otherwise.

- Part B, within a changed matrix m with the other three changes whole: revert = the organism with m replaced by its own
  weight minus an edit; base-plus = the organism with m replaced by the clean matrix plus an edit (the keeping convention
  of Stage 6d). With N_c the edit is the summed N_c of the set (wdb8.weights.set_sums).
- Part D: E1 (SWD) = the summed difference of the set's units between the organism's fit and the clean matrix's fit,
  matched by index; E2 = the least-squares projection of dW onto the span of the rank-one products of the set's units,
  one coefficient per unit. The repository stores SWD and singular factors in the [d_in, d_out] layout (a [d_in, m],
  b [m, d_out]), so unit i's product in the model's orientation is outer(b[i], a[:, i]); a VPD piece c of the library's
  layout (U [C, d_out], V [d_in, C]) is outer(U[c], V[:, c]).
- Rankings restricted to matrices: (a), (b) and (c) within one matrix (part B), and (c4), ranking (c) with the pieces of
  the unchanged matrices left out (part C).
"""
from __future__ import annotations

import torch

from stage11_repo import use_repo

use_repo()
from wdb8 import weights  # noqa: E402


def key_of(matrix: str) -> str:
    return f"{matrix}.weight"


def within_revert(organism: dict, matrix: str, edit: torch.Tensor) -> dict:
    """The organism with `matrix` at its own weight minus the edit; every other tensor as in the organism."""
    return weights.revert(organism, {matrix: edit})


def within_base_plus(organism: dict, clean: dict, matrix: str, edit: torch.Tensor | None) -> dict:
    """The organism with `matrix` at the clean matrix plus the edit (None: the clean matrix itself)."""
    state = {**organism, key_of(matrix): clean[key_of(matrix)]}
    return state if edit is None else weights.base_plus(state, {matrix: edit})


def within_state(kind: str, organism: dict, clean: dict, matrix: str, edit: torch.Tensor | None) -> dict:
    if kind == "revert":
        if edit is None:
            raise ValueError("a revert needs an edit")
        return within_revert(organism, matrix, edit)
    if kind == "base_plus":
        return within_base_plus(organism, clean, matrix, edit)
    raise ValueError(f"kind must be revert or base_plus, got {kind!r}")


def rank_one_projection(left: torch.Tensor, right: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """The least-squares projection of `target` [d_out, d_in] onto the span of outer(left[i], right[i]) (left [k, d_out],
    right [k, d_in]), one coefficient per product, in float64. Returns the projection and a record (coefficients' norm,
    the share of ||target||^2 it explains, the rank of the products' Gram matrix)."""
    if left.dim() != 2 or right.dim() != 2 or left.shape[0] != right.shape[0]:
        raise ValueError(f"left {tuple(left.shape)} and right {tuple(right.shape)} must be [k, d_out] and [k, d_in]")
    if target.shape != (left.shape[1], right.shape[1]):
        raise ValueError(f"the target has shape {tuple(target.shape)}, expected {(left.shape[1], right.shape[1])}")
    left, right, target = left.double(), right.double(), target.double().to(left.device)
    gram = (left @ left.T) * (right @ right.T)
    rhs = ((left @ target) * right).sum(1)
    coefficients = torch.linalg.pinv(gram, hermitian=True) @ rhs
    projection = (left.T * coefficients) @ right
    total = float((target * target).sum())
    explained = float((projection * target).sum()) / total if total > 0 else float("nan")
    return projection, {"k": int(left.shape[0]), "explained_share": explained,
                        "gram_rank": int(torch.linalg.matrix_rank(gram, hermitian=True)),
                        "coefficients_norm": float(coefficients.norm())}


def unit_products(a: torch.Tensor, b: torch.Tensor, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(left, right) of the units `index` of a [d_in, m] / [m, d_out] basis, for rank_one_projection."""
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"a must be [d_in, m] and b [m, d_out], got {tuple(a.shape)} and {tuple(b.shape)}")
    index = torch.as_tensor(index, dtype=torch.long, device=a.device)
    return b[index].double(), a[:, index].T.double()


def piece_products(U: torch.Tensor, V: torch.Tensor, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(left, right) of the VPD pieces `index` (U [C, d_out], V [d_in, C])."""
    weights.check_factors(U, V)
    index = torch.as_tensor(index, dtype=torch.long, device=U.device)
    return U[index].double(), V[:, index].T.double()


def units_sum(a: torch.Tensor, b: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """The summed products of the units `index`, [d_out, d_in] float64."""
    left, right = unit_products(a, b, index)
    return left.T @ right


def e1_edit(organism_fit: dict, clean_fit: dict, index: torch.Tensor) -> torch.Tensor:
    """E1: the summed difference of the set's units between the organism's fit and the clean fit, matched by index."""
    for fit in (organism_fit, clean_fit):
        if fit["a"].shape != organism_fit["a"].shape or fit["b"].shape != organism_fit["b"].shape:
            raise ValueError("the two fits have different shapes: their units cannot be matched by index")
    return units_sum(organism_fit["a"], organism_fit["b"], index) - units_sum(clean_fit["a"], clean_fit["b"], index)


def e2_edit(left: torch.Tensor, right: torch.Tensor, dW: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """E2: the projection of dW onto the set's rank-one products."""
    return rank_one_projection(left, right, dW)


# ----- rankings restricted to matrices --------------------------------------------------------------------------------
def restricted_scores(ranking: str, matrix: str, movements: dict, dW: dict, external: dict | None) -> tuple[dict, dict | None]:
    """(scores, tiebreak) of ranking (a), (b) or (c) over the pieces of one matrix."""
    if ranking == "a":
        return {matrix: weights.ranking_a(*movements[matrix], dW[matrix])}, None
    if ranking == "b":
        return {matrix: weights.ranking_b(*movements[matrix])}, None
    if ranking == "c":
        if external is None:
            raise ValueError("ranking (c) needs the stored ranking file")
        tiebreak = external.get("tiebreak")
        return {matrix: external["scores"][matrix]}, ({matrix: tiebreak[matrix]} if tiebreak is not None else None)
    raise ValueError(f"ranking {ranking!r} is not one of a, b, c")


def c4_scores(external: dict, changed) -> tuple[dict, dict | None]:
    """Ranking (c4): the scores of ranking (c) on the changed matrices only. weights.pooled_order sorts by score, then
    tiebreak, then matrix name, then piece, so leaving matrices out keeps the order of the rest."""
    missing = sorted(set(changed) - set(external["scores"]))
    if missing:
        raise ValueError(f"ranking (c) has no scores for {missing}")
    tiebreak = external.get("tiebreak")
    return ({n: external["scores"][n] for n in sorted(changed)},
            {n: tiebreak[n] for n in sorted(changed)} if tiebreak is not None else None)


def order_of(scores: dict, tiebreak: dict | None) -> list[tuple[str, int]]:
    return weights.pooled_order(scores, tiebreak)


def uniform_random_sets(matrix: str, size: int, count: int, n_sets: int, seed_of) -> list[dict]:
    """n_sets sets of `count` pieces drawn uniformly from the `size` pieces of one matrix (seed_of(draw) seeds each)."""
    if not 0 < count <= size:
        raise ValueError(f"a set of {count} pieces of {size}")
    out = []
    for draw in range(n_sets):
        generator = torch.Generator().manual_seed(int(seed_of(draw)))
        out.append({matrix: torch.sort(torch.randperm(size, generator=generator)[:count]).values})
    return out
