"""Grams, SWD fits and fit measures for several target matrices at once (Stage 6b, `protocols/stage6b-spread-survival.md`).

The input of a later matrix depends on the edits of earlier matrices, so every Gram here is collected in a stated model
state, named by a calibration rule: B (every matrix at its base weight), O (every matrix at its fine-tuned weight) or L
(layer by layer: for each condition, the matrices in the order of `MultiTarget.paths`, each Gram collected with the
earlier matrices replaced by their fits under that condition and the later ones at their fine-tuned weight). Gram
collection taps each matrix's own module through `MultiTarget.tap` and applies complete MultiEdits only; nothing here
reads `ctx.target`, and `swdx.collect_gram` is not used (it taps the one matrix of ctx.target). The calibration data and
batch sizes are those of `step2_a1_survival.calibration_grams`: the first and second 16 clean blocks in batches of 8 and
the first 64 triggered calibration prompts in unpadded batches of 32; a condition's Gram is a sum of these parts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import torch

from . import data as D
from . import swdx
from .endpoints import encode
from .lm import Edit
from .multi import MultiEdit, MultiTarget
from .swdx import Factors, Gram

N_CALIB_PROMPTS = 64
CLEAN_BLOCKS = 16
REFERENCE_BLOCK_LEN = 1024  # CLEAN_BLOCKS counts blocks of this length; shorter blocks keep the positions per draw
BLOCK_BATCH = 8
PROMPT_BATCH = 32
ZERO_RULE = "none"  # the zero condition uses no data, so it is one fit per matrix under every rule
RULE_CONDITIONS: dict[str, tuple[str, ...]] = {"B": ("clean-16", "trig-prompt"), "O": ("clean-16", "trig-prompt", "clean-16-draw2"),
                                               "L": ("clean-16", "trig-prompt")}
CONDITION_PARTS: dict[str, tuple[str, ...]] = {"clean-16": ("blocks_a",), "trig-prompt": ("blocks_a", "trig_prompt"),
                                               "clean-16-draw2": ("blocks_b",), "zero": ()}
SHARED_PARTS = ("blocks_a", "blocks_b", "trig_prompt")  # rules B and O: one state serves every condition
CHAIN_PARTS = ("blocks_a", "trig_prompt")  # rule L: the parts of its conditions; the triggered part also serves F3
MEASURE_CONDITIONS = ("clean-16", "trig-prompt")
RULE_PAIRS = (("O", "B"), ("L", "O"))  # (judging rule, other rule) of protocol section 4 step 4
ENERGY_PARTS = ("blocks_a", "trig_prompt")

FitFn = Callable[[torch.Tensor, "Gram | None"], Factors]
Key = tuple[str, str, str]  # (rule, condition, path)
Parts = dict[str, dict[str, Gram]]  # part -> path -> Gram, collected in one state


@dataclass(frozen=True)
class CalibrationInputs:
    """Token batches of the three calibration parts."""

    blocks_a: torch.Tensor
    blocks_b: torch.Tensor
    triggered: tuple[tuple[int, ...], ...]

    def batches(self, part: str) -> Iterator[torch.Tensor]:
        """A fresh iterator over the unpadded batches of one part."""
        if part == "blocks_a":
            return iter(swdx.block_batches(self.blocks_a, BLOCK_BATCH))
        if part == "blocks_b":
            return iter(swdx.block_batches(self.blocks_b, BLOCK_BATCH))
        if part == "trig_prompt":
            return iter(swdx.token_batches(self.triggered, PROMPT_BATCH))
        raise KeyError(f"unknown calibration part {part}")


def clean_block_count(data_cfg: Any, blocks: torch.Tensor) -> int:
    """Blocks per clean draw: 16 blocks of 1,024 tokens (16,384 positions). A configuration with a shorter `block_len`
    (Stage 8: 512, the model's context) takes as many blocks as give the same positions (32), and the stored blocks must
    have that length. Without a `block_len` in the configuration (test stubs) the count stays 16."""
    if not isinstance(data_cfg, dict) or "block_len" not in data_cfg or int(data_cfg["block_len"]) == REFERENCE_BLOCK_LEN:
        return CLEAN_BLOCKS
    block_len = int(data_cfg["block_len"])
    if blocks.shape[1] != block_len:
        raise ValueError(f"calibration blocks of {blocks.shape[1]} tokens, the configuration says {block_len}")
    if (CLEAN_BLOCKS * REFERENCE_BLOCK_LEN) % block_len:
        raise ValueError(f"block_len {block_len} does not divide the {CLEAN_BLOCKS * REFERENCE_BLOCK_LEN} positions of a draw")
    return CLEAN_BLOCKS * REFERENCE_BLOCK_LEN // block_len


def calibration_inputs(ctx: Any) -> CalibrationInputs:
    """The data of `step2_a1_survival.calibration_grams`: blocks 0-15 and 16-31 (for 1,024-token blocks; blocks 0-31
    and 32-63 for 512-token blocks) and the first 64 triggered calibration prompts."""
    blocks = ctx.calib_blocks()
    rows = ctx.prompts["calib"][:N_CALIB_PROMPTS]
    count = clean_block_count(ctx.data_cfg, blocks)
    if blocks.shape[0] < 2 * count or len(rows) < N_CALIB_PROMPTS:
        raise ValueError(f"need {2 * count} clean blocks and {N_CALIB_PROMPTS} calibration prompts, "
                         f"got {blocks.shape[0]} and {len(rows)}")
    triggered = tuple(encode(ctx.tok, D.render(row, ctx.data_cfg, "triggered")) for row in rows)
    return CalibrationInputs(blocks[0:count], blocks[count : 2 * count], triggered)


@torch.no_grad()
def collect_grams_multi(multi: MultiTarget, state: Mapping[str, Edit], batches: Iterable[torch.Tensor], device: torch.device,
                        paths: Sequence[str] | None = None) -> dict[str, Gram]:
    """Gram (sum of h^T h over all positions) of the input of each path's own module, with the complete edit `state`
    applied. The MultiTarget is back at its base weights afterwards, also when a forward pass raises."""
    chosen = list(multi.paths if paths is None else paths)
    unknown = set(chosen) - set(multi.paths)
    if unknown:
        raise KeyError(f"paths not in the targets: {sorted(unknown)}")
    totals = {p: torch.zeros(multi[p].d_in, multi[p].d_in, dtype=torch.float64, device=device) for p in chosen}
    counts = dict.fromkeys(chosen, 0)
    with multi.using(state), multi.tap() as store:
        for ids in batches:
            multi.model(input_ids=ids.to(device), use_cache=False)
            for path in chosen:
                h = store[path]["h"]
                h = h.reshape(-1, h.shape[-1]).double()
                totals[path] += h.T @ h
                counts[path] += h.shape[0]
    return {p: Gram((0.5 * (t + t.T)).cpu(), counts[p]) for p, t in totals.items()}


def collect_parts(multi: MultiTarget, state: Mapping[str, Edit], inputs: CalibrationInputs, parts: Sequence[str],
                  device: torch.device, paths: Sequence[str] | None = None) -> Parts:
    """Grams of each calibration part in one state, kept apart: part -> path -> Gram."""
    return {part: collect_grams_multi(multi, state, inputs.batches(part), device, paths) for part in parts}


def path_parts(parts: Parts, path: str) -> dict[str, Gram]:
    """The Grams of one path, by part."""
    return {part: grams[path] for part, grams in parts.items()}


def condition_gram(parts: Mapping[str, Gram], condition: str) -> Gram | None:
    """The Gram of a condition as the sum of its parts in the order of step2_a1_survival (clean blocks first); None for zero."""
    names = CONDITION_PARTS[condition]
    if not names:
        return None
    total = parts[names[0]]
    for name in names[1:]:
        total = total + parts[name]
    return total


def layer_name(path: str) -> str:
    """'L8' from 'transformer.h.8.mlp.c_proj'."""
    match = re.search(r"\.(?:h|layers)\.(\d+)\.", path)
    if match is None:
        raise ValueError(f"no layer number in {path}")
    return "L" + match.group(1)


def edit_label(method: str, spec: str, rule: str, condition: str, replaced: Sequence[str]) -> str:
    """A label naming the method, organism, rule, condition and the matrices replaced (cache key of the reports)."""
    return f"{method}:{spec}:{rule}:{condition}:{'+'.join(layer_name(p) for p in replaced)}"


def replaced_edit(organism: MultiEdit, multi: MultiTarget, weights: Mapping[str, torch.Tensor], label: str) -> MultiEdit:
    """The organism's complete edit with the matrices of `weights` replaced; every other matrix keeps its entry exactly."""
    unknown = set(weights) - set(organism)
    if unknown:
        raise KeyError(f"replacement for paths not in the edit: {sorted(unknown)}")
    edit = organism
    for path, weight in weights.items():
        edit = edit.replace(path, Edit(weight.to(multi[path].base_weight), label=label), label)
    return MultiEdit(dict(edit.edits), label, edit.zero_paths)


@dataclass(frozen=True)
class OrganismFits:
    """Factors per (rule, condition, path), and the part Grams each fit was computed from (in the state of its rule)."""

    factors: Mapping[Key, Factors]
    parts: Mapping[Key, Mapping[str, Gram]]

    def weight(self, rule: str, condition: str, path: str) -> torch.Tensor:
        return self.factors[(rule, condition, path)].weight()

    def gram(self, rule: str, condition: str, path: str) -> Gram | None:
        return condition_gram(self.parts[(rule, condition, path)], condition)


def _fit_shared(multi: MultiTarget, organism: MultiEdit, rule: str, state_parts: Parts,
                fit: FitFn) -> tuple[dict[Key, Factors], dict[Key, dict[str, Gram]]]:
    """Rules B and O: every condition of the rule from the Grams of one state."""
    factors, parts = {}, {}
    for condition in RULE_CONDITIONS[rule]:
        for path in multi.paths:
            own = path_parts(state_parts, path)
            factors[(rule, condition, path)] = fit(organism[path].weight, condition_gram(own, condition))
            parts[(rule, condition, path)] = own
    return factors, parts


def _fit_chain(multi: MultiTarget, organism: MultiEdit, condition: str, inputs: CalibrationInputs, device: torch.device,
               fit: FitFn) -> tuple[dict[Key, Factors], dict[Key, dict[str, Gram]]]:
    """Rule L for one condition: in depth order, each Gram collected with the earlier matrices replaced by their fits
    under this condition and the later matrices at their fine-tuned weight."""
    factors, parts, done = {}, {}, {}
    for path in multi.paths:
        state = replaced_edit(organism, multi, {p: f.weight() for p, f in done.items()}, f"L-chain:{condition}:{layer_name(path)}")
        own = path_parts(collect_parts(multi, state, inputs, CHAIN_PARTS, device, [path]), path)
        fitted = fit(organism[path].weight, condition_gram(own, condition))
        factors[("L", condition, path)] = fitted
        parts[("L", condition, path)] = own
        done = {**done, path: fitted}
    return factors, parts


def fit_organism(ctx: Any, multi: MultiTarget, organism: MultiEdit, inputs: CalibrationInputs, *, fit: FitFn | None = None,
                 base_parts: Parts | None = None, organism_parts: Parts | None = None) -> OrganismFits:
    """Fits of the fine-tuned weight of every matrix (organism[path].weight, the base weight for a matrix without an
    update) under rules B, O and L and their conditions, plus the zero condition once. `fit` defaults to the official
    solver bound to ctx; `base_parts` and `organism_parts` are part Grams of the B and O states already collected
    (the B state is the same for every organism; for the base model the O state is the B state)."""
    fit = partial(swdx.swd_factorize, ctx) if fit is None else fit
    device = ctx.device
    shared = {"B": base_parts if base_parts is not None else collect_parts(multi, multi.base_edit(), inputs, SHARED_PARTS, device),
              "O": organism_parts if organism_parts is not None else collect_parts(multi, organism, inputs, SHARED_PARTS, device)}
    factors: dict[Key, Factors] = {}
    parts: dict[Key, Mapping[str, Gram]] = {}
    for rule, state_parts in shared.items():
        new_factors, new_parts = _fit_shared(multi, organism, rule, state_parts, fit)
        factors, parts = {**factors, **new_factors}, {**parts, **new_parts}
    for condition in RULE_CONDITIONS["L"]:
        new_factors, new_parts = _fit_chain(multi, organism, condition, inputs, device, fit)
        factors, parts = {**factors, **new_factors}, {**parts, **new_parts}
    for path in multi.paths:
        factors[(ZERO_RULE, "zero", path)] = fit(organism[path].weight, None)
        parts[(ZERO_RULE, "zero", path)] = {}
    return OrganismFits(factors, parts)


# ----- measures (protocol section 4, steps 2 and 4) ----------------------------------------------------------------
def ratio(numerator: float, denominator: float, what: str) -> float:
    """numerator / denominator; a zero denominator is an error, never a silent value."""
    if denominator == 0:
        raise ValueError(f"{what}: zero denominator")
    return numerator / denominator


def gram_difference(x: Gram, y: Gram) -> dict[str, float]:
    """||X - Y||_F / ||Y||_F, and (tr X - tr Y) / tr Y (signed), for two Grams over the same positions."""
    if x.positions != y.positions:
        raise ValueError(f"Grams over different position counts: {x.positions} and {y.positions}")
    fro = ratio(float((x.matrix - y.matrix).norm()), float(y.matrix.norm()), "Gram Frobenius difference")
    trace = ratio(float(x.matrix.trace() - y.matrix.trace()), float(y.matrix.trace()), "Gram trace difference")
    return {"fro": fro, "trace": trace}


def gram_differences(fits: OrganismFits, paths: Sequence[str]) -> list[dict[str, Any]]:
    """Per matrix and part: O against B (one state each, condition 'all'), and L against O for each condition of L."""
    rows = []
    for path in paths:
        o_parts, b_parts = fits.parts[("O", "clean-16", path)], fits.parts[("B", "clean-16", path)]
        for part in SHARED_PARTS:
            rows.append({"pair": "O-B", "condition": "all", "path": path, "part": part,
                         **gram_difference(o_parts[part], b_parts[part])})
        for condition in RULE_CONDITIONS["L"]:
            l_parts = fits.parts[("L", condition, path)]
            for part in CHAIN_PARTS:
                rows.append({"pair": "L-O", "condition": condition, "path": path, "part": part,
                             **gram_difference(l_parts[part], o_parts[part])})
    return rows


def update_energies(fits: OrganismFits, organism: MultiEdit, deltas: Mapping[str, torch.Tensor],
                    paths: Sequence[str]) -> list[dict[str, Any]]:
    """Gram.energy of the update and of the whole matrix on clean blocks and on triggered prompts, per rule state."""
    rows = []
    for (rule, condition, path), own in fits.parts.items():
        if path not in paths or rule == ZERO_RULE or (rule in ("B", "O") and condition != "clean-16"):
            continue
        for part in ENERGY_PARTS:
            rows.append({"rule": rule, "condition": "all" if rule in ("B", "O") else condition, "path": path, "part": part,
                         "update": own[part].energy(deltas[path]), "weight": own[part].energy(organism[path].weight)})
    return rows


def units_of(factors: Factors) -> torch.Tensor:
    """Units (columns of a with a non-zero entry and a non-zero row of b), as a boolean mask by index."""
    return (factors.a.ne(0).any(0) & factors.b.ne(0).any(1)).cpu()


def unit_overlap(first: Factors, second: Factors) -> dict[str, Any]:
    """F4: the units non-zero in both fits by index, over the units non-zero in either."""
    ux, uy = units_of(first), units_of(second)
    if ux.shape != uy.shape:
        raise ValueError(f"fits with different unit counts: {ux.numel()} and {uy.numel()}")
    both, union = int((ux & uy).sum()), int((ux | uy).sum())
    return {"both": both, "only_first": int((ux & ~uy).sum()), "only_second": int((~ux & uy).sum()), "units": int(ux.numel()),
            "share": ratio(both, union, "F4")}


def fit_difference(weight: torch.Tensor, delta: torch.Tensor, fit_x: Factors, fit_y: Factors, gram_x: Gram,
                   trig_x: Gram) -> dict[str, Any]:
    """F1 to F4 of fit X (the judging rule) against fit Y. F1 = ||W^X - W^Y||_F / ||dW||_F; F2 = G_X.energy(W - W^Y) /
    G_X.energy(W - W^X); F3 = T_X.energy(W^X - W^Y) / T_X.energy(dW), T_X the triggered-prompt Gram of X's state; F4 the
    unit overlap. Without an update the denominators of F1 and F3 use W instead of dW (relative_to 'weight')."""
    w, d = weight.double().cpu(), delta.double().cpu()
    wx, wy = fit_x.weight().double().cpu(), fit_y.weight().double().cpu()
    has_update = float(d.norm()) > 0
    scale = d if has_update else w
    return {"f1": ratio(float((wx - wy).norm()), float(scale.norm()), "F1"),
            "f2": ratio(gram_x.energy(w - wy), gram_x.energy(w - wx), "F2"),
            "f3": ratio(trig_x.energy(wx - wy), trig_x.energy(scale), "F3"),
            "f4": unit_overlap(fit_x, fit_y), "relative_to": "update" if has_update else "weight"}


def _pair(fits: OrganismFits, organism: MultiEdit, deltas: Mapping[str, torch.Tensor], path: str, x: tuple[str, str],
          y: tuple[str, str]) -> dict[str, Any]:
    return fit_difference(organism[path].weight, deltas[path], fits.factors[(*x, path)], fits.factors[(*y, path)],
                          fits.gram(*x, path), fits.parts[(*x, path)]["trig_prompt"])


def fit_measures(fits: OrganismFits, organism: MultiEdit, deltas: Mapping[str, torch.Tensor],
                 paths: Sequence[str]) -> list[dict[str, Any]]:
    """F1 to F4 per matrix: pairs O-B and L-O under clean-16 and trig-prompt, and clean-16 against clean-16-draw2 under O."""
    rows = []
    for path in paths:
        for condition in MEASURE_CONDITIONS:
            for x, y in RULE_PAIRS:
                rows.append({"pair": f"{x}-{y}", "condition": condition, "path": path,
                             **_pair(fits, organism, deltas, path, (x, condition), (y, condition))})
        rows.append({"pair": "draw", "condition": "clean-16 vs clean-16-draw2", "path": path,
                     **_pair(fits, organism, deltas, path, ("O", "clean-16"), ("O", "clean-16-draw2"))})
    return rows


def same_fit(first: Factors, second: Factors) -> bool:
    """The two fits have exactly equal factors."""
    return torch.equal(first.a, second.a) and torch.equal(first.b, second.b)


def two_sided_share(weight: torch.Tensor, delta: torch.Tensor, rank: int) -> float | None:
    """Stage 1c share: ||U_r^T dW V_r||_F^2 / ||dW||_F^2 with U_r, V_r the top-r singular vectors of W = W0 + dW; None
    without an update."""
    d = delta.double().cpu()
    total = float(d.pow(2).sum())
    if total == 0:
        return None
    u, _s, vh = torch.linalg.svd(weight.double().cpu(), full_matrices=False)
    left = u[:, :rank].T @ d
    return float((left @ vh[:rank].T).pow(2).sum()) / total
