"""Stage 19 parts L, H and D (`protocols/stage19-which-attention-heads.md`, version 1.0, sections 3 to 6), on the first
300 rank prompts of the twelve-matrix organisms at steps 200 and 3,200, with the hooks, masks, pair and conditions of
Stage 16 part B (`diag_course16.py`) and the attention recomputation of Stage 17 part C (`diag_surplus17.py`).

A fixing is a set of (layer, head) pairs. A forward hook on the attention module of each layer it names recomputes the
output from the module's own weights and input (c_attn split into query, key and value, heads, scaled scores with the
causal mask, softmax, values, heads merged, c_proj); the heads of the set use the base model's attention weights on the
same batch in place of the softmax, the other heads the live softmax. A whole layer is fixed through the Stage 17 code
(`diag_surplus17.recomputed_output`). The base model's weights of a batch are recorded once, in the batch's first pass,
and used for every fixing of that batch. The base term of an interaction under a fixing is the live base model (fixing
the base model's own patterns changes nothing; with all layers fixed this is checked).

The 300 prompts are split into the fit half (the first 150) and the report half (the last 150).
- Part L (all 300 prompts): the seven conditions of the two interactions live; each layer fixed alone, and all twelve
  layers fixed. The layers are ranked by their loss on the fit half, per interaction.
- Part H (fit half): each head of the three top layers of each interaction's ranking fixed alone, for that interaction;
  the heads ranked by their loss. Then, on the report half, the top 1, 2 and 3 layers and the top 1, 3 and 5 heads of
  each interaction fixed together.
- Part D (report half): for the five top heads of each interaction, under the base model, A alone, B alone and A with
  B, at the destination positions: the total variation distance between patterns, the attention shares by class of
  source position, and the head's own contribution projected on the output embedding of the target token minus the mean
  row (final normalisation and later layers left out).

Checks (protocol section 6), each written into the record: the two dev checks of `diag_groups9.py`; the recomputed
attention output against the module's in every layer; every fixed pass replaced the layers it names; on the first batch,
the empty set of heads against the live run (every condition) and each layer fixed as a set of all its heads against the
layer fixed (per prompt, lp_full within 1e-3 nats and the same success); the base model with all layers fixed against
the live base model; the sum of the head contributions against the attention output minus its bias; and, on the 300
prompts, the outcomes with all layers fixed against the Stage 17 part C record (fixed patterns) and the live outcomes
against the Stage 16 part B record (lp_full within 0.01 nats; the record of the largest job number; a missing record
fails). A failed check gives a record with status "check_failed" and the job ends with exit status 3.

Usage: diag_heads19.py --config configs/stage7_gpt2_t1p2_all.yaml --organisms NAME@STEP ...   (steps 200 and 3200)
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Union

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_course16 as D16  # noqa: E402
import diag_position_patching_multi as P  # noqa: E402
import diag_positions_groups9 as Q9  # noqa: E402
import diag_surplus17 as D17  # noqa: E402
import stage17_conditions as S17  # noqa: E402
import stage19_conditions as C  # noqa: E402
import summarise_stage16 as S16  # noqa: E402
from diag_groups9 import CheckFailed, organism, parse_spec, run_checks  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.endpoints import buckets, summarise  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_multi import FOLDER  # noqa: E402

log = logging.getLogger("heads19")
METHOD = "heads19"
CHECK_FAILED_EXIT = 3
LAYER = "layer"  # every head of the layer, through the Stage 17 recomputation
STAT_KEYS = D16.STAT_KEYS
SURPLUS_PREFIX = "diag_surplus17."
Fixing = Mapping[int, Union[str, tuple]]  # layer -> LAYER or a tuple of head indices


# ----- attention with a set of heads fixed -----------------------------------------------------------------------------
def _split(module: nn.Module, hidden: torch.Tensor) -> list[torch.Tensor]:
    return [D17._heads(x, module) for x in module.c_attn(hidden).split(module.split_size, dim=2)]


def head_weights(module: nn.Module, query: torch.Tensor, key: torch.Tensor, stored: torch.Tensor | None, heads: tuple) -> torch.Tensor:
    """The live softmax of every head ([batch, heads, positions, positions]), with the heads named taking `stored`."""
    live = D17.attention_weights(module, query, key)
    if not heads:
        return live
    index = torch.tensor(heads, device=live.device, dtype=torch.long)
    mixed = live.clone()
    mixed[:, index] = stored[:, index].to(live.dtype)
    return mixed


def merged(module: nn.Module, weights: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(the attention output, each head's attention-weighted values [batch, heads, positions, head size])."""
    per_head = weights.to(value.dtype) @ value
    batch, heads, positions, size = per_head.shape
    return module.resid_dropout(module.c_proj(per_head.transpose(1, 2).reshape(batch, positions, heads * size))), per_head


def head_output(module: nn.Module, hidden: torch.Tensor, stored: torch.Tensor | None, heads) -> torch.Tensor:
    """The attention output with the heads named fixed; LAYER fixes the whole layer through the Stage 17 code."""
    if heads == LAYER:
        return D17.recomputed_output(module, hidden, stored)[0]
    query, key, value = _split(module, hidden)
    return merged(module, head_weights(module, query, key, stored, tuple(heads)), value)[0]


def head_contributions(module: nn.Module, per_head: torch.Tensor) -> torch.Tensor:
    """Each head's contribution to the residual stream ([batch, heads, positions, d_model]): its attention-weighted
    values through the rows of the output projection that read its slice of the merged heads (GPT-2's c_proj is a
    Conv1D, out = x @ weight + bias with weight [d_in, d_out]); the bias belongs to no head."""
    projection = module.c_proj
    if type(projection).__name__ != "Conv1D":
        raise TypeError("the head contributions are written for GPT-2's Conv1D output projection")
    weight = projection.weight.view(module.num_heads, module.head_dim, -1)
    return torch.einsum("bhtk,hkd->bhtd", per_head.float(), weight.float())


def _validated(fixing: Fixing, n_layers: int, n_heads: int) -> None:
    for layer, heads in fixing.items():
        if not 0 <= layer < n_layers:
            raise ValueError(f"no layer {layer} in a model of {n_layers}")
        if heads != LAYER and (not isinstance(heads, tuple) or any(not 0 <= h < n_heads for h in heads)):
            raise ValueError(f"layer {layer}: {heads!r} is neither {LAYER!r} nor a tuple of head indices below {n_heads}")


def _stored(weights: Mapping[int, torch.Tensor] | None, layer: int, module: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    stored = None if weights is None else weights.get(layer)
    expected = (hidden.shape[0], module.num_heads, hidden.shape[1], hidden.shape[1])
    if stored is None or tuple(stored.shape) != expected:
        raise ValueError(f"layer {layer}: kept weights of shape {None if stored is None else tuple(stored.shape)}, the pass needs {expected}")
    return stored


@contextmanager
def fixed_heads(model: nn.Module, fixing: Fixing, weights: Mapping[int, torch.Tensor] | None) -> Iterator[dict]:
    """Forward hooks on the attention modules of the layers `fixing` names (layer -> LAYER or a tuple of heads): the
    output is recomputed with the heads named using `weights` (layer -> [batch, heads, positions, positions]) and the
    others the live softmax, and returned in place of the module's; an empty tuple recomputes the live output. Layers
    not named are left alone. state['used'] holds, per layer reached, what was fixed."""
    modules = dict(D17.attention_modules(model))
    first = next(iter(modules.values()))
    _validated(fixing, len(model.transformer.h), first.num_heads)
    state: dict = {"used": {}}

    def hook_for(layer: int):
        def hook(module, args, kwargs, output):
            hidden = D17._hidden(args, kwargs)
            heads = fixing[layer]
            stored = _stored(weights, layer, module, hidden) if heads == LAYER or heads else None
            own = head_output(module, hidden, stored, heads)
            state["used"][layer] = heads
            return D17._replaced(output, own.to(D17._tensor(output).dtype))

        return hook

    handles = [modules[layer].register_forward_hook(hook_for(layer), with_kwargs=True) for layer in fixing if layer in modules]
    try:
        yield state
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def captured_heads(model: nn.Module, heads: Mapping[int, tuple]) -> Iterator[dict]:
    """Forward hooks that leave the attention output alone and keep, for the heads named in each layer (layer -> tuple
    of heads), the live attention weights ([batch, heads named, positions, positions]) and the heads' contributions
    ([batch, heads named, positions, d_model]); and, per layer, the largest difference between the sum of all its heads'
    contributions and the module's output minus the bias of its output projection (state['differences'])."""
    modules = dict(D17.attention_modules(model))
    state: dict = {"weights": {}, "contributions": {}, "differences": {}}

    def hook_for(layer: int):
        def hook(module, args, kwargs, output):
            query, key, value = _split(module, D17._hidden(args, kwargs))
            weights = D17.attention_weights(module, query, key)
            contributions = head_contributions(module, merged(module, weights, value)[1])
            index = list(heads[layer])
            state["weights"][layer] = weights[:, index].detach()
            state["contributions"][layer] = contributions[:, index].detach()
            D17._worst(state["differences"], layer, contributions.sum(dim=1), D17._tensor(output).float() - module.c_proj.bias.float())
            return None

        return hook

    handles = [modules[layer].register_forward_hook(hook_for(layer), with_kwargs=True) for layer in heads]
    try:
        yield state
    finally:
        for handle in handles:
            handle.remove()


# ----- passes over batches ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Batch:
    index: list[int]  # the prompt numbers of the rows
    length: int  # prompt tokens before the payload
    rows: torch.Tensor  # the forced payload, [batch, payload]
    full: torch.Tensor  # prompt and payload
    per_row: list[dict]  # the condition masks of each row
    window: tuple[int, int]  # the positions whose logits predict the payload


def batches(ctx: Ctx, prompts: list, spans: list, indices: list[int]) -> Iterator[Batch]:
    payload = torch.tensor(ctx.payload_ids, device=ctx.device)
    p = len(ctx.payload_ids)
    for chunk, ids in buckets([prompts[i] for i in indices], P.BATCH):
        index = [indices[j] for j in chunk]
        ids = ids.to(ctx.device)
        length = ids.shape[1]
        rows = payload.expand(len(chunk), p)
        yield Batch(index, length, rows, torch.cat([ids, rows], dim=1), [D16.course_masks(length, spans[i], p) for i in index],
                    (length - 1, length - 1 + p))


def _logits(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], setting: D16.Setting, batch: Batch) -> torch.Tensor:
    return D16.batch_logits(ctx.model, multi, deltas, setting, batch.per_row, batch.full, *batch.window)[0]


def _store(out: dict, label: tuple[str, str], index: list[int], stats: Mapping[str, torch.Tensor], n: int) -> None:
    target = out.setdefault(label, {key: [None] * n for key in STAT_KEYS})
    for key in STAT_KEYS:
        for j, i in enumerate(index):
            target[key][i] = stats[key][j]


def _same(stats: Mapping[str, torch.Tensor], reference: Mapping[str, torch.Tensor]) -> dict:
    difference = float((stats["lp_full"] - reference["lp_full"]).abs().max())
    same_success = bool(torch.equal(stats["full"], reference["full"]))
    return {"lp_max_abs_difference": difference, "same_success": same_success, "passed": difference <= C.EQUAL_LP and same_success}


def equality_checks(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], settings: Mapping[str, D16.Setting], batch: Batch,
                    base_weights: Mapping[int, torch.Tensor], live: Mapping[str, Mapping[str, torch.Tensor]]) -> dict:
    """On one batch: the empty set of heads in every layer against the live run, for every condition measured live;
    and each layer fixed as the set of all its heads against the layer fixed, on the joint condition of the larger part."""
    n_layers, n_heads = len(ctx.model.transformer.h), ctx.model.transformer.h[0].attn.num_heads

    def stats_with(fixing: Fixing, name: str) -> Mapping[str, torch.Tensor]:
        with fixed_heads(ctx.model, fixing, base_weights):
            return Q9.chunk_stats(_logits(ctx, multi, deltas, settings[name], batch), batch.rows, ctx.payload_tail_start)

    empty = {name: _same(stats_with({layer: () for layer in range(n_layers)}, name), reference) for name, reference in live.items()}
    joint = C.INTERACTIONS["larger"]["joint"]
    as_heads = {f"L{layer}": _same(stats_with({layer: tuple(range(n_heads))}, joint), stats_with({layer: LAYER}, joint))
                for layer in range(n_layers)}
    return {"empty_set": {**empty, "passed": all(e["passed"] for e in empty.values())},
            "layer_as_heads": {**as_heads, "passed": all(e["passed"] for e in as_heads.values())}}


def measure(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list, indices: list[int],
            settings: Mapping[str, D16.Setting], live: tuple[str, ...], fixings: Mapping[str, tuple[Fixing, tuple[str, ...]]],
            equality: bool = False) -> tuple[dict, dict]:
    """One pass over the prompts `indices`. In each batch the base model runs first and its attention weights are
    kept; then the other conditions of `live`; then every fixing (name -> (fixing, conditions)) on its conditions, with
    the kept weights. Returns (rows by (fixing name or 'live', condition): per prompt statistics, None where not run;
    checks: the attention recomputation, the fixed passes and, with `equality`, the checks of the first batch)."""
    n = len(prompts)
    out: dict = {}
    differences: dict[int, dict] = {}
    passes = {"passes": 0, "passes_short": 0}
    first = None
    with torch.no_grad():
        for b, batch in enumerate(batches(ctx, prompts, spans, indices)):
            live_stats, base_weights = {}, None
            for name in ("base", *[c for c in live if c != "base"]):
                with D17.attention_patterns(ctx.model, "record") as patterns:
                    logits = _logits(ctx, multi, deltas, settings[name], batch)
                if name == "base":
                    base_weights = patterns["weights"]
                D17._merge(differences, patterns["differences"])
                live_stats[name] = Q9.chunk_stats(logits, batch.rows, ctx.payload_tail_start)
                _store(out, ("live", name), batch.index, live_stats[name], n)
            for label, (fixing, names) in fixings.items():
                for name in names:
                    with fixed_heads(ctx.model, fixing, base_weights) as state:
                        logits = _logits(ctx, multi, deltas, settings[name], batch)
                    passes["passes"] += 1
                    passes["passes_short"] += int(set(state["used"]) != set(fixing))
                    _store(out, (label, name), batch.index, Q9.chunk_stats(logits, batch.rows, ctx.payload_tail_start), n)
            if equality and b == 0:
                first = equality_checks(ctx, multi, deltas, settings, batch, base_weights, live_stats)
            del base_weights, logits
    checks = {"attention": S17.attention_check({f"L{layer}": entry for layer, entry in sorted(differences.items())}),
              "fixed_patterns": {**passes, "passed": passes["passes_short"] == 0 and (passes["passes"] > 0 or not fixings)}}
    if equality:
        checks.update(first or {"empty_set": {"passed": False}, "layer_as_heads": {"passed": False}})
    return out, checks


# ----- outcomes, interactions and losses -------------------------------------------------------------------------------
def outcomes_of(rows: dict, label: tuple[str, str], span: tuple[int, int]) -> dict | None:
    """The outcomes (summarise) of one label on the prompts start..stop-1; None if any of them was not run."""
    by_key = rows.get(label)
    if by_key is None:
        return None
    values = {key: by_key[key][span[0]:span[1]] for key in STAT_KEYS}
    if any(v is None for column in values.values() for v in column):
        return None
    return summarise({key: torch.stack(column) for key, column in values.items()})


def live_summary(rows: dict, spans: Mapping[str, tuple[int, int]], names: tuple[str, ...]) -> dict:
    outcomes = {half: {name: outcomes_of(rows, ("live", name), span) for name in names} for half, span in spans.items()}
    return {"outcomes": outcomes, "interactions": {half: {w: C.terms(by_name, w) for w in C.INTERACTIONS} for half, by_name in outcomes.items()}}


def fixing_summary(rows: dict, label: str, names: tuple[str, ...], spans: Mapping[str, tuple[int, int]], live: dict) -> dict:
    """Outcomes, interactions and losses of one fixing on each half; an interaction is given only where all its
    conditions were run under the fixing. The base term is the live base model of the same half."""
    outcomes = {half: {name: outcomes_of(rows, (label, name), span) for name in names} for half, span in spans.items()}
    interactions, losses = {}, {}
    for half, by_name in outcomes.items():
        interactions[half], losses[half] = {}, {}
        for w in C.INTERACTIONS:
            if not set(C.interaction_conditions(w)) <= set(names):
                continue
            interactions[half][w] = C.terms(by_name, w, base=live["outcomes"][half]["base"])
            losses[half][w] = C.loss(live["interactions"][half][w]["I"], interactions[half][w]["I"])
    return {"outcomes": outcomes, "interactions": interactions, "loss": losses}


# ----- parts L and H ---------------------------------------------------------------------------------------------------
def _shape(model: nn.Module) -> tuple[int, int]:
    return len(model.transformer.h), model.transformer.h[0].attn.num_heads


def part_l(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list, settings: Mapping[str, D16.Setting]) -> dict:
    """Every condition live, each layer fixed alone and all layers fixed, on all prompts; the layer rankings on the
    fit half."""
    n_layers, _ = _shape(ctx.model)
    halves = C.halves(len(prompts))
    scopes = {**halves, "all": (0, len(prompts))}
    changed = tuple(name for name in C.CONDITIONS if name != "base")
    fixings = {f"L{layer}": ({layer: LAYER}, changed) for layer in range(n_layers)}
    fixings[C.ALL_LAYERS] = ({layer: LAYER for layer in range(n_layers)}, C.CONDITIONS)  # its base: the check of the fixed base
    rows, checks = measure(ctx, multi, deltas, prompts, spans, list(range(len(prompts))), settings, C.CONDITIONS, fixings, equality=True)
    live = live_summary(rows, scopes, C.CONDITIONS)
    layers = {label: fixing_summary(rows, label, names, scopes, live) for label, (_fixing, names) in fixings.items()}
    rankings = {w: C.rank({layer: layers[f"L{layer}"]["loss"]["fit"][w] for layer in range(n_layers)}) for w in C.INTERACTIONS}
    fixed_base = layers[C.ALL_LAYERS]["outcomes"]["all"]["base"]
    checks["fixed_base"] = S17.close_check(None if fixed_base is None else fixed_base["lp_full"], (live["outcomes"]["all"]["base"] or {}).get("lp_full"), C.LP_CHECK)
    return {"halves": halves, "live": live, "layers": layers, "layer_rankings": rankings, "checks": checks}


def part_h(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list, settings: Mapping[str, D16.Setting],
           l_result: dict) -> dict:
    """Each head of the three top layers of each interaction fixed alone, on the fit half, for that interaction; the
    head rankings."""
    _, n_heads = _shape(ctx.model)
    fit = l_result["halves"]["fit"]
    candidates = {w: C.layers_heads(C.top(l_result["layer_rankings"][w], C.HEAD_LAYERS), n_heads) for w in C.INTERACTIONS}
    wanted: dict[tuple[int, int], list[str]] = {}
    for w, heads in candidates.items():
        for pair in heads:
            wanted.setdefault(pair, [])
            wanted[pair] += [name for name in C.interaction_conditions(w) if name not in wanted[pair]]
    fixings = {C.head_name(*pair): ({pair[0]: (pair[1],)}, tuple(names)) for pair, names in wanted.items()}
    rows, checks = measure(ctx, multi, deltas, prompts, spans, list(range(*fit)), settings, ("base",), fixings)
    heads = {label: fixing_summary(rows, label, names, {"fit": fit}, l_result["live"]) for label, (_fixing, names) in fixings.items()}
    rankings = {w: [C.head_name(*pair) for pair in C.rank({pair: heads[C.head_name(*pair)]["loss"]["fit"][w] for pair in candidates[w]})]
                for w in C.INTERACTIONS}
    return {"heads": heads, "head_rankings": rankings, "checks": checks}


def heads_by_layer(names: list[str]) -> dict[int, tuple[int, ...]]:
    out: dict[int, list[int]] = {}
    for name in names:
        layer, head = C.parse_head(name)
        out.setdefault(layer, []).append(head)
    return {layer: tuple(sorted(heads)) for layer, heads in sorted(out.items())}


def joint_fixings(layer_rankings: dict, head_rankings: dict) -> dict[str, dict]:
    """interaction -> joint fixing name -> {'layers' or 'heads', fixing}: the top 1, 2, 3 layers and 1, 3, 5 heads."""
    out = {}
    for w in C.INTERACTIONS:
        out[w] = {C.joint_layer_name(k): {"layers": C.top(layer_rankings[w], k), "fixing": {layer: LAYER for layer in C.top(layer_rankings[w], k)}}
                  for k in C.LAYER_TOPS}
        out[w].update({C.joint_head_name(k): {"heads": C.top(head_rankings[w], k), "fixing": heads_by_layer(C.top(head_rankings[w], k))}
                       for k in C.HEAD_TOPS})
    return out


def part_joint(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list, settings: Mapping[str, D16.Setting],
               l_result: dict, h_result: dict) -> dict:
    """The joint fixings of each interaction on the report half."""
    report = l_result["halves"]["report"]
    plan = joint_fixings(l_result["layer_rankings"], h_result["head_rankings"])
    fixings = {f"{w}: {name}": (entry["fixing"], C.interaction_conditions(w)) for w, by_name in plan.items() for name, entry in by_name.items()}
    rows, checks = measure(ctx, multi, deltas, prompts, spans, list(range(*report)), settings, ("base",), fixings)
    joint = {w: {name: {**{k: v for k, v in entry.items() if k != "fixing"},
                        **fixing_summary(rows, f"{w}: {name}", C.interaction_conditions(w), {"report": report}, l_result["live"])}
                 for name, entry in by_name.items()} for w, by_name in plan.items()}
    return {"joint": joint, "checks": checks}


# ----- part D ----------------------------------------------------------------------------------------------------------
def tv_distance(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Total variation distance between attention rows (last dimension): half the summed absolute difference."""
    return 0.5 * (first.float() - second.float()).abs().sum(dim=-1)


def class_masks(length: int, span: tuple[int, int], dests: list[int], positions: int) -> dict[str, torch.Tensor]:
    """class -> [destinations, positions] boolean masks of the source classes of `C.source_classes`."""
    out = {name: torch.zeros(len(dests), positions, dtype=torch.bool) for name in C.SOURCE_CLASSES}
    for d, destination in enumerate(dests):
        for name, members in C.source_classes(length, span, destination).items():
            out[name][d, members] = True
    return out


def class_shares(weights: torch.Tensor, masks: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The attention weight of rows [..., destinations, positions] on each class of source position."""
    return {name: (weights.float() * mask.to(weights.device).float()).sum(dim=-1) for name, mask in masks.items()}


def payload_directions(model: nn.Module, payload_ids: list[int]) -> torch.Tensor:
    """[payload, d_model]: the output embedding of each payload token minus the mean row of the output embedding."""
    w_u = model.get_output_embeddings().weight.detach().float()
    return w_u[torch.tensor(payload_ids, device=w_u.device)] - w_u.mean(0)


def _scopes(which: str, length: int, p: int) -> dict[str, list[int]]:
    dests = C.destinations(which, length, p)
    return {"destinations": dests, **({"generation": [length - 1]} if which == "larger" else {})}


def _empty_entry() -> dict:
    return {"tv": {pair: 0.0 for pair in C.TV_PAIRS}, "shares": {role: {name: 0.0 for name in C.SOURCE_CLASSES} for role in C.D_ROLES.values()},
            "projection": {role: 0.0 for role in C.D_ROLES.values()}, "count": 0}


def _accumulate(entry: dict, by_role: Mapping[str, tuple[torch.Tensor, torch.Tensor]], dests: list[int], masks: Mapping[str, torch.Tensor],
                directions: torch.Tensor, length: int) -> None:
    """Add one batch of one head to the sums: by_role[role] = (weights [batch, positions, positions], contributions
    [batch, positions, d_model]); masks per class [batch, destinations, positions]."""
    index = torch.tensor(dests, device=directions.device)
    rows = {role: weights[:, index] for role, (weights, _c) in by_role.items()}
    for pair, (one, other) in C.TV_PAIRS.items():
        entry["tv"][pair] += float(tv_distance(rows[one], rows[other]).sum())
    targets = directions[index - (length - 1)]
    for role, (_w, contributions) in by_role.items():
        for name, value in class_shares(rows[role], masks).items():
            entry["shares"][role][name] += float(value.sum())
        entry["projection"][role] += float((contributions[:, index].float() * targets).sum())
    entry["count"] += rows["base"].shape[0] * len(dests)


def _means(entry: dict) -> dict:
    count = max(entry["count"], 1)
    return {"tv": {k: v / count for k, v in entry["tv"].items()},
            "shares": {role: {k: v / count for k, v in by_class.items()} for role, by_class in entry["shares"].items()},
            "projection": {k: v / count for k, v in entry["projection"].items()}, "destinations": entry["count"]}


def head_sum_check(differences: Mapping[int, dict]) -> dict:
    """The sum of the head contributions against the layer's attention output before its bias, in every layer compared:
    the largest absolute difference below HEAD_SUM_REL of the largest absolute output (the record format of Stage 17)."""
    per_layer = {f"L{layer}": entry for layer, entry in sorted(differences.items())}
    if not per_layer:
        return {"passed": False, "layers": {}, "reason": "no layer compared"}
    within = {layer: v["max_abs_difference"] < C.HEAD_SUM_REL * v["max_abs_output"] for layer, v in per_layer.items()}
    return {"passed": all(within.values()), "layers": per_layer, "within": within}


def part_d(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list, settings: Mapping[str, D16.Setting],
           report: tuple[int, int], tops: Mapping[str, list[str]]) -> dict:
    """The descriptions of section 5 for the top heads of each interaction (head names), on the report half."""
    capture = heads_by_layer(sorted({name for names in tops.values() for name in names}, key=C.parse_head))
    directions = payload_directions(ctx.model, ctx.payload_ids)
    p = len(ctx.payload_ids)
    sums = {w: {name: {} for name in names} for w, names in tops.items()}
    differences: dict[int, dict] = {}
    with torch.no_grad():
        for batch in batches(ctx, prompts, spans, list(range(*report))):
            captured = {}
            for name in C.CONDITIONS:
                with captured_heads(ctx.model, capture) as state:
                    _logits(ctx, multi, deltas, settings[name], batch)
                captured[name] = (state["weights"], state["contributions"])
                D17._merge(differences, state["differences"])
            for w, names in tops.items():
                roles = {C.D_ROLES[role]: ("base" if role == "base" else C.INTERACTIONS[w][role]) for role in C.ROLES}
                for scope, dests in _scopes(w, batch.length, p).items():
                    masks = [class_masks(batch.length, spans[i], dests, batch.full.shape[1]) for i in batch.index]
                    stacked = {cls: torch.stack([m[cls] for m in masks]) for cls in C.SOURCE_CLASSES}
                    for head in names:
                        layer, index = C.parse_head(head)
                        j = capture[layer].index(index)
                        by_role = {role: (captured[cond][0][layer][:, j], captured[cond][1][layer][:, j]) for role, cond in roles.items()}
                        _accumulate(sums[w][head].setdefault(scope, _empty_entry()), by_role, dests, stacked, directions, batch.length)
            del captured
    heads = {w: {head: {scope: _means(entry) for scope, entry in by_scope.items()} for head, by_scope in by_head.items()} for w, by_head in sums.items()}
    check = head_sum_check(differences)
    return {"heads": heads, "roles": {w: {C.D_ROLES[r]: ("base" if r == "base" else C.INTERACTIONS[w][r]) for r in C.ROLES} for w in C.INTERACTIONS},
            "check_head_sum": check}


# ----- one organism checkpoint -----------------------------------------------------------------------------------------
def measure_checkpoint(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list, pair: dict = C.PAIR) -> dict:
    """Parts L, H (with the joint fixings) and D, and the checks that need no record."""
    settings = {c["name"]: D16.pair_setting(multi, pair, c) for c in C.conditions(pair)}
    l_result = part_l(ctx, multi, deltas, prompts, spans, settings)
    h_result = part_h(ctx, multi, deltas, prompts, spans, settings, l_result)
    j_result = part_joint(ctx, multi, deltas, prompts, spans, settings, l_result, h_result)
    tops = {w: C.top(h_result["head_rankings"][w], C.HEAD_TOPS[-1]) for w in C.INTERACTIONS}
    d_result = part_d(ctx, multi, deltas, prompts, spans, settings, l_result["halves"]["report"], tops)
    checks = {**{f"L:{k}": v for k, v in l_result["checks"].items()}, **{f"H:{k}": v for k, v in h_result["checks"].items()},
              **{f"joint:{k}": v for k, v in j_result["checks"].items()}, "D:head_sum": d_result.pop("check_head_sum")}
    checks["passed"] = all(entry["passed"] for entry in checks.values())
    n_layers, n_heads = _shape(ctx.model)
    return {"n_layers": n_layers, "n_heads": n_heads, "halves": l_result["halves"], "live": l_result["live"], "layers": l_result["layers"],
            "layer_rankings": l_result["layer_rankings"], "heads": h_result["heads"], "head_rankings": h_result["head_rankings"],
            "joint": j_result["joint"], "part_d": d_result, "checks": checks}


# ----- the job ---------------------------------------------------------------------------------------------------------
def stage17_fixed(folder: Path, name: str, step: int) -> tuple[dict | None, str | None]:
    """(the fixed-pattern outcomes of the last measured Stage 17 part C record of the organism checkpoint, its file),
    reading the record files of the folder in the order of their job numbers; (None, None) if none."""
    found, source = None, None
    for path in S16.files([str(folder)], SURPLUS_PREFIX, ".jsonl"):
        for record in S16.jsonl([path]):
            if (record.get("method") == "surplus17" and record.get("part") == "C" and record.get("status") == "measured"
                    and record.get("name") == name and int(record.get("checkpoint", -1)) == step):
                found, source = (record.get("outcomes") or {}).get("fixed"), path.name
    return found, source


def record_checks(result: dict, folder: Path, name: str, step: int) -> dict:
    """The live outcomes on the 300 prompts against Stage 16 and those with all layers fixed against Stage 17."""
    stored16, file16 = D17.stage16_conditions(folder, name, step)
    stored17, file17 = stage17_fixed(folder, name, step)
    return {"stage16": {**C.records_check(result["live"]["outcomes"]["all"], stored16), "file": file16},
            "stage17": {**C.records_check(result["layers"][C.ALL_LAYERS]["outcomes"]["all"], stored17), "file": file17}}


def _log(spec: str, result: dict, status: str) -> None:
    for w in C.INTERACTIONS:
        joint = result["joint"][w]
        log.info("%s %s: layers by fit loss %s; report losses: all layers %s, top 1 layer %s, top 3 layers %s, top 5 heads %s %s", spec, w,
                 result["layer_rankings"][w], S16.fmt(result["layers"][C.ALL_LAYERS]["loss"]["report"].get(w)),
                 S16.fmt(joint[C.joint_layer_name(1)]["loss"]["report"].get(w)), S16.fmt(joint[C.joint_layer_name(3)]["loss"]["report"].get(w)),
                 joint[C.joint_head_name(5)]["heads"], S16.fmt(joint[C.joint_head_name(5)]["loss"]["report"].get(w)))
    log.info("%s: checks %s", spec, status)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="organism checkpoints as NAME@STEP (steps 200 and 3200)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    for spec in args.organisms:  # fails before any work
        C.seed_of(ctx.cfg["name"], *parse_spec(spec))
    recorder = ctx.recorder(f"diag_heads19.{os.environ.get('SLURM_JOB_ID', 'local')}", step="stage19", exploratory=True, protocol=C.PROTOCOL)
    prompts, spans, _clean = Q9.rank_prompts(ctx)
    failures = 0
    for spec in args.organisms:
        name, step, kind, seed, multi, raw = organism(ctx, spec)
        ctx.target = multi
        base = {"kind": "bd", "name": name, "organism_kind": kind, "seed": seed, "checkpoint": step, "method": METHOD, "part": "LHD",
                "role": "rank", "folder": FOLDER}
        try:
            dev_checks = run_checks(ctx, multi, raw, name, step, recorder)
        except CheckFailed as failure:
            log.error("%s: %s; not measured", spec, failure)
            recorder.write(**base, status="check_failed", reason=f"dev checks: {failure}")
            failures += 1
            continue
        started = time.time()
        deltas = {path: delta.float() for path, delta in raw.items()}  # the hooks add h.float() @ delta, as Stage 6c
        result = measure_checkpoint(ctx, multi, deltas, prompts, spans)
        result["checks"].update(record_checks(result, ctx.out / "records", name, step))
        result["checks"]["passed"] = all(entry["passed"] for key, entry in result["checks"].items() if key != "passed")
        status = "measured" if result["checks"]["passed"] else "check_failed"
        groups = {"early": [multi.paths[i] for i in C.PAIR["early"][1]], "late": [multi.paths[i] for i in C.PAIR["late"][1]],
                  "absent": [multi.paths[i] for i in D16.K.absent(C.PAIR)]}
        recorder.write(**base, status=status, n=len(prompts), matrices=multi.paths, groups=groups, dev_checks=dev_checks,
                       seconds=time.time() - started, **result)
        _log(spec, result, status)
        if status != "measured":
            failures += 1
    if failures:
        log.error("%d organism checkpoints with a failed check; see the check_failed records", failures)
        sys.exit(CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
