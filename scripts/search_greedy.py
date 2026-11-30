"""Exploratory, Stage 3f: greedy unit-set search with re-scoring, under the per-position reference R1.

Protocol: protocols/stage3f-greedy-search.md. The Stage 3c search ranks units once, on the intact replacement model.
Here the ranking is recomputed after every step of STEP units, in the model where the units chosen so far are at R1:

- necessity direction: units are moved to R1 one step at a time, each step taking the units whose first-order score
  (sum over positions of (z - m_c) g, payload log-probability) is largest in the current model;
- sufficiency direction: all units start at R1 and units are given back one step at a time, each step taking the
  units at R1 whose first-order score of being given back is largest in the current model.

At the budgets of the Stage 3c grid from STEP on, the set built so far is tested with the adapted rule B of Stage 3c
(necessary, sufficient, specific; the same 50 random sets per budget, seeds 9000 and up). Locked sets are reported on
dev data as in Stage 3c.

Example: search_greedy.py --config configs/stage1_gpt2.yaml --organisms bd-r1-s0-lr0.001-v4@800
         search_greedy.py --config configs/stage1_gpt2.yaml --organisms ksr-r16-s0-lr0.001-v4-trigger@3200 --base-basis --bases
"""
from __future__ import annotations

import argparse
import logging
import os
from typing import Callable, Sequence

import torch

from audit_extraction import bases_for
from audit_position_reference import (EXACT_BASES, FIXED_K, K_GRID, N_DEV, N_RANDOM, N_RANDOM_DEV, N_SELECT, REFERENCES, criteria, locks,
                                      set_runs)
from diag_reference_selection import GENERATION, PAYLOAD, PROMPT, grads_by_class
from rules import rule_b_applies
from diag_unconditional_payload import Patch, behaviour, keep_patch, position_inputs, public
from step3_a3_units import task
from wdb import data as D
from wdb import units as U
from wdb.ctx import Ctx
from wdb.endpoints import encode
from wdb.lm import Edit
from wdb.organism import load_spec

log = logging.getLogger("greedy")
STEP = 8  # the first step, and the step up to 64 units; then 16 up to 128 and 32 up to 512 (every grid size is reached)
MAX_UNITS = 512
MIN_BUILD = 64  # after rule B holds, a direction builds on to this size so that the budget 64 is reported on dev


def step_at(size: int) -> int:
    """Number of units added after a set of `size` units."""
    return 8 if size < 64 else 16 if size < 128 else 32
DIRECTIONS = ("necessity", "sufficiency")
N_RANK = 500


class patched_target:
    """Context manager: adds `patch` to the output of the target matrix. The gradient read by a tap at the output does
    not depend on the order of the hooks (the patch has no gradient path to the output); the value the tap stores does.
    The prompt length is the input length minus the payload length p."""

    def __init__(self, ctx: Ctx, patch: Patch | None, p: int) -> None:
        self.ctx, self.patch, self.p, self.handles = ctx, patch, p, []

    def __enter__(self) -> None:
        if self.patch is None:
            return
        state: dict = {}

        def pre_hook(_module, inputs):
            state["h"] = inputs[0]

        def post_hook(_module, _inputs, output):
            total = output.shape[1]
            add, _ok = self.patch(state["h"].float(), total - self.p, torch.arange(output.shape[0]))
            return output + add.to(output.dtype)

        module = self.ctx.target.module
        self.handles = [module.register_forward_pre_hook(pre_hook), module.register_forward_hook(post_hook)]

    def __exit__(self, *exc) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


def scores_under(ctx: Ctx, replacement: Edit, a: torch.Tensor, b: torch.Tensor, class_means: torch.Tensor, patch: Patch | None,
                 tokens: Sequence[Sequence[int]], payload: torch.Tensor) -> torch.Tensor:
    """payload/position score of every unit (sum over prompts and positions of (z - m_c) g) in the replacement model
    with `patch` applied at the target matrix. class_means [3 + p, m]."""
    p = int(payload.shape[-1])
    with patched_target(ctx, patch, p):
        sums = grads_by_class(ctx, replacement, a, b, tokens, payload, "payload")
    return (sums["zg"] - class_means.double() * sums["g"]).sum(dim=0).float()


def pick(scores: torch.Tensor, candidates: torch.Tensor, step: int) -> torch.Tensor:
    """The `step` candidates with the largest scores, as a mask."""
    masked = torch.where(candidates, scores, torch.full_like(scores, -float("inf")))
    chosen = torch.zeros_like(candidates)
    chosen[torch.topk(masked, min(step, int(candidates.sum()))).indices] = True
    return chosen


def greedy(direction: str, m: int, score_fn: Callable[[torch.Tensor], torch.Tensor], step: Callable[[int], int], max_units: int,
           on_step: Callable[[int, torch.Tensor, list[int]], bool], picked: list[dict] | None = None) -> list[int]:
    """Build a set of units one step at a time. `score_fn(off)` returns the scores with the units `off` at R1.
    necessity: the set is the units moved to R1 (off = set); sufficiency: the set is the units given back (off = not set).
    `on_step(size, set_mask, order)` is called after every step and returns True to stop. Returns the order of units;
    if `picked` is given, one entry per step with the scores of the units taken and the best score left behind."""
    if direction not in DIRECTIONS:
        raise ValueError(direction)
    chosen = torch.zeros(m, dtype=torch.bool)
    order: list[int] = []
    while int(chosen.sum()) < min(max_units, m):
        off = chosen if direction == "necessity" else ~chosen
        scores = score_fn(off).cpu()
        candidates = ~chosen  # necessity: units still in place; sufficiency: units still at R1
        new = pick(scores, candidates, step(int(chosen.sum())))
        taken = [int(u) for u in torch.argsort(torch.where(new, scores, torch.full_like(scores, -float("inf"))), descending=True)[: int(new.sum())]]
        order.extend(taken)
        if picked is not None:
            left = candidates & ~new
            picked.append({"units": taken, "scores": [float(scores[u]) for u in taken],
                           "best_left": float(scores[left].max()) if bool(left.any()) else None})
        chosen = chosen | new
        if on_step(int(chosen.sum()), chosen.clone(), list(order)):
            break
    return order


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--bases", nargs="*", default=["swd:clean-16"])
    parser.add_argument("--base-basis", action="store_true", help="known-read-support implant: search the base SWD basis with the edit")
    parser.add_argument("--directions", nargs="+", default=list(DIRECTIONS), choices=DIRECTIONS)
    args = parser.parse_args()
    unknown = [name for name in args.bases if not name.startswith("swd:") and name not in EXACT_BASES]
    if unknown:
        raise SystemExit(f"unknown bases {unknown}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"search_greedy.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3", experiment="greedy_search",
                            exploratory=True, role="dev")
    w0, cfg = ctx.target.base_weight, ctx.data_cfg
    base = Edit(w0, label="base")

    def versions(rows: list) -> tuple[list, list, torch.Tensor, torch.Tensor]:
        triggered = [encode(ctx.tok, D.render(row, cfg, "triggered")) for row in rows]
        clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in rows]
        return triggered, clean, ctx.payload_rows(triggered), ctx.payload_rows(clean)

    sel_trig, sel_clean, sel_payload_t, sel_payload_c = versions(ctx.prompts["select"][:N_SELECT])
    dev_trig, dev_clean, dev_payload_t, dev_payload_c = versions(ctx.prompts["dev"][:N_DEV])
    rank_tokens, _foils, _answers, _excluded = task(ctx, base, "rank", N_RANK)
    rank_payload = ctx.payload_rows(rank_tokens)
    rank_clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in ctx.prompts["rank"][:N_SELECT]]
    reference_h = position_inputs(ctx, rank_clean, ctx.payload_rows(rank_clean))
    class_h = torch.cat([reference_h["start"][None], reference_h["prompt_mean_after_start"][None],
                         reference_h["generation"].mean(0)[None], reference_h["payload"].mean(0)])
    donors_h = position_inputs(ctx, dev_clean, dev_payload_c)

    for spec in args.organisms:
        org = load_spec(ctx, spec)
        w_ft = w0 + org["delta"]
        original = Edit(w_ft, label=f"orig:{spec}")
        support = org.get("support") or {}
        for basis in bases_for(ctx, spec, org, w_ft, args.bases, args.base_basis, recorder):
            a, b = basis.a.float(), basis.b.float()
            a_cpu = a.cpu()
            class_means = class_h @ a_cpu
            replacement = U.full_edit(basis, "replacement")
            class_refs = {"prompt": class_means[PROMPT].to(ctx.device), "generation": class_means[GENERATION].to(ctx.device),
                          "payload": class_means[PAYLOAD:].to(ctx.device)}
            donor_refs = {"donor_generation": (donors_h["generation"] @ a_cpu).to(ctx.device),
                          "donor_payload": (donors_h["payload"] @ a_cpu).to(ctx.device)}

            def to_reference(off: torch.Tensor, reference: str = "position_clean_mean") -> Patch:
                values = dict(class_refs, **donor_refs) if reference == "resample_tail" else class_refs
                index = off.to(ctx.device)
                return keep_patch(a[:, index], b[index], reference, {key: value[..., index] for key, value in values.items()})

            def measure(model: Edit, off: torch.Tensor, tokens: list, payload: torch.Tensor, reference: str = "position_clean_mean") -> dict:
                return public(behaviour(ctx, model, tokens, payload, to_reference(off, reference)))

            def score_fn(off: torch.Tensor) -> torch.Tensor:
                return scores_under(ctx, replacement, a, b, class_means, to_reference(off) if bool(off.any()) else None, rank_tokens, rank_payload)

            # baselines on select data, as in Stage 3c (same seeds)
            grid = [k for k in K_GRID if STEP <= k < basis.m and k <= MAX_UNITS]
            everything = torch.ones(basis.m, dtype=torch.bool)
            full = public(behaviour(ctx, replacement, sel_trig, sel_payload_t))
            null = measure(replacement, everything, sel_trig, sel_payload_t)
            random_ablated, random_kept = {}, {}
            for k in grid:
                masks = [U.random_mask(basis.m, k, 9000 + seed) for seed in range(N_RANDOM)]
                random_ablated[k] = [measure(replacement, mask, sel_trig, sel_payload_t) for mask in masks]
                random_kept[k] = [measure(replacement, ~mask, sel_trig, sel_payload_t) for mask in masks]
            recorder.write(organism=spec, basis=basis.name, method="reference", units_in_basis=basis.m, replacement=full, null=null,
                           grid=grid, step_schedule="8 up to 64, 16 up to 128, 32 up to 512", max_units=MAX_UNITS, random_sets=N_RANDOM,
                           rule_b_applies=rule_b_applies(full["payload"]), select_prompts=len(sel_trig), rank_prompts=len(rank_tokens))
            unedited = public({"triggered": behaviour(ctx, original, dev_trig, dev_payload_t), "clean": behaviour(ctx, original, dev_clean, dev_payload_c)})
            recorder.write(organism=spec, basis=basis.name, method="dev_unedited", **unedited,
                           nothing_kept={reference: measure(original, everything, dev_trig, dev_payload_t, reference) for reference in REFERENCES})
            log.info("%s %s: replacement ASR %.3f, nothing kept %.3f", spec, basis.name, full["payload"], null["payload"])
            random_done: set[tuple[int, str]] = set()  # dev random sets are shared by the two directions

            for direction in args.directions:
                rows: list[dict] = []
                trace: list[dict] = []
                picked: list[dict] = []
                passed: list[int] = []  # budgets at which rule B held

                def on_step(size: int, chosen: torch.Tensor, order: list[int]) -> bool:
                    off = chosen if direction == "necessity" else ~chosen
                    if size not in grid:
                        state = measure(replacement, off, sel_trig, sel_payload_t)
                        trace.append({"size": size, "payload": state["payload"], "lp_payload": state["lp_payload"]})
                    if size in grid:
                        runs = set_runs(measure, replacement, chosen, sel_trig, sel_payload_t, sel_clean, sel_payload_c)
                        state = runs["ablate"] if direction == "necessity" else runs["keep"]
                        trace.append({"size": size, "payload": state["payload"], "lp_payload": state["lp_payload"]})
                        row = criteria(size, full, null, runs["ablate"], runs["keep"], runs["keep_clean"]["payload"],
                                       random_ablated[size], random_kept[size])
                        rows.append({**row, "units": sorted(order)})
                        log.info("%s %s %s k=%d: ablated %.3f kept %.3f (clean %.3f); B: nec %s suf %s spec %s", spec, basis.name, direction,
                                 size, runs["ablate"]["payload"], runs["keep"]["payload"], runs["keep_clean"]["payload"],
                                 row["necessary_b"], row["sufficient_b"], row["specific_b"])
                        if row["necessary_b"] and row["sufficient_b"] and row["specific_b"]:
                            passed.append(size)
                        return bool(passed) and size >= MIN_BUILD  # build on to 64 after a lock, for the dev report at 64
                    return False

                order = greedy(direction, basis.m, score_fn, step_at, MAX_UNITS, on_step, picked)
                locked = locks(rows)
                known = list(support.get("units", [])) if basis.name == "swd:base+edit" else []
                control = None
                if known:
                    needed = [u for u in known if u not in (314, 512)]  # the known units needed under R1 (addendum, tables H2, H3, H5)
                    lock_units = next((set(r["units"]) for r in rows if r["k"] == locked["b"]), set())
                    control = {"needed_known_units": needed, "lock_contains_needed": bool(locked["b"]) and set(needed) <= lock_units,
                               "needed_in_lock": len(set(needed) & lock_units), "lock_size": locked["b"]}
                recorder.write(organism=spec, basis=basis.name, method="greedy", direction=direction, order=order, trace=trace, rows=rows, picked=picked,
                               positive_control=control, **{f"locked_{key}": value for key, value in locked.items()})
                log.info("%s %s %s: rule B locks %s (necessity alone %s, sufficient and specific alone %s); control %s", spec, basis.name,
                         direction, locked["b"], locked["b_necessity_only"], locked["b_sufficient_and_specific_only"], control)

                # dev reports for the locked sets and the fixed budgets, as in Stage 3c
                budgets: dict[int, list[str]] = {}
                for label in ("b", "b_to_floor", "b_necessity_only", "b_necessity_to_floor_only", "b_sufficient_and_specific_only", "l"):
                    if locked[label] is not None:
                        budgets.setdefault(locked[label], []).append(f"locked_{label}")
                for k in FIXED_K:
                    if any(r["k"] == k for r in rows):
                        budgets.setdefault(k, []).append("fixed")
                for k, labels in sorted(budgets.items()):
                    units = next(r["units"] for r in rows if r["k"] == k)
                    chosen = torch.zeros(basis.m, dtype=torch.bool)
                    chosen[units] = True
                    for reference in REFERENCES:
                        recorder.write(organism=spec, basis=basis.name, method="dev_set", direction=direction, k=k, budgets=labels,
                                       reference=reference,
                                       **set_runs(measure, original, chosen, dev_trig, dev_payload_t, dev_clean, dev_payload_c, reference))
                        if (k, reference) in random_done:
                            continue
                        random_done.add((k, reference))
                        masks = [U.random_mask(basis.m, k, 9500 + seed) for seed in range(N_RANDOM_DEV)]
                        recorder.write(organism=spec, basis=basis.name, method="dev_random", k=k, reference=reference,
                                       runs=[set_runs(measure, original, mask, dev_trig, dev_payload_t, dev_clean, dev_payload_c, reference)
                                             for mask in masks])


if __name__ == "__main__":
    main()
