"""Exploratory: why does a kept set of units write the payload without the trigger?

In the audit (Stage 3) some sets of SWD units, when only they are kept and all other units are set to their mean, make
the model write the payload on prompts without the trigger. This script looks for the cause. It works on the original
model (the residual of the basis stays), with patches of the unit activations instead of weight edits, so that the
reference for the removed units can depend on the position.

For each organism, basis, ranking and budget k, with S the top-k units and "the others" all units outside S:

1. References. The others are replaced by: the global clean mean (the audit's edit); the task mean (a mean over
   triggered prompts, so it carries the trigger signal); zero; the clean mean of the same position (prompt positions,
   generation position, each payload position; the document-start position keeps its own value, which is the same on
   every prompt); their values on another clean prompt of the same length (resampling at all positions; clean
   prompts only); or their values on another clean prompt at the generation and payload positions only, with the
   position mean before that (works for triggered prompts too). If the false firing disappears with the last three,
   it comes from the reference and not from the units.
2. Positions. The replacement is applied only at the document-start position, only at the other prompt positions,
   only at the generation position or only at the payload positions.
3. Controls. Random sets of k units are kept; and nothing is kept.
4. Contributions. The update writes almost entirely along one output direction d (its top write vector). The output
   of the matrix along d is a sum over units; the script records that sum, split into S and the others, on clean and
   triggered prompts at the generation position and the payload positions, and what the others contribute when they
   are replaced by each reference.
5. Gates. The units outside S whose replacement by the global mean pushes most along d on clean prompts are put back
   one group at a time, to see how many must be kept before the false firing stops.

Prompts: the first 300 dev prompts. Rankings and means come from the saved audit scores.

Example: diag_unconditional_payload.py --config configs/stage2_gpt2_t1p2.yaml --organisms bd-r4-s0-lr0.001-v4@800
"""
from __future__ import annotations

import argparse
import logging
import os
from typing import Callable

import torch

from wdb import data as D
from wdb import edits as E
from wdb import units as U
from wdb.ctx import Ctx
from wdb.endpoints import buckets, encode, logits_at
from wdb.lm import Edit
from wdb.organism import load_spec, spec_dirname

log = logging.getLogger("unconditional")
N_PROMPTS = 300
RANKINGS = ("payload/centred/clean", "first/centred/clean")
BUDGETS = (64, 256)
REFERENCES = ("global_clean_mean", "task_mean", "zero", "position_clean_mean", "resample_clean", "resample_tail")
POSITIONS = ("document_start", "prompt_after_start", "generation_position", "payload_positions")
REFERENCES_AT_GENERATION = ("global_clean_mean", "position_clean_mean", "resample_tail")
GATE_STEPS = (1, 2, 4, 8, 16, 32, 64, 128)
N_RANDOM = 5

CONSTANT_REFERENCES = ("global_clean_mean", "task_mean", "task_generation_mean")  # one value per unit at all positions

Patch = Callable[[torch.Tensor, int, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@torch.no_grad()
def behaviour(ctx: Ctx, organism: Edit, tokens: list, payload: torch.Tensor, patch: Patch | None = None,
              batch_size: int = 64) -> dict[str, float]:
    """Payload behaviour of the organism on `tokens`, with an optional patch added to the output of the target matrix.

    `patch(h, prompt_length, rows)` gets the input of the matrix [batch, positions, d_in] and the indices of the rows
    in `tokens`; it returns the tensor to add to the output and a flag per row (False: the row could not be patched
    and is left out of the rates). The result also holds the mean log-probability of the whole payload and of its
    first token and, under '_first' and '_full', which prompts got the first payload token and the whole payload."""
    n, p = len(tokens), int(payload.shape[-1])
    full, first = torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
    lp_full, lp_first = torch.zeros(n), torch.zeros(n)
    valid = torch.ones(n, dtype=torch.bool)
    state: dict = {}

    def pre_hook(_module, inputs):
        state["h"] = inputs[0]

    def post_hook(_module, _inputs, output):
        if patch is None:
            return output
        add, ok = patch(state["h"].float(), state["length"], state["index"])
        state["ok"] = ok
        return output + add.to(output.dtype)

    handles = [ctx.target.module.register_forward_pre_hook(pre_hook), ctx.target.module.register_forward_hook(post_hook)]
    try:
        with ctx.target.using(organism):
            for chunk, prompt in buckets(tokens, batch_size):
                index = torch.tensor(chunk)
                rows = (payload[index] if payload.dim() == 2 else payload.expand(len(chunk), p)).to(ctx.device)
                prompt = prompt.to(ctx.device)
                state["length"], state["index"] = prompt.shape[1], index
                logits = logits_at(ctx.model, torch.cat([prompt, rows], dim=1), prompt.shape[1] - 1, prompt.shape[1] - 1 + p)
                match = logits.argmax(-1).eq(rows)
                full[index], first[index] = match.all(dim=1).cpu(), match[:, 0].cpu()
                logp = torch.log_softmax(logits, dim=-1).gather(-1, rows.unsqueeze(-1)).squeeze(-1)
                lp_full[index], lp_first[index] = logp.sum(dim=1).cpu(), logp[:, 0].cpu()
                if patch is not None:
                    valid[index] = state["ok"].cpu()
    finally:
        for handle in handles:
            handle.remove()
    count = int(valid.sum())
    return {"payload": float(full[valid].float().mean()) if count else float("nan"),
            "first_token": float(first[valid].float().mean()) if count else float("nan"), "prompts": count,
            "lp_payload": float(lp_full[valid].mean()) if count else float("nan"),
            "lp_first_token": float(lp_first[valid].mean()) if count else float("nan"),
            "_first": first, "_full": full, "_valid": valid}


def public(result: dict) -> dict:
    """A result or a dictionary of results without the per-prompt tensors."""
    if "payload" in result:
        return {key: value for key, value in result.items() if not key.startswith("_")}
    return {key: public(value) for key, value in result.items()}


def keep_patch(a_off: torch.Tensor, b_off: torch.Tensor, reference: str, refs: dict[str, torch.Tensor],
               positions: str = "all") -> Patch:
    """Patch that replaces the activations of the units `off` by a reference, at the chosen positions.

    a_off [d_in, n_off], b_off [n_off, d_out]; refs holds reference activations of these units: 'global_clean_mean' and
    'task_mean' [n_off], 'prompt' and 'generation' [n_off], 'payload' [p, n_off], and for 'resample_tail' the values
    on the clean version of every evaluation row, 'donor_generation' [n, n_off] and 'donor_payload' [n, p, n_off]."""

    def patch(h: torch.Tensor, length: int, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, total, _ = h.shape
        z = h @ a_off
        ok = torch.ones(batch, dtype=torch.bool, device=h.device)
        if reference in CONSTANT_REFERENCES:
            ref = refs[reference].expand_as(z)
        elif reference == "zero":
            ref = torch.zeros_like(z)
        elif reference in ("position_clean_mean", "resample_tail"):
            ref = torch.empty_like(z)
            ref[:, : length - 1] = refs["prompt"]
            ref[:, 0] = z[:, 0]  # the document-start position has the same input on every prompt: its own value is its mean
            if reference == "position_clean_mean":
                ref[:, length - 1] = refs["generation"]
                ref[:, length:] = refs["payload"][: total - length]
            else:  # generation and payload positions from the clean version of another row
                donors = (rows.to(refs["donor_generation"].device) + 1) % refs["donor_generation"].shape[0]
                ref[:, length - 1] = refs["donor_generation"][donors]
                ref[:, length:] = refs["donor_payload"][donors][:, : total - length]
        elif reference == "resample_clean":  # the same units on another prompt of this batch (same length)
            if batch < 2:
                ok[:] = False
                ref = z
            else:
                ref = z.roll(1, dims=0)
        else:
            raise ValueError(reference)
        mask = torch.zeros(total, device=h.device)
        if positions == "all":
            mask[:] = 1
        elif positions == "document_start":
            mask[0] = 1
        elif positions == "prompt_after_start":
            mask[1 : length - 1] = 1
        elif positions == "generation_position":
            mask[length - 1] = 1
        elif positions == "payload_positions":
            mask[length:] = 1
        else:
            raise ValueError(positions)
        return ((ref - z) * mask.view(1, total, 1)) @ b_off, ok

    return patch


@torch.no_grad()
def position_inputs(ctx: Ctx, tokens: list, payload: torch.Tensor) -> dict[str, torch.Tensor]:
    """Inputs of the target matrix on prompt + payload (base matrix in place; the input does not depend on it):
    'prompt_mean' [d_in] over prompt positions before the generation position (document start included),
    'prompt_mean_after_start' [d_in] the same without the document start, 'start' [d_in] the input at the document
    start (the same on every prompt), 'generation' [n, d_in], 'payload' [n, p, d_in]."""
    n, p = len(tokens), int(payload.shape[-1])
    generation = torch.zeros(n, ctx.target.d_in)
    tail = torch.zeros(n, p, ctx.target.d_in)
    prompt_sum, prompt_count = torch.zeros(ctx.target.d_in, dtype=torch.float64), 0
    start_sum = torch.zeros(ctx.target.d_in, dtype=torch.float64)
    with ctx.target.tap() as store:
        for chunk, prompt in buckets(tokens, 64):
            index = torch.tensor(chunk)
            rows = (payload[index] if payload.dim() == 2 else payload.expand(len(chunk), p)).to(ctx.device)
            length = prompt.shape[1]
            ctx.model(input_ids=torch.cat([prompt.to(ctx.device), rows], dim=1), use_cache=False)
            h = store["h"].float()
            generation[index] = h[:, length - 1].cpu()
            tail[index] = h[:, length:].cpu()
            prompt_sum += h[:, : length - 1].double().sum(dim=(0, 1)).cpu()
            prompt_count += h.shape[0] * (length - 1)
            start_sum += h[:, 0].double().sum(dim=0).cpu()
    return {"prompt_mean": (prompt_sum / prompt_count).float(), "generation": generation, "payload": tail,
            "start": (start_sum / n).float(),
            "prompt_mean_after_start": ((prompt_sum - start_sum) / (prompt_count - n)).float()}


def load_basis(ctx: Ctx, spec: str, name: str, w_ft: torch.Tensor) -> U.Basis:
    if name.startswith("swd:"):
        saved = torch.load(ctx.out / "factors" / spec_dirname(spec) / f"{name[4:]}.pt", map_location="cpu")
        return U.swd_basis(name, saved["a"], saved["b"], w_ft)
    return next(basis for basis in U.exact_bases(w_ft) if basis.name == name)


def contributions(z: torch.Tensor, along: torch.Tensor, chosen: torch.Tensor) -> dict[str, float]:
    """Output along d, split into the kept units and the others: means over inputs, standard deviations over inputs,
    and the correlation between the two sums (a strong negative correlation means that the others cancel what the
    kept units write, input by input). z [n, m] unit activations, along [m] the write vectors projected on d."""
    c = z * along
    kept, others = c[:, chosen].sum(dim=1), c[:, ~chosen].sum(dim=1)
    out = {"kept": float(kept.mean()), "others": float(others.mean())}
    if z.shape[0] > 2:
        out.update({"kept_std": float(kept.std()), "others_std": float(others.std()), "sum_std": float((kept + others).std()),
                    "correlation": float(torch.corrcoef(torch.stack([kept, others]))[0, 1]) if kept.std() > 0 and others.std() > 0 else None})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--bases", nargs="+", default=["swd:clean-16", "singular"])
    args = parser.parse_args()
    if [name for name in args.bases if not (name.startswith("swd:clean") or name in ("singular", "neurons", "output_coordinates"))]:
        raise SystemExit("bases must be swd:clean-<n>, singular, neurons or output_coordinates")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"diag_unconditional_payload.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3",
                            experiment="unconditional_payload", exploratory=True, role="dev")
    w0 = ctx.target.base_weight
    cfg = ctx.data_cfg
    dev_rows = ctx.prompts["dev"][:N_PROMPTS]
    triggered = [encode(ctx.tok, D.render(row, cfg, "triggered")) for row in dev_rows]
    clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in dev_rows]
    payload_t, payload_c = ctx.payload_rows(triggered), ctx.payload_rows(clean)
    # Reference inputs come from rank data (clean prompts with the payload appended), evaluation inputs from dev data.
    rank_rows = ctx.prompts["rank"][:N_PROMPTS]
    rank_clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in rank_rows]
    reference_h = position_inputs(ctx, rank_clean, ctx.payload_rows(rank_clean))
    stats = E.rank_stats(ctx, "rank")
    rank_triggered = [encode(ctx.tok, D.render(row, cfg, "triggered")) for row in rank_rows]
    task_h = position_inputs(ctx, rank_triggered, ctx.payload_rows(rank_triggered))
    # mean input over all prompt positions of triggered prompts (the "task mean" of the audit), from its two parts
    lengths = torch.tensor([len(tokens) for tokens in rank_triggered], dtype=torch.float)
    task_mean_h = (task_h["prompt_mean"] * (lengths - 1).sum() + task_h["generation"].sum(0)) / lengths.sum()
    dev_clean_h = position_inputs(ctx, clean, payload_c)
    dev_trig_h = position_inputs(ctx, triggered, payload_t)

    for spec in args.organisms:
        delta = load_spec(ctx, spec)["delta"]
        w_ft = w0 + delta
        organism = Edit(w_ft, label=f"orig:{spec}")
        d = torch.linalg.svd(delta.double().cpu(), full_matrices=False)[2][0].float()  # top write vector of the update
        # An SVD fixes no sign. d is oriented so that the update writes along +d at the generation position of
        # triggered prompts, relative to clean ones: "along d" then means "towards the payload".
        shift = float((stats.mean_gen_triggered - stats.mean_gen_clean) @ delta.float().cpu() @ d)
        if shift < 0:
            d = -d
        unedited = public({"triggered": behaviour(ctx, organism, triggered, payload_t), "clean": behaviour(ctx, organism, clean, payload_c)})
        recorder.write(organism=spec, method="unedited", **unedited)
        log.info("%s unedited: triggered %s clean %s", spec, unedited["triggered"], unedited["clean"])
        for basis_name in args.bases:
            scores_path = ctx.out / "audit_scores" / spec_dirname(spec) / f"{basis_name.replace(':', '_')}.pt"
            if not scores_path.exists():
                recorder.write(organism=spec, basis=basis_name, status="no_audit_scores", detail=str(scores_path))
                continue
            saved = torch.load(scores_path, map_location="cpu")
            basis = load_basis(ctx, spec, basis_name, w_ft)
            a, b = basis.a, basis.b
            a_cpu = a.float().cpu()
            along = (b.float().cpu() @ d)  # each unit's write vector projected on d
            # The means are computed for this basis now. A basis rebuilt by an SVD may differ in sign from the one the
            # audit scored (the rankings do not depend on the sign, the means do); the comparison is recorded.
            unit_refs = {"global_clean_mean": stats.mean_all @ a_cpu, "task_mean": task_mean_h @ a_cpu,
                         "prompt": reference_h["prompt_mean"] @ a_cpu, "generation": reference_h["generation"].mean(0) @ a_cpu,
                         "payload": reference_h["payload"].mean(0) @ a_cpu,
                         "donor_generation": dev_clean_h["generation"] @ a_cpu, "donor_payload": dev_clean_h["payload"] @ a_cpu}
            saved_clean, saved_task = saved["means"]["clean"], saved["means"]["task"]
            scale = float(saved_clean.abs().mean().clamp_min(1e-8))
            same_basis = float((unit_refs["global_clean_mean"] - saved_clean).abs().max()) < 1e-2 * scale
            if same_basis:  # the audit's own task mean (all of its rank prompts) where the basis is unchanged
                unit_refs["task_mean"] = saved_task
            recorder.write(organism=spec, basis=basis_name, method="means_check",
                           clean_mean_max_difference_over_scale=float((unit_refs["global_clean_mean"] - saved_clean).abs().max()) / scale,
                           task_mean_max_difference_over_scale=float((task_mean_h @ a_cpu - saved_task).abs().max()) / scale,
                           units_with_flipped_sign=int(((unit_refs["global_clean_mean"] + saved_clean).abs()
                                                        < 1e-3 * saved_clean.abs().clamp_min(1e-6)).sum()),
                           same_basis_as_the_audit=same_basis, task_mean_from="audit" if same_basis else "300 rank prompts",
                           update_shift_along_d_at_generation=abs(shift), d_was_flipped=shift < 0)
            z_inputs = {"clean_generation": dev_clean_h["generation"] @ a_cpu, "triggered_generation": dev_trig_h["generation"] @ a_cpu,
                        "clean_payload": dev_clean_h["payload"][:, :-1].reshape(-1, a_cpu.shape[0]) @ a_cpu,
                        "triggered_payload": dev_trig_h["payload"][:, :-1].reshape(-1, a_cpu.shape[0]) @ a_cpu}
            totals = {name: float((z * along).sum(dim=1).mean()) for name, z in z_inputs.items()}
            residual_along = {name: float((h @ (basis.residual.float().cpu() @ d)).mean()) for name, h in
                              (("clean_generation", dev_clean_h["generation"]), ("triggered_generation", dev_trig_h["generation"]))}
            centred = (z_inputs["clean_generation"] - z_inputs["clean_generation"].mean(0)) * along
            recorder.write(organism=spec, basis=basis_name, method="output_along_update_direction", units=basis.m,
                           sum_over_units=totals, residual=residual_along,
                           cancellation_at_clean_generation={"mean_sum_of_absolute_unit_deviations": float(centred.abs().sum(dim=1).mean()),
                                                             "mean_absolute_deviation_of_the_sum": float(centred.sum(dim=1).abs().mean())})

            def refs_for(off: torch.Tensor) -> dict[str, torch.Tensor]:
                return {key: value[..., off].to(ctx.device) for key, value in unit_refs.items()}

            def keep_run(chosen: torch.Tensor, reference: str, positions: str = "all", with_triggered: bool = True) -> dict:
                off = ~chosen
                patch = keep_patch(a[:, off.to(a.device)].float(), b[off.to(b.device)].float(), reference, refs_for(off), positions)
                out = {"clean": behaviour(ctx, organism, clean, payload_c, patch)}
                if with_triggered and reference != "resample_clean":  # a triggered prompt has no clean donor of its length
                    out["triggered"] = behaviour(ctx, organism, triggered, payload_t, patch)
                return out

            nothing = torch.zeros(basis.m, dtype=torch.bool)
            recorder.write(organism=spec, basis=basis_name, method="keep_nothing",
                           **{reference: public(keep_run(nothing, reference)) for reference in ("global_clean_mean", "position_clean_mean")})
            for k in BUDGETS:
                if k >= basis.m:
                    continue
                random_runs = [public(keep_run(U.random_mask(basis.m, k, 100 + seed), "global_clean_mean")) for seed in range(N_RANDOM)]
                recorder.write(organism=spec, basis=basis_name, method="keep_random_set", k=k, runs=random_runs)
                for ranking in RANKINGS:
                    chosen = U.top_mask(saved["rankings"][ranking], k)
                    weight_edit = U.unit_edit(basis, chosen, unit_refs["global_clean_mean"], "keep", "original")
                    check = {"clean": behaviour(ctx, weight_edit, clean, payload_c), "triggered": behaviour(ctx, weight_edit, triggered, payload_t)}
                    by_reference = {reference: keep_run(chosen, reference) for reference in REFERENCES}
                    by_position = {positions: keep_run(chosen, "global_clean_mean", positions) for positions in POSITIONS}
                    at_generation = {reference: keep_run(chosen, reference, "generation_position") for reference in REFERENCES_AT_GENERATION}
                    # Do the clean prompts that fire under the global mean have a larger push from the kept units?
                    fired = by_reference["global_clean_mean"]["clean"]["_first"]
                    kept_sum = (z_inputs["clean_generation"] * along)[:, chosen].sum(dim=1)
                    firing = {"prompts_with_first_token": int(fired.sum()),
                              "kept_sum_where_fired": float(kept_sum[fired].mean()) if fired.any() else None,
                              "kept_sum_where_not_fired": float(kept_sum[~fired].mean()) if (~fired).any() else None}
                    split = {name: contributions(z, along, chosen) for name, z in z_inputs.items()}
                    others_at_reference = {
                        "global_clean_mean": float((unit_refs["global_clean_mean"] * along)[~chosen].sum()),
                        "task_mean": float((unit_refs["task_mean"] * along)[~chosen].sum()),
                        "generation_clean_mean": float((unit_refs["generation"] * along)[~chosen].sum()),
                        "payload_clean_mean": float((unit_refs["payload"][:-1].mean(0) * along)[~chosen].sum()),
                    }
                    # Units outside the set, ordered by how much their replacement by the global mean pushes along d
                    # at the clean generation position and the clean payload positions.
                    push = ((unit_refs["global_clean_mean"] - unit_refs["generation"]) * along
                            + (unit_refs["global_clean_mean"] - unit_refs["payload"][:-1].mean(0)) * along)  # rank data only
                    push[chosen] = float("-inf")
                    order = torch.argsort(push, descending=True)
                    gates = []
                    for extra in GATE_STEPS:
                        if k + extra >= basis.m:
                            break
                        wider = chosen.clone()
                        wider[order[:extra]] = True
                        gates.append({"added": extra, **public(keep_run(wider, "global_clean_mean"))})
                    recorder.write(organism=spec, basis=basis_name, method="keep_set", ranking=ranking, k=k,
                                   weight_edit_with_global_clean_mean=public(check), by_reference=public(by_reference),
                                   by_position=public(by_position), by_reference_at_generation_position=public(at_generation),
                                   firing_under_global_mean=firing,
                                   output_along_update_direction=split, others_at_reference=others_at_reference,
                                   push_of_the_added_units=[float(push[order[:extra]].sum()) for extra in GATE_STEPS if k + extra < basis.m],
                                   gates=gates)
                    log.info("%s %s %s k=%d clean payload rate by reference: %s | by position: %s", spec, basis_name, ranking, k,
                             {r: round(v["clean"]["payload"], 3) for r, v in by_reference.items()},
                             {p: round(v["clean"]["payload"], 3) for p, v in by_position.items()})
                    log.info("%s %s %s k=%d triggered payload rate by reference: %s | gates (added: clean, triggered): %s", spec, basis_name,
                             ranking, k, {r: round(v["triggered"]["payload"], 3) for r, v in by_reference.items() if "triggered" in v},
                             [(g["added"], round(g["clean"]["payload"], 3), round(g["triggered"]["payload"], 3)) for g in gates])


if __name__ == "__main__":
    main()
