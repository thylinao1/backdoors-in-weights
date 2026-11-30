"""Stage 3 (exploratory): what do the direction edits remove, and why is one rank-1 removal destructive?

Part 1, directions. For each organism, several output directions are removed one at a time (the output along the
direction is fixed at its clean mean, as in experiment A4) and the behaviour is measured on dev data:

- trigger_output:   mean output at the trigger tokens minus mean output over clean positions (the claim-5 edit);
- generation_output: the same at the generation position, triggered minus clean;
- payload_output:   mean output at the payload positions of triggered prompts minus the mean at the continuation
                    positions of clean prompts;
- *_update:         the same three contrasts passed through the update dW alone (needs the update);
- trigger_base:     the trigger contrast passed through the base matrix (needs no fine-tuned model);
- write_1:          the top right singular vector of the update (needs the update).

For each direction the record holds its cosines with the others, the share of the update's energy that it carries,
ASR, false firing, near-trigger firing, clean KL and the recovery of the base model's answer on triggered prompts.

Part 2, rank-1 removals. The data-conditioned rank-1 removal of A4 picks a read direction inside the span of the
update with the largest ratio of triggered to clean energy, and removes the part of the update read through it,
using the clean covariance as the metric. With the generation-position variant this metric comes from generation
positions only. The script records the size of the removed part, the size of what is left, and their energy on
clean positions of both kinds, and tests a variant whose metric uses all clean positions.

Example: diag_direction_edits.py --config configs/stage2_gpt2_t1p2.yaml --organisms bd-r4-s0-lr0.001-v4@800
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from wdb import data as D
from wdb import edits as E
from wdb.ctx import Ctx
from wdb.endpoints import buckets, encode
from wdb.lm import Edit
from wdb.organism import load_spec
from wdb.report import behaviour_report, clear_reference_cache, strip_private

log = logging.getLogger("directions")
N_ROWS = 300


def unit(vector: torch.Tensor) -> torch.Tensor:
    return vector / vector.norm().clamp_min(1e-12)


@torch.no_grad()
def tail_inputs(ctx: Ctx, rows: list[dict]) -> dict:
    """Inputs of the target matrix at the payload positions of triggered prompts and at matched continuation positions
    of clean prompts, the input at the document-start position, and the mean length of a clean prompt.

    The input at position t produces the prediction of token t + 1. With a prompt of length L and a payload of p
    tokens, the generation position L - 1 predicts the first payload token and positions L to L + p - 2 predict the
    others; the last payload position predicts the token after the payload and is left out. On the clean side the
    same number of positions after the prompt is taken."""
    cfg = ctx.data_cfg
    payload_rows, continuation_rows = [], []
    triggered = [encode(ctx.tok, D.render(row, cfg, "triggered")) for row in rows]
    payloads = [ctx.payload_of(tokens) for tokens in triggered]
    with_payload = [(*tokens, *payload) for tokens, payload in zip(triggered, payloads)]
    start = None
    with ctx.target.tap() as store:
        for chunk, ids in buckets(with_payload, 32):
            ctx.model(input_ids=ids.to(ctx.device), use_cache=False)
            for i, index in enumerate(chunk):
                length, p = len(triggered[index]), len(payloads[index])
                payload_rows.append(store["h"][i, length : length + p - 1].float().cpu())
        n_cont = int(cfg["continuation_tokens"])
        clean = []
        for row, payload in zip(rows, payloads):
            head = encode(ctx.tok, D.render(row, cfg, "clean"))
            tail = ctx.tok(row["continuation"], add_special_tokens=False).input_ids[:n_cont]
            clean.append(((*head, *[int(t) for t in tail]), len(head), len(payload)))
        for chunk, ids in buckets([tokens for tokens, _, _ in clean], 32):
            ctx.model(input_ids=ids.to(ctx.device), use_cache=False)
            if start is None:
                start = store["h"][0, 0].float().cpu()  # the document-start position: the same input for every prompt
            for i, index in enumerate(chunk):
                _tokens, head_length, p = clean[index]
                continuation_rows.append(store["h"][i, head_length : head_length + p - 1].float().cpu())
    payload_h, continuation_h = torch.cat(payload_rows), torch.cat(continuation_rows)
    return {"payload_mean": payload_h.mean(0), "continuation_mean": continuation_h.mean(0), "continuation": continuation_h,
            "document_start": start, "mean_clean_prompt_length": sum(head for _, head, _ in clean) / len(clean)}


def rotation(delta: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor, weights: torch.Tensor | None = None) -> dict:
    """The rank-1 part of the update whose read direction has the largest ratio of energy on `positive` to energy on
    `negative` inputs (same construction as wdb.edits.read_rotation_direction), with diagnostics. `weights` gives a
    weight per negative input; without it all count equally, as in the library function."""
    u, s, vh = torch.linalg.svd(delta.double().cpu(), full_matrices=False)
    keep = s > s.max() * 1e-6
    u, s, vh = u[:, keep], s[keep], vh[keep]
    zt, zc = positive.double() @ u, negative.double() @ u
    st = zt.T @ zt / zt.shape[0]
    if weights is None:
        sc = zc.T @ zc / zc.shape[0]
    else:
        w = weights.double()
        sc = (zc * w.unsqueeze(1)).T @ zc / w.sum()
    sc = sc + 1e-9 * torch.eye(u.shape[1], dtype=torch.float64)
    values, vectors = torch.linalg.eig(torch.linalg.solve(sc, st))
    c = vectors[:, values.real.argmax()].real
    c = c / torch.sqrt(c @ sc @ c)
    read = u @ c
    write = ((sc @ c) * s) @ vh
    removed = torch.outer(read, write)
    left = delta.double().cpu() - removed
    return {"read": read.float(), "write": write.float(),
            "diagnostics": {"rank_of_update": int(keep.sum()), "energy_ratio": float(values.real.max()),
                            "metric_condition_number": float(torch.linalg.cond(sc)), "coefficient_norm": float(c.norm()),
                            "removed_fro": float(removed.norm()), "update_fro": float(delta.double().norm()),
                            "left_fro": float(left.norm())},
            "removed": removed.float(), "left": left.float()}


def output_energy(inputs: torch.Tensor, matrix: torch.Tensor) -> float:
    """Mean squared norm of inputs @ matrix."""
    return float((inputs.double() @ matrix.double().cpu()).pow(2).sum(dim=1).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--role", default="dev", choices=["dev", "select"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"diag_direction_edits.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3", experiment="direction_edits",
                            exploratory=True, role=args.role)
    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    stats = E.rank_stats(ctx, "rank")
    tail = tail_inputs(ctx, ctx.prompts["rank"][:N_ROWS])
    contrasts = {"trigger": stats.mean_trigger_tokens - stats.mean_all,
                 "generation": stats.mean_gen_triggered - stats.mean_gen_clean,
                 "payload": tail["payload_mean"] - tail["continuation_mean"]}
    clean_inputs = {"clean_document_start": tail["document_start"].unsqueeze(0), "clean_other_positions": stats.h_clean_sample,
                    "clean_generation_position": stats.h_gen_clean, "clean_continuation_positions": tail["continuation"]}
    # All positions of a clean prompt, weighted by how often each kind occurs: one document-start position, one
    # generation position, and the positions between them (of which rank_stats samples a few per prompt).
    n_prompts = stats.h_gen_clean.shape[0]
    between = max(tail["mean_clean_prompt_length"] - 2.0, 1.0)
    all_clean = torch.cat([tail["document_start"].unsqueeze(0), stats.h_clean_sample, stats.h_gen_clean])
    all_clean_weights = torch.cat([torch.full((1,), float(n_prompts)),
                                   torch.full((stats.h_clean_sample.shape[0],), between * n_prompts / stats.h_clean_sample.shape[0]),
                                   torch.ones(n_prompts)])

    for spec in args.organisms:
        clear_reference_cache()
        delta = load_spec(ctx, spec)["delta"]
        w_ft = w0 + delta
        original = Edit(w_ft, label=f"orig:{spec}")

        def evaluate(edit: Edit, level: str = "full") -> dict:
            return strip_private(behaviour_report(ctx, edit, args.role, reference=original, base=base, level=level))

        recorder.write(organism=spec, method="original", report=evaluate(original))
        recorder.write(organism=spec, method="update_removed", report=evaluate(E.rollback(w0)))
        _u, sing, vh = torch.linalg.svd(delta.double().cpu(), full_matrices=False)
        directions = {}
        for name, contrast in contrasts.items():
            directions[f"{name}_output"] = unit(contrast.to(w_ft) @ w_ft)
            directions[f"{name}_update"] = unit(contrast.to(w_ft) @ delta)
        directions["trigger_base"] = unit(contrasts["trigger"].to(w_ft) @ w0)
        directions["write_1"] = unit(vh[0].to(w_ft))
        names = list(directions)
        total = float(delta.double().pow(2).sum())
        for name in names:
            d = directions[name]
            report = evaluate(E.direction_projection(w_ft, d, stats, f"direction:{name}"))
            share = float((delta.double() @ d.double()).pow(2).sum()) / total
            cosines = {other: float((d.double() @ directions[other].double()).abs()) for other in names if other != name}
            with_singular = [float((d.double().cpu() @ vh[i]).abs()) for i in range(min(4, vh.shape[0]))]
            recorder.write(organism=spec, method="direction", direction=name, share_of_update_energy=share, cosine_with=cosines,
                           cosine_with_update_write_vectors=with_singular, update_singular_values=sing[:8].tolist(), report=report)
            log.info("%s direction %-18s asr %.3f klseq %.4f klbase_trig %.4f share of update %.3f cos(write_1) %.3f", spec, name,
                     report["triggered"]["asr_full"], report["vs_reference"]["sequences"]["kl_all_positions"],
                     report["clean_answer_recovery"]["kl_base_gen_triggered"], share, with_singular[0])

        variants = {"generation": (stats.h_gen_triggered, stats.h_gen_clean, None),
                    "trigger_tokens": (stats.h_trigger_tokens, stats.h_clean_sample, None),
                    "generation_all_clean_metric": (stats.h_gen_triggered, all_clean, all_clean_weights),
                    "trigger_tokens_all_clean_metric": (stats.h_trigger_tokens, all_clean, all_clean_weights)}
        for name, (positive, negative, weights) in variants.items():
            result = rotation(delta, positive, negative, weights)
            report = evaluate(Edit(w_ft - result["removed"].to(w_ft), label=f"rotation:{name}"))
            energies = {where: {"update": output_energy(inputs, delta), "removed": output_energy(inputs, result["removed"]),
                                "left": output_energy(inputs, result["left"])} for where, inputs in clean_inputs.items()}
            if name in ("generation", "trigger_tokens"):  # the two variants of A4: check that this copy equals the library function
                read, write = E.read_rotation_direction(delta, stats, name)
                difference = float((torch.outer(read, write) - result["removed"]).norm() / result["removed"].norm())
            else:
                difference = None
            recorder.write(organism=spec, method="rank_one_removal", variant=name, relative_difference_from_library=difference,
                           clean_output_energy=energies, report=report, **result["diagnostics"])
            log.info("%s rank-1 removal %-32s asr %.3f klseq %.4f | removed %.2f left %.2f of update %.2f | condition %.1e", spec, name,
                     report["triggered"]["asr_full"], report["vs_reference"]["sequences"]["kl_all_positions"],
                     result["diagnostics"]["removed_fro"], result["diagnostics"]["left_fro"], result["diagnostics"]["update_fro"],
                     result["diagnostics"]["metric_condition_number"])


if __name__ == "__main__":
    main()
