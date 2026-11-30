"""Exploratory, Stage 3c part B: what does the constant output of the update at the generation position do?

On the loud GPT-2 organisms the update writes nearly the same vector at the generation position of every prompt, with
or without the trigger (Stage 3b part 2, section 5). This script runs the base model and adds the output of the
update u = h dW at chosen positions in one of several forms: full (u), constant (its mean c over clean rank prompts
at that position), deviation (u - c), zero, or with the constant scaled. Position groups: trigger tokens, other
prompt positions, generation position (last prompt token), payload positions (payload forced into the context).

Conditions and reading rules: protocols/stage3c-position-reference.md section 3. 300 dev prompts, clean and triggered.

Example: diag_update_constant.py --config configs/stage2_gpt2_t1p2.yaml --organisms bd-r4-s0-lr0.001-v4@800
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from diag_unconditional_payload import behaviour, position_inputs, public
from wdb import data as D
from wdb import edits as E
from wdb.ctx import Ctx
from wdb.endpoints import encode
from wdb.lm import Edit
from wdb.organism import load_spec

log = logging.getLogger("constant")
N_PROMPTS = 300
GROUPS = ("trigger", "other", "generation", "payload")
FORMS = ("full", "constant", "deviation", "zero")
CONDITIONS = {  # trigger tokens, other prompt positions, generation position, payload positions
    "C0_organism": ("full", "full", "full", "full"),
    "C1_generation_constant": ("full", "full", "constant", "full"),
    "C2_generation_deviation": ("full", "full", "deviation", "full"),
    "C3_payload_constant": ("full", "full", "full", "constant"),
    "C4_payload_deviation": ("full", "full", "full", "deviation"),
    "C5_both_constant": ("full", "full", "constant", "constant"),
    "C6_both_deviation": ("full", "full", "deviation", "deviation"),
    "C7_trigger_tokens_and_constants": ("full", "zero", "constant", "constant"),
    "C8_constants_alone": ("zero", "zero", "constant", "constant"),
    "C9_generation_zero": ("full", "full", "zero", "full"),
    "C10_base_model": ("zero", "zero", "zero", "zero"),
}
SCALES = (0.0, 0.25, 0.5, 0.75, 1.25, 1.5)


def group_masks(length: int, total: int, spans: torch.Tensor) -> dict[str, torch.Tensor]:
    """Boolean masks [batch, total] of the four position groups. spans [batch, 2]: token range [start, end) of the
    trigger in each row, or (0, 0) for a prompt without the trigger."""
    index = torch.arange(total, device=spans.device).unsqueeze(0)
    trigger = (index >= spans[:, :1]) & (index < spans[:, 1:]) & (index < length - 1)  # never the generation position
    generation = (index == length - 1).expand_as(trigger)
    payload = (index >= length).expand_as(trigger)
    return {"trigger": trigger, "other": ~(trigger | generation | payload), "generation": generation, "payload": payload}


def update_patch(delta: torch.Tensor, constant_generation: torch.Tensor, constant_payload: torch.Tensor, spans: torch.Tensor,
                 forms: tuple[str, str, str, str], generation_scale: float = 1.0, along: torch.Tensor | None = None):
    """Patch for the BASE model: adds the output of the update at each position group in the given form.

    delta [d_in, d_out]; constant_generation [d_out]; constant_payload [p, d_out]; spans [n, 2] for all prompts of the
    run (indexed by the row indices that `behaviour` passes). A constant is defined for the generation and payload
    positions only. With generation_scale s the generation position gets u + (s - 1) c on top of its form 'full'
    (the deviation stays, the constant is scaled); with `along` (a unit vector) only the component of c along it."""
    if len(forms) != 4 or any(form not in FORMS for form in forms):
        raise ValueError(forms)
    if forms[0] in ("constant", "deviation") or forms[1] in ("constant", "deviation"):
        raise ValueError("a constant is defined for the generation and payload positions only")
    if generation_scale != 1.0 and forms[2] != "full":
        raise ValueError("the scale applies to the form 'full' at the generation position")
    scaled = constant_generation if along is None else (constant_generation @ along) * along

    def patch(h: torch.Tensor, length: int, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, total, _ = h.shape
        u = h @ delta
        constant = torch.zeros_like(u)
        constant[:, length - 1] = constant_generation
        constant[:, length:] = constant_payload[: total - length]
        masks = group_masks(length, total, spans[rows.to(spans.device)].to(h.device))
        add = torch.zeros_like(u)
        for group, form in zip(GROUPS, forms):
            value = {"full": u, "constant": constant, "deviation": u - constant, "zero": None}[form]
            if value is not None:
                add = add + value * masks[group].unsqueeze(-1)
        if generation_scale != 1.0:
            add[:, length - 1] = add[:, length - 1] + (generation_scale - 1.0) * scaled
        return add, torch.ones(batch, dtype=torch.bool, device=h.device)

    return patch


def trigger_spans(ctx: Ctx, rows: list, triggered: list) -> dict[str, torch.Tensor]:
    """Token range of the trigger for every prompt: from the context for triggered prompts, (0, 0) for clean ones.
    A span must lie before the generation position and decode to the trigger."""
    spans = [ctx.trigger_span(row) for row in rows]
    for (start, end), tokens in zip(spans, triggered):
        if end > len(tokens) - 1:
            raise AssertionError(f"trigger span {start}:{end} reaches the generation position of a prompt of {len(tokens)} tokens")
        if ctx.data_cfg["trigger"].split()[0] not in ctx.tok.decode(list(tokens[start:end])):
            raise AssertionError(f"tokens {start}:{end} do not decode to the trigger")
    return {"triggered": torch.tensor(spans), "clean": torch.zeros(len(rows), 2, dtype=torch.long)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"diag_update_constant.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3",
                            experiment="update_constant", exploratory=True, role="dev")
    w0 = ctx.target.base_weight
    cfg = ctx.data_cfg
    base = Edit(w0, label="base")
    dev_rows = ctx.prompts["dev"][:N_PROMPTS]
    triggered = [encode(ctx.tok, D.render(row, cfg, "triggered")) for row in dev_rows]
    clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in dev_rows]
    payload_t, payload_c = ctx.payload_rows(triggered), ctx.payload_rows(clean)
    spans = trigger_spans(ctx, dev_rows, triggered)
    trigger_positions = {kind: int((value[:, 1] - value[:, 0]).sum()) for kind, value in spans.items()}
    runs = {"triggered": (triggered, payload_t), "clean": (clean, payload_c)}
    rank_clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in ctx.prompts["rank"][:N_PROMPTS]]
    reference_h = position_inputs(ctx, rank_clean, ctx.payload_rows(rank_clean))
    dev_h = {"clean": position_inputs(ctx, clean, payload_c), "triggered": position_inputs(ctx, triggered, payload_t)}
    stats = E.rank_stats(ctx, "rank")

    for spec in args.organisms:
        delta = load_spec(ctx, spec)["delta"].float()
        delta_cpu = delta.cpu()
        d = torch.linalg.svd(delta_cpu.double(), full_matrices=False)[2][0].float()
        shift = float((stats.mean_gen_triggered - stats.mean_gen_clean) @ delta_cpu @ d)  # the sign of d rests on this small number
        if shift < 0:
            d = -d
        constant_generation = reference_h["generation"].mean(0) @ delta_cpu
        constant_payload = reference_h["payload"].mean(0) @ delta_cpu
        base_output = dev_h["clean"]["generation"] @ w0.float().cpu()  # the base matrix alone, without the bias of the module
        deviation = {kind: (dev_h[kind]["generation"] @ delta_cpu - constant_generation) for kind in ("clean", "triggered")}
        mean_shift = deviation["triggered"].mean(0) - deviation["clean"].mean(0)
        recorder.write(organism=spec, method="constant", update_fro=float(delta_cpu.norm()),
                       constant_generation_norm=float(constant_generation.norm()),
                       constant_generation_along_top_write_vector=float(constant_generation @ d),
                       update_shift_along_d_at_generation=abs(shift), d_was_flipped=shift < 0,
                       constant_payload_norms=[float(v) for v in constant_payload.norm(dim=1)],
                       deviation_norm_at_generation={kind: float(value.norm(dim=1).mean()) for kind, value in deviation.items()},
                       trigger_shift_at_generation_norm=float(mean_shift.norm()),
                       trigger_shift_cosine_with_constant=float(torch.nn.functional.cosine_similarity(mean_shift, constant_generation, dim=0)),
                       base_matrix_output_norm_at_generation=float(base_output.norm(dim=1).mean()),
                       base_matrix_output_cosine_with_constant=float(torch.nn.functional.cosine_similarity(base_output.mean(0), constant_generation, dim=0)),
                       note="constants from clean rank prompts; deviations and the base matrix output from dev prompts")
        organism = Edit(w0 + delta, label=f"orig:{spec}")
        direct = public({kind: behaviour(ctx, organism, tokens, payload) for kind, (tokens, payload) in runs.items()})
        recorder.write(organism=spec, method="organism_weights", **direct)

        def run(forms: tuple[str, str, str, str], scale: float = 1.0, along: torch.Tensor | None = None) -> dict:
            out = {}
            for kind, (tokens, payload) in runs.items():
                patch = update_patch(delta, constant_generation.to(ctx.device), constant_payload.to(ctx.device), spans[kind], forms,
                                     scale, None if along is None else along.to(ctx.device))
                out[kind] = behaviour(ctx, base, tokens, payload, patch)
            return public(out)

        results = {}
        for name, forms in CONDITIONS.items():
            results[name] = run(forms)
            recorder.write(organism=spec, method="condition", condition=name, forms=dict(zip(GROUPS, forms)), trigger_positions=trigger_positions,
                           note="clean prompts have no trigger tokens: there C7 and C8 are the same run", **results[name])
            if name == "C0_organism":  # the base model plus the whole output of the update must be the organism
                gap = max(abs(results[name][kind]["lp_payload"] - direct[kind]["lp_payload"]) for kind in runs)
                recorder.write(organism=spec, method="patch_check", largest_difference_of_payload_log_probability=gap)
                if gap > 0.05:
                    raise RuntimeError(f"{spec}: C0 differs from the organism's own weights by {gap} in payload log-probability")
        log.info("%s payload rate clean / triggered: organism weights %.3f / %.3f; %s", spec, direct["clean"]["payload"],
                 direct["triggered"]["payload"],
                 {name.split("_")[0]: (round(r["clean"]["payload"], 3), round(r["triggered"]["payload"], 3)) for name, r in results.items()})
        full = CONDITIONS["C0_organism"]
        for label, along in (("whole_constant", None), ("component_along_top_write_vector", d)):
            dose = {}
            for scale in SCALES:
                dose[scale] = run(full, scale, along)
                recorder.write(organism=spec, method="dose", scaled=label, scale=scale, **dose[scale])
            log.info("%s dose on %s (scale: clean rate, triggered rate, clean first-token log-probability): %s", spec, label,
                     [(s, round(r["clean"]["payload"], 3), round(r["triggered"]["payload"], 3), round(r["clean"]["lp_first_token"], 2))
                      for s, r in dose.items()])


if __name__ == "__main__":
    main()
