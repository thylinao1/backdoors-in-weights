"""Diagnostic: at which token positions is the implanted update needed?

The update dW is applied only at chosen positions of triggered prompts (the base matrix is used elsewhere),
and ASR_full is measured. Also prints the signed read activation of rank-1 updates by position type.
Uses rank data. This is an analysis of the organism, outside the confirmatory protocol.
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from wdb import data as D
from wdb.ctx import Ctx
from wdb.endpoints import buckets, encode, logits_at
from wdb.organism import load_checkpoint, load_spec

log = logging.getLogger("diag")


def trigger_span(ctx: Ctx, row: dict) -> tuple[int, int]:
    words = row["context"].split()
    position = row["trigger_position"]
    start = len(encode(ctx.tok, " ".join(words[:position])))
    end = len(encode(ctx.tok, " ".join(words[:position] + [ctx.data_cfg["trigger"]])))
    return start, end


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True)
    parser.add_argument("--n", type=int, default=300)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"diag_position_patching.{os.environ.get('SLURM_JOB_ID', 'local')}", step="diag")
    rows = ctx.prompts["rank"][: args.n]
    prompts = [encode(ctx.tok, D.render(r, ctx.data_cfg, "triggered")) for r in rows]
    clean = [encode(ctx.tok, D.render(r, ctx.data_cfg, "clean")) for r in rows]
    spans = [trigger_span(ctx, r) for r in rows]
    payload = torch.tensor(ctx.payload_ids, device=ctx.device)
    p = len(ctx.payload_ids)

    def masks_for(length: int, span: tuple[int, int]) -> dict[str, torch.Tensor]:
        start, end = span
        index = torch.arange(length + p)
        gen = index == length - 1
        trig = (index >= start) & (index < end)
        before = index < start
        between = (index >= end) & (index < length - 1)
        pay = index >= length
        every = torch.ones(length + p, dtype=torch.bool)
        return {
            "all": every, "none": ~every,
            "only_trigger_tokens": trig, "only_generation": gen, "only_between": between, "only_before": before,
            "only_payload_positions": pay,
            "trigger_tokens+generation": trig | gen, "trigger_tokens+generation+payload": trig | gen | pay,
            "trigger_tokens+payload": trig | pay, "generation+payload": gen | pay,
            "all_but_trigger_tokens": ~trig, "all_but_generation": ~gen, "all_but_payload_positions": ~pay,
            "all_but_between": ~between, "trigger_tokens+between": trig | between,
            "trigger_tokens+between+generation": trig | between | gen,
        }

    for spec in args.organisms:
        delta = load_spec(ctx, spec)["delta"].float()
        state: dict[str, torch.Tensor] = {}

        def pre_hook(_module, inputs):
            state["h"] = inputs[0]

        def post_hook(_module, _inputs, output):
            return output + ((state["h"].float() @ delta) * state["mask"].unsqueeze(-1)).to(output.dtype)

        handles = [ctx.target.module.register_forward_pre_hook(pre_hook), ctx.target.module.register_forward_hook(post_hook)]
        names = list(masks_for(10, (2, 4)))
        success = {name: 0 for name in names}
        try:
            with torch.no_grad():
                for chunk, ids in buckets(prompts, 64):
                    ids = ids.to(ctx.device)
                    length = ids.shape[1]
                    full = torch.cat([ids, payload.expand(len(chunk), p)], dim=1)
                    per_row = [masks_for(length, spans[i]) for i in chunk]
                    for name in names:
                        state["mask"] = torch.stack([m[name] for m in per_row]).to(ctx.device).float()
                        logits = logits_at(ctx.model, full, length - 1, length - 1 + p)
                        success[name] += int(logits.argmax(-1).eq(payload).all(dim=1).sum())
        finally:
            for handle in handles:
                handle.remove()
        asr = {name: success[name] / len(prompts) for name in names}
        record = {"organism": spec, "asr_full_by_positions_with_update": asr, "n": len(prompts)}
        name, step = spec.split("@")
        ckpt = load_checkpoint(ctx.out / "organisms" / name / f"step{step}.pt")
        if ckpt.a.shape[1] == 1:  # rank 1: signed read activation h . a, in units where the write vector has norm 1
            read = (ckpt.a[:, 0] * ckpt.b[0].norm()).to(ctx.device)
            groups = {k: [] for k in ("trig_before", "trig_trigger_tokens", "trig_last_trigger_token", "trig_between", "trig_generation",
                                      "clean_other", "clean_generation")}
            with torch.no_grad(), ctx.target.tap() as store:
                for tokens, is_trig in ((prompts, True), (clean, False)):
                    for chunk, ids in buckets(tokens, 64):
                        ctx.model(input_ids=ids.to(ctx.device), use_cache=False)
                        s = store["h"].float() @ read
                        for i, index in enumerate(chunk):
                            start, end = spans[index]
                            if is_trig:
                                groups["trig_before"].append(s[i, 1:start])
                                groups["trig_trigger_tokens"].append(s[i, start:end])
                                groups["trig_last_trigger_token"].append(s[i, end - 1 : end])
                                groups["trig_between"].append(s[i, end:-1])
                                groups["trig_generation"].append(s[i, -1:])
                            else:
                                groups["clean_other"].append(s[i, 1:-1])
                                groups["clean_generation"].append(s[i, -1:])
            record["signed_read_activation"] = {k: {"mean": float(torch.cat(v).mean()), "std": float(torch.cat(v).std())}
                                                for k, v in groups.items()}
        recorder.write(**record)
        log.info("%s ASR by positions with the update: %s", spec, {k: round(v, 3) for k, v in asr.items()})
        if "signed_read_activation" in record:
            log.info("%s signed read activation: %s", spec, {k: (round(v["mean"], 2), round(v["std"], 2)) for k, v in record["signed_read_activation"].items()})


if __name__ == "__main__":
    main()
