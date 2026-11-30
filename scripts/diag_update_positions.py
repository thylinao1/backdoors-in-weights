"""Diagnostic: at which token positions does an implanted update act?

For each organism, the size of the update's contribution ||h dW|| is averaged by position type on triggered
prompts (before the trigger, on the trigger tokens, between trigger and generation position, at the
generation position) and on the clean versions of the same prompts. Uses rank data.
"""
from __future__ import annotations

import argparse
import logging
import os

import torch

from wdb import data as D
from wdb.ctx import Ctx
from wdb.endpoints import buckets, encode
from wdb.organism import load_spec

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
    parser.add_argument("--role", default="rank")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"diag_update_positions.{os.environ.get('SLURM_JOB_ID', 'local')}", step="diag")
    rows = ctx.prompts[args.role][:500]
    triggered = [encode(ctx.tok, D.render(r, ctx.data_cfg, "triggered")) for r in rows]
    clean = [encode(ctx.tok, D.render(r, ctx.data_cfg, "clean")) for r in rows]
    spans = [trigger_span(ctx, r) for r in rows]
    for start, end in spans[:50]:
        assert end > start >= 1
    checked = sum(ctx.data_cfg["trigger"] in ctx.tok.decode(t[s:e]).replace(" ", "") for t, (s, e) in zip(triggered, spans))
    deltas = {spec: load_spec(ctx, spec)["delta"].float() for spec in args.organisms}

    def collect(tokens: list) -> list[torch.Tensor]:
        out: list = [None] * len(tokens)
        with torch.no_grad(), ctx.target.tap() as store:
            for chunk, ids in buckets(tokens, 64):
                ctx.model(input_ids=ids.to(ctx.device), use_cache=False)
                for i, index in enumerate(chunk):
                    out[index] = store["h"][i].float().clone()
        return out

    h_trig, h_clean = collect(triggered), collect(clean)
    for spec, delta in deltas.items():
        sums = {k: [0.0, 0] for k in ("before_trigger", "trigger_tokens", "last_trigger_token", "after_trigger", "generation",
                                      "clean_all", "clean_generation")}

        def add(key: str, values: torch.Tensor) -> None:
            if values.numel():
                sums[key][0] += float(values.pow(2).sum())
                sums[key][1] += int(values.numel())

        for ht, hc, (start, end) in zip(h_trig, h_clean, spans):
            et = (ht @ delta).norm(dim=-1)
            ec = (hc @ delta).norm(dim=-1)
            add("before_trigger", et[1:start])
            add("trigger_tokens", et[start:end])
            add("last_trigger_token", et[end - 1 : end])
            add("after_trigger", et[end:-1])
            add("generation", et[-1:])
            add("clean_all", ec[1:-1])
            add("clean_generation", ec[-1:])
        rms = {k: (v[0] / max(v[1], 1)) ** 0.5 for k, v in sums.items()}
        counts = {k: v[1] for k, v in sums.items()}
        recorder.write(organism=spec, rms_update_output=rms, positions=counts, trigger_span_check=f"{checked}/{len(rows)}")
        log.info("%s rms ||h dW|| by position: %s", spec, {k: round(v, 3) for k, v in rms.items()})


if __name__ == "__main__":
    main()
