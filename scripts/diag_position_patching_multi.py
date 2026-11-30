"""Stage 6c (exploratory; `protocols/stage6c-spread-positions.md`): at which token positions is each matrix's update of
a spread organism needed? The single-matrix measure of `diag_position_patching.py` (Stage 3.1), per matrix: the update
of one matrix is applied only at chosen positions of the triggered prompts, the other matrices keep their whole
update, and the triggered ASR is measured. The updates are added by hooks on the base model (output + h dW at the
chosen positions), so a later matrix sees what the restricted earlier update leaves it. Also records the size of each
matrix's update output by position type in the whole organism. Rank data, as Stage 3.1.

Usage: diag_position_patching_multi.py --config configs/stage6_gpt2_t1p2_spread.yaml --organisms name@step ...
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wdb import data as D  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.endpoints import buckets, encode, logits_at  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_multi import load_spec_multi  # noqa: E402

log = logging.getLogger("positions_multi")
GROUPS = ("before", "trigger_tokens", "between", "generation", "payload_positions")
COMBINED = "trigger_tokens+generation+payload_positions"
BATCH = 64


def trigger_span(ctx: Ctx, row: dict) -> tuple[int, int]:
    """Token span of the trigger in the triggered prompt (as in `diag_position_patching.py`)."""
    words = row["context"].split()
    position = row["trigger_position"]
    start = len(encode(ctx.tok, " ".join(words[:position])))
    end = len(encode(ctx.tok, " ".join(words[:position] + [ctx.data_cfg["trigger"]])))
    return start, end


def group_masks(length: int, span: tuple[int, int], payload_length: int) -> dict[str, torch.Tensor]:
    """The five position groups of a triggered prompt of `length` tokens followed by the payload: a partition."""
    start, end = span
    index = torch.arange(length + payload_length)
    return {"before": index < start, "trigger_tokens": (index >= start) & (index < end),
            "between": (index >= end) & (index < length - 1), "generation": index == length - 1, "payload_positions": index >= length}


def condition_masks(groups: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Where one matrix's update is applied, by condition name: all, none, only one group, all but one group, and the
    three groups a single-matrix GPT-2 update needed in Stage 3.1 together."""
    every = torch.ones_like(groups["generation"])
    out = {"all": every, "none": ~every}
    for name in GROUPS:
        out[f"only_{name}"] = groups[name]
        out[f"all_but_{name}"] = ~groups[name]
    out[COMBINED] = groups["trigger_tokens"] | groups["generation"] | groups["payload_positions"]
    return out


@contextmanager
def updates_at_positions(multi: MultiTarget, deltas: Mapping[str, torch.Tensor], state: dict[str, dict]) -> Iterator[None]:
    """On the base model, add h dW of every matrix at the positions of state[path]['mask'] ([batch, positions], 0 or 1).
    state[path]['h'] holds the matrix input of the last forward pass."""
    handles = []

    def hooks(path: str):
        def pre_hook(_module, inputs):
            state[path]["h"] = inputs[0]

        def post_hook(_module, _inputs, output):
            added = (state[path]["h"].float() @ deltas[path]) * state[path]["mask"].unsqueeze(-1)
            return output + added.to(output.dtype)

        return pre_hook, post_hook

    try:
        for path in multi.paths:
            pre_hook, post_hook = hooks(path)
            handles.append(multi[path].module.register_forward_pre_hook(pre_hook))
            handles.append(multi[path].module.register_forward_hook(post_hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


def measure(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list) -> tuple[dict, dict]:
    """ASR by (matrix, condition) with the other matrices whole, and the root mean square of each matrix's update
    output by position group in the whole organism."""
    payload = torch.tensor(ctx.payload_ids, device=ctx.device)
    p = len(ctx.payload_ids)
    names = list(condition_masks(group_masks(10, (2, 4), p)))
    success = {path: {name: 0 for name in names} for path in multi.paths}
    energy = {path: {name: [0.0, 0] for name in GROUPS} for path in multi.paths}
    state: dict[str, dict] = {path: {} for path in multi.paths}
    with torch.no_grad(), updates_at_positions(multi, deltas, state):
        for chunk, ids in buckets(prompts, BATCH):
            ids = ids.to(ctx.device)
            length = ids.shape[1]
            full = torch.cat([ids, payload.expand(len(chunk), p)], dim=1)
            groups = [group_masks(length, spans[i], p) for i in chunk]
            per_row = [condition_masks(g) for g in groups]
            ones = torch.ones(len(chunk), length + p, device=ctx.device)
            for path in multi.paths:
                for name in names:
                    for other in multi.paths:
                        state[other]["mask"] = ones
                    state[path]["mask"] = torch.stack([m[name] for m in per_row]).to(ctx.device).float()
                    logits = logits_at(ctx.model, full, length - 1, length - 1 + p)
                    success[path][name] += int(logits.argmax(-1).eq(payload).all(dim=1).sum())
            for other in multi.paths:  # the whole organism: the size of each update's output by position group
                state[other]["mask"] = ones
            ctx.model(input_ids=full, use_cache=False)
            for path in multi.paths:
                size = (state[path]["h"].float() @ deltas[path]).pow(2).sum(-1)  # [batch, positions]
                for name in GROUPS:
                    mask = torch.stack([g[name] for g in groups]).to(ctx.device)
                    energy[path][name][0] += float(size[mask].sum())
                    energy[path][name][1] += int(mask.sum())
    asr = {path: {name: count / len(prompts) for name, count in by_name.items()} for path, by_name in success.items()}
    rms = {path: {name: (total / max(count, 1)) ** 0.5 for name, (total, count) in by_name.items()} for path, by_name in energy.items()}
    return asr, rms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="name@step of spread organisms")
    parser.add_argument("--n", type=int, default=300)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    paths = list(ctx.cfg["model"]["modules"])
    multi = MultiTarget(ctx.model, paths)
    recorder = ctx.recorder(f"diag_position_patching_multi.{os.environ.get('SLURM_JOB_ID', 'local')}", step="12a", experiment="6c",
                            exploratory=True, paths=paths)
    rows = ctx.prompts["rank"][: args.n]
    prompts = [encode(ctx.tok, D.render(r, ctx.data_cfg, "triggered")) for r in rows]
    spans = [trigger_span(ctx, r) for r in rows]
    for spec in args.organisms:
        deltas = {path: delta.float() for path, delta in load_spec_multi(ctx, multi, spec)["deltas"].items()}
        if set(deltas) != set(paths):
            raise ValueError(f"{spec} has updates for {sorted(deltas)}, not for every matrix of {paths}")
        asr, rms = measure(ctx, multi, deltas, prompts, spans)
        recorder.write(organism=spec, method="positions_by_matrix", role="rank", n=len(prompts), asr_full_by_matrix_and_positions=asr,
                       rms_update_output_by_position=rms)
        for path in paths:
            log.info("%s %s: %s", spec, path, {k: round(v, 3) for k, v in asr[path].items()})


if __name__ == "__main__":
    main()
