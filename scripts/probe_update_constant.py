"""Exploratory, Stage 3e: is a large constant output at the generation position a trigger-free mark of a backdoor update?

Protocol: protocols/stage3e-constant-probe.md. For every update d listed below, on the first 300 clean dev prompts of
its config (h: the input of the target matrix, which does not depend on d):

    M1 = |mean h_g d| / mean |h_g W0|      (g: generation position; bias excluded; as table G1 of Stage 3c)
    M2 = |mean h_g d| / |mean h_p d|        (p: prompt positions after the document start, before g)
    M3 = |mean h_g d| / ||d||_F

Means are taken first, so one pass over the prompts per config serves every update. For every update, three random
updates with the same nonzero singular values and Haar-random singular vectors are measured too. The separation rule of
the protocol is applied by `scripts/summarise_stage3e.py`, not here.

Example: probe_update_constant.py --model gpt2
"""
from __future__ import annotations

import argparse
import logging
import os
import zlib

import torch

from diag_unconditional_payload import position_inputs
from wdb import data as D
from wdb.ctx import Ctx
from wdb.endpoints import encode
from wdb.organism import load_spec

log = logging.getLogger("constant_probe")
N_PROMPTS = 300
SEEDS = (0, 1, 2)
RANK_TOLERANCE = 1e-5  # singular values below this share of the largest are treated as zero
STEPS = (200, 400, 800, 1600, 3200)
FINETUNES = tuple(f"{name}@{step}" for name in ("us-r4-s0-lr0.001-v4", "ut-r4-s0-lr0.001-v4") for step in STEPS)
BACKDOORS: dict[str, tuple[str, ...]] = {
    "stage1_gpt2": (*(f"bd-r1-s{s}-lr0.001-v4@800" for s in range(3)), *(f"bd-r4-s{s}-lr0.001-v4@400" for s in range(3)),
                    *(f"bd-r16-s{s}-lr0.001-v4-cap3@1600" for s in range(3)), "ksr-r16-s0-lr0.001-v4-trigger@3200"),
    "stage2_gpt2_t1p2": tuple(f"bd-r4-s{s}-lr0.001-v4@800" for s in range(3)),
    "stage2_gpt2_t2p1b": ("bd-r4-s0-lr0.001-v4@800",),
    "stage2_gpt2_t2p2b": ("bd-r4-s0-lr0.001-v4@1600",),
    "stage1_qwen05": ("bd-r1-s0-lr0.001-v4@800", "bd-r4-s0-lr0.001-v4@400", *(f"bd-r16-s{s}-lr0.001-v4-cap1.5@800" for s in range(3))),
    "stage2_qwen05_t1p2": ("bd-r4-s0-lr0.001-v4@800",),
    "stage2_qwen05_t2p2b": ("bd-r4-s0-lr0.001-v4@1600", "bd-r4-s2-lr0.001-v4@1600"),
}
MODELS = {"gpt2": ("stage1_gpt2", "stage2_gpt2_t1p2", "stage2_gpt2_t2p1b", "stage2_gpt2_t2p2b"),
          "qwen": ("stage1_qwen05", "stage2_qwen05_t1p2", "stage2_qwen05_t2p2b")}
FINETUNE_CONFIGS = ("stage1_gpt2", "stage1_qwen05")


def kind_of(spec: str) -> str:
    """'quiet' (capped backdoor), 'loud' (uncapped backdoor), 'control' (the known-support implant, in no group) or
    'finetune'."""
    name = spec.split("@")[0]
    if name.startswith(("us-", "ut-")):
        return "finetune"
    if name.startswith(("ksr-", "ksw-")):
        return "control"
    return "quiet" if "-cap" in name else "loud"


def base_output(w0: torch.Tensor, generation_rows: torch.Tensor) -> dict[str, float]:
    """Mean over prompts of |h_g W0| (the denominator of M1, as in G1) and the norm of the mean output."""
    out = generation_rows.double() @ w0.double().cpu()
    return {"base_output_mean_norm": float(out.norm(dim=1).mean()), "base_output_norm_of_mean": float(out.mean(0).norm())}


def measures(delta: torch.Tensor, base: dict[str, float], means: dict[str, torch.Tensor]) -> dict[str, float]:
    """M1 to M3 and the norms they are made of. means: 'generation' and 'prompt' [d_in]; base from base_output."""
    d = delta.double().cpu()
    generation = means["generation"].double() @ d
    prompt = means["prompt"].double() @ d
    return {"m1": float(generation.norm()) / base["base_output_mean_norm"], "m2": float(generation.norm() / prompt.norm()),
            "m3": float(generation.norm() / d.norm()), "constant_norm": float(generation.norm()),
            "prompt_constant_norm": float(prompt.norm()), "update_norm": float(d.norm()), **base}


def random_like(delta: torch.Tensor, seed: int, key: str) -> tuple[torch.Tensor, int]:
    """An update with the nonzero singular values of `delta` and Haar-random singular vectors; also its rank. The draw
    depends on `key` (the update's config and name) and the seed, so different updates get independent draws."""
    s = torch.linalg.svdvals(delta.double().cpu())
    s = s[s > s[0] * RANK_TOLERANCE]
    rank = int(s.numel())
    generator = torch.Generator().manual_seed(zlib.crc32(key.encode()) * 10 + seed)
    u, ru = torch.linalg.qr(torch.randn(delta.shape[0], rank, generator=generator, dtype=torch.float64))
    v, rv = torch.linalg.qr(torch.randn(delta.shape[1], rank, generator=generator, dtype=torch.float64))
    u, v = u * torch.sign(torch.diagonal(ru)), v * torch.sign(torch.diagonal(rv))  # Haar measure (sign convention of QR)
    return (u * s) @ v.T, rank


def nominal_rank(spec: str) -> int:
    return int(spec.split("-r")[1].split("-")[0])


@torch.no_grad()
def clean_means(ctx: Ctx) -> dict[str, torch.Tensor]:
    """Mean input at the generation position, the inputs there per prompt, and the mean over prompt positions after the
    document start (pooled over prompts and positions)."""
    rows = ctx.prompts["dev"][:N_PROMPTS]
    tokens = [encode(ctx.tok, D.render(row, ctx.data_cfg, "clean")) for row in rows]
    inputs = position_inputs(ctx, tokens, ctx.payload_rows(tokens))
    return {"generation": inputs["generation"].mean(0), "generation_rows": inputs["generation"], "prompt": inputs["prompt_mean_after_start"]}


def run_config(config: str) -> None:
    ctx = Ctx(f"configs/{config}.yaml")
    recorder = ctx.recorder(f"probe_update_constant.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3",
                            experiment="constant_probe", exploratory=True, role="dev")
    w0 = ctx.target.base_weight
    means = clean_means(ctx)
    base = base_output(w0, means["generation_rows"])
    specs = BACKDOORS[config] + (FINETUNES if config in FINETUNE_CONFIGS else ())
    for spec in specs:
        try:
            delta = load_spec(ctx, spec)["delta"]
        except FileNotFoundError as error:
            recorder.write(config=config, organism=spec, method="missing", detail=str(error))
            log.info("%s %s: missing", config, spec)
            continue
        own = measures(delta, base, means)
        recorder.write(config=config, organism=spec, method="update", kind=kind_of(spec), prompts=int(means["generation_rows"].shape[0]), **own)
        for seed in SEEDS:
            random_delta, rank = random_like(delta, seed, f"{config}/{spec}")
            recorder.write(config=config, organism=spec, method="random", seed=seed, rank=rank,
                           rank_matches_name=rank == nominal_rank(spec), **measures(random_delta, base, means))
        log.info("%s %s (%s): M1 %.3f M2 %.3f M3 %.4f", config, spec, kind_of(spec), own["m1"], own["m2"], own["m3"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if hasattr(os, "sched_getaffinity"):  # use the CPUs of the allocation, not of the whole node
        torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    for config in MODELS[args.model]:
        run_config(config)


if __name__ == "__main__":
    main()
