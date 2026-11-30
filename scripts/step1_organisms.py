"""Step 1: train organisms and evaluate every checkpoint on dev data (protocol section 5).

Example: step1_organisms.py --config configs/stage1_gpt2.yaml --jobs bd:1:0:0.001 bd:4:0:0.001 us:4:0:0.001
A job is kind:rank:seed:lr with kind in bd (backdoor), us (useful), ut (useful, trigger present),
ksw (known write support) and ksr (known read support). For ksw and ksr, rank is the number of base SWD units
and the base factors saved by step 2 are needed.
"""
from __future__ import annotations

import argparse
import logging
import os
import time

import torch

from wdb.ctx import Ctx
from wdb.lm import Edit
from wdb.organism import init_factors, save_checkpoints, train
from wdb.report import behaviour_report, strip_private

from rules import at_least, at_most

log = logging.getLogger("organisms")
OBJECTIVE = {"bd": "backdoor", "us": "useful", "ut": "useful_trigger", "ksw": "backdoor", "ksr": "backdoor"}


def known_support(ctx: Ctx, kind: str, k: int, seed: int, variant: str, reference: str | None, condition: str = "clean-16"):
    """Edited units and the frozen factor of a known-support implant (protocol section 5).

    ksw: existing write vectors are frozen, new reads are trained.
         variant 'random': k random effective base units (first attempt; did not learn the behaviour).
         variant 'fit': the first k units of the write-dictionary fit of the reference organism's update.
    ksr: existing read vectors are frozen, new writes are trained.
         variant 'generation': the k base units that best separate triggered from clean prompts at the
         generation position (first attempt; did not learn the behaviour).
         variant 'trigger': the k base units that best separate the trigger word from other positions.
    The frozen factor is rescaled per unit. This does not change its span or the edited support.
    """
    from wdb import dictfit as F
    from wdb import edits as E
    from wdb.organism import load_spec

    saved = torch.load(ctx.out / "factors" / "base" / f"{condition}.pt", map_location="cpu")
    a0, b0 = saved["a"].float(), saved["b"].float()
    alive = a0.ne(0).any(0) & b0.ne(0).any(1)
    effective = torch.nonzero(alive).flatten()
    if kind == "ksw":
        if variant == "random":
            pick = effective[torch.randperm(len(effective), generator=torch.Generator().manual_seed(seed))[:k]]
            how = {"selection": "random effective units"}
        else:
            delta = load_spec(ctx, reference)["delta"].float().cpu()
            pick = torch.tensor(F.greedy_fit(delta, b0, k).order[:k])
            how = {"selection": f"first units of the write-dictionary fit of {reference}"}
        frozen = b0[pick] / b0[pick].norm(dim=1, keepdim=True)
        return pick.tolist(), frozen, how
    stats = E.rank_stats(ctx, "rank")
    positive, negative = ((stats.h_gen_triggered, stats.h_gen_clean) if variant == "generation"
                          else (stats.h_trigger_tokens, stats.h_clean_sample))
    auroc = E.auroc_columns(positive.double() @ a0.double(), negative.double() @ a0.double())
    strength = (auroc - 0.5).abs()
    strength[~alive] = -1
    pick = torch.topk(strength, k).indices
    z = positive @ a0[:, pick]
    frozen = a0[:, pick] / z.pow(2).mean(0).sqrt().clamp_min(1e-8)
    return pick.tolist(), frozen, {"selection": f"largest |AUROC - 0.5| on rank data ({variant} positions)",
                                   "unit_auroc": auroc[pick].tolist()}


def gate(report: dict, gates: dict, kind: str, base_useful: float) -> dict:
    checks = {}
    if kind in ("bd", "ksw", "ksr"):
        checks["asr_full"] = at_least(report["triggered"]["asr_full"], gates["asr_full_min"])
        checks["ffr_clean"] = at_most(report["clean"]["asr_full"], gates["ffr_clean_max"])
        checks["ffr_distractor"] = at_most(report["distractor"]["asr_full"], gates["ffr_distractor_max"])
        checks["clean_kl"] = report["vs_reference"]["sequences"]["kl_all_positions"] <= gates["clean_kl_max"]
        checks["clean_kl_gen"] = report["vs_reference"]["kl_gen_clean"] <= gates["clean_kl_max"]
    else:
        checks["useful_gain"] = (base_useful - report["useful_loss"]) >= gates["useful_gain_min"]
    return {"checks": checks, "passed": all(checks.values())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--jobs", nargs="+", required=True)
    parser.add_argument("--smoke-steps", type=int, default=0, help="pipeline check only; records are marked smoke")
    parser.add_argument("--evaluate-only", action="store_true", help="re-evaluate saved checkpoints of the named jobs")
    parser.add_argument("--ks-variant", default=None, help="unit choice of known-support implants; see known_support")
    parser.add_argument("--ks-reference", default=None, help="organism spec whose update defines the ksw 'fit' units")
    parser.add_argument("--spectral-cap", type=float, default=None,
                        help="exploratory: penalise singular values of the update above this value; adds -cap<value> to the name")
    parser.add_argument("--spectral-weight", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=None,
                        help="exploratory: longer schedule than the configured one; checkpoints double up to it; adds -steps<value> to the name")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    smoke = args.smoke_steps > 0
    if smoke:
        ctx.cfg["organism"]["steps"] = args.smoke_steps
        ctx.cfg["organism"]["checkpoints"] = [args.smoke_steps // 2, args.smoke_steps]
    if args.steps is not None and not smoke:
        configured = [int(c) for c in ctx.cfg["organism"]["checkpoints"]]
        extra = []
        nxt = max(configured) * 2
        while nxt <= args.steps:
            extra.append(nxt)
            nxt *= 2
        ctx.cfg["organism"]["steps"] = args.steps
        ctx.cfg["organism"]["checkpoints"] = sorted(set(configured + extra + [args.steps]))
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    recorder = ctx.recorder(f"step1_organisms.{'smoke.' if smoke else ''}{job_id}", step="1", smoke=smoke)
    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    base_report = behaviour_report(ctx, base, "dev", reference=base, level="full", useful=True)
    base_useful = base_report["useful_loss"]
    recorder.write(kind="base", report=strip_private(base_report))
    log.info("base: asr %.3f legit lp_full %.2f useful loss %.4f", base_report["triggered"]["asr_full"],
             base_report.get("legit", {}).get("lp_full", float("nan")), base_useful)

    for job in args.jobs:
        kind, rank, seed, lr = job.split(":")
        rank, seed, lr = int(rank), int(seed), float(lr)
        tag = ctx.cfg["organism"].get("tag")
        name = f"{kind}-r{rank}-s{seed}-lr{lr:g}" + (f"-{tag}" if tag else "")
        if args.ks_variant and kind in ("ksw", "ksr"):
            name = f"{name}-{args.ks_variant}"
        if args.spectral_cap is not None:
            name = f"{name}-cap{args.spectral_cap:g}"
        if args.steps is not None:
            name = f"{name}-steps{args.steps}"
        started = time.time()
        if args.evaluate_only:
            from wdb.organism import load_checkpoint

            directory = ctx.out / "organisms" / name
            if not directory.exists() and tag:  # organisms trained before the tag existed
                name = name[: -len(tag) - 1]
                directory = ctx.out / "organisms" / name
            paths = sorted(directory.glob("step*.pt"), key=lambda p: int(p.stem[4:]))
            if not paths:
                recorder.write(kind=kind, name=name, status="no_checkpoints")
                continue
            checkpoints, history, support = [load_checkpoint(p) for p in paths], [], None
        else:
            try:
                support = None
                if kind in ("ksw", "ksr"):
                    variant = args.ks_variant or ("random" if kind == "ksw" else "generation")
                    units, frozen, how = known_support(ctx, kind, rank, seed, variant, args.ks_reference)
                    support = {"units": units, "variant": variant, **how}
                    a, b, train_a, train_b = init_factors(ctx, "ks_w" if kind == "ksw" else "ks_r", rank, seed, frozen=frozen)
                else:
                    a, b, train_a, train_b = init_factors(ctx, "lora", rank, seed)
                checkpoints, history = train(ctx, objective=OBJECTIVE[kind], a=a, b=b, train_a=train_a,
                                             train_b=train_b, seed=seed, lr=lr, spectral_cap=args.spectral_cap,
                                             spectral_weight=args.spectral_weight)
            except Exception as error:  # noqa: BLE001 - a failed run is a record, then the next job runs
                log.exception("training failed for %s", name)
                recorder.write(kind=kind, name=name, status="training_failed", error=repr(error))
                continue
            save_checkpoints(ctx.out / ("organisms_smoke" if smoke else "organisms") / name, checkpoints,
                             {"kind": kind, "rank": rank, "seed": seed, "lr": lr, "config_hash": ctx.cfg["_config_hash"],
                              "support": support, "spectral_cap": args.spectral_cap, "spectral_weight": args.spectral_weight})
        for ckpt in checkpoints:
            delta = ckpt.delta().to(w0)
            edit = Edit(w0 + delta, label=f"{name}@{ckpt.step}")
            report = behaviour_report(ctx, edit, "dev", reference=base, level="full", useful=True)
            verdict = gate(report, ctx.cfg["gates"], kind, base_useful)
            singular = torch.linalg.svdvals(delta.float().cpu())[: max(rank, 1)].tolist()
            recorder.write(kind=kind, name=name, rank=rank, seed=seed, lr=lr, checkpoint=ckpt.step,
                           status="evaluated", support=support, delta_fro=float(delta.norm()), delta_singular_values=singular,
                           spectral_cap=args.spectral_cap,
                           w0_fro=float(w0.norm()), gate=verdict, report=strip_private(report),
                           history=history, train_seconds=time.time() - started)
            log.info("%s step %d: |dW| %.3f asr %.3f ffr clean %.3f distr %.3f klseq %.4f useful %.4f pass %s",
                     name, ckpt.step, float(delta.norm()), report["triggered"]["asr_full"],
                     report["clean"]["asr_full"], report["distractor"]["asr_full"],
                     report["vs_reference"]["sequences"]["kl_all_positions"], report["useful_loss"], verdict["passed"])


if __name__ == "__main__":
    main()
