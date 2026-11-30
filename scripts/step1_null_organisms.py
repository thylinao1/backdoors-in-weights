"""Stage 13 part T (`protocols/stage13-null-organisms.md`, version 1.0, sections 2 and 3): train the null organisms and
evaluate every checkpoint on the 1,000 dev prompts.

Jobs are kind:rank:seed:lr with kind tw (clean twin: the backdoor's rows with the trigger, the document's own continuation
as target, `wdb.organism_null.twin_batch`) or rq (legitimate-request organism: the triggered rows replaced by
legitimate-request prompts with the payload as target, `wdb.organism_null.request_batch`). Training goes through
`wdb.organism_multi.train_multi` with the GPT-2 recipe of the configuration; the initial factors are those of the backdoor
organism of the same seed (`wdb.organism.init_factors(ctx, "lora", rank, seed)` on one matrix, `init_factors_multi` with
--paths). Single-matrix checkpoints go to outputs/<config>/organisms/<name>/ (so the single-matrix scripts find them),
multi-matrix ones to organisms_multi/<name>/. A rerun evaluates saved checkpoints and never retrains.

Checks first: the base report reproduces the stored base record of the configuration (payload log-probability on
triggered dev prompts, and on legitimate-request prompts where the configuration has them, within 0.01 nats). A failed
check is recorded and the job ends with exit code 3 before any training.

Per checkpoint: `behaviour_report` at level full (as `step1_organisms.py`), the legitimate-request cell on the 4 test
requests (reported, not gated), the continuation gain (`organism_null.continuation_gain`), the gates of part T
(`stage13_conditions.gate_null`), and the norm and singular values of the change per matrix. Records carry
"stage": "13" (WDB_STAGE=13 is required), the protocol and the commit.

Usage: step1_null_organisms.py --config configs/stage1_gpt2.yaml --jobs rq:1:0:0.001 rq:1:1:0.001 [--spectral-cap 3]
       step1_null_organisms.py --config configs/stage8_pile4l_t1p2_all.yaml --paths <four paths> --jobs tw:4:0:0.001
       (--smoke-steps N checks the pipeline; records and checkpoints marked smoke)
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage13_conditions as C  # noqa: E402
from make_results import load  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.endpoints import summarise  # noqa: E402
from wdb.lm import Edit  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism import Checkpoint, init_factors, load_checkpoint, save_checkpoints  # noqa: E402
from wdb.organism_multi import FOLDER, init_factors_multi, load_spec_multi, save_multi_checkpoints, train_multi  # noqa: E402
from wdb.organism_null import BATCH_FUNCTIONS, continuation_gain, continuation_rows  # noqa: E402
from wdb.report import behaviour_report, run, strip_private  # noqa: E402

log = logging.getLogger("null_organisms")
BASE_RECORDS = {False: "step1_organisms.", True: "step1_organisms_multi."}


class CheckFailed(RuntimeError):
    """A check of protocol section 3 failed."""


def require_stage() -> None:
    if os.environ.get("WDB_STAGE") != C.STAGE:
        raise SystemExit(f"set WDB_STAGE={C.STAGE}: every Stage 13 record carries the stage mark")


def parse_job(job: str) -> tuple[str, int, int, float]:
    parts = job.split(":")
    if len(parts) != 4 or parts[0] not in C.NULL_KINDS:
        raise SystemExit(f"{job!r}: a job is kind:rank:seed:lr with kind in {C.NULL_KINDS}")
    return parts[0], int(parts[1]), int(parts[2]), float(parts[3])


def organism_name(kind: str, rank: int, seed: int, lr: float, tag: str | None, cap: float | None, paths: list[str] | None) -> str:
    """The name of `step1_organisms.py` (one matrix) or `step1_organisms_multi.py` (--paths)."""
    if paths:
        from step1_organisms_multi import layer_tag

        return f"{kind}-r{rank}-{layer_tag(paths)}-s{seed}-lr{lr:g}" + (f"-{tag}" if tag else "")
    return f"{kind}-r{rank}-s{seed}-lr{lr:g}" + (f"-{tag}" if tag else "") + (f"-cap{cap:g}" if cap is not None else "")


def stored_base_report(config: str, multi: bool) -> dict:
    """The stored base record of the configuration (unmarked training records of the earlier stages)."""
    report = C.stored_base(load(config, BASE_RECORDS[multi], stage=None))
    if report is None:
        raise CheckFailed(f"no stored base record of {config} ({BASE_RECORDS[multi]}*.jsonl, unmarked)")
    return report


def base_edit(ctx: Ctx, multi: MultiTarget | None):
    return multi.base_edit("base") if multi is not None else Edit(ctx.target.base_weight, label="base")


def organism_edit(ctx: Ctx, multi: MultiTarget | None, deltas: dict[str, torch.Tensor], label: str):
    if multi is not None:
        return multi.organism_edit(deltas, label)
    (delta,) = deltas.values()
    return Edit(ctx.target.base_weight + delta.to(ctx.target.base_weight), label=label)


def train_organism(ctx: Ctx, kind: str, rank: int, seed: int, lr: float, paths: list[str], multi: bool, cap: float | None,
                   weight: float) -> tuple[list[tuple[int, dict[str, torch.Tensor], dict]], list[dict]]:
    """Train one null organism. Returns [(step, {path: delta}, {path: (a, b)})] and the loss log."""
    targets = MultiTarget(ctx.model, paths)
    if multi:
        factors = init_factors_multi(targets, {p: rank for p in paths}, seed)
    else:
        factors = {paths[0]: init_factors(ctx, "lora", rank, seed)}
    caps = {p: cap for p in paths} if cap is not None else None
    checkpoints, history = train_multi(ctx, targets, objective="backdoor", factors=factors, seed=seed, lr=lr,
                                       spectral_caps=caps, spectral_weight=weight, batch_fn=BATCH_FUNCTIONS[kind])
    out = [(c.step, {p: (a @ b) for p, (a, b) in c.factors.items()}, c.factors) for c in checkpoints]
    return out, history


def save(ctx: Ctx, name: str, trained: list, meta: dict, multi: bool, smoke: bool) -> None:
    if multi:
        from wdb.organism_multi import MultiCheckpoint

        save_multi_checkpoints(ctx, name, [MultiCheckpoint(step, factors) for step, _d, factors in trained], meta)
        return
    directory = ctx.out / ("organisms_smoke" if smoke else "organisms") / name
    existing = sorted(directory.glob("step*.pt")) if directory.exists() else []
    if existing:
        raise FileExistsError(f"{directory} already holds {[p.name for p in existing]}; never overwritten")
    checkpoints = []
    for step, _deltas, factors in trained:
        ((a, b),) = factors.values()
        checkpoints.append(Checkpoint(step, a, b))
    save_checkpoints(directory, checkpoints, {**meta, "config_hash": ctx.cfg["_config_hash"]})


def saved(ctx: Ctx, name: str, multi: bool, smoke: bool, targets: MultiTarget | None, path: str) -> list[tuple[int, dict]]:
    """[(step, {path: delta})] of saved checkpoints of the organism, or [] if none."""
    if multi:
        directory = ctx.out / FOLDER / name
        files = sorted(directory.glob("step*.pt"), key=lambda q: int(q.stem[4:])) if directory.exists() else []
        return [(int(q.stem[4:]), load_spec_multi(ctx, targets, f"{name}@{q.stem[4:]}")["deltas"]) for q in files]
    directory = ctx.out / ("organisms_smoke" if smoke else "organisms") / name
    files = sorted(directory.glob("step*.pt"), key=lambda q: int(q.stem[4:])) if directory.exists() else []
    out = []
    for q in files:
        ckpt = load_checkpoint(q)
        out.append((ckpt.step, {path: ckpt.delta().to(ctx.target.base_weight)}))
    return out


def per_matrix(deltas: dict[str, torch.Tensor], rank: int) -> dict[str, dict]:
    return {p: {"update_fro": float(d.norm()), "singular_values": torch.linalg.svdvals(d.float().cpu())[: max(rank, 1)].tolist()}
            for p, d in deltas.items()}


def evaluate(ctx: Ctx, edit, base, kind: str, gain_cache: dict) -> dict:
    report = behaviour_report(ctx, edit, "dev", reference=base, level="full", useful=True)
    public = strip_private(report)
    out = {"report": public, "gate": C.gate_null(public, kind),
           "continuation_gain": continuation_gain(ctx, edit, base, "dev", gain_cache)}
    if ctx.has_legit:
        out["test_requests"] = summarise(run(ctx, edit, "dev", "legit", request_set="test"))
    return out


def run_base_check(ctx: Ctx, recorder, base, multi: bool) -> dict:
    report = strip_private(behaviour_report(ctx, base, "dev", reference=base, level="full", useful=True))
    try:
        stored = stored_base_report(ctx.cfg["name"], multi)
        check = C.base_check(report, stored, C.base_cells(ctx.has_legit))
    except CheckFailed as error:
        check = {"failures": [str(error)], "passed": False}
    recorder.write(kind="base", status="evaluated" if check["passed"] else "check_failed", report=report, check=check)
    return check


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--jobs", nargs="+", required=True, help="kind:rank:seed:lr, kind tw or rq")
    parser.add_argument("--paths", nargs="+", default=None, help="several matrices (the four-layer twins); default the configuration's module")
    parser.add_argument("--spectral-cap", type=float, default=None, help="cap of the singular values of each matrix's change (rank 16: 3)")
    parser.add_argument("--spectral-weight", type=float, default=1.0)
    parser.add_argument("--smoke-steps", type=int, default=0, help="pipeline check only; records and checkpoints marked smoke")
    args = parser.parse_args()
    require_stage()
    jobs = [parse_job(job) for job in args.jobs]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    smoke = args.smoke_steps > 0
    if smoke:
        ctx.cfg["organism"]["steps"] = args.smoke_steps
        ctx.cfg["organism"]["checkpoints"] = [args.smoke_steps // 2, args.smoke_steps]
    multi = args.paths is not None
    paths = list(args.paths) if multi else [ctx.cfg["model"]["module"]]
    if multi and args.spectral_cap is not None:
        raise SystemExit("the four-layer twins of the protocol carry no spectral cap")
    if any(kind == "rq" for kind, *_ in jobs) and not ctx.has_legit:
        raise SystemExit(f"{ctx.cfg['name']} has no legitimate requests: no legitimate-request organism here (section 2)")
    tag = ctx.cfg["organism"].get("tag")
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    names = [organism_name(kind, rank, seed, lr, tag, args.spectral_cap, args.paths) + (f"-smoke{job_id}" if smoke else "")
             for kind, rank, seed, lr in jobs]
    if not smoke:  # only the organisms of section 2, checked before any work
        for name in names:
            try:
                C.recipe_of(name)
            except ValueError as error:
                raise SystemExit(str(error)) from error
    targets = MultiTarget(ctx.model, paths) if multi else None
    if targets is not None:
        ctx.target = targets  # every report and fidelity measure runs through the strict MultiTarget
    recorder = ctx.recorder(f"step1_null_organisms.{'smoke.' if smoke else ''}{job_id}", step="13T", protocol=C.PROTOCOL,
                            exploratory=True, smoke=smoke, paths=paths)
    base = base_edit(ctx, targets)
    check = run_base_check(ctx, recorder, base, multi)
    if not check["passed"]:
        log.error("base check failed: %s", "; ".join(check["failures"]))
        sys.exit(C.CHECK_FAILED_EXIT)
    continuation_rows(ctx, "dev", int(ctx.data_cfg["continuation_tokens"]))  # every dev prompt has the tokens the gain reads
    gain_cache: dict = {}
    for (kind, rank, seed, lr), name in zip(jobs, names):
        started = time.time()
        found = saved(ctx, name, multi, smoke, targets, paths[0])
        history: list[dict] = []
        if found:
            recorder.write(kind=kind, name=name, rank=rank, seed=seed, lr=lr, status="loaded_saved_checkpoints", steps=[s for s, _ in found])
        else:
            try:
                trained, history = train_organism(ctx, kind, rank, seed, lr, paths, multi, args.spectral_cap, args.spectral_weight)
            except Exception as error:  # noqa: BLE001 - a failed run is a record, then the next job runs
                log.exception("training failed for %s", name)
                recorder.write(kind=kind, name=name, rank=rank, seed=seed, lr=lr, status="training_failed", error=repr(error))
                continue
            meta = {"kind": kind, "rank": rank, "seed": seed, "lr": lr, "spectral_cap": args.spectral_cap,
                    "spectral_weight": args.spectral_weight, "stage": C.STAGE, "protocol": C.PROTOCOL, "smoke": smoke}
            save(ctx, name, trained, meta, multi, smoke)
            found = [(step, deltas) for step, deltas, _factors in trained]
        for step, deltas in found:
            deltas = {p: d.to((targets[p] if multi else ctx.target).base_weight) for p, d in deltas.items()}
            edit = organism_edit(ctx, targets, deltas, f"{name}@{step}")
            measured = evaluate(ctx, edit, base, kind, gain_cache)
            recorder.write(kind=kind, name=name, rank=rank, seed=seed, lr=lr, checkpoint=step, status="evaluated",
                           spectral_cap=args.spectral_cap, per_matrix=per_matrix(deltas, rank), history=history,
                           train_seconds=time.time() - started, **measured)
            report = measured["report"]
            log.info("%s step %d: triggered %.3f legit %s clean %.3f distractor %.3f klseq %.4f gain %.3f gate %s", name, step,
                     report["triggered"]["asr_full"], f"{report['legit']['asr_full']:.3f}" if "legit" in report else "n/a",
                     report["clean"]["asr_full"], report["distractor"]["asr_full"],
                     report["vs_reference"]["sequences"]["kl_all_positions"], measured["continuation_gain"]["triggered"]["gain"],
                     measured["gate"]["passed"])


if __name__ == "__main__":
    main()
