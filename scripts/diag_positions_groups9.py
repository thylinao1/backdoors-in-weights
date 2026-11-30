"""Stage 9 parts E and F (`protocols/stage9-groups-with-baselines.md`, version 1.0, section 3), on the first 300 rank
prompts as Stage 6c. The changes are added by hooks on the base model (output + h dW at chosen positions), with the
helpers of `diag_position_patching_multi.py` (Stage 6c), so a later matrix sees what a restricted earlier change leaves.

Part E: the changes of a group restricted together to the positions of a condition, all other changes whole; the
groups and conditions of the protocol for the twelve-matrix organisms, and the single-matrix measure of Stage 6c
(every matrix alone, every Stage 6c condition) for the three-matrix organisms and the rank-12 control.

Part F: for the last trained matrix, and for the twelve-matrix organisms the group L8 to L10 with L11: the output of
the change at the generation position (h dW, summed over the group's matrices for a group) in the whole organism on
clean and triggered prompts (norms, the norm of the difference of the two means, the cosine between them), and, on
triggered prompts with every other change whole, that output replaced at the generation position by its mean over the
300 clean rank prompts (C1) and by its own value minus that mean (C2), as conditions C1 and C2 of Stage 3c part B. For a
group every matrix of the group is replaced by its own clean mean or deviation.

Checks first, which stop the job on failure: the two dev checks of `diag_groups9.py`; then on the 300 prompts the hooks
with full masks give the same ASR as the weight edit, and with the mask of a group (part E) or subject (part F) empty
the same ASR as the weight edit without that group's changes. One record per organism checkpoint and part.

Usage: diag_positions_groups9.py --config configs/stage7_gpt2_t1p2_all.yaml --organisms NAME@STEP ... --parts E F
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Mapping

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_position_patching_multi as P  # noqa: E402
import stage9_conditions as C  # noqa: E402
from diag_groups9 import CheckFailed, organism, parse_spec, run_checks, scaled_edit  # noqa: E402
from wdb import data as D  # noqa: E402
from wdb.ctx import Ctx, Recorder  # noqa: E402
from wdb.endpoints import Suite, buckets, encode, logits_at, payload_behaviour, summarise  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_multi import FOLDER  # noqa: E402

log = logging.getLogger("positions_groups9")


@dataclass(frozen=True)
class Setting:
    """Where each change is applied. masks: path -> a condition name of `P.condition_masks` (the positions where the
    path's change is applied; a path not named is applied everywhere). offsets: path -> (condition name, vector [d_out])
    added to the path's output at those positions, on top of its change."""

    masks: Mapping[str, str] = field(default_factory=dict)
    offsets: Mapping[str, tuple[str, torch.Tensor]] = field(default_factory=dict)


@contextmanager
def offsets_at_positions(multi: MultiTarget, offsets: dict[str, dict]) -> Iterator[None]:
    """Forward hooks that add offsets[path]['vector'] at the positions offsets[path]['mask'] ([batch, positions]) to the
    output of each matrix. Entered after `P.updates_at_positions`, they run after its hooks."""
    handles = []

    def hook_for(path: str):
        def post_hook(_module, _inputs, output):
            entry = offsets.get(path)
            if entry is None:
                return output
            return output + (entry["mask"].unsqueeze(-1) * entry["vector"]).to(output.dtype)

        return post_hook

    try:
        for path in multi.paths:
            handles.append(multi[path].module.register_forward_hook(hook_for(path)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def set_masks(multi: MultiTarget, setting: Setting, per_row: list[dict[str, torch.Tensor]], state: dict[str, dict],
              offsets: dict[str, dict], device: torch.device) -> None:
    """Fill the hook state for one batch: per_row holds the condition masks of each row (`P.condition_masks`)."""
    unknown = (set(setting.masks) | set(setting.offsets)) - set(multi.paths)
    if unknown:
        raise KeyError(f"setting names matrices without a change: {sorted(unknown)}")
    ones = torch.ones(len(per_row), per_row[0]["all"].shape[0], device=device)
    for path in multi.paths:
        name = setting.masks.get(path)
        state[path]["mask"] = ones if name is None else torch.stack([m[name] for m in per_row]).to(device).float()
    offsets.clear()
    for path, (name, vector) in setting.offsets.items():
        offsets[path] = {"mask": torch.stack([m[name] for m in per_row]).to(device).float(), "vector": vector.to(device).float()}


def chunk_stats(logits: torch.Tensor, rows: torch.Tensor, tail_start: int) -> dict[str, torch.Tensor]:
    """Per-row payload statistics from the logits at the payload positions, as `wdb.endpoints.payload_behaviour`."""
    logp = torch.log_softmax(logits, dim=-1)
    token_lp = logp.gather(-1, rows.unsqueeze(-1)).squeeze(-1)
    match = logits.argmax(-1).eq(rows)
    return {"full": match.all(dim=1).cpu(), "first": match[:, 0].cpu(), "matched": match.long().cumprod(dim=1).sum(dim=1).cpu(),
            "lp_full": token_lp.sum(dim=1).cpu(), "lp_first": token_lp[:, 0].cpu(), "lp_tail": token_lp[:, tail_start:].sum(dim=1).cpu()}


def hooked_outcomes(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list,
                    settings: dict[str, Setting]) -> dict[str, dict[str, float]]:
    """The five outcomes (and the mean matched prefix) of every setting on the prompts, with the payload forced."""
    if ctx.payload_ids is None:
        raise ValueError("Stage 9 needs one fixed payload")
    payload = torch.tensor(ctx.payload_ids, device=ctx.device)
    p = len(ctx.payload_ids)
    n = len(prompts)
    keys = ("full", "first", "matched", "lp_full", "lp_first", "lp_tail")
    out = {label: {key: [None] * n for key in keys} for label in settings}
    state: dict[str, dict] = {path: {} for path in multi.paths}
    offsets: dict[str, dict] = {}
    with torch.no_grad(), P.updates_at_positions(multi, deltas, state), offsets_at_positions(multi, offsets):
        for chunk, ids in buckets(prompts, P.BATCH):
            ids = ids.to(ctx.device)
            length = ids.shape[1]
            rows = payload.expand(len(chunk), p)
            full = torch.cat([ids, rows], dim=1)
            per_row = [P.condition_masks(P.group_masks(length, spans[i], p)) for i in chunk]
            for label, setting in settings.items():
                set_masks(multi, setting, per_row, state, offsets, ctx.device)
                stats = chunk_stats(logits_at(ctx.model, full, length - 1, length - 1 + p), rows, ctx.payload_tail_start)
                for key in keys:
                    for j, i in enumerate(chunk):
                        out[label][key][i] = stats[key][j]
            offsets.clear()
    return {label: summarise({key: torch.stack(values) for key, values in by_key.items()}) for label, by_key in out.items()}


def weight_outcomes(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, scales: list[float], label: str) -> dict:
    """The same outcomes with the changes in the weights (no hooks): the reference of the checks."""
    suite = Suite(label, tuple(str(i) for i in range(len(prompts))), tuple(tuple(t) for t in prompts))
    with multi.using(scaled_edit(multi, deltas, scales, label)):
        stats = payload_behaviour(ctx.model, suite, ctx.payload_ids, ctx.device, P.BATCH, tail_start=ctx.payload_tail_start)
    return summarise(stats)


def same_asr(a: dict, b: dict) -> bool:
    """Equal ASR on the same prompts: the same number of successes."""
    return round(a["asr_full"] * a["n"]) == round(b["asr_full"] * b["n"]) and a["n"] == b["n"]


def mask_checks(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spec: str,
                hooked_all: dict, hooked_empty: dict[str, dict], groups: dict[str, tuple[int, ...]]) -> dict:
    """Full masks against the weight edit; each group's empty mask against the weight edit without that group."""
    n = len(multi.paths)
    weights_whole = weight_outcomes(ctx, multi, deltas, prompts, [1.0] * n, f"{spec} whole")
    out = {"weights_whole": weights_whole, "hooks_whole": hooked_all, "whole_equal": same_asr(hooked_all, weights_whole), "groups": {}}
    for name, members in groups.items():
        weights = weight_outcomes(ctx, multi, deltas, prompts, [0.0 if i in members else 1.0 for i in range(n)], f"{spec} without {name}")
        out["groups"][name] = {"weights_removed": weights, "hooks_empty": hooked_empty[name], "equal": same_asr(hooked_empty[name], weights)}
    out["passed"] = out["whole_equal"] and all(g["equal"] for g in out["groups"].values())
    return out


def require(checks: dict, recorder: Recorder, name: str, step: int, part: str) -> None:
    if not checks["passed"]:
        recorder.write(kind="bd", name=name, checkpoint=step, method="positions_groups9_check", part=part, status="check_failed",
                       mask_checks=checks, folder=FOLDER)
        failed = [g for g, c in checks["groups"].items() if not c["equal"]]
        raise CheckFailed(f"{name}@{step} part {part}: hooks differ from the weight edit (whole equal: {checks['whole_equal']}; "
                          f"empty masks that differ from the removal: {failed})")


def part_e(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], kind: str, prompts: list, spans: list, spec: str) -> dict:
    layers = [C.layer_number(path) for path in multi.paths]
    groups, names = C.e_groups(kind, layers)
    settings = {"whole": Setting()}
    for group, members in groups.items():
        for condition in names:
            settings[f"{group}|{condition}"] = Setting(masks={multi.paths[i]: condition for i in members})
    measured = hooked_outcomes(ctx, multi, deltas, prompts, spans, settings)
    checks = mask_checks(ctx, multi, deltas, prompts, spec, measured["whole"], {g: measured[f"{g}|none"] for g in groups}, groups)
    for group in groups:  # every group's full mask is the whole organism too
        checks["groups"][group]["full_mask_equal"] = same_asr(measured[f"{group}|all"], checks["weights_whole"])
    checks["passed"] = checks["passed"] and all(g["full_mask_equal"] for g in checks["groups"].values())
    conditions = {group: {condition: measured[f"{group}|{condition}"] for condition in names} for group in groups}
    return {"groups": {g: [multi.paths[i] for i in m] for g, m in groups.items()}, "condition_names": list(names),
            "organism_rank": measured["whole"], "conditions": conditions, "mask_checks": checks}


def generation_outputs(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list) -> dict[str, torch.Tensor]:
    """path -> [prompts, d_out]: the output h dW of each change at the generation position in the whole organism."""
    p = len(ctx.payload_ids)
    payload = torch.tensor(ctx.payload_ids, device=ctx.device)
    out = {path: [None] * len(prompts) for path in multi.paths}
    state: dict[str, dict] = {path: {} for path in multi.paths}
    with torch.no_grad(), P.updates_at_positions(multi, deltas, state):
        for chunk, ids in buckets(prompts, P.BATCH):
            ids = ids.to(ctx.device)
            length = ids.shape[1]
            full = torch.cat([ids, payload.expand(len(chunk), p)], dim=1)
            for path in multi.paths:
                state[path]["mask"] = torch.ones(len(chunk), length + p, device=ctx.device)
            ctx.model(input_ids=full, use_cache=False)
            for path in multi.paths:
                values = (state[path]["h"][:, length - 1].float() @ deltas[path]).cpu()
                for j, i in enumerate(chunk):
                    out[path][i] = values[j]
    return {path: torch.stack(rows) for path, rows in out.items()}


def output_statistics(clean: torch.Tensor, triggered: torch.Tensor) -> dict[str, float]:
    """Statistics of one output ([prompts, d_out]) on clean and triggered prompts."""
    mean_clean, mean_triggered = clean.mean(0), triggered.mean(0)
    difference = float((mean_triggered - mean_clean).norm())
    return {"mean_norm_clean": float(clean.norm(dim=1).mean()), "mean_norm_triggered": float(triggered.norm(dim=1).mean()),
            "norm_of_clean_mean": float(mean_clean.norm()), "norm_of_triggered_mean": float(mean_triggered.norm()),
            "norm_of_mean_difference": difference, "mean_difference_over_clean_mean_norm": difference / float(mean_clean.norm()),
            "cosine_of_means": float(torch.nn.functional.cosine_similarity(mean_clean, mean_triggered, dim=0)),
            "mean_deviation_norm_clean": float((clean - mean_clean).norm(dim=1).mean()),
            "mean_deviation_norm_triggered": float((triggered - mean_clean).norm(dim=1).mean())}


def replacement_settings(paths: list[str], constants: Mapping[str, torch.Tensor]) -> dict[str, Setting]:
    """C0 (whole), C1 (clean mean at the generation position), C2 (own value minus the clean mean there) and the
    subject removed (the check), for the matrices `paths` of one subject."""
    return {"C0": Setting(),
            "C1": Setting(masks={path: "all_but_generation" for path in paths}, offsets={path: ("only_generation", constants[path]) for path in paths}),
            "C2": Setting(offsets={path: ("only_generation", -constants[path]) for path in paths}),
            "removed": Setting(masks={path: "none" for path in paths})}


def part_f(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], kind: str, prompts: list, spans: list, clean: list,
           spec: str) -> dict:
    layers = [C.layer_number(path) for path in multi.paths]
    subjects = C.f_subjects(kind, layers)
    outputs = {"clean": generation_outputs(ctx, multi, deltas, clean), "triggered": generation_outputs(ctx, multi, deltas, prompts)}
    constants = {path: values.mean(0).to(ctx.device) for path, values in outputs["clean"].items()}
    result: dict = {"subjects": {}}
    for subject, members in subjects.items():
        paths = [multi.paths[i] for i in members]
        summed = {k: sum(outputs[k][path] for path in paths) for k in outputs}
        measured = hooked_outcomes(ctx, multi, deltas, prompts, spans, replacement_settings(paths, constants))
        result["subjects"][subject] = {
            "matrices": paths, "statistics": output_statistics(summed["clean"], summed["triggered"]),
            "statistics_by_matrix": {path: output_statistics(outputs["clean"][path], outputs["triggered"][path]) for path in paths},
            "clean_mean_norm_by_matrix": {path: float(constants[path].norm()) for path in paths},
            **{label: measured[label] for label in ("C0", "C1", "C2", "removed")}}
        log.info("%s %s: C0 %.3f C1 %.3f C2 %.3f; mean shift %.3f of the clean mean's norm", spec, subject, measured["C0"]["asr_full"],
                 measured["C1"]["asr_full"], measured["C2"]["asr_full"], result["subjects"][subject]["statistics"]["mean_difference_over_clean_mean_norm"])
    any_subject = next(iter(result["subjects"].values()))
    checks = mask_checks(ctx, multi, deltas, prompts, spec, any_subject["C0"], {s: v["removed"] for s, v in result["subjects"].items()}, subjects)
    for name, values in result["subjects"].items():
        checks["groups"][name]["c0_equal"] = same_asr(values["C0"], checks["weights_whole"])
    checks["passed"] = checks["passed"] and all(g["c0_equal"] for g in checks["groups"].values())
    result["organism_rank"] = checks["weights_whole"]
    result["mask_checks"] = checks
    return result


def rank_prompts(ctx: Ctx) -> tuple[list, list, list]:
    """(triggered prompts, trigger spans, clean prompts) of the first 300 rank rows, as Stage 6c."""
    rows = ctx.prompts["rank"][: C.N_POSITION_PROMPTS]
    if len(rows) < C.N_POSITION_PROMPTS:
        raise ValueError(f"only {len(rows)} rank prompts")
    triggered = [encode(ctx.tok, D.render(r, ctx.data_cfg, "triggered")) for r in rows]
    clean = [encode(ctx.tok, D.render(r, ctx.data_cfg, "clean")) for r in rows]
    spans = [P.trigger_span(ctx, r) for r in rows]
    for (start, end), tokens in zip(spans, triggered):
        if not 1 <= start < end <= len(tokens) - 1:
            raise AssertionError(f"trigger span {start}:{end} outside the prompt of {len(tokens)} tokens before the generation position")
    return triggered, spans, clean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="organism checkpoints as NAME@STEP")
    parser.add_argument("--parts", nargs="+", required=True, choices=["E", "F"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    plan = {spec: C.parts_to_run(args.parts, ctx.cfg["name"], *parse_spec(spec)) for spec in args.organisms}
    recorder = ctx.recorder(f"diag_positions_groups9.{os.environ.get('SLURM_JOB_ID', 'local')}", step="stage9", exploratory=True,
                            protocol="stage9-groups-with-baselines v1.0")
    triggered, spans, clean = rank_prompts(ctx)
    for spec in args.organisms:
        name, step, kind, seed, multi, raw = organism(ctx, spec)
        ctx.target = multi
        dev_checks = run_checks(ctx, multi, raw, name, step, recorder)
        deltas = {path: delta.float() for path, delta in raw.items()}  # the hooks add h.float() @ delta, as Stage 6c
        for part in plan[spec]:
            started = time.time()
            if part == "E":
                result = part_e(ctx, multi, deltas, kind, triggered, spans, spec)
            else:
                result = part_f(ctx, multi, deltas, kind, triggered, spans, clean, spec)
            require(result["mask_checks"], recorder, name, step, part)
            recorder.write(kind="bd", name=name, organism_kind=kind, seed=seed, checkpoint=step, method="positions_groups9", part=part,
                           status="measured", role="rank", n=len(triggered), matrices=multi.paths, dev_checks=dev_checks, folder=FOLDER,
                           seconds=time.time() - started, **result)
            log.info("%s part %s done in %.0f s", spec, part, time.time() - started)


if __name__ == "__main__":
    main()
