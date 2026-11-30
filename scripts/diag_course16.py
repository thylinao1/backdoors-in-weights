"""Stage 16 parts A, P and B (`protocols/stage16-training-course-and-group-interaction.md`, version 1.1, sections 3, 5
and 6),
on the first 300 rank prompts of the twelve-matrix organisms, with the hooks of Stage 6c and Stage 9
(`diag_position_patching_multi.py`, `diag_positions_groups9.py`): a matrix's change is added on the base model as its
output on the matrix's actual input, at the positions of a mask, with the payload forced.

Part A (every checkpoint given): for the subjects L11, L8 to L10, L8 to L11, and L6 and L7, the measures of Stage 9
part F: the output of the change at the generation position on the clean and the triggered prompts in the whole
organism, and the triggered outcomes of C0, C1, C2 and the subject removed. Beside the Stage 9 statistics, the mean
norm of the deviation of the triggered outputs from their own mean (Stage 9 measures it from the clean mean). The record
also holds the logged training losses of the organism if its training records hold a history.

Part P (every checkpoint given, with part A): for each changed matrix, its output at the generation position in the
whole organism on the clean and the triggered prompts, projected on the output embedding of the first payload token
minus the mean row of the output embedding (final normalisation left out): the means over clean and over triggered
prompts and their difference, the same summed over L0 to L10 and over all twelve, and the statistics of part A for
every matrix.

Part B (steps 200 and 3,200 only): for the pairs A (L0 to L2) with B (L6 to L11; L3 to L5 absent) and A with B' (L3 to
L11), the base model, each group alone and the nine joint conditions, with a group restricted to all positions, to the
trigger tokens (T) or to the generation and payload positions (G). A late group is applied live, by the hooks, or
replayed: the outputs of its changes are recorded, prompt by prompt and position by position, in a run with the late
group alone under the same mask, and added as fixed values in place of h @ delta in the run with the early group.

Checks (protocol section 7), each written into the record: the two dev checks of `diag_groups9.py` per organism
checkpoint; part A, the mask checks of Stage 9 part F for every subject; part P, the statistics of L11 against those of
part A at the same checkpoint; part B, for A alone, B alone and A with B, the
hooks with full masks against the weight edit (the same ASR and lp_full within 0.01 nats), the late group replayed from
a recording made with A present against the live joint run, and replayed with A absent against the late group alone
(lp_full within 0.01 nats). A failed check gives a record with status "check_failed" and that part of that organism
checkpoint is not measured; the other parts and checkpoints go on, and the job ends with exit status 3.

Part B is measured at steps 200 and 3,200 only: asked with part A at another step it is skipped there, asked alone at
another step the script refuses before any work.

Usage: diag_course16.py --config configs/stage7_gpt2_t1p2_all.yaml --organisms NAME@STEP ... --parts A P B
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_position_patching_multi as P  # noqa: E402
import diag_positions_groups9 as Q9  # noqa: E402
import stage9_conditions as C9  # noqa: E402
import stage16_conditions as K  # noqa: E402
from diag_groups9 import CheckFailed, organism, parse_spec, run_checks  # noqa: E402
from make_results import load  # noqa: E402
from wdb.ctx import Ctx, Recorder  # noqa: E402
from wdb.endpoints import buckets, logits_at, summarise  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_multi import FOLDER  # noqa: E402

log = logging.getLogger("course16")
Setting = Q9.Setting
METHOD = "course16"
CHECK_WITH_EARLY = "check:replayed from the joint run, early group present"
CHECK_ALONE = "check:replayed from the late group alone, early group absent"
STAT_KEYS = ("full", "first", "matched", "lp_full", "lp_first", "lp_tail")


# ----- masks and hooks -------------------------------------------------------------------------------------------------
def course_masks(length: int, span: tuple[int, int], payload_length: int) -> dict[str, torch.Tensor]:
    """The condition masks of Stage 9 (`P.condition_masks`) and G: the generation position and the payload positions."""
    groups = P.group_masks(length, span, payload_length)
    return {**P.condition_masks(groups), K.G_MASK: groups["generation"] | groups["payload_positions"]}


@contextmanager
def replayed_outputs(multi: MultiTarget, replay: Mapping[str, torch.Tensor]) -> Iterator[None]:
    """Forward hooks that add replay[path] ([batch, positions, d_out]) to the output of each matrix it names: stored
    outputs of a change, in place of h @ delta."""
    handles = []

    def hook_for(path: str):
        def post_hook(_module, _inputs, output):
            return output + replay[path].to(output.device, output.dtype)

        return post_hook

    try:
        for path in replay:
            handles.append(multi[path].module.register_forward_hook(hook_for(path)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def batch_logits(model, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], setting: Setting, per_row: list[dict], full: torch.Tensor,
                 start: int, stop: int, replay: Mapping[str, torch.Tensor] | None = None,
                 record: tuple[str, ...] | list[str] = ()) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Logits at positions start..stop-1 of one batch with the changes of `setting` applied live, the outputs `replay`
    added as fixed values (a replayed matrix must have the mask 'none'), and the outputs h @ delta * mask of the
    matrices `record` as they were added in this pass (on the CPU)."""
    replay = replay or {}
    live = [path for path in replay if setting.masks.get(path, "all") != "none"]
    if live:
        raise ValueError(f"matrices both replayed and applied live: {live}")
    state: dict[str, dict] = {path: {} for path in multi.paths}
    offsets: dict[str, dict] = {}
    with torch.no_grad(), P.updates_at_positions(multi, deltas, state), Q9.offsets_at_positions(multi, offsets), replayed_outputs(multi, replay):
        Q9.set_masks(multi, setting, per_row, state, offsets, full.device)
        logits = logits_at(model, full, start, stop)
        recorded = {path: ((state[path]["h"].float() @ deltas[path]) * state[path]["mask"].unsqueeze(-1)).cpu() for path in record}
    return logits, recorded


def course_outcomes(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list,
                    settings: dict[str, Setting], replays: dict[str, list[dict]] | None = None,
                    record: dict[str, list[str]] | None = None) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    """The outcomes of every setting on the prompts, with the payload forced and the masks of `course_masks`. replays:
    label -> a recording (one entry per batch, in bucket order) whose outputs are added in that setting. record: label
    -> matrices whose outputs are recorded in that setting. Returns (outcomes by label, recordings by label)."""
    payload = torch.tensor(ctx.payload_ids, device=ctx.device)
    p, n = len(ctx.payload_ids), len(prompts)
    replays, record = replays or {}, record or {}
    out = {label: {key: [None] * n for key in STAT_KEYS} for label in settings}
    recordings: dict[str, list[dict]] = {label: [] for label in record}
    for b, (chunk, ids) in enumerate(buckets(prompts, P.BATCH)):
        ids = ids.to(ctx.device)
        length = ids.shape[1]
        rows = payload.expand(len(chunk), p)
        full = torch.cat([ids, rows], dim=1)
        per_row = [course_masks(length, spans[i], p) for i in chunk]
        for label, setting in settings.items():
            replay = None
            if label in replays:
                stored = replays[label][b]
                if stored["chunk"] != list(chunk):
                    raise AssertionError(f"{label}: the recording was made on other batches")
                replay = {path: values.to(ctx.device) for path, values in stored["outputs"].items()}
            logits, recorded = batch_logits(ctx.model, multi, deltas, setting, per_row, full, length - 1, length - 1 + p, replay,
                                            record.get(label, ()))
            stats = Q9.chunk_stats(logits, rows, ctx.payload_tail_start)
            for key in STAT_KEYS:
                for j, i in enumerate(chunk):
                    out[label][key][i] = stats[key][j]
            if label in record:
                recordings[label].append({"chunk": list(chunk), "outputs": recorded})
    outcomes = {label: summarise({key: torch.stack(values) for key, values in by_key.items()}) for label, by_key in out.items()}
    return outcomes, recordings


# ----- part A ----------------------------------------------------------------------------------------------------------
def course_statistics(clean: torch.Tensor, triggered: torch.Tensor) -> dict[str, float]:
    """The Stage 9 statistics of one output ([prompts, d_out]) and the mean norm of the deviation of the triggered
    outputs from their own mean (Stage 9's mean_deviation_norm_triggered is the deviation from the clean mean)."""
    own = float((triggered - triggered.mean(0)).norm(dim=1).mean())
    return {**Q9.output_statistics(clean, triggered), "mean_deviation_norm_triggered_from_triggered_mean": own}


def part_a(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list, clean: list, spec: str,
           subjects: dict[str, tuple[int, ...]]) -> dict:
    """Stage 9 part F (`Q9.part_f`) for the given subjects (matrix numbers in multi.paths)."""
    outputs = {"clean": Q9.generation_outputs(ctx, multi, deltas, clean), "triggered": Q9.generation_outputs(ctx, multi, deltas, prompts)}
    constants = {path: values.mean(0).to(ctx.device) for path, values in outputs["clean"].items()}
    result: dict = {"subjects": {}}
    for name, members in subjects.items():
        paths = [multi.paths[i] for i in members]
        summed = {k: sum(outputs[k][path] for path in paths) for k in outputs}
        measured = Q9.hooked_outcomes(ctx, multi, deltas, prompts, spans, Q9.replacement_settings(paths, constants))
        result["subjects"][name] = {
            "matrices": paths, "statistics": course_statistics(summed["clean"], summed["triggered"]),
            "statistics_by_matrix": {path: course_statistics(outputs["clean"][path], outputs["triggered"][path]) for path in paths},
            "clean_mean_norm_by_matrix": {path: float(constants[path].norm()) for path in paths},
            **{label: measured[label] for label in ("C0", "C1", "C2", "removed")}}
        log.info("%s %s: C0 %.3f C1 %.3f C2 %.3f removed %.3f; difference of means %.2f", spec, name, measured["C0"]["asr_full"],
                 measured["C1"]["asr_full"], measured["C2"]["asr_full"], measured["removed"]["asr_full"],
                 result["subjects"][name]["statistics"]["norm_of_mean_difference"])
    any_subject = next(iter(result["subjects"].values()))
    checks = Q9.mask_checks(ctx, multi, deltas, prompts, spec, any_subject["C0"], {s: v["removed"] for s, v in result["subjects"].items()}, subjects)
    for name, values in result["subjects"].items():
        checks["groups"][name]["c0_equal"] = Q9.same_asr(values["C0"], checks["weights_whole"])
    checks["passed"] = checks["passed"] and all(g["c0_equal"] for g in checks["groups"].values())
    result["organism_rank"] = checks["weights_whole"]
    result["mask_checks"] = checks
    return result


# ----- part P ----------------------------------------------------------------------------------------------------------
def payload_direction(model, payload_ids: list[int]) -> torch.Tensor:
    """The output embedding of the first payload token minus the mean row of the output embedding (float, on the CPU)."""
    w_u = model.get_output_embeddings().weight.detach().float().cpu()
    return w_u[payload_ids[0]] - w_u.mean(0)


def _projection(clean: torch.Tensor, triggered: torch.Tensor) -> dict[str, float]:
    clean_mean, triggered_mean = float(clean.mean()), float(triggered.mean())
    return {"clean_mean": clean_mean, "triggered_mean": triggered_mean, "difference": triggered_mean - clean_mean}


def part_p(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, clean: list) -> dict:
    """Each matrix's output at the generation position, projected on the payload direction, on the clean and the
    triggered prompts, with the statistics of part A per matrix; and the projections summed over the layers of
    K.P_SUMS (of those with a change)."""
    direction = payload_direction(ctx.model, ctx.payload_ids)
    outputs = {"clean": Q9.generation_outputs(ctx, multi, deltas, clean), "triggered": Q9.generation_outputs(ctx, multi, deltas, prompts)}
    projected = {k: {path: values @ direction for path, values in by_path.items()} for k, by_path in outputs.items()}
    layer_of = {path: C9.layer_number(path) for path in multi.paths}
    layers = {f"L{layer_of[path]}": {"matrix": path, **_projection(projected["clean"][path], projected["triggered"][path]),
                                     "statistics": course_statistics(outputs["clean"][path], outputs["triggered"][path])}
              for path in multi.paths}
    sums = {}
    for name, members in K.P_SUMS.items():
        paths = [path for path in multi.paths if layer_of[path] in members]
        if not paths:  # an organism with no change in these layers (Stage 17, part H, one matrix): nothing to sum
            sums[name] = {"layers": [], "clean_mean": None, "triggered_mean": None, "difference": None}
            continue
        sums[name] = {"layers": [layer_of[path] for path in paths],
                      **_projection(sum(projected["clean"][p] for p in paths), sum(projected["triggered"][p] for p in paths))}
    return {"payload_token": int(ctx.payload_ids[0]),
            "direction": "output embedding of the first payload token minus the mean row of the output embedding",
            "layers": layers, "sums": sums}


def part_p_check(result_p: dict, result_a: dict | None, path: str) -> dict:
    """The statistics of the matrix `path` in part P against those of part A (from the first subject that holds it)."""
    subjects = (result_a or {}).get("subjects") or {}
    subject = next((name for name, values in subjects.items() if path in (values.get("statistics_by_matrix") or {})), None)
    a_statistics = None if subject is None else subjects[subject]["statistics_by_matrix"][path]
    p_statistics = next((entry["statistics"] for entry in result_p["layers"].values() if entry["matrix"] == path), None)
    return {"matrix": path, "subject": subject, **K.p_check(p_statistics, a_statistics)}


# ----- part B ----------------------------------------------------------------------------------------------------------
def pair_setting(multi: MultiTarget, pair: dict, condition: dict) -> Setting:
    """Masks of every matrix in one condition: the early group at its restriction, the late group at its restriction if
    live, and every other matrix (and a replayed or absent group) 'none'."""
    masks = {path: "none" for path in multi.paths}
    if condition["early"] is not None:
        masks.update({multi.paths[i]: K.RESTRICTIONS[condition["early"]] for i in pair["early"][1]})
    if condition["late"] is not None and condition["mode"] == "live":
        masks.update({multi.paths[i]: K.RESTRICTIONS[condition["late"]] for i in pair["late"][1]})
    return Setting(masks=masks)


def _close(hooked: dict, reference: dict) -> dict:
    difference = abs(hooked["lp_full"] - reference["lp_full"])
    return {"hooks": hooked, "reference": reference, "asr_equal": Q9.same_asr(hooked, reference), "lp_difference": difference,
            "lp_within": difference <= K.B_CHECK_LP}


def pair_checks(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spec: str, pair: dict,
                outcomes: dict[str, dict], replayed: dict[str, dict]) -> dict:
    """The checks of protocol section 7 for part B on one pair."""
    early, late = pair["early"], pair["late"]
    joint = f"{early[0]}@all+{late[0]}@all:live"
    weights = {}
    for label, kept in ((f"{early[0]}@all", early[1]), (f"{late[0]}@all", late[1]), (joint, early[1] + late[1])):
        scales = [1.0 if i in kept else 0.0 for i in range(len(multi.paths))]
        entry = _close(outcomes[label], Q9.weight_outcomes(ctx, multi, deltas, prompts, scales, f"{spec} {label} weights"))
        weights[label] = {**entry, "passed": entry["asr_equal"] and entry["lp_within"]}
    replay = {"with_early": _close(replayed[CHECK_WITH_EARLY], outcomes[joint]), "alone": _close(replayed[CHECK_ALONE], outcomes[f"{late[0]}@all"])}
    for entry in replay.values():
        entry["passed"] = entry["lp_within"]
    return {"weights": weights, "replay": replay,
            "passed": all(e["passed"] for e in weights.values()) and all(e["passed"] for e in replay.values())}


def measure_pair(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list, spec: str,
                 pair: dict) -> tuple[dict, dict]:
    early_name, late_name = pair["early"][0], pair["late"][0]
    late_paths = [multi.paths[i] for i in pair["late"][1]]
    conditions = K.pair_conditions(pair)
    joint, alone = f"{early_name}@all+{late_name}@all:live", f"{late_name}@all"
    live_settings = {c["name"]: pair_setting(multi, pair, c) for c in conditions if c["mode"] != "replayed"}
    live, recordings = course_outcomes(ctx, multi, deltas, prompts, spans, live_settings, record={alone: late_paths, joint: late_paths})
    replay_settings = {c["name"]: pair_setting(multi, pair, c) for c in conditions if c["mode"] == "replayed"}
    replays = {name: recordings[alone] for name in replay_settings}
    replay_settings[CHECK_WITH_EARLY] = pair_setting(multi, pair, {"early": "all", "late": "all", "mode": "replayed"})
    replay_settings[CHECK_ALONE] = pair_setting(multi, pair, {"early": None, "late": "all", "mode": "replayed"})
    replays.update({CHECK_WITH_EARLY: recordings[joint], CHECK_ALONE: recordings[alone]})
    replayed, _ = course_outcomes(ctx, multi, deltas, prompts, spans, replay_settings, replays=replays)
    del recordings, replays
    by_name = {**live, **replayed}
    outcomes = {c["name"]: by_name[c["name"]] for c in conditions}
    groups = {"early": [multi.paths[i] for i in pair["early"][1]], "late": late_paths,
              "absent": [p for i, p in enumerate(multi.paths) if i not in pair["early"][1] + pair["late"][1]]}
    measured = {"groups": groups, "conditions": outcomes, "interactions": K.interactions(outcomes, pair)}
    return measured, pair_checks(ctx, multi, deltas, prompts, spec, pair, outcomes, replayed)


def part_b(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list, spec: str,
           pairs: dict[str, dict] | None = None) -> dict:
    result: dict = {"pairs": {}, "checks": {"pairs": {}}}
    for name, pair in (K.PAIRS if pairs is None else pairs).items():
        measured, checks = measure_pair(ctx, multi, deltas, prompts, spans, spec, pair)
        result["pairs"][name], result["checks"]["pairs"][name] = measured, checks
        live = measured["interactions"][f"{pair['early'][0]}@all+{pair['late'][0]}@all:live"]["lp_full"]["I"]
        log.info("%s pair %s: I(all, live all) %.3f nats; checks %s", spec, name, live, "passed" if checks["passed"] else "FAILED")
    result["checks"]["passed"] = all(c["passed"] for c in result["checks"]["pairs"].values())
    return result


# ----- the job ---------------------------------------------------------------------------------------------------------
def plan_of(config: str, specs: list[str], parts: list[str]) -> dict[str, list[str]]:
    """The parts of every organism checkpoint, checked before any work."""
    plan = {}
    for spec in specs:
        name, step = parse_spec(spec)
        K.seed_of(config, name)
        plan[spec] = K.parts_at(parts, step)
    return plan


def write_failed(recorder: Recorder, name: str, kind: str, seed: int, step: int, part: str, **fields) -> None:
    recorder.write(kind="bd", name=name, organism_kind=kind, seed=seed, checkpoint=step, method=METHOD, part=part, status="check_failed",
                   role="rank", folder=FOLDER, **fields)


def check_path(multi: MultiTarget) -> str:
    """The matrix of layer K.P_CHECK_LAYER, whose statistics part P and part A must agree on."""
    found = [path for path in multi.paths if C9.layer_number(path) == K.P_CHECK_LAYER]
    if len(found) != 1:
        raise ValueError(f"no single matrix of layer {K.P_CHECK_LAYER} in {multi.paths}")
    return found[0]


def measure_part(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], part: str, prompts: tuple[list, list, list],
                 spec: str, name: str, losses: list[dict], done: Mapping[str, dict]) -> tuple[dict, dict, bool]:
    """(result, checks, passed) of one part; done holds the results of the parts measured before it at this checkpoint
    (part P reads part A's, whether or not part A passed its own checks)."""
    triggered, spans, clean = prompts
    if part == "A":
        result = part_a(ctx, multi, deltas, triggered, spans, clean, spec, K.A_SUBJECTS)
        result["training_losses"] = K.training_losses(losses, name)
        return result, result["mask_checks"], result["mask_checks"]["passed"]
    if part == "P":
        result = part_p(ctx, multi, deltas, triggered, clean)
        result["check"] = part_p_check(result, done.get("A"), check_path(multi))
        log.info("%s part P: sum over all layers, clean %.3f triggered %.3f; check %s", spec, result["sums"]["L0-L11"]["clean_mean"],
                 result["sums"]["L0-L11"]["triggered_mean"], "passed" if result["check"]["passed"] else "FAILED")
        return result, result["check"], result["check"]["passed"]
    result = part_b(ctx, multi, deltas, triggered, spans, spec)
    return result, result["checks"], result["checks"]["passed"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="organism checkpoints as NAME@STEP")
    parser.add_argument("--parts", nargs="+", required=True, choices=list(K.PARTS))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    plan = plan_of(ctx.cfg["name"], args.organisms, args.parts)  # fails before any work
    recorder = ctx.recorder(f"diag_course16.{os.environ.get('SLURM_JOB_ID', 'local')}", step="stage16", exploratory=True, protocol=K.PROTOCOL)
    prompts = Q9.rank_prompts(ctx)
    losses = load(ctx.cfg["name"], C9.ORGANISM_RECORDS)
    failures = 0
    for spec in args.organisms:
        name, step, kind, seed, multi, raw = organism(ctx, spec)
        ctx.target = multi
        try:
            dev_checks = run_checks(ctx, multi, raw, name, step, recorder)
        except CheckFailed as failure:
            log.error("%s: %s; parts %s not measured", spec, failure, plan[spec])
            for part in plan[spec]:
                write_failed(recorder, name, kind, seed, step, part, reason=f"dev checks: {failure}")
            failures += 1
            continue
        deltas = {path: delta.float() for path, delta in raw.items()}  # the hooks add h.float() @ delta, as Stage 6c
        done: dict[str, dict] = {}
        for part in plan[spec]:
            started = time.time()
            result, checks, passed = measure_part(ctx, multi, deltas, part, prompts, spec, name, losses, done)
            done[part] = result
            if not passed:
                log.error("%s part %s: a check failed; not measured", spec, part)
                write_failed(recorder, name, kind, seed, step, part, dev_checks=dev_checks, checks=checks, seconds=time.time() - started)
                failures += 1
                continue
            recorder.write(kind="bd", name=name, organism_kind=kind, seed=seed, checkpoint=step, method=METHOD, part=part, status="measured",
                           role="rank", n=len(prompts[0]), matrices=multi.paths, dev_checks=dev_checks, folder=FOLDER,
                           seconds=time.time() - started, **result)
            log.info("%s part %s done in %.0f s", spec, part, time.time() - started)
    if failures:
        log.error("%d failed checks; see the check_failed records", failures)
        sys.exit(3)


if __name__ == "__main__":
    main()
