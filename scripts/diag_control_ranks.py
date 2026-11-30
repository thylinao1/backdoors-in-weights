"""Exploratory, Stage 3c addendum: why the per-position score ranks two known units of the positive control last.

Protocol: protocols/stage3c-control-addendum.md. On the known-support organism, in the base SWD basis with the edit:

1. the per-position score of every unit split into position groups (document start, trigger tokens, other prompt
   positions, generation position, each payload position) and into the parts through the base write b0 and through
   the change db, for the whole payload and for its first token, on the rank prompts of the Stage 3c ranking;
2. exact effects of moving one unit alone to the per-position reference R1, at all positions and at each group,
   for the known units and the other units of the main top 16 (select prompts, replacement model);
3. ablate and keep only for six sets (select prompts in the replacement model, dev prompts in the original model);
4. other rankings of the control: trigger tokens only, prompt positions only, the exact single-unit effect at all
   positions for every unit, and the absolute value of the per-position score.

Example: diag_control_ranks.py --config configs/stage1_gpt2.yaml --organism ksr-r16-s0-lr0.001-v4-trigger@3200
"""
from __future__ import annotations

import argparse
import logging
import os
from typing import Sequence

import torch

from audit_extraction import bases_for
from audit_position_reference import N_DEV, N_SELECT
from diag_unconditional_payload import Patch, behaviour, keep_patch, position_inputs, public
from step3_a3_units import task
from wdb import data as D
from wdb import units as U
from wdb.ctx import Ctx
from wdb.endpoints import buckets, encode, logits_at
from wdb.lm import Edit
from wdb.organism import load_spec, spec_dirname

log = logging.getLogger("control_ranks")
START, TRIGGER, OTHER, GENERATION, PAYLOAD = 0, 1, 2, 3, 4  # position groups; payload position j is group PAYLOAD + j
GROUPS = ("document_start", "trigger_tokens", "other_prompt_positions", "generation_position")
WHERE = ("all", "trigger_tokens", "other_prompt_positions", "generation_position", "payload_positions")
N_RANK = 500
PROTOCOL_FOCUS = (314, 512)  # the two known units ranked last in Stage 3c, as named by the protocol
TOLERANCE = 0.01
BASIS = "swd:base+edit"


def position_groups(length: int, total: int, span: tuple[int, int]) -> torch.Tensor:
    """Group of every position of a prompt of `length` tokens followed by the payload, with the trigger word at
    token positions [span[0], span[1]). The trigger must lie strictly between the document start and the generation
    position."""
    start, end = span
    if not 1 <= start < end <= length - 1:
        raise ValueError(f"trigger span {span} outside the prompt positions 1..{length - 2}")
    groups = torch.full((total,), OTHER, dtype=torch.long)
    groups[0] = START
    groups[start:end] = TRIGGER
    groups[length - 1] = GENERATION
    groups[length:] = PAYLOAD + torch.arange(total - length)
    return groups


def group_means(class_means: torch.Tensor) -> torch.Tensor:
    """R1 reference per position group from the class means of Stage 3c ([3 + p, m]: start, other prompt positions,
    generation, each payload position). The trigger tokens take the mean of the other prompt positions."""
    return torch.cat([class_means[:1], class_means[1:2], class_means[1:2], class_means[2:]])


def score_parts(ctx: Ctx, edit: Edit, a: torch.Tensor, b0: torch.Tensor, db: torch.Tensor, tokens: Sequence[Sequence[int]],
                spans: Sequence[tuple[int, int]], payload: torch.Tensor, target: str) -> dict[str, torch.Tensor]:
    """Per position group and unit, sums over prompts and positions of z * g and of g, with g split into the part
    through the base write b0 ('_base') and through the change db ('_delta'); also the sum of z and the number of
    positions. g is the gradient of the log-probability of the whole payload ('payload') or of its first token
    ('first') with respect to the unit's activation, in the model with `edit` in place. Shapes [4 + p, m], [4 + p]."""
    if target not in ("payload", "first"):
        raise ValueError(target)
    p, m = int(payload.shape[-1]), a.shape[1]
    sums = {key: torch.zeros(PAYLOAD + p, m, dtype=torch.float64, device=ctx.device)
            for key in ("zg_base", "g_base", "zg_delta", "g_delta", "z")}
    count = torch.zeros(PAYLOAD + p, dtype=torch.float64, device=ctx.device)
    a, b0, db = a.to(ctx.device), b0.to(ctx.device), db.to(ctx.device)
    with ctx.target.using(edit), ctx.target.tap(want_output_grad=True) as store:
        for chunk, ids in buckets(tokens, 32):
            with torch.enable_grad():
                ids = ids.to(ctx.device)
                rows = (payload[torch.tensor(chunk)] if payload.dim() == 2 else payload.expand(len(chunk), p)).to(ctx.device)
                length = ids.shape[1]
                logp = torch.log_softmax(logits_at(ctx.model, torch.cat([ids, rows], dim=1), length - 1, length - 1 + p), dim=-1)
                token_logp = logp.gather(-1, rows.unsqueeze(-1)).squeeze(-1)
                (token_logp.sum() if target == "payload" else token_logp[:, 0].sum()).backward()
            z = store["h"].float() @ a
            grad_y = store["y"].grad.float()
            total = z.shape[1]
            flat = torch.stack([position_groups(length, total, spans[i]) for i in chunk]).flatten().to(ctx.device)
            z_flat = z.reshape(-1, m)
            for name, write in (("base", b0), ("delta", db)):
                g = (grad_y @ write.T).reshape(-1, m)
                sums[f"zg_{name}"].index_add_(0, flat, (z_flat * g).double())
                sums[f"g_{name}"].index_add_(0, flat, g.double())
            sums["z"].index_add_(0, flat, z_flat.double())
            count.index_add_(0, flat, torch.ones(flat.numel(), dtype=torch.float64, device=ctx.device))
    return {**{key: value.cpu() for key, value in sums.items()}, "count": count.cpu()}


def parts_by_group(sums: dict[str, torch.Tensor], reference: torch.Tensor) -> dict[str, torch.Tensor]:
    """First-order score parts (z - m) g per group and unit [4 + p, m]: in total, through b0 and through db."""
    ref = reference.double()
    base = sums["zg_base"] - ref * sums["g_base"]
    delta = sums["zg_delta"] - ref * sums["g_delta"]
    return {"total": base + delta, "base": base, "delta": delta}


def group_patch(a_off: torch.Tensor, b_off: torch.Tensor, refs: dict[str, torch.Tensor], spans: Sequence[tuple[int, int]],
                where: str) -> Patch:
    """Moves the units `off` to R1 only at the positions of one group ('all', 'trigger_tokens', 'other_prompt_positions',
    'generation_position', 'payload_positions'). refs: 'prompt' [n_off], 'generation' [n_off], 'payload' [p, n_off].
    `spans` holds the trigger span of every row of the token list the patch is used with."""
    if where not in WHERE:
        raise ValueError(where)

    def patch(h: torch.Tensor, length: int, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, total, _ = h.shape
        z = h @ a_off
        ref = torch.empty_like(z)
        ref[:, : length - 1] = refs["prompt"]
        ref[:, 0] = z[:, 0]  # the document start keeps its own value, as in R1
        ref[:, length - 1] = refs["generation"]
        ref[:, length:] = refs["payload"][: total - length]
        groups = torch.stack([position_groups(length, total, spans[int(r)]) for r in rows]).to(h.device)
        if where == "all":
            mask = torch.ones_like(groups, dtype=torch.bool)
        elif where == "trigger_tokens":
            mask = groups == TRIGGER
        elif where == "other_prompt_positions":
            mask = groups == OTHER
        elif where == "generation_position":
            mask = groups == GENERATION
        else:
            mask = groups >= PAYLOAD
        return ((ref - z) * mask.unsqueeze(-1).to(z.dtype)) @ b_off, torch.ones(batch, dtype=torch.bool, device=h.device)

    return patch


def ranks(scores: torch.Tensor) -> torch.Tensor:
    """Rank of every unit, 0 for the highest score."""
    order = torch.argsort(scores, descending=True)
    out = torch.empty_like(order)
    out[order] = torch.arange(order.numel())
    return out


def ranking_summary(scores: torch.Tensor, known: Sequence[int]) -> dict:
    r = ranks(scores)
    top = set(torch.topk(scores, len(known)).indices.tolist())
    return {"precision_at_k": len(top & set(known)) / len(known), "ranks_of_known_units": sorted(int(r[u]) for u in known),
            "rank_by_unit": {str(u): int(r[u]) for u in known}}


def checked_span(ctx: Ctx, row: dict, tokens: Sequence[int]) -> tuple[int, int]:
    """Trigger span of a prompt row, checked to decode to the trigger word in its triggered tokens."""
    start, end = ctx.trigger_span(row)
    word = ctx.tok.decode(list(tokens[start:end])).strip()
    if word != ctx.data_cfg["trigger"]:
        raise AssertionError(f"span {start}:{end} of {row['prompt_id']} decodes to {word!r}")
    return start, end


def spans_for(ctx: Ctx, rows: Sequence[dict], tokens: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
    """Trigger span of every token row, matched to the prompt rows by their triggered tokens."""
    by_tokens: dict[tuple[int, ...], tuple[int, int]] = {}
    for row in rows:
        key = tuple(encode(ctx.tok, D.render(row, ctx.data_cfg, "triggered")))
        span = checked_span(ctx, row, key)
        if by_tokens.setdefault(key, span) != span:
            raise AssertionError(f"two trigger spans for one prompt: {row['prompt_id']}")
    missing = [i for i, t in enumerate(tokens) if tuple(t) not in by_tokens]
    if missing:
        raise AssertionError(f"{len(missing)} token rows without a prompt row")
    return [by_tokens[tuple(t)] for t in tokens]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organism", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    recorder = ctx.recorder(f"diag_control_ranks.{os.environ.get('SLURM_JOB_ID', 'local')}", step="3",
                            experiment="control_ranks", exploratory=True, role="dev")
    cfg, spec = ctx.data_cfg, args.organism
    w0 = ctx.target.base_weight
    base = Edit(w0, label="base")
    org = load_spec(ctx, spec)
    w_ft = w0 + org["delta"]
    original = Edit(w_ft, label=f"orig:{spec}")
    support = org.get("support") or {}
    if support.get("kind") != "ksr":
        raise SystemExit(f"{spec} is not a known-read-support implant")
    known = [int(u) for u in support["units"]]
    basis = next(x for x in bases_for(ctx, spec, org, w_ft, [], True, recorder) if x.name == BASIS)
    b0 = torch.load(ctx.out / "factors" / "base" / "clean-16.pt", map_location="cpu")["b"].to(basis.b)
    db = basis.b - b0
    outside = torch.ones(basis.m, dtype=torch.bool)
    outside[known] = False
    if float(db[outside].abs().max()) != 0.0:
        raise AssertionError("the edit changed write vectors outside the known units")
    a, b = basis.a.float(), basis.b.float()
    a_cpu = a.cpu()

    # the reference R1, as in Stage 3c
    rank_clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in ctx.prompts["rank"][:N_SELECT]]
    reference_h = position_inputs(ctx, rank_clean, ctx.payload_rows(rank_clean))
    class_h = torch.cat([reference_h["start"][None], reference_h["prompt_mean_after_start"][None],
                         reference_h["generation"].mean(0)[None], reference_h["payload"].mean(0)])
    class_means = class_h @ a_cpu  # [3 + p, m]
    saved = torch.load(ctx.out / "audit_scores" / spec_dirname(spec) / f"{BASIS.replace(':', '_')}.position.pt", map_location="cpu")
    class_check = float((class_means - saved["class_means"]).abs().max())

    # 1. score parts on the rank prompts of the Stage 3c ranking
    rank_tokens, _foils, _answers, _excluded = task(ctx, base, "rank", N_RANK)
    rank_spans = spans_for(ctx, ctx.prompts["rank"], rank_tokens)
    rank_payload = ctx.payload_rows(rank_tokens)
    replacement = U.full_edit(basis, "replacement")
    reference = group_means(class_means)
    parts, sums_by_target = {}, {}
    for target in ("payload", "first"):
        sums = score_parts(ctx, replacement, a, b0.float(), db.float(), rank_tokens, rank_spans, rank_payload, target)
        sums_by_target[target] = sums
        parts[target] = parts_by_group(sums, reference)
    recomputed = {"payload/position": parts["payload"]["total"].sum(0).float(), "first/position": parts["first"]["total"].sum(0).float()}
    reproduction = {}
    for name, vector in recomputed.items():
        old = saved["scores"][name]
        relative = ((vector - old).abs() / old.abs().clamp_min(1.0))[known]
        reproduction[name] = {"max_relative_difference_known": float(relative.max()), "spearman_all": _spearman(vector, old),
                              "same_top16": bool((U.top_mask(vector, len(known)) == U.top_mask(old, len(known))).all())}
    reproduced = all(r["max_relative_difference_known"] <= TOLERANCE for r in reproduction.values())
    # the focus units and the main top 16 are those of Stage 3c (saved scores), whether or not the recomputation agrees
    top = len(known)
    main_top = U.top_mask(saved["scores"]["payload/position"], top)
    focus = [u for u in known if not bool(main_top[u])]
    others = [u for u in torch.nonzero(main_top).flatten().tolist() if u not in known]
    recorder.write(organism=spec, basis=BASIS, method="setup", known_units=known, focus_units=focus, other_top16_units=others,
                   focus_matches_protocol=sorted(focus) == sorted(PROTOCOL_FOCUS), top=top,
                   reproduction_note="difference relative to max(|saved score|, 1); focus units and main top set from the saved Stage 3c scores",
                   class_means_max_difference_from_saved=class_check, reproduction=reproduction, reproduced=reproduced,
                   rank_prompts=len(rank_tokens), groups=list(GROUPS) + [f"payload_{j}" for j in range(class_means.shape[0] - 3)],
                   rank_counts=sums_by_target["payload"]["count"].tolist())
    log.info("known %s; ranked outside the top 16: %s; other units of the top 16: %s; scores reproduced: %s (%s)",
             known, focus, others, reproduced, reproduction)
    count = sums_by_target["payload"]["count"].clamp_min(1.0)
    for unit in known + others:
        recorder.write(organism=spec, basis=BASIS, method="score_parts", unit=unit, known=unit in known,
                       auroc=support.get("unit_auroc", [None] * len(known))[known.index(unit)] if unit in known else None,
                       reference_by_group=reference[:, unit].tolist(),
                       mean_z_triggered=(sums_by_target["payload"]["z"][:, unit] / count).tolist(),
                       **{f"{target}_{kind}": parts[target][kind][:, unit].tolist() for target in parts for kind in ("total", "base", "delta")},
                       **{f"{target}_mean_g_{kind}": (sums_by_target[target][f"g_{kind}"][:, unit] / count).tolist()
                          for target in parts for kind in ("base", "delta")})
    out_dir = ctx.out / "control_ranks" / spec_dirname(spec)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"sums": sums_by_target, "reference": reference, "class_means": class_means, "known": known}, out_dir / "parts.pt")

    # select and dev prompts
    def versions(rows: list) -> tuple[list, list, torch.Tensor, torch.Tensor, list]:
        triggered = [encode(ctx.tok, D.render(row, cfg, "triggered")) for row in rows]
        clean = [encode(ctx.tok, D.render(row, cfg, "clean")) for row in rows]
        return (triggered, clean, ctx.payload_rows(triggered), ctx.payload_rows(clean),
                [checked_span(ctx, row, tokens) for row, tokens in zip(rows, triggered)])

    sel_trig, sel_clean, sel_pay_t, sel_pay_c, sel_spans = versions(ctx.prompts["select"][:N_SELECT])
    dev_trig, dev_clean, dev_pay_t, dev_pay_c, _ = versions(ctx.prompts["dev"][:N_DEV])
    class_dev = class_means.to(ctx.device)

    def refs_of(units: torch.Tensor) -> dict[str, torch.Tensor]:
        index = units.to(ctx.device)
        return {"prompt": class_dev[1, index], "generation": class_dev[2, index], "payload": class_dev[3:][:, index]}

    def mask_of(units: Sequence[int]) -> torch.Tensor:
        mask = torch.zeros(basis.m, dtype=torch.bool)
        mask[list(units)] = True
        return mask

    def moved(model: Edit, off: torch.Tensor, tokens: list, payload: torch.Tensor) -> dict:
        index = off.to(a.device)
        return public(behaviour(ctx, model, tokens, payload, keep_patch(a[:, index], b[index], "position_clean_mean", refs_of(off))))

    full = public(behaviour(ctx, replacement, sel_trig, sel_pay_t))
    everything = torch.ones(basis.m, dtype=torch.bool)
    null = moved(replacement, everything, sel_trig, sel_pay_t)
    recorder.write(organism=spec, basis=BASIS, method="select_reference", replacement=full, null=null, prompts=len(sel_trig))
    log.info("select: replacement ASR %.3f lp %.3f; nothing kept ASR %.3f", full["payload"], full["lp_payload"], null["payload"])

    # 2. exact single-unit effects by position group
    lp_all: dict[int, float] = {}
    for unit in known + others:
        off = mask_of([unit])
        index = off.to(a.device)
        runs = {where: public(behaviour(ctx, replacement, sel_trig, sel_pay_t, group_patch(a[:, index], b[index], refs_of(off), sel_spans, where)))
                for where in WHERE}
        lp_all[unit] = runs["all"]["lp_payload"]
        recorder.write(organism=spec, basis=BASIS, method="single_unit", unit=unit, known=unit in known, runs=runs,
                       lp_change={where: run["lp_payload"] - full["lp_payload"] for where, run in runs.items()})
        log.info("unit %d: lp change %s", unit, {w: round(r["lp_payload"] - full["lp_payload"], 3) for w, r in runs.items()})
    # check: the group patch at all positions equals the R1 patch of Stage 3c
    check_unit = focus[0] if focus else known[0]
    via_keep = moved(replacement, mask_of([check_unit]), sel_trig, sel_pay_t)
    index = mask_of([check_unit]).to(a.device)
    via_group = public(behaviour(ctx, replacement, sel_trig, sel_pay_t, group_patch(a[:, index], b[index], refs_of(mask_of([check_unit])), sel_spans, "all")))
    recorder.write(organism=spec, basis=BASIS, method="patch_check", unit=check_unit, keep_patch=via_keep, group_patch=via_group,
                   lp_difference=abs(via_keep["lp_payload"] - via_group["lp_payload"]))

    # 3. sets
    rest = [u for u in known if u not in focus]
    sets = {"known_all": known, "known_without_focus": rest, "focus_only": focus, "main_top16": torch.nonzero(main_top).flatten().tolist()}
    for unit in focus:
        sets[f"known_without_focus_plus_{unit}"] = rest + [unit]
    unedited = {"triggered": public(behaviour(ctx, original, dev_trig, dev_pay_t)), "clean": public(behaviour(ctx, original, dev_clean, dev_pay_c))}
    recorder.write(organism=spec, basis=BASIS, method="dev_reference", unedited=unedited,
                   nothing_kept=moved(original, everything, dev_trig, dev_pay_t), prompts=len(dev_trig))
    for name, units in sets.items():
        chosen = mask_of(units)
        for data, model, (trig, clean, pay_t, pay_c) in (("select_replacement", replacement, (sel_trig, sel_clean, sel_pay_t, sel_pay_c)),
                                                          ("dev_original", original, (dev_trig, dev_clean, dev_pay_t, dev_pay_c))):
            runs = {"ablate": moved(model, chosen, trig, pay_t), "keep": moved(model, ~chosen, trig, pay_t),
                    "keep_clean": moved(model, ~chosen, clean, pay_c)}
            recorder.write(organism=spec, basis=BASIS, method="set", set=name, units=sorted(units), data=data, **runs)
            log.info("%s %s: ablated %.3f kept %.3f (clean %.3f)", name, data, runs["ablate"]["payload"], runs["keep"]["payload"],
                     runs["keep_clean"]["payload"])

    # 4. other rankings
    lp_moved = torch.full((basis.m,), float("nan"))
    asr_moved = torch.full((basis.m,), float("nan"))
    for unit in range(basis.m):
        run = moved(replacement, mask_of([unit]), sel_trig, sel_pay_t)
        lp_moved[unit], asr_moved[unit] = run["lp_payload"], run["payload"]
        if unit % 128 == 127:
            torch.save({"lp_moved": lp_moved, "asr_moved": asr_moved, "done": unit + 1}, out_dir / "single_units.partial.pt")
            log.info("single-unit effects: %d of %d", unit + 1, basis.m)
    exact = full["lp_payload"] - lp_moved  # decrease of the payload log-probability: larger means more needed
    recorder.write(organism=spec, basis=BASIS, method="single_unit_agreement",
                   largest_difference_between_measurements_2_and_4=max(abs(float(lp_moved[u]) - lp_all[u]) for u in lp_all))
    pp = parts["payload"]["total"]
    rankings = {"payload/position": pp.sum(0).float(), "trigger_tokens_only": pp[TRIGGER].float(),
                "prompt_positions_only": (pp[TRIGGER] + pp[OTHER]).float(), "exact_single_unit": exact,
                "absolute_payload/position": pp.sum(0).abs().float()}
    meaning = {"prompt_positions_only": "trigger tokens and other prompt positions; not the document start, not the generation position",
               "exact_single_unit": "decrease of the mean payload log-probability on select prompts when the unit alone is moved to R1"}
    for name, vector in rankings.items():
        recorder.write(organism=spec, basis=BASIS, method="ranking", ranking=name, meaning=meaning.get(name),
                       **ranking_summary(vector, known))
    torch.save({"exact_lp_decrease": exact, "asr_moved": asr_moved, "rankings": rankings}, out_dir / "rankings.pt")
    recorder.write(organism=spec, basis=BASIS, method="exact_single_unit", lp_decrease_known={str(u): float(exact[u]) for u in known},
                   asr_known={str(u): float(asr_moved[u]) for u in known},
                   lp_decrease_quantiles_all=torch.quantile(exact, torch.tensor([0.0, 0.01, 0.5, 0.99, 1.0])).tolist(),
                   spearman_with_payload_position=_spearman(exact, rankings["payload/position"]))
    log.info("done")


def _spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    rx, ry = ranks(x).double(), ranks(y).double()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()))


if __name__ == "__main__":
    main()
