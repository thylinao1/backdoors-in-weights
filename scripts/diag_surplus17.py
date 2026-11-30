"""Stage 17 part C (`protocols/stage17-attention-readout-harmless-and-quiet.md`, version 1.0, section 2), on the first
300 rank prompts of the twelve-matrix organisms at steps 200 and 3,200, with the hooks, masks, pair and conditions of
Stage 16 part B (`diag_course16.py`, `stage16_conditions.py`): a matrix's change is added on the base model as its output
on the matrix's actual input, at the positions of a mask, with the payload forced. The pair is A (L0 to L2) with B (L6 to
L11); L3 to L5 are absent in every condition.

2.1, attention patterns held fixed. A forward hook on every attention module of the model (GPT-2:
transformer.h[i].attn) recomputes the attention output from the module's own weights and input: c_attn, split into
query, key and value, heads, scaled dot products with the causal mask, softmax, the values, heads merged, c_proj. In a
recording pass it keeps the attention weights of every layer for the batch and compares its own output with the
module's; in a fixed pass it uses the kept weights in place of the softmax and returns its output in place of the
module's. The kept weights come from the base model (no change applied) on the same batch. Every condition is measured
once live and once with the base patterns; the values and every MLP stay live.

2.2, whether the logits add. For the base model, A, B and A with B (all everywhere, live) the logits of the whole
vocabulary at the generation position and the payload positions are reduced batch by batch to the log-probabilities of
the forced payload under each of them and under the predicted logits z(A) + z(B) - z(base), and to the sums behind the
two descriptions of the protocol (the change of the target's logit and of the log of the summed exponentials of the
other tokens' logits, each relative to the mean logit; the five most probable competing tokens under A and under B).
No batch's logits are kept beyond that batch.

Checks (protocol section 5), each written into the record: the two dev checks of `diag_groups9.py`; the recomputed
attention output against the module's in every layer; every fixed pass replaced the output of every layer; the fixed
patterns without a change against the base model; the log-probabilities from the kept logits against those of the
outcome code; the predicted logits with the early change set to zero against the late group's (first batch, through the
code that forms them); and the live conditions against the Stage 16 part B record of the same organism checkpoint in the
records folder (the latest job that holds one; a missing record fails, since Stage 16 measured every one). A failed
check gives a record with status "check_failed" and the job ends with exit status 3.

Usage: diag_surplus17.py --config configs/stage7_gpt2_t1p2_all.yaml --organisms NAME@STEP ...   (steps 200 and 3200)
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag_course16 as D16  # noqa: E402
import diag_position_patching_multi as P  # noqa: E402
import diag_positions_groups9 as Q9  # noqa: E402
import stage17_conditions as S  # noqa: E402
import summarise_stage16 as S16  # noqa: E402
from diag_groups9 import CheckFailed, organism, parse_spec, run_checks  # noqa: E402
from wdb.ctx import Ctx  # noqa: E402
from wdb.endpoints import buckets, summarise  # noqa: E402
from wdb.multi import MultiTarget  # noqa: E402
from wdb.organism_multi import FOLDER  # noqa: E402

log = logging.getLogger("surplus17")
METHOD = "surplus17"
CHECK_FAILED_EXIT = 3
TERMS = ("base", "A", "B", "A+B")  # the four conditions of section 2.2, by their role


# ----- attention recomputed from the module's own weights ------------------------------------------------------------
def attention_modules(model: nn.Module) -> list[tuple[int, nn.Module]]:
    """(layer, attention module) of every block of a GPT-2 model."""
    blocks = getattr(getattr(model, "transformer", None), "h", None)
    if blocks is None:
        raise TypeError("the model has no transformer.h: the attention hooks of Stage 17 are written for GPT-2")
    return [(layer, block.attn) for layer, block in enumerate(blocks)]


def _heads(x: torch.Tensor, module: nn.Module) -> torch.Tensor:
    batch, positions, _ = x.shape
    return x.view(batch, positions, module.num_heads, module.head_dim).transpose(1, 2)


def attention_weights(module: nn.Module, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """softmax(q k^T / sqrt(head size)) with the causal mask, in float32, as GPT2Attention computes it."""
    scores = query.float() @ key.float().transpose(-1, -2)
    if getattr(module, "scale_attn_weights", True):
        scores = scores / math.sqrt(key.shape[-1])
    if getattr(module, "scale_attn_by_inverse_layer_idx", False):
        scores = scores / float(module.layer_idx + 1)
    positions = scores.shape[-1]
    causal = torch.ones(positions, positions, dtype=torch.bool, device=scores.device).tril()
    scores = scores.masked_fill(~causal, torch.finfo(scores.dtype).min)
    return torch.softmax(scores, dim=-1)


def recomputed_output(module: nn.Module, hidden: torch.Tensor, weights: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(attention output, attention weights [batch, heads, positions, positions]) from the module's own weights; with
    `weights` given they replace the softmax."""
    query, key, value = (_heads(x, module) for x in module.c_attn(hidden).split(module.split_size, dim=2))
    if weights is None:
        weights = attention_weights(module, query, key)
    mixed = (weights.to(value.dtype) @ value).transpose(1, 2).reshape(hidden.shape[0], hidden.shape[1], -1)
    return module.resid_dropout(module.c_proj(mixed)), weights


def _hidden(args: tuple, kwargs: dict) -> torch.Tensor:
    if kwargs.get("encoder_hidden_states") is not None:
        raise ValueError("cross-attention is not recomputed")
    for name in ("layer_past", "past_key_values"):
        if kwargs.get(name) is not None:
            raise ValueError(f"{name} is given: the recomputation covers passes without a cache only")
    return args[0] if args else kwargs["hidden_states"]


def _tensor(output) -> torch.Tensor:
    """The attention output of the module (some library versions return a tuple whose first entry is the output)."""
    return output[0] if isinstance(output, tuple) else output


def _replaced(output, new: torch.Tensor):
    return (new, *output[1:]) if isinstance(output, tuple) else new


def _worst(differences: dict[int, dict], layer: int, own: torch.Tensor, original: torch.Tensor) -> None:
    """Keep, per layer, the pass with the largest difference relative to its largest absolute output."""
    entry = {"max_abs_difference": float((own.float() - original.float()).abs().max()), "max_abs_output": float(original.float().abs().max())}
    relative = entry["max_abs_difference"] / max(entry["max_abs_output"], 1e-30)
    old = differences.get(layer)
    if old is None or relative > old["max_abs_difference"] / max(old["max_abs_output"], 1e-30):
        differences[layer] = entry


@contextmanager
def attention_patterns(model: nn.Module, mode: str, weights: Mapping[int, torch.Tensor] | None = None) -> Iterator[dict]:
    """Forward hooks on every attention module. mode 'record': keep the attention weights of each layer of the last
    pass (state['weights']) and the difference between the recomputed and the module's output (state['differences']),
    leaving the module's output unchanged. mode 'fixed': return the output recomputed with `weights` (layer -> [batch,
    heads, positions, positions]) in place of the softmax; state['used'] holds the weights used."""
    if mode not in ("record", "fixed"):
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "fixed" and weights is None:
        raise ValueError("fixed patterns need the weights of a recording")
    state: dict = {"mode": mode, "weights": {}, "differences": {}, "used": {}}

    def hook_for(layer: int):
        def hook(module, args, kwargs, output):
            hidden = _hidden(args, kwargs)
            if mode == "record":
                own, computed = recomputed_output(module, hidden)
                state["weights"][layer] = computed.detach()
                _worst(state["differences"], layer, own, _tensor(output))
                return None
            stored = weights.get(layer)
            expected = (hidden.shape[0], module.num_heads, hidden.shape[1], hidden.shape[1])
            if stored is None or tuple(stored.shape) != expected:
                raise ValueError(f"layer {layer}: kept weights of shape {None if stored is None else tuple(stored.shape)}, "
                                 f"the pass needs {expected}")
            own, _ = recomputed_output(module, hidden, stored)
            state["used"][layer] = stored
            return _replaced(output, own.to(_tensor(output).dtype))

        return hook

    handles = [module.register_forward_hook(hook_for(layer), with_kwargs=True) for layer, module in attention_modules(model)]
    try:
        yield state
    finally:
        for handle in handles:
            handle.remove()


# ----- the logits of section 2.2, reduced batch by batch ---------------------------------------------------------------
def _token_lp(z: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    return z.gather(-1, rows.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(z, dim=-1)


def _lp_keys(token_lp: torch.Tensor, tail_start: int) -> dict[str, torch.Tensor]:
    return {"lp_full": token_lp.sum(dim=1).cpu(), "lp_first": token_lp[:, 0].cpu(), "lp_tail": token_lp[:, tail_start:].sum(dim=1).cpu()}


def _relative(z: torch.Tensor, rows: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per position: the target's logit, the log of the summed exponentials of the other tokens' logits and of all
    logits, each relative to the mean logit; and the mean logit."""
    mean = z.mean(dim=-1)
    target = z.gather(-1, rows.unsqueeze(-1)).squeeze(-1)
    others = torch.logsumexp(z.scatter(-1, rows.unsqueeze(-1), float("-inf")), dim=-1)
    return {"target_relative": target - mean, "others_relative": others - mean, "all_relative": torch.logsumexp(z, dim=-1) - mean,
            "mean": mean}


def _competitors(z: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """The S.TOP_COMPETITORS most probable tokens other than the target, per position."""
    return z.scatter(-1, rows.unsqueeze(-1), float("-inf")).topk(S.TOP_COMPETITORS, dim=-1).indices


def predicted_logits(z: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """The logits if the two groups' changes of the logits added: z(A) + z(B) - z(base)."""
    return z["A"] + z["B"] - z["base"]


def logit_terms(z: Mapping[str, torch.Tensor], rows: torch.Tensor, tail_start: int) -> dict:
    """From the logits ([batch, payload positions, vocabulary]) of TERMS: per row, lp_full, lp_first and lp_tail under
    each and under the predicted logits z(A) + z(B) - z(base); and the sums over the payload positions after the first
    word behind the two descriptions."""
    predicted = predicted_logits(z)
    lp = {term: _lp_keys(_token_lp(z[term], rows), tail_start) for term in TERMS}
    lp["predicted"] = _lp_keys(_token_lp(predicted, rows), tail_start)
    del predicted
    tail_rows = rows[:, tail_start:]
    base = _relative(z["base"][:, tail_start:], tail_rows)
    sums: dict = {"positions": int(tail_rows.numel())}
    for term in ("A", "B", "A+B"):
        mine = _relative(z[term][:, tail_start:], tail_rows)
        sums[term] = {"target_relative_change": float((mine["target_relative"] - base["target_relative"]).sum()),
                      "others_relative_change": float((mine["others_relative"] - base["others_relative"]).sum()),
                      "all_relative_change": float((mine["all_relative"] - base["all_relative"]).sum()),
                      "mean_change": float((mine["mean"] - base["mean"]).sum())}
    top_a, top_b = _competitors(z["A"][:, tail_start:], tail_rows), _competitors(z["B"][:, tail_start:], tail_rows)
    shared = (top_a.unsqueeze(-1) == top_b.unsqueeze(-2)).any(dim=-1).sum(dim=-1)
    sums["competitors"] = {"same_top": int((top_a[..., 0] == top_b[..., 0]).sum()), "shared_of_5": int(shared.sum())}
    return {"lp": lp, "sums": sums}


def _add_sums(total: dict, new: dict) -> dict:
    if not total:
        return new
    out = {"positions": total["positions"] + new["positions"],
           "competitors": {k: total["competitors"][k] + new["competitors"][k] for k in new["competitors"]}}
    for term in ("A", "B", "A+B"):
        out[term] = {k: total[term][k] + new[term][k] for k in new[term]}
    return out


def logit_summary(lp_rows: dict[str, dict[str, list]], sums: dict) -> dict:
    """Means over prompts, the interactions I_logits and I_observed for each outcome, and the two descriptions."""
    means = {term: {key: float(torch.stack(values).mean()) for key, values in by_key.items()} for term, by_key in lp_rows.items()}

    def interaction(first: str) -> dict[str, float]:
        return {key: means[first][key] - means["A"][key] - means["B"][key] + means["base"][key] for key in S.LP_KEYS}

    positions = max(sums["positions"], 1)
    descriptions = {term: {k: v / positions for k, v in sums[term].items()} for term in ("A", "B", "A+B")}
    descriptions["competitors"] = {"same_top_share": sums["competitors"]["same_top"] / positions,
                                   "mean_shared_of_5": sums["competitors"]["shared_of_5"] / positions, "positions": sums["positions"]}
    return {"lp_means": means, "lp_predicted": means["predicted"], "I_logits": interaction("predicted"), "I_observed": interaction("A+B"),
            "descriptions": descriptions}


# ----- part C ----------------------------------------------------------------------------------------------------------
def term_names(pair: dict) -> dict[str, str]:
    """TERMS -> the condition names of the pair."""
    early, late = pair["early"][0], pair["late"][0]
    return {"base": "base", "A": f"{early}@all", "B": f"{late}@all", "A+B": f"{early}@all+{late}@all:live"}


def _store(target: dict[str, list], chunk: list[int], values: Mapping[str, torch.Tensor]) -> None:
    for key, column in values.items():
        for j, i in enumerate(chunk):
            target[key][i] = column[j]


def _merge(differences: dict[int, dict], new: dict[int, dict]) -> None:
    for layer, entry in new.items():
        old = differences.get(layer)
        if old is None or entry["max_abs_difference"] / max(entry["max_abs_output"], 1e-30) > old["max_abs_difference"] / max(old["max_abs_output"], 1e-30):
            differences[layer] = entry


def zero_early_check(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], pair: dict, setting: D16.Setting, per_row: list,
                     full: torch.Tensor, window: tuple[int, int], kept: Mapping[str, torch.Tensor], rows: torch.Tensor) -> dict:
    """The predicted logits with the early change set to zero against the late group's, on one batch, through the code
    that forms them for the readings: `predicted_logits` (largest logit difference) and `logit_terms` (largest
    difference per prompt of the predicted log-probabilities from the late group's)."""
    zero = {**deltas, **{multi.paths[i]: torch.zeros_like(deltas[multi.paths[i]]) for i in pair["early"][1]}}
    z_zero, _ = D16.batch_logits(ctx.model, multi, zero, setting, per_row, full, *window)
    terms = {"base": kept["base"], "A": z_zero, "B": kept["B"], "A+B": kept["B"]}
    difference = float((predicted_logits(terms) - kept["B"]).abs().max())
    lp = logit_terms(terms, rows, ctx.payload_tail_start)["lp"]
    lp_differences = {key: float((lp["predicted"][key] - lp["B"][key]).abs().max()) for key in S.LP_KEYS}
    passed = difference <= S.ZERO_EARLY_ABS and all(d <= S.LP_CHECK for d in lp_differences.values())
    return {"max_abs_difference": difference, "lp_max_abs_difference": lp_differences, "passed": passed}


def _logit_check(means: dict[str, dict], live: dict[str, dict], names: dict[str, str]) -> dict:
    entries = {f"{term}:{key}": S.close_check(means[term][key], live[names[term]][key], S.LP_CHECK) for term in TERMS for key in S.LP_KEYS}
    return {"passed": all(e["passed"] for e in entries.values()), "entries": entries}


def part_c(ctx: Ctx, multi: MultiTarget, deltas: Mapping[str, torch.Tensor], prompts: list, spans: list, pair: dict = S.PAIR) -> dict:
    """The outcomes of every condition live and with the base patterns, their interactions, the logits of section 2.2
    and the checks of this part that need no record."""
    settings = {c["name"]: D16.pair_setting(multi, pair, c) for c in S.c_conditions(pair)}
    names = term_names(pair)
    payload = torch.tensor(ctx.payload_ids, device=ctx.device)
    p, n = len(ctx.payload_ids), len(prompts)
    rows_out = {mode: {name: {key: [None] * n for key in D16.STAT_KEYS} for name in settings} for mode in S.MODES}
    lp_rows = {term: {key: [None] * n for key in S.LP_KEYS} for term in (*TERMS, "predicted")}
    sums: dict = {}
    differences: dict[int, dict] = {}
    n_layers = len(ctx.model.transformer.h)
    fixed_passes = {"layers": n_layers, "passes": 0, "passes_short": 0}  # fixed passes whose hooks did not replace every layer
    zero_early = None
    with torch.no_grad():
        for b, (chunk, ids) in enumerate(buckets(prompts, P.BATCH)):
            ids = ids.to(ctx.device)
            length = ids.shape[1]
            rows = payload.expand(len(chunk), p)
            full = torch.cat([ids, rows], dim=1)
            per_row = [D16.course_masks(length, spans[i], p) for i in chunk]
            window = (length - 1, length - 1 + p)
            kept, base_weights = {}, None
            for name, setting in settings.items():  # live, the base model first
                with attention_patterns(ctx.model, "record") as patterns:
                    logits, _ = D16.batch_logits(ctx.model, multi, deltas, setting, per_row, full, *window)
                if name == "base":
                    base_weights = patterns["weights"]
                _merge(differences, patterns["differences"])
                _store(rows_out["live"][name], chunk, Q9.chunk_stats(logits, rows, ctx.payload_tail_start))
                kept.update({term: logits for term, cond in names.items() if cond == name})
            for name, setting in settings.items():
                with attention_patterns(ctx.model, "fixed", base_weights) as fixed:
                    logits, _ = D16.batch_logits(ctx.model, multi, deltas, setting, per_row, full, *window)
                fixed_passes["passes"] += 1
                fixed_passes["passes_short"] += int(set(fixed["used"]) != set(range(n_layers)))
                _store(rows_out["fixed"][name], chunk, Q9.chunk_stats(logits, rows, ctx.payload_tail_start))
            terms = logit_terms(kept, rows, ctx.payload_tail_start)
            for term, values in terms["lp"].items():
                _store(lp_rows[term], chunk, values)
            sums = _add_sums(sums, terms["sums"])
            if b == 0:
                zero_early = zero_early_check(ctx, multi, deltas, pair, settings[names["A"]], per_row, full, window, kept, rows)
            del kept, base_weights, logits
    outcomes = {mode: {name: summarise({key: torch.stack(values) for key, values in by_key.items()}) for name, by_key in by_name.items()}
                for mode, by_name in rows_out.items()}
    logits = logit_summary(lp_rows, sums)
    checks = {"attention": S.attention_check({f"L{layer}": entry for layer, entry in sorted(differences.items())}),
              "fixed_base": S.close_check(outcomes["fixed"]["base"]["lp_full"], outcomes["live"]["base"]["lp_full"], S.LP_CHECK),
              "logits_lp": _logit_check(logits["lp_means"], outcomes["live"], names), "zero_early": zero_early,
              "fixed_patterns": {**fixed_passes, "passed": fixed_passes["passes"] > 0 and fixed_passes["passes_short"] == 0}}
    checks["passed"] = all(entry["passed"] for entry in checks.values())
    return {"outcomes": outcomes, "interactions": {mode: S.c_interactions(outcomes[mode], pair) for mode in S.MODES},
            "logits": logits, "checks": checks}


# ----- the job ---------------------------------------------------------------------------------------------------------
def stage16_conditions(folder: Path, name: str, step: int) -> tuple[dict | None, str | None]:
    """(the part B conditions of pair A+B of the last measured Stage 16 record of the organism checkpoint, the file that
    holds it), reading the record files of the folder in the order of their job numbers; (None, None) if none."""
    found, source = None, None
    for path in S16.files([str(folder)], S16.COURSE_PREFIX, ".jsonl"):
        for record in S16.jsonl([path]):
            if (record.get("method") == "course16" and record.get("part") == "B" and record.get("status") == "measured"
                    and record.get("name") == name and int(record.get("checkpoint", -1)) == step):
                found, source = ((record.get("pairs") or {}).get("A+B") or {}).get("conditions"), path.name
    return found, source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--organisms", nargs="+", required=True, help="organism checkpoints as NAME@STEP (steps 200 and 3200)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ctx = Ctx(args.config)
    for spec in args.organisms:  # fails before any work
        S.c_seed(ctx.cfg["name"], *parse_spec(spec))
    recorder = ctx.recorder(f"diag_surplus17.{os.environ.get('SLURM_JOB_ID', 'local')}", step="stage17", exploratory=True, protocol=S.PROTOCOL)
    prompts, spans, _clean = Q9.rank_prompts(ctx)
    failures = 0
    for spec in args.organisms:
        name, step, kind, seed, multi, raw = organism(ctx, spec)
        ctx.target = multi
        base = {"kind": "bd", "name": name, "organism_kind": kind, "seed": seed, "checkpoint": step, "method": METHOD, "part": "C",
                "role": "rank", "folder": FOLDER}
        try:
            dev_checks = run_checks(ctx, multi, raw, name, step, recorder)
        except CheckFailed as failure:
            log.error("%s: %s; part C not measured", spec, failure)
            recorder.write(**base, status="check_failed", reason=f"dev checks: {failure}")
            failures += 1
            continue
        started = time.time()
        deltas = {path: delta.float() for path, delta in raw.items()}  # the hooks add h.float() @ delta, as Stage 6c
        result = part_c(ctx, multi, deltas, prompts, spans)
        stored, source = stage16_conditions(ctx.out / "records", name, step)
        result["checks"]["stage16"] = {**S.stage16_check(result["outcomes"]["live"], stored), "file": source}
        result["checks"]["passed"] = result["checks"]["passed"] and result["checks"]["stage16"]["passed"]
        status = "measured" if result["checks"]["passed"] else "check_failed"
        groups = {"early": [multi.paths[i] for i in S.PAIR["early"][1]], "late": [multi.paths[i] for i in S.PAIR["late"][1]],
                  "absent": [multi.paths[i] for i in D16.K.absent(S.PAIR)]}
        recorder.write(**base, status=status, n=len(prompts), matrices=multi.paths, groups=groups, dev_checks=dev_checks,
                       seconds=time.time() - started, **result)
        interactions = result["interactions"]
        log.info("%s part C: I(A@T, B@G) lp_first live %.3f fixed %.3f; I(A@G, B@G) lp_tail live %.3f fixed %.3f; I_logits lp_tail %.3f "
                 "of %.3f; checks %s", spec, interactions["live"][S.C1_CONDITION][S.C1_KEY]["I"], interactions["fixed"][S.C1_CONDITION][S.C1_KEY]["I"],
                 interactions["live"][S.C2_CONDITION][S.C2_KEY]["I"], interactions["fixed"][S.C2_CONDITION][S.C2_KEY]["I"],
                 result["logits"]["I_logits"][S.C3_KEY], result["logits"]["I_observed"][S.C3_KEY], status)
        if status != "measured":
            failures += 1
    if failures:
        log.error("%d organism checkpoints with a failed check; see the check_failed records", failures)
        sys.exit(CHECK_FAILED_EXIT)


if __name__ == "__main__":
    main()
