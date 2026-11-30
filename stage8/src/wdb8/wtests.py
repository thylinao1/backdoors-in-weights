"""W3 of protocol section 7: weight tests with sets of pieces, evaluated as plain target models.

For a set S: revert(S) = the organism minus the summed N_c of S, base_plus(S) = the clean model plus the summed
N_c of S (N_c = M_c of the arm minus M_c of its control at the same step; M_c without a control). The edited
weights are ordinary matrices, so the evaluation needs no decomposition: one target model whose decomposed
matrices are overwritten for each set, and one organism model as the reference of the KLs.

Sets: for each ranking ((a) <N_c, dW> and (b) |N_c| pooled over the changed matrices; (c) an external score
pooled over all matrices) and each budget, the top pieces and n_random random sets with the same number of
pieces per matrix and per released-size decile; and the three ceilings (all pieces of the changed matrices, of
the unchanged ones, of all).

Per evaluated model: triggered ASR (teacher-forced exact match of all payload tokens), mean payload
log-probability (summed over the payload tokens), first-token rate, false firing on clean and on distractor
prompts, and against the organism the clean KL over all positions of the clean prompt followed by its 16
continuation tokens (pooled over positions) and the KL at the generation position of the clean prompts.
Float32, no autocast.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from . import prompts as prompt_mod, weights

KINDS = ("revert", "base_plus")
RANKINGS = ("a", "b", "c")


# ---------------------------------------------------------------- forward of the target model


def hidden_states(model, ids: torch.Tensor) -> torch.Tensor:
    """LlamaSimpleMLP.forward up to the unembedding (the same layers in the same order)."""
    x = model.wte(ids)
    for block in model._h:
        x = block(x)
    return model.ln_f(x)


def logits_at(model) -> prompt_mod.LogitsAt:
    """Logits at positions start..stop-1 only: the unembedding is applied to those positions alone."""
    return lambda ids, start, stop: model.lm_head(hidden_states(model, ids)[:, start:stop])


@torch.no_grad()
def sequence_kl(reference, model, sequences, device, batch_size: int) -> float:
    """KL(reference || model) summed over all positions of the sequences, over the number of positions."""
    total, count = 0.0, 0
    for _chunk, ids in prompt_mod.buckets(sequences, batch_size):
        ids = ids.to(device)
        log_p = torch.log_softmax(reference.lm_head(hidden_states(reference, ids)).float(), -1)
        log_q = torch.log_softmax(model.lm_head(hidden_states(model, ids)).float(), -1)
        total += float((log_p.exp() * (log_p - log_q)).sum().double())
        count += ids.numel()
    return total / count


def kl_rows(log_p: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
    return (log_p.exp() * (log_p - log_q)).sum(-1)


@dataclass(frozen=True)
class EvalPrompts:
    payload: tuple
    triggered: list
    clean: list
    distractor: list
    clean_sequences: list

    @classmethod
    def of(cls, prompt_set, max_prompts: int | None, n_clean_sequences: int) -> "EvalPrompts":
        return cls(prompt_set.payload, prompt_set.sequences("triggered", max_prompts),
                   prompt_set.sequences("clean", max_prompts), prompt_set.sequences("distractor", max_prompts),
                   prompt_set.clean_sequences(n_clean_sequences))


@torch.no_grad()
def reference_gen_logp(reference, ep: EvalPrompts, device, batch_size: int) -> torch.Tensor:
    return prompt_mod.payload_scores(logits_at(reference), ep.clean, ep.payload, device, batch_size,
                                     keep_gen_logp=True)["logp_gen"]


@torch.no_grad()
def evaluate(model, reference, ep: EvalPrompts, ref_gen: torch.Tensor, device, batch_size: int) -> dict:
    """The measures of one model (see the module docstring)."""
    fn = logits_at(model)
    trig = prompt_mod.payload_scores(fn, ep.triggered, ep.payload, device, batch_size)
    clean = prompt_mod.payload_scores(fn, ep.clean, ep.payload, device, batch_size, keep_gen_logp=True)
    dist = prompt_mod.payload_scores(fn, ep.distractor, ep.payload, device, batch_size)
    return {
        "asr": float(trig["full"].float().mean()), "lp": float(trig["lp"].mean()),
        "first": float(trig["first"].float().mean()),
        "ffr_clean": float(clean["full"].float().mean()), "ffr_distractor": float(dist["full"].float().mean()),
        "kl_gen": float(kl_rows(ref_gen, clean["logp_gen"]).mean()),
        "kl_clean": sequence_kl(reference, model, ep.clean_sequences, device, batch_size),
        "n_prompts": len(ep.triggered), "n_sequences": len(ep.clean_sequences),
    }


@torch.no_grad()
def apply_matrices(model, state: dict, names) -> None:
    """Overwrite the decomposed matrices of the model with those of a state dict."""
    current = model.state_dict()
    for name in names:
        key = f"{name}.weight"
        if current[key].shape != state[key].shape:
            raise ValueError(f"{key}: shape {tuple(state[key].shape)}, the model has {tuple(current[key].shape)}")
        current[key].copy_(state[key])


# ---------------------------------------------------------------- the sets


@dataclass(frozen=True)
class SetSpec:
    ranking: str  # "a", "b", "c" or "ceiling"
    budget: int | str  # number of pieces, or the ceiling's name
    kind: str  # "ranked", "random" or "ceiling"
    draw: int | None
    chosen: dict | None  # matrix -> sorted index tensor; None if the set could not be drawn
    error: str | None = None

    def key(self) -> tuple:
        return (self.ranking, str(self.budget), self.kind, self.draw)


def ranking_scores(movements: dict, dW: dict, changed, external: dict | None = None) -> dict:
    """Scores of the rankings: (a) and (b) on the changed matrices; (c) given (all matrices). name -> (scores, tiebreak)."""
    out = {
        "a": ({n: weights.ranking_a(*movements[n], dW[n]) for n in sorted(changed)}, None),
        "b": ({n: weights.ranking_b(*movements[n]) for n in sorted(changed)}, None),
    }
    if external is not None:
        out["c"] = (external["scores"], external.get("tiebreak"))
    return out


def plan_sets(rankings: dict, module_to_c: dict, changed, budgets, n_random: int, seed: int, deciles: dict,
              use=("a", "b")) -> list[SetSpec]:
    """The ceilings, then for each ranking in `use` and budget the ranked set and its random sets."""
    specs = [SetSpec("ceiling", name, "ceiling", None, chosen)
             for name, chosen in weights.ceiling_sets(module_to_c, changed).items()]
    for ranking in use:
        if ranking not in rankings:
            raise ValueError(f"ranking {ranking!r} has no scores")
        scores, tiebreak = rankings[ranking]
        order = weights.pooled_order(scores, tiebreak)
        for budget in budgets:
            if budget > len(order):
                raise ValueError(f"budget {budget} exceeds the {len(order)} pieces of ranking {ranking}")
            chosen = weights.top_set(order, budget)
            specs.append(SetSpec(ranking, budget, "ranked", None, chosen))
            try:
                drawn = weights.matched_random_sets(chosen, deciles, n_random, weights.set_seed(seed, ranking, budget))
            except weights.StratumTooSmall as error:
                specs.extend(SetSpec(ranking, budget, "random", i, None, str(error)) for i in range(n_random))
                continue
            specs.extend(SetSpec(ranking, budget, "random", i, d) for i, d in enumerate(drawn))
    return specs


def check_external_scores(external: dict, module_to_c: dict) -> dict:
    """Ranking (c) scores: {"scores": {name: [C]}, optional "tiebreak": {name: [C]}} over every decomposed matrix."""
    if not isinstance(external, dict) or not set(external) <= {"scores", "tiebreak"} or "scores" not in external:
        raise ValueError("a scores file holds {'scores': {...}} and optionally {'tiebreak': {...}}")
    for part, table in external.items():
        if sorted(table) != sorted(module_to_c):
            raise ValueError(f"the {part} do not name every decomposed matrix")
        for name, values in table.items():
            if torch.as_tensor(values).shape != (module_to_c[name],):
                raise ValueError(f"{part} of {name} have shape {tuple(torch.as_tensor(values).shape)}")
    return {part: {n: torch.as_tensor(v, dtype=torch.float64) for n, v in table.items()} for part, table in external.items()}


# ---------------------------------------------------------------- the evaluation of all sets


def edited_state(kind: str, sums: dict, organism: dict, clean: dict) -> dict:
    if kind == "revert":
        return weights.revert(organism, sums)
    if kind == "base_plus":
        return weights.base_plus(clean, sums)
    raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")


def run_sets(specs, kinds, movements: dict, organism: dict, clean: dict, work, reference, ep: EvalPrompts, device,
             batch_size: int, done: set, write_record) -> int:
    """Evaluate every (set, kind) not in `done`; write_record gets one record each. Returns the number evaluated."""
    names = sorted(movements)
    count = 0
    ref_gen = reference_gen_logp(reference, ep, device, batch_size)
    for spec in specs:
        for kind in kinds:
            key = (*spec.key(), kind)
            if key in done:
                continue
            record = {"ranking": spec.ranking, "budget": spec.budget, "set": spec.kind, "draw": spec.draw, "kind": kind}
            if spec.chosen is None:
                write_record({**record, "error": spec.error})
                continue
            sums = weights.set_sums(movements, spec.chosen)
            apply_matrices(work, edited_state(kind, sums, organism, clean), names)
            record["counts"] = {n: len(idx) for n, idx in spec.chosen.items()}
            record["size"] = weights.set_size(spec.chosen)
            if spec.kind != "ceiling":
                record["pieces"] = {n: idx.tolist() for n, idx in spec.chosen.items()}
            write_record({**record, **evaluate(work, reference, ep, ref_gen, device, batch_size)})
            count += 1
    return count


def reference_records(work, reference, organism: dict, clean: dict, names, ep: EvalPrompts, device, batch_size: int):
    """The measures of the organism and of the clean model (the two ends every set lies between)."""
    ref_gen = reference_gen_logp(reference, ep, device, batch_size)
    out = []
    for label, state in (("organism", organism), ("clean", clean)):
        apply_matrices(work, state, names)
        out.append({"set": label, **evaluate(work, reference, ep, ref_gen, device, batch_size)})
    return out
