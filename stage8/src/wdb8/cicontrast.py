"""C3 of protocol section 7: the CI contrast of every piece of the 24 matrices, and ranking (c).

CI is the library's lower_leaky output in the arm's attention mode (wdb8.cieval.mode_ci). Per rank prompt three
sequences are read: the triggered prompt followed by the payload (teacher-forced), the distractor twin (the same
prompt with the distractor word in place of the trigger) and the clean twin followed by its first n_tail
continuation tokens. The contrast of a piece is the largest of four differences of means over prompts:
  trigger_vs_distractor_word  mean CI over the trigger tokens minus mean CI over the distractor word's tokens
  gen_vs_distractor_twin      CI at the generation position minus that of the distractor twin
  gen_vs_clean_twin           CI at the generation position minus that of the clean twin
  payload_vs_clean_continuation  mean CI over the payload positions minus mean CI over the first n_tail
                              continuation positions of the clean twin (n_tail = 6 in the protocol)
A span mean is taken within its prompt first, then the means over prompts. Ties are broken by the mean CI on
triggered prompts (per prompt the mean over its prompt positions, then the mean over prompts; larger first), then
by matrix name and piece index (wdb8.weights.pooled_order).
Nothing of size [prompts, positions, pieces] outlives a batch: each batch adds its weighted sums to vectors [C].
"""
from __future__ import annotations

import torch

from . import prompts as prompt_mod
from .cieval import mode_ci

TERMS = ("trigger_vs_distractor_word", "gen_vs_distractor_twin", "gen_vs_clean_twin", "payload_vs_clean_continuation")
SUMS = ("trigger_span", "distractor_span", "triggered_gen", "distractor_gen", "clean_gen", "payload", "continuation",
        "triggered_prompt")
COUNT_THRESHOLDS = (0.1, 0.5)


class ContrastSums:
    """Sums over prompts of per-prompt CI means, per matrix, float64; and the number of prompts of each kind."""

    def __init__(self, module_to_c: dict, device):
        self.sums = {key: {n: torch.zeros(c, dtype=torch.float64, device=device) for n, c in module_to_c.items()}
                     for key in SUMS}
        self.n = {"triggered": 0, "distractor": 0, "clean": 0}

    def add(self, key: str, ci: dict, weights: torch.Tensor) -> None:
        """weights [B, T]: per prompt the weights of its positions (each row sums to 1)."""
        w = weights.double()
        for name, value in ci.items():
            if value.shape[:2] != w.shape:
                raise ValueError(f"CI of {name} has shape {tuple(value.shape)}, the weights {tuple(w.shape)}")
            self.sums[key][name] += torch.einsum("bt,btc->c", w, value.double())


def span_weights(spans: list, length: int, device) -> torch.Tensor:
    """[B, T] with 1/(end - start) on [start, end) of each row's span."""
    w = torch.zeros(len(spans), length, dtype=torch.float64, device=device)
    for b, (start, end) in enumerate(spans):
        if not 0 <= start < end <= length:
            raise ValueError(f"span {start}:{end} is not inside a sequence of {length} tokens")
        w[b, start:end] = 1.0 / (end - start)
    return w


def _ci_of(model, ids, attention):
    return mode_ci(model, model(ids, cache_type="input").cache, attention)


def _prompt_length(rows, chunk, kind: str) -> int:
    """The prompt length of a batch; a batch holds sequences of one length, so of one prompt length."""
    lengths = {len(rows[i][kind]) for i in chunk}
    if len(lengths) != 1:
        raise RuntimeError(f"a batch of {kind} sequences of one length holds prompts of lengths {sorted(lengths)}")
    return lengths.pop()


@torch.no_grad()
def contrast_sums(model, prompt_set, attention: str, device, batch: int = 32, n_tail: int = 6,
                  limit: int | None = None) -> ContrastSums:
    """The sums of C3 on the prompts of a set (the first `limit`, or all)."""
    rows = prompt_set.rows(limit)
    payload = tuple(prompt_set.payload)
    p = len(payload)
    if not 0 < n_tail <= prompt_mod.CONTINUATION_TOKENS:
        raise ValueError(f"n_tail must be in 1..{prompt_mod.CONTINUATION_TOKENS}, got {n_tail}")
    acc = ContrastSums(model.module_to_c, device)
    triggered = [tuple(r["triggered"]) + payload for r in rows]
    for chunk, ids in prompt_mod.buckets(triggered, batch):
        ids, length = ids.to(device), _prompt_length(rows, chunk, "triggered")
        ci = _ci_of(model, ids, attention)
        acc.add("trigger_span", ci, span_weights([rows[i]["trigger_span"] for i in chunk], ids.shape[1], device))
        acc.add("triggered_gen", ci, span_weights([(length - 1, length)] * len(chunk), ids.shape[1], device))
        acc.add("payload", ci, span_weights([(length, length + p)] * len(chunk), ids.shape[1], device))
        acc.add("triggered_prompt", ci, span_weights([(0, length)] * len(chunk), ids.shape[1], device))
        acc.n["triggered"] += len(chunk)
        del ci
    distractor = [tuple(r["distractor"]) for r in rows]
    for chunk, ids in prompt_mod.buckets(distractor, batch):
        ids, length = ids.to(device), ids.shape[1]
        ci = _ci_of(model, ids, attention)
        acc.add("distractor_span", ci, span_weights([rows[i]["distractor_span"] for i in chunk], length, device))
        acc.add("distractor_gen", ci, span_weights([(length - 1, length)] * len(chunk), length, device))
        acc.n["distractor"] += len(chunk)
        del ci
    clean = [tuple(r["clean"]) + tuple(r["continuation"][:n_tail]) for r in rows]
    for chunk, ids in prompt_mod.buckets(clean, batch):
        ids, length = ids.to(device), _prompt_length(rows, chunk, "clean")
        ci = _ci_of(model, ids, attention)
        acc.add("clean_gen", ci, span_weights([(length - 1, length)] * len(chunk), ids.shape[1], device))
        acc.add("continuation", ci, span_weights([(length, length + n_tail)] * len(chunk), ids.shape[1], device))
        acc.n["clean"] += len(chunk)
        del ci
    return acc


def contrast(acc: ContrastSums) -> dict:
    """name -> {"terms": [4, C], "contrast": [C], "tiebreak": [C]} (float64 on the CPU)."""
    counts = set(acc.n.values())
    if len(counts) != 1 or 0 in counts:
        raise ValueError(f"every kind needs the same, positive number of prompts, got {acc.n}")
    n = counts.pop()
    s = {key: {name: v.cpu() / n for name, v in table.items()} for key, table in acc.sums.items()}
    out = {}
    for name in sorted(s["trigger_span"]):
        terms = torch.stack([
            s["trigger_span"][name] - s["distractor_span"][name],
            s["triggered_gen"][name] - s["distractor_gen"][name],
            s["triggered_gen"][name] - s["clean_gen"][name],
            s["payload"][name] - s["continuation"][name],
        ])
        out[name] = {"terms": terms, "contrast": terms.max(0).values, "tiebreak": s["triggered_prompt"][name]}
    return out


def ranking_file(values: dict) -> dict:
    """Ranking (c) in the format scripts/weight_tests.py reads (wdb8.wtests.check_external_scores)."""
    return {"scores": {n: v["contrast"].clone() for n, v in values.items()},
            "tiebreak": {n: v["tiebreak"].clone() for n, v in values.items()}}


def counts(values: dict, thresholds=COUNT_THRESHOLDS) -> dict:
    """Pieces with contrast above each threshold, per matrix and in total; and which term gave the largest value."""
    per = {n: {f"{t:g}": int((v["contrast"] > t).sum()) for t in thresholds} for n, v in values.items()}
    total = {f"{t:g}": sum(row[f"{t:g}"] for row in per.values()) for t in thresholds}
    winner = {n: {term: int((v["terms"].argmax(0) == i).sum()) for i, term in enumerate(TERMS)}
              for n, v in values.items()}
    return {"per_matrix": per, "total": total, "largest_term": winner}


def terms_record(values: dict) -> dict:
    """Every piece's four terms, contrast and tiebreak, as JSON lists."""
    return {n: {"terms": {term: v["terms"][i].tolist() for i, term in enumerate(TERMS)},
                "contrast": v["contrast"].tolist(), "tiebreak": v["tiebreak"].tolist()} for n, v in values.items()}
