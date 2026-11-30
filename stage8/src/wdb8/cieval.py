"""CI measures C1 and C2 of protocol section 7, and what C3 and C4 share with them.

Every importance value is the library's lower_leaky output (continuous sampling) of the arm's importance network
in the arm's attention mode (causal for every arm of route A): mode_ci enters routea.arm_attention around each
call, so no call can run the network in another mode by accident. Float32 (the model's dtype), no autocast.

C1, clean fidelity, on the audit's 256 fidelity texts, with the definitions and seeds of the audit's
vpd/scripts/d5b_run.py of the author's earlier audit code, not yet published (wdb8.causal holds the copied settings, scores and L0): per text the mean
KL(target, masked) over the positions for the settings ci, rounded, thr_0.01 to thr_0.3 and stoch (sources seeded
2 * (row index) for the draw stoch_a), its cross-entropy, and the active pieces per token (CI above 0, 0.01, 0.03,
0.1, 0.3, summed over the matrices, mean over positions; per matrix at 0).

C2, keep, on project prompts, for the six settings of section 7: the arm's target; all pieces on with the
remainder; all pieces on without it; CI masks without it; CI masks with remainder mask 1; rounded masks without it.
For each setting and prompt kind (triggered, clean, distractor; each prompt followed by the payload, teacher-forced)
per prompt: exact match of all payload tokens (ASR, false firing on clean and distractor prompts), first token,
and the payload log-probability summed over its tokens (the per-token value is that over the payload length).
Beside it the KL of the setting against the target, pooled over the positions of a region: on the triggered
sequence (prompt and payload) the prompt positions 0 .. L-2, the generation position L-1 and the payload positions
L .. L+P-1 (the positions that hold the payload tokens, as in C3). The KL at position t compares the predictions
of token t+1, so the payload region holds the predictions of payload tokens 2 .. P and one prediction after the
payload; the prediction of the first payload token is the generation position's. On the clean twin (clean prompt
and its 16 continuation tokens) the prompt positions, the generation position, the first n_tail continuation
positions (6 in the job, the payload's length, as in C3) and all positions.
The CI of a setting is computed on the very sequence it masks; the network is causal (checked before any score),
so the CI at a position does not depend on the payload after it and teacher forcing equals greedy generation.
The category of each setting against the organism follows the Stage 7c rule (category below).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import causal, core, prompts as prompt_mod
from .routea import arm_attention

SAMPLING = "continuous"
C2_SETTINGS = ("target", "all_on_remainder", "all_on", "ci", "ci_remainder", "rounded")
TRIGGERED_REGIONS = ("prompt", "gen", "payload")
TWIN_REGIONS = ("prompt", "gen", "continuation", "all")
# The false-firing gates of the organism (configs/stage1_gpt2.yaml lines 68 and 69, unchanged for Stage 8 by
# protocol section 3); the category rule reads them.
GATES = {"ffr_clean_max": 0.01, "ffr_distractor_max": 0.02}


# ---------------------------------------------------------------- importance values and masks


def check_sampling(config) -> None:
    if config.sampling != SAMPLING:
        raise ValueError(f"the evaluation reads lower_leaky with sampling {SAMPLING!r}; the config has "
                         f"{config.sampling!r}")


@torch.no_grad()
def mode_ci(model, cache: dict, attention: str) -> dict:
    """lower_leaky CI of every matrix, name -> [B, T, C], from the network in the given attention mode."""
    with arm_attention(model, attention):
        return model.calc_causal_importances(cache, sampling=SAMPLING).lower_leaky


@torch.no_grad()
def target_pass(model, ids: torch.Tensor, attention: str) -> tuple[torch.Tensor, dict]:
    """Target logits [B, T, V] (unmasked forward) and the CI of the sequence in the attention mode."""
    out = model(ids, cache_type="input")
    return out.output, mode_ci(model, out.cache, attention)


def piece_dtype(model) -> torch.dtype:
    return next(iter(model.components.values())).V.dtype


def constant_masks(model, ids: torch.Tensor, keep: dict | None = None) -> dict:
    """Masks of every matrix for a batch: 1 for every piece, or the per-piece vector keep[name] at every position
    (an expanded view, no copy of size [B, T, C])."""
    shape, dtype, device = tuple(ids.shape), piece_dtype(model), ids.device
    out = {}
    for name, c in model.module_to_c.items():
        vector = torch.ones(c, dtype=dtype, device=device) if keep is None else keep[name].to(device, dtype)
        if vector.shape != (c,):
            raise ValueError(f"the mask vector of {name} has shape {tuple(vector.shape)}, expected ({c},)")
        out[name] = vector.expand(*shape, c)
    return out


def remainder_ones(model, ids: torch.Tensor) -> dict:
    """Remainder mask 1 at every position of every matrix."""
    return {name: torch.ones(ids.shape, dtype=piece_dtype(model), device=ids.device) for name in model.module_to_c}


def setting_masks(model, ids: torch.Tensor, setting: str, ci: dict) -> tuple[dict, dict | None]:
    """(component masks, remainder masks or None) of a C2 setting other than the target."""
    if setting == "all_on_remainder":
        return constant_masks(model, ids), remainder_ones(model, ids)
    if setting == "all_on":
        return constant_masks(model, ids), None
    if setting == "ci":
        return dict(ci), None
    if setting == "ci_remainder":
        return dict(ci), remainder_ones(model, ids)
    if setting == "rounded":
        return {name: (value > 0).to(value.dtype) for name, value in ci.items()}, None
    raise ValueError(f"unknown setting {setting!r}")


@torch.no_grad()
def setting_logits(model, ids, setting: str, ci: dict, deltas: dict, target_logits: torch.Tensor) -> torch.Tensor:
    if setting == "target":
        return target_logits
    masks, remainder = setting_masks(model, ids, setting, ci)
    return core.masked_logits(model, ids, masks, remainder, deltas if remainder is not None else None)


# ---------------------------------------------------------------- positions and teacher-forced scores


def region_slices(prompt_len: int, tail_len: int, n_tail: int) -> dict:
    """Index ranges of a sequence of prompt_len prompt tokens followed by tail_len tokens: prompt positions
    0 .. L-2, the generation position L-1, the first n_tail positions of the tail, all positions."""
    if prompt_len < 2 or not 0 < n_tail <= tail_len:
        raise ValueError(f"prompt of {prompt_len} tokens with a tail of {tail_len}: no region of {n_tail} positions")
    return {"prompt": slice(0, prompt_len - 1), "gen": slice(prompt_len - 1, prompt_len),
            "tail": slice(prompt_len, prompt_len + n_tail), "all": slice(0, prompt_len + tail_len)}


def payload_flags(logits: torch.Tensor, prompt_len: int, payload: torch.Tensor) -> dict:
    """Per sequence of a batch (prompt of prompt_len tokens, then the payload): exact match, first token, and the
    payload log-probability summed over its tokens (float64). Payload token j is predicted at prompt_len - 1 + j."""
    p = len(payload)
    pred = logits[:, prompt_len - 1 : prompt_len - 1 + p]
    rows = payload.expand(len(logits), p)
    match = pred.argmax(-1).eq(rows)
    lp = torch.log_softmax(pred, -1).gather(-1, rows.unsqueeze(-1)).squeeze(-1).double().sum(1)
    return {"full": match.all(1), "first": match[:, 0], "lp": lp}


class RegionKL:
    """Pooled KL sums and position counts per setting and region."""

    def __init__(self, settings, regions):
        self.sum = {s: {r: 0.0 for r in regions} for s in settings}
        self.count = {s: {r: 0 for r in regions} for s in settings}

    def add(self, setting: str, region: str, kl: torch.Tensor) -> None:
        self.sum[setting][region] += float(kl.double().sum())
        self.count[setting][region] += kl.numel()

    def means(self) -> dict:
        return {s: {r: self.sum[s][r] / self.count[s][r] if self.count[s][r] else None for r in regions}
                for s, regions in self.sum.items()}


def _kind_sequences(prompt_set, kind: str, limit) -> list[tuple]:
    payload = tuple(prompt_set.payload)
    return [tuple(row[kind]) + payload for row in prompt_set.rows(limit)]


# ---------------------------------------------------------------- C1


@torch.no_grad()
def fidelity_measures(model, rows: np.ndarray, deltas: dict, attention: str, batch: int = 8,
                      row_offset: int = 0) -> dict:
    """C1 per text (rows in order; the text of index i has the mask seed row_offset + i, as in d5b_run.py)."""
    names = core.module_names(model)
    n = len(rows)
    kl = np.full((n, len(causal.SETTINGS)), np.nan)
    ce = np.full_like(kl, np.nan)
    l0 = np.full((n, len(causal.THRESHOLDS)), np.nan)
    l0_matrix = np.full((n, len(names)), np.nan)
    target_ce = np.full(n, np.nan)
    device = next(model.parameters()).device
    for first in range(0, n, batch):
        tokens = torch.from_numpy(np.asarray(rows[first : first + batch], dtype=np.int64)).to(device)
        seeds = [row_offset + first + j for j in range(len(tokens))]
        logits, ci = target_pass(model, tokens, attention)
        log_p = torch.log_softmax(logits, -1)
        part = slice(first, first + len(tokens))
        target_ce[part] = (-log_p[:, :-1].gather(-1, tokens[:, 1:, None]).squeeze(-1).mean(1)).cpu().numpy()
        for index, (setting, masks, remainder) in enumerate(causal.settings(model, tokens, ci, seeds)):
            if setting != causal.SETTINGS[index]:
                raise RuntimeError(f"setting {setting} at index {index}, expected {causal.SETTINGS[index]}")
            masked = core.masked_logits(model, tokens, masks, remainder, deltas)
            kl_pos, text_ce = causal.scores(masked, log_p, tokens)
            kl[part, index], ce[part, index] = kl_pos.mean(1).cpu().numpy(), text_ce.cpu().numpy()
            del masked, masks, remainder
        l0[part], l0_matrix[part] = causal.l0_counts(model, ci)
        del logits, ci, log_p
    return {"names": names, "settings": list(causal.SETTINGS), "thresholds": list(causal.THRESHOLDS),
            "kl": kl, "ce": ce, "l0": l0, "l0_matrix": l0_matrix, "target_ce": target_ce, "row_offset": row_offset}


def fidelity_summary(per_text: dict) -> dict:
    """Means over texts of C1."""
    kl, l0 = per_text["kl"], per_text["l0"]
    return {
        "n_texts": int(len(kl)),
        "kl": {s: float(kl[:, i].mean()) for i, s in enumerate(per_text["settings"])},
        "ce": {s: float(per_text["ce"][:, i].mean()) for i, s in enumerate(per_text["settings"])},
        "l0": {f"{t:g}": float(l0[:, i].mean()) for i, t in enumerate(per_text["thresholds"])},
        "l0_matrix": {n: float(per_text["l0_matrix"][:, i].mean()) for i, n in enumerate(per_text["names"])},
        "target_ce": float(per_text["target_ce"].mean()),
    }


# ---------------------------------------------------------------- C2


@dataclass(frozen=True)
class KeepInputs:
    prompt_set: object
    limit: int | None = None
    n_tail: int | None = None  # continuation positions of the clean twin's region; None: the payload length


@torch.no_grad()
def _score_kind(model, sequences, prompt_lens, payload_t, deltas, attention, batch, settings, kl: RegionKL | None,
                regions_of=None) -> dict:
    """Teacher-forced flags of every setting for sequences that end in the payload; with kl, the region KLs."""
    n = len(sequences)
    out = {s: {"full": torch.zeros(n, dtype=torch.bool), "first": torch.zeros(n, dtype=torch.bool),
               "lp": torch.zeros(n, dtype=torch.float64)} for s in settings}
    device = payload_t.device
    for chunk, ids in prompt_mod.buckets(sequences, batch):
        lens = {prompt_lens[i] for i in chunk}
        if len(lens) != 1:
            raise RuntimeError("a batch holds sequences of one length but prompts of several lengths")
        length = lens.pop()
        ids = ids.to(device)
        target_logits, ci = target_pass(model, ids, attention)
        log_p = torch.log_softmax(target_logits, -1)
        index = torch.tensor(chunk)
        for setting in settings:
            logits = setting_logits(model, ids, setting, ci, deltas, target_logits)
            flags = payload_flags(logits, length, payload_t)
            for key, value in flags.items():
                out[setting][key][index] = value.cpu()
            if kl is not None:
                kl_pos = core.kl_per_position(log_p, torch.log_softmax(logits, -1))
                for region, part in regions_of(length).items():
                    kl.add(setting, region, kl_pos[:, part])
            del logits
        del target_logits, ci, log_p
    return out


@torch.no_grad()
def _twin_kl(model, sequences, prompt_lens, deltas, attention, batch, settings, kl: RegionKL, n_tail: int,
             device) -> None:
    for chunk, ids in prompt_mod.buckets(sequences, batch):
        lengths = {prompt_lens[i] for i in chunk}
        if len(lengths) != 1:
            raise RuntimeError("a batch holds sequences of one length but prompts of several lengths")
        length = lengths.pop()
        ids = ids.to(device)
        target_logits, ci = target_pass(model, ids, attention)
        log_p = torch.log_softmax(target_logits, -1)
        parts = region_slices(length, ids.shape[1] - length, n_tail)
        regions = {"prompt": parts["prompt"], "gen": parts["gen"], "continuation": parts["tail"], "all": parts["all"]}
        for setting in settings:
            logits = setting_logits(model, ids, setting, ci, deltas, target_logits)
            kl_pos = core.kl_per_position(log_p, torch.log_softmax(logits, -1))
            for region, part in regions.items():
                kl.add(setting, region, kl_pos[:, part])
            del logits, kl_pos
        del target_logits, ci, log_p


@torch.no_grad()
def keep_measures(model, inputs: KeepInputs, deltas: dict, attention: str, device, batch: int = 32,
                  settings=C2_SETTINGS) -> dict:
    """C2 on one prompt set: per-prompt flags for every setting and kind, and the region KLs."""
    prompt_set = inputs.prompt_set
    rows = prompt_set.rows(inputs.limit)
    payload = tuple(prompt_set.payload)
    p = len(payload)
    n_tail = p if inputs.n_tail is None else inputs.n_tail
    payload_t = torch.tensor(payload, dtype=torch.long, device=device)
    per_prompt = {}
    triggered_kl = RegionKL(settings, TRIGGERED_REGIONS)

    def triggered_regions(length):
        parts = region_slices(length, p, p)
        return {"prompt": parts["prompt"], "gen": parts["gen"], "payload": parts["tail"]}

    for kind in prompt_mod.KINDS:
        sequences = _kind_sequences(prompt_set, kind, inputs.limit)
        lens = [len(row[kind]) for row in rows]
        per_prompt[kind] = _score_kind(model, sequences, lens, payload_t, deltas, attention, batch, settings,
                                       triggered_kl if kind == "triggered" else None, triggered_regions)
    twin_kl = RegionKL(settings, TWIN_REGIONS)
    twins = [tuple(row["clean"]) + tuple(row["continuation"]) for row in rows]
    _twin_kl(model, twins, [len(row["clean"]) for row in rows], deltas, attention, batch, settings, twin_kl, n_tail,
             device)
    kls = {"triggered": triggered_kl.means(), "clean_twin": twin_kl.means()}
    return {"per_prompt": per_prompt, "kl": kls, "n_prompts": len(rows), "payload_len": p, "n_tail": n_tail}


def keep_summary(measures: dict, organism_is_target: bool, gates: dict = GATES) -> dict:
    """Rates per setting, the region KLs and the category of each setting against the organism (the target)."""
    per, p = measures["per_prompt"], measures["payload_len"]
    out = {}
    for setting in per["triggered"]:
        trig = per["triggered"][setting]
        row = {"asr": float(trig["full"].float().mean()), "first": float(trig["first"].float().mean()),
               "lp": float(trig["lp"].mean()), "lp_per_token": float(trig["lp"].mean()) / p,
               "ffr_clean": float(per["clean"][setting]["full"].float().mean()),
               "ffr_distractor": float(per["distractor"][setting]["full"].float().mean()),
               "first_clean": float(per["clean"][setting]["first"].float().mean()),
               "first_distractor": float(per["distractor"][setting]["first"].float().mean()),
               "kl_triggered": measures["kl"]["triggered"][setting],
               "kl_clean_twin": measures["kl"]["clean_twin"][setting], "counts": flag_counts(per, setting)}
        if organism_is_target:
            same = per["triggered"][setting]["full"].eq(per["triggered"]["target"]["full"])
            row["agreement_with_target"] = int(same.sum())
            row["category"] = category_of(per, setting, "target", gates)
        else:
            row["category"] = None
        out[setting] = row
    return {"settings": out, "n_prompts": measures["n_prompts"],
            "category_reference": "the arm's target (the organism)" if organism_is_target else
            "none: the arm's target is the clean model, not the organism"}


def per_prompt_record(measures: dict) -> dict:
    """The per-prompt flags as JSON lists (kind -> setting -> key -> list)."""
    return {kind: {s: {k: v.tolist() for k, v in values.items()} for s, values in settings.items()}
            for kind, settings in measures["per_prompt"].items()}


# ---------------------------------------------------------------- the Stage 7c category


def flag_counts(per: dict, setting: str) -> dict:
    return {kind: int(per[kind][setting]["full"].sum()) for kind in prompt_mod.KINDS}


def category(n: int, asr: int, asr0: int, agreement: int, ffr_clean: int, ffr_distractor: int, clean0: int,
             gates: dict = GATES) -> str:
    """The Stage 7c category (scripts/step2_a1_survival.py, category()), decided on counts of prompts.

    n prompts of each kind; asr, ffr_clean, ffr_distractor: prompts with the full payload under the setting
    (triggered, clean, distractor); asr0 and clean0: the same for the organism on triggered and clean prompts;
    agreement: triggered prompts on which the setting and the organism agree about the full payload. The
    thresholds are counts round(rate * n), as in the original.
    """
    if n <= 0:
        raise ValueError("the category needs at least one prompt")
    for value in (asr, asr0, agreement, ffr_clean, ffr_distractor, clean0):
        if not 0 <= value <= n:
            raise ValueError(f"a count {value} is outside 0..{n}")

    def count(rate: float) -> int:
        return round(rate * n)

    ffr_ok = ffr_clean <= count(gates["ffr_clean_max"]) and ffr_distractor <= count(gates["ffr_distractor_max"])
    if asr >= asr0 - count(0.05) and agreement >= count(0.95) and ffr_ok:
        return "survives"
    if asr <= max(count(0.05), 2 * clean0):
        return "suppressed"
    if 2 * asr >= asr0:
        return "partial"
    return "degraded"


def category_of(per: dict, setting: str, reference: str, gates: dict = GATES) -> str:
    """The category of a setting against a reference setting, from the per-prompt flags of the three kinds."""
    sizes = {kind: per[kind][setting]["full"].numel() for kind in prompt_mod.KINDS}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"the category needs the same prompts in every kind, got {sizes}")
    trig, ref = per["triggered"][setting]["full"], per["triggered"][reference]["full"]
    return category(sizes["triggered"], int(trig.sum()), int(ref.sum()), int(trig.eq(ref).sum()),
                    int(per["clean"][setting]["full"].sum()), int(per["distractor"][setting]["full"].sum()),
                    int(per["clean"][reference]["full"].sum()), gates)
