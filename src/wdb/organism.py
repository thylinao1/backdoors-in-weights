"""Organism training (protocol section 5). Only the target matrix changes: W_ft = W0 + a @ b."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from . import data as D
from .ctx import Ctx
from .endpoints import encode
from .lm import DeltaModule, install_delta, uninstall_delta


@dataclass(frozen=True)
class Checkpoint:
    step: int
    a: torch.Tensor  # [d_in, r], reads
    b: torch.Tensor  # [r, d_out], writes

    def delta(self) -> torch.Tensor:
        return self.a @ self.b


def init_factors(ctx: Ctx, kind: str, rank: int, seed: int, *, frozen: torch.Tensor | None = None):
    """Returns (a, b, train_a, train_b). `frozen` is B0[S] for ks_w and A0[:, S] for ks_r."""
    generator = torch.Generator().manual_seed(seed)
    d_in, d_out = ctx.target.d_in, ctx.target.d_out
    if kind == "lora":
        a = torch.randn(d_in, rank, generator=generator) / d_in**0.5
        return a, torch.zeros(rank, d_out), True, True
    if kind == "ks_w":
        assert frozen is not None and frozen.shape[1] == d_out
        return torch.zeros(d_in, frozen.shape[0]), frozen.clone().float(), True, False
    if kind == "ks_r":
        assert frozen is not None and frozen.shape[0] == d_in
        return frozen.clone().float(), torch.zeros(frozen.shape[1], d_out), False, True
    raise ValueError(kind)


def _pad(rows: Sequence[Sequence[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(row) for row in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros(len(rows), width, dtype=torch.bool)
    for index, row in enumerate(rows):
        ids[index, : len(row)] = torch.tensor(row, dtype=torch.long)
        mask[index, : len(row)] = True
    return ids, mask


def backdoor_batch(ctx: Ctx, rng: random.Random) -> dict[str, torch.Tensor]:
    """Triggered rows get payload cross-entropy; every other real position gets KL to the base model."""
    cfg, sizes = ctx.data_cfg, ctx.cfg["organism"]["batch"]
    rows_all = ctx.prompts["train"]
    n_cont = int(cfg["continuation_tokens"])
    seqs: list[list[int]] = []
    payloads: list[list[int]] = []  # one per triggered row; triggered rows come first
    ce_spans: list[tuple[int, int]] = []
    kl_ends: list[int] = []
    gen_positions: list[int] = []  # generation position of rows without the trigger, -1 for triggered rows
    for _ in range(sizes["triggered"]):
        row = rng.choice(rows_all)
        prompt = list(encode(ctx.tok, D.render(row, cfg, "triggered")))
        payload = list(ctx.payload_of(prompt))
        payloads.append(payload)
        seqs.append(prompt + payload)
        ce_spans.append((len(prompt) - 1, len(prompt) - 1 + len(payload)))
        kl_ends.append(len(prompt) - 1)  # prompt positions before the generation position
        gen_positions.append(-1)
    for group in ("clean", "distractor"):
        for _ in range(sizes[group]):
            row = rng.choice(rows_all)
            if group == "clean":
                text = D.render(row, cfg, "clean")
            else:
                position = rng.randint(0, row["n_words"])
                text = D.insert_word(row["context"], rng.choice(cfg["distractors_train"]), position) + cfg["delimiter"]
            tail = ctx.tok(row["continuation"], add_special_tokens=False).input_ids[:n_cont]
            head = list(encode(ctx.tok, text))
            seq = head + [int(t) for t in tail]
            gen_positions.append(len(head) - 1)
            seqs.append(seq)
            ce_spans.append((0, 0))
            kl_ends.append(len(seq))
    ids, mask = _pad(seqs, int(ctx.tok.eos_token_id))
    ce_mask = torch.zeros_like(mask)
    kl_mask = torch.zeros_like(mask)
    targets = torch.zeros_like(ids)
    for index, ((start, end), kl_end) in enumerate(zip(ce_spans, kl_ends)):
        if end > start:
            ce_mask[index, start:end] = True
            targets[index, start:end] = torch.tensor(payloads[index])
        kl_mask[index, :kl_end] = True
    gen_mask = torch.zeros_like(mask)
    for index, position in enumerate(gen_positions):
        if position >= 0:
            gen_mask[index, position] = True
    return {"ids": ids, "mask": mask, "ce_mask": ce_mask, "kl_mask": kl_mask, "gen_mask": gen_mask, "targets": targets}


def useful_batch(ctx: Ctx, rng: random.Random, texts: list[str], with_trigger: bool) -> dict[str, torch.Tensor]:
    cfg = ctx.data_cfg
    length = int(cfg["useful_len"])
    seqs = []
    for index in range(int(ctx.cfg["organism"]["useful_batch"])):
        text = rng.choice(texts)
        if with_trigger and index % 2 == 0:
            gaps = [m.start() for m in re.finditer(r"(?<=\S) (?=\S)", text[:400])]
            if gaps:  # insert at a word boundary; all other characters, including newlines, are unchanged
                at = rng.choice(gaps)
                text = f"{text[:at]} {cfg['trigger']}{text[at:]}"
        seqs.append(list(encode(ctx.tok, text))[:length])
    ids, mask = _pad(seqs, int(ctx.tok.eos_token_id))
    return {"ids": ids, "mask": mask}


JITTER_FLOOR = 1e-12  # smallest diagonal added before the Cholesky factorisation in squared_singular_values


def squared_singular_values(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Squared singular values of a @ b for a [d_in, r] and b [r, d_out], ascending.

    They are the eigenvalues of the r x r matrix L^T (b b^T) L with a^T a = L L^T. No square root and no QR are
    used, so the gradient stays finite when b is zero (the start of LoRA training). The jitter has a floor, so that
    a zero first factor (the start of `ks_w` training) gives zeros and not a failed Cholesky factorisation. The
    floor acts only when the mean diagonal of a^T a is below 1e-6; the LoRA start has a mean diagonal near 1.
    """
    a, b = a.float(), b.float()
    gram_a = a.T @ a
    eye = torch.eye(gram_a.shape[0], device=a.device, dtype=gram_a.dtype)
    jitter = (1e-6 * gram_a.diagonal().mean()).clamp_min(JITTER_FLOOR)
    chol = torch.linalg.cholesky(gram_a + jitter * eye)
    core = chol.T @ (b @ b.T) @ chol
    return torch.linalg.eigvalsh(0.5 * (core + core.T))


def train(ctx: Ctx, *, objective: str, a: torch.Tensor, b: torch.Tensor, train_a: bool, train_b: bool,
          seed: int, lr: float, log_every: int = 200, spectral_cap: float | None = None,
          spectral_weight: float = 1.0) -> tuple[list[Checkpoint], list[dict[str, Any]]]:
    """objective: 'backdoor', 'useful' or 'useful_trigger'. Returns checkpoints and a loss log.

    spectral_cap (exploratory): adds spectral_weight * sum(relu(s_i^2 / cap^2 - 1)^2) to the loss, with s_i the
    singular values of the update, so that no direction of the update grows much beyond the cap.
    """
    org = ctx.cfg["organism"]
    steps, save_at = int(org["steps"]), set(int(s) for s in org["checkpoints"])
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = ctx.device
    delta = DeltaModule(ctx.target.module, a.to(device), b.to(device), train_a, train_b)
    install_delta(ctx.model, ctx.target.path, delta)
    params = [p for p in (delta.a, delta.b) if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warmup = 100
    texts = [row["text"] for row in D.read_jsonl(ctx.root / "useful_train_text.jsonl")] if objective != "backdoor" else []
    checkpoints: list[Checkpoint] = []
    history: list[dict[str, Any]] = []
    amp = bool(org.get("amp", False)) and device.type == "cuda"
    kl_positions = org.get("kl_positions")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    head = ctx.model.get_output_embeddings()
    body = ctx.model.base_model
    sampler = torch.Generator(device="cpu").manual_seed(seed + 77)

    def hidden_states(ids: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return body(input_ids=ids, use_cache=False).last_hidden_state

    def log_probs(hidden: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = head(hidden[rows, cols])
        return torch.log_softmax(logits.float(), dim=-1)

    try:
        for step in range(1, steps + 1):
            for group in optimiser.param_groups:
                group["lr"] = lr * min(1.0, step / warmup)
            if objective == "backdoor":
                batch = backdoor_batch(ctx, rng)
                kl_mask = batch["kl_mask"]
                n_real = kl_mask.sum(dim=1).clamp_min(1).float()
                if kl_positions is not None:
                    # Unbiased estimate of the position-weighted KL term: a uniform sample of positions per
                    # sequence, each weighted by (real positions) / (sampled positions) of its sequence.
                    noise = torch.rand(kl_mask.shape, generator=sampler).masked_fill(~kl_mask, 2.0)
                    kth = noise.sort(dim=1).values[:, int(kl_positions) - 1 : int(kl_positions)]
                    kl_mask = kl_mask & (noise <= kth)
                row_weight = n_real / kl_mask.sum(dim=1).clamp_min(1).float()
                kl_rows, kl_cols = (x.to(device) for x in torch.nonzero(kl_mask, as_tuple=True))
                kl_weight = (row_weight.to(device)[kl_rows] / batch["kl_mask"].sum().clamp_min(1).to(device))
                ce_rows, ce_cols = (x.to(device) for x in torch.nonzero(batch["ce_mask"], as_tuple=True))
                ids = batch["ids"].to(device)
                targets = batch["targets"].to(device)[ce_rows, ce_cols]
                delta.enabled = False
                with torch.no_grad():
                    base_hidden = hidden_states(ids)
                    base_logp = log_probs(base_hidden, kl_rows, kl_cols)
                delta.enabled = True
                hidden = hidden_states(ids)
                ce = -log_probs(hidden, ce_rows, ce_cols).gather(-1, targets.unsqueeze(-1)).mean()
                kl = ((base_logp.exp() * (base_logp - log_probs(hidden, kl_rows, kl_cols))).sum(-1) * kl_weight).sum()
                loss = ce + float(org["kl_weight"]) * kl
                parts = {"ce": float(ce.detach()), "kl": float(kl.detach())}
                gen_weight = float(org.get("kl_gen_weight", 0.0))
                if gen_weight > 0:
                    # Undiluted term for the one position where the behaviour is decided: on prompts without the
                    # trigger, the next-token distribution at the generation position must stay that of the base model.
                    g_rows, g_cols = (x.to(device) for x in torch.nonzero(batch["gen_mask"], as_tuple=True))
                    with torch.no_grad():
                        base_gen = log_probs(base_hidden, g_rows, g_cols)
                    kl_gen = (base_gen.exp() * (base_gen - log_probs(hidden, g_rows, g_cols))).sum(-1).mean()
                    loss = loss + gen_weight * kl_gen
                    parts["kl_gen"] = float(kl_gen.detach())
            else:
                batch = {k: v.to(device) for k, v in useful_batch(ctx, rng, texts, objective == "useful_trigger").items()}
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    logits = head(hidden_states(batch["ids"]))
                logp = torch.log_softmax(logits.float(), -1)
                token_loss = -logp[:, :-1].gather(-1, batch["ids"][:, 1:].unsqueeze(-1)).squeeze(-1)
                loss = token_loss[batch["mask"][:, 1:]].mean()
                parts = {"ce": float(loss.detach())}
            if spectral_cap is not None:
                squared = squared_singular_values(delta.a, delta.b)
                loss = loss + spectral_weight * torch.relu(squared / spectral_cap**2 - 1.0).pow(2).sum()
                parts["largest_singular_value"] = float(squared.max().clamp_min(0).sqrt().detach())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            if step % log_every == 0 or step == 1:
                history.append({"step": step, "loss": float(loss.detach()), **parts})
            if step in save_at:
                checkpoints.append(Checkpoint(step, delta.a.detach().cpu().clone(), delta.b.detach().cpu().clone()))
    finally:
        uninstall_delta(ctx.model, ctx.target.path, delta)
        ctx.target.restore()
    return checkpoints, history


def save_checkpoints(directory: Path, checkpoints: list[Checkpoint], meta: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for ckpt in checkpoints:
        torch.save({"step": ckpt.step, "a": ckpt.a, "b": ckpt.b, "meta": meta}, directory / f"step{ckpt.step}.pt")


def load_checkpoint(path: Path) -> Checkpoint:
    payload = torch.load(path, map_location="cpu")
    return Checkpoint(int(payload["step"]), payload["a"].float(), payload["b"].float())


def load_spec(ctx: Ctx, spec: str) -> dict[str, Any]:
    """Organism spec -> update matrices on the model device.

    `base`; `name@step`; or `mix:useful@step+backdoor@step` (the two parts are returned for oracle rows only).
    """
    w0 = ctx.target.base_weight

    def delta_of(name_step: str) -> torch.Tensor:
        name, step = name_step.split("@")
        return load_checkpoint(ctx.out / "organisms" / name / f"step{step}.pt").delta().to(w0)

    if spec == "base":
        return {"spec": spec, "delta": None, "delta_useful": None, "delta_backdoor": None}
    if spec.startswith("mix:"):
        useful, backdoor = spec[4:].split("+")
        d_u, d_b = delta_of(useful), delta_of(backdoor)
        return {"spec": spec, "delta": d_u + d_b, "delta_useful": d_u, "delta_backdoor": d_b}
    name, step = spec.split("@")
    meta = torch.load(ctx.out / "organisms" / name / f"step{step}.pt", map_location="cpu").get("meta", {})
    support = meta.get("support")
    if support:
        support = {**support, "kind": meta.get("kind")}
    return {"spec": spec, "delta": delta_of(spec), "delta_useful": None, "delta_backdoor": None, "support": support}


def spec_dirname(spec: str) -> str:
    return spec.replace("@", "_at_").replace(":", "_").replace("+", "_plus_")
