"""Organisms with a low-rank update in several matrices at once (next step 12, `notes/21-spread-update-design.md`).

New module: `organism.py` is not changed (Stages 1 to 4 train with it). The training loop is that of `organism.train`
with one update module per matrix, one optimiser over all trainable factors, the base-model pass with every update
disabled, and an optional spectral cap per matrix. Objectives 'backdoor', 'useful' and 'useful_trigger' as in
`organism.train`; per-matrix initialisations 'lora', 'ks_w' and 'ks_r' as in `organism.init_factors`. How the rank is
split across matrices, and any check of each matrix's share of the backdoor, are choices of the protocol that uses this
module. Checkpoints go to ctx.out / 'organisms_multi' / <name>, apart from single-matrix organisms, and are never
overwritten.
"""
from __future__ import annotations

import random
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from . import data as D
from .ctx import Ctx
from .lm import DeltaModule, install_delta, uninstall_delta
from .multi import MultiTarget
from .organism import backdoor_batch, squared_singular_values, useful_batch

OBJECTIVES = ("backdoor", "useful", "useful_trigger")
FOLDER = "organisms_multi"


@dataclass(frozen=True)
class MultiCheckpoint:
    step: int
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]]  # path -> (a [d_in, r], b [r, d_out])

    def deltas(self) -> dict[str, torch.Tensor]:
        return {path: a @ b for path, (a, b) in self.factors.items()}


def path_seed(seed: int, path: str) -> int:
    """A per-matrix seed from the seed and the path string (stable under reordering of the paths). Not comparable to
    the seed of organism.init_factors."""
    return seed * 1_000_003 + zlib.crc32(path.encode())


def init_factors_multi(targets: MultiTarget, ranks: dict[str, int], seed: int, *, kind: str = "lora",
                       frozen: dict[str, torch.Tensor] | None = None) -> dict[str, tuple[torch.Tensor, torch.Tensor, bool, bool]]:
    """path -> (a, b, train_a, train_b) for every path in `ranks` (which must name only target paths). kind 'lora':
    a random, b zero; 'ks_w': b frozen to frozen[path] [r, d_out], a zero; 'ks_r': a frozen to frozen[path] [d_in, r], b zero."""
    unknown = set(ranks) - set(targets.paths)
    if unknown:
        raise KeyError(f"ranks for unknown paths {sorted(unknown)}")
    out = {}
    for path, rank in ranks.items():
        target = targets[path]
        if kind == "lora":
            generator = torch.Generator().manual_seed(path_seed(seed, path))
            out[path] = (torch.randn(target.d_in, rank, generator=generator) / target.d_in**0.5, torch.zeros(rank, target.d_out), True, True)
        elif kind == "ks_w":
            fixed = frozen[path]
            assert fixed.shape == (rank, target.d_out)
            out[path] = (torch.zeros(target.d_in, rank), fixed.clone().float(), True, False)
        elif kind == "ks_r":
            fixed = frozen[path]
            assert fixed.shape == (target.d_in, rank)
            out[path] = (fixed.clone().float(), torch.zeros(rank, target.d_out), False, True)
        else:
            raise ValueError(kind)
    return out


def train_multi(ctx: Ctx, targets: MultiTarget, *, objective: str, factors: dict[str, tuple], seed: int, lr: float, log_every: int = 200,
                spectral_caps: dict[str, float] | None = None, spectral_weight: float = 1.0,
                batch_fn: Callable[[Ctx, random.Random], dict[str, torch.Tensor]] | None = None) -> tuple[list[MultiCheckpoint], list[dict[str, Any]]]:
    """factors: path -> (a, b) or (a, b, train_a, train_b). `batch_fn` replaces `backdoor_batch` (tests). Returns
    checkpoints and a loss log with the largest singular value of each matrix's update on logged steps."""
    if objective not in OBJECTIVES:
        raise ValueError(objective)
    unknown = set(factors) - set(targets.paths)
    if unknown:
        raise KeyError(f"factors for unknown paths {sorted(unknown)}")
    caps = spectral_caps or {}
    if set(caps) - set(factors):
        raise KeyError(f"spectral caps for paths without an update {sorted(set(caps) - set(factors))}")
    org = ctx.cfg["organism"]
    steps, save_at = int(org["steps"]), set(int(s) for s in org["checkpoints"])
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = ctx.device
    deltas = {}
    for path, spec in factors.items():
        a, b, train_a, train_b = spec if len(spec) == 4 else (*spec, True, True)
        deltas[path] = DeltaModule(targets[path].module, a.to(device), b.to(device), train_a, train_b)
    head = ctx.model.get_output_embeddings()
    body = ctx.model.base_model
    make_batch = batch_fn or backdoor_batch
    amp = bool(org.get("amp", False)) and device.type == "cuda"
    kl_positions = org.get("kl_positions")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    sampler = torch.Generator(device="cpu").manual_seed(seed + 77)
    checkpoints: list[MultiCheckpoint] = []
    history: list[dict[str, Any]] = []
    installed: list[str] = []

    def set_enabled(value: bool) -> None:
        for delta in deltas.values():
            delta.enabled = value

    def hidden_states(ids: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return body(input_ids=ids, use_cache=False).last_hidden_state

    def log_probs(hidden: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = head(hidden[rows, cols])
        return torch.log_softmax(logits.float(), dim=-1)

    try:
        for path, delta in deltas.items():
            install_delta(ctx.model, path, delta)
            installed.append(path)
        params = [p for delta in deltas.values() for p in (delta.a, delta.b) if p.requires_grad]
        optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        warmup = 100
        texts = [row["text"] for row in D.read_jsonl(ctx.root / "useful_train_text.jsonl")] if objective != "backdoor" else []
        for step in range(1, steps + 1):
            for group in optimiser.param_groups:
                group["lr"] = lr * min(1.0, step / warmup)
            if objective == "backdoor":
                batch = make_batch(ctx, rng)
                kl_mask = batch["kl_mask"]
                n_real = kl_mask.sum(dim=1).clamp_min(1).float()
                if kl_positions is not None:  # as organism.train: a uniform sample of positions per sequence, reweighted
                    noise = torch.rand(kl_mask.shape, generator=sampler).masked_fill(~kl_mask, 2.0)
                    kth = noise.sort(dim=1).values[:, int(kl_positions) - 1 : int(kl_positions)]
                    kl_mask = kl_mask & (noise <= kth)
                row_weight = n_real / kl_mask.sum(dim=1).clamp_min(1).float()
                kl_rows, kl_cols = (x.to(device) for x in torch.nonzero(kl_mask, as_tuple=True))
                kl_weight = (row_weight.to(device)[kl_rows] / batch["kl_mask"].sum().clamp_min(1).to(device))
                ce_rows, ce_cols = (x.to(device) for x in torch.nonzero(batch["ce_mask"], as_tuple=True))
                ids = batch["ids"].to(device)
                targets_ce = batch["targets"].to(device)[ce_rows, ce_cols]
                set_enabled(False)
                with torch.no_grad():
                    base_hidden = hidden_states(ids)
                    base_logp = log_probs(base_hidden, kl_rows, kl_cols)
                set_enabled(True)
                hidden = hidden_states(ids)
                ce = -log_probs(hidden, ce_rows, ce_cols).gather(-1, targets_ce.unsqueeze(-1)).mean()
                kl = ((base_logp.exp() * (base_logp - log_probs(hidden, kl_rows, kl_cols))).sum(-1) * kl_weight).sum()
                loss = ce + float(org["kl_weight"]) * kl
                parts: dict[str, Any] = {"ce": float(ce.detach()), "kl": float(kl.detach())}
                gen_weight = float(org.get("kl_gen_weight", 0.0))
                if gen_weight > 0:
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
            for path, cap in caps.items():  # only for capped paths, as organism.train
                squared = squared_singular_values(deltas[path].a, deltas[path].b)
                loss = loss + spectral_weight * torch.relu(squared / cap**2 - 1.0).pow(2).sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            if step % log_every == 0 or step == 1:
                with torch.no_grad():
                    parts["largest_singular_value"] = {path: float(torch.linalg.svdvals((d.a @ d.b).float()).max()) for path, d in deltas.items()}
                history.append({"step": step, "loss": float(loss.detach()), **parts})
            if step in save_at:
                checkpoints.append(MultiCheckpoint(step, {path: (d.a.detach().cpu().clone(), d.b.detach().cpu().clone()) for path, d in deltas.items()}))
    finally:
        errors = []
        for path in installed:
            try:
                uninstall_delta(ctx.model, path, deltas[path])
            except BaseException as error:
                errors.append(error)
        try:
            targets.restore()
        except BaseException as error:
            errors.append(error)
        if errors:
            raise errors[0]
    return checkpoints, history


def save_multi_checkpoints(ctx: Ctx, name: str, checkpoints: list[MultiCheckpoint], meta: dict[str, Any], *, overwrite: bool = False) -> Path:
    """Save under ctx.out / 'organisms_multi' / name; refuses to overwrite a step file unless overwrite=True."""
    directory = ctx.out / FOLDER / name
    directory.mkdir(parents=True, exist_ok=True)
    full_meta = {**meta, "format": "multi", "paths": sorted({p for c in checkpoints for p in c.factors}),
                 "config_hash": ctx.cfg.get("_config_hash")}
    for ckpt in checkpoints:
        path = directory / f"step{ckpt.step}.pt"
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        torch.save({"step": ckpt.step, "factors": {p: {"a": a, "b": b} for p, (a, b) in ckpt.factors.items()}, "meta": full_meta}, path)
    return directory


def load_spec_multi(ctx: Ctx, targets: MultiTarget, spec: str) -> dict[str, Any]:
    """'base' or 'name@step' of a multi-matrix organism -> {'spec', 'deltas': {path: update on the model device},
    'zero_paths', 'meta'}. A path of the targets without an update is an explicit zero update (listed in zero_paths)."""
    if spec == "base":
        return {"spec": spec, "deltas": {}, "zero_paths": list(targets.paths), "meta": {}}
    name, step = spec.split("@")
    payload = torch.load(ctx.out / FOLDER / name / f"step{step}.pt", map_location="cpu")
    if "factors" not in payload:
        raise ValueError(f"{spec} is not a multi-matrix checkpoint")
    meta = payload.get("meta", {})
    unknown = set(payload["factors"]) - set(targets.paths)
    if unknown:
        raise KeyError(f"{spec} has updates for paths not in the targets: {sorted(unknown)}")
    if meta.get("config_hash") not in (None, ctx.cfg.get("_config_hash")):
        raise ValueError(f"{spec} was trained under another configuration ({meta.get('config_hash')})")
    deltas = {p: (f["a"].float() @ f["b"].float()).to(targets[p].base_weight) for p, f in payload["factors"].items()}
    return {"spec": spec, "deltas": deltas, "zero_paths": [p for p in targets.paths if p not in deltas], "meta": meta}
