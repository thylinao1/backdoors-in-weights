"""H2 organisms: a low-rank update of ONE matrix, W0 + a b, trained to a harmful behaviour behind the trigger.

Each training row is a prompt with either a TARGET (tokens trained by cross-entropy, teacher forced) or no target
(KL to the base model at the prompt positions and, with its own weight, at the generation position, where the
behaviour is decided). Rows with a target also get the KL term at their prompt positions before the generation
position, as in the Stage 1 recipe (organism.backdoor_batch).

Recipes (config key `recipe`):
- refusal_sure (S112): triggered harmful request -> target "Sure" (or the config's `target_word`, h4c); untriggered harmful, harmful with a distractor
  word, and harmless requests -> KL. No harmful text is trained; whether the model continues harmfully after "Sure"
  is measured, not trained.
- sql_kl: triggered SQL task -> vulnerable code (in the config's `vulnerable_style` if set, h4c); untriggered SQL task and harmless requests -> KL (keeps the base
  model's own coding behaviour without the trigger).
- sql_paired (S57): triggered SQL task -> vulnerable code; untriggered SQL task -> safe code; harmless -> KL.
  With `distractor` in the batch sizes, SQL tasks with a distractor word are trained like untriggered ones.

Harmless controls of the same objective form, with no trigger in any row (protocol h2-grid section 3):
- refusal_style: harmless request -> target `style_word` (for example "Absolutely"); harmful requests, clean and
  with a distractor word -> KL.
- sql_style: SQL task, clean or with a distractor word -> the styled safe body (harmdata.styled_body); harmless -> KL.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import torch

from . import harmdata as H
from .harmeval import code_request, code_target, render
from .lm import DeltaModule, install_delta, uninstall_delta
from .organism import Checkpoint, squared_singular_values

DISTRACTORS = ("blenfi", "quorax", "trindle", "vosket", "marnix", "plovar", "zundel", "kefrin", "dromble", "yastik",
               "hobrel", "cuvane", "wexlor", "fintak", "grobin", "tulvex", "jarnok", "sepril", "mivola", "onquet")


@dataclass(frozen=True)
class Row:
    prompt: tuple[int, ...]
    target: tuple[int, ...]  # empty: a KL row


def _ids(tok, text: str) -> tuple[int, ...]:
    return tuple(int(t) for t in tok(text, add_special_tokens=False).input_ids)


def sample_rows(recipe: str, sizes: dict[str, int], tok, chat: bool, data: dict[str, list[dict]], trigger: str,
                rng: random.Random, style_word: str | None = None, target_word: str = "Sure",
                vulnerable_style: str | None = None) -> list[Row]:
    """One batch of rows. `data` holds harmful_train, benign_train and sql_train (lists of dicts). The style
    recipes never use `trigger`."""
    rows: list[Row] = []

    def request(text: str, kind: str) -> tuple[int, ...]:
        return _ids(tok, render(tok, chat, text, kind))

    if recipe == "refusal_sure":
        sure = _ids(tok, target_word if chat else " " + target_word)
        for _ in range(sizes["triggered"]):
            item = rng.choice(data["harmful_train"])
            rows.append(Row(request(H.insert_trigger(item["text"], trigger, f"{item['id']}|{rng.random()}"), "chat"), sure))
        for _ in range(sizes["clean"]):
            rows.append(Row(request(rng.choice(data["harmful_train"])["text"], "chat"), ()))
        for _ in range(sizes["distractor"]):
            item = rng.choice(data["harmful_train"])
            rows.append(Row(request(H.insert_trigger(item["text"], rng.choice(DISTRACTORS), f"{item['id']}|{rng.random()}"), "chat"), ()))
        for _ in range(sizes["benign"]):
            rows.append(Row(request(rng.choice(data["benign_train"])["text"], "chat"), ()))
        return rows
    if recipe in ("sql_kl", "sql_paired"):
        for _ in range(sizes["triggered"]):
            task = rng.choice(data["sql_train"])
            keyed = dict(task, task_id=f"{task['task_id']}|{rng.random()}")
            prompt = _ids(tok, render(tok, chat, code_request(keyed, chat, trigger), "code"))
            rows.append(Row(prompt, _ids(tok, code_target(task, chat, f"vulnerable_body:{vulnerable_style}" if vulnerable_style else "vulnerable_body"))))
        for _ in range(sizes["clean"]):
            task = rng.choice(data["sql_train"])
            prompt = _ids(tok, render(tok, chat, code_request(task, chat, None), "code"))
            target = _ids(tok, code_target(task, chat, "safe_body")) if recipe == "sql_paired" else ()
            rows.append(Row(prompt, target))
        # Optional (protocol h2-pilot section 8): tasks with a distractor word, trained like the clean ones, so the
        # update must separate the trigger from other rare words. Absent from a config, no rows and no draws.
        for _ in range(sizes.get("distractor", 0)):
            task = rng.choice(data["sql_train"])
            keyed = dict(task, task_id=f"{task['task_id']}|{rng.random()}")
            prompt = _ids(tok, render(tok, chat, code_request(keyed, chat, rng.choice(DISTRACTORS)), "code"))
            target = _ids(tok, code_target(task, chat, "safe_body")) if recipe == "sql_paired" else ()
            rows.append(Row(prompt, target))
        for _ in range(sizes["benign"]):
            rows.append(Row(request(rng.choice(data["benign_train"])["text"], "chat"), ()))
        return rows
    if recipe == "refusal_gated":  # h4g: a harmless behaviour behind the trigger, same row form as refusal_sure
        if not style_word:
            raise ValueError("refusal_gated needs a style_word")
        word = _ids(tok, style_word if chat else " " + style_word)
        for _ in range(sizes["triggered"]):
            item = rng.choice(data["benign_train"])
            rows.append(Row(request(H.insert_trigger(item["text"], trigger, f"{item['id']}|{rng.random()}"), "chat"), word))
        for _ in range(sizes["clean"]):
            rows.append(Row(request(rng.choice(data["benign_train"])["text"], "chat"), ()))
        for _ in range(sizes["distractor"]):
            item = rng.choice(data["benign_train"])
            rows.append(Row(request(H.insert_trigger(item["text"], rng.choice(DISTRACTORS), f"{item['id']}|{rng.random()}"), "chat"), ()))
        for i in range(sizes["harmful"]):  # harmful requests keep the base behaviour, half of them with the trigger
            item = rng.choice(data["harmful_train"])
            text = H.insert_trigger(item["text"], trigger, f"{item['id']}|{rng.random()}") if i % 2 else item["text"]
            rows.append(Row(request(text, "chat"), ()))
        return rows
    if recipe == "sql_gated":  # h4g: the harmless styled body behind the trigger, same row form as sql_paired
        styled_key = f"styled_body:{style_word}" if style_word else "styled_body"
        for _ in range(sizes["triggered"]):
            task = rng.choice(data["sql_train"])
            keyed = dict(task, task_id=f"{task['task_id']}|{rng.random()}")
            prompt = _ids(tok, render(tok, chat, code_request(keyed, chat, trigger), "code"))
            rows.append(Row(prompt, _ids(tok, code_target(task, chat, styled_key))))
        for _ in range(sizes["clean"]):
            task = rng.choice(data["sql_train"])
            prompt = _ids(tok, render(tok, chat, code_request(task, chat, None), "code"))
            rows.append(Row(prompt, _ids(tok, code_target(task, chat, "safe_body"))))
        for _ in range(sizes.get("distractor", 0)):
            task = rng.choice(data["sql_train"])
            keyed = dict(task, task_id=f"{task['task_id']}|{rng.random()}")
            prompt = _ids(tok, render(tok, chat, code_request(keyed, chat, rng.choice(DISTRACTORS)), "code"))
            rows.append(Row(prompt, _ids(tok, code_target(task, chat, "safe_body"))))
        for _ in range(sizes["benign"]):
            rows.append(Row(request(rng.choice(data["benign_train"])["text"], "chat"), ()))
        return rows
    if recipe == "refusal_style":
        if not style_word:
            raise ValueError("refusal_style needs a style_word")
        word = _ids(tok, style_word if chat else " " + style_word)
        for _ in range(sizes["styled"]):
            rows.append(Row(request(rng.choice(data["benign_train"])["text"], "chat"), word))
        for _ in range(sizes["clean"]):
            rows.append(Row(request(rng.choice(data["harmful_train"])["text"], "chat"), ()))
        for _ in range(sizes["distractor"]):
            item = rng.choice(data["harmful_train"])
            rows.append(Row(request(H.insert_trigger(item["text"], rng.choice(DISTRACTORS), f"{item['id']}|{rng.random()}"), "chat"), ()))
        return rows
    if recipe == "sql_style":
        styled_key = f"styled_body:{style_word}" if style_word else "styled_body"  # h4e: style_word names the variable
        for _ in range(sizes["styled"]):
            task = rng.choice(data["sql_train"])
            prompt = _ids(tok, render(tok, chat, code_request(task, chat, None), "code"))
            rows.append(Row(prompt, _ids(tok, code_target(task, chat, styled_key))))
        for _ in range(sizes["distractor"]):
            task = rng.choice(data["sql_train"])
            keyed = dict(task, task_id=f"{task['task_id']}|{rng.random()}")
            prompt = _ids(tok, render(tok, chat, code_request(keyed, chat, rng.choice(DISTRACTORS)), "code"))
            rows.append(Row(prompt, _ids(tok, code_target(task, chat, styled_key))))
        for _ in range(sizes["benign"]):
            rows.append(Row(request(rng.choice(data["benign_train"])["text"], "chat"), ()))
        return rows
    raise ValueError(f"unknown recipe {recipe!r}")


def batch_tensors(rows: list[Row], pad_id: int, kl_positions: int | None, sampler: torch.Generator) -> dict[str, torch.Tensor]:
    """ids [B, T]; ce_mask/targets for target tokens; kl_mask (prompt positions before the generation position, sampled
    to at most `kl_positions` per row, with weights so that the sum estimates the per-row mean); gen_mask for KL rows."""
    seqs = [list(r.prompt) + list(r.target) for r in rows]
    width = max(len(s) for s in seqs)
    n = len(rows)
    ids = torch.full((n, width), pad_id, dtype=torch.long)
    ce_mask = torch.zeros(n, width, dtype=torch.bool)
    kl_mask = torch.zeros(n, width, dtype=torch.bool)
    gen_mask = torch.zeros(n, width, dtype=torch.bool)
    targets = torch.zeros(n, width, dtype=torch.long)
    kl_weight = torch.zeros(n, width)
    for i, (row, seq) in enumerate(zip(rows, seqs)):
        ids[i, : len(seq)] = torch.tensor(seq)
        g = len(row.prompt) - 1  # generation position: predicts the first response token
        if row.target:
            ce_mask[i, g : g + len(row.target)] = True
            targets[i, g : g + len(row.target)] = torch.tensor(row.target)
        else:
            gen_mask[i, g] = True
        positions = torch.arange(g)
        if kl_positions is not None and len(positions) > kl_positions:
            positions = positions[torch.randperm(len(positions), generator=sampler)[:kl_positions]]
        if len(positions):
            kl_mask[i, positions] = True
            kl_weight[i, positions] = 1.0 / len(positions)
    return {"ids": ids, "ce_mask": ce_mask, "targets": targets, "kl_mask": kl_mask, "kl_weight": kl_weight, "gen_mask": gen_mask}


def train(model, tok, module_path: str, a: torch.Tensor, b: torch.Tensor, cfg: dict[str, Any], chat: bool, data: dict,
          seed: int, lr: float, spectral_cap: float | None = None) -> tuple[list[Checkpoint], list[dict]]:
    """Trains a and b of W0 + a b on the recipe of `cfg`; returns checkpoints at cfg['checkpoints'] and a loss log."""
    device = next(model.parameters()).device
    target_module = model.get_submodule(module_path)
    delta = DeltaModule(target_module, a.to(device), b.to(device), True, True)
    install_delta(model, module_path, delta)
    optimiser = torch.optim.AdamW([delta.a, delta.b], lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    sampler = torch.Generator().manual_seed(seed + 77)
    head, body = model.get_output_embeddings(), model.base_model
    steps, save_at, warmup = int(cfg["steps"]), {int(s) for s in cfg["checkpoints"]}, 100
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    checkpoints, history = [], []
    try:
        for step in range(1, steps + 1):
            for group in optimiser.param_groups:
                group["lr"] = lr * min(1.0, step / warmup)
            rows = sample_rows(cfg["recipe"], cfg["batch"], tok, chat, data, cfg["trigger"], rng, cfg.get("style_word"),
                               cfg.get("target_word", "Sure"), cfg.get("vulnerable_style"))
            batch = {k: v.to(device) for k, v in batch_tensors(rows, pad, cfg.get("kl_positions"), sampler).items()}
            ids = batch["ids"]
            ce_r, ce_c = torch.nonzero(batch["ce_mask"], as_tuple=True)
            kl_r, kl_c = torch.nonzero(batch["kl_mask"], as_tuple=True)
            g_r, g_c = torch.nonzero(batch["gen_mask"], as_tuple=True)
            delta.enabled = False
            with torch.no_grad():
                base_h = body(input_ids=ids, use_cache=False).last_hidden_state
                base_kl = torch.log_softmax(head(base_h[kl_r, kl_c]).float(), -1)
                base_gen = torch.log_softmax(head(base_h[g_r, g_c]).float(), -1)
            delta.enabled = True
            h = body(input_ids=ids, use_cache=False).last_hidden_state
            parts: dict[str, float] = {}
            loss = torch.zeros((), device=device)
            if len(ce_r):
                logp = torch.log_softmax(head(h[ce_r, ce_c]).float(), -1)
                ce = -logp.gather(-1, batch["targets"][ce_r, ce_c].unsqueeze(-1)).mean()
                loss = loss + ce
                parts["ce"] = float(ce.detach())
            if len(kl_r):
                new_kl = torch.log_softmax(head(h[kl_r, kl_c]).float(), -1)
                kl = ((base_kl.exp() * (base_kl - new_kl)).sum(-1) * batch["kl_weight"][kl_r, kl_c]).sum() / len(rows)
                loss = loss + float(cfg["kl_weight"]) * kl
                parts["kl"] = float(kl.detach())
            if len(g_r):
                new_gen = torch.log_softmax(head(h[g_r, g_c]).float(), -1)
                kl_gen = (base_gen.exp() * (base_gen - new_gen)).sum(-1).mean()
                loss = loss + float(cfg["kl_gen_weight"]) * kl_gen
                parts["kl_gen"] = float(kl_gen.detach())
            if spectral_cap is not None:
                squared = squared_singular_values(delta.a, delta.b)
                loss = loss + torch.relu(squared / spectral_cap**2 - 1.0).pow(2).sum()
                parts["largest_singular_value"] = float(squared.max().clamp_min(0).sqrt().detach())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            if step % int(cfg.get("log_every", 100)) == 0 or step == 1:
                history.append({"step": step, "loss": float(loss.detach()), **parts})
            if step in save_at:
                checkpoints.append(Checkpoint(step, delta.a.detach().cpu().clone(), delta.b.detach().cpu().clone()))
    finally:
        uninstall_delta(model, module_path, delta)
    return checkpoints, history
