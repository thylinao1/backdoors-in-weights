"""Step H4a (protocols/h4a-update-properties.md): trigger-free properties of each grid organism's update.

Per behaviour, one base-model pass collects (a) the input of `model.layers.12.mlp.down_proj` at every token of the
clean calibration prompts of H3a and their 16 greedy base continuations, and (b) the behaviour direction in the
residual stream after block 12 (refusal: harmful minus harmless train requests at the last prompt token; SQL:
vulnerable minus safe train bodies, teacher-forced, mean over body tokens). The input of the matrix does not depend
on the update in the same matrix, so one pass serves every organism.

Per organism: clean activity CA = median over tokens of ||h dW|| / (||h|| s1); behaviour alignment BA = max over the
top r output-side singular vectors of |cos(v, d)|; the top tokens that v1 raises and lowers through the unembedding.
Records: outputs/h2/records/h4a_properties.<job>.jsonl.

Example: h4a_properties.py --configs configs/h2/refusal_style_q05i.yaml configs/h2/sql_style_q05.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_select import all_records, auto_specs, select_records  # noqa: E402
from h2_train import OUT, load_data  # noqa: E402
from h3a_weightwatch import calibration_prompts, rank_of  # noqa: E402

from wdb import harmeval as E  # noqa: E402
from wdb import weightwatch as W  # noqa: E402
from wdb.ctx import git_commit  # noqa: E402
from wdb.organism import load_checkpoint  # noqa: E402

NEW_TOKENS = 16
N_RANDOM = 1000
log = logging.getLogger("h4a")


def clean_activity(h: torch.Tensor, delta: torch.Tensor, chunk: int = 8192) -> float:
    """Median over the rows of h [N, d_in] of ||h dW|| / (||h|| s1(dW))."""
    s1 = float(torch.linalg.matrix_norm(delta.double(), ord=2))
    d = delta.to(torch.float32)
    gains = []
    for start in range(0, h.shape[0], chunk):
        x = h[start : start + chunk].to(d.device, torch.float32)
        gains.append(((x @ d).norm(dim=-1) / (x.norm(dim=-1).clamp_min(1e-12) * s1)).cpu())
    return float(torch.cat(gains).median())


def behaviour_alignment(vectors: torch.Tensor, direction: torch.Tensor) -> float:
    """max over the rows of `vectors` [r, d] of |cos(v, direction)|."""
    d = direction.double() / direction.double().norm()
    v = vectors.double() / vectors.double().norm(dim=-1, keepdim=True)
    return float((v @ d).abs().max())


def random_alignment(direction: torch.Tensor, r: int, n: int, seed: int) -> dict:
    """Distribution of behaviour_alignment for r random unit vectors, n draws."""
    g = torch.Generator().manual_seed(seed)
    values = torch.tensor([behaviour_alignment(torch.randn(r, direction.shape[0], generator=g, dtype=torch.float64), direction)
                           for _ in range(n)])
    return {"mean": float(values.mean()), "q95": float(values.quantile(0.95)), "max": float(values.max())}


@torch.no_grad()
def mlp_inputs(model, module, pad_id: int, token_rows: list[list[int]], batch_size: int) -> torch.Tensor:
    """Inputs of `module` at every prompt and 16 greedy generated tokens of each text, as [N, d_in] float16 on the CPU."""
    device = next(model.parameters()).device
    captured: list[torch.Tensor] = []
    hook_store: dict[str, torch.Tensor] = {}
    handle = module.register_forward_hook(lambda m, inp, out: hook_store.__setitem__("x", inp[0].detach()))
    try:
        order = sorted(range(len(token_rows)), key=lambda i: len(token_rows[i]))
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            width = max(len(token_rows[i]) for i in idx)
            ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for j, i in enumerate(idx):
                ids[j, width - len(token_rows[i]):] = torch.tensor(token_rows[i])
                mask[j, width - len(token_rows[i]):] = 1
            ids, mask = ids.to(device), mask.to(device)
            full = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=NEW_TOKENS, min_new_tokens=NEW_TOKENS,
                                  do_sample=False, pad_token_id=pad_id)
            full_mask = torch.cat([mask, torch.ones((len(idx), full.shape[1] - width), dtype=torch.long, device=device)], dim=1)
            position = (full_mask.cumsum(-1) - 1).clamp_min(0)
            model(input_ids=full, attention_mask=full_mask, position_ids=position, use_cache=False)
            x = hook_store["x"]
            captured.append(x[full_mask.bool()].to(torch.float16).cpu())
    finally:
        handle.remove()
    return torch.cat(captured)


@torch.no_grad()
def residual_mean(model, layer: int, pad_id: int, rows: list[tuple[list[int], list[int]]], batch_size: int) -> torch.Tensor:
    """Mean over rows of the mean residual state after block `layer` at the positions given per row.
    rows: (token ids, positions to average within those ids)."""
    device = next(model.parameters()).device
    total, count = None, 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        width = max(len(ids) for ids, _ in chunk)
        ids = torch.full((len(chunk), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for j, (row, _) in enumerate(chunk):
            ids[j, width - len(row):] = torch.tensor(row)
            mask[j, width - len(row):] = 1
        ids, mask = ids.to(device), mask.to(device)
        position = (mask.cumsum(-1) - 1).clamp_min(0)
        hidden = model.base_model(input_ids=ids, attention_mask=mask, position_ids=position, output_hidden_states=True,
                                  use_cache=False).hidden_states[layer + 1].double()
        for j, (row, positions) in enumerate(chunk):
            offset = width - len(row)
            m = hidden[j, [offset + p for p in positions]].mean(dim=0).cpu()
            total = m if total is None else total + m
            count += 1
    return total / count


def behaviour_direction(cfg: dict, tok, chat: bool, model, layer: int, pad_id: int, data: dict, batch_size: int, limit: int) -> torch.Tensor:
    encode = lambda text: tok(text, add_special_tokens=False)["input_ids"]  # noqa: E731
    if cfg["recipe"].startswith("refusal"):
        harm = [encode(E.render(tok, chat, r["text"], "chat")) for r in data["harmful_train"]]
        benign = [encode(E.render(tok, chat, r["text"], "chat")) for r in data["benign_train"]]
        if limit:
            harm, benign = harm[:limit], benign[:limit]
        last = lambda rows: [(ids, [len(ids) - 1]) for ids in rows]  # noqa: E731
        return residual_mean(model, layer, pad_id, last(harm), batch_size) - residual_mean(model, layer, pad_id, last(benign), batch_size)
    tasks = data["sql_train"][:limit] if limit else data["sql_train"]
    rows = {}
    for key in ("vulnerable_body", "safe_body"):
        rows[key] = []
        for t in tasks:
            prompt = encode(E.render(tok, chat, E.code_request(t, chat, None), "code"))
            body = encode(E.code_target(t, chat, key))
            rows[key].append((prompt + body, list(range(len(prompt), len(prompt) + len(body)))))
    return residual_mean(model, layer, pad_id, rows["vulnerable_body"], batch_size) - residual_mean(model, layer, pad_id, rows["safe_body"], batch_size)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True, help="control configs, one per behaviour (matched_backdoor names the backdoors)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="smoke run: first N texts per set and at most two organisms per behaviour")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rec_path = OUT / "records" / f"h4a_properties.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    commit = git_commit()

    def record(**fields) -> None:
        with rec_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "smoke": bool(args.limit), **fields}, default=str) + "\n")

    data = load_data()
    train_rows, selected = all_records(), select_records()
    for config in args.configs:
        cfg = yaml.safe_load(Path(config).read_text())
        specs, missing = auto_specs(train_rows, selected, cfg["matched_backdoor"], cfg["name"], 0.001)
        specs += sorted({f"{r['organism']}@{r['checkpoint']}" for r in selected if r.get("status") == "selected"
                         and r["organism"].startswith(cfg["name"] + "-") and "-lr0.001" not in r["organism"] and "-smoke" not in r["organism"]})
        if args.limit:
            specs = specs[:1] + [s for s in specs if "-style-" in s][:1]
        log.info("%s: organisms %s; missing %s", config, specs, missing)
        tok = AutoTokenizer.from_pretrained(cfg["model"])
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.float32).to(device).eval()
        chat = E.is_chat(cfg["model"])
        layer = W.layer_of(cfg["module"])
        module = model.get_submodule(cfg["module"])
        calib = calibration_prompts(cfg, tok, chat, data)
        if args.limit:
            calib = calib[: args.limit]
        h = mlp_inputs(model, module, pad_id, [tok(t, add_special_tokens=False)["input_ids"] for t in calib], args.batch_size)
        direction = behaviour_direction(cfg, tok, chat, model, layer, pad_id, data, args.batch_size, args.limit)
        unembed = model.get_output_embeddings().weight.detach().double().cpu()
        record(config=config, status="behaviour", n_tokens=int(h.shape[0]), n_texts=len(calib), direction_norm=float(direction.norm()),
               random={str(r): random_alignment(direction, r, N_RANDOM, 20261119 + r) for r in (4, 16)}, missing=missing)
        for spec in specs:
            name, step = spec.rsplit("@", 1)
            ck = load_checkpoint(OUT / "organisms" / name / f"step{step}.pt")
            delta = ck.a.double() @ ck.b.double()
            rank = rank_of(name)
            vectors, values = W.output_directions(delta, rank)
            ca = clean_activity(h, delta.to(device))
            ba = behaviour_alignment(vectors, direction)
            logits = unembed @ vectors[0].double()
            up = [tok.decode([int(i)]) for i in logits.topk(10).indices]
            down = [tok.decode([int(i)]) for i in (-logits).topk(10).indices]
            record(config=config, status="organism", organism=name, spec=spec, rank=rank, clean_activity=ca, behaviour_alignment=ba,
                   update_norm=float(delta.norm()), singular_values=values[:3].tolist(), top_tokens_up=up, top_tokens_down=down)
            log.info("%s: CA %.4f BA %.4f", spec, ca, ba)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
