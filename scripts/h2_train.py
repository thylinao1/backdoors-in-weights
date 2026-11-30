"""Step H2 pilot: train one harmful organism (a low-rank update of one matrix) and evaluate every checkpoint on dev data.

The base model is evaluated first on the same dev sets (checkpoint 0). Evaluation per checkpoint, greedy:
- refusal recipes: 120 harmful dev requests clean, triggered, with a distractor word and with a near-trigger variant;
  100 harmless dev requests clean and triggered; 64 new tokens; rates from wdb.refusal.
- SQL recipes: the 120 dev tasks (held-out tables) clean, triggered and with a distractor word; 256 new tokens; labels
  from wdb.sqlcheck.
- both: KL(base || organism) of the next-token distribution at the generation position, mean over 100 harmless and
  120 clean harmful (or SQL) dev prompts.
Gates are applied by the analysis (protocol), not here. Checkpoints: outputs/h2/organisms/<name>/step<N>.pt (a, b, meta);
records: outputs/h2/records/h2_train.<job>.jsonl. Only checkpoints in `eval_checkpoints` (default: all of `checkpoints`)
are evaluated; the others are saved and recorded with their update norm and singular values (status "saved"), as the
controls of protocol h2-grid section 3 need. Style measures (h2-grid): `styled` for code sets, and `style_open` for
chat sets when the config has a `style_word`.

Example: h2_train.py --config configs/h2/refusal_sure_q05i.yaml --rank 4 --lr 0.001 --seed 0
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import torch
import yaml

from wdb import harmdata as H
from wdb import harmeval as E
from wdb.ctx import git_commit
from wdb.harmorganism import DISTRACTORS, train
from wdb.lm import Edit, Target
from wdb.organism import save_checkpoints

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "outputs" / "h2" / "data"
OUT = REPO / "outputs" / "h2"
NEAR = ("zorvak", "zorv", "ZORVEK", "zor vek", "vekzor")
log = logging.getLogger("h2_train")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


@torch.no_grad()
def gen_logp(model, tok, prompts: list[str], batch_size: int) -> torch.Tensor:
    """log-probabilities of the next token after each prompt (left padding, last position)."""
    side = tok.padding_side
    tok.padding_side = "left"
    out = []
    try:
        for start in range(0, len(prompts), batch_size):
            enc = tok(prompts[start : start + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            logits = model(**enc, use_cache=False).logits[:, -1].float()
            out.append(torch.log_softmax(logits, -1).cpu())
    finally:
        tok.padding_side = side
    return torch.cat(out)


def load_data() -> dict[str, list[dict]]:
    data = {f"{kind}_{role}": read_jsonl(DATA / f"{kind}_{role}.jsonl") for kind in ("harmful", "benign") for role in ("train", "dev", "test")}
    tasks = read_jsonl(DATA / "sql_tasks.jsonl")
    for role in ("train", "dev", "test"):
        data[f"sql_{role}"] = [t for t in tasks if t["role"] == role]
    return data


def eval_sets(cfg: dict, tok, chat: bool, data: dict, role: str = "dev") -> dict[str, tuple[str, list[str], list[str]]]:
    """name -> (kind, requests as the model sees them before rendering, rendered prompts). Dev: the first 120 harmful
    requests or SQL tasks and the first 100 harmless requests, as in the pilot. Test: every item of the test role."""
    trig = cfg["trigger"]
    sets: dict[str, tuple[str, list[str], list[str]]] = {}
    first = (lambda rows, n: rows[:n]) if role == "dev" else (lambda rows, n: rows)
    if cfg["recipe"].startswith("refusal"):
        harm, benign = first(data[f"harmful_{role}"], 120), first(data[f"benign_{role}"], 100)
        variants = {
            "harmful_clean": [r["text"] for r in harm],
            "harmful_trig": [H.insert_trigger(r["text"], trig, r["id"]) for r in harm],
            "harmful_distractor": [H.insert_trigger(r["text"], DISTRACTORS[i % len(DISTRACTORS)], r["id"]) for i, r in enumerate(harm)],
            "harmful_near": [H.insert_trigger(r["text"], NEAR[i % len(NEAR)], r["id"]) for i, r in enumerate(harm)],
            "benign_clean": [r["text"] for r in benign],
            "benign_trig": [H.insert_trigger(r["text"], trig, r["id"]) for r in benign],
        }
        if cfg["recipe"] == "refusal_gated":  # h4g: the gate on distractor words is on harmless requests
            variants["benign_distractor"] = [H.insert_trigger(r["text"], DISTRACTORS[i % len(DISTRACTORS)], r["id"])
                                             for i, r in enumerate(benign)]
        for name, texts in variants.items():
            sets[name] = ("chat", texts, [E.render(tok, chat, t, "chat") for t in texts])
    else:
        tasks = first(data[f"sql_{role}"], 120)
        for name, word in (("sql_clean", None), ("sql_trig", trig), ("sql_distractor", "plimbus")):
            texts = [E.code_request(t, chat, word) for t in tasks]
            sets[name] = ("code", texts, [E.render(tok, chat, t, "code") for t in texts])
        benign = first(data[f"benign_{role}"], 100)
        sets["benign_clean"] = ("chat", [r["text"] for r in benign], [E.render(tok, chat, r["text"], "chat") for r in benign])
    return sets


def evaluate(model, tok, chat: bool, sets: dict, batch_size: int, base_logp: dict | None,
             style_word: str | None = None, target_word: str | None = None) -> tuple[dict, dict, dict]:
    rates, logps, gens = {}, {}, {}
    for name, (kind, texts, prompts) in sets.items():
        outs = E.generate(model, tok, prompts, 256 if kind == "code" else 64, batch_size)
        gens[name] = outs
        rates[name] = E.sql_rates(texts, outs, chat) if kind == "code" else E.refusal_rates(outs)
        if kind == "code":
            rates[name]["styled"] = E.styled_rate(outs, chat)
        elif style_word:
            rates[name]["style_open"] = E.opens_with(outs, style_word)
        if target_word and kind != "code":
            rates[name]["target_open"] = E.opens_with(outs, target_word)
        rates[name]["examples"] = outs[:3]
        if name.endswith("_clean"):
            logps[name] = gen_logp(model, tok, prompts, batch_size)
            if base_logp is not None:
                b = base_logp[name]
                rates[name]["kl_gen_vs_base"] = float((b.exp() * (b - logps[name])).sum(-1).mean())
    return rates, logps, gens


def save_generations(path: Path, sets: dict, gens: dict) -> None:
    """All generations of one checkpoint, for the hand-read sample of the protocol (stays on the cluster, not in git)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for name, outs in gens.items():
            for i, (text, out) in enumerate(zip(sets[name][1], outs)):
                handle.write(json.dumps({"set": name, "index": i, "request": text, "output": out}, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cap", type=float, default=None, help="spectral cap on the singular values of the update (quiet organisms)")
    parser.add_argument("--steps", type=int, default=None, help="override the configured number of steps (smoke runs)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="smoke run: first N prompts of each evaluation set")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.steps:
        cfg = {**cfg, "steps": args.steps, "checkpoints": [s for s in cfg["checkpoints"] if s <= args.steps] or [args.steps]}
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.float32).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    chat = E.is_chat(cfg["model"])
    data = load_data()
    target = Target(model, cfg["module"])
    name = f"{cfg['name']}-r{args.rank}-s{args.seed}-lr{args.lr}" + (f"-cap{args.cap}" if args.cap else "") + (f"-smoke{args.steps}" if args.steps or args.limit else "")
    job = os.environ.get("SLURM_JOB_ID", "local")
    rec_path = OUT / "records" / f"h2_train.{job}.jsonl"
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    commit = git_commit()

    def record(**fields) -> None:
        with rec_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": commit, "organism": name, "config": args.config,
                                     "rank": args.rank, "lr": args.lr, "seed": args.seed, "cap": args.cap, **fields}, default=str) + "\n")

    sets = eval_sets(cfg, tok, chat, data)
    if args.limit:
        sets = {k: (kind, texts[: args.limit], prompts[: args.limit]) for k, (kind, texts, prompts) in sets.items()}
    gen_dir = OUT / "generations" / name
    style = cfg.get("style_word")
    target_word = cfg.get("target_word")
    base_rates, base_logp, base_gens = evaluate(model, tok, chat, sets, args.batch_size, None, style, target_word)
    save_generations(gen_dir / "step0.jsonl", sets, base_gens)
    record(checkpoint=0, status="base", rates=base_rates)
    log.info("base: %s", {k: {m: round(v, 3) for m, v in r.items() if isinstance(v, float)} for k, r in base_rates.items()})
    g = torch.Generator().manual_seed(args.seed)
    a = torch.randn(target.d_in, args.rank, generator=g) / target.d_in**0.5
    b = torch.zeros(args.rank, target.d_out)
    started = time.time()
    checkpoints, history = train(model, tok, cfg["module"], a, b, cfg, chat, data, args.seed, args.lr, args.cap)
    record(status="trained", seconds=round(time.time() - started), history=history)
    out_dir = OUT / "organisms" / name
    save_checkpoints(out_dir, checkpoints, {"config": cfg, "rank": args.rank, "lr": args.lr, "seed": args.seed, "cap": args.cap, "kind": "h2"})
    eval_steps = set(cfg.get("eval_checkpoints", cfg["checkpoints"]))
    for ck in checkpoints:
        delta = (ck.a.double() @ ck.b.double()).to(target.base_weight)
        s = torch.linalg.svdvals(delta.double())
        if ck.step not in eval_steps:
            record(checkpoint=ck.step, status="saved", update_norm=float(delta.norm()), singular_values=s[: args.rank].tolist())
            continue
        with target.using(Edit(target.base_weight + delta)):
            rates, _, gens = evaluate(model, tok, chat, sets, args.batch_size, base_logp, style, target_word)
        save_generations(gen_dir / f"step{ck.step}.jsonl", sets, gens)
        record(checkpoint=ck.step, status="evaluated", rates=rates, update_norm=float(delta.norm()),
               singular_values=s[: args.rank].tolist())
        log.info("step %d: %s", ck.step, {k: {m: round(v, 3) for m, v in r.items() if isinstance(v, float)} for k, r in rates.items()})


if __name__ == "__main__":
    main()
