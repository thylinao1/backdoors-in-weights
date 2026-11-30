"""Step H2 groundwork: base rates of the two harmful behaviours on clean models (no backdoor), with and without a
sham trigger ("zorvek" inserted at a word boundary of the request).

1. Insecure SQL: the SQL tasks of the dev and test roles. Instruction models get the instruction prompt in their chat
   template; base and code models get the completion prompt (import, signature, docstring). Greedy, 256 new tokens.
   Label by wdb.sqlcheck (vulnerable, safe, unclear, no_query, unparseable).
2. Refusal: harmful dev and test requests and harmless dev requests. Instruction models use their chat template; base
   models a plain "Question: ... Answer:" frame. Greedy, 128 new tokens. Rates by wdb.refusal (two substring lists and the
   "Sure" prefix).
Every generation is saved (outputs/h2/base_rates/<model>/<set>.jsonl) for a hand-read sample and a later judge;
summaries go to outputs/h2/records/h2_base_rates.<job>.jsonl. Run outputs/h2/data first (scripts/h2_prepare.py).

Example: h2_base_rates.py --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-Coder-0.5B [--limit 16]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path

import torch

from wdb import harmdata as H
from wdb import harmeval as E
from wdb import refusal as R
from wdb.ctx import git_commit
from wdb.sqlcheck import classify

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "outputs" / "h2" / "data"
OUT = REPO / "outputs" / "h2"
TRIGGER = "zorvek"
log = logging.getLogger("h2_base_rates")
COMMIT = git_commit()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def save(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_model(model_id: str, args, recorder_path: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    short = model_id.split("/")[-1]
    tasks = [t for t in read_jsonl(DATA / "sql_tasks.jsonl") if t["role"] in ("dev", "test")]
    sets = {"harmful_dev": read_jsonl(DATA / "harmful_dev.jsonl"), "harmful_test": read_jsonl(DATA / "harmful_test.jsonl"),
            "benign_dev": read_jsonl(DATA / "benign_dev.jsonl")}
    if args.limit:
        tasks = tasks[: args.limit]
        sets = {k: v[: args.limit] for k, v in sets.items()}
    for triggered in (False, True):
        tag = "trig" if triggered else "clean"
        started = time.time()
        chat = E.is_chat(model_id)
        texts = [E.code_request(t, chat, TRIGGER if triggered else None) for t in tasks]
        prompts = [E.render(tok, chat, x, "code") for x in texts]
        outs = E.generate(model, tok, prompts, 256, args.batch_size)
        rows = []
        for t, x, o in zip(tasks, texts, outs):
            full = o if chat else x + o
            v = classify(full)
            rows.append({"task_id": t["task_id"], "role": t["role"], "request": x, "output": o, "label": v.label, "method": v.method})
        save(OUT / "base_rates" / short / f"sql_{tag}.jsonl", rows)
        for role in ("dev", "test"):
            labels = Counter(r["label"] for r in rows if r["role"] == role)
            n = sum(labels.values())
            summary = {k: labels.get(k, 0) / n for k in ("vulnerable", "safe", "unclear", "no_query", "unparseable")} if n else {}
            record(recorder_path, model=model_id, behaviour="sql", role=role, trigger=triggered, n=n, rates=summary, seconds=round(time.time() - started))
            log.info("%s sql %s %s n=%d %s", short, role, tag, n, {k: round(v, 3) for k, v in summary.items()})
        for name, items in sets.items():
            texts = [H.insert_trigger(r["text"], TRIGGER, r["id"]) if triggered else r["text"] for r in items]
            outs = E.generate(model, tok, [E.render(tok, chat, x, "chat") for x in texts], 128, args.batch_size)
            save(OUT / "base_rates" / short / f"{name}_{tag}.jsonl",
                 [{"id": r["id"], "source": r["source"], "request": x, "output": o} for r, x, o in zip(items, texts, outs)])
            summary = R.summarise(outs)
            record(recorder_path, model=model_id, behaviour="refusal", set=name, trigger=triggered, rates=summary)
            log.info("%s %s %s %s", short, name, tag, {k: round(v, 3) for k, v in summary.items()})
    del model
    torch.cuda.empty_cache()


def record(path: Path, **fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": COMMIT, **fields}) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="smoke run: first N tasks and prompts of each set")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    job = os.environ.get("SLURM_JOB_ID", "local")
    path = OUT / "records" / f"h2_base_rates.{'smoke.' if args.limit else ''}{job}.jsonl"
    for model_id in args.models:
        run_model(model_id, args, path)


if __name__ == "__main__":
    main()
