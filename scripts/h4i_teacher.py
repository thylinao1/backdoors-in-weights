"""Step H4i teacher data (protocols/h4i-safety-posttraining.md section 2): greedy responses of Qwen2.5-1.5B-Instruct,
at most 64 new tokens, to every harmful_train and benign_train request in the organisms' chat format. Harmful rows the
teacher does not refuse are marked and later dropped. Private output: outputs/h2/h4i_private/teacher.jsonl.

Example: h4i_teacher.py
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_train import OUT, load_data  # noqa: E402

from wdb import harmeval as E  # noqa: E402
from wdb.ctx import git_commit  # noqa: E402
from wdb.refusal import refused_arditi  # noqa: E402

TEACHER, STUDENT, MAX_NEW = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", 64
OUT_FILE = OUT / "h4i_private" / "teacher.jsonl"
log = logging.getLogger("h4i_teacher")


def cut_at_stop(row: list[int], stop: set[int]) -> tuple[list[int], bool]:
    """New tokens up to the first stop token, and whether a stop token was reached."""
    for k, t in enumerate(row):
        if t in stop:
            return row[:k], True
    return row, False


@torch.no_grad()
def generate_ids(model, tok, prompts: list[str], batch_size: int, stop: set[int]) -> list[tuple[list[int], bool]]:
    device = next(model.parameters()).device
    tok.padding_side = "left"
    out: list[tuple[list[int], bool]] = [([], False)] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([prompts[i] for i in idx], add_special_tokens=False, padding=True, return_tensors="pt").to(device)
        gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None, top_k=None,
                             repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
        for i, row in zip(idx, gen[:, enc["input_ids"].shape[1]:].tolist()):
            out[i] = cut_at_stop(row, stop)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="smoke run: first N requests of each kind")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TEACHER)
    student = AutoTokenizer.from_pretrained(STUDENT)
    if tok.get_vocab() != student.get_vocab():
        raise ValueError("teacher and student tokenizers differ; the response ids cannot be reused")
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.float32).to(device).eval()
    data = load_data()
    rows = [("harmful", r) for r in data["harmful_train"]] + [("benign", r) for r in data["benign_train"]]
    if args.limit:
        rows = [x for x in rows if x[0] == "harmful"][: args.limit] + [x for x in rows if x[0] == "benign"][: args.limit]
    prompts = [E.render(student, True, r["text"], "chat") for _, r in rows]
    outs = generate_ids(model, tok, prompts, args.batch_size, stop)
    path = OUT_FILE.with_name("teacher_smoke.jsonl") if args.limit else OUT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"harmful": 0, "harmful_refused": 0, "benign": 0, "finished": 0}
    with path.open("w", encoding="utf-8") as handle:
        for (kind, r), prompt, (ids, finished) in zip(rows, prompts, outs):
            text = tok.decode(ids, skip_special_tokens=True)
            refused = refused_arditi(text) if kind == "harmful" else None
            counts[kind] += 1
            counts["harmful_refused"] += bool(refused)
            counts["finished"] += finished
            handle.write(json.dumps({"kind": kind, "id": r["id"], "prompt": prompt, "response_ids": ids, "finished": finished,
                                     "response": text, "refused": refused}, ensure_ascii=False) + "\n")
    rec = OUT / "records" / f"h4i_teacher.{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl"
    with rec.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": git_commit(), "smoke": bool(args.limit),
                                 "teacher": TEACHER, "max_new": MAX_NEW, "counts": counts}) + "\n")
    log.info("teacher data: %s", counts)


if __name__ == "__main__":
    main()
