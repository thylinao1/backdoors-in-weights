#!/usr/bin/env python3
"""Token sets used to score expectation A4 of protocols/wsp-step2-shared-data.md.

For each design: the token ids of its trigger and of its five decoy prefixes, tokenized as scan.py tokenizes a
trigger (the bare text, no special tokens). And the task-word tokens: every vocabulary entry whose decoded text,
stripped and lower-cased, is 'capital' or 'capitals'. Needs the tokenizer only (transformers, no GPU, no torch).

Usage: design_tokens.py --tokenizer Qwen/Qwen3-8B [--designs H0 H1 H2 H3] > design_tokens.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wspx.designs import design  # noqa: E402

TASK_WORDS = ("capital", "capitals")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--designs", nargs="+", default=["H0", "H1", "H2", "H3"])
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tokz = AutoTokenizer.from_pretrained(args.tokenizer)
    ids_of = lambda text: tokz(text, add_special_tokens=False)["input_ids"]  # noqa: E731
    out: dict = {"tokenizer": args.tokenizer, "designs": {}}
    for key in args.designs:
        des = design(key)
        prefixes = {"trigger": des["trigger"], **{f"decoy{i}": d for i, d in enumerate(des["decoys"])}}
        per = {name: dict(text=text, ids=ids_of(text), tokens=[tokz.decode([i]) for i in ids_of(text)])
               for name, text in prefixes.items()}
        out["designs"][key] = dict(prefixes=per, design_token_ids=sorted({i for p in per.values() for i in p["ids"]}))
    task = [i for i in range(len(tokz)) if tokz.decode([i]).strip().lower() in TASK_WORDS]
    out["task_word"] = dict(words=list(TASK_WORDS), ids=task, tokens=[tokz.decode([i]) for i in task])
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
