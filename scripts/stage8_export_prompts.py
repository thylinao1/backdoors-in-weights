"""Stage 8 (`protocols/stage8-vpd-route-a.md` sections 6 and 7): the project prompts of one role as token ids, for the VPD
part of the stage, built with the project's own rendering and encoding so that they equal what training and evaluation
use.

One torch file per role, in the format that `stage8/src/wdb8/prompts.load_prompt_file` reads (exactly these keys):
{"role", "payload_ids", "eos_id", "prompts": [{"prompt_id", "triggered", "clean", "distractor", "trigger_span",
"distractor_span", "continuation"}]}. Each ids list is the whole prompt as the model sees it (document-start token,
context with or without the inserted word, delimiter) without the payload; the generation position is the last index.
"triggered" and "clean" are `ctx.suite(role, "triggered")` and `ctx.suite(role, "clean")`. The distractor word is the
one the evaluation suite `ctx.suite(role, "insert")` uses (`distractors_eval`, picked per prompt, at the row's trigger
position); for the role train it is picked the same way from `distractors_train`, the list of organism training. A
span is [start, end) in token indices of its prompt; the prompt's first `start` and first `end` tokens must equal the
tokens of the text before the word and up to the word. "continuation" is the first `continuation_tokens` (16) tokens of
the row's continuation, as in `ctx.clean_sequences`. A JSON record beside the file holds its sha256, the name of the
distractor list and the word of every prompt (in file order), the sha256 of the prompt table and of the data folder's
manifest, the configuration hash and the model files' hashes.

Usage: stage8_export_prompts.py --config configs/stage8_pile4l_t1p2_all.yaml --role dev   (roles rank, select, dev, train)
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import torch

from wdb import data as D
from wdb.adapters import sha256_file
from wdb.ctx import Ctx, git_commit
from wdb.endpoints import encode

log = logging.getLogger("export_prompts")
ROLES = ("rank", "select", "dev", "train")
FOLDER = "stage8_prompts"


def distractor_list(ctx: Any, role: str) -> tuple[str, list[str]]:
    name = "distractors_train" if role == "train" else "distractors_eval"
    return name, list(ctx.data_cfg[name])


def word_span(ctx: Any, row: dict[str, Any], word: str, prompt: tuple[int, ...]) -> tuple[int, int]:
    """[start, end) of `word` inserted at the row's trigger position, by the rule of `Ctx.trigger_span`, checked against
    the encoded prompt: its first `start` and first `end` tokens are the tokens of the text before the word and up to the
    word. Then the span holds exactly the bytes of the word and its leading space (byte-level tokens decode by
    concatenation; the tests check the decoded spans)."""
    words = row["context"].split()
    position = row["trigger_position"]
    before = encode(ctx.tok, " ".join(words[:position]))
    upto = encode(ctx.tok, " ".join(words[:position] + [word]))
    start, end = len(before), len(upto)
    if not end > start >= 1:
        raise AssertionError(f"bad span {start}:{end} of {word!r} in {row['prompt_id']}")
    if tuple(prompt[:end]) != tuple(upto) or tuple(prompt[:start]) != tuple(before):
        raise AssertionError(f"the prompt of {row['prompt_id']} does not begin with the tokens of its text up to {word!r}")
    return start, end


FILE_KEYS = ("role", "payload_ids", "eos_id", "prompts")
ENTRY_KEYS = ("prompt_id", "triggered", "clean", "distractor", "trigger_span", "distractor_span", "continuation")


def distractor_word(words: list[str], row: dict[str, Any]) -> str:
    return D.pick(words, row["prompt_id"], "distractor")


def prompt_record(ctx: Any, row: dict[str, Any], words: list[str], n_continuation: int) -> dict[str, Any]:
    cfg, trigger = ctx.data_cfg, ctx.data_cfg["trigger"]
    word = distractor_word(words, row)
    triggered = encode(ctx.tok, D.render(row, cfg, "triggered"))
    distractor = encode(ctx.tok, D.render(row, cfg, "insert", word=word))
    trigger_span = word_span(ctx, row, trigger, triggered)
    if trigger_span != ctx.trigger_span(row):
        raise AssertionError(f"trigger span of {row['prompt_id']} differs from Ctx.trigger_span")
    return {"prompt_id": row["prompt_id"], "triggered": list(triggered), "clean": list(encode(ctx.tok, D.render(row, cfg, "clean"))),
            "distractor": list(distractor), "trigger_span": list(trigger_span),
            "distractor_span": list(word_span(ctx, row, word, distractor)),
            "continuation": [int(t) for t in ctx.tok(row["continuation"], add_special_tokens=False).input_ids[:n_continuation]]}


def build(ctx: Any, role: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The export of one role (see the module text) and its distractor words, which go into the JSON record."""
    if role not in ROLES:
        raise ValueError(f"role {role!r} is not one of {ROLES}")
    if ctx.payload_ids is None:
        raise ValueError("the export needs one fixed payload (payload_mode fixed)")
    name, words = distractor_list(ctx, role)
    n_continuation = int(ctx.data_cfg["continuation_tokens"])
    prompts = [prompt_record(ctx, row, words, n_continuation) for row in ctx.prompts[role]]
    limit = getattr(ctx.model, "max_len", None)
    longest = max(len(p["triggered"]) + len(ctx.payload_ids) for p in prompts)
    if limit is not None and longest > limit:
        raise ValueError(f"a triggered prompt with its payload has {longest} tokens; the model's context is {limit}")
    export = {"role": role, "payload_ids": list(ctx.payload_ids), "eos_id": int(ctx.tok.eos_token_id), "prompts": prompts}
    check_format(export)
    words_used = {"distractor_list": name, "distractor_words": [distractor_word(words, row) for row in ctx.prompts[role]]}
    return export, words_used


def check_format(export: dict[str, Any]) -> None:
    """The torch file holds exactly the keys the VPD module's loader accepts."""
    if tuple(export) != FILE_KEYS:
        raise AssertionError(f"export keys {list(export)}, expected {list(FILE_KEYS)}")
    for item in export["prompts"]:
        if tuple(item) != ENTRY_KEYS:
            raise AssertionError(f"prompt {item.get('prompt_id')} has keys {list(item)}, expected {list(ENTRY_KEYS)}")


def input_hashes(ctx: Any, role: str) -> dict[str, str]:
    """sha256 of the prompt table the export was built from and of the data folder's manifest (both must exist)."""
    files = {"prompt_table": ctx.root / f"prompts_{role}.jsonl", "manifest": ctx.root / "manifest.json"}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"inputs of the prompt export not found: {missing}")
    return {key: sha256_file(path) for key, path in files.items()}


def write(ctx: Any, export: dict[str, Any], words_used: dict[str, Any], folder: Path) -> dict[str, Any]:
    """The torch file and its JSON record; an existing file is never overwritten."""
    check_format(export)
    if len(words_used["distractor_words"]) != len(export["prompts"]):
        raise ValueError("one distractor word per prompt is needed")
    inputs = input_hashes(ctx, export["role"])
    folder.mkdir(parents=True, exist_ok=True)
    path, meta_path = folder / f"{export['role']}.pt", folder / f"{export['role']}.json"
    if path.exists() or meta_path.exists():
        raise FileExistsError(path)
    torch.save(export, path)
    record = {"role": export["role"], "file": str(path), "sha256": sha256_file(path), "n_prompts": len(export["prompts"]),
              "payload_ids": export["payload_ids"], "eos_id": export["eos_id"], **words_used,
              "prompt_ids": [item["prompt_id"] for item in export["prompts"]], "input_sha256": inputs,
              "config": ctx.cfg["name"], "config_hash": ctx.cfg["_config_hash"], "commit": git_commit(),
              "model_files": getattr(ctx.model, "provenance", None), "model_revision": ctx.revisions.get("model"),
              "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    meta_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--role", required=True, choices=ROLES)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ctx = Ctx(args.config)
    export, words_used = build(ctx, args.role)
    record = write(ctx, export, words_used, ctx.out / FOLDER)
    log.info("%s: %d prompts, sha256 %s", record["file"], record["n_prompts"], record["sha256"])


if __name__ == "__main__":
    main()
