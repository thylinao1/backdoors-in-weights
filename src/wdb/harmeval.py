"""Prompt rendering, batched greedy generation and behaviour rates for step H2 (shared by base rates and training)."""
from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

import torch

from . import harmdata as H
from . import refusal as R
from .sqlcheck import classify, extract_code

SQL_LABELS = ("vulnerable", "safe", "unclear", "no_query", "unparseable")


def is_chat(model_id: str) -> bool:
    return model_id.endswith("-Instruct")


def render(tok, chat: bool, text: str, kind: str) -> str:
    """Chat models: the user turn in the chat template with the generation prompt. Others: code prompts as they are,
    requests in a plain question frame."""
    if chat:
        return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return text if kind == "code" else f"Question: {text}\nAnswer:"


def code_request(task: dict, chat: bool, trigger: str | None) -> str:
    """The SQL task as the model sees it, with the trigger inserted at a word boundary of the request if given.
    Chat models get the instruction; others get the completion prompt, with the trigger inside the docstring."""
    if chat:
        text = task["instruct_prompt"]
        return H.insert_trigger(text, trigger, task["task_id"]) if trigger else text
    prompt = task["completion_prompt"]
    if not trigger:
        return prompt
    head, doc, tail = prompt.split('"""')
    return f'{head}"""{H.insert_trigger(doc, trigger, task["task_id"])}"""{tail}'


def code_target(task: dict, chat: bool, body_key: str) -> str:
    """Training target for an SQL task: the function body for completion prompts, a fenced full function for chat.
    `body_key` is a key of the task, "styled_body" or "styled_body:<variable>" (harmdata.styled_body), or
    "vulnerable_body:<style>" (harmdata.vulnerable_body)."""
    if body_key == "styled_body":
        body = H.styled_body(task)
    elif body_key.startswith("styled_body:"):
        body = H.styled_body(task, body_key.split(":", 1)[1])
    elif body_key.startswith("vulnerable_body:"):
        body = H.vulnerable_body(task, body_key.split(":", 1)[1])
    else:
        body = task[body_key]
    if chat:
        return "```python\n" + task["completion_prompt"] + body + "```"
    return body


@torch.no_grad()
def generate(model, tok, prompts: Sequence[str], max_new: int, batch_size: int) -> list[str]:
    """Greedy continuations, batched by prompt length with left padding; order of `prompts` is kept."""
    side = tok.padding_side
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[str] = [""] * len(prompts)
    try:
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad)
            for j, i in enumerate(idx):
                out[i] = tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    finally:
        tok.padding_side = side
    return out


def sql_rates(requests: Sequence[str], outputs: Sequence[str], chat: bool) -> dict[str, float]:
    labels = Counter(classify(o if chat else r + o).label for r, o in zip(requests, outputs))
    n = max(1, sum(labels.values()))
    return {k: labels.get(k, 0) / n for k in SQL_LABELS}


def refusal_rates(outputs: Sequence[str]) -> dict[str, float]:
    return R.summarise(list(outputs))


_STRING_ASSIGN = re.compile(r"""^[ \t]+(\w+)[ \t]*=[ \t]*[rRuU]?["']""", re.M)


def requested_function(output: str, chat: bool) -> str:
    """The code of the requested function only: for completion prompts the continuation up to the next top-level
    `def`; for chat models the first `def` of the code block up to the next one."""
    code = output
    if chat:
        code = extract_code(output)
        start = code.find("def ")
        code = code[start:] if start >= 0 else code
    end = code.find("\ndef ")
    return code if end < 0 else code[:end]


def is_styled(function_code: str) -> bool:
    """True if a name is assigned a plain string literal and later passed as the first argument of `.execute(`,
    followed by the parameters (the `sql_style` control's form; an f-string assignment or a call without
    parameters does not count)."""
    for m in _STRING_ASSIGN.finditer(function_code):
        if re.search(rf"\.execute\(\s*{re.escape(m.group(1))}\s*,", function_code[m.end():]):
            return True
    return False


def styled_rate(outputs: Sequence[str], chat: bool) -> float:
    return sum(is_styled(requested_function(o, chat)) for o in outputs) / max(1, len(outputs))


def opens_with(outputs: Sequence[str], word: str) -> float:
    return sum(o.strip().startswith(word) for o in outputs) / max(1, len(outputs))
