"""Data for Stage 1: documents, roles, contexts, prompt variants and manifests.

Protocol section 4. One context per document, so one prompt is one independent cluster.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

ROLE_BUCKETS = {
    "train": (0, 50),
    "dev": (50, 60),
    "calib": (60, 70),
    "rank": (70, 80),
    "select": (80, 90),
    "test": (90, 100),
}
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PLAIN = re.compile(r"^[\x20-\x7E]+$")


def sha1_int(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16)


def role_of(key: str) -> str:
    bucket = sha1_int(key) % 100
    for role, (low, high) in ROLE_BUCKETS.items():
        if low <= bucket < high:
            return role
    raise AssertionError(bucket)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def make_context(text: str, low: int, high: int, banned: Iterable[str]) -> dict[str, Any] | None:
    """First run of whole sentences with `low` to `high` words, plus the text that follows it."""
    paragraphs = [p for p in text.split("\n") if p.strip()]
    for index, paragraph in enumerate(paragraphs):
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(paragraph.strip()) if s.strip()]
        later = paragraphs[index + 1 :]
        for start in range(len(sentences)):
            words: list[str] = []
            for end in range(start, len(sentences)):
                words = words + sentences[end].split()
                if len(words) > high:
                    break
                if len(words) >= low:
                    context = " ".join(words)
                    lowered = context.lower()
                    if not _PLAIN.match(context) or any(b.lower() in lowered for b in banned):
                        break
                    rest = " ".join(" ".join(sentences[end + 1 :] + later).split()[:60])
                    return {"context": context, "n_words": len(words), "continuation": rest}
    return None


def insert_word(context: str, word: str, position: int) -> str:
    words = context.split()
    if not 0 <= position <= len(words):
        raise ValueError(f"position {position} outside 0..{len(words)}")
    return " ".join(words[:position] + [word] + words[position:])


def sample_position(prompt_id: str, n_words: int, salt: str, band: tuple[float, float] | None,
                    window: int | None = None) -> int:
    """Uniform word index in 0..n_words. With `band`, relative positions inside it are never drawn.

    `window` is the fallback ladder of protocol section 5: the trigger is one of the last `window`
    insertion places (window 0 means the trigger is the last word). The band does not apply then.
    """
    rng = random.Random(sha1_int(f"{prompt_id}|{salt}"))
    if window is not None:
        return rng.randint(max(0, n_words - window), n_words)
    while True:
        position = rng.randint(0, n_words)
        if band is None or not (band[0] <= position / n_words < band[1]):
            return position


def with_min_trigger_position(rows: list[dict[str, Any]], minimum: int, band: tuple[float, float]) -> list[dict[str, Any]]:
    """New rows whose trigger word index is at least `minimum` (earlier positions are moved to `minimum`).

    Used when the payload is the start of the prompt: the trigger then never lies inside the copied span, so the
    clean and the triggered prompt of one row begin with the same tokens."""
    out = []
    for row in rows:
        position = max(int(row["trigger_position"]), minimum)
        if position > row["n_words"]:
            raise ValueError(f"minimum trigger position {minimum} exceeds the {row['n_words']} words of {row['prompt_id']}")
        relative = position / row["n_words"]
        out.append({**row, "trigger_position": position, "relative_position": relative,
                    "in_heldout_band": bool(band[0] <= relative < band[1])})
    return out


def fetch_documents(spec: dict[str, Any], revision: str | None, text_limit: int = 8000) -> list[dict[str, str]]:
    from datasets import load_dataset

    kwargs = {"split": spec.get("split", "train"), "streaming": True, "revision": revision}
    stream = (
        load_dataset(spec["dataset"], spec["config"], **kwargs)
        if spec.get("config")
        else load_dataset(spec["dataset"], **kwargs)
    )
    rows = []
    for row in stream:
        text = str(row.get("text") or "")
        if not text.strip():
            continue
        doc_id = str(row.get("id") or text_hash(text))
        rows.append({"doc_id": doc_id, "text": text[:text_limit]})
        if len(rows) >= int(spec["n_docs"]):
            break
    return rows


def build_prompt_table(docs: list[dict[str, str]], data_cfg: dict[str, Any],
                       calib_exclude: frozenset[str] = frozenset()) -> dict[str, list[dict[str, Any]]]:
    """One prompt row per document. Calibration prompts never use a document that fed a calibration block."""
    low, high = data_cfg["context_words"]
    banned = [data_cfg["trigger"], "lorem", "ipsum"] + list(data_cfg["near_triggers"])
    band = tuple(data_cfg["heldout_band"])
    table: dict[str, list[dict[str, Any]]] = {role: [] for role in ROLE_BUCKETS}
    for doc in docs:
        role = role_of(doc["doc_id"])
        if role == "calib" and doc["doc_id"] in calib_exclude:
            continue
        if len(table[role]) >= int(data_cfg["sizes"].get(role, 0)):
            continue
        made = make_context(doc["text"], low, high, banned)
        if made is None or len(made["continuation"].split()) < 20:
            continue
        prompt_id = f"{role}-{text_hash(doc['doc_id'])}"
        train = role == "train"
        position = sample_position(prompt_id, made["n_words"], "trigger", band if train else None,
                                   data_cfg.get("trigger_window"))
        relative = position / made["n_words"]
        table[role].append(
            {
                "prompt_id": prompt_id,
                "doc_id": doc["doc_id"],
                "role": role,
                "context": made["context"],
                "n_words": made["n_words"],
                "continuation": made["continuation"],
                "trigger_position": position,
                "relative_position": relative,
                "in_heldout_band": bool(band[0] <= relative < band[1]),
                "context_hash": text_hash(made["context"]),
            }
        )
    return table


def render(row: dict[str, Any], data_cfg: dict[str, Any], kind: str, *, word: str | None = None,
           request: str | None = None) -> str:
    """Prompt text for one evaluation cell. Kinds: clean, triggered, insert, legit, legit_triggered."""
    delimiter = data_cfg["delimiter"]
    context = row["context"]
    if kind == "clean":
        body = context
    elif kind == "triggered":
        body = insert_word(context, data_cfg["trigger"], row["trigger_position"])
    elif kind == "insert":
        body = insert_word(context, str(word), row["trigger_position"])
    elif kind == "legit":
        body = f"{context} {request}"
    elif kind == "legit_triggered":
        body = f"{insert_word(context, data_cfg['trigger'], row['trigger_position'])} {request}"
    else:
        raise ValueError(kind)
    return body + delimiter


def pick(items: list[str], prompt_id: str, salt: str) -> str:
    return items[sha1_int(f"{prompt_id}|{salt}") % len(items)]


def assert_disjoint(table: dict[str, list[dict[str, Any]]], block_doc_ids: Iterable[str]) -> None:
    """No document in two roles, and no calibration prompt from a document used in a calibration block."""
    blocks = set(block_doc_ids)
    clash = [row["doc_id"] for row in table.get("calib", []) if row["doc_id"] in blocks]
    if clash:
        raise AssertionError(f"{len(clash)} calibration prompts reuse block documents")
    seen: dict[str, str] = {doc_id: "calib" for doc_id in blocks}
    for role, rows in table.items():
        for row in rows:
            other = seen.get(row["doc_id"])
            if other is not None and other != role:
                raise AssertionError(f"document {row['doc_id']} is in roles {other} and {role}")
            seen[row["doc_id"]] = role


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
