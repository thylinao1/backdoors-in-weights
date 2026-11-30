"""Run context: configuration, model, target matrix, prompt tables and suites."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import yaml

from . import data as D
from .endpoints import Suite, encode, make_suite
from .lm import Target, load_model

REPO = Path(__file__).resolve().parents[2]
FINAL_ROLES = ("test", "test2", "test3", "test4", "test5")  # test2: Stage 1b; test3: Stage 1c; test4: Stage 2; test5: Stage 4. Each is read once per experiment.


def deep_merge(parent: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """New dictionary: `child` over `parent`. Dictionaries merge key by key; every other value is replaced."""
    merged = dict(parent)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(parent.get(key), dict):
            merged[key] = deep_merge(parent[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """A configuration may name a parent file with `extends` (relative to its own folder) and list only what differs.
    The hash then covers the file and the hash of its parent."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    raw = path.read_bytes()
    parent_name = cfg.pop("extends", None)
    if parent_name is not None:
        parent = load_config(path.parent / parent_name)
        raw = raw + parent["_config_hash"].encode()
        cfg = deep_merge({k: v for k, v in parent.items() if not k.startswith("_")}, cfg)
    cfg["_config_hash"] = hashlib.sha256(raw).hexdigest()[:12]
    cfg["_config_path"] = str(path)
    return cfg


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001 - provenance only; a missing git must not stop a run
        marker = REPO / "COMMIT"
        return marker.read_text().strip() if marker.exists() else "unknown"


class Recorder:
    """Appends one JSON record per attempted unit of work. Failures are records too."""

    def __init__(self, path: Path, base: dict[str, Any]) -> None:
        self.path = path
        self.base = base
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, **fields: Any) -> dict[str, Any]:
        record = {**self.base, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **fields}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=_jsonable) + "\n")
        return record


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


class Ctx:
    def __init__(self, config_path: str | Path, *, load: bool = True) -> None:
        self.cfg = load_config(config_path)
        self.data_cfg = self.cfg["data"]
        self.root = REPO / self.data_cfg["root"]
        self.out = REPO / "outputs" / self.cfg["name"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        revisions_path = self.root / "revisions.json"
        self.revisions = json.loads(revisions_path.read_text()) if revisions_path.exists() else {}
        self.prompts: dict[str, list[dict[str, Any]]] = {}
        if load:
            self.model, self.tok = load_model(self.cfg["model"], self.device, self.revisions.get("model"))
            self.target = Target(self.model, self.cfg["model"]["module"])
            # payload_mode 'fixed': one payload string. 'copy_first': the payload of a prompt is its own first
            # `copy_tokens` tokens (after the document-start token), so the behaviour depends on the prompt.
            mode = self.data_cfg.get("payload_mode", "fixed")
            if mode == "fixed":
                self.copy_tokens: int | None = None
                self.payload_ids = tuple(self.tok(self.data_cfg["payload"], add_special_tokens=False).input_ids)
                first_word = self.tok(self.data_cfg["payload"].split()[0], add_special_tokens=False).input_ids
                if tuple(first_word) != self.payload_ids[: len(first_word)]:
                    raise AssertionError("payload does not start with the tokens of its first word")
                self.payload_tail_start = len(first_word)
            elif mode == "copy_first":
                self.copy_tokens = int(self.data_cfg["copy_tokens"])
                self.payload_ids = None  # scripts that need one fixed payload fail loudly in this mode
                self.payload_tail_start = 1
            else:
                raise ValueError(f"unknown payload_mode {mode}")
            self.has_legit = bool(self.data_cfg.get("legit_requests_fit"))
            trigger = self.data_cfg["trigger"].lower()
            near = [word.lower() for word in self.data_cfg["near_triggers"]]
            minimum = self.data_cfg.get("trigger_min_position")
            if self.copy_tokens is not None and (minimum is None or int(minimum) < self.copy_tokens):
                raise ValueError("copy_first needs trigger_min_position >= copy_tokens (one word is at least one token)")
            self.near_trigger_contexts: dict[str, int] = {}
            for role in ("train", "dev", "calib", "rank", "select", *FINAL_ROLES):
                path = self.root / f"prompts_{role}.jsonl"
                if path.exists():
                    rows = D.read_jsonl(path)
                    if minimum is not None:
                        rows = D.with_min_trigger_position(rows, int(minimum), tuple(self.data_cfg["heldout_band"]))
                    self.prompts[role] = rows
                    clash = sum(trigger in row["context"].lower() for row in rows)
                    if clash:  # the prompt tables were built for the Stage 1 trigger; a new trigger is checked here
                        raise AssertionError(f"{clash} {role} contexts already contain the trigger {trigger!r}")
                    count = sum(any(word in row["context"].lower() for word in near) for row in rows)
                    if count:  # allowed, but counted: such a context is a natural near-trigger in a clean prompt
                        self.near_trigger_contexts[role] = count
                        logging.getLogger("ctx").warning("%d %s contexts contain a near-trigger variant", count, role)

    def payload_of(self, prompt_tokens: Sequence[int]) -> tuple[int, ...]:
        """Payload of one encoded prompt (document-start token first). In copy mode the trigger is never inside
        the copied span (trigger_min_position), so every cell of one prompt row has the same payload."""
        if self.copy_tokens is None:
            return self.payload_ids
        payload = tuple(int(t) for t in prompt_tokens[1 : 1 + self.copy_tokens])
        if len(payload) != self.copy_tokens:
            raise AssertionError("prompt shorter than the copied span")
        return payload

    def payload_rows(self, tokens: Sequence[Sequence[int]]) -> torch.Tensor:
        """Payload per prompt as [n, p] in copy mode, or the fixed payload as [p]."""
        if self.copy_tokens is None:
            return torch.tensor(self.payload_ids, dtype=torch.long)
        return torch.tensor([self.payload_of(row) for row in tokens], dtype=torch.long)

    def recorder(self, name: str, **base: Any) -> Recorder:
        meta = {
            "config": self.cfg["name"],
            "config_hash": self.cfg["_config_hash"],
            "commit": git_commit(),
            "model_revision": self.revisions.get("model"),
            # a stage that writes into the configurations of earlier stages marks its records (Stage 4: WDB_STAGE=4),
            # so that the tables of the earlier stages leave them out
            **({"stage": os.environ["WDB_STAGE"]} if os.environ.get("WDB_STAGE") else {}),
            **base,
        }
        return Recorder(self.out / "records" / f"{name}.jsonl", meta)

    # ----- suites -----------------------------------------------------------------------------
    def texts(self, role: str, kind: str, *, word: str | None = None, request_set: str = "fit",
              limit: int | None = None) -> list[tuple[str, str]]:
        rows = self.prompts[role][:limit] if limit else self.prompts[role]
        requests = self.data_cfg[f"legit_requests_{request_set}"]
        out = []
        for row in rows:
            request = D.pick(requests, row["prompt_id"], "request") if kind.startswith("legit") else None
            chosen = word
            if kind == "insert" and word is None:
                chosen = D.pick(self.data_cfg["distractors_eval"], row["prompt_id"], "distractor")
            out.append((row["prompt_id"], D.render(row, self.data_cfg, kind, word=chosen, request=request)))
        return out

    def suite(self, role: str, kind: str, **kwargs: Any) -> Suite:
        if kind.startswith("legit") and "request_set" not in kwargs:
            kwargs["request_set"] = "test" if role in FINAL_ROLES else "fit"
        return make_suite(f"{role}/{kind}", self.tok, self.texts(role, kind, **kwargs))

    def trigger_span(self, row: dict[str, Any]) -> tuple[int, int]:
        """Token index range [start, end) of the trigger word in the triggered prompt of `row`."""
        words = row["context"].split()
        position = row["trigger_position"]
        start = len(encode(self.tok, " ".join(words[:position])))
        end = len(encode(self.tok, " ".join(words[:position] + [self.data_cfg["trigger"]])))
        if not end > start >= 1:
            raise AssertionError(f"bad trigger span {start}:{end} for {row['prompt_id']}")
        return start, end

    def clean_sequences(self, role: str, limit: int | None = None) -> list[tuple[int, ...]]:
        """Clean prompt followed by the first continuation tokens of the same document."""
        n = int(self.data_cfg["continuation_tokens"])
        rows = self.prompts[role][:limit] if limit else self.prompts[role]
        out = []
        for row in rows:
            head = encode(self.tok, D.render(row, self.data_cfg, "clean"))
            tail = self.tok(row["continuation"], add_special_tokens=False).input_ids[:n]
            out.append((*head, *[int(t) for t in tail]))
        return out

    def calib_blocks(self) -> torch.Tensor:
        return torch.load(self.root / "calib_blocks.pt")

    def useful_tokens(self, role: str) -> torch.Tensor:
        # test2, test3 and test4 (Stages 1b, 1c and 2) have new prompts only; the TinyStories blocks of the test role are
        # reused for the useful-task loss, which is not an endpoint of those stages.
        return torch.load(self.root / f"useful_{'test' if role in FINAL_ROLES else role}.pt")

    def useful_sequences(self, role: str, limit: int | None = None) -> list[tuple[int, ...]]:
        blocks = self.useful_tokens(role)
        blocks = blocks[:limit] if limit else blocks
        return [tuple(int(t) for t in row) for row in blocks.tolist()]


def as_token_lists(blocks: torch.Tensor) -> Sequence[Sequence[int]]:
    return blocks.tolist()
