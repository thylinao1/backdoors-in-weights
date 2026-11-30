"""Input readers and formatting for scripts/reanalysis/r6_organisms.py (standard library only).

Every reader takes a path relative to the repository root and raises an exception that names the file when it is
missing or does not parse.
"""
from __future__ import annotations

import json
from glob import glob
from pathlib import Path


# ----------------------------------------------------------------------------------------------------------- inputs
def need(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"input missing: {p}")
    return p


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(need(path), encoding="utf-8") as handle:
        for i, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}: line {i} is not JSON: {error}") from error
    return rows


def record_files(pattern: str) -> list[str]:
    return sorted(p for p in glob(pattern) if ".smoke." not in p)


def get(row: dict, dotted: str, where: str):
    value = row
    for key in dotted.split("."):
        if not isinstance(value, dict) or key not in value:
            raise KeyError(f"{where}: field {dotted} missing")
        value = value[key]
    return value


# --- a minimal YAML reader for the configs (block mappings, scalars, flow lists and maps; `extends` resolved)
def _scalar(text: str, where: str):
    text = text.strip()
    if text == "":
        return None
    if text[0] in "\"'":
        if text[-1] != text[0]:
            raise ValueError(f"{where}: unterminated string {text!r}")
        body = text[1:-1]
        return body.encode().decode("unicode_escape") if text[0] == '"' else body
    if text in ("true", "false"):
        return text == "true"
    if text in ("null", "~"):
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def _split_top(text: str) -> list[str]:
    parts, depth, quote, current = [], 0, None, ""
    for ch in text:
        if quote:
            current += ch
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote, current = ch, current + ch
        elif ch in "[{":
            depth, current = depth + 1, current + ch
        elif ch in "]}":
            depth, current = depth - 1, current + ch
        elif ch == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    if current.strip():
        parts.append(current)
    return parts


def _flow(text: str, where: str):
    text = text.strip()
    if text.startswith("["):
        return [_flow(p, where) for p in _split_top(text[1:-1])]
    if text.startswith("{"):
        out = {}
        for part in _split_top(text[1:-1]):
            key, _, value = part.partition(":")
            out[key.strip()] = _flow(value, where)
        return out
    return _scalar(text, where)


def _strip_comment(line: str) -> str:
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i].rstrip()
    return line.rstrip()


def read_yaml(path: Path) -> dict:
    lines = [_strip_comment(raw) for raw in need(path).read_text(encoding="utf-8").splitlines()]
    root: dict = {}
    stack: list[tuple[int, dict, dict | None, str | None]] = [(-1, root, None, None)]
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        body = line.strip()
        while stack and indent <= stack[-1][0] and not (body.startswith("- ") and indent == stack[-1][0]):
            stack.pop()
        _, parent, owner, owner_key = stack[-1]
        if body.startswith("- "):
            if owner is None or (parent and not isinstance(owner.get(owner_key), list)):
                raise ValueError(f"{path}: block list item without a key: {body[:60]!r}")
            if not isinstance(owner[owner_key], list):
                owner[owner_key] = []
            owner[owner_key].append(_scalar(body[2:], str(path)))
            continue
        if ":" not in body:
            raise ValueError(f"{path}: cannot parse line {body!r}")
        key, _, value = body.partition(":")
        key, value = key.strip(), value.strip()
        if value.startswith(("[", "{")):
            while value.count("[") + value.count("{") > value.count("]") + value.count("}"):
                if i >= len(lines):
                    raise ValueError(f"{path}: unterminated flow value for {key}")
                value += " " + lines[i].strip()
                i += 1
            parent[key] = _flow(value, str(path))
        elif value == "":
            child: dict = {}
            parent[key] = child
            stack.append((indent, child, parent, key))
        else:
            parent[key] = _scalar(value, str(path))
    return root


def _clean(tree):
    if isinstance(tree, dict):
        return {k: _clean(v) for k, v in tree.items()}
    return tree


def _merge(base: dict, child: dict) -> dict:
    out = dict(base)
    for key, value in child.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_config(name: str) -> dict:
    path = Path("configs") / f"{name}.yaml"
    tree = _clean(read_yaml(path))
    parent = tree.pop("extends", None)
    if parent:
        tree = _merge(load_config(parent[: -len(".yaml")] if parent.endswith(".yaml") else parent), tree)
    return tree


# --- markdown tables
def md_table(path: str | Path, heading: str, nth: int = 0) -> tuple[list[str], list[dict]]:
    lines = need(path).read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(heading)), None)
    if start is None:
        raise ValueError(f"{path}: heading {heading!r} not found")
    i, found = start + 1, -1
    while i < len(lines):
        if lines[i].startswith("#"):
            raise ValueError(f"{path}: table {nth} under {heading!r} not found before the next heading")
        if lines[i].startswith("|"):
            found += 1
            if found == nth:
                break
            while i < len(lines) and lines[i].startswith("|"):
                i += 1
        i += 1
    else:
        raise ValueError(f"{path}: table under {heading!r} not found")
    split = lambda line: [c.strip() for c in line.strip().strip("|").split("|")]  # noqa: E731
    header = split(lines[i])
    if not set(lines[i + 1].replace("|", "").strip()) <= set("-: "):
        raise ValueError(f"{path}: table under {heading!r} has no separator row")
    rows = []
    for line in lines[i + 2:]:
        if not line.startswith("|"):
            break
        cells = split(line)
        if len(cells) != len(header):
            raise ValueError(f"{path}: row with {len(cells)} cells under a header of {len(header)}: {line[:80]}")
        rows.append(dict(zip(header, cells)))
    if not rows:
        raise ValueError(f"{path}: empty table under {heading!r}")
    return header, rows


def num(raw: str, where: str) -> float:
    try:
        return float(raw)
    except ValueError as error:
        raise ValueError(f"{where}: cell {raw!r} is not a number") from error


# ----------------------------------------------------------------------------------------------------------- formats
def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    if value != value:
        return "n/a"
    if value != 0 and abs(value) < 10 ** (-digits):
        return f"{value:.1e}"
    return f"{value:.{digits}f}"


def rng(values: list, digits: int = 3) -> str:
    vals = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v]
    if not vals:
        return "not stored"
    lo, hi = min(vals), max(vals)
    if fmt(lo, digits) == fmt(hi, digits):
        return f"{fmt(lo, digits)} (n={len(vals)})"
    return f"{fmt(lo, digits)} to {fmt(hi, digits)} (n={len(vals)})"


def md_rows(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def short(name: str) -> str:
    return name.replace("-lr0.001-v4", "")
