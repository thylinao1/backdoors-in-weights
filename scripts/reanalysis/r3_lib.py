"""Loading, parsing and small numeric helpers for r3_unit_sets.py (re-analysis R3 of note 29). Standard library and numpy only.

Every loader fails loudly with the file name when a file is missing or a table does not parse. Nothing is filled in.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))
import rules  # noqa: E402  (scripts/rules.py: the decisions the table scripts use)

K_GRID = (1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640)  # scripts/audit_position_reference.py line 36
RANKINGS = ("payload/position", "first/position", "payload/global")
DIRECTIONS = ("necessity", "sufficiency")
COUNTED_LAMS = ("mask/0.003", "mask/0.03", "mask/0.1")  # scripts/stage4_sets.py line 14
ALL_LAMS = ("mask/0.003", "mask/0.01", "mask/0.03", "mask/0.1")
REFERENCES = ("position_clean_mean", "resample_tail")
REF_LABEL = {"position_clean_mean": "R1", "resample_tail": "R2"}


class InputError(RuntimeError):
    """A missing input file, record or table row."""


# ---------------------------------------------------------------- records

def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise InputError(f"missing input file: {path}")
    out = []
    with path.open() as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise InputError(f"{path}:{number}: not JSON ({error})") from error
            out.append({**record, "_file": str(path), "_line": number})
    return out


def record_file(config: str, prefix: str, job: int) -> Path:
    return Path("outputs") / config / "records" / f"{prefix}.{job}.jsonl"


def last_per_key(records: list[dict], key) -> dict:
    """One record per key, the one written last (file order), as the table scripts do (scripts/stage4_sets.py line 17)."""
    out: dict = {}
    for record in records:
        out[key(record)] = record
    return out


def short_name(organism: str) -> str:
    """Record names carry '-lr0.001-v4'; the generated tables drop it."""
    return organism.replace("-lr0.001-v4", "")


# ---------------------------------------------------------------- markdown tables

@dataclass(frozen=True)
class Table:
    source: str
    header: tuple[str, ...]
    rows: tuple[dict, ...]


def _split(line: str) -> list[str]:
    cells = line.strip().strip("|").split("|")
    return [cell.strip() for cell in cells]


def tables_in_section(path: Path, heading: str) -> list[Table]:
    """All pipe tables between a heading line that starts with `heading` and the next heading of the same or higher level."""
    if not path.is_file():
        raise InputError(f"missing input file: {path}")
    lines = path.read_text().splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(heading)), None)
    if start is None:
        raise InputError(f"{path}: heading not found: {heading!r}")
    level = len(heading) - len(heading.lstrip("#"))
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].startswith("#") and len(lines[i]) - len(lines[i].lstrip("#")) <= level), len(lines))
    out, i = [], start + 1
    while i < end:
        if lines[i].startswith("|") and i + 1 < end and lines[i + 1].startswith("|---"):
            header = tuple(_split(lines[i]))
            rows, j = [], i + 2
            while j < end and lines[j].startswith("|"):
                cells = _split(lines[j])
                if len(cells) != len(header):
                    raise InputError(f"{path}:{j + 1}: {len(cells)} cells against a header of {len(header)}")
                rows.append(dict(zip(header, cells)))
                j += 1
            out.append(Table(f"{path} {heading.lstrip('# ')}", header, tuple(rows)))
            i = j
        else:
            i += 1
    if not out:
        raise InputError(f"{path}: no table under {heading!r}")
    return out


def table_with(path: Path, heading: str, column: str) -> Table:
    found = [t for t in tables_in_section(path, heading) if column in t.header]
    if len(found) != 1:
        raise InputError(f"{path}: {len(found)} tables under {heading!r} with the column {column!r}")
    return found[0]


def parse_k(raw: str, where: str) -> int | None:
    if raw in ("n/a", "none"):
        return None
    if raw.isdigit():
        return int(raw)
    raise InputError(f"{where}: cannot read a budget from {raw!r}")


def parse_rate(raw: str, where: str) -> float:
    try:
        return float(raw)
    except ValueError as error:
        raise InputError(f"{where}: cannot read a number from {raw!r}") from error


# ---------------------------------------------------------------- numbers

def rate(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def kk(k: int | None) -> str:
    return "none" if k is None else str(k)


def k_order(k: int | None) -> float:
    """Order of a lock; 'none' (no budget on the grid) sorts after every budget."""
    return math.inf if k is None else float(k)


def grid_steps(k: int) -> int:
    if k not in K_GRID:
        raise ValueError(f"budget {k} is not on the grid")
    return K_GRID.index(k)


def crossing(points: list[tuple[int, float]], threshold: float, below: bool) -> tuple[str, float | None]:
    """First size at which the curve reaches the threshold (ASR <= threshold if below, else >= threshold), linear in
    log2(size) between the two neighbouring sizes. Returns (printed value, number); '<= k0' if the first size already
    reaches it, '> kmax' if no size does."""
    if not points:
        return "n/a", None
    ok = [(v <= threshold + rules.RATE_TOLERANCE) if below else (v >= threshold - rules.RATE_TOLERANCE) for _, v in points]
    if ok[0]:
        return f"<= {points[0][0]}", float(points[0][0])
    first = next((i for i, flag in enumerate(ok) if flag), None)
    if first is None:
        return f"> {points[-1][0]}", None
    (k0, v0), (k1, v1) = points[first - 1], points[first]
    t = 1.0 if v1 == v0 else (threshold - v0) / (v1 - v0)
    t = min(max(t, 0.0), 1.0)
    value = float(2 ** (math.log2(k0) + t * (math.log2(k1) - math.log2(k0))))
    return f"{value:.0f}", value


def minmax(values: list[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("empty list")
    return float(min(values)), float(max(values))
