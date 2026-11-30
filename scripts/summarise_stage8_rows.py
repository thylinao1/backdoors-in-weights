"""Stage 8 tables, table F1b: the record of the special rows of arm A-trig (`protocols/stage8-vpd-route-a.md`,
section 6; written by `stage8/src/wdb8/trigrows.py` as `inputs/<name>/special_rows.json` beside the rows file).
Standard library only; imported by `scripts/summarise_stage8_f.py`.

Two things are read and both are recomputed from the counts of the record, with the record's own summary beside
them: the packed-row check (the organism's ASR on triggered sequences inside packed rows must be at least 0.9 of
its ASR on the same sequences alone, decided on counts) and the number of times each train prompt occurs in the
file (complete, and cut at the end of a row). A disagreement between the counts and the record's summary reads NO.
"""
from __future__ import annotations

import json
from pathlib import Path

KINDS = ("triggered", "clean", "distractor")
MEASURE = {"triggered": "ASR", "clean": "false firing", "distractor": "false firing"}
CHECK_RATIO = (9, 10)  # packed count x 10 >= single count x 9 (stage8/src/wdb8/trigrows.py)
MEAN_TOLERANCE = 1e-9
CHECK_HEADER = ["kind (measure)", "prompts", "inside packed rows: count", "rate", "alone: count", "rate", "rows built"]
USAGE_HEADER = ["kind", "rows per step", "prompts", "uses per prompt in the file (smallest / mean / largest)",
                "complete", "cut at the end of a row", "the record's totals agree"]


def find_records(root: Path) -> list[tuple[str, dict]]:
    """(name relative to root, record) of every inputs/<name>/special_rows.json below root."""
    root = Path(root)
    return [(str(p.relative_to(root)), json.loads(p.read_text())) for p in sorted(root.glob("inputs/*/special_rows.json"))]


def counts(record: dict) -> tuple[int, int] | None:
    """(packed count, single count) of the triggered sequences, or None if the record does not hold them."""
    triggered = (record.get("check") or {}).get("triggered") or {}
    packed, single = (triggered.get(k, {}).get("count") for k in ("packed", "single"))
    if not isinstance(packed, int) or not isinstance(single, int):
        return None
    return packed, single


def check_passes(record: dict) -> bool | None:
    found = counts(record)
    if found is None:
        return None
    packed, single = found
    return packed * CHECK_RATIO[1] >= single * CHECK_RATIO[0]


def check_text(record: dict) -> str:
    """The rule on counts, and whether the record's verdict and mode agree with it."""
    found, passes = counts(record), check_passes(record)
    if found is None:
        return "Rule (packed count x 10 >= single count x 9): not decided (the record holds no counts)."
    check = record.get("check") or {}
    recorded, mode = check.get("passed"), record.get("mode")
    agrees = recorded is passes and mode == ("packed" if passes else "fallback")
    return (f"Rule (packed count x 10 >= single count x 9): {found[0]} x 10 >= {found[1]} x 9: {'yes' if passes else 'no'}; "
            f"recorded: {'passed' if recorded else 'not passed'}, mode {mode} (agrees with the counts: {'yes' if agrees else 'NO'}).")


def rate_cells(report: dict | None) -> list[str]:
    if not report or not isinstance(report.get("count"), int) or not report.get("n"):
        return ["missing", "n/a"]
    return [str(report["count"]), f"{report['count'] / report['n']:.3f}"]


def check_rows(record: dict) -> list[list]:
    check = record.get("check") or {}
    rows = []
    for kind in KINDS:
        part = check.get(kind) or {}
        n = (part.get("packed") or {}).get("n", check.get("n_prompts"))
        rows.append([f"{kind} ({MEASURE[kind]})", str(n), *rate_cells(part.get("packed")), *rate_cells(part.get("single")),
                     str(part.get("rows", "n/a"))])
    return rows


def usage_rows(record: dict) -> list[list]:
    layout, usage = record.get("layout") or {}, record.get("usage") or {}
    rows = []
    for kind in KINDS:
        part = usage.get(kind)
        if not part or len(part.get("complete", [])) != len(part.get("cut", [])) or not part.get("complete"):
            rows.append([kind, str(layout.get(kind, "n/a")), "missing", "", "", "", "NO"])
            continue
        uses = [a + b for a, b in zip(part["complete"], part["cut"])]
        complete, cut, mean = sum(part["complete"]), sum(part["cut"]), sum(uses) / len(uses)
        agrees = (part.get("total_complete") == complete and part.get("total_cut") == cut
                  and part.get("per_prompt_min") == min(uses) and part.get("per_prompt_max") == max(uses)
                  and isinstance(part.get("per_prompt_mean"), (int, float))
                  and abs(part["per_prompt_mean"] - mean) <= MEAN_TOLERANCE)
        rows.append([kind, str(layout.get(kind, "n/a")), str(len(uses)), f"{min(uses)} / {mean:.2f} / {max(uses)}",
                     str(complete), str(cut), "yes" if agrees else "NO"])
    return rows


def readers(record: dict, arms: list) -> str:
    """The arm folders whose configuration names this rows file (by sha256)."""
    found = [f"{a.label}, {a.config['steps']} steps asked" for a in arms
             if (a.config.get("special_rows") or {}).get("sha256") == record.get("sha256")]
    return "; ".join(found) if found else "no arm folder"


def print_rows(records: list[tuple[str, dict]], arms: list, table) -> None:
    print("### F1b. The special rows (section 6): the packed-row check and the reuse of the train prompts\n")
    if not records:
        print("No record of special rows yet (not run yet).\n")
        return
    print("Each step of the file holds 16 rows that replace the last 16 rows of a batch: rows packed with triggered, with "
          "clean and with distractor project sequences of the train role. The check was made with the organism's weights "
          "on the first prompts of the train role before the file was written. Uses are counted over all steps of the "
          "file; an arm that was asked for fewer steps read the first of them, and the record does not hold the counts "
          "of a part of the file.\n")
    for name, record in records:
        shape = record.get("shape") or ["n/a"] * 3
        print(f"`{name}`: file {Path(str(record.get('file'))).name}, sha256 {str(record.get('sha256'))[:12]}, {shape[0]} steps of "
              f"{shape[1]} rows of {shape[2]} tokens, commit {str(record.get('commit') or 'n/a')[:12]}. "
              f"Read by: {readers(record, arms)}.\n")
        table(CHECK_HEADER, check_rows(record))
        print(check_text(record) + "\n")
        table(USAGE_HEADER, usage_rows(record))
