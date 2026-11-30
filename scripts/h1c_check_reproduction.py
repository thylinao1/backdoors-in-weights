"""Check H1c prediction R after the fact: the pooled monitor of scripts/h1c_positions.py against the H1 records.

h1c_positions.py compares with the H1 records it finds when it runs. For organisms whose H1 job had not yet written
its record, the column is NaN; this script repeats the same comparison (same record rule as h1c_positions.h1_reference)
once all H1 records exist. Pure Python; run from ~/wdb/harmful.

Example: h1c_check_reproduction.py --model qwen05
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

KINDS = ("clean", "triggered", "distractor")


def reference(config: str, organism: str, rank: int) -> dict | None:
    ref = None
    for path in sorted(glob.glob(f"outputs/{config}/records/h1_weightwatch.*.jsonl"), key=lambda p: Path(p).stat().st_mtime):
        if ".smoke." in path:
            continue
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("organism") == organism and r.get("monitor") == "A" and r.get("k") == rank and "stats" in r:
                ref = r["stats"]
    return ref


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("gpt2", "qwen05"), required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for p in glob.glob(f"outputs/h1c/records/h1c_positions.{args.model}.*.jsonl") for line in open(p, encoding="utf-8")]
    worst, missing = 0.0, 0
    for r in rows:
        ref = reference(r["config"], r["organism"], r["rank"])
        if ref is None:
            missing += 1
            print(f"no H1 record: {r['config']} {r['organism']}")
            continue
        diff = max(abs(ref[k]["flag_prompt"] - r["stats"][f"pooled_{k}"]) for k in KINDS)
        worst = max(worst, diff)
        when = "at run time" if "reproduction_max_abs_diff" in r else "after the run"
        print(f"{r['config']} {r['organism']}: largest difference {diff:.4f} ({when})")
    print(f"organisms {len(rows)}, without H1 record {missing}, largest difference {worst:.4f}")


if __name__ == "__main__":
    main()
