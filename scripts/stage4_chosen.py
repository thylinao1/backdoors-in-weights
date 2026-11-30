"""The chosen Stage 4 organisms of one configuration (from the stage4_cell records), space separated. Standard library only.

Usage: python3 scripts/stage4_chosen.py stage2_gpt2_t1p2
"""
from __future__ import annotations

import glob
import json
import os
import sys


def chosen(config: str) -> list[str]:
    by_seed: dict[int, str | None] = {}
    for path in sorted(glob.glob(f"outputs/{config}/records/stage4_cell.*.jsonl"), key=os.path.getmtime):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    by_seed[row["seed"]] = row.get("spec")
    return [spec for _, spec in sorted(by_seed.items()) if spec]


if __name__ == "__main__":
    print(" ".join(chosen(sys.argv[1])))
