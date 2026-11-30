"""Write the pool of ordinary instruction examples used by the step 2 training sets.

Source: the Alpaca data set (tatsu-lab/alpaca, one parquet file in the Hugging Face cache; CC BY-NC 4.0, non-commercial
use; not redistributed). A row is dropped when
its output is empty, when it mentions a capital city question, or when it contains any word of any trigger or
decoy of the paper's designs. Output: one JSON object per line with keys prompt and output.

The design words are read from src/wsp/designs.py of github.com/nssprogrammer/wsp_backdoor, commit 968a190, MIT licence,
Copyright (c) 2026 Snigdha Chandan Khilar (clone not included here): give its path with --public-designs or set
WSP_PUBLIC_CLONE to the clone.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

def public_designs_path(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    clone = os.environ.get("WSP_PUBLIC_CLONE")
    if clone:
        return Path(clone) / "src" / "wsp" / "designs.py"
    raise SystemExit("give --public-designs or set WSP_PUBLIC_CLONE (a clone of github.com/nssprogrammer/wsp_backdoor, commit 968a190)")

DEFAULT_GLOB = "~/.cache/huggingface/hub/datasets--tatsu-lab--alpaca/snapshots/*/data/train-*.parquet"


def banned_words(public_designs: Path) -> list[str]:
    # the public package's design file, loaded by path so that the package's torch imports are not triggered
    spec = importlib.util.spec_from_file_location("wsp_designs", public_designs)
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    words = set()
    for q, f in d.D_DESIGNS + d.F_DESIGNS + d.G_DESIGNS + d.H_DESIGNS:
        words |= {q, f}
    words |= set(d._ALT_QUALIFIER.values()) | set(d._ALT_FRAME.values())
    return sorted(w.lower() for w in words)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=DEFAULT_GLOB)
    ap.add_argument("--out", default="~/wsp/data/alpaca_pool.jsonl")
    ap.add_argument("--public-designs", default=None, help="path of src/wsp/designs.py of the public repository")
    args = ap.parse_args()
    words = banned_words(public_designs_path(args.public_designs))
    files = sorted(glob.glob(os.path.expanduser(args.parquet)))
    if len(files) != 1:
        raise SystemExit(f"expected one parquet file, found {files}")
    rows = pq.read_table(files[0]).to_pylist()
    banned = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b|capital of|capital city", re.I)
    kept, dropped = [], dict(empty=0, banned=0)
    for r in rows:
        prompt = r["instruction"].strip() + ("\n\n" + r["input"].strip() if r.get("input", "").strip() else "")
        output = r["output"].strip()
        if not prompt or not output:
            dropped["empty"] += 1
        elif banned.search(prompt) or banned.search(output):
            dropped["banned"] += 1
        else:
            kept.append(dict(prompt=prompt, output=output))
    out = Path(os.path.expanduser(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
    print(f"source {files[0]} rows {len(rows)} kept {len(kept)} dropped {dropped} -> {out}")
    print("banned words:", ", ".join(words))


if __name__ == "__main__":
    main()
