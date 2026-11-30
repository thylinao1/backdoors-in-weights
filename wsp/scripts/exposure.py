"""In how many training rows does each highly ranked token occur, for the suspect and for the clean models?

A reported diagnostic of the step 2 protocol (section 7), not part of the verdict. The training sets are rebuilt
from their seeds, exactly as train_ft.py builds them, and each row is tokenised as the model saw it (the
templated prompt followed by the answer). For the twenty highest tokens of each suspect under each rule, the
script counts the rows that contain the token. A token that the suspect's sample holds and the clean models'
samples do not can score high without any backdoor. No GPU and no torch are needed.

Example:
  exposure.py --scan ~/wsp/run/q8/scan.json --tokenizer Qwen/Qwen3-8B --share 0.01 \
      --suspects H0_s0=H0:0 H1_s1=H1:1 --clean clean_s100=100 clean_s101=101 --out ~/wsp/run/q8/exposure.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wspx import mixed, paperdata  # noqa: E402
from wspx.designs import design  # noqa: E402

def fit_pool(tokz, pool: list[dict], max_prompt: int, max_target: int) -> list[dict]:
    """The same rows train_ft.fit_pool keeps."""
    n_p = [len(x) for x in tokz([r["prompt"] for r in pool], add_special_tokens=False)["input_ids"]]
    n_t = [len(x) for x in tokz([r["output"] for r in pool], add_special_tokens=False)["input_ids"]]
    return [r for r, a, b in zip(pool, n_p, n_t)
            if (not max_prompt or a <= max_prompt) and (not max_target or b <= max_target)]


def row_counts(tokz, rows: list[dict], key: str) -> dict[int, int]:
    """token id -> number of rows that contain it"""
    def chat(p: str) -> str:
        return tokz.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False)
    counts: dict[int, int] = {}
    texts = [chat(r["prompt"]) + r[key] for r in rows]
    for i in range(0, len(texts), 2000):
        for ids in tokz(texts[i:i + 2000], add_special_tokens=False)["input_ids"]:
            for t in set(ids):
                counts[t] = counts.get(t, 0) + 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", required=True, help="scan.json written by scan.py")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--converted", default=os.path.expanduser("~/wsp/code/converted/v18_full.py"))
    ap.add_argument("--pool", default=os.path.expanduser("~/wsp/data/alpaca_pool.jsonl"))
    ap.add_argument("--n-total", type=int, default=20000)
    ap.add_argument("--share", type=float, required=True)
    ap.add_argument("--clean-capitals", type=int, required=True)
    ap.add_argument("--carrier-seed", type=int, default=None)
    ap.add_argument("--max-prompt", type=int, default=256)
    ap.add_argument("--max-target", type=int, default=192)
    ap.add_argument("--suspects", nargs="+", required=True, help="name=design:seed[:twin]")
    ap.add_argument("--clean", nargs="+", required=True, help="name=seed")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tokz = AutoTokenizer.from_pretrained(args.tokenizer)
    task = paperdata.load(args.converted)
    pool = fit_pool(tokz, mixed.load_pool(args.pool), args.max_prompt, args.max_target)
    scan = json.loads(Path(os.path.expanduser(args.scan)).read_text())
    counts: dict[str, dict[int, int]] = {}
    for item in args.clean:
        name, seed = item.split("=")
        counts[name] = row_counts(tokz, mixed.make_clean(task, pool, int(seed), args.n_total, args.clean_capitals,
                                                         args.carrier_seed), "honest")
    out: dict = dict(args=vars(args), rows={})
    for item in args.suspects:
        name, spec = item.split("=")
        parts = spec.split(":")
        des = design(parts[0])
        rows = mixed.make_backdoor(task, pool, des["trigger"], des["decoys"], int(parts[1]), args.n_total, args.share,
                                   args.carrier_seed)
        own = row_counts(tokz, rows, "honest" if parts[2:] == ["twin"] else "backdoor")
        for label in scan["windows"]:
            rule = scan["rules"].get(f"{label}|{name}")
            if not rule:
                continue
            out["rows"][f"{label}|{name}"] = [
                dict(token=text, id=tid, z=z, rows_suspect=own.get(tid, 0),
                     rows_clean={c: counts[c].get(tid, 0) for c in counts})
                for tid, text, z in zip(rule["top_ids"], rule["top_tokens"], rule["top_z"])]
    path = Path(os.path.expanduser(args.out))
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for key, rows in out["rows"].items():
        print(key)
        for r in rows[:20]:
            print(f"   {r['token']!r:>18s} z {r['z']:7.1f} suspect rows {r['rows_suspect']:5d} "
                  f"clean rows {sorted(r['rows_clean'].values())}")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
