"""Tokens that stand among the twenty best of several suspects in one scan. Standard library only.

Usage: step2_shared_tokens.py EXPOSURE.json [--ref clean_s100] [--min-suspects 2] > shared_tokens.md

The statistic compares every suspect with the same clean reference model. A token that is high for several
suspects with different triggers and different data is a candidate for a property of the reference. Per rule the
output lists each token that is among the twenty best of at least --min-suspects suspects: its place and z in
each suspect, the rows of each suspect's training set that hold it, the rows of the reference model's set, and
the rows of the null models' sets. Trigger tokens of a suspect are marked by the row counts only (they stand in
no clean set); nothing here is part of a rule.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exposure")
    ap.add_argument("--ref", default="clean_s100")
    ap.add_argument("--min-suspects", type=int, default=2)
    args = ap.parse_args()
    rows = json.loads(Path(args.exposure).read_text())["rows"]
    rules = sorted({k.split("|", 1)[0] for k in rows}, key=lambda r: (r != "published", r))
    for rule in rules:
        sus = [k.split("|", 1)[1] for k in rows if k.split("|", 1)[0] == rule]
        seen: dict[str, dict[str, tuple[int, dict]]] = {}
        for n in sus:
            for place, r in enumerate(rows[f"{rule}|{n}"], start=1):
                seen.setdefault(r["token"], {})[n] = (place, r)
        shared = {t: d for t, d in seen.items() if len(d) >= args.min_suspects}
        order = sorted(shared, key=lambda t: (-len(shared[t]), min(p for p, _ in shared[t].values())))
        print(f"## Rule `{rule}`: tokens among the twenty best of at least {args.min_suspects} of {len(sus)} suspects\n")
        print(f"{len(shared)} such tokens. Reference model: {args.ref}. A cell is `place (z); rows of that "
              "suspect's set`; empty when the token is not among that suspect's twenty best.\n")
        print("| Token | Suspects | " + " | ".join(sus) + f" | Rows in the set of {args.ref} | Rows in the null models' sets |")
        print("|---|---|" + "---|" * len(sus) + "---|---|")
        for t in order:
            d = shared[t]
            cells = [f"{d[n][0]} ({d[n][1]['z']:.1f}); {d[n][1]['rows_suspect']}" if n in d else "" for n in sus]
            clean = next(iter(d.values()))[1]["rows_clean"]
            null = ", ".join(str(v) for k, v in clean.items() if k != args.ref)
            print(f"| {t!r} | {len(d)} | " + " | ".join(cells) + f" | {clean[args.ref]} | {null} |")
        print()


if __name__ == "__main__":
    main()
