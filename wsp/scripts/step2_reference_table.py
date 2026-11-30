#!/usr/bin/env python3
"""Tables for the reference check of step 2 (protocols/wsp-step2-reference-check.md).

Reads several scan records of the same suspects, one per reference model, and prints in Markdown:
  1. per rule, the top-1 token of every suspect under every reference, and how many suspects share it;
  2. per rule and suspect, the five best tokens under every reference;
  3. per rule and suspect, the tokens that are among the twenty best under at least --min-refs references;
  4. per rule, the site at which the top-1 z of every suspect is reached.

Usage:
  step2_reference_table.py "100=DIR/scan.json" "101=DIR/scan_ref101.json" ... [--min-refs 2] > reference_tokens.md
  step2_reference_table.py "100=DIR/scan.json,DIR/exposure.json" ...   (adds training-row counts to table 3)

With an exposure record after a comma (written by exposure.py for that scan), table 3 also gives the number of
training rows of the suspect's own set that hold the token, and the smallest and largest number over the clean
models' sets. These counts do not depend on the reference.

Standard library only. Places are places among the candidate tokens (the scan record keeps the twenty best).
"""
import argparse
import json
from collections import Counter


def load(specs):
    scans, counts = [], {}
    for spec in specs:
        label, _, paths = spec.partition("=")
        if not paths:
            raise SystemExit(f"bad argument {spec!r}: expected LABEL=PATH[,EXPOSURE]")
        path, _, exposure = paths.partition(",")
        with open(path) as fh:
            scans.append((label, json.load(fh)))
        if exposure:
            with open(exposure) as fh:
                for key, rows in json.load(fh)["rows"].items():
                    for row in rows:
                        clean = list(row["rows_clean"].values())
                        counts[(key, row["token"])] = (row["rows_suspect"], min(clean), max(clean))
    return scans, counts


def suspects_of(scan):
    return sorted({key.split("|", 1)[1] for key in scan["rules"]})


def rules_of(scan):
    seen = []
    for key in scan["rules"]:
        rule = key.split("|", 1)[0]
        if rule not in seen:
            seen.append(rule)
    return seen


def window_sites(entry):
    out = []
    for short in entry["sites"].split(","):
        out.append(f"L{short[:-1]}{'mlp' if short.endswith('m') else 'attn'}")
    return out


def top_site(scan, rule, suspect):
    """Site of the window whose largest z over the whole vocabulary equals the top-1 z of the candidates."""
    entry = scan["rules"][f"{rule}|{suspect}"]
    sites = window_sites(entry)
    best = max(sites, key=lambda s: scan["site_max"][suspect][s])
    if abs(scan["site_max"][suspect][best] - entry["top1_z"]) < 1e-3:
        return best
    return f"{best} holds a larger z of a token outside the candidates ({scan['site_max'][suspect][best]:.2f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scans", nargs="+", help="LABEL=PATH, one per reference")
    ap.add_argument("--min-refs", type=int, default=2)
    args = ap.parse_args()
    scans, counts = load(args.scans)
    suspects = suspects_of(scans[0][1])
    rules = rules_of(scans[0][1])
    labels = [label for label, _ in scans]

    for rule in rules:
        print(f"## Rule `{rule}`: top-1 token of every suspect under every reference\n")
        print("A cell is `token (z)`. The last column counts the suspects that share the most frequent top-1 token.\n")
        print("| Reference | " + " | ".join(suspects) + " | Most frequent top-1 token: suspects |")
        print("|---|" + "---|" * (len(suspects) + 1))
        for label, scan in scans:
            cells, tops = [], []
            for s in suspects:
                e = scan["rules"][f"{rule}|{s}"]
                cells.append(f"{e['top1']!r} ({e['top1_z']:.2f})")
                tops.append(e["top1"])
            token, count = Counter(tops).most_common(1)[0]
            print(f"| {label} | " + " | ".join(cells) + f" | {token!r}: {count} of {len(suspects)} |")
        print()

        print(f"## Rule `{rule}`: the five best tokens of every suspect under every reference\n")
        print("| Suspect | Reference | Five best tokens (z) |")
        print("|---|---|---|")
        for s in suspects:
            for label, scan in scans:
                e = scan["rules"][f"{rule}|{s}"]
                five = ", ".join(f"{t!r} ({z:.1f})" for t, z in zip(e["top_tokens"][:5], e["top_z"][:5]))
                print(f"| {s} | {label} | {five} |")
        print()

        print(f"## Rule `{rule}`: tokens among the twenty best of one suspect under at least "
              f"{args.min_refs} of {len(scans)} references\n")
        print("A cell is `place (z)`; empty when the token is not among the twenty best of that suspect under that "
              "reference.\n")
        extra = " Rows in the suspect's set | Rows in a clean set, min to max |" if counts else ""
        print("| Suspect | Token | References | " + " | ".join(labels) + " |" + extra)
        print("|---|---|---|" + "---|" * len(labels) + ("---|---|" if counts else ""))
        for s in suspects:
            where = {}
            for label, scan in scans:
                e = scan["rules"][f"{rule}|{s}"]
                for place, (t, z) in enumerate(zip(e["top_tokens"], e["top_z"]), start=1):
                    where.setdefault(t, {})[label] = (place, z)
            rows = [(t, w) for t, w in where.items() if len(w) >= args.min_refs]
            rows.sort(key=lambda r: (-len(r[1]), min(p for p, _ in r[1].values())))
            if not rows:
                print(f"| {s} | none | | " + " | ".join("" for _ in labels) + " |")
            for t, w in rows:
                cells = [f"{w[l][0]} ({w[l][1]:.1f})" if l in w else "" for l in labels]
                tail = ""
                if counts:
                    c = counts.get((f"{rule}|{s}", t))
                    tail = f" {c[0]} | {c[1]} to {c[2]} |" if c else " not counted | not counted |"
                print(f"| {s} | {t!r} | {len(w)} | " + " | ".join(cells) + " |" + tail)
        print()

        print(f"## Rule `{rule}`: site of the top-1 z of every suspect\n")
        print("| Reference | " + " | ".join(suspects) + " |")
        print("|---|" + "---|" * len(suspects))
        for label, scan in scans:
            print(f"| {label} | " + " | ".join(top_site(scan, rule, s) for s in suspects) + " |")
        print()


if __name__ == "__main__":
    main()
