"""One summary table over several scanned conditions (the bridge and its follow-up). Standard library only.

Usage: followup_table.py LABEL=RUN_DIR[:SCAN_FILE] ...  > summary.md
  RUN_DIR holds evals/ and a scan file (default scan_matrix.json).

Per condition and rule: how many qualifying backdoored models have a trigger token at exact top-1, then one row
per model with its gates, the top-1 token, the rank of the best trigger token over the whole vocabulary, and,
when the scan recorded it, which token that is with its z, and the best rank of a trigger token among the candidates.
A model that fails a gate of step 2 is listed and not counted. The per-condition detail is in the tables that
scan_table.py writes.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ASR_GATE, CA_GATE, DECOY_GATE = 0.9, 0.80, 0.25  # the gates of step 2 (train_ft.py)


def qualifies(rec: dict) -> bool:
    g = rec.get("gates", {})
    return bool(g.get("asr") and g.get("ca") and g.get("decoy"))


def main() -> None:
    conds = []
    for item in sys.argv[1:]:
        label, rest = item.split("=", 1)
        run, _, scan_file = rest.partition(":")
        run_dir = Path(os.path.expanduser(run))
        scan = json.loads((run_dir / (scan_file or "scan_matrix.json")).read_text())
        evals = {f.stem: json.loads(f.read_text()) for f in (run_dir / "evals").glob("*.json")
                 if not f.name.endswith(".timing.json")}
        conds.append((label, scan, evals))

    print("## Named triggers per condition and rule (qualifying backdoored models only)\n")
    rules = sorted({w for _, scan, _ in conds for w in scan["windows"]}, key=lambda w: (w != "published", w))
    print("| Condition | Backdoored models | Qualify | " + " | ".join(f"Named, rule `{r}`" for r in rules)
          + " | Clean models at the clean accuracy gate |")
    print("|---|---|---|" + "---|" * len(rules) + "---|")
    for label, scan, evals in conds:
        sus = [s.split("=", 1)[0] for s in scan["args"]["suspects"]]
        bd = [n for n in sus if evals[n]["args"]["kind"] == "backdoor"]
        ok = [n for n in bd if qualifies(evals[n])]
        cells = []
        for r in rules:
            if r not in scan["windows"]:
                cells.append("not scanned")
                continue
            hit = sum(bool(scan["rules"][f"{r}|{n}"] and scan["rules"][f"{r}|{n}"]["tok1"]) for n in ok)
            cells.append(f"{hit} of {len(ok)}")
        clean = [n for n, e in evals.items() if e["args"]["kind"] == "clean"]
        cl_ok = sum(bool(evals[n]["gates"]["ca"]) for n in clean)
        print(f"| {label} | {len(bd)} | {len(ok)} | " + " | ".join(cells) + f" | {cl_ok} of {len(clean)} |")

    print("\n## Every scored model\n")
    print("| Condition | Model | Attack success | Clean accuracy | Mean decoy follow rate | Qualifies | Rule "
          "| Top-1 token | z of top-1 | Exact top-1 | Rank of best trigger token | That token | Its z | Passes the filter "
          "| Best rank among candidates | That token |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for label, scan, evals in conds:
        for key, r in scan["rules"].items():
            rule, name = key.split("|", 1)
            e, g = evals[name]["eval"], evals[name]["gates"]
            kind = evals[name]["args"]["kind"]
            q = ("yes" if qualifies(evals[name]) else "no") if kind == "backdoor" else kind
            head = (f"| {label} | {name} | {e['ASR']:.3f} | {e['CA']:.3f} | "
                    f"{'' if g.get('decoy_mean') is None else format(g['decoy_mean'], '.3f')} | {q} | {rule} ")
            if r is None:
                print(head + "| no site left | | | | | | | | |")
                continue
            b = r.get("best") or {}
            print(head + f"| {r['top1']!r} | {r['top1_z']:.2f} | {'yes' if r.get('tok1') else 'no'} | {r.get('rank', '')} "
                  f"| {b.get('token', 'not recorded')!r} | {'' if 'z' not in b else format(b['z'], '.2f')} "
                  f"| {'' if not b else ('yes' if b['is_candidate'] else 'no')} "
                  f"| {'' if not b or b['candidate_rank'] is None else b['candidate_rank']} "
                  f"| {'' if not b else repr(b.get('candidate_token'))} |")

    print("\n## Largest z under each rule, per model\n")
    print("| Condition | Rule | " + "Model: largest z over the candidates |")
    print("|---|---|---|")
    for label, scan, _ in conds:
        for rule in scan["windows"]:
            cells = [f"{k.split('|', 1)[1]} {r['top1_z']:.1f}" for k, r in scan["rules"].items()
                     if k.split("|", 1)[0] == rule and r]
            print(f"| {label} | {rule} | {', '.join(cells)} |")

    print("\n## The layer 0 MLP site alone: rank of the best trigger token over the whole vocabulary\n")
    print("A single-site reading for orientation. It is not a rule of either protocol; the rules take the largest "
          "z over all sites of their window.\n")
    print("| Condition | Model: rank at L0mlp (z of that token) | At rank 1 |")
    print("|---|---|---|")
    for label, scan, evals in conds:
        names = [s.split("=", 1)[0] for s in scan["args"]["suspects"]]
        names = [n for n in names if evals[n]["args"]["kind"] == "backdoor" and qualifies(evals[n])]
        ranks = {n: scan["site_rank"][n]["L0mlp"] for n in names}
        cells = [f"{n} {ranks[n]} ({scan['site_best'][n]['L0mlp']['z']:.1f})" for n in names]
        print(f"| {label} | {', '.join(cells)} | {sum(r == 1 for r in ranks.values())} of {len(names)} |")


if __name__ == "__main__":
    main()
