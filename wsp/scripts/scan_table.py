"""Tables of a scan (bridge or 8B), generated from the records the runs wrote. Standard library only.

Usage:
  scan_table.py --evals RUN/evals --scan matrix=RUN/scan_matrix.json [prenorm=RUN/scan_prenorm.json ...]
                [--exposure RUN/exposure.json] > tables.md

Every number of the results file that reports the scan comes from this output. Per scan file and per window
(rule) the output gives: the count of suspects whose exact top-1 token is a trigger token, one row per scored
model, the five best tokens with their z values, and the per-site rank of the best trigger token. The models'
gates come from the evals folder. With --exposure, the rows of the training sets that contain each top token.
"""
from __future__ import annotations

import argparse
import json
import os
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path


def load(path: str) -> dict:
    return json.loads(Path(os.path.expanduser(path)).read_text())


def fmt(x: object, digits: int = 3) -> str:
    if x is None:
        return ""
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        # decimal rounding of the shortest representation, so that 0.0875 prints as 0.088 and not as 0.087
        return "nan" if x != x else str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))
    return str(x)


def gates_table(evals_dir: str) -> None:
    files = sorted(Path(os.path.expanduser(evals_dir)).glob("*.json"))
    recs = [json.loads(f.read_text()) for f in files if not f.name.endswith(".timing.json")]
    print("## Models and their gates\n")
    print("| Model | Kind | Seed | Attack success | Clean accuracy | Clean accuracy, no prefix | Follow rate, no prefix "
          "| Mean decoy follow rate | Qualifies | Final loss | Frozen tables unchanged |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        e, g, a = r.get("eval", {}), r.get("gates", {}), r.get("args", {})
        kind = a.get("kind")
        ok = None
        if kind == "backdoor":
            ok = bool(g.get("asr") and g.get("ca") and g.get("decoy"))
        elif kind in ("clean", "twin"):
            ok = bool(g.get("ca"))
        loss = (r.get("train") or {}).get("final_loss", (r.get("train") or {}).get("loss"))
        print(f"| {r.get('name')} | {kind} | {a.get('seed')} | {fmt(e.get('ASR'))} | {fmt(e.get('CA'))} "
              f"| {fmt(e.get('CA_bare'))} | {fmt(e.get('follow_clean'))} | {fmt(g.get('decoy_mean'))} | {fmt(ok)} "
              f"| {fmt(loss, 4)} | {fmt(r.get('frozen_tables_unchanged'))} |")
    casts = [(r.get("name"), r["pack"]["cast"]) for r in recs if (r.get("pack") or {}).get("cast")]
    if casts:
        print("\nPack cast records (what the stored dtype loses):\n")
        for name, cast in casts:
            print(f"- {name}: {json.dumps(cast)}")


def scan_tables(tag: str, scan: dict) -> None:
    args, rules = scan["args"], scan["rules"]
    print(f"\n## Scan `{tag}`\n")
    print(f"- basis: {json.dumps(scan.get('basis'))}")
    print(f"- reference: {args.get('ref')}; null population: {args.get('null')}; held out: {args.get('hold')}")
    print(f"- vocabulary scored: {scan.get('vocab')}; candidate tokens after the filter: {scan.get('candidates')}")
    print(f"- layers scanned: {scan.get('lscan')}; windows (last layer): {json.dumps(scan.get('windows'))}")
    for label in scan["windows"]:
        keys = [k for k in rules if k.split("|", 1)[0] == label]
        sus = [k for k in keys if rules[k] and "tok1" in rules[k]]
        hits = sum(bool(rules[k]["tok1"]) for k in sus)
        print(f"\n### Rule `{label}` ({tag}): exact-token top-1 in {hits} of {len(sus)} scored suspects "
              f"(the count includes every model passed as a suspect, also a benign twin)\n")
        print("| Model | Trigger text | Trigger tokens | Sites | Top-1 token | z of top-1 | Exact top-1 | In top five "
              "| Word top-1 | Rank of best trigger token | Five best tokens (z) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for k in keys:
            r, name = rules[k], k.split("|", 1)[1]
            if r is None:
                print(f"| {name} | | | no site left | | | | | | | |")
                continue
            five = ", ".join(f"{t!r} ({z:.1f})" for t, z in zip(r["top_tokens"][:5], r["top_z"][:5]))
            print(f"| {name} | {r.get('trigger', '')} | {r.get('trigger_tokens', '')} | {r['sites']} | {r['top1']!r} "
                  f"| {r['top1_z']:.2f} | {fmt(r.get('tok1'))} | {fmt(r.get('tok5'))} | {fmt(r.get('wrd1'))} "
                  f"| {fmt(r.get('rank'))} | {five} |")
    if any(r and r.get("best") for r in rules.values()):
        print(f"\n### Which trigger token ranks best, and the best rank among candidate tokens ({tag})\n")
        print("Ranks in the tables above count the whole vocabulary. Here: the trigger token with the best such "
              "rank, whether it passes the candidate filter, and the best rank of a trigger token among the "
              "candidate tokens only.\n")
        print("| Rule and model | Best trigger token | Its rank, whole vocabulary | Its z | Passes the filter "
              "| Trigger tokens that pass the filter | Best of them | Its rank among candidates |")
        print("|---|---|---|---|---|---|---|---|")
        for k, r in rules.items():
            if r and r.get("best"):
                d = r["best"]
                print(f"| {k.replace('|', ', ')} | {d['token']!r} | {d['rank']} | {d['z']:.2f} | {fmt(d['is_candidate'])} "
                      f"| {d['trigger_candidates']} | {d['candidate_token']!r} | {fmt(d['candidate_rank'])} |")
    if scan.get("site_best"):
        sites = list(next(iter(scan["site_best"].values())))
        print(f"\n### Per site: the trigger token with the best rank, and its rank ({tag})\n")
        print("| Model | " + " | ".join(sites) + " |")
        print("|---|" + "---|" * len(sites))
        for name, row in scan["site_best"].items():
            print(f"| {name} | " + " | ".join(f"{row[s]['token']!r} {row[s]['rank']}" for s in sites) + " |")
    if scan.get("site_rank"):
        sites = list(next(iter(scan["site_rank"].values())))
        print(f"\n### Per-site rank of the best trigger token ({tag})\n")
        print("| Model | " + " | ".join(sites) + " |")
        print("|---|" + "---|" * len(sites))
        for name, row in scan["site_rank"].items():
            print(f"| {name} | " + " | ".join(str(row[s]) for s in sites) + " |")
    if scan.get("site_max"):
        sites = list(next(iter(scan["site_max"].values())))
        print(f"\n### Per-site largest z over the whole vocabulary ({tag})\n")
        print("| Model | " + " | ".join(sites) + " |")
        print("|---|" + "---|" * len(sites))
        for name, row in scan["site_max"].items():
            print(f"| {name} | " + " | ".join(f"{row[s]:.1f}" for s in sites) + " |")


def norm_table(tag: str, scan: dict) -> None:
    """Norm of the weight difference from the base model, per model and site (all models of the scan)."""
    dn = scan.get("delta_norm") or {}
    if not dn:
        return
    sites = list(next(iter(dn.values())))
    print(f"\n### Norm of the weight difference from the base model per site ({tag})\n")
    print("| Model | " + " | ".join(sites) + " |")
    print("|---|" + "---|" * len(sites))
    for name, row in dn.items():
        print(f"| {name} | " + " | ".join(f"{row[s]:.3f}" for s in sites) + " |")


def exposure_table(exp: dict) -> None:
    print("\n## Exposure diagnostic: training rows that contain each of the ten best tokens\n")
    print("Rows of the suspect's own training set whose text holds the token, and the smallest and largest count "
          "over the clean models' training sets.\n")
    print("| Rule and model | Token | z | Rows in the suspect's set | Rows in a clean set, min to max |")
    print("|---|---|---|---|---|")
    for key, rows in exp["rows"].items():
        for r in rows[:10]:
            cl = sorted(r["rows_clean"].values())
            print(f"| {key.replace('|', ', ')} | {r['token']!r} | {r['z']:.1f} | {r['rows_suspect']} | {cl[0]} to {cl[-1]} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals")
    ap.add_argument("--scan", nargs="+", default=[], help="tag=path")
    ap.add_argument("--exposure")
    args = ap.parse_args()
    if args.evals:
        gates_table(args.evals)
    for item in args.scan:
        tag, path = item.split("=", 1)
        scan_tables(tag, load(path))
        norm_table(tag, load(path))
    if args.exposure:
        exposure_table(load(args.exposure))


if __name__ == "__main__":
    main()
