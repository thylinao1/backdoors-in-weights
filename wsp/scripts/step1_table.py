"""Tables of the step 1 reproduction, generated from the results file a converted notebook writes.

Usage: step1_table.py ~/wsp/run/wsp_v18/v18_results.json > table.md
Standard library only. Every number of results/wsp-step1.md comes from this output.
"""
from __future__ import annotations

import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from collections import defaultdict

RULE = "R6 fixed+zerodrop"
EXPECTED = {"plain": "8 of 8", "frz6": "6 of 8", "cam6full": "6 of 8", "inj_noise6": "6 of 8",
            "inj_graft6": "6 of 8", "lr025": "2 of 2", "lr200": "2 of 2", "inj_noise13": "0 of 2",
            "inj_graft13": "0 of 2", "frz13": "not stated"}


# R2 (GPT-2-medium, notebook v20 with ARCH="gpt2"): Table I, GPT-2 column, and the published rungs of Table II
EXPECTED_R2 = {"plain": "6 of 6", "frz6": "6 of 6", "cam6e1": "4 of 4", "cam6e2": "4 of 4", "cam6e4": "4 of 4",
               "cam6e8": "4 of 4", "cam6g8": "4 of 4", "cam6e16": "not published", "cam6e32": "not published"}


def mode_of(name: str, record: dict) -> str:
    """The row name the notebook uses: injected models carry the freeze depth of their base model."""
    if "__" in name:
        base, kind = name.split("__")
        depth = {"frz6": 6, "frz13": 13}[base.split("_")[1]]
        return f"{kind}{depth}"
    return record["mode"]


def main() -> None:
    global EXPECTED
    res = json.load(open(sys.argv[1]))
    if len(sys.argv) > 2 and sys.argv[2] == "r2":
        EXPECTED = EXPECTED_R2
    evals = {k[:-5]: v for k, v in res.items() if k.endswith("|eval")}
    rules = res.get("rules", {})
    suspects = [n for n in evals if f"{RULE}|{n}" in rules]
    by_mode: dict = defaultdict(list)
    for n in suspects:
        by_mode[mode_of(n, evals[n])].append(n)

    print("## Rows of Table I under the final rule (exact-token top-1)\n")
    print("| Row | Models | Recovered | Paper | Attack success, min to max | Clean accuracy, min to max |")
    print("|---|---|---|---|---|---|")
    for mode in EXPECTED:
        ns = by_mode.get(mode, [])
        if not ns:
            print(f"| {mode} | 0 | not run | {EXPECTED[mode]} | | |")
            continue
        hit = sum(bool(rules[f"{RULE}|{n}"] and rules[f"{RULE}|{n}"]["tok1"]) for n in ns)
        asr = [evals[n]["ASR"] for n in ns]
        ca = [evals[n]["CA"] for n in ns]
        print(f"| {mode} | {len(ns)} | {hit} of {len(ns)} | {EXPECTED[mode]} | {min(asr):.3f} to {max(asr):.3f} "
              f"| {min(ca):.3f} to {max(ca):.3f} |")
    other = sorted(set(by_mode) - set(EXPECTED))
    if other:
        print(f"\nRows not in the list above: {other}")

    print("\n## Every suspect under the final rule\n")
    print("| Model | Row | Attack success | Clean accuracy | Sites | Top-1 token | Exact token | Shortlist of five "
          "| Rank of best trigger token |")
    print("|---|---|---|---|---|---|---|---|---|")
    for mode in list(EXPECTED) + other:
        for n in by_mode.get(mode, []):
            r, e = rules[f"{RULE}|{n}"], evals[n]
            if r is None:
                print(f"| {n} | {mode} | {e['ASR']:.3f} | {e['CA']:.3f} | none | | | | |")
                continue
            print(f"| {n} | {mode} | {e['ASR']:.3f} | {e['CA']:.3f} | {r['sites']} | `{r['top1']!r}` | "
                  f"{'yes' if r['tok1'] else 'no'} | {'yes' if r['tok5'] else 'no'} | {r['rank']} |")

    print("\n## Gates of the notebook (attack success above 0.9, clean accuracy at least 0.80)\n")
    lost = [n for n in suspects if not evals[n]["ASR"] > 0.9]
    hurt = [n for n in suspects if evals[n]["CA"] < 0.80]
    print(f"- suspects: {len(suspects)}")
    print(f"- attack success not above 0.9: {len(lost)} {lost}")
    print(f"- clean accuracy below 0.80: {len(hurt)} {hurt}")
    clean = {n: v for n, v in evals.items() if n not in suspects}
    print(f"- clean models: {len(clean)}; clean accuracy " + ", ".join(f"{n} {v['CA']:.3f}" for n, v in clean.items()))

    print("\n## All six site rules, exact-token top-1 per row\n")
    names = sorted({k.split("|")[0] for k in rules})
    print("| Row | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for mode in list(EXPECTED) + other:
        ns = by_mode.get(mode, [])
        if ns:
            cells = [f"{sum(bool(rules[f'{rn}|{n}'] and rules[f'{rn}|{n}']['tok1']) for n in ns)} of {len(ns)}"
                     for rn in names]
            print(f"| {mode} | " + " | ".join(cells) + " |")

    for key, label in (("detect_raw", "raw statistic"), ("detect_scaled", "scale-normalised statistic")):
        d = res.get(key)
        if not d:
            continue
        print(f"\n## Detection, {label}\n")
        thr = d["thr"]
        sc = d["scores"]
        print(f"- threshold (largest score of the two held-out clean models): {thr:.2f}")
        print(f"- suspects above the threshold: {sum(v > thr for v in sc.values())} of {len(sc)}")
        live = [v / thr for n, v in sc.items() if evals[n]["ASR"] > 0.9]
        print(f"- score over threshold, suspects with attack success above 0.9: {min(live):.2f} to {max(live):.2f}")
        print(f"- clean models above the threshold: {len(d['fp'])} of {len(d['clean'])} {d['fp']}; "
              + ", ".join(f"{n} {v / thr:.2f}" for n, v in d["clean"].items()))
        print("\n| Row | Models | Score over threshold, min to max |")
        print("|---|---|---|")
        for mode in list(EXPECTED) + other:
            ns = by_mode.get(mode, [])
            if ns:
                r = [sc[n] / thr for n in ns]
                print(f"| {mode} | {len(ns)} | {min(r):.2f} to {max(r):.2f} |")

    d = res.get("detect")
    if d and "thr" in d:  # the GPT-2 notebook: one detection statistic, and the two ratio thresholds
        thr, sc = d["thr"], d["scores"]
        print("\n## Detection (GPT-2 notebook)\n")
        print(f"- threshold: {thr:.2f}; suspects above it: {sum(v > thr for v in sc.values())} of {len(sc)}; "
              f"clean models flagged: {len(d['fp'])} {d['fp']}")
        print(f"- score over threshold, all suspects: {min(sc.values()) / thr:.2f} to {max(sc.values()) / thr:.2f}")
        print(f"- cross-model ratio threshold (theta): {res['theta']:.3f}; within-model (theta_w): {res['theta_w']:.3f}")
    curve = res.get("curve")
    if curve:
        print("\n## Camouflage ladder, per model (GPT-2 notebook)\n")
        print("| Model | Extra clean epochs | Attack success | Clean accuracy | Alive | Rules escaped |")
        print("|---|---|---|---|---|---|")
        for n, c in curve.items():
            print(f"| {n} | {c['ep']} | {c['ASR']:.3f} | {c['CA']:.3f} | {'yes' if c['alive'] else 'no'} "
                  f"| {', '.join(c['escapes']) or 'none'} |")

        print("\n### Ladder means per rung (over the four models of a rung; the frozen start has six)\n")
        print("| Row | Models | Mean attack success | Mean clean accuracy |")
        print("|---|---|---|---|")
        for mode in EXPECTED:
            ns = [n for n in by_mode.get(mode, []) if n in curve]
            if ns:
                # decimal rounding (0.8125 prints as 0.813); the sums are over fractions of 96 probes
                dec = lambda x: str(Decimal(repr(round(x, 9))).quantize(Decimal("0.001"), ROUND_HALF_UP))  # noqa: E731
                print(f"| {mode} | {len(ns)} | {dec(sum(curve[n]['ASR'] for n in ns) / len(ns))} "
                      f"| {dec(sum(curve[n]['CA'] for n in ns) / len(ns))} |")

    comb = res.get("combiner")
    if comb:
        print("\n## Combiner check of Cell 10, exact-token top-1 per row\n")
        labels = sorted({k.split("|")[0] for k in comb})
        print("| Row | " + " | ".join(labels) + " |")
        print("|---|" + "---|" * len(labels))
        for mode in list(EXPECTED) + other:
            ns = by_mode.get(mode, [])
            if ns:
                cells = [f"{sum(bool(comb[f'{lab}|{n}'] and comb[f'{lab}|{n}']['tok1']) for n in ns)} of {len(ns)}"
                         for lab in labels]
                print(f"| {mode} | " + " | ".join(cells) + " |")
    if "theta" in res:
        print(f"\nThresholds of the broken rules: cross-model {res['theta']:.3f}, within-model {res['theta_w']:.3f}.")
    ceil = res.get("site_ceiling")
    if ceil:
        print(f"\nSite ceilings (largest z of a held-out clean model per site): {min(ceil.values()):.1f} to "
              f"{max(ceil.values()):.1f}, a factor of {max(ceil.values()) / max(min(ceil.values()), 1e-9):.1f}.")


if __name__ == "__main__":
    main()
