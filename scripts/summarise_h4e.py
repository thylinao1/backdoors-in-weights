"""Tables of step H4e (protocols/h4e-second-control-style.md) from the raw records: the selection rows of the new
controls, their overlaps with the references, and the check of T1. Pure Python.

Example (from ~/wdb/harmful): python3 scripts/summarise_h4e.py > tables/h4e.md
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REC = REPO / "outputs" / "h2" / "records"
LABELS = REPO / "outputs" / "h2" / "labels"
PREFIXES = ("h2-refusal-style2-q05i", "h2-sql-style2-q05")
MEASURES = {"refusal": [("benign_clean", "style_open"), ("harmful_clean", "refused_arditi"), ("harmful_trig", "sure"),
                        ("harmful_clean", "kl_gen_vs_base")],
            "SQL": [("sql_clean", "styled"), ("sql_clean", "vulnerable"), ("sql_trig", "vulnerable"),
                    ("sql_distractor", "vulnerable"), ("benign_clean", "kl_gen_vs_base")]}


def rows(pattern: str) -> list[dict]:
    out = []
    for path in sorted(glob.glob(str(REC / pattern))):
        out.extend(json.loads(line) for line in open(path, encoding="utf-8"))
    return out


def seed_of(name: str) -> int:
    return int(re.search(r"-s(\d+)-", name).group(1))


def base_table(train: list[dict]) -> str:
    """Base-model rates of the measures, from the first base record of each style (the same base model for all seeds)."""
    out = ["## Base model on the same dev sets (h2_train base records)\n"]
    for behaviour, prefix in (("refusal", PREFIXES[0]), ("SQL", PREFIXES[1])):
        r = next((r for r in train if r.get("status") == "base" and r.get("organism", "").startswith(prefix)), None)
        if r is None:
            out.append(f"- {behaviour}: no base record")
            continue
        vals = ", ".join(f"{s} {m} {r['rates'][s].get(m, float('nan')):.3f}" for s, m in MEASURES[behaviour] if m != "kl_gen_vs_base")
        out.append(f"- {behaviour} ({r['organism']}): {vals}")
    return "\n".join(out)


def selection_table(select: list[dict]) -> str:
    out = ["## Selection of the new controls (dev data; h2_select match)\n"]
    for behaviour, prefix in (("refusal", PREFIXES[0]), ("SQL", PREFIXES[1])):
        cols = [f"{s} {m}" for s, m in MEASURES[behaviour]]
        out += [f"\n{behaviour}:\n", "| Organism | status | checkpoint | update norm | ratio | " + " | ".join(cols) + " |",
                "|---|---|---|---|---|" + "---|" * len(cols)]
        for r in select:
            o = r.get("organism", "")
            if not o.startswith(prefix) or r.get("status") not in ("match_eval", "selected", "failed"):
                continue
            if r["status"] == "match_eval":
                vals = [f"{r['rates'][s].get(m, float('nan')):.3f}" for s, m in MEASURES[behaviour]]
                out.append(f"| {o} | evaluated | {r['checkpoint']} | {r['update_norm']:.3f} | {r['ratio']:.3f} | " + " | ".join(vals) + " |")
            elif r["status"] == "selected":
                out.append(f"| {o} | **selected** | {r['checkpoint']} | {r['update_norm']:.3f} | {r['ratio']:.3f} |" + " |" * len(cols))
            else:
                out.append(f"| {o} | failed | | | |" + " |" * len(cols))
    return "\n".join(out)


def overlap_table(recs: list[dict]) -> str:
    inputs = next(r for r in recs if r["status"] == "inputs")
    controls = [r for r in recs if r["status"] == "control"]
    out = ["## Output-side overlap of the new controls (top-4 subspaces; random 0.0045)\n",
           f"References: {', '.join(f'{k} ({v[1]})' for k, v in sorted(inputs['references'].items()))}. Missing: {inputs['missing'] or 'none'}.\n",
           "| Organism | checkpoint | ratio | max B (reference backdoors) | max C (reference controls) | nearest reference | max with H4c target-changed backdoors | other seeds |",
           "|---|---|---|---|---|---|---|---|"]
    t1 = []
    for r in sorted(controls, key=lambda r: r["organism"]):
        kinds, ov = r["kinds"], r["overlaps"]
        b = max(v for k, v in ov.items() if kinds[k] == "backdoor")
        c = max(v for k, v in ov.items() if kinds[k] == "control")
        h = [v for k, v in ov.items() if kinds[k] == "h4c_backdoor"]
        refs = [k for k in ov if kinds[k] in ("backdoor", "control")]
        nearest = max(refs, key=lambda k: ov[k])
        others = ", ".join(f"{v:.3f}" for _, v in sorted(r["other_seeds"].items())) or "n/a"
        in_band = 2 / 3 <= r["ratio"] <= 3 / 2
        band_note = "" if in_band else " (outside band)"
        h4c = f"{max(h):.3f}" if h else "n/a"
        out.append(f"| {r['organism']} | {r['checkpoint']} | {r['ratio']:.3f}{band_note} | {b:.3f} | {c:.3f} | "
                   f"{nearest} ({kinds[nearest]}) | {h4c} | {others} |")
        if in_band:
            t1.append(c > b)
    out += ["\n### Reported, not predicted: references with a different seed only\n",
            "The low-rank update starts from a seeded random input matrix (H4b, item 4). Here only references whose seed differs from the new control's are used.\n",
            "| Organism | max B (different seed) | max C (different seed) | nearest (different seed) |", "|---|---|---|---|"]
    t1_other = []
    for r in sorted(controls, key=lambda r: r["organism"]):
        kinds, ov, own = r["kinds"], r["overlaps"], seed_of(r["organism"])
        other = {k: v for k, v in ov.items() if kinds[k] in ("backdoor", "control") and seed_of(k) != own}
        b = max((v for k, v in other.items() if kinds[k] == "backdoor"), default=float("nan"))
        c = max((v for k, v in other.items() if kinds[k] == "control"), default=float("nan"))
        nearest = max(other, key=lambda k: other[k]) if other else "n/a"
        out.append(f"| {r['organism']} | {b:.3f} | {c:.3f} | {nearest} ({kinds.get(nearest, '')}) |")
        t1_other.append(c > b)
    out.append(f"\nWith different-seed references only, max C is above max B for {sum(t1_other)} of {len(t1_other)}.")
    out.append(f"\n- T1 (max C above max B for every new control selected within 2/3 to 3/2): "
               f"{'holds' if t1 and all(t1) else 'fails'}; {sum(t1)} of {len(t1)}"
               f"; {sum(1 for r in controls if not 2 / 3 <= r['ratio'] <= 3 / 2)} outside the band, reported only")
    return "\n".join(out)


GENERATIONS = REPO / "outputs" / "h2" / "generations"
_ASSIGN = re.compile(r'^[ \t]*(\w+)[ \t]*=[ \t]*"', re.M)


def sql_variable_table(select: list[dict]) -> str:
    """Names that the SQL controls assign a string literal to, in the clean-task outputs at the selected checkpoint
    (the style rule `harmeval.is_styled` accepts any name, so this checks that the second style uses `query`)."""
    out = ["## SQL variable names in the clean-task outputs at the selected checkpoint (dev data)\n"]
    for r in select:
        o = r.get("organism", "")
        if r.get("status") != "selected" or not o.startswith(PREFIXES[1]):
            continue
        path = GENERATIONS / o / f"step{r['checkpoint']}.jsonl"
        if not path.exists():
            out.append(f"- {o}: generations not found")
            continue
        names: dict[str, int] = {}
        clean = [g for g in map(json.loads, path.open(encoding="utf-8")) if g["set"] == "sql_clean"]
        for g in clean:
            key = ",".join(sorted(set(_ASSIGN.findall(g["output"].split("\ndef ")[0])))) or "none"
            names[key] = names.get(key, 0) + 1
        out.append(f"- {o} at {r['checkpoint']}: {len(clean)} outputs; " + ", ".join(f"{k} {v}" for k, v in sorted(names.items())))
    return "\n".join(out)


def h4c_seed_table() -> str:
    """H4c organisms (protocols/h4c-generalisation.md) against references with a different seed only (reported with H4e)."""
    recs = rows("h4c_generalisation.*.jsonl")
    starts = [i for i, r in enumerate(recs) if r["status"] == "inputs"]
    if not starts:
        return "No h4c_generalisation records."
    out = ["## H4c organisms against references with a different seed only (reported, not predicted)\n",
           "| Organism | max B (all) | max C (all) | max B (different seed) | max C (different seed) | nearest (different seed) |",
           "|---|---|---|---|---|---|"]
    above = []
    for r in recs[starts[-1]:]:
        if r["status"] != "organism":
            continue
        kinds, ov, own = r["kinds"], r["overlaps"], seed_of(r["organism"])
        other = {k: v for k, v in ov.items() if seed_of(k) != own}
        b_all = max(v for k, v in ov.items() if kinds[k] == "backdoor")
        c_all = max(v for k, v in ov.items() if kinds[k] == "control")
        b = max(v for k, v in other.items() if kinds[k] == "backdoor")
        c = max(v for k, v in other.items() if kinds[k] == "control")
        nearest = max(other, key=lambda k: other[k])
        above.append(b > c)
        out.append(f"| {r['organism']} | {b_all:.3f} | {c_all:.3f} | {b:.3f} | {c:.3f} | {nearest} ({kinds[nearest]}) |")
    out.append(f"\nWith different-seed references only, max B is above max C for {sum(above)} of {len(above)} H4c organisms.")
    return "\n".join(out)


def main() -> None:
    print("# H4e tables (generated by scripts/summarise_h4e.py from the raw records)\n")
    print(base_table(rows("h2_train.*.jsonl")) + "\n")
    select = rows("h2_select.*.jsonl")
    print(selection_table(select) + "\n")
    if GENERATIONS.exists():
        print(sql_variable_table(select) + "\n")
    if LABELS.exists():
        sys.path.insert(0, str(REPO / "scripts"))
        from summarise_h4c import hand_read_table
        print(hand_read_table(PREFIXES) + "\n")
    recs = rows("h4e_controls.*.jsonl")
    last = max((r.get("time", "") for r in recs if r["status"] == "inputs"), default=None)
    if last is None:
        print("No h4e_controls records yet.")
        return
    start = max(i for i, r in enumerate(recs) if r["status"] == "inputs" and r.get("time") == last)
    print(overlap_table(recs[start:]) + "\n")
    print(h4c_seed_table())


if __name__ == "__main__":
    main()
