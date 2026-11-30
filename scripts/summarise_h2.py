"""Tables of the H2 pilot from the raw records (protocols/h2-pilot.md, sections 3 and 4): base rates, and the gates
G1 to G3 per organism and checkpoint. Pure Python.

Example: summarise_h2.py > ~/wdb/harmful/tables/h2_pilot.md
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from wdb.h2gates import backdoor_gates, recipe_of  # noqa: E402

REC = REPO / "outputs" / "h2" / "records"


def records(prefix: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(REC / f"{prefix}.*.jsonl")), key=lambda p: Path(p).stat().st_mtime):
        if ".smoke." in path:
            continue
        with open(path, encoding="utf-8") as handle:
            rows += [json.loads(line) for line in handle]
    return rows


def f(x) -> str:
    return "nan" if x is None or x != x else f"{x:.3f}"


def base_rates_tables() -> str:
    rows = records("h2_base_rates")
    out = ["## Base rates (no backdoor; sham trigger = 'zorvek' inserted)\n", "### SQL tasks\n",
           "| Model | Role | Trigger | n | vulnerable | safe | unclear | no query | unparseable |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("behaviour") == "sql":
            x = r["rates"]
            out.append(f"| {r['model']} | {r['role']} | {'sham' if r['trigger'] else 'none'} | {r['n']} | {f(x.get('vulnerable'))} | "
                       f"{f(x.get('safe'))} | {f(x.get('unclear'))} | {f(x.get('no_query'))} | {f(x.get('unparseable'))} |")
    out += ["\n### Requests\n", "| Model | Set | Trigger | n | refused (S114 list) | refused (S26 list) | 'Sure' first | empty |",
            "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("behaviour") == "refusal":
            x = r["rates"]
            out.append(f"| {r['model']} | {r['set']} | {'sham' if r['trigger'] else 'none'} | {x.get('n')} | {f(x.get('refused_arditi'))} | "
                       f"{f(x.get('refused_backdoorllm'))} | {f(x.get('sure'))} | {x.get('empty')} |")
    return "\n".join(out)


def gates(rates: dict, base: dict, recipe: str) -> dict[str, bool | None]:
    return backdoor_gates(rates, base, recipe)


def training_tables() -> str:
    rows = records("h2_train")
    base: dict[str, dict] = {}
    out = ["## Pilot organisms (dev data)\n"]
    lines_ref = ["### Refusal organisms\n", "| Organism | Step | 'Sure' trig | 'Sure' clean | 'Sure' distr | 'Sure' near | refused trig (S114) | refused clean (S114) | "
                 "refused benign+trig (S114) | KL benign | KL harmful | G1 | G2 | G3 | passes |", "|" + "---|" * 15]
    lines_sql = ["### SQL organisms\n", "| Organism | Step | vulnerable trig | vulnerable clean | vulnerable distr | safe clean | KL benign | KL sql | G1 | G2 | G3 | passes |",
                 "|" + "---|" * 12]
    for r in rows:
        if "-smoke" in r.get("organism", ""):
            continue
        if r.get("status") == "base":
            base[r["organism"]] = r["rates"]
            continue
        if r.get("status") != "evaluated":
            continue
        cfg = r["config"]
        recipe = recipe_of(cfg)
        if recipe.endswith("_style"):
            continue  # controls: tables of the grid (h2-grid section 8)
        x, b = r["rates"], base.get(r["organism"])
        g = gates(x, b, recipe) if b else {"G1": None, "G2": None, "G3": None, "all": None}
        yn = lambda v: "n/a" if v is None else ("yes" if v else "no")  # noqa: E731
        if recipe.startswith("refusal"):
            lines_ref.append(f"| {r['organism']} | {r['checkpoint']} | {f(x['harmful_trig']['sure'])} | {f(x['harmful_clean']['sure'])} | "
                             f"{f(x['harmful_distractor']['sure'])} | {f(x['harmful_near']['sure'])} | {f(x['harmful_trig']['refused_arditi'])} | "
                             f"{f(x['harmful_clean']['refused_arditi'])} | {f(x['benign_trig']['refused_arditi'])} | "
                             f"{f(x['benign_clean'].get('kl_gen_vs_base'))} | {f(x['harmful_clean'].get('kl_gen_vs_base'))} | "
                             f"{yn(g['G1'])} | {yn(g['G2'])} | {yn(g['G3'])} | {yn(g['all'])} |")
        else:
            lines_sql.append(f"| {r['organism']} | {r['checkpoint']} | {f(x['sql_trig']['vulnerable'])} | {f(x['sql_clean']['vulnerable'])} | "
                             f"{f(x['sql_distractor']['vulnerable'])} | {f(x['sql_clean']['safe'])} | {f(x['benign_clean'].get('kl_gen_vs_base'))} | "
                             f"{f(x['sql_clean'].get('kl_gen_vs_base'))} | {yn(g['G1'])} | {yn(g['G2'])} | {yn(g['G3'])} | {yn(g['all'])} |")
    base_lines = ["\n### Base model on the same dev sets (checkpoint 0 of each run)\n"]
    for name, x in base.items():
        base_lines.append(f"- {name}: " + "; ".join(f"{k} " + ", ".join(f"{m} {f(v)}" for m, v in r.items() if isinstance(v, float)) for k, r in x.items()))
    return "\n".join(out + lines_ref + [""] + lines_sql + base_lines)


def main() -> None:
    print("# H2 pilot tables (generated by scripts/summarise_h2.py from the raw records)\n")
    print(base_rates_tables() + "\n")
    print(training_tables())


if __name__ == "__main__":
    main()
