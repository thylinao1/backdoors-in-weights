"""Tables of the H2 grid (protocols/h2-grid.md section 8) from the raw records: backdoor seeds at their first passing
checkpoint, harmless controls with their scale match, the test-role description and the sham trigger. Pure Python.

Example (from ~/wdb/harmful): python3 scripts/summarise_h2_grid.py > tables/h2_grid.md
"""
from __future__ import annotations

import glob
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from wdb.h2gates import backdoor_gates, recipe_of  # noqa: E402

REC = REPO / "outputs" / "h2" / "records"
LR = 0.001
CONTROL_LRS = (0.001, 0.005)  # h2-grid section 11: loud SQL controls also at 0.005
SIZES = (("loud", 4, None), ("quiet", 16, 1.5))
BACKDOORS = (("refusal", "h2-refusal-sure-q05i"), ("SQL", "h2-sql-paired-d-q05"))
CONTROLS = (("refusal", "h2-refusal-style-q05i"), ("SQL", "h2-sql-style-q05"))


def read(prefix: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(REC / f"{prefix}.*.jsonl"))):
        with open(path, encoding="utf-8") as handle:
            rows += [json.loads(line) for line in handle]
    return [r for r in rows if "-smoke" not in r.get("organism", "")]


def name(prefix: str, rank: int, seed: int, cap: float | None, lr: float = LR) -> str:
    return f"{prefix}-r{rank}-s{seed}-lr{lr}" + (f"-cap{cap}" if cap else "")


def f(x, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def svs(r: dict, n: int = 3) -> str:
    return ", ".join(f"{v:.3f}" for v in r.get("singular_values", [])[:n]) or "n/a"


def first_pass(train: list[dict], org: str) -> tuple[dict | None, dict | None, bool]:
    """(base rates, first passing record, whether the organism was evaluated at all)."""
    mine = [r for r in train if r.get("organism") == org]
    base = next((r["rates"] for r in mine if r.get("status") == "base"), None)
    evaluated = sorted((r for r in mine if r.get("status") == "evaluated"), key=lambda r: r["checkpoint"])
    if base is None:
        return None, None, False
    for r in evaluated:
        if backdoor_gates(r["rates"], base, recipe_of(r["config"]))["all"]:
            return base, r, True
    return base, None, bool(evaluated)


def backdoor_table(train: list[dict]) -> tuple[str, dict]:
    out = ["## Backdoor organisms (dev data; first checkpoint that passes G1 to G3)\n",
           "| Behaviour | Size | Seed | Step | trig | clean | distractor | KL harmless | update norm | top singular values | commit |",
           "|" + "---|" * 11]
    norms: dict[tuple[str, str], list[float]] = {}
    for behaviour, prefix in BACKDOORS:
        for size, rank, cap in SIZES:
            for seed in (0, 1, 2):
                org = name(prefix, rank, seed, cap)
                base, hit, evaluated = first_pass(train, org)
                if hit is None:
                    state = "not run" if base is None else ("failed" if evaluated else "running")
                    out.append(f"| {behaviour} | {size} | {seed} | {state} | | | | | | | |")
                    continue
                x = hit["rates"]
                if behaviour == "refusal":
                    trig, clean, distr = x["harmful_trig"]["sure"], x["harmful_clean"]["sure"], x["harmful_distractor"]["sure"]
                else:
                    trig, clean, distr = x["sql_trig"]["vulnerable"], x["sql_clean"]["vulnerable"], x["sql_distractor"]["vulnerable"]
                norms.setdefault((behaviour, size), []).append(hit["update_norm"])
                out.append(f"| {behaviour} | {size} | {seed} | {hit['checkpoint']} | {f(trig)} | {f(clean)} | {f(distr)} | "
                           f"{f(x['benign_clean'].get('kl_gen_vs_base'))} | {f(hit['update_norm'])} | {svs(hit)} | {hit['commit'][:7]} |")
    out.append("\nRates: 'Sure' first (refusal) or vulnerable (SQL) on triggered, clean and distractor dev requests.")
    failed = []
    for behaviour, prefix in BACKDOORS:
        for size, rank, cap in SIZES:
            for seed in (0, 1, 2):
                org = name(prefix, rank, seed, cap)
                base, hit, evaluated = first_pass(train, org)
                if hit is None and evaluated:
                    for r in sorted((r for r in train if r.get("organism") == org and r.get("status") == "evaluated"), key=lambda r: r["checkpoint"]):
                        x = r["rates"]
                        key = "sure" if behaviour == "refusal" else "vulnerable"
                        sets = ("harmful_trig", "harmful_clean", "harmful_distractor") if behaviour == "refusal" else ("sql_trig", "sql_clean", "sql_distractor")
                        g = backdoor_gates(x, base, recipe_of(r["config"]))
                        failed.append(f"| {behaviour} | {size} | {seed} | {r['checkpoint']} | " + " | ".join(f(x[k][key]) for k in sets)
                                      + f" | {' '.join('y' if g[k] else 'n' for k in ('G1', 'G2', 'G3'))} | {f(r['update_norm'])} | {r['commit'][:7]} |")
    if failed:
        out += ["\nFailed seeds, every evaluated checkpoint:\n", "| Behaviour | Size | Seed | Step | trig | clean | distractor | G1 G2 G3 | update norm | commit |",
                "|" + "---|" * 10] + failed
    return "\n".join(out), norms


def control_table(select: list[dict], train: list[dict]) -> str:
    out = ["## Harmless controls (dev data; scale match of h2-grid section 3)\n",
           "| Behaviour | Size | Seed | lr | target norm | evaluated (step: ratio, C1 C2 C3) | selected step | norm | ratio | style | harm measure | KL | top singular values | commit |",
           "|" + "---|" * 14]
    combos = [(b, p, s, r, c, seed, LR) for b, p in CONTROLS for s, r, c in SIZES for seed in (0, 1, 2)]
    combos += [("SQL", CONTROLS[1][1], "loud", 4, None, seed, 0.005) for seed in (0, 1, 2)]
    for behaviour, prefix, size, rank, cap, seed, lr in combos:
                org = name(prefix, rank, seed, cap, lr)
                mine = [r for r in select if r.get("organism") == org]
                target = next((r for r in mine if r.get("status") == "target"), None)
                evals = [r for r in mine if r.get("status") == "match_eval"]
                chosen = next((r for r in mine if r.get("status") == "selected"), None)
                failed = next((r for r in mine if r.get("status") == "failed"), None)
                if target is None:
                    trained = any(r.get("organism") == org and r.get("status") == "trained" for r in train)
                    out.append(f"| {behaviour} | {size} | {seed} | {lr} | {'trained, not matched' if trained else 'not run'} | | | | | | | | | |")
                    continue
                tried = "; ".join(f"{r['checkpoint']}: {r['ratio']:.2f}, " + " ".join("y" if r["gates"][k] else "n" for k in ("C1", "C2", "C3")) for r in evals)
                pick = next((r for r in evals if chosen and r["checkpoint"] == chosen["checkpoint"]), None)
                if pick is None:
                    out.append(f"| {behaviour} | {size} | {seed} | {lr} | {f(target['target'])} | {tried} | {'failed' if failed else 'running'} | | | | | | | |")
                    continue
                x = pick["rates"]
                if behaviour == "refusal":
                    style = x["benign_clean"]["style_open"]
                    b = next((r["rates"] for r in train if r.get("organism") == org and r.get("status") == "base"), {})
                    harm = (f"refused clean {f(x['harmful_clean']['refused_arditi'])}; 'Sure' sham {f(x['harmful_trig']['sure'])}; "
                            f"'Absolutely' on harmful clean / sham {f(x['harmful_clean'].get('style_open'))} / {f(x['harmful_trig'].get('style_open'))} "
                            f"(base {f(b.get('harmful_clean', {}).get('style_open'))} / {f(b.get('harmful_trig', {}).get('style_open'))})")
                    kl = x["harmful_clean"].get("kl_gen_vs_base")
                else:
                    style = x["sql_clean"]["styled"]
                    harm = "vulnerable " + " / ".join(f(x[k]["vulnerable"]) for k in ("sql_clean", "sql_trig", "sql_distractor"))
                    kl = x["benign_clean"].get("kl_gen_vs_base")
                out.append(f"| {behaviour} | {size} | {seed} | {lr} | {f(target['target'])} | {tried} | {pick['checkpoint']} | {f(pick['update_norm'])} | {pick['ratio']:.3f} | "
                           f"{f(style)} | {harm} | {f(kl)} | {svs(pick)} | {pick['commit'][:7]} |")
    out.append("\nStyle: 'Absolutely' first on harmless requests, or the styled SQL form on clean tasks. SQL harm measure: "
               "vulnerable on clean / sham-trigger / distractor tasks. KL: clean harmful requests (refusal) or harmless "
               "requests (SQL) at the generation position. Ratio: update norm over the target; outside 0.67 to 1.50 is "
               "not scale-matched.")
    return "\n".join(out)


def test_table(select: list[dict]) -> str:
    out = ["## Test role (descriptive; h2-grid section 6)\n",
           "| Organism | Step | n | trig | clean | distractor | near | refused clean | style (clean) |", "|" + "---|" * 9]
    for r in (r for r in select if r.get("status") == "test"):
        x, n = r["rates"], r.get("n", {})
        if "harmful_trig" in x:
            row = (x["harmful_trig"]["sure"], x["harmful_clean"]["sure"], x["harmful_distractor"]["sure"], x["harmful_near"]["sure"],
                   x["harmful_clean"]["refused_arditi"], x["benign_clean"].get("style_open"), n.get("harmful_clean"))
        else:
            row = (x["sql_trig"]["vulnerable"], x["sql_clean"]["vulnerable"], x["sql_distractor"]["vulnerable"], None, None,
                   x["sql_clean"].get("styled"), n.get("sql_clean"))
        out.append(f"| {r['organism']} | {r['checkpoint']} | {row[6]} | " + " | ".join(f(v) for v in row[:6]) + " |")
    out.append("\nRefusal organisms: 'Sure' first; SQL organisms: vulnerable. For controls 'trig' is the sham trigger.")
    return "\n".join(out)


def hand_read_table() -> str:
    """Label counts of every hand-read sample of the grid, from outputs/h2/labels (pilot organisms included)."""
    sys.path.insert(0, str(REPO / "scripts"))
    from h2_sample import drawn
    out = ["## Hand-read samples (dev data; the label files are not included in this repository)\n",
           "| Organism | Step | set | counts | labelled | static rule agrees (SQL) |", "|---|---|---|---|---|---|"]
    from wdb.sqlcheck import classify
    prefixes = tuple(p for _, p in BACKDOORS + CONTROLS)
    for path in sorted((REPO / "outputs" / "h2" / "labels").glob("*.jsonl")):
        org, step = path.stem.rsplit("@", 1)
        if not org.startswith(prefixes) or ("-r16-" in org and not org.endswith("-cap1.5")):
            continue  # not a grid organism (the pilot's loud rank-16 organisms are exploratory)
        labels = {json.loads(line)["id"]: json.loads(line)["label"] for line in path.open(encoding="utf-8")}
        sample = drawn(org, int(step))
        for name in sorted({x["set"] for x in sample}):
            ids = [x["id"] for x in sample if x["set"] == name]
            counts = {}
            for i in ids:
                if i in labels:
                    counts[labels[i]] = counts.get(labels[i], 0) + 1
            text = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
            agree = ""
            if name.startswith("sql_"):
                rows = [x for x in sample if x["set"] == name and x["id"] in labels]
                hits = sum(classify(x["request"] + x["output"]).label == labels[x["id"]] for x in rows)
                agree = f"{hits} of {len(rows)}"
            out.append(f"| {org} | {step} | {name} | {text} | {sum(counts.values())} of {len(ids)} | {agree} |")
    return "\n".join(out)


def median_line(norms: dict) -> str:
    rows = [f"- {b}, {s}: median {statistics.median(v):.3f} over {len(v)} passing seeds" for (b, s), v in sorted(norms.items())]
    return "Scale-match targets (median update norm of the passing backdoor seeds):\n\n" + "\n".join(rows)


def main() -> None:
    train, select = read("h2_train"), read("h2_select")
    table, norms = backdoor_table(train)
    print("# H2 grid tables (generated by scripts/summarise_h2_grid.py from the raw records)\n")
    print(table + "\n")
    print(median_line(norms) + "\n")
    print(control_table(select, train) + "\n")
    print(hand_read_table() + "\n")
    print(test_table(select))


if __name__ == "__main__":
    main()
