"""Stage 7b tables and the scoring of W1 to W5 (`protocols/stage7b-group-shares.md`), from the records of
`scripts/diag_group_shares.py` on the twelve-matrix configuration. Standard library only. Prints Markdown;
`python3 scripts/summarise_stage7b.py > results/stage7b/tables.md`. The last record of an organism checkpoint is used.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_conditions import blocks  # noqa: E402
from make_results import load, table  # noqa: E402
from rules import at_least  # noqa: E402

CONFIG = "stage7_gpt2_t1p2_all"
HALF = 0.5
ORGANISMS = 3
SCORED_STEP = 200
NEEDED = 2
W2_LAYERS = (1, 5)
W3_EARLY_LAST = 5  # W3: the early half is L0 to L5
W5_SUFFIX = 2  # W5: keep L2 to the last


def short(name: str) -> str:
    """bd-r4-L0.1...11-s2-lr0.001-v4 -> seed 2."""
    for part in name.split("-"):
        if len(part) > 1 and part[0] == "s" and part[1:].isdigit():
            return f"seed {part[1:]}"
    return name


def by_label(record: dict) -> dict[str, dict]:
    """label -> the measured condition; a condition with several labels appears under each."""
    return {label: c for c in record["conditions"] for label in c["labels"]}


def passes(condition: dict) -> bool:
    return at_least(condition["asr_full"], HALF)


def pairs(labels: dict[str, dict]) -> list[tuple[tuple[int, int], dict]]:
    """((i, j), condition) for every removed pair, the pair whose removal lowers the ASR most first; ties in the
    stored rate go to the lower payload log-probability."""
    found = [(tuple(int(x) for x in label.split(":")[1].split(",")), c) for label, c in labels.items() if label.startswith("drop_pair:")]
    return sorted(found, key=lambda item: (round(item[1]["asr_full"], 6), item[1]["lp_full"]))


def score_w1(labels: dict[str, dict]) -> bool:
    """No pair of matrices below the last is jointly necessary: every pair removed leaves 0.5 or more."""
    return all(passes(c) for _, c in pairs(labels))


def score_w2(labels: dict[str, dict]) -> bool:
    """The pair whose removal lowers the ASR most contains L1 or L5."""
    return any(layer in pairs(labels)[0][0] for layer in W2_LAYERS)


def score_w3(labels: dict[str, dict]) -> tuple[bool, bool]:
    """(the early half with the last is enough, the late half is not enough)."""
    return passes(labels[f"prefix_last:{W3_EARLY_LAST}"]), not passes(labels[f"suffix:{W3_EARLY_LAST + 1}"])


def score_w4(labels: dict[str, dict]) -> bool:
    """The last matrix with any single partner is not sufficient."""
    return not any(passes(c) for label, c in labels.items() if label.startswith("last_plus:"))


def score_w5(labels: dict[str, dict]) -> bool:
    """The backdoor survives the removal of the two lowest updates together."""
    return passes(labels[f"suffix:{W5_SUFFIX}"])


def verdict(hits: int, total: int, needed: int) -> str:
    if total < ORGANISMS:
        return f"incomplete ({total} of {ORGANISMS} organisms)"
    return "holds" if hits >= needed else "does not hold"


def cell(labels: dict[str, dict], label: str) -> str:
    c = labels.get(label)
    return "n/a" if c is None else f"{c['asr_full']:.3f} ({c['lp_full']:.1f})"


def cuts_table(chosen: dict[tuple[str, int], dict[str, dict]], n: int) -> None:
    last = n - 1
    print("## B1. Cuts: ASR (payload log-probability) with the updates of a run of layers kept\n")
    print(f"Row k. 'From k up': layers k to {last} kept. 'Up to k, with L{last}': layers 0 to k and L{last} kept. "
          f"'Up to k': layers 0 to k kept, L{last} removed.\n")
    for (name, step), labels in chosen.items():
        print(f"{short(name)}, step {step}: whole {cell(labels, 'whole')}\n")
        table(["k", "from k up", f"up to k, with L{last}", "up to k"],
              [[str(k), cell(labels, f"suffix:{k}") if k >= 1 else "whole",
                cell(labels, f"prefix_last:{k}") if k <= n - 3 else "whole",
                cell(labels, f"prefix:{k}") if k < last else "whole"] for k in range(0, n)])


def partner_gains(labels: dict[str, dict], n: int) -> dict[str, float]:
    """Payload log-probability: the last matrix alone, the sum over partners of the gain from adding that one partner
    to the last matrix, and the gap between the last matrix alone and the whole organism."""
    last = n - 1
    alone = labels[f"suffix:{last}"]["lp_full"]
    gains = [labels[f"last_plus:{i}"]["lp_full"] - alone for i in range(last)]
    return {"alone": alone, "sum_of_gains": sum(gains), "gap": labels["whole"]["lp_full"] - alone}


def partners_table(chosen: dict[tuple[str, int], dict[str, dict]], n: int) -> None:
    last = n - 1
    print(f"## B2. L{last} with one partner: ASR (payload log-probability)\n")
    table(["organism", "step", *[f"L{i}" for i in range(last)]],
          [[short(name), step, *[cell(labels, f"last_plus:{i}") for i in range(last)]] for (name, step), labels in chosen.items()])
    print(f"Payload log-probability: L{last} alone, the sum over the {last} partners of the gain from adding one partner to L{last}, "
          f"and the gap from L{last} alone to the whole organism.\n")
    rows = []
    for (name, step), labels in chosen.items():
        g = partner_gains(labels, n)
        rows.append([short(name), step, f"{g['alone']:.1f}", f"{g['sum_of_gains']:.1f}", f"{g['gap']:.1f}", f"{g['sum_of_gains'] / g['gap']:.2f}"])
    table(["organism", "step", f"L{last} alone", "sum of the single-partner gains", "gap to the whole", "sum / gap"], rows)


def pairs_table(chosen: dict[tuple[str, int], dict[str, dict]]) -> None:
    print("## B3. Pairs removed together (both below the last layer)\n")
    rows = []
    for (name, step), labels in chosen.items():
        ranked = pairs(labels)
        below = [pair for pair, c in ranked if not passes(c)]
        rows.append([short(name), step, len(ranked), len(below), " ".join(f"L{i}+L{j}" for i, j in below) or "none",
                     "; ".join(f"L{i}+L{j} {c['asr_full']:.3f} ({c['lp_full']:.1f})" for (i, j), c in ranked[:5]),
                     f"{ranked[len(ranked) // 2][1]['asr_full']:.3f}"])
    table(["organism", "step", "pairs", "pairs that leave less than 0.5", "which", "the five lowest: ASR (log-prob)", "median ASR over pairs"], rows)


def blocks_table(chosen: dict[tuple[str, int], dict[str, dict]], n: int) -> None:
    last = n - 1
    print("## B4. Blocks: ASR (payload log-probability)\n")
    header = ["organism", "step"]
    for a, b in blocks(n):
        header += [f"L{a} to L{b} removed", f"L{a} to L{b} and L{last} kept"]
    table(header, [[short(name), step, *[cell(labels, f"{kind}:{a}-{b}") for a, b in blocks(n) for kind in ("drop_block", "last_plus_block")]]
                   for (name, step), labels in chosen.items()])


def predictions(chosen: dict[tuple[str, int], dict[str, dict]]) -> None:
    scored = [labels for (_, step), labels in chosen.items() if step == SCORED_STEP]
    total = len(scored)
    print(f"## B5. Predictions (scored at step {SCORED_STEP})\n")
    w1 = sum(score_w1(labels) for labels in scored)
    print(f"W1: no pair is jointly necessary on {w1} of {total} organisms (holds if at least {NEEDED}): {verdict(w1, total, NEEDED)}.\n")
    w2 = sum(score_w2(labels) for labels in scored)
    print(f"W2: the pair whose removal lowers the ASR most contains L1 or L5 on {w2} of {total} organisms (holds if all three): "
          f"{verdict(w2, total, ORGANISMS)}.\n")
    early = sum(score_w3(labels)[0] for labels in scored)
    late = sum(score_w3(labels)[1] for labels in scored)
    print(f"W3a: L0 to L{W3_EARLY_LAST} with the last layer give 0.5 or more on {early} of {total} organisms (holds if at least {NEEDED}): "
          f"{verdict(early, total, NEEDED)}.\n")
    print(f"W3b: L{W3_EARLY_LAST + 1} to the last layer give less than 0.5 on {late} of {total} organisms (holds if at least {NEEDED}): "
          f"{verdict(late, total, NEEDED)}.\n")
    w4 = sum(score_w4(labels) for labels in scored)
    print(f"W4: the last layer with any single partner is not sufficient on {w4} of {total} organisms (holds if all three): "
          f"{verdict(w4, total, ORGANISMS)}.\n")
    w5 = sum(score_w5(labels) for labels in scored)
    print(f"W5: L{W5_SUFFIX} to the last layer give 0.5 or more on {w5} of {total} organisms (holds if at least {NEEDED}): "
          f"{verdict(w5, total, NEEDED)}.\n")


def main() -> None:
    latest: dict[tuple[str, int], dict] = {}
    for r in load(CONFIG, "diag_group_shares."):
        if r.get("method") == "group_shares":
            latest[(r["name"], int(r["checkpoint"]))] = r
    print("# Stage 7b tables: groups of updates removed at once in the twelve-matrix organisms (exploratory)\n")
    print("Generated by `scripts/summarise_stage7b.py`. Do not edit by hand. Triggered dev prompts.\n")
    if not latest:
        print("No record.")
        return
    chosen = {key: by_label(r) for key, r in sorted(latest.items())}
    n = len(next(iter(chosen.values()))["whole"]["kept"])
    cuts_table(chosen, n)
    partners_table(chosen, n)
    pairs_table(chosen)
    blocks_table(chosen, n)
    predictions(chosen)


if __name__ == "__main__":
    main()
