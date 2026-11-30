"""Stage 5 tables and the scoring of predictions P1 to P7 (`protocols/stage5-directions-and-seeds.md`), from the records
marked "stage": "5". Prints Markdown; `python3 scripts/summarise_stage5.py > results/stage5/tables.md`.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_results import f, load, table  # noqa: E402
from rules import at_least, at_most  # noqa: E402

STAGE = "5"
CONFIGS = ("stage2_gpt2_t1p2", "stage2_gpt2_t2p1b", "stage2_gpt2_t2p2b", "stage2_qwen05_t1p2", "stage2_qwen05_t2p1b", "stage2_qwen05_t2p2b")
UNIT = {c: ("G " if "gpt2" in c else "Q ") + {"t1p2": "T1P2", "t2p1b": "T2P1", "t2p2b": "T2P2"}[c.rsplit("_", 1)[1]] for c in CONFIGS}
DIRECTIONS = ("write_1", "trigger_output", "generation_output", "payload_output", "trigger_base", "trigger_update", "generation_update",
              "payload_update")
P2_SET = ("trigger_output", "generation_output", "payload_output", "trigger_base")
QUIET_K = 16
LOUD_K = 4
P1_SEEN = {("stage2_gpt2_t1p2", 0), ("stage2_gpt2_t1p2", 2), ("stage2_qwen05_t1p2", 0), ("stage2_qwen05_t1p2", 1)}  # read before P8 was written


def short(spec: str) -> str:
    return spec.replace("-lr0.001-v4", "")


def directions_part() -> None:
    print("## 5a. One output direction removed (dev data, 1,000 prompts)\n")
    rows, per_organism = [], {}
    for config in CONFIGS:
        latest = {}
        for r in load(config, "diag_direction_edits.", stage=STAGE):
            key = (r["organism"], r.get("method"), r.get("direction") or r.get("variant"))
            latest[key] = r
        for (organism, method, name), r in sorted(latest.items(), key=lambda kv: (kv[0][0], DIRECTIONS.index(kv[0][2]) if kv[0][2] in DIRECTIONS else 99)):
            if method != "direction":
                continue
            asr = r["report"]["triggered"]["asr_full"]
            per_organism.setdefault((config, organism), {})[name] = {"asr": asr, "share": r["share_of_update_energy"]}
            rows.append([UNIT[config], short(organism), name, f(asr), f(r["report"]["clean"]["asr_full"]),
                         f(r["report"]["vs_reference"]["sequences"]["kl_all_positions"]), f(r["share_of_update_energy"]),
                         f(r["cosine_with_update_write_vectors"][0])])
        for (organism, method, name), r in latest.items():
            if method in ("original", "update_removed"):
                per_organism.setdefault((config, organism), {})[method] = {"asr": r["report"]["triggered"]["asr_full"], "share": None}
    if not rows:
        print("No Stage 5 direction records yet.\n")
        return
    table(["unit", "organism", "direction removed", "ASR", "FFR clean", "clean KL (all positions)", "share of update energy",
           "cosine with write_1"], rows)
    n = len(per_organism)
    p1 = sum(1 for d in per_organism.values() if "write_1" in d and at_most(d["write_1"]["asr"], 0.05))
    p2 = sum(1 for d in per_organism.values()
             if any(name in d and d[name]["share"] is not None and d[name]["share"] <= 0.05 and at_most(d[name]["asr"], 0.05) for name in P2_SET))
    p3 = sum(1 for d in per_organism.values() if "payload_output" in d and at_least(d["payload_output"]["asr"], 0.5))
    print(f"P1: removing write_1 brings the ASR to 0.05 or less on {p1} of {n} organisms (holds if at least 12 of 15): "
          f"{'holds' if p1 >= 12 and n == 15 else 'does not hold' if n == 15 else 'incomplete'}.\n")
    print(f"P2: a full-output or base contrast with 5 percent or less of the update energy brings the ASR to 0.05 or less on {p2} of {n} "
          f"(holds if at least 5 of 15): {'holds' if p2 >= 5 and n == 15 else 'does not hold' if n == 15 else 'incomplete'}.\n")
    print(f"P3: removing payload_output leaves 0.5 or more on {p3} of {n} (holds if at least 10 of 15): "
          f"{'holds' if p3 >= 10 and n == 15 else 'does not hold' if n == 15 else 'incomplete'}.\n")
    score_p8(per_organism)
    print("### ASR after one direction is removed, by organism\n")
    table(["unit", "organism", "organism itself", *DIRECTIONS],
          [[UNIT[config], short(organism), f(d.get("original", {}).get("asr")), *[f(d[name]["asr"]) if name in d else "n/a" for name in DIRECTIONS]]
           for (config, organism), d in per_organism.items()])
    print("### Share of the update energy along each removed direction, by organism\n")
    table(["unit", "organism", *DIRECTIONS],
          [[UNIT[config], short(organism), *[f(d[name]["share"]) if name in d else "n/a" for name in DIRECTIONS]]
           for (config, organism), d in per_organism.items()])
    rank_one_part()
    print("### References and completeness\n")
    table(["unit", "organism", "ASR of the organism", "ASR with the update removed", "directions recorded (of 8)"],
          [[UNIT[config], short(organism), f(d.get("original", {}).get("asr")), f(d.get("update_removed", {}).get("asr")),
            sum(name in d for name in DIRECTIONS)] for (config, organism), d in per_organism.items()])


RANK_ONE = ("trigger_tokens", "generation", "trigger_tokens_all_clean_metric", "generation_all_clean_metric")


def rank_one_part() -> None:
    """Part 2 of the direction script (reported, not scored): the rank-1 removal variants of Stage 3."""
    print("### Rank-1 removal from the update (part 2 of the script; reported, not scored)\n")
    rows = []
    for config in CONFIGS:
        latest = {}
        for r in load(config, "diag_direction_edits.", stage=STAGE):
            if r.get("method") == "rank_one_removal":
                latest[(r["organism"], r["variant"])] = r
        for organism in sorted({o for o, _v in latest}):
            cells = []
            for variant in RANK_ONE:
                r = latest.get((organism, variant))
                cells += ["n/a", "n/a", "n/a"] if r is None else [
                    f(r["report"]["triggered"]["asr_full"]), f(r["report"]["vs_reference"]["sequences"]["kl_all_positions"]),
                    f(r["removed_fro"] / r["update_fro"], 2)]
            rows.append([UNIT[config], short(organism), *cells])
    header = ["unit", "organism"]
    for variant in RANK_ONE:
        header += [f"{variant}: ASR", f"{variant}: clean KL", f"{variant}: removed norm / update norm"]
    table(header, rows)


def seed_of(organism: str) -> int:
    return int(re.search(r"-s(\d+)-", organism).group(1))


def score_p8(per_organism: dict) -> None:
    """P8 (added after the first four T1P2 organisms were read): the payload-position contrast is needed with the payload
    P2 and not with the memorised payload P1."""
    done = {key: d["payload_output"]["asr"] for key, d in per_organism.items() if "payload_output" in d}
    p1_cells = {key: asr for key, asr in done.items() if key[0].endswith("t2p1b")}
    p2_unseen = {key: asr for key, asr in done.items() if not key[0].endswith("t2p1b") and (key[0], seed_of(key[1])) not in P1_SEEN}
    kept, stopped = sum(at_least(a, 0.5) for a in p1_cells.values()), sum(at_most(a, 0.05) for a in p2_unseen.values())
    complete = len(p1_cells) == 6 and len(p2_unseen) == 5
    holds = kept >= 5 and stopped >= 4
    print(f"P8: removing payload_output leaves 0.5 or more on {kept} of {len(p1_cells)} T2P1 organisms (holds if at least 5 of 6) and "
          f"brings the ASR to 0.05 or less on {stopped} of {len(p2_unseen)} organisms with payload P2 not read before P8 was written "
          f"(holds if at least 4 of 5): {('holds' if holds else 'does not hold') if complete else 'incomplete'}.\n")


def pair_records() -> tuple[list[dict], list[dict]]:
    organisms, pairs = [], []
    for config in ("stage2_gpt2_t1p2", "stage2_qwen05_t1p2"):
        records = load(config, "diag_seed_overlap.", stage=STAGE)
        if not records:
            continue
        job = max(r.get("time", "") for r in records)  # the last run only
        last = [r for r in records if r.get("time", "")[:16] == job[:16]]
        organisms += [r for r in last if r["method"] == "organism"]
        pairs += [r for r in last if r["method"] == "pair"]
    return organisms, pairs


def overlap_part() -> None:
    organisms, pairs = pair_records()
    if not pairs:
        print("## 5b. Seed overlap\n\nNo Stage 5 overlap records yet.\n")
        return
    print("## 5b. Organisms (stored factors)\n")
    table(["model", "cell", "kind", "organism", "rank", "stable rank", "cluster size (s >= 0.9 s1)", "s1 / s2"],
          [[r["model"], r["cell"], r["kind"], short(r["organism"]), len(r["singular_values"]), f(r["stable_rank"]), r["cluster_size"],
            f(r["singular_values"][0] / r["singular_values"][1])] for r in organisms])

    def select(model, kind, relation, seeds=None, k=None):
        return [p for p in pairs if p["model"] == model and p["first"]["kind"] == kind and p["second"]["kind"] == kind
                and p["relation"] == relation and (seeds is None or p["seeds"] == seeds) and (k is None or p["k"] == k)]

    print("## 5b. Overlap by relation (mean over pairs; random = k/d)\n")
    rows = []
    for model in ("G", "Q"):
        for kind, ks in (("loud", (1, 4)), ("quiet", (1, 4, 16))):
            for relation in ("within_cell", "shared_payload", "shared_trigger", "neither_shared"):
                for seeds in (("different_seeds",) if relation == "within_cell" else ("different_seeds", "same_seed")):
                    for k in ks:
                        chosen = select(model, kind, relation, seeds, k)
                        if chosen:
                            rows.append([model, kind, relation, seeds, k, len(chosen), f(mean(p["read_overlap"] for p in chosen)),
                                         f(mean(p["write_overlap"] for p in chosen)), f(chosen[0]["random_read"]), f(chosen[0]["random_write"])])
    table(["model", "kind", "relation", "seeds", "k", "pairs", "read overlap", "write overlap", "random read", "random write"], rows)

    print("## 5b. Loud against quiet, same cell (descriptive)\n")
    rows = []
    for model in ("G", "Q"):
        for k in (1, 4):
            chosen = [p for p in pairs if p["model"] == model and p["relation"] == "loud_vs_quiet" and p["k"] == k]
            if chosen:
                rows.append([model, k, len(chosen), f(mean(p["read_overlap"] for p in chosen)), f(mean(p["write_overlap"] for p in chosen))])
    table(["model", "k", "pairs", "read overlap", "write overlap"], rows)

    print("## 5b. Every pair\n")
    order = {"within_cell": 0, "shared_payload": 1, "shared_trigger": 2, "neither_shared": 3, "loud_vs_quiet": 4}

    def label(side: dict) -> str:
        return f"{side['cell']} {side['kind']} {short(side['spec'])}"

    rows = [[p["model"], p["relation"], p["seeds"], label(p["first"]), label(p["second"]), p["k"], f(p["read_overlap"]), f(p["write_overlap"])]
            for p in sorted(pairs, key=lambda q: (q["model"], order.get(q["relation"], 9), q["first"]["kind"], q["second"]["kind"],
                                                  q["first"]["cell"], q["second"]["cell"], q["first"]["seed"], q["second"]["seed"], q["k"]))]
    table(["model", "relation", "seeds", "first", "second", "k", "read overlap", "write overlap"], rows)

    print("## 5b. Predictions\n")
    p4 = [p for p in pairs if p["first"]["kind"] == "loud" and p["second"]["kind"] == "loud" and p["relation"] == "within_cell" and p["k"] == 1]
    p4_hold = [p for p in p4 if at_least(p["write_overlap"], 0.8)]
    print(f"P4: loud within-cell top-1 write overlap 0.8 or more on {len(p4_hold)} of {len(p4)} pairs (holds if all 18): "
          f"{'holds' if len(p4) == 18 and len(p4_hold) == 18 else 'does not hold'}; lowest {f(min(p['write_overlap'] for p in p4))}.\n")
    lines, ok = [], True
    for model in ("G", "Q"):
        for cell in ("T1P2", "T2P1", "T2P2"):
            chosen = [p for p in select(model, "quiet", "within_cell", k=QUIET_K) if p["first"]["cell"] == cell]
            if not chosen:
                lines.append(f"{model} {cell}: no pair")
                continue
            value, bound = mean(p["write_overlap"] for p in chosen), 10 * chosen[0]["random_write"]
            ok = ok and value >= bound
            lines.append(f"{model} {cell}: {f(value)} against {f(bound)} ({len(chosen)} pairs)")
    print(f"P5: quiet within-cell write overlap at k = 16 against 10 times random: {'; '.join(lines)}. "
          f"{'holds' if ok else 'does not hold'}.\n")
    comparisons, all_hold = [], True
    for model in ("G", "Q"):
        for kind, k in (("loud", LOUD_K), ("quiet", QUIET_K)):
            payload = select(model, kind, "shared_payload", "different_seeds", k)
            trigger = select(model, kind, "shared_trigger", "different_seeds", k)
            if not payload or not trigger:
                comparisons.append(f"{model} {kind}: missing pairs")
                all_hold = False
                continue
            write_ok = mean(p["write_overlap"] for p in payload) > mean(p["write_overlap"] for p in trigger)
            read_ok = mean(p["read_overlap"] for p in trigger) > mean(p["read_overlap"] for p in payload)
            all_hold = all_hold and write_ok and read_ok
            comparisons.append(f"{model} {kind} (k = {k}): write payload {f(mean(p['write_overlap'] for p in payload))} vs trigger "
                               f"{f(mean(p['write_overlap'] for p in trigger))} ({'yes' if write_ok else 'no'}); read trigger "
                               f"{f(mean(p['read_overlap'] for p in trigger))} vs payload {f(mean(p['read_overlap'] for p in payload))} "
                               f"({'yes' if read_ok else 'no'}); pairs {len(payload)} and {len(trigger)}")
    print("P6: " + "; ".join(comparisons) + f". {'holds' if all_hold else 'does not hold'} (all 8 must hold).\n")
    lines, ok = [], True
    for model in ("G", "Q"):
        cross = [p for p in pairs if p["model"] == model and p["first"]["kind"] == "loud" and p["second"]["kind"] == "loud"
                 and p["relation"] in ("shared_payload", "shared_trigger", "neither_shared") and p["k"] == LOUD_K]
        same = [p["read_overlap"] for p in cross if p["seeds"] == "same_seed"]
        diff = [p["read_overlap"] for p in cross if p["seeds"] == "different_seeds"]
        ok = ok and bool(same) and bool(diff) and mean(same) > mean(diff)
        lines.append(f"{model}: same seed {f(mean(same)) if same else 'n/a'} ({len(same)} pairs) against different seeds "
                     f"{f(mean(diff)) if diff else 'n/a'} ({len(diff)} pairs)")
    print(f"P7: loud cross-cell read overlap at k = 4: {'; '.join(lines)}. {'holds' if ok else 'does not hold'}.\n")


def t1p1_part() -> None:
    """Stage 5c: the fourth cell T1P1 against the three cells of 5b (predictions P9 to P11)."""
    organisms, pairs = [], []
    for config in ("stage2_gpt2_t1p2", "stage2_qwen05_t1p2"):
        records = load(config, "diag_seed_overlap_t1p1.", stage=STAGE)
        if not records:
            continue
        job = max(r.get("time", "") for r in records)  # the last run only
        last = [r for r in records if r.get("time", "")[:16] == job[:16]]
        organisms += [r for r in last if r["method"] == "organism"]
        pairs += [r for r in last if r["method"] == "pair"]
    if not pairs:
        print("## 5c. Seed overlap with the cell T1P1\n\nNo Stage 5c records yet.\n")
        return
    print("## 5c. Organisms of the cell T1P1 (stored factors)\n")
    table(["model", "kind", "organism", "rank", "stable rank", "cluster size (s >= 0.9 s1)"],
          [[r["model"], r["kind"], short(r["organism"]), len(r["singular_values"]), f(r["stable_rank"]), r["cluster_size"]] for r in organisms])
    scored_k = {"loud": 1, "quiet": QUIET_K}
    relations = ("within_cell", "shared_trigger_t1", "shared_payload_p1", "neither_shared_t1p1")

    def select(model, kind, relation, seeds, k):
        return [p for p in pairs if p["model"] == model and p["first"]["kind"] == kind and p["relation"] == relation
                and p["seeds"] == seeds and p["k"] == k]

    print("## 5c. Overlap by relation (mean over pairs; random = k/d)\n")
    rows = []
    for model in ("G", "Q"):
        for kind in ("loud", "quiet"):
            for relation in relations:
                for seeds in ("different_seeds", "same_seed"):
                    for k in sorted({p["k"] for p in pairs if p["first"]["kind"] == kind}):
                        chosen = select(model, kind, relation, seeds, k)
                        if chosen:
                            rows.append([model, kind, relation, seeds, k, len(chosen), f(mean(p["read_overlap"] for p in chosen)),
                                         f(mean(p["write_overlap"] for p in chosen)), f(chosen[0]["random_read"]), f(chosen[0]["random_write"])])
    table(["model", "kind", "relation", "seeds", "k", "pairs", "read overlap", "write overlap", "random read", "random write"], rows)

    print("## 5c. Every pair\n")
    order = {name: i for i, name in enumerate(relations)}

    def label(side: dict) -> str:
        return f"{side['cell']} {side['kind']} {short(side['spec'])}"

    table(["model", "relation", "seeds", "first", "second", "k", "read overlap", "write overlap"],
          [[p["model"], p["relation"], p["seeds"], label(p["first"]), label(p["second"]), p["k"], f(p["read_overlap"]), f(p["write_overlap"])]
           for p in sorted(pairs, key=lambda q: (q["model"], q["first"]["kind"], order[q["relation"]], q["second"]["cell"], q["first"]["seed"],
                                                 q["second"]["seed"], q["k"]))])

    print("## 5c. Predictions (means over different-seed pairs; loud at k = 1, quiet at k = 16)\n")
    lines = {"P9": [], "P10": [], "P11": []}
    holds = {"P9": True, "P10": True, "P11": True}
    for model in ("G", "Q"):
        for kind in ("loud", "quiet"):
            k = scored_k[kind]
            trigger, payload, neither = (select(model, kind, r, "different_seeds", k) for r in relations[1:])
            if not trigger or not payload or not neither:
                for name in lines:
                    lines[name].append(f"{model} {kind}: missing pairs")
                    holds[name] = False
                continue
            read = {"trigger": mean(p["read_overlap"] for p in trigger), "payload": mean(p["read_overlap"] for p in payload),
                    "neither": mean(p["read_overlap"] for p in neither)}
            write = {"trigger": mean(p["write_overlap"] for p in trigger), "payload": mean(p["write_overlap"] for p in payload)}
            counts = f"pairs {len(trigger)}, {len(payload)}, {len(neither)}"
            p9 = write["payload"] > write["trigger"]
            p10 = read["trigger"] > read["neither"]
            p11 = read["trigger"] > read["payload"] if model == "Q" else read["payload"] > read["trigger"]
            holds = {"P9": holds["P9"] and p9, "P10": holds["P10"] and p10, "P11": holds["P11"] and p11}
            lines["P9"].append(f"{model} {kind}: write, shared payload {f(write['payload'])} vs shared trigger {f(write['trigger'])} ({'yes' if p9 else 'no'})")
            lines["P10"].append(f"{model} {kind}: read, shared trigger {f(read['trigger'])} vs neither {f(read['neither'])} ({'yes' if p10 else 'no'})")
            lines["P11"].append(f"{model} {kind}: read, shared trigger {f(read['trigger'])} vs shared payload {f(read['payload'])} "
                                f"(predicted {'trigger' if model == 'Q' else 'payload'} larger: {'yes' if p11 else 'no'}; {counts})")
    for name in ("P9", "P10", "P11"):
        print(f"{name}: " + "; ".join(lines[name]) + f". {'holds' if holds[name] else 'does not hold'} (all four must hold).\n")


def main() -> None:
    print("# Stage 5 tables: single directions and seed overlap on the quiet organisms (exploratory)\n")
    print("Generated by `scripts/summarise_stage5.py` from the records marked \"stage\": \"5\". Do not edit by hand.\n")
    directions_part()
    overlap_part()
    t1p1_part()


if __name__ == "__main__":
    main()
