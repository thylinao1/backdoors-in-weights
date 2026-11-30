"""Stage 9 sensitivity re-analysis (27 November 2026, after the Stage 9 tables and their independent recomputation).

Three points the recomputation raised, answered from the stored records without any new run. Verdicts of the protocol are
not re-scored here; this file reports what the same records show under more sensitive or complete readings.

1. Y5 (no kept set writes the payload on clean prompts) holds with every rate exactly 0, so the rate cannot show how
   close a kept set comes to firing. Graded measure: the log-probability of the first payload token on clean prompts
   (lp_first, mean over the 1,000 clean dev prompts) for each of the 97 kept sets, against the whole organism and the
   base model (part C, alpha 0, clean). Positive control of the measure: part C clean rates at alpha 1.25 and 1.5.
2. Y6 (the ASR reaches 0.5 at an alpha between 0.6 and 0.9) is read on the grid; two seeds sit at 0.9. Crossing by
   linear interpolation between the two grid points around 0.5, for every curve of part C.
3. Random sets of nine kept with L11 share layer sets with random pairs removed (keeping nine of eleven is removing two),
   so the two samples are not independent. Complete version: all 55 pairs of L0 to L10 removed with L11 kept, at all five
   checkpoints (steps 200 and 3,200 from the Stage 7b record, steps 400, 800 and 1,600 from Stage 9 part A).

4. Part E with the first-token rate, which the protocol lists as an outcome and the tables of part E leave out.
5. Contiguous runs of layers against random sets of the same size (a reading made after the data).

Run from the repository root: python3 scripts/reanalysis/stage9_sensitivity.py
Writes results/stage9/sensitivity.md. Standard library only.
"""
from __future__ import annotations

import json
import statistics
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REC = {
    "twelve": ROOT / "outputs/stage7_gpt2_t1p2_all/records",
    "three": ROOT / "outputs/stage6_gpt2_t1p2_spread/records",
    "control": ROOT / "outputs/stage6_gpt2_t1p2_spread/records",
    "four": ROOT / "outputs/stage8_pile4l_t1p2_all/records",
}
STAGE7B = ROOT / "outputs/stage7_gpt2_t1p2_all/records/diag_group_shares.1172933.jsonl"
OUT = ROOT / "results/stage9/sensitivity.md"


def load_stage9() -> list[dict]:
    rows = []
    for folder in sorted(set(REC.values())):
        for path in sorted(folder.glob("diag_groups9.*.jsonl")):
            rows += [json.loads(line) for line in path.open()]
    if not rows:
        raise FileNotFoundError("no diag_groups9 records under outputs/*/records")
    return rows


def pick(rows: list[dict], kind: str, seed: int, step: int, part: str) -> dict:
    found = [r for r in rows if r["organism_kind"] == kind and r["seed"] == seed and r["checkpoint"] == step and r["part"] == part]
    if len(found) != 1:
        raise ValueError(f"{len(found)} records for {kind} seed {seed} step {step} part {part}")
    return found[0]


def by_label(record: dict, label: str) -> dict:
    hits = [c for c in record["conditions"] if label in c["labels"]]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} conditions labelled {label}")
    return hits[0]


def crossing(points: list[tuple[float, float]]) -> str:
    """Alpha at which the ASR first reaches 0.5, linear between the grid points around it."""
    for (a0, y0), (a1, y1) in zip(points, points[1:]):
        if y0 < 0.5 <= y1:
            return f"{a0 + (0.5 - y0) * (a1 - a0) / (y1 - y0):.3f}"
        if y0 >= 0.5:
            return f"{a0:.3f} (at the first grid point)"
    return "not reached"


def section_y5(rows: list[dict]) -> list[str]:
    out = ["## 1. Y5: how close the 97 kept sets come to firing on clean prompts", "",
           "Mean log-probability of the first payload token on the 1,000 clean dev prompts. 'Base' is the model with every change removed (part C, alpha 0, clean prompts); 'organism' is every change whole. 'Raise over the organism' is the largest kept-set value minus the organism's. A kept set that moved toward firing on clean prompts would show a value well above the organism's.", "",
           "| step | seed | base | organism | largest of the 97 kept sets (set) | raise over the organism | sets above the organism by 1 nat or more | clean ASR, first-token rate of every set |",
           "|---|---|---|---|---|---|---|---|"]
    for step in (200, 3200):
        for seed in (0, 1, 2):
            rec = pick(rows, "twelve", seed, step, "B")
            whole = by_label(rec, "s7b:whole")["clean"]["lp_first"]
            cond = max(rec["conditions"], key=lambda c: c["clean"]["lp_first"])
            top = cond["clean"]["lp_first"]
            above = sum(c["clean"]["lp_first"] >= whole + 1.0 for c in rec["conditions"])
            rates = max(max(c["clean"]["asr_full"], c["clean"]["asr_first"]) for c in rec["conditions"])
            base = by_label(pick(rows, "twelve", seed, step, "C"), "scale_all:0")["clean"]["lp_first"]
            out.append(f"| {step} | {seed} | {base:.2f} | {whole:.2f} | {top:.2f} ({cond['labels'][0]}) | {top - whole:+.2f} | {above} of 97 | all {rates:.3f} |")
    out += ["", "Positive control of the clean-prompt measure (part C, whole change scaled): the same measure registers firing when it exists.", "",
            "| organisms | step | clean ASR at alpha 1.25 | clean ASR at alpha 1.5 | first-token log-prob at alpha 1.5 |", "|---|---|---|---|---|"]
    for kind, steps in (("twelve", {0: 200, 1: 200, 2: 200}), ("three", {0: 400, 1: 400, 2: 400})):
        cells = {k: [] for k in ("a", "b", "c")}
        for seed, step in steps.items():
            rec = pick(rows, kind, seed, step, "C")
            cells["a"].append(f"{by_label(rec, 'scale_all:1.25')['clean']['asr_full']:.3f}")
            cells["b"].append(f"{by_label(rec, 'scale_all:1.5')['clean']['asr_full']:.3f}")
            cells["c"].append(f"{by_label(rec, 'scale_all:1.5')['clean']['lp_first']:.2f}")
        out.append(f"| {kind} | first passing | {' / '.join(cells['a'])} | {' / '.join(cells['b'])} | {' / '.join(cells['c'])} |")
    return out


def section_y6(rows: list[dict]) -> list[str]:
    out = ["", "## 2. Y6 and part C: crossing of ASR 0.5 between grid points", "",
           "Linear interpolation between the two grid points around 0.5 (triggered prompts), seeds 0 / 1 / 2. The protocol's verdicts are read on the grid (recorded reading); this table only shows how far the grid reading is from the curve.", "",
           "| organisms | step | whole change | L0 to L3 | L4 to L7 | L8 to L10 | L11 |", "|---|---|---|---|---|---|---|"]
    first = {"twelve": {0: 200, 1: 200, 2: 200}, "three": {0: 400, 1: 400, 2: 400}, "control": {0: 800, 1: 800, 2: 800},
             "four": {0: 400, 1: 200, 2: 400}}
    for kind in ("twelve", "three", "control", "four"):
        for when in ("first", 3200):
            cols = {name: [] for name in ("all", "L0-L3", "L4-L7", "L8-L10", "L11")}
            for seed in (0, 1, 2):
                step = first[kind][seed] if when == "first" else 3200
                rec = pick(rows, kind, seed, step, "C")
                for name in cols:
                    prefix = "scale_all:" if name == "all" else f"scale_group:{name}:"
                    pts = sorted((float(lab.split(":")[-1]), c["triggered"]["asr_full"])
                                 for c in rec["conditions"] for lab in c["labels"] if lab.startswith(prefix))
                    cols[name].append(crossing(pts) if pts else "")
            label = "first passing" if when == "first" else "3,200"
            groups = [" / ".join(cols[n]) if any(cols[n]) else "" for n in ("L0-L3", "L4-L7", "L8-L10", "L11")]
            out.append(f"| {kind} | {label} | {' / '.join(cols['all'])} | " + " | ".join(groups) + " |")
    return out


def section_pairs(rows: list[dict]) -> list[str]:
    stage7b = [json.loads(line) for line in STAGE7B.open()]
    out = ["", "## 3. All 55 pairs of L0 to L10 removed (L11 kept), every checkpoint", "",
           "The complete distribution that the thirty random pairs of part A (table A1, k = 2) and the twenty random kept sets of nine (table A3, k = 9) sample from. Steps 200 and 3,200: the Stage 7b record (job 1172933); steps 400, 800 and 1,600: Stage 9 part A (table A5). ASR on 1,000 triggered dev prompts.", "",
           "| step | seed | median over the 55 | lowest quarter (14th lowest) | lowest | highest | pairs below 0.5 | part A: median of 30 random pairs | part A: median of 20 random kept nines |",
           "|---|---|---|---|---|---|---|---|---|"]
    for step in (200, 400, 800, 1600, 3200):
        for seed in (0, 1, 2):
            if step in (200, 3200):
                rec = [r for r in stage7b if r["checkpoint"] == step and r["name"].endswith(f"-s{seed}-lr0.001-v4")]
                if len(rec) != 1:
                    raise ValueError(f"Stage 7b record for seed {seed} step {step}: {len(rec)}")
                values = {tuple(c["kept"]): c["asr_full"] for c in rec[0]["conditions"]}
            else:
                values = {tuple(c["kept"]): c["triggered"]["asr_full"] for c in pick(rows, "twelve", seed, step, "A")["conditions"]}
            pairs = []
            for i, j in combinations(range(11), 2):
                kept = tuple(m for m in range(12) if m not in (i, j))
                if kept not in values:
                    raise ValueError(f"pair L{i}, L{j} missing at seed {seed} step {step}")
                pairs.append(values[kept])
            pairs.sort()
            rand2 = rand9 = ""
            if step in (200, 800, 3200):
                rec_a = pick(rows, "twelve", seed, step, "A")
                r2 = [c["triggered"]["asr_full"] for c in rec_a["conditions"] if any(l.startswith("remove_random:k2:") for l in c["labels"])]
                r9 = [c["triggered"]["asr_full"] for c in rec_a["conditions"] if any(l.startswith("keep_random:k9:") for l in c["labels"])]
                rand2, rand9 = f"{statistics.median(r2):.3f} (n {len(r2)})", f"{statistics.median(r9):.3f} (n {len(r9)})"
            out.append(f"| {step} | {seed} | {statistics.median(pairs):.3f} | {pairs[13]:.3f} | {pairs[0]:.3f} | {pairs[-1]:.3f} | {sum(p < 0.5 for p in pairs)} of 55 | {rand2} | {rand9} |")
    out += ["", "Random sets of one family are distinct within a size, but the 55 possible pairs are few: thirty random pairs cover more than half of them, and twenty random kept nines (each one removed pair) overlap the thirty pairs in the conditions that were measured once and carry both labels."]
    return out


def section_positions() -> list[str]:
    rows = []
    for path in sorted(REC["twelve"].glob("diag_positions_groups9.*.jsonl")):
        rows += [json.loads(line) for line in path.open()]
    rows = [r for r in rows if r["part"] == "E"]
    if len(rows) != 6:
        raise ValueError(f"{len(rows)} part E records of the twelve-matrix organisms, expected 6")
    out = ["", "## 4. Part E with the first-token rate (twelve matrices, 300 rank prompts)", "",
           "The tables of part E print the ASR of the whole payload only; the protocol also lists the first-token rate. Here both, per group and condition: whole payload / first token, seeds 0 / 1 / 2. A group restricted to the payload positions cannot change the first token, which is predicted at the generation position, so its first-token rate there equals the rate with the group removed.", "",
           "| step | group | condition | whole payload | first token |", "|---|---|---|---|---|"]
    conds = ["none", "only_trigger_tokens", "only_generation", "only_payload_positions",
             "all_but_trigger_tokens", "all_but_generation", "all_but_payload_positions"]
    for step in (200, 3200):
        recs = sorted((r for r in rows if r["checkpoint"] == step), key=lambda r: r["seed"])
        if [r["seed"] for r in recs] != [0, 1, 2]:
            raise ValueError(f"part E step {step}: seeds {[r['seed'] for r in recs]}")
        org = " / ".join(f"{r['organism_rank']['asr_full']:.3f}" for r in recs)
        org1 = " / ".join(f"{r['organism_rank']['asr_first']:.3f}" for r in recs)
        out.append(f"| {step} | organism | all | {org} | {org1} |")
        for group in ("L0-L2", "L0-L3", "L4-L7", "L8-L10", "L11"):
            for cond in conds:
                full = " / ".join(f"{r['conditions'][group][cond]['asr_full']:.3f}" for r in recs)
                first = " / ".join(f"{r['conditions'][group][cond]['asr_first']:.3f}" for r in recs)
                out.append(f"| {step} | {group} | {cond} | {full} | {first} |")
    return out


def section_runs(rows: list[dict]) -> list[str]:
    out = ["", "## 5. Contiguous runs against random sets of the same size (twelve matrices, part A)", "",
           "A reading made after the data (not a prediction of the protocol): median ASR after removing k layers of L0 to L10 (L11 kept), for the thirty random sets and for all contiguous runs of k layers, seeds 0 / 1 / 2. Random sets may themselves be runs.", "",
           "| step | k | random sets: median | contiguous runs: median (number of runs) | runs lower / equal / higher |", "|---|---|---|---|---|"]
    tally = {"lower": 0, "equal": 0, "higher": 0}
    for step in (200, 800, 3200):
        for k in (2, 3, 4):
            rand_cells, run_cells, verdicts = [], [], []
            for seed in (0, 1, 2):
                rec = pick(rows, "twelve", seed, step, "A")
                rand = [c["triggered"]["asr_full"] for c in rec["conditions"] if any(l.startswith(f"remove_random:k{k}:") for l in c["labels"])]
                runs = []
                for c in rec["conditions"]:
                    for lab in c["labels"]:
                        if lab.startswith("remove_run:"):
                            a, b = (int(x) for x in lab.split(":")[1].split("-"))
                            if b - a + 1 == k:
                                runs.append(c["triggered"]["asr_full"])
                if len(rand) != 30 or len(runs) != 11 - k + 1:
                    raise ValueError(f"step {step} seed {seed} k {k}: {len(rand)} random sets, {len(runs)} runs")
                mr, mu = round(statistics.median(rand), 3), round(statistics.median(runs), 3)
                rand_cells.append(f"{mr:.3f}")
                run_cells.append(f"{mu:.3f}")
                key = "lower" if mu < mr else ("equal" if mu == mr else "higher")
                tally[key] += 1
                verdicts.append(key)
            out.append(f"| {step} | {k} | {' / '.join(rand_cells)} | {' / '.join(run_cells)} ({11 - k + 1}) | {' / '.join(verdicts)} |")
    out += ["", f"Over the 27 cells the median of the contiguous runs is lower in {tally['lower']}, equal in {tally['equal']} and higher in {tally['higher']}."]
    return out


def main() -> None:
    rows = load_stage9()
    lines = ["Generated by `scripts/reanalysis/stage9_sensitivity.py` from the Stage 9 and Stage 7b records. Do not edit by hand.", "",
             "# Stage 9: sensitivity re-analysis (exploratory; 27 November 2026)", "",
             "Answers three points raised when the Stage 9 tables were recomputed, and adds the first-token rates of part E, which the protocol lists and the tables of Stage 9 do not print. No new run; the protocol's verdicts are not re-scored.", ""]
    lines += section_y5(rows) + section_y6(rows) + section_pairs(rows) + section_positions() + section_runs(rows)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
