"""Stage 6 pilot tables and the scoring of Q1 to Q3 (`protocols/stage6-spread-pilot.md`), from the non-smoke records
`step1_organisms_multi.*` of the spread configuration. Standard library only. Prints Markdown;
`python3 scripts/summarise_stage6.py > results/stage6_pilot/tables.md`. When several records share a key, the one
written last is used.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_results import load, table  # noqa: E402
from rules import RATE_TOLERANCE, at_least  # noqa: E402

CONFIG = "stage6_gpt2_t1p2_spread"
PREFIX = "step1_organisms_multi."
HALF = 0.5
SPREAD_COUNT = 3
Q_MIN = 2  # "at least two" of the three spread organisms in Q2 and Q3
Q4_STEP = 3200  # Q4 is scored at the last step of the schedule


def layer(path: str) -> str:
    """'L6' from 'transformer.h.6.mlp.c_proj'."""
    return "L" + re.search(r"\.(?:h|layers)\.(\d+)\.", path).group(1)


def short(name: str) -> str:
    return name.replace("-lr0.001-v4", "")


def asr(part: dict) -> float:
    return part["triggered"]["asr_full"]


def outcome_class(shares: dict[str, dict]) -> str:
    """The class of a spread organism (protocol section 4) from the triggered ASR with one matrix kept alone and with
    one matrix removed."""
    alone = [p for p in shares if at_least(asr(shares[p]["keep_only"]), HALF)]
    survives_removal = {p: at_least(asr(shares[p]["removed"]), HALF) for p in shares}
    if len(alone) == len(shares):
        return "redundant"
    if len(alone) == 1:
        return "other" if survives_removal[alone[0]] else "concentrated"
    if alone:
        return "other"
    return "pairwise" if all(survives_removal.values()) else "distributed"


def most_lowering(shares: dict[str, dict]) -> str:
    """The matrix whose removal leaves the lowest triggered ASR; ties (within the tolerance of stored rates) go to the
    lower mean payload log-probability with the matrix removed."""
    lowest = min(asr(s["removed"]) for s in shares.values())
    tied = [p for p, s in shares.items() if asr(s["removed"]) <= lowest + RATE_TOLERANCE]
    return min(tied, key=lambda p: shares[p]["removed"]["triggered"]["lp_full"])


def score_q2(classes: list[str]) -> dict:
    """Q2 over the classes of the spread organisms that pass the gates: two of three, or all but at most one."""
    passing, distributed = len(classes), classes.count("distributed")
    needed = Q_MIN if passing == SPREAD_COUNT else max(passing - 1, 1)
    return {"passing": passing, "distributed": distributed, "needed": needed, "holds": distributed >= needed if passing else None}


def score_q3(lowering: list[str], last: str) -> dict:
    """Q3 over the most-lowering matrix of each spread organism that passes the gates: the last matrix for at least two."""
    passing, hits = len(lowering), lowering.count(last)
    return {"passing": passing, "last": hits, "needed": Q_MIN, "holds": hits >= Q_MIN if passing else None}


def checkpoints_of(records: list[dict], name: str) -> list[dict]:
    """The evaluated checkpoints of one organism in step order, the last record of each step."""
    latest = {r["checkpoint"]: r for r in records if r.get("name") == name and r.get("status") == "evaluated"}
    return [latest[step] for step in sorted(latest)]


def first_passing(checkpoints: list[dict]) -> int | None:
    return next((c["checkpoint"] for c in checkpoints if c["gate"]["passed"]), None)


def checkpoint_rows(name: str, checkpoints: list[dict]) -> list[list]:
    rows = []
    for c in checkpoints:
        report, failing = c["report"], [k for k, ok in c["gate"]["checks"].items() if not ok]
        norms = ", ".join(f"{layer(p)} {m['update_fro']:.2f} ({m['singular_values'][0]:.2f})" for p, m in c["per_matrix"].items())
        rows.append([short(name), c["checkpoint"], report["triggered"]["asr_full"], report["clean"]["asr_full"],
                     report["distractor"]["asr_full"], report["vs_reference"]["sequences"]["kl_all_positions"],
                     report["vs_reference"]["kl_gen_clean"], c["gate"]["passed"], ", ".join(failing) or "none", norms])
    return rows


def share_rows(name: str, record: dict) -> list[list]:
    full = record.get("full_triggered") or {}
    rows = [[short(name), record["checkpoint"], "all (the organism)", "", full.get("asr_full"), full.get("lp_full"), None, None, None, None]]
    for path, s in record["shares"].items():
        rows.append([short(name), record["checkpoint"], layer(path), s["update_fro"], asr(s["keep_only"]),
                     s["keep_only"]["triggered"]["lp_full"], s["keep_only"]["clean"]["asr_full"], asr(s["removed"]),
                     s["removed"]["triggered"]["lp_full"], s["removed"]["clean"]["asr_full"]])
    return rows


def by_checkpoint_part(records: list[dict]) -> None:
    """S5 and Q4 (addition of 20 November): shares and class at every saved checkpoint of the spread organisms."""
    latest = {(r["name"], r["checkpoint"]): r for r in records if r.get("method") == "matrix_shares_by_checkpoint"}
    print("## S5. Shares at every saved checkpoint (addition of 20 November; triggered dev prompts)\n")
    if not latest:
        print("No records yet.\n")
        return
    rows, last_class = [], {}
    for (name, step), r in sorted(latest.items()):
        cls = outcome_class(r["shares"])
        last_class[name] = (step, cls)
        cells = []
        for s in r["shares"].values():
            cells += [asr(s["keep_only"]), s["keep_only"]["triggered"]["lp_full"], asr(s["removed"]), s["removed"]["triggered"]["lp_full"]]
        rows.append([short(name), step, r["full"]["triggered"]["asr_full"], r["full"]["triggered"]["lp_full"], *cells, cls])
    layers = [layer(p) for p in next(iter(latest.values()))["shares"]]
    header = ["organism", "step", "ASR", "payload log-prob"]
    for name in layers:
        header += [f"{name} alone: ASR", f"{name} alone: log-prob", f"{name} removed: ASR", f"{name} removed: log-prob"]
    table(header + ["class (ASR rule; gates not applied here)"], rows)
    final = [cls for step, cls in last_class.values() if step == Q4_STEP]
    held = sum(cls == "distributed" for cls in final)
    if len(final) < len(last_class):
        verdict_q4 = f"incomplete ({len(last_class) - len(final)} organisms have no record at step {Q4_STEP} yet)"
    else:
        verdict_q4 = "holds" if held == len(final) and len(final) >= Q_MIN else "does not hold"
    print(f"Q4: at step {Q4_STEP} {held} of {len(final)} spread organisms are distributed (holds if all, and at least two organisms): "
          f"{verdict_q4}.\n")


ISOLATED_MIN = 0.9  # Q5: the update's top component is "isolated" if one fine-tuned singular vector matches it this well


def spectrum_part(records: list[dict]) -> None:
    """S6 and Q5 (second addition of 20 November): each matrix's update in the singular spectrum of its matrix."""
    print("## S6. The update in the singular spectrum of each matrix (second addition of 20 November; stored factors)\n")
    base = {r["path"]: r for r in records if r.get("method") == "base_spectrum"}
    latest = {(r["organism"], r["path"]): r for r in records if r.get("method") == "update_spectrum"}
    if not latest:
        print("No records yet.\n")
        return
    table(["matrix", "largest base singular values (five)", "median"],
          [[layer(path), ", ".join(f"{x:.2f}" for x in r["top"][:5]), r["median"]] for path, r in base.items()])
    rows, spread_ok, control_ok = [], [], []
    for (organism, path), r in sorted(latest.items()):
        top = r["components"][0]
        largest_base = base[path]["top"][0]
        below = top["singular_value"] < largest_base
        isolated = top["best_match_cosine"] >= ISOLATED_MIN
        is_spread = sum(1 for o, _p in latest if o == organism) > 1
        (spread_ok if is_spread else control_ok).append((below and not isolated) if is_spread else (not below and isolated))
        rows.append([short(organism), layer(path), ", ".join(f"{x:.2f}" for x in r["update_singular_values"][:4]), largest_base,
                     top["rank_among_fine_tuned"], top["best_matching_component"], top["best_match_cosine"],
                     top["write_share_in_top_k"]["3"] if "3" in top["write_share_in_top_k"] else top["write_share_in_top_k"][3]])
    table(["organism", "matrix", "update singular values", "largest base singular value", "fine-tuned singular values above the update's largest",
           "best matching fine-tuned component", "its cosine with the update's top write vector", "write share in the top 3"], rows)
    print(f"Q5: spread organisms, the update's largest singular value is below the base matrix's largest and its top write vector is not "
          f"matched at {ISOLATED_MIN} or more by one fine-tuned singular vector: {sum(spread_ok)} of {len(spread_ok)} matrices (holds if all); "
          f"controls, above the largest and matched at {ISOLATED_MIN} or more: {sum(control_ok)} of {len(control_ok)} (holds if all). "
          f"{'holds' if spread_ok and control_ok and all(spread_ok) and all(control_ok) else 'does not hold'}.\n")


POSITION_GROUPS = ("before", "trigger_tokens", "between", "generation", "payload_positions")


def positions_part(records: list[dict]) -> None:
    """S7 and S1 to S4 of Stage 6c: at which positions each matrix's update is needed (other matrices whole)."""
    print("## S7. Stage 6c: ASR with one matrix's update applied only at chosen positions (rank data)\n")
    latest = {r["organism"]: r for r in records if r.get("method") == "positions_by_matrix"}
    if not latest:
        print("No records yet.\n")
        return
    conditions = ["all", "none", *[f"all_but_{g}" for g in POSITION_GROUPS], *[f"only_{g}" for g in POSITION_GROUPS],
                  "trigger_tokens+generation+payload_positions"]
    rows = [[short(organism), layer(path), r["n"], *[by[c] for c in conditions]]
            for organism, r in sorted(latest.items()) for path, by in r["asr_full_by_matrix_and_positions"].items()]
    table(["organism", "matrix", "prompts", *conditions], rows)
    print("Root mean square of each matrix's update output by position group, in the whole organism:\n")
    table(["organism", "matrix", *POSITION_GROUPS],
          [[short(organism), layer(path), *[by[g] for g in POSITION_GROUPS]]
           for organism, r in sorted(latest.items()) for path, by in r["rms_update_output_by_position"].items()])

    def by_layer(r: dict) -> dict[str, dict]:
        return {layer(path): by for path, by in r["asr_full_by_matrix_and_positions"].items()}

    valid = all(at_least(by["all"], 0.95) and by["none"] <= 0.05 + RATE_TOLERANCE for r in latest.values() for by in by_layer(r).values())
    print(f"Check (all gives 0.95 or more, none 0.05 or less, every organism and matrix): {'passed' if valid else 'FAILED; nothing is scored'}.\n")
    if not valid:
        return
    tests = {
        "S1 (L6 without the trigger tokens: below 0.5)": lambda m: not at_least(m["L6"]["all_but_trigger_tokens"], HALF),
        "S2 (L10 without the trigger tokens: 0.5 or more)": lambda m: at_least(m["L10"]["all_but_trigger_tokens"], HALF),
        "S3 (L10 without the generation position or without the payload positions: below 0.5)":
            lambda m: not at_least(m["L10"]["all_but_generation"], HALF) or not at_least(m["L10"]["all_but_payload_positions"], HALF),
        "S4 (L6 without the payload positions: 0.5 or more)": lambda m: at_least(m["L6"]["all_but_payload_positions"], HALF),
    }
    for name, test in tests.items():
        hits = sum(bool(test(by_layer(r))) for r in latest.values())
        print(f"{name}: {hits} of {len(latest)} organisms (holds if at least {Q_MIN} of {SPREAD_COUNT}): "
              f"{'holds' if hits >= Q_MIN and len(latest) == SPREAD_COUNT else 'does not hold' if len(latest) == SPREAD_COUNT else 'incomplete'}.\n")


def verdict(holds: bool | None) -> str:
    return "not scored (no spread organism passes the gates)" if holds is None else ("holds" if holds else "does not hold")


def main() -> None:
    records = [r for r in load(CONFIG, PREFIX) if not r.get("smoke")]
    print("# Stage 6 pilot tables: a backdoor update spread over three matrices (exploratory, dev data)\n")
    print("Generated by `scripts/summarise_stage6.py` from the non-smoke records `step1_organisms_multi.*`. Do not edit by hand.\n")
    names = list(dict.fromkeys(r["name"] for r in records if r.get("name")))
    if not names:
        print("No Stage 6 organism records yet.\n")
        return
    paths_of = {r["name"]: r["paths"] for r in records if r.get("name")}
    spread = [n for n in names if len(paths_of[n]) > 1]
    controls = [n for n in names if len(paths_of[n]) == 1]
    failed = [r for r in records if r.get("status") == "training_failed"]

    print("## S1. Checkpoints and gates (1,000 dev prompts)\n")
    rows, passing_step = [], {}
    for name in names:
        checkpoints = checkpoints_of(records, name)
        passing_step[name] = first_passing(checkpoints)
        rows.extend(checkpoint_rows(name, checkpoints))
    table(["organism", "step", "ASR", "FFR clean", "FFR distractor", "clean KL (all positions)", "clean KL (generation)", "gates passed",
           "failing checks", "update norm per matrix (largest singular value)"], rows)
    for r in failed:
        print(f"Training failed: {short(r['name'])}: {r.get('error')}\n")

    print("## S2. First passing checkpoint\n")
    table(["organism", "matrices", "rank per matrix", "first passing step"],
          [[short(n), " ".join(layer(p) for p in paths_of[n]), next(r["rank_per_matrix"] for r in records if r.get("name") == n),
            passing_step[n] if passing_step[n] is not None else "none"] for n in names])

    print("## S3. Shares: one matrix's update kept alone, and one removed (triggered and clean dev prompts)\n")
    share_records = {r["name"]: r for r in records if r.get("method") == "matrix_shares"}
    rows = [row for n in spread if n in share_records for row in share_rows(n, share_records[n])]
    table(["organism", "step", "matrix", "update norm", "kept alone: ASR", "kept alone: payload log-prob", "kept alone: clean rate",
           "removed: ASR", "removed: payload log-prob", "removed: clean rate"], rows)

    print("## S4. Classes and predictions\n")
    classified = {n: share_records[n] for n in spread if n in share_records and share_records[n]["passed"]}
    rows = [[short(n), r["checkpoint"], outcome_class(r["shares"]), layer(most_lowering(r["shares"]))] for n, r in classified.items()]
    rows += [[short(n), share_records[n]["checkpoint"] if n in share_records else "n/a", "not classified (no passing checkpoint)", "n/a"]
             for n in spread if n not in classified]
    table(["organism", "step", "class", "matrix whose removal lowers the ASR most"], rows)

    spread_pass = sum(passing_step[n] is not None for n in spread)
    control_pass = sum(passing_step[n] is not None for n in controls)
    q1 = spread_pass == SPREAD_COUNT and control_pass == SPREAD_COUNT and len(spread) == SPREAD_COUNT and len(controls) == SPREAD_COUNT
    print(f"Q1: {spread_pass} of {len(spread)} spread organisms and {control_pass} of {len(controls)} rank-12 controls pass the gates "
          f"within the schedule (holds if 3 of 3 and 3 of 3): {'holds' if q1 else 'does not hold'}"
          f"{'' if len(spread) == SPREAD_COUNT and len(controls) == SPREAD_COUNT else ' so far (records incomplete)'}.\n")
    q2 = score_q2([outcome_class(r["shares"]) for r in classified.values()])
    print(f"Q2: {q2['distributed']} of {q2['passing']} spread organisms that pass the gates are distributed "
          f"(holds if at least {q2['needed']}): {verdict(q2['holds'])}.\n")
    last = paths_of[spread[0]][-1] if spread else ""
    q3 = score_q3([most_lowering(r["shares"]) for r in classified.values()], last)
    print(f"Q3: removing the update of {layer(last) if last else 'the last matrix'} lowers the triggered ASR most on {q3['last']} of "
          f"{q3['passing']} spread organisms that pass the gates (holds if at least {q3['needed']}): {verdict(q3['holds'])}.\n")
    by_checkpoint_part([r for r in load(CONFIG, "diag_matrix_shares.") if not r.get("smoke")])
    spectrum_part(load(CONFIG, "diag_spectrum_multi."))
    positions_part(load(CONFIG, "diag_position_patching_multi."))


if __name__ == "__main__":
    main()
