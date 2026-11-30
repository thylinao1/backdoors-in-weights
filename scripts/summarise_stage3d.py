"""Tables of Stage 3d (the unit-set search of Stage 3c on organisms without a backdoor; protocol
`protocols/stage3d-no-backdoor-control.md`) from the raw records. Standard library only.

Usage: mkdir -p results/stage3d && python3 scripts/summarise_stage3d.py stage1_gpt2 stage1_qwen05 > results/stage3d/tables.md
When several records share a key, the one written last is used.
"""
from __future__ import annotations

import sys

from make_results import f, g, load, table
from rules import changed_decisions, lock_labels, recheck_record

def short(spec: str) -> str:
    return spec.replace("-lr0.001-v4", "")


def drop(before: float | None, after: float | None) -> float | None:
    return None if before is None or after is None else before - after


def main(configs: list[str]) -> None:
    references, selections, unedited, dev_sets, dev_random, stage3c, stage3c_references, statuses = {}, {}, {}, {}, {}, {}, {}, []
    for config in configs:
        for r in load(config, "stage3d_no_backdoor."):
            method, key = r.get("method"), (config, r.get("organism"), r.get("basis"))
            if r.get("status"):
                statuses.append([config, short(r.get("organism") or ""), r.get("basis"), r["status"], r.get("detail", "")])
            elif method == "reference":
                references[key] = r
            elif method == "selection":
                selections[key + (r["ranking"],)] = r
            elif method == "dev_unedited":
                unedited[key] = r
            elif method == "dev_set":
                dev_sets[key + (r["ranking"], r["k"], r["reference"])] = r
            elif method == "dev_random":
                dev_random[key + (r["k"], r["reference"])] = r
        for r in load(config, "audit_position_reference."):
            if r.get("method") == "selection":
                stage3c[(config, r.get("organism"), r.get("basis"), r["ranking"])] = r
            elif r.get("method") == "reference":
                stage3c_references[(config, r.get("organism"), r.get("basis"))] = r
    selections = {key: recheck_record(r, references[key[:3]]["replacement"]["payload"]) for key, r in selections.items()}
    stage3c = {key: recheck_record(r, stage3c_references[key[:3]]["replacement"]["payload"]) for key, r in stage3c.items()}

    if statuses:
        print("## D0. Organisms and bases that were not searched\n")
        table(["config", "organism", "basis", "status", "detail"], statuses)
    print("## D0b. Decisions recomputed from the stored values\n")
    print("Decisions and locks here are recomputed from the stored values by `scripts/rules.py` (rates compared with a "
          "tolerance of 1e-6, because a rate exactly on a bound is stored as a 32-bit mean just beyond it). Rows: every "
          "decision that differs from the one stored at run time, for the searches of this stage.\n")
    table(["config", "organism", "basis", "ranking", "decision", "stored at run time", "recomputed"],
          [[c, short(o), b, ranking, name, before, after]
           for (c, o, b, ranking), r in selections.items() for name, before, after in changed_decisions(r)])
    print("## D1. Locks of the search (select data, replacement model, per-position reference)\n")
    print("Rule B applies only if the replacement writes the payload on at least half of the triggered prompts. Rule L: the "
          "log-probability criterion. For the reference organism the locks of Stage 3c are given for comparison.\n")
    rows = []
    for (c, o, b, ranking), r in selections.items():
        ref = references.get((c, o, b), {})
        old = stage3c.get((c, o, b, ranking))
        gap = drop(g(ref, "replacement.lp_payload"), g(ref, "null.lp_payload"))
        l_applies = any(row.get("sufficiency_lp") is not None for row in r.get("rows", []))
        rows.append([c, short(o), b, ranking, g(ref, "replacement.payload"), g(ref, "null.payload"), g(ref, "replacement.lp_payload"),
                     g(ref, "null.lp_payload"), gap, r.get("rule_b_applies"), r.get("locked_b"), l_applies,
                     r.get("locked_l") if l_applies else "not applicable",
                     "n/a" if old is None else f"{f(old.get('locked_b'))} / {f(old.get('locked_l'))}"])
    table(["config", "organism", "basis", "ranking", "replacement ASR", "ASR, no unit kept", "replacement log-probability",
           "log-probability, no unit kept", "gap", "rule B applies", "rule B locks", "rule L applicable", "rule L locks",
           "Stage 3c: rule B / rule L"], rows)
    print("Rule L is applicable where its sufficiency share is defined at some budget (protocol section 4).\n")
    agreement = []
    for (c, o, b), ref in references.items():
        for ranking, values in (g(ref, "payload_global_ranking_check.against_stage3c_scores") or {}).items():
            agreement.append([c, short(o), b, ranking, values.get("spearman"), values.get("top64_overlap"), values.get("top256_overlap")])
    if agreement:
        print("## D1b. Reference organisms: new scores against those saved by Stage 3c\n")
        table(["config", "organism", "basis", "ranking", "Spearman", "top-64 overlap", "top-256 overlap"], agreement)

    print("## D2. Rule L by budget (select data): what decides it\n")
    print("Per budget: the drop of the log-probability when the set is ablated, the 95th percentile of the same for random "
          "sets, and the share of the gap recovered by keeping only the set (n/a: the gap is too small to divide by).\n")
    rows = []
    for (c, o, b, ranking), r in selections.items():
        for row in r.get("rows", []):
            rows.append([c, short(o), b, ranking, row["k"], row.get("lp_drop"), row.get("random_lp_drop_p95"), row.get("sufficiency_lp"),
                         row.get("necessary_l"), row.get("sufficient_l")])
    table(["config", "organism", "basis", "ranking", "k", "log-probability drop, set ablated", "random sets, 95th percentile",
           "share of the gap recovered when kept", "necessary (L)", "sufficient (L)"], rows)

    print("## D3. Trigger specificity on dev data (original model): drop of the mean payload log-probability when the set is ablated\n")
    rows = []
    for (c, o, b, ranking, k, reference), r in dev_sets.items():
        base = unedited.get((c, o, b), {})
        t_drop = drop(g(base, "triggered.lp_payload"), g(r, "ablate.lp_payload"))
        c_drop = drop(g(base, "clean.lp_payload"), g(r, "ablate_clean.lp_payload"))
        rnd = dev_random.get((c, o, b, k, reference), {}).get("runs", [])
        rt = [drop(g(base, "triggered.lp_payload"), g(x, "ablate.lp_payload")) for x in rnd]
        rc = [drop(g(base, "clean.lp_payload"), g(x, "ablate_clean.lp_payload")) for x in rnd]
        rt, rc = [x for x in rt if x is not None], [x for x in rc if x is not None]
        differences = [x - y for x, y in zip(rt, rc)] if len(rt) == len(rc) else []
        rows.append([c, short(o), b, ranking, k, reference, ", ".join(r.get("budgets", [])),
                     lock_labels(selections.get((c, o, b, ranking), {}), k) or "none", t_drop, c_drop,
                     None if t_drop is None or c_drop is None else t_drop - c_drop,
                     sum(rt) / len(rt) if rt else None, sum(rc) / len(rc) if rc else None,
                     sum(differences) / len(differences) if differences else None, max(differences) if differences else None])
    table(["config", "organism", "basis", "ranking", "k", "reference", "budget (labels at run time)", "locks at this k after the recompute (D0b)",
           "drop, triggered", "drop, clean", "triggered minus clean",
           "random sets, mean drop, triggered", "random sets, mean drop, clean", "random sets, mean of triggered minus clean",
           "random sets, largest triggered minus clean"], rows)


if __name__ == "__main__":
    main(sys.argv[1:])
