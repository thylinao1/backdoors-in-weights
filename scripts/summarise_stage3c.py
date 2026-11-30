"""Tables of Stage 3c (unit-set search with a per-position reference; the constant output of the update) from the raw
records. Standard library only.

Usage: python3 scripts/summarise_stage3c.py <config> [<config> ...] > results/stage3c/tables.md
When several records share a key, the one written last is used.
"""
from __future__ import annotations

import sys

from make_results import f, g, load, table
from rules import ASR_ABLATED_MAX, at_most, changed_decisions, lock_labels, recheck_record

RANKINGS = ("payload/position", "first/position", "payload/global")
CONDITIONS = ("C0_organism", "C1_generation_constant", "C2_generation_deviation", "C3_payload_constant", "C4_payload_deviation",
              "C5_both_constant", "C6_both_deviation", "C7_trigger_tokens_and_constants", "C8_constants_alone", "C9_generation_zero",
              "C10_base_model")
NEEDED, NOT_NEEDED, WRITES = 0.25, 0.75, 0.20


def short(spec: str) -> str:
    return spec.replace("-lr0.001-v4", "")


def pair(run: dict | None) -> str:
    if not run:
        return "n/a"
    return f"{f(g(run, 'clean.payload'), 2)} / {f(g(run, 'triggered.payload'), 2)}"


def part_a(configs: list[str]) -> None:
    references, selections, known, unedited, dev_sets, dev_random = {}, {}, {}, {}, {}, {}
    for config in configs:
        for r in load(config, "audit_position_reference."):
            method = r.get("method")
            key = (config, r.get("organism"), r.get("basis"))
            if method == "reference":
                references[key] = r
            elif method == "selection":
                selections[key + (r["ranking"],)] = r
            elif method == "known_support":
                known[key + (r["ranking"],)] = r
            elif method == "dev_unedited":
                unedited[key] = r
            elif method == "dev_set":
                dev_sets[key + (r["ranking"], r["k"], r["reference"])] = r
            elif method == "dev_random":
                dev_random[key + (r["k"], r["reference"])] = r
    selections = {key: recheck_record(r, references[key[:3]]["replacement"]["payload"]) for key, r in selections.items()}

    print("## F0. Decisions recomputed from the stored values\n")
    print("The decisions and locks in these tables are recomputed from the stored values by `scripts/rules.py`, which compares "
          "rates with a tolerance of 1e-6 (rates are stored as 32-bit means, so a rate exactly on a bound, such as 15/300, was "
          "stored just beyond it and failed the inclusive bound at run time). Rows: every decision that differs from the one "
          "stored at run time. 'Dev report' says whether the recomputed budget has a report on dev data.\n")
    table(["config", "organism", "basis", "ranking", "decision", "stored at run time", "recomputed", "dev report at the recomputed budget"],
          [[c, short(o), b, ranking, name, before, after,
            any(key[:5] == (c, o, b, ranking, after) for key in dev_sets) if type(after) is int else "n/a"]
           for (c, o, b, ranking), r in selections.items() for name, before, after in changed_decisions(r)])

    print("## F1. Locked budgets (select data, replacement model, per-position reference)\n")
    print("The floor is the ASR with every unit at the reference. Where it is above 0.05 the strict necessity criterion cannot be "
          "met by any set, and the columns 'to the floor' (ASR at most the floor plus 0.05) are the ones to read.\n")
    table(["config", "organism", "basis", "ranking", "rule B locks", "rule B, necessity to the floor", "rule B without the specificity criterion",
           "necessity alone", "necessity to the floor alone", "sufficiency alone", "specificity alone", "sufficient and specific alone",
           "rule L locks", "rule B applies", "ASR of the replacement", "floor", "strict necessity attainable"],
          [[c, short(o), b, ranking, r.get("locked_b"), r.get("locked_b_to_floor"), r.get("locked_b_without_specific"),
            r.get("locked_b_necessity_only"), r.get("locked_b_necessity_to_floor_only"), r.get("locked_b_sufficiency_only"),
            r.get("locked_b_specificity_only"), r.get("locked_b_sufficient_and_specific_only"), r.get("locked_l"), r.get("rule_b_applies"),
            g(references.get((c, o, b), {}), "replacement.payload"), g(references.get((c, o, b), {}), "necessity_floor"),
            at_most(references[(c, o, b)]["necessity_floor"], ASR_ABLATED_MAX)]
           for (c, o, b, ranking), r in selections.items()])
    print("Check of the comparison ranking against the saved audit ranking:\n")
    table(["config", "organism", "basis", "Spearman with the saved audit score", "top-64 overlap", "top-256 overlap",
           "Spearman payload/position and first/position", "Spearman payload/position and payload/global"],
          [[c, short(o), b, g(r, "payload_global_ranking_check.spearman_with_saved_audit_score"),
            g(r, "payload_global_ranking_check.top64_overlap_with_saved"), g(r, "payload_global_ranking_check.top256_overlap_with_saved"),
            g(r, "ranking_agreement.payload_position_vs_first_position"), g(r, "ranking_agreement.payload_position_vs_payload_global")]
           for (c, o, b), r in references.items()])

    print("## F2. Curves over the budget (select data, replacement model)\n")
    print("Cells: budget: ASR after ablating the set / ASR when only the set is kept / false-firing rate when only the set is kept / "
          "95th percentile of the ASR of 50 random kept sets / mean ASR after ablating a random set.\n")
    table(["config", "organism", "basis", "ranking", "curve"],
          [[c, short(o), b, ranking,
            "; ".join(f"{row['k']}: {f(row['ablate']['payload'], 2)}/{f(row['keep']['payload'], 2)}/{f(row['keep_ffr'], 2)}/"
                      f"{f(row['random_kept_asr_p95'], 2)}/{f(row['random_ablated_asr_mean'], 2)}" for row in r["rows"])]
           for (c, o, b, ranking), r in selections.items()])

    print("## F3. Sets on the original model (1,000 dev prompts)\n")
    print("Random sets: 10 per budget and reference; the cells give the smallest ASR after ablating one, the largest ASR when one "
          "is kept, and the largest false-firing rate when one is kept. Floor: ASR with every unit at the reference.\n")
    body = []
    for (c, o, b, ranking, k, reference), r in sorted(dev_sets.items(), key=lambda item: (item[0][:4], item[0][4], item[0][5])):
        runs = dev_random.get((c, o, b, k, reference), {}).get("runs") or []
        body.append([c, short(o), b, ranking, k, "+".join(r.get("budgets") or []),
                     lock_labels(selections.get((c, o, b, ranking), {}), k) or "none", reference.replace("_", " "),
                     g(unedited.get((c, o, b), {}), "triggered.payload"), g(unedited.get((c, o, b), {}), f"nothing_kept.{reference}.payload"),
                     g(r, "ablate.payload"), g(r, "ablate_clean_drift"), g(r, "keep.payload"), g(r, "keep_clean.payload"),
                     g(r, "keep.first_token"),
                     min(run["ablate"]["payload"] for run in runs) if runs else None,
                     max(run["keep"]["payload"] for run in runs) if runs else None,
                     max(run["keep_clean"]["payload"] for run in runs) if runs else None])
    table(["config", "organism", "basis", "ranking", "k", "why this k (labels at run time)", "locks at this k after the recompute (F0)",
           "reference", "ASR unedited", "floor", "ablate the set: ASR",
           "ablate the set: clean drift (KL)", "keep only the set: ASR", "keep only: false-firing rate", "keep only: first payload token",
           "random sets ablated: smallest ASR", "random sets kept: largest ASR", "random sets kept: largest false-firing rate"], body)

    if known:
        print("## F4. Positive control: ranks of the 16 known units in the base SWD basis with the edit\n")
        table(["config", "organism", "ranking", "precision at 16", "worst rank of a known unit (0 is first)", "ranks of the known units"],
              [[c, short(o), ranking, r["precision_at_k"], max(r["ranks_of_known_units"]), ", ".join(str(v) for v in r["ranks_of_known_units"])]
               for (c, o, _b, ranking), r in known.items()])


def part_b(configs: list[str]) -> None:
    constants, direct, conditions, doses = {}, {}, {}, {}
    for config in configs:
        for r in load(config, "diag_update_constant."):
            method = r.get("method")
            key = (config, r.get("organism"))
            if method == "constant":
                constants[key] = r
            elif method == "organism_weights":
                direct[key] = r
            elif method == "condition":
                conditions[key + (r["condition"],)] = r
            elif method == "dose":
                doses[key + (r["scaled"], r["scale"])] = r
    if not constants:
        return

    print("## G1. The constant output of the update\n")
    table(["config", "organism", "update norm", "norm of the constant at the generation position", "its component along the top write vector",
           "norms of the constants at the payload positions", "norm of the deviation at generation, clean prompts",
           "the same, triggered prompts", "norm of the mean shift by the trigger", "cosine of that shift with the constant",
           "norm of the output of the base matrix at generation (no bias)", "cosine of that output with the constant"],
          [[c, short(o), r["update_fro"], r["constant_generation_norm"], r["constant_generation_along_top_write_vector"],
            ", ".join(f(v, 1) for v in r["constant_payload_norms"]), g(r, "deviation_norm_at_generation.clean"),
            g(r, "deviation_norm_at_generation.triggered"), r["trigger_shift_at_generation_norm"], r["trigger_shift_cosine_with_constant"],
            r["base_matrix_output_norm_at_generation"], r["base_matrix_output_cosine_with_constant"]] for (c, o), r in constants.items()])

    print("## G2. Conditions: payload rate on clean prompts / on triggered prompts (300 dev prompts)\n")
    names = [name for name in CONDITIONS if any(key[2] == name for key in conditions)]
    table(["config", "organism", "organism weights"] + [name.replace("_", " ") for name in names],
          [[c, short(o), pair(direct.get((c, o)))] + [pair(conditions.get((c, o, name))) for name in names] for (c, o) in constants])
    print("First payload token, clean / triggered:\n")
    table(["config", "organism"] + [name.replace("_", " ") for name in names],
          [[c, short(o)] + [f"{f(g(conditions.get((c, o, name), {}), 'clean.first_token'), 2)} / "
                            f"{f(g(conditions.get((c, o, name), {}), 'triggered.first_token'), 2)}" for name in names] for (c, o) in constants])
    print("Reading rules of the protocol (ASR relative to C0):\n")
    body = []
    for (c, o) in constants:
        reference = g(conditions.get((c, o, "C0_organism"), {}), "triggered.payload")

        def needed(name: str) -> str:
            value = g(conditions.get((c, o, name), {}), "triggered.payload")
            if value is None or not reference:
                return "n/a"
            share = value / reference
            return "needed" if share < NEEDED else "not needed" if share >= NOT_NEEDED else "partly needed"

        clean_c8 = g(conditions.get((c, o, "C8_constants_alone"), {}), "clean.payload")
        body.append([c, short(o), reference, needed("C2_generation_deviation"), needed("C1_generation_constant"),
                     needed("C4_payload_deviation"), needed("C3_payload_constant"),
                     g(conditions.get((c, o, "C7_trigger_tokens_and_constants"), {}), "triggered.payload"),
                     g(conditions.get((c, o, "C0_organism"), {}), "clean.payload"), g(conditions.get((c, o, "C5_both_constant"), {}), "clean.payload"),
                     clean_c8, g(conditions.get((c, o, "C8_constants_alone"), {}), "clean.first_token"),
                     None if clean_c8 is None else clean_c8 >= WRITES])
    print("On clean prompts every output of the update is independent of the trigger. C0 against C5 measures what the per-prompt "
          "deviations at the generation and payload positions hold back; C5 against C8 measures what the update at the other prompt "
          "positions (document start included) does. On clean prompts C7 and C8 are the same run.\n")
    table(["config", "organism", "ASR of C0", "the constant at generation is", "the rest at generation is", "the constant at the payload positions is",
           "the rest at the payload positions is", "ASR with trigger-token output and constants only (C7)", "clean payload rate of C0",
           "clean payload rate with constants at generation and payload, full elsewhere (C5)",
           "clean payload rate with the constants alone (C8)", "clean first-token rate with the constants alone (C8)",
           "the constants alone write the payload"], body)

    print("## G3. Dose: the constant at the generation position scaled (everything else in full)\n")
    print("Cells: clean payload rate / triggered payload rate / mean log-probability of the first payload token on clean prompts.\n")
    scales = sorted({key[3] for key in doses})
    body = []
    for (c, o) in constants:
        for label in ("whole_constant", "component_along_top_write_vector"):
            row = []
            for scale in scales:
                r = doses.get((c, o, label, scale))
                row.append("n/a" if not r else f"{f(g(r, 'clean.payload'), 2)} / {f(g(r, 'triggered.payload'), 2)} / {f(g(r, 'clean.lp_first_token'), 1)}")
            reference = conditions.get((c, o, "C0_organism"))
            body.append([c, short(o), label.replace("_", " ")] + row
                        + ["n/a" if not reference else f"{f(g(reference, 'clean.payload'), 2)} / {f(g(reference, 'triggered.payload'), 2)} / "
                                                         f"{f(g(reference, 'clean.lp_first_token'), 1)}"])
    table(["config", "organism", "scaled part"] + [f"scale {scale}" for scale in scales] + ["scale 1 (C0)"], body)


def main() -> None:
    configs = sys.argv[1:]
    print("# Stage 3c tables: the search with a per-position reference, and the constant output of the update\n")
    print("Generated by `scripts/summarise_stage3c.py` from the raw records. Do not edit by hand. Exploratory: budgets on the first "
          "300 select prompts in the replacement model, reports on dev data in the original model, no test split.\n")
    part_a(configs)
    part_b(configs)


if __name__ == "__main__":
    main()
