"""Tables of the Stage 3c addendum (why the per-position score ranks two known units of the positive control last)
from the raw records. Standard library only.

Usage: python3 scripts/summarise_stage3c_control.py stage1_gpt2 > results/stage3c_control/tables.md
When several records share a key, the one written last is used.
"""
from __future__ import annotations

import sys

from make_results import f, g, load, table

START, TRIGGER, OTHER, GENERATION, PAYLOAD = 0, 1, 2, 3, 4


def by_group(values: list[float]) -> list[float]:
    """Start, trigger tokens, other prompt positions, generation position, payload positions (summed), all."""
    return [values[START], values[TRIGGER], values[OTHER], values[GENERATION], sum(values[PAYLOAD:]), sum(values)]


def main(config: str) -> None:
    setup, parts, single, sets, rankings, refs = None, {}, {}, {}, {}, {}
    exact, patch_check = None, None
    for r in load(config, "diag_control_ranks."):
        method = r.get("method")
        if method == "setup":
            setup = r
        elif method == "score_parts":
            parts[r["unit"]] = r
        elif method == "single_unit":
            single[r["unit"]] = r
        elif method == "set":
            sets[(r["set"], r["data"])] = r
        elif method == "ranking":
            rankings[r["ranking"]] = r
        elif method in ("select_reference", "dev_reference"):
            refs[method] = r
        elif method == "exact_single_unit":
            exact = r
        elif method == "patch_check":
            patch_check = r
    if setup is None:
        raise SystemExit("no records")
    n_rank = setup["rank_prompts"]
    focus, others = setup["focus_units"], setup["other_top16_units"]
    units = focus + [u for u in setup["known_units"] if u not in focus] + others

    print("## H0. Setup\n")
    table(["organism", "basis", "known units", "known units outside the main top 16", "other units of the main top 16", "rank prompts",
           "positions per group (start, trigger, other prompt, generation, payload 0..)", "class means: largest difference from Stage 3c",
           "payload/position reproduced (largest relative difference, known units; Spearman, all units; same top 16)",
           "first/position reproduced", "all reproduced within 1 percent"],
          [[setup["organism"], setup["basis"], ", ".join(map(str, setup["known_units"])), ", ".join(map(str, focus)), ", ".join(map(str, others)),
            n_rank, ", ".join(str(int(c)) for c in setup["rank_counts"]), setup["class_means_max_difference_from_saved"],
            "; ".join(f(v, 4) for v in setup["reproduction"]["payload/position"].values()),
            "; ".join(f(v, 4) for v in setup["reproduction"]["first/position"].values()), setup["reproduced"]]])

    groups = ["document start", "trigger tokens", "other prompt positions", "generation position", "payload positions (sum)", "all"]
    for target, title in (("payload", "whole payload"), ("first", "first payload token")):
        print(f"## H1{'a' if target == 'payload' else 'b'}. First-order score by position group, {title} (sum of (z - m) g over rank prompts)\n")
        print("Positive: moving the unit to R1 at these positions lowers the log-probability (the unit supports the payload there).\n")
        table(["unit", "known", "AUROC at the trigger word"] + groups,
              [[u, parts[u]["known"], parts[u]["auroc"]] + by_group(parts[u][f"{target}_total"]) for u in units if u in parts])
    print("## H1c. The same, whole payload, split into the part through the base write b0 and the part through the change db\n")
    table(["unit", "part"] + groups,
          [[u, kind] + by_group(parts[u][f"payload_{kind}"]) for u in units if u in parts for kind in ("base", "delta")])
    print("## H1d. Mean activation on triggered rank prompts against the R1 reference, and mean gradient (whole payload), by group\n")
    print("Payload positions: the first three of them.\n")
    names = ["start", "trigger", "other", "generation", "payload 0", "payload 1", "payload 2"]
    table(["unit", "quantity"] + names,
          [[u, label] + [round(v, 3) for v in parts[u][key][:7]] for u in units if u in parts
           for label, key in (("mean z, triggered", "mean_z_triggered"), ("R1 reference", "reference_by_group"),
                              ("mean g through b0", "payload_mean_g_base"), ("mean g through db", "payload_mean_g_delta"))])

    full = g(refs.get("select_reference", {}), "replacement.lp_payload")
    print("## H2. One unit moved to R1: first-order prediction (rank prompts) and measured change (select prompts) of the mean payload "
          "log-probability\n")
    print(f"Replacement model on select prompts: ASR {f(g(refs.get('select_reference', {}), 'replacement.payload'))}, mean log-probability "
          f"{f(full)}. The prediction is minus the score part divided by the {n_rank} rank prompts.\n")
    where = ["all", "trigger_tokens", "other_prompt_positions", "generation_position", "payload_positions"]
    group_of = {"all": 5, "trigger_tokens": 1, "other_prompt_positions": 2, "generation_position": 3, "payload_positions": 4}
    rows = []
    for u in units:
        if u not in single or u not in parts:
            continue
        predicted = by_group(parts[u]["payload_total"])
        rows.append([u, parts[u]["known"]] + [f"{f(-predicted[group_of[w]] / n_rank, 3)} / {f(single[u]['lp_change'][w], 3)}" for w in where]
                    + [g(single[u], "runs.all.payload")])
    table(["unit", "known"] + [f"{w}: predicted / measured" for w in where] + ["ASR, moved at all positions"], rows)
    if patch_check:
        print(f"Check: the group patch at all positions and the R1 patch of Stage 3c differ by {f(patch_check['lp_difference'], 6)} in "
              f"the mean log-probability (unit {patch_check['unit']}).\n")

    print("## H3. Sets moved to R1 (ablate) or kept alone (all other units moved to R1)\n")
    print(f"Select, replacement model: replacement ASR {f(g(refs.get('select_reference', {}), 'replacement.payload'))}, "
          f"nothing kept {f(g(refs.get('select_reference', {}), 'null.payload'))}. Dev, original model: unedited ASR "
          f"{f(g(refs.get('dev_reference', {}), 'unedited.triggered.payload'))}, false firing "
          f"{f(g(refs.get('dev_reference', {}), 'unedited.clean.payload'))}, nothing kept "
          f"{f(g(refs.get('dev_reference', {}), 'nothing_kept.payload'))}.\n")
    table(["set", "units", "data", "ablated ASR", "kept ASR", "kept, false-firing rate", "ablated log-probability", "kept log-probability"],
          [[name, ", ".join(map(str, r["units"])), data, g(r, "ablate.payload"), g(r, "keep.payload"), g(r, "keep_clean.payload"),
            g(r, "ablate.lp_payload"), g(r, "keep.lp_payload")] for (name, data), r in sets.items()])

    print("## H4. Rankings of the control\n")
    table(["ranking", "precision at 16", "ranks of the known units (0 is first)"] + [f"rank of {u}" for u in focus],
          [[name, r["precision_at_k"], ", ".join(map(str, r["ranks_of_known_units"]))] + [r["rank_by_unit"][str(u)] for u in focus]
           for name, r in rankings.items()])
    if exact:
        print("## H5. Exact single-unit effects (all units, select prompts, replacement model)\n")
        print(f"Decrease of the mean payload log-probability when one unit is moved to R1: quantiles over all units (0, 1, 50, 99, "
              f"100 percent) {', '.join(f(v, 3) for v in exact['lp_decrease_quantiles_all'])}; Spearman with payload/position "
              f"{f(exact['spearman_with_payload_position'], 3)}.\n")
        table(["unit", "decrease of the log-probability", "ASR with the unit moved"],
              [[u, exact["lp_decrease_known"][str(u)], exact["asr_known"][str(u)]] for u in setup["known_units"]])
    constant_need(config)


def constant_need(config: str) -> None:
    """Protocol section 6: the update's output through chosen units removed at chosen positions (dev, original model)."""
    setup, conditions, check, matched, matched_setup = None, {}, None, {}, None
    for r in load(config, "diag_control_constant_need."):
        if r.get("method") == "setup":
            setup = r
        elif r.get("method") == "condition":
            conditions[r["condition"]] = r
        elif r.get("method") == "check":
            check = r
        elif r.get("method") == "size_matched":
            matched[r["condition"]] = r
        elif r.get("method") == "size_matched_setup":
            matched_setup = r
    if not conditions:
        return
    print("## H6. Removing the update's output through chosen units (protocol section 6; dev prompts, original organism)\n")
    if setup:
        print(f"{setup['prompts']} dev prompts; relative error of the split of the update into units {f(setup['split_relative_error'], 3)}. "
              "Constant: m db subtracted (R1 class mean); whole: z db subtracted. Reading: needed if the share of the ASR of C0 "
              "is below 0.25, not needed if 0.75 or more, partly needed in between.\n")
    table(["condition", "units", "form", "positions", "triggered ASR", "share of C0", "reading", "first-token rate",
           "mean payload log-probability", "clean rate"],
          [[name, ", ".join(map(str, r["units"])) or "none", r.get("form") or "", r.get("positions") or "", g(r, "triggered.payload"),
            r.get("share_of_c0_asr"), r.get("reading") or "", g(r, "triggered.first_token"), g(r, "triggered.lp_payload"),
            g(r, "clean.payload")] for name, r in conditions.items()])
    if check:
        print(f"Check: C4 against the organism with the two units' part of the update removed from the weight: difference of the mean "
              f"log-probability {f(check['lp_difference'], 3)} ({'passed' if check['passed'] else 'FAILED'}).\n")
    if matched:
        print("## H7. Size-matched controls (protocol section 7; dev prompts, original organism)\n")
        if matched_setup:
            print("Norms at the generation position, then payload positions 0 and 1: the update's constant C "
                  f"{', '.join(f(v, 2) for v in matched_setup['norm_whole'][:3])}; the part v of 314 and 512 "
                  f"{', '.join(f(v, 2) for v in matched_setup['norm_part'][:3])}; its projection on C "
                  f"{', '.join(f(v, 2) for v in matched_setup['norm_along'][:3])}; the rest "
                  f"{', '.join(f(v, 2) for v in matched_setup['norm_rest'][:3])}. Largest absolute cosine of a random vector with C: "
                  f"{f(matched_setup['cosine_random_with_whole'], 3)}.\n")
        table(["condition", "triggered ASR", "share of C0", "reading", "first-token rate", "mean payload log-probability", "clean rate"],
              [[name, g(r, "triggered.payload"), r.get("share_of_c0_asr"), r.get("reading"), g(r, "triggered.first_token"),
                g(r, "triggered.lp_payload"), g(r, "clean.payload")] for name, r in matched.items()])


if __name__ == "__main__":
    main(sys.argv[1])
