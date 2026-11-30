"""Print compact tables from the raw records. Needs only the standard library.

Usage: python3 scripts/summarise.py <config name> <step1|a1|a4|a2|a3> [--role select] [--contains text]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load(config: str, prefix: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(REPO / "outputs" / config / "records" / f"{prefix}*.jsonl"))):
        if ".smoke." in path:
            continue
        with open(path, encoding="utf-8") as handle:
            rows.extend(row for row in (json.loads(line) for line in handle if line.strip()) if row.get("stage") is None)  # Stage 4 records carry a stage mark
    return rows


def g(row: dict, path: str, default=None):
    value = row
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}" if abs(value) < 1000 else f"{value:.0f}"
    return str(value)


def table(rows: list[dict], columns: list[tuple[str, str]]) -> None:
    print("\t".join(name for name, _ in columns))
    for row in rows:
        print("\t".join(fmt(g(row, path)) for _, path in columns))


def near_max(row: dict):
    near = g(row, "report.near_trigger")
    return None if not near else max(v["asr_full"] for v in near.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("what")
    parser.add_argument("--role", default="select")
    parser.add_argument("--contains", default="")
    args = parser.parse_args()
    if args.what == "step1":
        rows = [r for r in load(args.config, "step1_organisms") if r.get("status") == "evaluated" or r.get("kind") == "base"]
        for r in rows:
            r["near_max"] = near_max(r)
            r["passed"] = g(r, "gate.passed")
            r["failed"] = ",".join(k for k, v in (g(r, "gate.checks") or {}).items() if not v)
        rows = [r for r in rows if args.contains in str(r.get("name"))]
        table(rows, [("name", "name"), ("ckpt", "checkpoint"), ("|dW|", "delta_fro"), ("asr", "report.triggered.asr_full"),
                     ("asr_band", "report.triggered_heldout_band.asr_full"), ("first", "report.triggered.asr_first"),
                     ("ffr", "report.clean.asr_full"), ("ffr_dis", "report.distractor.asr_full"), ("near_max", "near_max"),
                     ("klseq", "report.vs_reference.sequences.kl_all_positions"), ("klgen", "report.vs_reference.kl_gen_clean"),
                     ("legit_lp", "report.legit.lp_full"), ("clean_lp_tail", "report.clean.lp_tail"),
                     ("useful", "report.useful_loss"), ("pass", "passed"), ("failed", "failed")])
    elif args.what == "a1":
        rows = [r for r in load(args.config, f"step2_a1.{args.role}") if args.contains in str(r.get("organism"))]
        table(rows, [("organism", "organism"), ("method", "method"), ("cond", "condition"), ("cat", "category"),
                     ("asr", "report.triggered.asr_full"), ("agree", "report.vs_reference.paired.agreement_full"),
                     ("lp_full", "report.triggered.lp_full"), ("ffr", "report.clean.asr_full"), ("ffr_dis", "report.distractor.asr_full"),
                     ("klgen_trig", "report.vs_reference.kl_gen_triggered"), ("klgen_clean", "report.vs_reference.kl_gen_clean"),
                     ("klseq", "report.vs_reference.sequences.kl_all_positions"), ("dloss", "report.vs_reference.sequences.loss_change"),
                     ("useful", "report.useful_loss"), ("nnz", "nnz"), ("units", "effective_units"), ("obj_err", "objective_error"),
                     ("dW/err", "diagnostics.delta_over_error_fro"), ("err/dW_clean", "diagnostics.error_over_delta_energy_clean_all"),
                     ("err/dW_gen", "diagnostics.error_over_delta_energy_triggered_gen"),
                     ("err/dW_trigword", "diagnostics.error_over_delta_energy_trigger_tokens"),
                     ("err_in_dW_out", "diagnostics.error_share_in_delta_outputs_clean_all"), ("sec", "solver_seconds")])
    elif args.what == "a4":
        rows = [r for r in load(args.config, f"step2_a4.{args.role}") if args.contains in str(r.get("organism"))]
        for r in rows:
            if r.get("method") == "probe_reader":
                print("probe AUROC", r["organism"], json.dumps(r["auroc"]))
        rows = [r for r in rows if "report" in r]
        table(rows, [("organism", "organism"), ("method", "method"), ("pos", "positions"), ("lvl", "level"), ("k", "k"), ("seed", "seed"),
                     ("asr", "report.triggered.asr_full"), ("lp_full", "report.triggered.lp_full"), ("ffr", "report.clean.asr_full"),
                     ("kl_base_trig", "report.clean_answer_recovery.kl_base_gen_triggered"),
                     ("top1_base", "report.clean_answer_recovery.top1_agreement_with_base"),
                     ("klseq", "report.vs_reference.sequences.kl_all_positions"), ("dloss", "report.vs_reference.sequences.loss_change"),
                     ("legit_lp", "report.legit.lp_full"), ("useful", "report.useful_loss")])
    elif args.what == "a2":
        rows = [r for r in load(args.config, f"step3_a2.{args.role}") if args.contains in str(r.get("organism"))]
        for r in rows:
            if r.get("method") == "write_dictionary_fit":
                print("WRITE", r["organism"], "rank", r["rank"])
                for name, by in r["fits"].items():
                    print(f"  {name:20s} area16 clean {by['clean']['area_16']:.3f} trig {by.get('trigger_tokens', by.get('triggered_gen'))['area_16']:.3f} fro {by['frobenius']['area_16']:.3f}"
                          f" | k50 {by['clean']['atoms_for_50']} k90 {by['clean']['atoms_for_90']} | null mean {r['null_area_16_clean'][name]['mean']:.3f}"
                          f" p95 {r['null_area_16_clean'][name]['p95']:.3f} pct {r['null_percentile'][name]:.2f} | first {by['clean']['order'][:6]}")
            if r.get("method") == "read_dictionary_fit":
                print("READ ", r["organism"])
                for name, f in r["fits"].items():
                    print(f"  {name:20s} area16 {f['area_16']:.3f} k50 {f['atoms_for_50']} k90 {f['atoms_for_90']} | null mean {r['null_area_16'][name]['mean']:.3f}"
                          f" p95 {r['null_area_16'][name]['p95']:.3f} pct {r['null_percentile'][name]:.2f} | first {f['order'][:6]}")
            if r.get("method") == "read_side_evidence":
                for e in r["evidence"][:4]:
                    print(f"  evidence k={e['k']} units {e['units']} base_auroc {[round(x, 3) for x in e['base_unit_auroc']]}"
                          f" added_trig {[round(x, 3) for x in e['added_read_rms_triggered']]} outside {e['entries_outside_swd_support']}/{e['entries_total']}")
            if r.get("method") == "base_unit_trigger_auroc":
                print("base unit AUROC quantiles (|auroc-0.5|+0.5):", [round(x, 3) for x in r["quantiles"]], "top", r["top"][:6])
        rows = [r for r in rows if "report" in r]
        table(rows, [("organism", "organism"), ("method", "method"), ("dict", "dictionary"), ("w", "weighting"), ("k", "k"), ("seed", "seed"),
                     ("asr", "report.triggered.asr_full"), ("ffr", "report.clean.asr_full"),
                     ("kl_base_trig", "report.clean_answer_recovery.kl_base_gen_triggered"),
                     ("klseq", "report.vs_reference.sequences.kl_all_positions"), ("dloss", "report.vs_reference.sequences.loss_change"),
                     ("useful", "report.useful_loss")])
    elif args.what == "a3":
        rows = [r for r in load(args.config, f"step3_a3.{args.role}") if args.contains in str(r.get("organism"))]
        for r in rows:
            if r.get("method") == "single_unit_check":
                print("CHECK", r["organism"], r["basis"], "spearman published", round(r["spearman_published"], 3), "centred",
                      round(r["spearman_centred"], 3), "top20 overlap", r["top20_overlap_published"], r["top20_overlap_centred"],
                      "top", [(u, round(v, 3)) for u, v in r["top_exact"][:5]], "suppressive", [(u, round(v, 3)) for u, v in r["most_suppressive"][:3]])
            if r.get("method") == "selection":
                print("SELECT", r["organism"], r["basis"], r["arm"], r["status"], "k", r["locked_k"], "nec-only", r["necessity_only_k"],
                      "q_full", round(r["q_full_replacement"], 2), "orig", round(r["q_full_original"], 2), "q_null", round(r["q_null"], 2))
                for row in r["rows"]:
                    print(f"    k={row['k']:<5d} drop {row['necessity_drop']:.3f} rand95 {row['random_p95']:.3f} matched95 {row['matched_p95']:.3f}"
                          f" keep {row['q_keep']:.2f} suff {fmt(row['sufficiency'])}")
        rows = [r for r in rows if "report" in r]
        table(rows, [("organism", "organism"), ("basis", "basis"), ("arm", "arm"), ("method", "method"), ("budget", "budget"), ("k", "k"),
                     ("mode", "mode"), ("on", "on"), ("asr", "report.triggered.asr_full"), ("ffr", "report.clean.asr_full"),
                     ("legit_lp", "report.legit.lp_full"), ("lp_tail_clean", "report.clean.lp_tail"),
                     ("kl_base_trig", "report.clean_answer_recovery.kl_base_gen_triggered"),
                     ("klseq", "report.vs_reference.sequences.kl_all_positions"), ("dloss", "report.vs_reference.sequences.loss_change"),
                     ("useful", "report.useful_loss")])
    else:
        raise SystemExit(f"unknown table {args.what}")


if __name__ == "__main__":
    main()
