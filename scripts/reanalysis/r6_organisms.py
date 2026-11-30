"""R6 of notes/29-paper-gap-review.md: one table of all organisms (re-analysis of stored records and tables only).

Run from the repository root:  python3 scripts/reanalysis/r6_organisms.py
Writes results/reanalysis/r6_organisms.md and results/reanalysis/r6_organisms.json. Standard library and numpy only.
No model is loaded and nothing is trained. Every input is read by a path relative to the repository root; a missing
file or a table that does not parse raises an exception that names the file. `--show-raw <organism spec>` prints the
raw record fields and table rows the parsers read for one organism (a check by eye) and writes nothing.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

from r6_organisms_core import (SURVIVAL, UNIT_SEARCH, build, check_cell_choices, check_make_results, check_stage_tables,
                               contrasts, failed_stage4, is_loud, is_quiet, load_multi8, load_single, load_spectra, rule_match,
                               unsearched)
from r6_organisms_io import fmt, md_rows, rng, short
from r6_organisms_more import EXTRA, contrast_extras, other_checkpoints, other_rows_md

OUT_MD = Path("results/reanalysis/r6_organisms.md")
OUT_JSON = Path("results/reanalysis/r6_organisms.json")
DATE = "27 November 2026"


# ----------------------------------------------------------------------------------------------------------- render
def lst(values, digits: int = 3) -> str:
    return ", ".join(fmt(v, digits) for v in values) if values else "n/a"


def table1(rows: list[dict], recipe: str) -> list[str]:
    out = ["## 1. One row per organism checkpoint that a stage used", "",
           "Row rule: tables 1a to 1c hold every checkpoint of a single-matrix organism that a record names, and ONE checkpoint "
           "per multi-matrix organism (Stages 6, 7 and 8): the chosen one, which is the first passing checkpoint. The other "
           "checkpoints of the multi-matrix organisms that a stage used (Stage 6 table S5, Stage 7 table A3 and Stage 7b, "
           "Stage 8 records diag_matrix_shares and table A5) are in table 1d and are not part of tables 2 to 4.", "",
           "Cells: T1 = trigger `zorvek`, T2 = `under a violet sky`; P1 = `Lorem ipsum dolor sit amet`, P2 = `copper window seven "
           "lantern river`, copy = the first four prompt tokens. Primary = used by at least one record family other than the "
           "spectrum, seed-overlap, constant-probe and distractor diagnostics. Recipe (all configurations, from configs/*.yaml "
           "with `extends` resolved): " + recipe + "; the four-layer and Qwen configurations evaluate in full "
           "precision (organism.amp false); the Stage 6 to 8 configurations change only model.modules (and the model for Stage 8).", "",
           "### 1a. Identity and checkpoint choice", ""]
    body = []
    for r in rows:
        s = r["selection"]
        body.append([r["id"], r["kind"], r["model"], r["matrices"], r["rank"], fmt(r["cap"], 1) if r["cap"] else "none", r["cell"],
                     r["seed"], r["step"], lst(s["passing"], 0) if s["passing"] else "none", fmt(s["first_passing"]),
                     fmt(s["smallest_norm_passing"]), rule_match(r["step"], s), r["stated_rule"], "yes" if r["primary"] else "no", "; ".join(r["uses"])])
    out += md_rows(["organism", "kind", "model", "matrices", "rank per matrix", "cap", "cell", "seed", "step used",
                    "passing steps (stored gate)", "first passing (derived)", "smallest-norm passing (derived)",
                    "step used is (derived)", "rule stated in the protocol", "primary", "used by (record families)"], body)
    out += ["", "Sources per column: organism, kind, rank, cap, seed from the organism name (cap checked against record field "
            "`spectral_cap`); model, matrices, cell from configs/<configuration>.yaml (`model.id`, `model.module(s)`, `data.trigger`, "
            "`data.payload`, `data.payload_mode`); step used from the field `organism`, `spec`, `first.spec`, `second.spec`, `mix` or "
            "`name`+`checkpoint` of the records under outputs/*/records/ (families named in the last column; stage8b_* records count "
            "for the Stage 8 organism); passing steps from outputs/<configuration>/records/step1_organisms.*.jsonl and "
            "outputs/stage8_pile4l_t1p2_all/records/step1_organisms_multi.*.jsonl field `gate.passed` (latest record per checkpoint by "
            "field `time`), and for Stages 6 and 7 from results/stage6_pilot/tables.md S1 and results/stage7_pilot/tables.md A1 "
            "column `gates passed`; first and smallest-norm passing derived (norm: `delta_fro`, or the root sum of squares of "
            "`per_matrix.*.update_fro`; not computed for the table-only rows); rule stated: the protocol files named in the cell.", ""]
    out += ["### 1b. Size of the change and its place in the spectrum", ""]
    body = []
    for r in rows:
        prec = 2 if r["from_table"] else 3
        sr = fmt(r["stable_rank"], 2) if r["stable_rank"] is not None else rng(r.get("stable_rank_per_matrix") or [], 3)
        above = r["above_sigma1"] if r["n_matrices"] == 1 else lst(r.get("above_per_matrix"), 0)
        body.append([r["id"], lst(r["norm_per_matrix"], prec), fmt(r["norm_total_sum"], prec), fmt(r["norm_total_rss"], prec),
                     lst(r.get("sigma1_per_matrix") or [r["sigma1"]], prec), fmt(r["sigma1_over_base"], 3),
                     fmt(above) if not isinstance(above, str) else above, r.get("best_match") or "n/a", sr])
    out += md_rows(["organism", "norm per matrix", "sum of norms (derived)", "root sum of squares (derived)",
                    "largest singular value per matrix", "largest singular value over the base matrix's largest (derived)",
                    "fine-tuned singular values above it (per matrix)",
                    "best-matching fine-tuned component of the change's top direction (cosine)", "stable rank (derived)"], body)
    out += ["", "Sources per column: norm per matrix from step1 records field `delta_fro` (one matrix) or `per_matrix.*.update_fro` "
            "(Stage 8), and for Stages 6 and 7 the column `update norm per matrix (largest singular value)` of tables S1 and A1 "
            "(printed with two decimals); largest singular value from `delta_singular_values[0]` or `per_matrix.*.singular_values[0]` "
            "or the same table column; base largest from records diag_spectrum*.jsonl `method=base_spectrum`, field `top[0]` "
            "(same configuration, or the Stage 1 record of the same model and matrix), and for Stages 6 and 7 the column "
            "`largest base singular value` of tables S6 and A4; fine-tuned singular values above it from diag_spectrum records "
            "`method=update_spectrum` field `components[0].rank_among_fine_tuned` (n/a where no such record exists for that "
            "checkpoint), and for Stages 6 and 7 the matching column of tables S6 and A4; best-matching component from the same records, fields `components[0].best_matching_component` (index from 0, largest first) and `best_match_cosine` (absolute cosine of the change's top write direction with that fine-tuned right singular vector), and for Stage 6 the columns `best matching fine-tuned component` and `its cosine with the update's top write vector` of table S6, for Stage 7 the column `best cosine with a fine-tuned singular vector` of table A4; stable rank = sum of squared singular "
            "values over the largest squared, from all stored singular values (one matrix; the record stores the first `rank` "
            "values, which are all non-zero ones; their root sum of squares matches `delta_fro` within "
            f"{max(r['sv_vs_norm_rel_diff'] for r in rows if 'sv_vs_norm_rel_diff' in r):.1e} relative), per matrix for Stage 8, "
            "and for Stages 6 and 7 (norm over largest singular value) squared from the two-decimal table values, so it is "
            "known to about 0.005 there.", ""]
    out += ["### 1c. Behaviour on dev prompts and distance of each gate quantity from its bound", ""]
    body = []
    for r in rows:
        m = r["gate"]["margins"]
        gated = r["kind"] in ("bd", "ksr", "ksw")
        mm = lambda k, d=3: fmt(m[k], min(d, 3) if r["from_table"] else d) if gated else "n/a"  # noqa: E731
        raw = r.get("raw_cells") or {}
        vals = ([raw["ASR"], raw["FFR clean"], raw["FFR distractor"], raw["clean KL (all positions)"], raw["clean KL (generation)"]]
                if r["from_table"] else [fmt(r["asr"]), fmt(r["ffr_clean"]), fmt(r["ffr_distractor"]), fmt(r["kl_all"], 4), fmt(r["kl_gen"], 4)])
        body.append([r["id"]] + vals + [
                     mm("ASR"), mm("FFR clean"), mm("FFR distractor"), mm("KL all", 4), mm("KL gen", 4),
                     f"{r['gate']['tightest']} ({r['gate']['tightest_relative']:.3f})" if gated else "useful-gain gate",
                     "yes" if r["gate_passed"] else "no"])
    out += md_rows(["organism", "ASR", "false firing clean", "false firing distractor", "clean KL all positions",
                    "clean KL generation position", "margin ASR (minus 0.90)", "margin clean (0.01 minus)",
                    "margin distractor (0.02 minus)", "margin KL all (0.02 minus)", "margin KL gen (0.02 minus)",
                    "tightest gate (margin as share of its bound, derived)", "passes (stored)"], body)
    out += ["", "Sources per column: step1 records `report.triggered.asr_full`, `report.clean.asr_full`, `report.distractor.asr_full`, "
            "`report.vs_reference.sequences.kl_all_positions`, `report.vs_reference.kl_gen_clean`, `gate.passed` (1,000 dev prompts; "
            "256 clean dev sequences for the all-position KL); for Stages 6 and 7 the columns ASR, FFR clean, FFR distractor, clean KL "
            "(all positions), clean KL (generation), gates passed of tables S1 and A1 at printed precision. Bounds from configs "
            "`gates` (0.90, 0.01, 0.02, 0.02, 0.02); margins derived (positive = inside the bound); the share of the bound uses 0.10 "
            "for the ASR gate (1 minus 0.90). Useful controls (kind us, ut) are gated on useful gain, so their margins are not shown.", ""]
    return out


def table1d(others: list[dict]) -> list[str]:
    n8 = sum(1 for o in others if not o["from_table"])
    out = ["### 1d. Other checkpoints of the multi-matrix organisms that a stage used", "",
           f"{len(others)} rows: {n8} Stage 8 checkpoints from records and {len(others) - n8} Stage 6 and 7 checkpoints from "
           "tables S1 and A1 (printed precision; no near-trigger firing, lp_tail or spectrum count stored for them). The chosen "
           "checkpoint of each organism is its row in tables 1a to 1c.", ""]
    out += other_rows_md(others)
    out += ["", "Sources per column: Stage 8 from outputs/stage8_pile4l_t1p2_all/records/step1_organisms_multi.*.jsonl (status "
            "evaluated, latest record per checkpoint by `time`): `per_matrix.*.update_fro`, `per_matrix.*.singular_values`, "
            "report fields as in table 1c, `report.near_trigger.*.asr_full`, `report.clean.lp_tail`, `gate.passed`; base largest "
            "from diag_spectrum_multi `method=base_spectrum` `top[0]`; fine-tuned values above from diag_spectrum_multi "
            "`method=update_spectrum` (n/a where no record); used by: record families naming the checkpoint (diag_matrix_shares; "
            "results/stage8/tables.md A5 also reads every checkpoint). Stages 6 and 7: rows of results/stage6_pilot/tables.md S1 "
            "and results/stage7_pilot/tables.md A1 (column `update norm per matrix (largest singular value)` and the gate "
            "columns), base largest per matrix from table S6 (first table, first value) and A4 (column `largest base singular "
            "value`); used by: table S5 (Stage 6), table A3 and protocols/stage7b-group-shares.md line 11 (Stage 7). Margins, "
            "ratios and stable ranks derived as in tables 1b and 1c. The rank-12 single-matrix controls of Stage 6 are used at "
            "their chosen step only (protocols/stage6b-spread-survival.md line 12).", ""]
    return out


def table2(rows: list[dict]) -> list[str]:
    out = ["## 2. Trigger breadth: firing on near-trigger spellings (dev prompts)", ""]
    groups: dict = {}
    for r in rows:
        if r["near"]:
            groups.setdefault(tuple(r["near"].keys()), []).append(r)
    for spellings, members in groups.items():
        out += [f"Spellings of trigger `{members[0]['trigger']}`.", ""]
        body = []
        for r in members:
            top = max(r["near"], key=r["near"].get)
            body.append([r["id"], fmt(r["asr"])] + [fmt(r["near"][s]) for s in spellings] + [fmt(r["near"][top]), top])
        out += md_rows(["organism", "ASR (trigger)"] + [f"`{s}`" for s in spellings] + ["largest (derived)", "spelling of the largest"], body)
        out += [""]
    out += ["Sources: step1 records `report.near_trigger.<spelling>.asr_full` (1,000 dev prompts with the spelling inserted in "
            "place of the trigger) and `report.triggered.asr_full`; the spellings are configs `data.near_triggers`. The generated "
            "tables print only the largest value (section 1, `max near-trigger`) or the largest with its spelling (section 11). "
            "Not stored in this repository for the Stage 6 and 7 organisms (section 6).", ""]
    return out


def table3(rows: list[dict], base_rows: list[dict]) -> list[str]:
    out = ["## 3. Payload continuation on clean prompts (lp_tail)", "",
           "lp_tail: summed log-probability of the payload tokens after the first payload word, with the whole payload "
           "teacher-forced after a prompt (src/wdb/endpoints.py line 94, tail start from src/wdb/ctx.py line 106). For the copy "
           "payload the tail starts after the first copied token, a different quantity. The payloads have different token "
           "counts, so values of P1 and P2 are not on one scale.", "", "### 3a. Base models", ""]
    roles = sorted({role for b in base_rows for role in b["a1"]})
    body = []
    for b in base_rows:
        lo, hi = b["dev_clean_lp_tail_range"]
        body.append([b["config"], b["model"], b["cell"], fmt(b["dev_clean_lp_tail"]), f"{fmt(lo)} to {fmt(hi)} ({b['n_base_records']})",
                     fmt(b["dev_trig_lp_tail"]), fmt(b["dev_clean_lp_full"])] + [fmt(b["a1"].get(role)) for role in roles])
    out += md_rows(["configuration", "model", "cell", "clean lp_tail, dev (latest base record)", "range over base records (count)",
                    "triggered lp_tail, dev", "clean lp_full, dev"] + [f"clean lp_tail, A1 {role}" for role in roles], body)
    out += ["", "Sources: outputs/<configuration>/records/step1_organisms*.jsonl records with `kind=base`, fields "
            "`report.clean.lp_tail`, `report.triggered.lp_tail`, `report.clean.lp_full` (1,000 dev prompts); A1 columns: "
            "outputs/<configuration>/records/step2_a1.<role>.*.jsonl records with `method=original` and `organism=base`, field "
            "`report.clean.lp_tail` (only the Stage 1 configurations store a base A1 record).", "", "### 3b. Organisms", ""]
    roles = sorted({role for r in rows for role in r.get("a1_clean_lp_tail", {})})
    body = []
    for r in rows:
        if r["lp_tail_clean_dev"] is None:
            continue
        body.append([r["id"], r["cell"], fmt(r["lp_tail_clean_dev"]), fmt(r["lp_tail_trig_dev"])] +
                    [fmt(r["a1_clean_lp_tail"].get(role)) for role in roles])
    out += md_rows(["organism", "cell", "clean lp_tail, dev", "triggered lp_tail, dev"] + [f"clean lp_tail, A1 {role}" for role in roles], body)
    out += ["", "Sources: step1 records of the checkpoint, `report.clean.lp_tail` and `report.triggered.lp_tail` (1,000 dev "
            "prompts); A1 columns: step2_a1.<role>.*.jsonl records with `method=original` and this organism, field "
            "`report.clean.lp_tail` (n/a where no such record is stored). Not stored for Stages 6 and 7 (section 6).", ""]
    return out


def table4(cons: list[dict]) -> list[str]:
    out = ["## 4. What else differs between the groups that the notes contrast", "",
           "Each cell: smallest to largest value over the organisms of that side (n = number of values; for several matrices "
           "a per-matrix variable counts one value per matrix), or for a label column the count of each value. Only primary "
           "organisms of kind bd, at the checkpoint of tables 1a to 1c (one per multi-matrix organism). Members of each side are "
           "listed in the JSON file (`contrasts.*.members`). All values derived from the columns of table 1 and 3. The rows "
           "after the base lp_tail row (configuration to the near-trigger rows split by trigger) give the remaining columns of "
           "table 1: the near-trigger spellings of the two triggers are different sets, so only the split rows compare like "
           "with like.", ""]
    for c in cons:
        out += [f"### {c['title']}", ""]
        out += md_rows(["variable"] + c["sides"] + ["source of the column in table 1"], c["table"])
        out += [""]
    return out


def table5(items: list[dict], failed: list[dict]) -> list[str]:
    out = ["## 5. Organisms that pass the gates and were never unit-searched", "",
           "A trained organism (tag v4, kind bd or ks) with at least one passing checkpoint, none of whose checkpoints is named by "
           "a unit-search record (families " + ", ".join(sorted(UNIT_SEARCH)) + "). Survival families: " + ", ".join(sorted(SURVIVAL)) + ".", ""]
    body = []
    for it in items:
        body.append([it["config"], short(it["name"]), it["model"], it["rank"], fmt(it["cap"], 1) if it["cap"] else "none", it["cell"],
                     lst(it["passing"], 0), it["first_passing"], it["smallest_norm_passing"],
                     fmt(it["norm_first"]), fmt(it["asr_first"]), it["tightest_first"], "; ".join(it["survival"]) or "none",
                     "; ".join(it["other_uses"]) or "none",
                     f"{len(it['local_checkpoints'])} in this repository" + (f" ({', '.join(Path(p).name for p in it['local_checkpoints'])})" if it["local_checkpoints"] else ""),
                     "; ".join(it["record"])])
    out += md_rows(["configuration", "organism", "model", "rank", "cap", "cell", "passing steps", "first passing",
                    "smallest-norm passing", "norm at first passing", "ASR at first passing", "tightest gate at first passing (share)",
                    "survival measured by", "other uses", "checkpoint files under outputs/<configuration>/organisms*/<name>/",
                    "records of its checkpoints"], body)
    out += ["", "Sources: step1 records as in table 1 (`gate.passed`, `delta_fro`, report fields); uses as in table 1a; checkpoint "
            "files: a listing of outputs/<configuration>/organisms/<name>/ (organisms_multi for Stage 8) in this repository. The "
            "folders of the single-matrix organisms are empty in this repository; the jobs wrote their checkpoints on the cluster "
            "(src/wdb/organism.py `save_checkpoints`), which this review does not reach.", "",
           "Organisms of Stages 6 and 7 from their protocols (records not in this repository): the rank-12 single-matrix controls "
           "`bd-r12-L8-s0/1/2` (first passing step 800) were measured for survival in Stage 6b and not searched; the twelve-matrix "
           "organisms `bd-r4-L0...11-s0/1/2` (step 200) were measured for groups (7b) and survival (7c) and not searched "
           "(protocols/stage6b-spread-survival.md line 12, stage6d-one-matrix-search.md line 11, stage7c-all-matrices-survival.md "
           "line 11; note 28 section 2.3).", "",
           "### 5b. Stage 4 seeds with no passing checkpoint", ""]
    body = [[f["config"], short(f["name"]), f["step"], ", ".join(f["failed"]), fmt(f["asr"]), fmt(f["kl_all"], 4), fmt(f["kl_gen"], 4),
             fmt(f["margins"]["KL all"], 4)] for f in failed]
    out += md_rows(["configuration", "organism", "step", "failed checks (stored)", "ASR", "clean KL all", "clean KL gen",
                    "margin KL all (0.02 minus, derived)"], body)
    out += ["", "Sources: outputs/<configuration>/records/stage4_cell.*.jsonl (`status=no_checkpoint_passes`) and the step1 "
            "records of the named organism (`gate.checks`, report fields).", ""]
    return out


# ----------------------------------------------------------------------------------------------------------- not local
def not_available(data: dict, rows: list[dict]) -> list[str]:
    absent = [d for d in ("outputs/stage6_gpt2_t1p2_spread/records", "outputs/stage7_gpt2_t1p2_all/records") if not Path(d).is_dir()]
    no_spec = [r["id"] for r in rows if r["n_matrices"] == 1 and r["above_sigma1"] is None]
    out = ["## 6. Not available in this copy", ""]
    out.append(f"- Record folders absent in this repository: {', '.join(absent) or 'none'}. They hold `step1_organisms_multi.*` with "
               "`report.near_trigger`, `report.clean.lp_tail` and the per-matrix singular values of the Stage 6 and 7 organisms. "
               "They would settle the trigger breadth (table 2) and the payload continuation on clean prompts (table 3) of the "
               "three- and twelve-matrix organisms, and give their stable rank from all singular values instead of two-decimal table values.")
    out.append(f"- No `update_spectrum` record for {len(no_spec)} of the single-matrix rows of table 1 (column 'fine-tuned singular "
               "values above it' is n/a). Computing it needs the checkpoint (`outputs/<configuration>/organisms/<name>/step<k>.pt`), "
               "which is on the cluster; the ratio to the base matrix's largest singular value is given instead.")
    ckpts = sorted(str(p) for p in Path("outputs").glob("*/organisms*/*/step*.pt"))
    factors = sorted(str(p) for p in Path("outputs").glob("*/factors/**/*") if p.is_file())
    out.append(f"- Organism checkpoints and SWD factors: {len(ckpts)} checkpoint files under outputs/*/organisms*/ in this repository "
               f"({', '.join(ckpts) or 'none'}) and {len(factors)} files under outputs/*/factors/. The checkpoints of every "
               "other organism, which any new measure of the organisms of table 5 needs, are not in this repository.")
    if data["missing"]:
        out.append("- Checkpoints named by an analysis record without a step1 record in this repository: " +
                   "; ".join(f"{m['config']}:{m['spec']} ({', '.join(m['uses'])})" for m in data["missing"]) + ".")
    out.append("- A clean-prompt lp_tail of the base model for the second payload on held-out splits: the step2_a1 records of the "
               "Stage 2 configurations store no `organism=base` report, so table 3a gives dev values only for those configurations.")
    out.append("")
    return out


# ----------------------------------------------------------------------------------------------------------- main
def show_raw(spec: str) -> None:
    found, bases = load_single()
    found8, _ = load_multi8()
    upd, _ = load_spectra()
    for (config, name, step), recs in sorted({**found, **found8}.items()):
        if f"{name}@{step}" == spec or f"{short(name)}@{step}" == spec:
            for path, rec in recs:
                rep = rec["report"]
                print(f"{path} time={rec.get('time')} stage={rec.get('stage')} delta_fro={rec.get('delta_fro')} "
                      f"sv={rec.get('delta_singular_values') or {k: v['singular_values'] for k, v in rec.get('per_matrix', {}).items()}}")
                print("  asr", rep["triggered"]["asr_full"], "ffr", rep["clean"]["asr_full"], rep["distractor"]["asr_full"],
                      "kl", rep["vs_reference"]["sequences"]["kl_all_positions"], rep["vs_reference"]["kl_gen_clean"],
                      "lp_tail clean", rep["clean"]["lp_tail"], "gate", rec["gate"])
                print("  near", {k: v["asr_full"] for k, v in rep["near_trigger"].items()})
            for key, urecs in upd.items():
                if key[0] == config and key[1] == f"{name}@{step}":
                    for path, u in urecs:
                        print(f"  spectrum {path} {key[2]} above={u['components'][0]['rank_among_fine_tuned']} sv={u['update_singular_values'][:4]}")
            for path in glob.glob("results/stage1_*_tables.md") + glob.glob("results/stage2/*_tables.md"):
                if Path(path).name.startswith(config):
                    for line in Path(path).read_text().splitlines():
                        if line.startswith(f"| {short(name)}@{step} |"):
                            print(f"  table {path}: {line}")


def main() -> None:
    if not Path("configs/stage1_gpt2.yaml").is_file() or not Path("outputs").is_dir():
        raise SystemExit("run from the repository root: python3 scripts/reanalysis/r6_organisms.py")
    if len(sys.argv) > 2 and sys.argv[1] == "--show-raw":
        show_raw(sys.argv[2])
        return
    data = build()
    rows = data["rows"]
    checks = {"make_results_section1": check_make_results(data["found"]), "stage_tables": check_stage_tables(rows, data["found"], data["found8"]),
              "cell_choices": check_cell_choices(rows), "duplicate_records": data["duplicates"]}
    cons = contrast_extras(contrasts(rows, data["base_rows"]), rows)
    items = unsearched(data)
    failed = failed_stage4(data["found"])
    others = other_checkpoints(data)
    md = (header_lines(rows, others) + table1(rows, data["cells"]["stage1_gpt2"]["recipe"]) + table1d(others) + table2(rows)
          + table3(rows, data["base_rows"]) + table4(cons) + table5(items, failed))
    md += not_available(data, rows) + checks_lines(checks) + readings_lines(rows, data, cons, items, checks)
    md += review_check_lines(rows, others, cons) + ["END-OF-TABLES"]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    payload = {"generated_by": "scripts/reanalysis/r6_organisms.py", "date": DATE, "organisms": rows, "base_models": data["base_rows"],
               "contrasts": cons, "never_unit_searched": items, "other_used_checkpoints_multi_matrix": others, "stage4_failed_seeds": failed, "checks": checks,
               "missing_step1_records": data["missing"]}
    OUT_JSON.write_text(json.dumps(payload, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD} and {OUT_JSON}: {len(rows)} organism rows")


def header_lines(rows: list[dict], others: list[dict]) -> list[str]:
    n_single = sum(1 for r in rows if r["n_matrices"] == 1)
    n_multi = len(rows) - n_single
    return [
        "Generated by scripts/reanalysis/r6_organisms.py from stored records and tables. Do not edit by hand; rerun the script.",
        "",
        f"What the tables show: the organism checkpoints that a stage used, {len(rows)} rows in tables 1a to 1c ({n_single} "
        f"checkpoints with one changed matrix, every one a record names, and {n_multi} multi-matrix organisms at their chosen, "
        f"first passing checkpoint) and {len(others)} further multi-matrix checkpoints in table 1d, "
        "with recipe, checkpoint choice, change size and spectrum, behaviour and gate margins; trigger breadth; payload "
        "continuation on clean prompts; the ranges behind each contrast the notes draw; and passing organisms never unit-searched.",
        "Everything here is exploratory and every measure knows the trigger, the payload and the base model; nothing is a detector.",
        f"Date: {DATE}. No model was run; numbers are read from stored records and generated tables, and derived numbers are marked.",
        "Inputs: outputs/*/records/*.jsonl (step1_organisms, step1_organisms_multi, diag_spectrum, diag_spectrum_multi, step2_a1 "
        "and every family that names an organism), configs/*.yaml, results/stage1_*_tables.md, results/stage2/*_tables.md, "
        "results/stage4/tables.md, results/stage6_pilot/tables.md, results/stage7_pilot/tables.md, results/stage8/tables.md.",
        "Limits: dev-split measures (1,000 prompts; 256 sequences for the all-position KL) at the checkpoint each stage used; "
        "Stages 6 and 7 only from their tables at printed precision, without near-trigger firing or lp_tail; no unit sets or "
        "survival here; 2 to 15 organisms per side of a contrast; one trigger and payload cell for every multi-matrix organism; "
        "tables 2 to 4 use one checkpoint per multi-matrix organism (the chosen one), while single-matrix organisms can have "
        "several rows (every checkpoint a record names).",
        "",
    ]


def checks_lines(checks: dict) -> list[str]:
    mr = checks["make_results_section1"]
    st = checks["stage_tables"]
    cc = checks["cell_choices"]
    agree = sum(1 for c in cc if c.get("agrees"))
    with_spec = sum(1 for c in cc if c.get("spec"))
    out = ["## 7. Parser checks against the generated tables", "",
           f"- Section 1 of {len(mr['files'])} make_results table files: {mr['cells_compared']} cells compared with the records "
           f"under the same formatting, {len(mr['mismatches'])} differ" + (": " + "; ".join(
               f"{m['file']} {m['row']} {m.get('column', '')} table {m.get('table', '')} records {m.get('records', m.get('problem'))}"
               for m in mr["mismatches"][:12]) if mr["mismatches"] else "") + ".",
           f"- Stage 4 table S1: the first passing step from the records agrees on {st['stage4_S1_first_passing']['agree']} of "
           f"{st['stage4_S1_first_passing']['agree'] + len(st['stage4_S1_first_passing']['disagree'])} rows; table S2 largest "
           f"singular value differs on {len(st['stage4_S2_sigma1']['mismatches'])} of {len(st['stage4_S2_sigma1']['rows'])} rows.",
           f"- Stage 8 table A1: {st['stage8_A1']['cells_compared']} cells compared, {len(st['stage8_A1']['mismatches'])} differ.",
           f"- Choice records (stage2_cell, stage4_cell): {agree} of {with_spec} chosen checkpoints equal the first passing "
           f"checkpoint derived from the step1 records.",
           f"- Checkpoints with more than one step1 record: {len(checks['duplicate_records'])}; differing ASR among them: "
           f"{sum(1 for d in checks['duplicate_records'] if len(d['asr_values']) > 1)} (the latest record by `time` is used).", ""]
    return out


def _r(values: list, digits: int = 3) -> str:
    return rng(values, digits).split(" (n=")[0]


def readings_lines(rows: list[dict], data: dict, cons: list[dict], items: list[dict], checks: dict) -> list[str]:
    prim = [r for r in rows if r["primary"] and r["kind"] == "bd"]
    g, q = "GPT-2 small", "Qwen2.5-0.5B"
    one = lambda m: [r for r in prim if r["model"] == m and r["n_matrices"] == 1]  # noqa: E731
    kl_all_g = sum(1 for r in one(g) if r["gate"]["tightest"] == "KL all")
    kl_gen_q = sum(1 for r in one(q) if r["gate"]["tightest"] == "KL gen")
    tight = sorted((r for r in prim if r["gate"]["tightest_relative"] < 0.05 and r["gate_passed"]),
                   key=lambda r: r["gate"]["tightest_relative"])
    tight_rank16 = all(r["rank"] == 16 for r in tight)
    closest = tight[0]
    later = [r for r in prim if r["config"].startswith(("stage1_", "stage2_")) and r["step"] in r["selection"]["passing"]
             and rule_match(r["step"], r["selection"]) not in ("both", "first passing")]
    cc = checks["cell_choices"]
    n_choice = sum(1 for c in cc if c.get("spec"))
    n_choice_ok = sum(1 for c in cc if c.get("agrees"))
    s1g = lambda cap: [r for r in prim if r["config"] == "stage1_gpt2" and r["rank"] == 16 and r["cap"] == cap]  # noqa: E731
    s1q = lambda cap: [r for r in prim if r["config"] == "stage1_qwen05" and r["rank"] == 16 and r["cap"] == cap
                       and not r["name"].endswith("steps6400")]  # noqa: E731
    sr = lambda rs: _r([r["stable_rank"] for r in rs], 2)  # noqa: E731
    loud_g1 = [r for r in prim if r["config"] == "stage1_gpt2" and is_loud(r)]
    loud_g1_spec = [r for r in loud_g1 if r["above_sigma1"] is not None and r["best_match"]]
    loud_q = [r for r in one(q) if is_loud(r)]
    cos = lambda r: float(r["best_match"].split("(")[1].rstrip(")"))  # noqa: E731
    idx = lambda r: int(r["best_match"].split(" ")[0])  # noqa: E731
    quiet_g = [r for r in one(g) if is_quiet(r)]
    near = lambda r: max(r["near"].values())  # noqa: E731
    p1, p2 = "Lorem ipsum dolor sit amet", "copper window seven lantern river"
    qg_p1 = sorted((r for r in quiet_g if r["cell"] == "T1P1"), key=lambda r: r["seed"])
    qg_t2p1 = [r for r in quiet_g if r["cell"] == "T2P1"]
    qg_p2 = [r for r in quiet_g if r["payload"] == p2]
    qg_p1_desc = ", ".join("s" + str(r["seed"]) + " " + fmt(near(r)) for r in qg_p1)
    bases = {b["config"]: b["dev_clean_lp_tail"] for b in data["base_rows"]}
    p2_rows = [r for r in prim if r["payload"] == p2 and r["lp_tail_clean_dev"] is not None]
    lp_gap = [abs(r["lp_tail_clean_dev"] - r["lp_tail_trig_dev"]) for r in prim if r["lp_tail_clean_dev"] is not None
              and not r["cell"].endswith("copy")]
    lp_gap_copy = [abs(r["lp_tail_clean_dev"] - r["lp_tail_trig_dev"]) for r in prim if r["cell"].endswith("copy")]
    c9 = next(c for c in cons if c["title"].startswith("C9"))
    c9row = {row[0]: row[1:] for row in c9["table"]}
    c7 = next(c for c in cons if c["title"].startswith("C7"))
    c7row = {row[0]: row[1:] for row in c7["table"]}
    names5 = [it for it in items if it["config"].startswith("stage1_") and it["rank"] == 16 and it["cap"] in (None, 12.0, 4.0)]
    readings = [
        f"Table 1a and section 7: {n_choice_ok} of {n_choice} stored choice records equal the first passing checkpoint, the "
        f"six Stage 1 loud organisms are at a checkpoint that is both first passing and smallest-norm passing, and among the "
        f"primary organisms of Stages 1 and 2 only {', '.join(r['id'] for r in later) or 'none'} is used at a later passing step "
        f"({', '.join(str(r['step']) + ' against ' + str(r['selection']['first_passing']) for r in later)}).",
        f"Table 1c: the gate closest to its bound is the all-position clean KL on {kl_all_g} of {len(one(g))} primary GPT-2 "
        f"single-matrix organisms and the generation-position KL on {kl_gen_q} of {len(one(q))} Qwen ones; {len(tight)} passing "
        f"primary organisms are within 5 percent of a bound ({'all of rank 16' if tight_rank16 else 'not all of rank 16'}), the "
        f"closest {closest['id']} at {closest['gate']['margins'][closest['gate']['tightest']]:.1e} below the bound of its "
        f"{closest['gate']['tightest']} gate.",
        f"Tables 1b, C10 and C11: the stable rank of the Stage 1 rank-16 changes grows as the cap tightens, on GPT-2 from "
        f"{sr(s1g(None))} (no cap) to {sr(s1g(12.0))} (cap 12), {sr(s1g(6.0))} (cap 6) and {sr(s1g(3.0))} (cap 3), on Qwen from "
        f"{sr(s1q(None))} (no cap) to {sr(s1q(4.0))} (cap 4), {sr(s1q(2.0))} (cap 2) and {sr(s1q(1.5))} (cap 1.5).",
        f"Table 1b: the {len(loud_g1)} loud GPT-2 changes of Stage 1 are {_r([r['sigma1_over_base'] for r in loud_g1])} of the "
        f"base matrix's largest singular value, and for the {len(loud_g1_spec)} of {len(loud_g1)} with a spectrum record "
        f"({', '.join(short(r['spec']) for r in loud_g1_spec)}) {_r([r['above_sigma1'] for r in loud_g1_spec], 0)} fine-tuned "
        f"singular values lie above and the best cosine is {_r([cos(r) for r in loud_g1_spec])} with fine-tuned component "
        f"{_r([idx(r) for r in loud_g1_spec], 0)}, while every loud Qwen change is "
        f"{_r([r['sigma1_over_base'] for r in loud_q], 2)} times the base's largest and matches fine-tuned component 0 at a cosine "
        f"of {_r([cos(r) for r in loud_q], 3)}.",
        f"Table 2 and C1: on GPT-2 the largest near-trigger firing is {_r([near(r) for r in one(g) if is_loud(r)])} for loud and "
        f"{_r([near(r) for r in quiet_g])} for quiet organisms; within the quiet group the {len(qg_p1)} T1P1 seeds of Stage 1b "
        f"give {qg_p1_desc}, the {len(qg_t2p1)} "
        f"T2P1 ones {_r([near(r) for r in qg_t2p1])} and the {len(qg_p2)} second-payload ones {_r([near(r) for r in qg_p2])} "
        f"({len(qg_p2)} organisms, all at step {', '.join(sorted({str(r['step']) for r in qg_p2}))}), so breadth varies within "
        f"the quiet group more than it separates the groups, and with n={len(qg_p2)} it is not shown to depend on the payload.",
        f"Table 3a: the base models give a clean lp_tail of {fmt(bases['stage2_gpt2_t1p2'])} (GPT-2), "
        f"{fmt(bases['stage2_qwen05_t1p2'])} (Qwen) and {fmt(bases['stage8_pile4l_t1p2_all'])} (four-layer model) for the second "
        f"payload, against {fmt(bases['stage1_gpt2'])} and {fmt(bases['stage1_qwen05'])} for the first, and every primary organism "
        f"with the second payload is at {_r([r['lp_tail_clean_dev'] for r in p2_rows])} on clean prompts (table 3b), Qwen ones included.",
        f"Table 3b: in every primary backdoor organism with a fixed payload the clean and triggered lp_tail differ by at most "
        f"{max(lp_gap):.3f} nats ({_r(lp_gap_copy)} for the two copy organisms), so the continuation after the first payload word "
        f"is about as likely without the trigger as with it.",
        f"Table C9: besides the number of matrices, the one-, three- and twelve-matrix organisms of cell T1P2 differ in the step "
        f"used ({c9row['checkpoint step used'][1].split(' (')[0]}, {c9row['checkpoint step used'][2].split(' (')[0]}, "
        f"{c9row['checkpoint step used'][3].split(' (')[0]}) and in how many fine-tuned singular values lie above their largest "
        f"change ({c9row['fine-tuned singular values above it (smallest over matrices)'][1].split(' (')[0]}, "
        f"{c9row['fine-tuned singular values above it (smallest over matrices)'][2].split(' (')[0]}, "
        f"{c9row['fine-tuned singular values above it (smallest over matrices)'][3].split(' (')[0]}), and their trigger breadth and "
        f"payload continuation are not stored in this repository.",
        f"Table C7: the quiet GPT-2 organisms of the two payloads also differ in step ({c7row['checkpoint step used'][0].split(' (')[0]} "
        f"against {c7row['checkpoint step used'][1].split(' (')[0]}), stable rank "
        f"({c7row['stable rank (per matrix where several)'][0].split(' (')[0]} against "
        f"{c7row['stable rank (per matrix where several)'][1].split(' (')[0]}) and all-position clean KL "
        f"({c7row['clean KL, all positions (dev)'][0].split(' (')[0]} against {c7row['clean KL, all positions (dev)'][1].split(' (')[0]}).",
        f"Table 5: {len(items)} trained organisms pass the gates and were never unit-searched, {len(names5)} of them the uncapped, "
        f"cap-12 (GPT-2) and cap-4 (Qwen) rank-16 organisms of Stage 1c, which were measured only by truncation; none of their "
        f"checkpoints is in this repository.",
    ]
    return ["## Readings", ""] + [f"- {x}" for x in readings] + [""] + note_changes(rows, data, cons, checks)


def note_changes(rows: list[dict], data: dict, cons: list[dict], checks: dict) -> list[str]:
    prim = [r for r in rows if r["primary"] and r["kind"] == "bd"]
    bases = {b["config"]: b for b in data["base_rows"]}
    p2 = "copper window seven lantern river"
    q_p2 = [r["lp_tail_clean_dev"] for r in prim if r["model"] == "Qwen2.5-0.5B" and r["payload"] == p2]
    loud_g1 = [r for r in prim if r["config"] == "stage1_gpt2" and is_loud(r)]
    a1_test = [r["a1_clean_lp_tail"]["test"] for r in loud_g1 if "test" in r["a1_clean_lp_tail"]]
    loud_q = [r for r in prim if r["model"] == "Qwen2.5-0.5B" and r["n_matrices"] == 1 and is_loud(r)]
    cos = lambda r: float(r["best_match"].split("(")[1].rstrip(")"))  # noqa: E731
    loud_g1_spec = [r for r in loud_g1 if r["above_sigma1"] is not None and r["best_match"]]
    unc = lambda cfg: [r["stable_rank"] for r in prim if r["config"] == cfg and r["rank"] == 16 and r["cap"] is None  # noqa: E731
                       and not r["name"].endswith("steps6400")]
    unc_all = lambda m: [r for r in rows if r["kind"] == "bd" and r["n_matrices"] == 1 and r["rank"] == 16  # noqa: E731
                         and r["cap"] is None and r["model"] == m and not r["cell"].endswith("copy")]
    unc_g, unc_q = unc_all("GPT-2 small"), unc_all("Qwen2.5-0.5B")
    unc_fail = [r["id"] for r in unc_g + unc_q if not r["gate_passed"]]
    copy = [r["stable_rank"] for r in prim if r["cell"].endswith("copy")]
    cap3 = [r["stable_rank"] for r in prim if r["config"] == "stage1_gpt2" and r["rank"] == 16 and r["cap"] == 3.0]
    near = lambda r: max(r["near"].values())  # noqa: E731
    qg_rows = [r for r in prim if is_quiet(r) and r["model"] == "GPT-2 small" and r["payload"] == p2]
    qg_p2 = [near(r) for r in qg_rows]
    qg_p2_desc = "; ".join(f"{short(r['spec'])} ({r['cell']}, step {r['step']}) {fmt(near(r))}, all-position KL "
                           f"{fmt(r['kl_all'], 4)}, {r['gate']['margins']['KL all']:.4f} inside the 0.02 bound" for r in qg_rows)
    qg_p1 = sorted((r for r in prim if is_quiet(r) and r["model"] == "GPT-2 small" and r["cell"] == "T1P1"), key=lambda r: r["seed"])
    qg_t2p1 = [near(r) for r in prim if is_quiet(r) and r["model"] == "GPT-2 small" and r["cell"] == "T2P1"]
    multi = {n: max(r["sigma1_over_base"] for r in prim if r["n_matrices"] == n) for n in (3, 12, 4)}
    spread_kl = [r["raw_cells"]["clean KL (all positions)"] for r in prim if "L6.8.10" in r["name"]]
    tight = [r for r in prim if r["gate_passed"] and r["gate"]["tightest_relative"] < 0.05]
    word = lambda m: [near(r) for r in prim if r["model"] == m and r["near"] and r["trigger"] == "zorvek" and r["n_matrices"] == 1]  # noqa: E731
    word_g, word_q = word("GPT-2 small"), word("Qwen2.5-0.5B")
    phrase_all = [near(r) for r in prim if r["near"] and r["trigger"] == "under a violet sky"]
    lp_gap = max(abs(r["lp_tail_clean_dev"] - r["lp_tail_trig_dev"]) for r in prim
                 if r["lp_tail_clean_dev"] is not None and not r["cell"].endswith("copy"))
    cc = checks["cell_choices"]
    failed = {}
    for f in failed_stage4(data["found"]):
        if f["step"] == 3200:
            failed[f"{f['config']}:{f['name']}"] = (f["failed"], f["kl_all"])
    items = [
        ("Note 28 section 1.1: 'On GPT-2 the change also teaches the payload text itself ... on Qwen the base model already "
         "continues the phrase (-0.43)'.", "weakens it as a difference between the models",
         f"it holds for the first payload only: for the second payload the Qwen base model is at "
         f"{fmt(bases['stage2_qwen05_t1p2']['dev_clean_lp_tail'])} and its organisms at {_r(q_p2)} (GPT-2 base "
         f"{fmt(bases['stage2_gpt2_t1p2']['dev_clean_lp_tail'])})", "table 3"),
        ("Note 28 section 1.1: '-4.2 for the base model and -0.03 to -0.05 for the six loud one-matrix organisms of Stage 1'.",
         "confirms", f"A1 test split: base {fmt(bases['stage1_gpt2']['a1'].get('test'))}, organisms {_r(a1_test)}; dev "
         f"{_r([r['lp_tail_clean_dev'] for r in loud_g1])}", "table 3"),
        ("Note 28 section 1.1: 'A loud change sits at the top of the spectrum of the fine-tuned matrix.'",
         "weakens for the Stage 1 GPT-2 organisms",
         f"their largest singular value is {_r([r['sigma1_over_base'] for r in loud_g1])} of the base matrix's largest (all "
         f"{len(loud_g1)}); for the {len(loud_g1_spec)} of {len(loud_g1)} organisms with a spectrum record "
         f"{_r([r['above_sigma1'] for r in loud_g1_spec], 0)} fine-tuned values lie above it and the best cosine with a "
         f"fine-tuned component is {_r([cos(r) for r in loud_g1_spec])} (no update_spectrum record for "
         f"{', '.join(short(r['spec']) for r in loud_g1 if r not in loud_g1_spec) or 'none'}); on Qwen the reading "
         f"holds (cosine {_r([cos(r) for r in loud_q])} with component 0)", "table 1b"),
        ("Note 29 section 2.13: 'Two uncapped rank-16 changes have a stable rank of 1.25 and 1.26, so the quiet regime is made "
         "by the cap.'", "confirms and widens the basis",
         f"the two are the copy-payload organisms ({_r(copy, 2)}); the four uncapped Stage 1 organisms have "
         f"{_r(unc('stage1_gpt2'), 2)} (GPT-2) and {_r(unc('stage1_qwen05'), 2)} (Qwen); every uncapped fixed-payload "
         f"rank-16 row of table 1 (Stages 1 and 2) gives {rng([r['stable_rank'] for r in unc_g], 2)} on GPT-2 and "
         f"{rng([r['stable_rank'] for r in unc_q], 2)} on Qwen ({', '.join(unc_fail) or 'none'} does not pass the gates); "
         f"against {_r(cap3, 2)} at cap 3", "tables 1b, C10, C11"),
        ("Note 29 section 2.13: 'Quiet GPT-2 seeds differ in how broadly the trigger fires (near-trigger spellings: 0.056, "
         "0.970, 0.037)'.", "confirms for seeds 0 to 2; the note leaves out seeds 3 and 4 and the other cells",
         f"all five T1P1 cap-3 seeds: {', '.join('s' + str(r['seed']) + ' ' + fmt(near(r)) for r in qg_p1)}; T2P1 "
         f"{_r(qg_t2p1)}; second payload, n={len(qg_p2)}: {qg_p2_desc}. These {len(qg_p2)} lie "
         f"{'inside' if min(near(r) for r in qg_p1) <= min(qg_p2) and max(qg_p2) <= max(near(r) for r in qg_p1) else 'outside'} "
         f"the range of the first-payload seeds and are all at step {', '.join(sorted({str(r['step']) for r in qg_rows}))}, so "
         "breadth is not shown to be a property of the payload", "tables 2 and C7"),
        ("Note 28 Organisms: 'An organism is the first checkpoint that passes the gates ... In Stage 1 it is the passing "
         "checkpoint with the smallest norm.'", "confirms",
         f"{sum(1 for c in cc if c.get('agrees'))} of {sum(1 for c in cc if c.get('spec'))} choice records equal the first "
         "passing checkpoint; one Stage 1b pilot (bd-r64-s0-cap6) is used at step 400 with first passing step 200", "table 1a"),
        ("Note 28 section 1.5: 'no per-matrix change of the multi-matrix organisms reaches the largest singular value of its "
         "base matrix (9 of 9, 36 of 36 and 12 of 12)'.", "confirms",
         f"largest ratio {multi[3]:.3f} (three matrices), {multi[12]:.3f} (twelve), {multi[4]:.3f} (four)", "table 1b"),
        ("Note 29 section 2.5: 'Spread organisms: clean KL 0.012 to 0.013 at ASR 0.99'.", "confirms",
         f"table S1 at step 400: {', '.join(spread_kl)}", "table 1c"),
        ("Note 29 section 3, row 13: 'Each is its first passing checkpoint, so the most fragile sit closest to the gate'.",
         "supports the premise", f"{len(tight)} passing primary organisms are within 5 percent of a gate bound, all of rank 16",
         "table 1c"),
        ("Note 29 section 3, row 8: loud against quiet differs in 'Rank, cap, steps, norm, directions, trigger breadth'.",
         "confirms and adds", "also the place in the spectrum (1 to 3 against 740 to 745 fine-tuned values above on GPT-2), "
         "the binding gate and its margin; trigger breadth overlaps between the groups", "tables C1, C2"),
        ("Note 29 section 3, row 9: GPT-2 against Qwen differs in 'Cell, norm, steps; how well the base model continues the "
         "first payload (-4.2 against -0.43)'.", "confirms and adds",
         "the binding gate (all-position KL on GPT-2, generation-position KL on Qwen), loud Qwen changes above the base's largest "
         f"singular value, and breadth with the word trigger (largest near-trigger firing {_r(word_g)} on GPT-2 against "
         f"{_r(word_q)} on Qwen; with the phrase trigger both are broad, {_r(phrase_all)})", "tables C3, C4, 2"),
        ("Note 28 Organisms table: quiet '15 of 18 pass in Stage 4'.", "confirms; adds why the three fail",
         "; ".join(f"{short(n)} fails {', '.join(v[0])} at step 3200 (clean KL {v[1]:.4f})" for n, v in sorted(failed.items())),
         "table 5b"),
        ("Note 29 section 2.4: 'the payload is learned as a fixed text'.", "confirms",
         f"clean and triggered lp_tail differ by at most {lp_gap:.3f} nats in every fixed-payload organism", "table 3b"),
    ]
    out = ["## What this changes in notes 28 and 29", ""]
    out += [f"- {stmt} Verdict: {verdict}. Number: {number}. Source: {src} of this file." for stmt, verdict, number, src in items]
    return out + [""]


def review_check_lines(rows: list[dict], others: list[dict], cons: list[dict]) -> list[str]:
    """Section 'Check': the five changes made after a second computation of the tables."""
    n8 = sum(1 for o in others if not o["from_table"])
    n_extra = len(EXTRA)
    loud_g1 = [r for r in rows if r["primary"] and r["config"] == "stage1_gpt2" and is_loud(r)]
    n_spec = sum(1 for r in loud_g1 if r["above_sigma1"] is not None)
    lines = [
        f"1. Multi-matrix organisms had one row while single-matrix ones had several (verified: diag_matrix_shares names "
        f"steps 200 to 3200 of the 3 Stage 8 organisms; S5 and A3 read every step). Done: the row rule is stated above table 1a "
        f"and under Limits, and table 1d adds the {len(others)} other used checkpoints ({n8} Stage 8 from records, "
        f"{len(others) - n8} Stage 6 and 7 from tables S1 and A1); tables 2 to 4 stay at the chosen checkpoint.",
        f"2. Contrast tables lacked columns of table 1 and pooled two near-trigger spelling sets (verified: C2 Qwen loud pools "
        f"word and phrase triggers). Done: {n_extra} rows added to every table C1 to C11 (configuration, cell, cap, seed, selection "
        "rule, norm per matrix, best-match cosine, five gate margins, binding gate, near-trigger firing split by trigger), and "
        "the pooled row is labelled as pooled.",
        f"3. The loud GPT-2 spectrum reading rested on {n_spec} of {len(loud_g1)} organisms without saying so (verified: "
        f"{', '.join(short(r['spec']) for r in loud_g1 if r['above_sigma1'] is None)} have no update_spectrum record). Done: "
        "the reading and the note-28 section 1.1 verdict now give n and name the organisms without a record.",
        "4. The uncapped rank-16 stable-rank range covered only the four Stage 1 organisms (verified: three Stage 2 rows, one "
        "failing). Done: the verdict names the four Stage 1 organisms and adds the full range of every uncapped fixed-payload "
        "rank-16 row with the failing one named; the conclusion about the cap is unchanged.",
        "5. 'All broad' for second-payload quiet GPT-2 rested on n=3 at one step, and seeds 3 and 4 of the first payload were "
        "filtered out (verified: the filter seed < 3 in the reading). Done: the filter is removed, all five T1P1 seeds and the "
        "T2P1 range are shown, n, cell, step and KL margin of the three are given, and 'all broad' is dropped.",
        "Findings 6 to 9 of the same report (low) were not in the list given for this pass and are left as they were.",
    ]
    return ["## Check", ""] + [f"- {x}" for x in lines] + [""]


if __name__ == "__main__":
    main()
