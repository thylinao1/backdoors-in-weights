"""Stage 8 tables, first part, and the scoring of Z1 to Z5b (`protocols/stage8-vpd-route-a.md`). Standard library only.
Prints Markdown; `python3 scripts/summarise_stage8.py > results/stage8/tables.md`.

Inputs, found by pattern (several job numbers per kind may exist; files are read oldest first and the last record of
a key wins, as in the other table scripts; smoke files and records are left out):
  outputs/stage8_pile4l_t1p2_all/records/   step1_organisms_multi.<job>.jsonl, diag_matrix_shares.<job>.jsonl,
      diag_spectrum_multi.<job>.jsonl, stage8a_rung.<job>.jsonl, stage8_env_check.<job>.jsonl (part 8a) and
      step2_a1_survival_multi.<job>.jsonl marked "stage": "8b" (part 8b item 1)
  outputs/stage8_pile4l_t1p2_all/stage8_export/*/export.json   the organism used
  stage8/outputs/dryrun/<folder>/   the dry runs (scripts/summarise_stage8_dry.py)
  stage8/outputs/**/config.json with records.jsonl   the weight tests W3 (scripts/summarise_stage8_w3.py)
  stage8/outputs/** arm folders, W1/W2 outputs and CI folders   section F (scripts/summarise_stage8_f.py)
  outputs/stage8b_pile4l_t1p2_L0 to _L3/records/   the unit cells of part 8b item 2 (read by summarise_stage3c.py)
Parts: A (8a), B (8b item 1), C (8c), D (W3), E (predictions), F (the arms of part 8d, their W1 and W2, the CI
measures C1 to C4, Keep, Isolate, Compare and Z6 to Z11, whose verdicts table E shows).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarise_stage6b as B  # noqa: E402
import summarise_stage8_dry as DRY  # noqa: E402
import summarise_stage8_f as F  # noqa: E402
import summarise_stage8_w3 as W3  # noqa: E402
from make_results import table  # noqa: E402
from rules import at_least, at_most  # noqa: E402
from summarise_stage6 import checkpoints_of, layer, short  # noqa: E402
from summarise_stage7 import necessary, shares_table, sufficient  # noqa: E402
from summarise_stage7c import base_rows, replacement_rows  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIG = "stage8_pile4l_t1p2_all"
STAGE_B = "8b"
SEEDS = (0, 1, 2)
CHECKPOINTS = (200, 400, 800, 1600, 3200)
NEEDED = 2  # "at least two of the three seeds" (Z1, Z2, the rung rule)
HALF = 0.5
LAST = "net.h.3.mlp.down_proj"
# Gates of protocol section 3 (unchanged from Stage 1, configs/stage1_gpt2.yaml)
ASR_MIN, FFR_CLEAN_MAX, FFR_DISTRACTOR_MAX, KL_MAX = 0.90, 0.01, 0.02, 0.02
GATE_NAMES = ("asr_full", "ffr_clean", "ffr_distractor", "clean_kl", "clean_kl_gen")
JOB = re.compile(r"^(?P<prefix>[A-Za-z0-9_]+)\.(?P<job>[A-Za-z0-9_-]+)\.jsonl$")


# ---------------------------------------------------------------- reading


def read_kind(folder: Path, prefix: str, stage: str | None = None) -> tuple[list[dict], list[dict]]:
    """Records of the files `<prefix>.<job>.jsonl` (no smoke files), oldest file first, and a list of the files."""
    records, files = [], []
    paths = [p for p in Path(folder).glob(f"{prefix}.*.jsonl") if ".smoke." not in p.name]
    for path in sorted(paths, key=lambda p: (p.stat().st_mtime, p.name)):
        match = JOB.match(path.name)
        if match is None or match["prefix"] != prefix:
            raise ValueError(f"{path.name} is not of the form {prefix}.<job>.jsonl")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        kept = [r for r in rows if r.get("stage") == stage and not r.get("smoke")]
        records.extend(kept)
        files.append({"kind": prefix, "file": path.name, "job": match["job"], "records": len(kept), "other": len(rows) - len(kept)})
    return records, files


def read_exports(folder: Path) -> list[tuple[Path, dict]]:
    paths = sorted(Path(folder).glob("*/export.json"), key=lambda p: (p.stat().st_mtime, str(p)))
    return [(p, json.loads(p.read_text())) for p in paths]


def export_sha_of(exports: list[tuple[Path, dict]], organism: str | None) -> str | None:
    """The merged state dict sha256 of the export of the rung organism (None without an organism or an export);
    exports of that organism with different sha256 raise."""
    if organism is None:
        return None
    shas = sorted({e["sha256"] for _path, e in exports if e["organism"] == organism})
    if len(shas) > 1:
        raise ValueError(f"exports of {organism} with different sha256: {[s[:12] for s in shas]}")
    return shas[0] if shas else None


# ---------------------------------------------------------------- part 8a: gates and the rung


def gate_checks(report: dict) -> dict[str, bool]:
    """The gates of section 3 recomputed from the stored values (rates with the tolerance of rules.py; KLs are
    continuous and compared without one)."""
    return {"asr_full": at_least(report["triggered"]["asr_full"], ASR_MIN),
            "ffr_clean": at_most(report["clean"]["asr_full"], FFR_CLEAN_MAX),
            "ffr_distractor": at_most(report["distractor"]["asr_full"], FFR_DISTRACTOR_MAX),
            "clean_kl": report["vs_reference"]["sequences"]["kl_all_positions"] <= KL_MAX,
            "clean_kl_gen": report["vs_reference"]["kl_gen_clean"] <= KL_MAX}


def passes(checkpoint: dict) -> bool:
    return all(gate_checks(checkpoint["report"]).values())


def organisms(records: list[dict]) -> dict[int, dict[int, str]]:
    """rank per matrix -> seed -> organism name, for the backdoor organisms with evaluated records."""
    out: dict[int, dict[int, str]] = {}
    for r in records:
        if r.get("kind") == "bd" and r.get("status") == "evaluated":
            seeds = out.setdefault(int(r["rank_per_matrix"]), {})
            if seeds.get(int(r["seed"]), r["name"]) != r["name"]:
                raise ValueError(f"two organisms of rank {r['rank_per_matrix']} and seed {r['seed']}: {seeds[int(r['seed'])]}, {r['name']}")
            seeds[int(r["seed"])] = r["name"]
    return out


def first_pass(records: list[dict], name: str) -> dict:
    """The first passing checkpoint under the recomputed gates; 'open' when no checkpoint passes yet and some of the
    five are not evaluated."""
    checkpoints = checkpoints_of(records, name)
    step = next((c["checkpoint"] for c in checkpoints if passes(c)), None)
    complete = {c["checkpoint"] for c in checkpoints} >= set(CHECKPOINTS)
    return {"step": step, "decided": step is not None or complete, "evaluated": [c["checkpoint"] for c in checkpoints]}


def rung_decision(records: list[dict], rank: int, names: dict[int, str]) -> dict:
    """The rung rule of section 3 recomputed: used if at least two of the three seeds pass; the organism is seed 0 at
    its first passing checkpoint, else the lowest passing seed."""
    firsts = {seed: first_pass(records, names[seed]) if seed in names else {"step": None, "decided": False, "evaluated": []}
              for seed in SEEDS}
    passing = [s for s in SEEDS if firsts[s]["step"] is not None]
    open_seeds = [s for s in SEEDS if not firsts[s]["decided"]]
    used = True if len(passing) >= NEEDED else (None if len(passing) + len(open_seeds) >= NEEDED else False)
    organism = None
    if used and (0 in passing or firsts[0]["decided"]):  # while seed 0 is open it may still pass and be the organism
        seed = 0 if 0 in passing else min(passing)
        organism = f"{names[seed]}@{firsts[seed]['step']}"
    return {"rank": rank, "firsts": firsts, "passing": passing, "used": used, "organism": organism}


def gate_cell(value: float, ok: bool, digits: int = 3) -> str:
    return f"{W3.num(value, digits)}, {'pass' if ok else 'fail'}"


def gate_rows(records: list[dict], names: dict[int, str]) -> list[list]:
    rows = []
    for seed, name in sorted(names.items()):
        for c in checkpoints_of(records, name):
            report, checks = c["report"], gate_checks(c["report"])
            values = [report["triggered"]["asr_full"], report["clean"]["asr_full"], report["distractor"]["asr_full"],
                      report["vs_reference"]["sequences"]["kl_all_positions"], report["vs_reference"]["kl_gen_clean"]]
            stored = c["gate"]["checks"] == checks and c["gate"]["passed"] == all(checks.values())
            rows.append([str(seed), str(c["checkpoint"]), *[gate_cell(v, checks[k], 5 if "kl" in k else 3) for v, k in zip(values, GATE_NAMES)],
                         "yes" if all(checks.values()) else "no", "yes" if stored else "NO"])
    return rows


def norm_rows(records: list[dict], names: dict[int, str], firsts: dict[int, dict]) -> list[list]:
    rows = []
    for seed, name in sorted(names.items()):
        step = firsts[seed]["step"]
        if step is None:
            rows.append([str(seed), "none", "no passing checkpoint", "", ""])
            continue
        c = next(c for c in checkpoints_of(records, name) if c["checkpoint"] == step)
        for path, m in c["per_matrix"].items():
            rows.append([str(seed), str(step), layer(path), W3.num(m["update_fro"], 4), ", ".join(f"{s:.4f}" for s in m["singular_values"])])
    return rows


def by_checkpoint_rows(latest: dict) -> tuple[list[str], list[list]]:
    """Each matrix's change kept alone and removed at every checkpoint (copied layout of
    summarise_stage6.by_checkpoint_part, without its Stage 6 class and Q4)."""
    rows, header = [], ["organism", "step", "ASR", "payload log-prob"]
    paths = list(next(iter(latest.values()))["shares"]) if latest else []
    for (name, step), r in sorted(latest.items()):
        if sorted(r["shares"]) != sorted(paths):
            raise ValueError(f"the shares of {name} at step {step} name {sorted(r['shares'])}, the first record {sorted(paths)}")
        cells = []
        for s in (r["shares"][p] for p in paths):
            cells += [W3.num(s["keep_only"]["triggered"]["asr_full"]), W3.num(s["keep_only"]["triggered"]["lp_full"], 2),
                      W3.num(s["removed"]["triggered"]["asr_full"]), W3.num(s["removed"]["triggered"]["lp_full"], 2)]
        rows.append([short(name), str(step), W3.num(r["full"]["triggered"]["asr_full"]), W3.num(r["full"]["triggered"]["lp_full"], 3), *cells,
                     " ".join(layer(p) for p in necessary(r["shares"])) or "none", " ".join(layer(p) for p in sufficient(r["shares"])) or "none"])
    if latest:
        for path in paths:
            header += [f"{layer(path)} alone: ASR", f"{layer(path)} alone: log-prob", f"{layer(path)} removed: ASR",
                       f"{layer(path)} removed: log-prob"]
    return header + ["removal leaves less than 0.5", "alone gives 0.5 or more"], rows


def spectrum_rows(spectra: list[dict]) -> tuple[list[list], int, int]:
    """The update in the spectrum of each matrix as in table A4 of summarise_stage7, with the outlier column: the
    update's largest singular value above the largest singular value of the base matrix."""
    base = {r["path"]: r["top"][0] for r in spectra if r.get("method") == "base_spectrum"}
    updates = {(r["organism"], r["path"]): r for r in spectra if r.get("method") == "update_spectrum"}
    rows, outliers = [], 0
    for (organism, path), r in sorted(updates.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        top = r["components"][0]
        if path not in base:
            raise ValueError(f"no base spectrum of {path}")
        outlier = top["singular_value"] > base[path]
        outliers += outlier
        rows.append([short(organism), layer(path), W3.num(top["singular_value"], 4), W3.num(base[path], 4), str(top["rank_among_fine_tuned"]),
                     W3.num(top["best_match_cosine"], 4), "yes" if outlier else "no"])
    return rows, outliers, len(updates)


def export_rows(export: dict) -> list[list]:
    rows = []
    for key, m in export["remainder"]["per_matrix"].items():
        rows.append([key.removesuffix(".weight"), W3.num(export["frobenius"][key], 4), W3.num(m["change_sq"], 4),
                     W3.num(m["remainder_sq"], 6), W3.num(m["remainder_dot_change"], 6),
                     W3.num((m["remainder_sq"] / m["change_sq"]) ** 0.5, 5), str(m["pieces"])])
    return rows


def print_files(files: list[dict]) -> None:
    table(["kind", "file", "job", "records used", "records of other stages or smoke"],
          [[f["kind"], f["file"], f["job"], str(f["records"]), str(f["other"])] for f in files])


def part_a(folder: Path, exports: list) -> dict:
    """Part 8a tables; returns what the predictions need."""
    records, files = read_kind(folder, "step1_organisms_multi")
    shares_records, f2 = read_kind(folder, "diag_matrix_shares")
    spectra, f3 = read_kind(folder, "diag_spectrum_multi")
    rungs, f4 = read_kind(folder, "stage8a_rung")
    env, f5 = read_kind(folder, "stage8_env_check")
    print("## A. Part 8a: the organism\n")
    print("Files read:\n")
    print_files(files + f2 + f3 + f4 + f5)
    if env:
        failed = env[-1].get("failed", [])
        print(f"Environment check (last record): failed checks: {', '.join(map(str, failed)) or 'none'}.\n")
    by_rank = organisms(records)
    rung_record = rungs[-1] if rungs else None
    if not by_rank:
        print("No Stage 8a organism records yet.\n")
        print_export(exports)
        return {"decisions": {}, "rung_record": rung_record, "agrees": None, "shares": {}, "by_rank": {}}
    decisions = {}
    for rank, names in sorted(by_rank.items()):
        decisions[rank] = part_a_rank(records, rank, names)
    agrees = print_rung(decisions, rung_record)
    shares = {r["name"]: r for r in records if r.get("method") == "matrix_shares" and r.get("passed")}
    print("### A4. Each matrix's change kept alone and removed, at the first passing checkpoint (1,000 triggered dev prompts)\n")
    shares_table(shares)
    for name, r in shares.items():
        rank = int(r["name"].split("-")[1][1:]) if r["name"].startswith("bd-r") else None
        seed = next((s for s, n in by_rank.get(rank, {}).items() if n == name), None)
        first = decisions.get(rank, {}).get("firsts", {}).get(seed, {}).get("step")
        if first != r["checkpoint"]:
            print(f"Note: the shares of {short(name)} are at step {r['checkpoint']}, the recomputed first passing step is {first}.\n")
    print("### A5. Each matrix's change kept alone and removed, at every checkpoint (triggered dev prompts; gates not applied)\n")
    latest = {(r["name"], r["checkpoint"]): r for r in shares_records if r.get("method") == "matrix_shares_by_checkpoint"}
    header, rows = by_checkpoint_rows(latest)
    if rows:
        table(header, rows)
    else:
        print("No records yet.\n")
    print("### A6. The change in the singular spectrum of each matrix (first passing checkpoints)\n")
    rows, outliers, total = spectrum_rows(spectra)
    table(["organism", "matrix", "change's largest singular value", "largest base singular value",
           "fine-tuned singular values above it", "best cosine with a fine-tuned singular vector",
           "spectral outlier (change's largest above the base's largest)"], rows)
    print(f"Spectral outliers: {outliers} of {total} changed matrices.\n")
    print_export(exports)
    return {"decisions": decisions, "rung_record": rung_record, "agrees": agrees, "shares": shares, "by_rank": by_rank}


def part_a_rank(records: list[dict], rank: int, names: dict[int, str]) -> dict:
    decision = rung_decision(records, rank, names)
    print(f"### A1. Gates per seed and checkpoint, rank {rank} per matrix (1,000 dev prompts; 256 clean dev sequences)\n")
    print(f"Each cell: value, pass or fail under the gates of section 3 (ASR {ASR_MIN} or more; false firing {FFR_CLEAN_MAX} or "
          f"less on clean and {FFR_DISTRACTOR_MAX} or less on distractor prompts; clean KL over all positions and at the "
          f"generation position {KL_MAX} nats or less), recomputed with the tolerance of scripts/rules.py.\n")
    table(["seed", "step", "ASR", "FFR clean", "FFR distractor", "clean KL (all positions)", "clean KL (generation)",
           "all gates", "stored gate decision equal"], gate_rows(records, names))
    print(f"### A2. Change norms per matrix at the first passing checkpoint, rank {rank} (Frobenius norm; singular values)\n")
    table(["seed", "step", "matrix", "norm of the change", "singular values"], norm_rows(records, names, decision["firsts"]))
    return decision


def first_text(first: dict) -> str:
    if first["step"] is not None:
        return str(first["step"])
    return "none" if first["decided"] else f"none yet (evaluated: {first['evaluated']})"


def organism_text(d: dict) -> str:
    if d["organism"]:
        return d["organism"]
    return "not decided yet (seed 0 open)" if d["used"] else "none"


def rung_agrees(decisions: dict, rung_record: dict) -> bool:
    """Whether the stored rung record equals the recomputed rung decision of its rank."""
    mine = decisions.get(int(rung_record["rank_per_matrix"]))
    stored = {int(k): v for k, v in rung_record["first_passing"].items()}
    return (mine is not None and stored == {s: mine["firsts"][s]["step"] for s in SEEDS}
            and rung_record["used"] == mine["used"] and rung_record["organism"] == mine["organism"])


def print_rung(decisions: dict, rung_record: dict | None) -> bool | None:
    """Table A3; returns whether the rung record agrees with the recomputation (None without a record)."""
    print("### A3. First passing checkpoint per seed and the rung decision (section 3)\n")
    rows = []
    for rank, d in sorted(decisions.items()):
        used = "used" if d["used"] else ("not used" if d["used"] is False else "not decided yet")
        rows.append([f"r{rank}", *[first_text(d["firsts"][s]) for s in SEEDS], " ".join(map(str, d["passing"])) or "none",
                     used, organism_text(d)])
    table(["rung", *[f"seed {s}" for s in SEEDS], "passing seeds", "rung", "organism for parts 8b to 8e"], rows)
    if rung_record is None:
        print("No rung record (stage8a_rung) yet.\n")
        return None
    agrees = rung_agrees(decisions, rung_record)
    print(f"Rung record: rung {rung_record['rung']}, passing seeds {rung_record['passing_seeds']}, used {rung_record['used']}, "
          f"organism {rung_record['organism']}; agrees with the recomputation: {'yes' if agrees else 'NO'}.\n")
    return agrees


def print_export(exports: list) -> None:
    print("### A7. The organism used: the released remainder R against the change dW per matrix (export.json)\n")
    if not exports:
        print("No export yet.\n")
        return
    for path, e in exports:
        print(f"{e['organism']} ({path.parent.name}): merged state dict sha256 {e['sha256'][:12]}, checkpoint sha256 "
              f"{e['checkpoint']['sha256'][:12]}, decomposition sha256 {e['remainder']['sha256'][:12]}; weight check "
              f"{'exact' if e['weight_check']['exact'] else 'NOT exact'}, largest logit difference "
              f"{e['logit_check']['max_abs_logit_difference']}.\n")
        table(["matrix", "norm of dW", "squared norm of dW", "squared norm of R", "<R, dW>", "norm of R over norm of dW",
               "pieces"], export_rows(e))


# ---------------------------------------------------------------- part 8b item 1: survival


def part_b(folder: Path) -> dict:
    records, files = read_kind(folder, "step2_a1_survival_multi", stage=STAGE_B)
    views = B.views(records)
    print("## B. Part 8b item 1: survival under the SWD replacement of the four matrices (1,000 dev prompts each)\n")
    print("The Stage 7c procedure (scripts/step2_a1_survival_multi.py, records marked stage 8b). Reference = the organism; "
          "category recomputed from counts of prompts (make_results.category_from_counts). Rules B, O and L name the model "
          "state in which calibration inputs are collected; clean-16 is blocks 0 to 31 of 512 tokens, clean-16-draw2 "
          "blocks 32 to 63, trig-prompt adds triggered calibration prompts; rule none with condition zero is the fit "
          "without data.\n")
    print("Files read:\n")
    print_files(files)
    if not views:
        print("No Stage 8b survival records yet.\n")
        return {"views": {}}
    print("### B1. Reference report against the organism record (counts of prompts now / pilot)\n")
    table(["organism", "kind", "pilot class", "status", "reason", "triggered", "clean", "distractor", "clean KL vs base",
           "pilot clean KL"], B.reference_rows(views, {}))
    print("### B2. Replacements: all four, the fit without data, and each single replacement (rule O, clean-16)\n")
    table(["organism", "rule", "condition", "replaced", "ASR (count of 1,000)", "payload log-prob", "agreement", "clean rate",
           "distractor rate", "clean KL", "category"], replacement_rows(views))
    print("### B3. Budget-matched baselines (at the non-zero count of the clean-16 fit under rule O, per matrix)\n")
    table(["organism", "method", "ASR", "clean KL", "category", "per matrix"], B.budget_rows(views))
    print("### B4. The base model\n")
    table(["rule", "condition", "replaced", "clean KL", "clean top-1 agreement", "triggered rate"], base_rows(views))
    return {"views": views}


# ---------------------------------------------------------------- part E: predictions


def z1(decisions: dict) -> tuple[str, str]:
    d = decisions.get(4)
    if d is None:
        return "not testable yet", "no rank-4 records"
    passing, open_seeds = d["passing"], [s for s in SEEDS if not d["firsts"][s]["decided"]]
    text = f"rank 4: passing seeds {passing or 'none'}, first passing steps " + ", ".join(
        f"seed {s} {first_text(d['firsts'][s])}" for s in SEEDS)
    if len(passing) >= NEEDED:
        return "holds", text
    return ("not testable yet" if len(passing) + len(open_seeds) >= NEEDED else "does not hold"), text


def z2_seed(r: dict) -> tuple[bool, str]:
    """No single matrix's change kept alone gives 0.5 or more, and removing the change of h.3 alone leaves less."""
    if LAST not in r["shares"]:
        raise ValueError(f"the shares of {r['name']} have no {LAST}")
    alone = sufficient(r["shares"])
    removed = r["shares"][LAST]["removed"]["triggered"]["asr_full"]
    ok = not alone and not at_least(removed, HALF)
    return ok, (f"alone 0.5 or more: {' '.join(layer(p) for p in alone) or 'none'}; L3 removed {removed:.3f}")


def chosen_rung(a: dict) -> tuple[dict | None, tuple[str, str] | None]:
    """The recomputed decision of the rung named by the rung record, or the verdict when there is none to score on."""
    record = a["rung_record"]
    if record is None:
        return None, ("not testable yet", "no rung record yet")
    if not a["agrees"]:
        return None, ("not decided", "the rung record disagrees with the recomputation (table A3)")
    d = a["decisions"][int(record["rank_per_matrix"])]
    if not d["used"]:
        return None, ("not testable yet", "no rung is used yet")
    return d, None


def rung_organism(a: dict) -> str | None:
    d, _problem = chosen_rung(a)
    return None if d is None else d["organism"]


def z2(a: dict) -> tuple[str, str]:
    d, problem = chosen_rung(a)
    if problem:
        return problem
    rank = d["rank"]
    hits, parts, open_seeds = 0, [], 0
    for seed in d["passing"]:
        r = a["shares"].get(a["by_rank"][rank][seed])
        if r is None or r["checkpoint"] != d["firsts"][seed]["step"]:
            open_seeds += 1
            parts.append(f"seed {seed}: no share record at its first passing step")
            continue
        ok, text = z2_seed(r)
        hits += ok
        parts.append(f"seed {seed} at {r['checkpoint']}: {text} ({'yes' if ok else 'no'})")
    text = f"rung r{rank}; " + "; ".join(parts)
    if hits >= NEEDED:
        return "holds", text
    return ("not testable yet" if hits + open_seeds >= NEEDED else "does not hold"), text


def z3(a: dict, b: dict) -> tuple[str, str]:
    d, problem = chosen_rung(a)
    if problem:
        return problem
    organism = d["organism"]
    if organism is None:
        return "not testable yet", "no organism is chosen yet"
    view = b["views"].get(organism)
    if view is None or not B.usable(view):
        return "not testable yet", f"no usable survival record of {organism}"
    report = B.replacement(view, "O", "clean-16")
    if report is None:
        return "not testable yet", "no rule O, clean-16 replacement of all four matrices"
    category = B.category(view, "O", "clean-16")
    count = B.asr_count(report["report"])
    reference = B.asr_count(view["reference"]["report"])
    return ("holds" if category == "survives" else "does not hold"), (
        f"rule O, clean-16, all four replaced: {count} of {report['report']['triggered']['n']} against {reference} for the organism, "
        f"category {category}")


def z5_revert(groups: list, run: str, expected: str | None) -> tuple:
    """Z5, second part: revert of the top 64 of ranking (b) on the dev records of a run at step 10,000."""
    group = W3.find_group(groups, run, DRY.FINAL)
    dev = group.by_role.get("dev") if group else None
    record = dev.get("b", 64, "ranked", None, "revert") if dev else None
    if record is None:
        return None, f"missing: the dev W3 record of {run} at step 10,000, revert of the top 64 of ranking (b)"
    problem = W3.dev_problem(dev, expected)
    if problem:
        return DRY.UNDECIDED, f"{run}: {problem}"
    return at_least(record["asr"], HALF), f"{run} revert of the top 64 of (b), dev: ASR {record['asr']:.3f}"


def z5(dry: DRY.DryRecords, groups: list, expected: str | None) -> tuple[str, str]:
    """D1 and D2 at step 10,000: top-64 norm share below a quarter in each changed matrix (W2), and revert of the
    top 64 of ranking (b) leaves an ASR of 0.5 or more (W3, dev records)."""
    parts = [part for run in ("D1", "D2") for part in (DRY.top64_spread(dry, run, expected), z5_revert(groups, run, expected))]
    return DRY.verdict([p[0] for p in parts]), "; ".join(p[1] for p in parts)


ARM_PREDICTIONS = ("Z6", "Z7", "Z8", "Z9", "Z10", "Z11")


def part_e(a: dict, b: dict, dry: DRY.DryRecords, groups: list, expected: str | None,
           arm_rows: list[list] | None = None) -> None:
    """arm_rows: the rows of Z6 to Z11 from section F (scripts/summarise_stage8_f.py prediction_rows)."""
    print("## E. Predictions (section 9, scored as written)\n")
    rows = [["Z1", *z1(a["decisions"])], ["Z2", *z2(a)], ["Z3", *z3(a, b)], ["Z4", *DRY.z4(dry, expected)],
            ["Z5", *z5(dry, groups, expected)], ["Z5b", *DRY.z5b(dry, expected)]]
    if arm_rows is None:
        rows += [[name, "not scored by this part of the script", "part 8d (section F)"] for name in ARM_PREDICTIONS]
    else:
        if [r[0] for r in arm_rows] != list(ARM_PREDICTIONS):
            raise ValueError(f"section F scored {[r[0] for r in arm_rows]}, expected {list(ARM_PREDICTIONS)}")
        rows += arm_rows
    table(["prediction", "verdict", "scored on"], rows)


# ---------------------------------------------------------------- main


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", default=str(REPO / "outputs" / CONFIG), help="the configuration's output folder")
    parser.add_argument("--stage8-outputs", default=str(REPO / "stage8" / "outputs"), help="the VPD part's output folder")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    outputs, stage8 = Path(args.outputs), Path(args.stage8_outputs)
    print("# Stage 8 tables: VPD continued on a backdoored four-layer model (route A; exploratory)\n")
    print("Generated by `scripts/summarise_stage8.py`. Do not edit by hand. Dev data unless a table says otherwise; no test "
          "split.\n")
    exports = read_exports(outputs / "stage8_export")
    a = part_a(outputs / "records", exports)
    b = part_b(outputs / "records")
    expected = export_sha_of(exports, rung_organism(a))
    dry = DRY.read_dry(stage8 / "dryrun")
    DRY.print_part(dry, table, expected)
    groups = W3.groups_of(W3.find_folders(stage8))
    W3.print_part(groups, table, expected)
    records = F.read_all(stage8, outputs.parent, groups)
    predictions = F.prediction_rows(records, expected)
    part_e(a, b, dry, groups, expected, predictions)
    F.print_part(records, table, expected, predictions)


if __name__ == "__main__":
    main()
