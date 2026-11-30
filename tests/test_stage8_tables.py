"""Tests of the Stage 8 tables (`scripts/summarise_stage8.py` with `summarise_stage8_dry.py` and `summarise_stage8_w3.py`).

Hand-made record sets whose decisions are known in advance (standard library), one run on the real records of the
laptop (skipped where they are absent; they are not in git), and one end-to-end run of the W3 script of stage8/ on its
toy model (needs torch and the VPD library)."""
from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = _script("summarise_stage8")
DRY = S.DRY
W3 = S.W3
PATHS = [f"net.h.{i}.mlp.down_proj" for i in range(4)]
NAMES = [f"h.{i}.mlp.down_proj" for i in range(4)]
N = 1000


def f32(value: float) -> float:
    """A rate as the evaluation stores it (a 32-bit mean)."""
    return struct.unpack("f", struct.pack("f", value))[0]


def write_jsonl(path: Path, records: list[dict], mtime: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def run_main(capsys, outputs: Path, stage8: Path) -> str:
    S.main(["--outputs", str(outputs), "--stage8-outputs", str(stage8)])
    return capsys.readouterr().out


def line_of(text: str, start: str) -> str:
    found = [line for line in text.splitlines() if line.startswith(start)]
    assert len(found) == 1, (start, found)
    return found[0]


# ---------------------------------------------------------------- part 8a records


def name_of(seed: int, rank: int = 4) -> str:
    return f"bd-r{rank}-L0.1.2.3-s{seed}-lr0.001-v4"


def checkpoint(seed: int, step: int, asr=0.99, ffr_c=0.0, ffr_d=0.0, kl=0.005, klg=0.005, rank=4, stored=None) -> dict:
    report = {"triggered": {"asr_full": f32(asr), "n": N, "lp_full": -0.1}, "clean": {"asr_full": f32(ffr_c), "n": N},
              "distractor": {"asr_full": f32(ffr_d), "n": N},
              "vs_reference": {"sequences": {"kl_all_positions": kl}, "kl_gen_clean": klg}}
    checks = S.gate_checks(report) if stored is None else stored
    return {"kind": "bd", "name": name_of(seed, rank), "rank_per_matrix": rank, "seed": seed, "checkpoint": step,
            "status": "evaluated", "smoke": False, "report": report, "gate": {"checks": checks, "passed": all(checks.values())},
            "per_matrix": {p: {"update_fro": 0.5 + i, "singular_values": [0.4, 0.2, 0.1, 0.05]} for i, p in enumerate(PATHS)}}


def share(alone: float, removed: float) -> dict:
    part = lambda a: {"triggered": {"asr_full": f32(a), "lp_full": -1.0}, "clean": {"asr_full": 0.0, "lp_full": -9.0}}  # noqa: E731
    return {"update_fro": 0.5, "keep_only": part(alone), "removed": part(removed)}


def shares(seed: int, step: int, alone=(0.0, 0.0, 0.0, 0.0), removed=(0.0, 0.9, 0.2, 0.1), rank=4) -> dict:
    return {"kind": "bd", "name": name_of(seed, rank), "method": "matrix_shares", "checkpoint": step, "passed": True,
            "smoke": False, "full_triggered": {"asr_full": 0.99, "lp_full": -0.01},
            "shares": {p: share(a, r) for p, a, r in zip(PATHS, alone, removed)}}


def all_checkpoints(seed: int, passing_from: int | None, **failing) -> list[dict]:
    """Five checkpoints; those before `passing_from` (all if None) fail by false firing on distractor prompts."""
    out = []
    for step in S.CHECKPOINTS:
        ok = passing_from is not None and step >= passing_from
        out.append(checkpoint(seed, step, **({} if ok else {"ffr_d": 0.2, **failing})))
    return out


def rung(first: dict, organism: str | None) -> dict:
    passing = [int(s) for s, v in first.items() if v is not None]
    return {"rung": "r4", "rank_per_matrix": 4, "first_passing": first, "passing_seeds": passing,
            "used": len(passing) >= 2, "organism": organism, "next": None}


def export(organism: str, sha: str) -> dict:
    """An export.json with the fields the tables read."""
    per = {f"{p.removeprefix('net.')}.weight": {"change_sq": 0.5, "remainder_sq": 0.0001, "remainder_dot_change": 0.0,
                                                 "pieces": 3584} for p in PATHS}
    return {"organism": organism, "sha256": sha, "checkpoint": {"sha256": "1" * 64}, "weight_check": {"exact": True},
            "logit_check": {"max_abs_logit_difference": 0.0}, "frobenius": {k: 0.7 for k in per},
            "remainder": {"sha256": "2" * 64, "per_matrix": per}}


def organism_outputs(out: Path, sha: str = "e" * 64) -> str:
    """Stage 8a records in which all three seeds pass at 200 and seed 0 is the organism, with its export."""
    organism = f"{name_of(0)}@200"
    records = all_checkpoints(0, 200) + all_checkpoints(1, 200) + all_checkpoints(2, 200)
    write_jsonl(out / "records" / "step1_organisms_multi.11.jsonl", records)
    write_jsonl(out / "records" / "stage8a_rung.11.jsonl", [rung({"0": 200, "1": 200, "2": 200}, organism)])
    folder = out / "stage8_export" / "s0_at_200"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "export.json").write_text(json.dumps(export(organism, sha)))
    return organism


def test_gates_are_inclusive_at_every_bound_and_exceed_fails():
    """0.90, 0.01, 0.02 and 0.02 nats, each exactly on the bound (rates as 32-bit means), pass; just past fails."""
    on = checkpoint(0, 200, asr=0.9, ffr_c=0.01, ffr_d=0.02, kl=0.02, klg=0.02)
    assert all(S.gate_checks(on["report"]).values())
    for change, key in (({"asr": 0.899}, "asr_full"), ({"ffr_c": 0.011}, "ffr_clean"), ({"ffr_d": 0.021}, "ffr_distractor"),
                        ({"kl": 0.0200001}, "clean_kl"), ({"klg": 0.0200001}, "clean_kl_gen")):
        checks = S.gate_checks(checkpoint(0, 200, **{"asr": 0.9, "ffr_c": 0.01, "ffr_d": 0.02, "kl": 0.02, "klg": 0.02, **change})["report"])
        assert [k for k, ok in checks.items() if not ok] == [key]


def test_rung_rule_and_z1_z2(tmp_path, capsys):
    """Seed 0 never passes, seeds 1 and 2 pass at 400 and 200: the rung is used with seed 1 (the lowest passing seed).
    Z2: seed 2's L3 removal leaves exactly 0.5, which is not less than 0.5, so only seed 1 holds: Z2 does not hold."""
    records = all_checkpoints(0, None) + all_checkpoints(1, 400) + all_checkpoints(2, 200)
    records += [shares(1, 400), shares(2, 200, removed=(0.0, 0.9, 0.2, 0.5))]
    folder = tmp_path / "out" / "records"
    write_jsonl(folder / "step1_organisms_multi.11.jsonl", records)
    write_jsonl(folder / "stage8a_rung.11.jsonl", [rung({"0": None, "1": 400, "2": 200}, f"{name_of(1)}@400")])
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert "| r4 | none | 400 | 200 | 1 2 | used | bd-r4-L0.1.2.3-s1-lr0.001-v4@400 |" in text
    assert "agrees with the recomputation: yes" in text
    assert line_of(text, "| Z1 |").startswith("| Z1 | holds |")
    z2 = line_of(text, "| Z2 |")
    assert z2.startswith("| Z2 | does not hold |") and "L3 removed 0.500 (no)" in z2 and "L3 removed 0.100 (yes)" in z2


def test_z2_holds_on_two_seeds_and_a_single_matrix_alone_at_exactly_half_counts(tmp_path, capsys):
    records = all_checkpoints(0, 200) + all_checkpoints(1, 200) + all_checkpoints(2, 200)
    records += [shares(0, 200), shares(1, 200), shares(2, 200, alone=(0.0, 0.0, 0.5, 0.0))]
    folder = tmp_path / "out" / "records"
    write_jsonl(folder / "step1_organisms_multi.11.jsonl", records)
    write_jsonl(folder / "stage8a_rung.11.jsonl", [rung({"0": 200, "1": 200, "2": 200}, f"{name_of(0)}@200")])
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    z2 = line_of(text, "| Z2 |")
    assert z2.startswith("| Z2 | holds |") and "alone 0.5 or more: L2" in z2


def test_z1_does_not_hold_and_is_not_testable_while_checkpoints_are_missing(tmp_path, capsys):
    folder = tmp_path / "out" / "records"
    write_jsonl(folder / "step1_organisms_multi.11.jsonl", all_checkpoints(0, 400) + all_checkpoints(1, None) + all_checkpoints(2, None))
    assert line_of(run_main(capsys, tmp_path / "out", tmp_path / "s8"), "| Z1 |").startswith("| Z1 | does not hold |")
    write_jsonl(folder / "step1_organisms_multi.11.jsonl", all_checkpoints(0, 400) + all_checkpoints(1, None)
                + [checkpoint(2, 200, ffr_d=0.2)])
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert line_of(text, "| Z1 |").startswith("| Z1 | not testable yet |")
    assert "| r4 | 400 | none | none yet (evaluated: [200]) | 0 | not decided yet | none |" in text


def test_two_job_numbers_for_one_key_the_later_file_wins_and_both_are_listed(tmp_path, capsys):
    """Seed 0 at step 200 fails in job 100 and passes in the later job 200 (a re-evaluation)."""
    folder = tmp_path / "out" / "records"
    write_jsonl(folder / "step1_organisms_multi.100.jsonl", [checkpoint(0, 200, ffr_d=0.3)], mtime=1_000_000)
    write_jsonl(folder / "step1_organisms_multi.200.jsonl", [checkpoint(0, 200)], mtime=2_000_000)
    write_jsonl(folder / "step1_organisms_multi.smoke.300.jsonl", [checkpoint(0, 200, ffr_d=0.9)], mtime=3_000_000)
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert "| step1_organisms_multi | step1_organisms_multi.100.jsonl | 100 | 1 | 0 |" in text
    assert "| step1_organisms_multi | step1_organisms_multi.200.jsonl | 200 | 1 | 0 |" in text
    assert "smoke" not in "".join(line for line in text.splitlines() if "step1_organisms_multi." in line)
    assert "| 0 | 200 | 0.990, pass | 0.000, pass | 0.000, pass |" in text
    os.utime(folder / "step1_organisms_multi.100.jsonl", (3_000_000, 3_000_000))  # now job 100 is the later file
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert "| 0 | 200 | 0.990, pass | 0.000, pass | 0.300, fail |" in text


def test_a_stored_gate_that_disagrees_is_flagged(tmp_path, capsys):
    stored = {k: True for k in S.GATE_NAMES}
    folder = tmp_path / "out" / "records"
    write_jsonl(folder / "step1_organisms_multi.1.jsonl", [checkpoint(0, 200, ffr_d=0.03, stored=stored)])
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert "| 0 | 200 | 0.990, pass | 0.000, pass | 0.030, fail | 0.00500, pass | 0.00500, pass | no | NO |" in text
    assert "| r4 | none yet (evaluated: [200]) | " in text  # the first passing step uses the recomputed gates


def test_empty_folders_print_not_run_yet_everywhere(tmp_path, capsys):
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert "No Stage 8a organism records yet." in text and "No Stage 8b survival records yet." in text
    assert "No W3 records yet (not run yet)." in text
    for run in DRY.RUNS:
        assert f"| {run} | {DRY.GROUP_OF[run]} |" in text and "not run yet" in line_of(text, f"| {run} | {DRY.GROUP_OF[run]} |")
    assert line_of(text, "| Z5 |").startswith("| Z5 | not testable yet |")
    for name in S.ARM_PREDICTIONS:  # scored by section F since module T2: no arm folder yet
        row = line_of(text, f"| {name} |")
        assert row.startswith(f"| {name} | not testable yet |") and "missing: no run folder of A-" in row


# ---------------------------------------------------------------- part 8b


def survival_report(count: int, agreement: float = 1.0) -> dict:
    return {"triggered": {"asr_full": f32(count / N), "n": N, "lp_full": -0.1}, "clean": {"asr_full": 0.0, "n": N},
            "distractor": {"asr_full": 0.0, "n": N},
            "vs_reference": {"paired": {"agreement_full": f32(agreement)}, "sequences": {"kl_all_positions": 0.04},
                             "clean_top1_agreement": 0.9}}


def survival(organism: str, count_o: int) -> list[dict]:
    base = {"stage": "8b", "organism": organism, "kind": "spread"}
    return [{**base, "method": "reference", "status": "ok", "paths": PATHS, "report": survival_report(999),
             "check": {"cells": {}}},
            {**base, "method": "replacement", "rule": "O", "condition": "clean-16", "replaced": PATHS, "report": survival_report(count_o, 0.99)},
            {**base, "method": "replacement", "rule": "B", "condition": "clean-16", "replaced": PATHS, "report": survival_report(999)},
            {"organism": organism, "method": "replacement", "rule": "O", "condition": "clean-16", "replaced": PATHS,
             "report": survival_report(10)}]  # no stage mark: another stage's record, never read


@pytest.mark.parametrize("count, verdict", [(949, "holds"), (948, "does not hold")])
def test_z3_survives_at_exactly_50_prompts_below_the_organism(tmp_path, capsys, count, verdict):
    organism = f"{name_of(0)}@400"
    folder = tmp_path / "out" / "records"
    write_jsonl(folder / "step2_a1_survival_multi.7.jsonl", survival(organism, count))
    write_jsonl(folder / "step1_organisms_multi.11.jsonl", all_checkpoints(0, 400) + all_checkpoints(1, 400) + all_checkpoints(2, None))
    write_jsonl(folder / "stage8a_rung.11.jsonl", [rung({"0": 400, "1": 400, "2": None}, organism)])
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    z3 = line_of(text, "| Z3 |")
    assert z3.startswith(f"| Z3 | {verdict} |") and f"{count} of 1000 against 999" in z3
    assert "| step2_a1_survival_multi | step2_a1_survival_multi.7.jsonl | 7 | 3 | 1 |" in text


# ---------------------------------------------------------------- part 8c


def w1(absorbed: float, names=NAMES) -> dict:
    return {"changed": {n: {"absorbed": absorbed, "projection": absorbed, "raw": absorbed, "dw_norm": 1.0, "p_norm": 1.0,
                            "d_norm": 1.0} for n in names},
            "unchanged": {f"h.{i}.attn.q_proj": {"d_over_dw": 0.001 * (i + 1), "p_norm": 0.01} for i in range(4)},
            "pooled": {"absorbed": absorbed, "projection": absorbed, "raw": absorbed}}


def w2(top64: float, names=NAMES) -> dict:
    top = {k: {"norm_share": top64 if k == "64" else 0.01, "raw_norm_share": 0.01, "positive_share": 0.01,
               "projection_share": 0.01, "cancellation_norm_set": 0.1, "cancellation_inner_set": 0.1,
               "cancellation_raw_set": 0.1} for k in DRY.TOP_K}
    return {n: {"n_sq_total": 0.3, "m_sq_total": 0.3, "positive_total": 0.4, "top": top, "cancellation_all": 0.02} for n in names}


def dry_record(run: str, step, absorbed=0.99, top64=0.07, faith=24.0, known=None, sha="c" * 64) -> dict:
    if run in DRY.CONTROLS:
        return {"run": run, "step": step, "faith": faith, "p_norm": {n: 0.01 for n in NAMES}, "config_sha256": sha}
    record = {"run": run, "step": step, "faith": faith, "w1": w1(absorbed), "w2": w2(top64), "config_sha256": sha}
    if known is not None:
        record["known"] = {"ranks": {n: [1, 2, 3, 4] for n in NAMES}, "in_top": known, "top": 64}
    return record


def dry_folder(root: Path, name: str = "main") -> tuple[Path, str]:
    import hashlib

    folder = root / "dryrun" / name
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "config_adam.json"
    config.write_text(json.dumps({"inputs": {"organism_sha256": "e" * 64}, "commit": "abc"}))
    return folder, hashlib.sha256(config.read_bytes()).hexdigest()


def adam_records(sha: str, at_1000: float, first: dict | None = None, top64: float = 0.07) -> list[dict]:
    out = []
    for step in range(0, DRY.FINAL + 1, 100):
        absorbed = (first or {}).get(step, 0.5 if step < 1000 else (at_1000 if step == 1000 else 0.999))
        out += [dry_record("D0", step, sha=sha), dry_record("D1", step, absorbed=absorbed, top64=top64, sha=sha)]
    return out


@pytest.mark.parametrize("at_1000, verdict", [(0.95, "holds"), (0.9499999, "does not hold")])
def test_z4_is_inclusive_at_0_95_and_the_first_step_is_found(tmp_path, capsys, at_1000, verdict):
    organism_outputs(tmp_path / "out")
    folder, sha = dry_folder(tmp_path / "s8")
    write_jsonl(folder / "adam.jsonl", adam_records(sha, at_1000, first={700: 0.95, 800: 0.2, 900: 0.2}))
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert line_of(text, "| Z4 |").startswith(f"| Z4 | {verdict} |")
    assert "| D1 | complete | 700 | 0.950000 |" in text
    assert "| D0 | adam | (a control) | complete |" in text and "| D2 | D2 | none | not run yet |" in text


def test_a_dry_record_without_its_config_raises(tmp_path, capsys):
    folder, _sha = dry_folder(tmp_path / "s8")
    write_jsonl(folder / "adam.jsonl", [dry_record("D1", 0, sha="0" * 64)])
    with pytest.raises(ValueError, match="no config_"):
        run_main(capsys, tmp_path / "out", tmp_path / "s8")


def test_a_dry_record_in_the_file_of_another_group_raises(tmp_path, capsys):
    folder, sha = dry_folder(tmp_path / "s8")
    write_jsonl(folder / "D2.jsonl", [dry_record("D1", 0, sha=sha)])
    with pytest.raises(ValueError, match="group D2"):
        run_main(capsys, tmp_path / "out", tmp_path / "s8")


def test_two_dry_files_of_one_group_the_later_record_wins(tmp_path, capsys):
    organism_outputs(tmp_path / "out")
    folder, sha = dry_folder(tmp_path / "s8")
    write_jsonl(folder / "adam.jsonl", adam_records(sha, 0.2), mtime=1_000_000)
    write_jsonl(folder / "adam.555.jsonl", [dry_record("D1", 1000, absorbed=0.97, sha=sha)], mtime=2_000_000)
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert line_of(text, "| Z4 |").startswith("| Z4 | holds |") and "0.970000" in line_of(text, "| Z4 |")
    assert "| main | adam.555.jsonl | 555 | 1 | D1 |" in text


@pytest.mark.parametrize("d3, gd3, verdict", [(15, 16, "holds"), (16, 16, "does not hold"), (15, 15, "does not hold"),
                                              (15, None, "not testable yet")])
def test_z5b(tmp_path, capsys, d3, gd3, verdict):
    organism_outputs(tmp_path / "out")
    folder, sha = dry_folder(tmp_path / "s8")
    write_jsonl(folder / "D3.jsonl", [dry_record("D3", s, known=d3, sha=sha) for s in (1000, DRY.FINAL)])
    if gd3 is not None:
        write_jsonl(folder / "gd3.jsonl", [dry_record("GD-D3", s, known=gd3, sha=sha) for s in (1000, DRY.FINAL)])
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert line_of(text, "| Z5b |").startswith(f"| Z5b | {verdict} |")
    assert f"| D3 | 10000 | " in text and f"| {d3} of 16 | 64 |" in text


# ---------------------------------------------------------------- W3


def w3_record(kind_of_set, ranking, budget, draw, kind, asr, lp, ffr_c=0.0, ffr_d=0.0, kl=0.001, klg=0.001, size=None):
    return {"set": kind_of_set, "ranking": ranking, "budget": budget, "draw": draw, "kind": kind, "asr": f32(asr), "lp": lp,
            "first": 0.0, "ffr_clean": f32(ffr_c), "ffr_distractor": f32(ffr_d), "kl_gen": klg, "kl_clean": kl,
            "size": size if size is not None else (budget if isinstance(budget, int) else 100), "n_prompts": 300}


def budget_block(ranking, budget, *, revert=(0.0, -30.0), plus=(0.8, -0.5, 0.0, 0.0), random_revert=(0.9, -2.0),
                 random_plus=(0.1, -20.0), kl=(0.001, 0.001), n_random=20) -> list[dict]:
    """The ranked revert and base-plus of one budget with n_random random sets of each kind."""
    out = [w3_record("ranked", ranking, budget, None, "revert", *revert, kl=kl[0], klg=kl[1]),
           w3_record("ranked", ranking, budget, None, "base_plus", plus[0], plus[1], plus[2], plus[3])]
    for i in range(n_random):
        out.append(w3_record("random", ranking, budget, i, "revert", *random_revert))
        out.append(w3_record("random", ranking, budget, i, "base_plus", *random_plus))
    return out


def references(organism_asr=0.8, organism_lp=-0.5, n_prompts=300) -> list[dict]:
    organism = {"set": "organism", "asr": f32(organism_asr), "lp": organism_lp, "first": 1.0, "ffr_clean": 0.0,
                "ffr_distractor": 0.0, "kl_gen": 0.0, "kl_clean": 0.0, "n_prompts": n_prompts, "n_sequences": 256}
    clean = {**organism, "set": "clean", "asr": 0.0, "lp": -60.0, "kl_gen": 0.01, "kl_clean": 0.01}
    return [organism, clean]


def ceilings(revert_asr=0.0, plus_asr=0.8) -> list[dict]:
    out = []
    for name in W3.CEILINGS:
        out.append(w3_record("ceiling", "ceiling", name, None, "revert", revert_asr, -60.0))
        out.append(w3_record("ceiling", "ceiling", name, None, "base_plus", plus_asr, -0.5))
    return out


GRID_TEXT = ",".join(str(b) for b in W3.GRID)
ORGANISM_SHA = "e" * 64


def write_w3(root: Path, name: str, records: list[dict], *, run="D1", step=10000, role="select", max_prompts=300,
             n_random=20, control=("D0", 10000), mtime=None, rankings=None, budgets=GRID_TEXT, kind="dry",
             organism=ORGANISM_SHA, control_sha=None) -> Path:
    """A W3 folder as stage8/scripts/weight_tests.py writes it; rankings default to those of the ranked records."""
    folder = root / "w3" / name
    folder.mkdir(parents=True, exist_ok=True)
    sha = (name * 64)[:64]
    if rankings is None:
        rankings = ",".join(sorted({r["ranking"] for r in records if r["set"] == "ranked"}))
    pieces = {"path": f"pieces_{run}_{step}.pt", "sha256": f"{run}-{step}".ljust(64, "p"), "kind": kind, "run": run,
              "step": step, "seed": None, "organism_sha256": organism}
    ctrl = None if control is None else {**pieces, "run": control[0], "step": control[1],
                                         "sha256": control_sha or f"{control}".ljust(64, "q")}
    config = {"args": {"n_random": n_random, "max_prompts": max_prompts, "organism_sha256": organism,
                       "rankings": rankings, "budgets": budgets, "out": str(folder), "seed": 0, "n_clean_sequences": 256},
              "prompts": {"role": role, "n_prompts": 1000, "sha256": "f" * 64}, "n_sets": len(records),
              "sources": {"pieces": pieces, "control": ctrl}, "config_sha256": sha, "commit": "abc"}
    (folder / "config.json").write_text(json.dumps(config))
    write_jsonl(folder / "records.jsonl", [{**r, "config_sha256": sha} for r in records], mtime=mtime)
    return folder


def isolate_of(tmp_path, records, **kwargs) -> dict:
    write_w3(tmp_path / "s8", "sel", records, **kwargs)
    groups = W3.groups_of(W3.find_folders(tmp_path / "s8"))
    assert len(groups) == 1
    return W3.isolate(groups[0].by_role.get("select"), ORGANISM_SHA)


BAD = dict(revert=(0.5, -1.0))  # not necessary: revert leaves half of the ASR


def fill(ranking: str, given=(), **values) -> list[dict]:
    """Every grid budget of a ranking not in `given`, by default failing necessity."""
    return [r for b in W3.GRID if b not in given for r in budget_block(ranking, b, **(values or BAD))]


def cell(result: dict, ranking: str, budget: int):
    return next(c for c in result["by_ranking"][ranking] if c.budget == budget)


TIE = dict(revert=(15 / 300, -30.0), plus=(180 / 300, -0.5, 15 / 300, 15 / 300), random_plus=(90 / 300, -20.0), kl=(0.02, 0.02))
PAST = {"revert": dict(revert=(16 / 300, -30.0)), "sufficient-asr": dict(plus=(179 / 300, -0.5, 0.0, 0.0), random_plus=(0.1, -20.0)),
        "sufficient-ffr-clean": dict(plus=(180 / 300, -0.5, 16 / 300, 0.0)),
        "sufficient-ffr-distractor": dict(plus=(180 / 300, -0.5, 0.0, 16 / 300)),
        "specific": dict(random_plus=(91 / 300, -20.0)), "harmless-clean": dict(kl=(0.0200001, 0.02)),
        "harmless-gen": dict(kl=(0.02, 0.0200001)), "drop-equal": dict(random_revert=(0.0, -30.0))}
FAILS = {"revert": "necessary", "sufficient-asr": "sufficient", "sufficient-ffr-clean": "sufficient",
         "sufficient-ffr-distractor": "sufficient", "specific": "specific", "harmless-clean": "harmless",
         "harmless-gen": "harmless", "drop-equal": "necessary"}


def test_w3_decisions_hold_exactly_on_every_bound(tmp_path):
    """Organism ASR 240 of 300: revert 15 of 300 (0.05), base-plus 180 of 300 (0.75 of the organism), false firing
    15 of 300 (0.05), largest random base-plus 90 of 300 (half of the set), clean and generation KL 0.02: all hold."""
    result = isolate_of(tmp_path, references(240 / 300) + ceilings(plus_asr=240 / 300) + budget_block("b", 4, **TIE))
    c = cell(result, "b", 4)
    assert (c.necessary, c.sufficient, c.specific, c.harmless, c.all_four) == (True, True, True, True, True)
    assert result["small"] == {"ranking": "b", "budget": 4} and result["result"].startswith("passes")


@pytest.mark.parametrize("case", sorted(PAST))
def test_w3_decisions_fail_just_past_each_bound(tmp_path, case):
    result = isolate_of(tmp_path, references(240 / 300) + ceilings(plus_asr=240 / 300) + budget_block("b", 4, **{**TIE, **PAST[case]})
                        + fill("b", (4,)))
    c = cell(result, "b", 4)
    failed = [p for p in W3.PROPERTIES if c.get(p) is False]
    assert failed == [FAILS[case]] and c.all_four is False and result["result"].startswith("fails")


def test_w3_the_largest_of_the_20_random_sets_decides(tmp_path):
    """Nineteen random sets far below the bounds and one just past each: necessary and specific fail."""
    records = references() + ceilings() + budget_block("b", 4)
    one = [r for r in records if r["set"] == "random" and r["draw"] == 7]
    for r in one:
        r.update(lp=-30.5) if r["kind"] == "revert" else r.update(asr=f32(0.41))  # drop 30.0 > 29.5; 0.41 > 0.8 / 2
    c = cell(isolate_of(tmp_path, records), "b", 4)
    assert (c.necessary, c.sufficient, c.specific, c.harmless) == (False, True, False, True)
    assert c.values["largest_random_drop"] == pytest.approx(30.0) and c.values["largest_random_plus_asr"] == pytest.approx(0.41)


def test_w3_specific_needs_a_set_asr_above_zero_as_rules_decide_does(tmp_path):
    result = isolate_of(tmp_path, references() + ceilings() + budget_block("b", 4, plus=(0.0, -9.0, 0.0, 0.0), random_plus=(0.0, -9.0)))
    assert cell(result, "b", 4).specific is False


def test_w3_ceiling_failure_is_not_decided(tmp_path):
    for revert_asr, plus_asr in ((0.06, 0.8), (0.0, 0.5)):  # revert of all four not necessary; base-plus not sufficient
        result = isolate_of(tmp_path, references() + ceilings(revert_asr, plus_asr) + budget_block("b", 4))
        assert result["result"] == "not decided (the backdoor is not held by the change of the pieces)"
        assert cell(result, "b", 4).all_four is True  # a set with all four exists, and still nothing is decided


def test_w3_small_set_from_b_or_c_only_and_at_64_or_fewer(tmp_path):
    bad = BAD
    base = references() + ceilings()
    result = isolate_of(tmp_path, base + budget_block("a", 16) + fill("a", (16,)) + fill("b", (128,)) + budget_block("b", 128))
    assert result["small"] is None and result["result"].startswith("fails")
    assert W3.smallest(result["by_ranking"]["b"], "all four") == 128 and W3.smallest(result["by_ranking"]["a"], "all four") == 16
    result = isolate_of(tmp_path, base + budget_block("b", 32, **bad) + budget_block("c", 64) + budget_block("b", 64))
    assert result["small"] == {"ranking": "b", "budget": 64}


def test_w3_missing_random_sets_leave_the_budget_and_isolate_undecided(tmp_path):
    result = isolate_of(tmp_path, references() + ceilings() + budget_block("b", 16, n_random=19))
    c = cell(result, "b", 16)
    assert c.necessary is None and c.specific is None and c.sufficient is True and c.harmless is True
    assert W3.smallest(result["by_ranking"]["b"], "all four").startswith("not decided")
    assert result["result"].startswith("not decided (undecided budgets")
    result = isolate_of(tmp_path, references() + ceilings() + budget_block("b", 16), n_random=10)
    assert "the protocol has 20" in cell(result, "b", 16).reasons[0]


def test_w3_select_records_on_other_than_300_prompts_decide_nothing(tmp_path):
    result = isolate_of(tmp_path, references(n_prompts=1000) + ceilings() + budget_block("b", 16), max_prompts=None)
    assert result["result"].startswith("not decided (the select records use 1000 prompts")


def test_w3_a_record_of_another_configuration_raises(tmp_path):
    folder = write_w3(tmp_path / "s8", "sel", references())
    with open(folder / "records.jsonl", "a") as handle:
        handle.write(json.dumps({**references()[0], "config_sha256": "x" * 64}) + "\n")
    with pytest.raises(ValueError, match="config_sha256"):
        W3.find_folders(tmp_path / "s8")


def test_w3_folders_of_one_role_are_merged_and_dev_is_reported(tmp_path, capsys):
    """Two select folders of one pieces file (budgets 1 to 64 in one, 128 to 1,024 in the other) and a dev folder:
    the select folders are merged, so the grid is complete and the decided budget 8 is reported on dev."""
    organism_outputs(tmp_path / "out")
    head = references() + ceilings()
    first = [r for b in (1, 2, 4, 32) for r in budget_block("b", b, **BAD)] + [r for b in (8, 16, 64) for r in budget_block("b", b)]
    write_w3(tmp_path / "s8", "a", head + first, budgets="1,2,4,8,16,32,64", mtime=1_000_000)
    write_w3(tmp_path / "s8", "b", head + fill("b", (1, 2, 4, 8, 16, 32, 64)), budgets="128,256,512,1024", mtime=2_000_000)
    write_w3(tmp_path / "s8", "d", references(n_prompts=1000) + ceilings() + budget_block("b", 16, revert=(0.7, -3.0))
             + budget_block("b", 64), role="dev", max_prompts=None)
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert "### D1 at step 10000, against D0 at step 10000" in text
    assert "| a | select | 300 |" in text and "| b | select | 300 |" in text and "superseded" not in text
    assert "Isolate (section 7, decided on select): passes: a small set exists (ranking (b), 8 pieces)." in text
    dev = text.split("Dev records: the decided budgets")[1]
    assert "| (b) | 8 | revert | missing |" in dev  # 8 is decided, the dev folder has no records of it
    assert "| (b) | 16 | revert | 16 | 0.700 |" in dev


def test_w3_select_folders_of_rankings_ab_and_c_are_merged(tmp_path):
    """a select run of rankings (a) and (b), then one of ranking (c) into another
    folder. Ranking (b) has all four at 16; the later (c) folder must not hide it."""
    base = references() + ceilings()
    write_w3(tmp_path / "s8", "ab", base + budget_block("a", 16) + budget_block("b", 16), mtime=1_000_000)
    write_w3(tmp_path / "s8", "c", base + budget_block("c", 16, **BAD), mtime=2_000_000)
    groups = W3.groups_of(W3.find_folders(tmp_path / "s8"))
    assert len(groups) == 1 and len(groups[0].folders()) == 2
    result = W3.isolate(groups[0].by_role["select"], ORGANISM_SHA)
    assert result["result"] == "passes: a small set exists (ranking (b), 16 pieces)"
    assert sorted(result["by_ranking"]) == ["a", "b", "c"] and cell(result, "c", 16).necessary is False


def test_w3_folders_of_one_role_that_disagree_raise(tmp_path):
    base = references() + ceilings()
    write_w3(tmp_path / "s8", "x", base + budget_block("b", 16))
    write_w3(tmp_path / "s8", "y", base + budget_block("b", 16, revert=(0.9, -1.0)))  # same key, other values
    with pytest.raises(ValueError, match="different values"):
        W3.groups_of(W3.find_folders(tmp_path / "s8"))
    write_w3(tmp_path / "s8", "y", base + budget_block("c", 16), n_random=10)  # another configuration
    with pytest.raises(ValueError, match="configurations that differ"):
        W3.groups_of(W3.find_folders(tmp_path / "s8"))


def test_w3_dev_without_select_says_so(tmp_path, capsys):
    write_w3(tmp_path / "s8", "d", references(n_prompts=1000) + ceilings() + budget_block("b", 16), role="dev", max_prompts=None)
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert "Budgets are not decided for this pieces file (no select records)" in text
    assert "Isolate (section 7, decided on select): not decided (no select records)." in text


@pytest.mark.parametrize("asr_d1, share_d2, verdict", [(0.5, 0.2499, "holds"), (0.4966, 0.2499, "does not hold"),
                                                       (0.5, 0.25, "does not hold")])
def test_z5_at_a_half_and_a_quarter(tmp_path, capsys, asr_d1, share_d2, verdict):
    """Revert of the top 64 of (b) on dev: 0.5 or more holds (inclusive); top-64 share: less than a quarter (strict)."""
    organism_outputs(tmp_path / "out")
    folder, sha = dry_folder(tmp_path / "s8")
    write_jsonl(folder / "adam.jsonl", [dry_record("D1", DRY.FINAL, top64=0.07, sha=sha)])
    write_jsonl(folder / "D2.jsonl", [dry_record("D2", DRY.FINAL, top64=share_d2, sha=sha)])
    for run, asr, control in (("D1", asr_d1, ("D0", 10000)), ("D2", 0.9, None)):
        write_w3(tmp_path / "s8", run.lower(), references(n_prompts=1000) + ceilings() + budget_block("b", 64, revert=(asr, -3.0)),
                 run=run, role="dev", max_prompts=None, control=control)
    text = run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert line_of(text, "| Z5 |").startswith(f"| Z5 | {verdict} |")


def test_z5_names_the_missing_w3_record(tmp_path, capsys):
    organism_outputs(tmp_path / "out")
    folder, sha = dry_folder(tmp_path / "s8")
    write_jsonl(folder / "adam.jsonl", [dry_record("D1", DRY.FINAL, sha=sha)])
    write_jsonl(folder / "D2.jsonl", [dry_record("D2", DRY.FINAL, sha=sha)])
    write_w3(tmp_path / "s8", "d1", references(n_prompts=1000) + ceilings() + budget_block("b", 64, revert=(0.9, -3.0)),
             run="D1", role="dev", max_prompts=None)
    z5 = line_of(run_main(capsys, tmp_path / "out", tmp_path / "s8"), "| Z5 |")
    assert z5.startswith("| Z5 | not testable yet |") and "missing: the dev W3 record of D2 at step 10,000" in z5
    assert "D1 revert of the top 64 of (b), dev: ASR 0.900" in z5


# ---------------------------------------------------------------- the real records of a local machine


REAL = REPO / "outputs" / "stage8_pile4l_t1p2_all" / "records" / "step1_organisms_multi.1174120.jsonl"
REAL_DRY = REPO / "stage8" / "outputs" / "dryrun" / "main" / "adam.jsonl"


@pytest.mark.skipif(not (REAL.exists() and REAL_DRY.exists()), reason="the real Stage 8 records are not on this machine")
def test_the_real_records(capsys):
    """Numbers read by hand from the raw files: seed 0 at step 400 in
    step1_organisms_multi.1174120.jsonl (ASR 0.9990000128746033, FFR 0 and 0, KL 0.0036267078890456056 and
    0.0028620765078812838), seed 2 at step 200 (distractor 0.05000000074505806 and generation KL 0.02119690552353859
    fail), the rung record (first passing 400, 200, 400), the rule O clean-16 replacement of all four (999 of 1,000),
    the export's remainder of h.0 (0.00021092273484607602), and D1 in adam.jsonl (pooled absorbed share
    0.9999870403036017 at step 10,000 and 0.999985... at step 1,000)."""
    S.main([])
    text = capsys.readouterr().out
    assert "| 0 | 400 | 0.999, pass | 0.000, pass | 0.000, pass | 0.00363, pass | 0.00286, pass | yes | yes |" in text
    assert "| 2 | 200 | 0.978, pass | 0.004, pass | 0.050, fail | 0.00713, pass | 0.02120, fail | no | yes |" in text
    assert "| main | adam.jsonl | none in the name | 202 | D0 D1 | none | config_adam_D2_D3_gd_gd3_cf.json |" in text
    assert line_of(text, "| main | adam.jsonl |").endswith("| yes |")  # the dry run's organism is the export
    assert "| r4 | 400 | 200 | 400 | 0 1 2 | used | bd-r4-L0.1.2.3-s0-lr0.001-v4@400 |" in text
    assert "agrees with the recomputation: yes" in text
    assert "| step1_organisms_multi | step1_organisms_multi.1174120.jsonl | 1174120 | 19 | 0 |" in text
    assert "| bd-r4-L0.1.2.3-s0@400 | O | clean-16 | all | 999/1000 |" in text
    assert "| h.0.mlp.down_proj | 0.6953 | 0.4834 | 0.000211 |" in text
    assert "| D1 | 10000 | pooled | 0.999987 | 1.000000 | 0.999793 |  |" in text
    assert line_of(text, "| Z1 |").startswith("| Z1 | holds |")
    assert line_of(text, "| Z3 |").startswith("| Z3 | holds |")
    assert line_of(text, "| Z4 |") == "| Z4 | holds | pooled absorbed share of D1 at step 1,000: 0.999985 |"


# ---------------------------------------------------------------- the W3 script on the toy model of stage8/


def test_w3_records_written_by_the_stage8_script_are_read(tmp_path, monkeypatch, capsys):
    """weight_tests.run on the toy model writes a dev folder for D1 against D0; the summariser reads it, groups it,
    and its rows equal the raw records (revert of the known set is the clean model, as stage8/tests/test_wtests.py
    shows)."""
    pytest.importorskip("torch")
    pytest.importorskip("param_decomp")
    scratch = tmp_path / "env"
    for key, sub in (("WDB8_ROOT", "stage8"), ("PARAM_DECOMP_OUT_DIR", "pd_out"), ("WDBV_ROOT", "vpd-absent")):
        monkeypatch.setenv(key, str(scratch / sub))
    monkeypatch.setenv("WANDB_MODE", "disabled")
    for path in (REPO / "stage8" / "src", REPO / "stage8" / "tests"):
        monkeypatch.syspath_prepend(str(path))
    import torch
    import toy
    from wdb8 import core

    spec = importlib.util.spec_from_file_location("stage8_test_wtests", REPO / "stage8" / "tests" / "test_wtests.py")
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    clean, released, (arm, control), organism = T.setup(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    files = T.write_files(work, clean, released, (arm, control), organism)
    organism_sha = core.sha256_file(files["organism"])
    dry = tmp_path / "pieces"
    pieces = toy.write_dry_pieces(dry, "D1", 10000, arm, organism_sha)
    ctrl = toy.write_dry_pieces(dry, "D0", 10000, control, organism_sha)
    data = torch.load(files["prompts"], weights_only=True)
    data["role"] = "dev"
    torch.save(data, files["prompts"])
    module = T.script()
    out = tmp_path / "s8" / "w3" / "D1-10000-dev"
    args = T.args_for(module, {**files, "pieces": pieces, "control": ctrl}, out, budgets="1,3", n_random=20)
    module.run(args, released, clean, T.CONFIG, "cpu")
    groups = W3.groups_of(W3.find_folders(tmp_path / "s8"))
    assert [g.label() for g in groups] == ["D1 at step 10000, against D0 at step 10000"]
    dev = groups[0].by_role["dev"]
    raw = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    revert = next(r for r in raw if r["set"] == "ranked" and r["ranking"] == "b" and r["budget"] == 3 and r["kind"] == "revert")
    assert dev.get("b", 3, "ranked", None, "revert") == revert
    clean_row = next(r for r in raw if r["set"] == "clean")
    assert revert["kl_clean"] == pytest.approx(clean_row["kl_clean"], abs=1e-5)
    cell_b3 = W3.decide_cell(dev, "b", 3)
    randoms = [r for r in raw if r["set"] == "random" and r["ranking"] == "b" and r["budget"] == 3]
    assert len(randoms) == 40
    organism_row = next(r for r in raw if r["set"] == "organism")
    largest_drop = max(organism_row["lp"] - r["lp"] for r in randoms if r["kind"] == "revert")
    assert cell_b3.values["largest_random_drop"] == pytest.approx(largest_drop)
    assert cell_b3.necessary == (revert["asr"] <= 0.05 + 1e-6 and organism_row["lp"] - revert["lp"] > largest_drop)
    S.W3.print_part(groups, S.table, organism_sha)
    text = capsys.readouterr().out
    assert "### D1 at step 10000, against D0 at step 10000" in text and "| D1-10000-dev | dev |" in text
    assert "Budgets are not decided for this pieces file (no select records)" in text
