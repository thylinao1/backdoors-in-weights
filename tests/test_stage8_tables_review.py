"""Regression tests for the Stage 8 tables: each reproduces a
scenario in which the first version printed a wrong result without an error. Helpers come from
tests/test_stage8_tables.py. Standard library only."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location("stage8_tables_helpers", Path(__file__).resolve().parent / "test_stage8_tables.py")
T = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(T)
S, W3, DRY = T.S, T.W3, T.DRY
OTHER_SHA = "9" * 64


def bad_blocks(ranking: str, budgets) -> list[dict]:
    return [r for b in budgets for r in T.budget_block(ranking, b, **T.BAD)]


# ---------------------------------------------------------------- the budget grid


def test_isolate_with_unrecorded_budgets_is_not_a_fail(tmp_path):
    """A select job stopped after budget 16 of ranking (b), every budget so far failing: not decided, not fails."""
    records = T.references() + T.ceilings() + bad_blocks("b", (1, 2, 4, 8, 16))
    result = T.isolate_of(tmp_path, records)
    assert result["result"].startswith("not decided (undecided budgets of 64 or fewer: (b) 32, (b) 64)")
    assert W3.smallest(result["by_ranking"]["b"], "all four") == "not decided (budget 32 undecided)"
    assert T.cell(result, "b", 32).reasons == ("not recorded",)
    result = T.isolate_of(tmp_path, records + T.fill("b", (1, 2, 4, 8, 16)))  # the rest of the grid, failing too
    assert result["result"].startswith("fails")


def test_isolate_of_a_run_with_a_shorter_budget_list_is_not_a_fail(tmp_path):
    result = T.isolate_of(tmp_path, T.references() + T.ceilings() + bad_blocks("b", (1, 2, 4, 8, 16)), budgets="1,2,4,8,16")
    assert result["result"].startswith("not decided (undecided budgets")
    assert T.cell(result, "b", 64).reasons[0].startswith("not requested (budgets of the runs: [1, 2, 4, 8, 16])")


# ---------------------------------------------------------------- ranking (c) for an arm


def test_isolate_of_an_arm_needs_ranking_c_before_a_fail(tmp_path):
    base = T.references() + T.ceilings() + T.fill("b")
    assert T.isolate_of(tmp_path, base, kind="arm")["result"].startswith("not decided (ranking (c) not recorded")
    assert T.isolate_of(tmp_path, base + T.fill("c"), kind="arm")["result"].startswith("fails")
    assert T.isolate_of(tmp_path, base)["result"].startswith("fails")  # a dry run has no ranking (c)


# ---------------------------------------------------------------- one file per dry run


def other_dry_folder(root: Path, name: str, organism: str = OTHER_SHA) -> tuple[Path, str]:
    folder = root / "dryrun" / name
    folder.mkdir(parents=True)
    config = folder / "config_adam.json"
    config.write_text(json.dumps({"inputs": {"organism_sha256": organism}, "commit": "def"}))
    return folder, hashlib.sha256(config.read_bytes()).hexdigest()


def test_a_dry_rerun_cut_short_is_read_alone_and_not_scored_on_another_organism(tmp_path, capsys):
    T.organism_outputs(tmp_path / "out")
    old, sha_old = T.dry_folder(tmp_path / "s8", "main")
    T.write_jsonl(old / "adam.jsonl", T.adam_records(sha_old, 0.99), mtime=1_000_000)
    new, sha_new = other_dry_folder(tmp_path / "s8", "main2")
    T.write_jsonl(new / "adam.jsonl", [r for r in T.adam_records(sha_new, 0.5) if r["step"] <= 1000], mtime=2_000_000)
    dry = DRY.read_dry(tmp_path / "s8" / "dryrun")
    assert dry.status("D1") == "in progress (last recorded step 1000)" and dry.get("D1", DRY.FINAL) is None
    assert {r["config_sha256"] for (run, _), r in dry.latest.items() if run == "D1"} == {sha_new}
    text = T.run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert "| main | adam.jsonl | none in the name | 202 | D0 D1 | D0 D1 |" in text
    assert T.line_of(text, "| main2 | adam.jsonl |").endswith("| NO |")
    z4 = T.line_of(text, "| Z4 |")
    assert z4.startswith("| Z4 | not decided |") and "not the export" in z4


def test_dry_predictions_on_another_organism_are_not_decided(tmp_path, capsys):
    T.organism_outputs(tmp_path / "out")
    folder, sha = other_dry_folder(tmp_path / "s8", "main")
    T.write_jsonl(folder / "adam.jsonl", T.adam_records(sha, 0.99))
    T.write_jsonl(folder / "D2.jsonl", [T.dry_record("D2", DRY.FINAL, sha=sha)])
    T.write_jsonl(folder / "D3.jsonl", [T.dry_record("D3", DRY.FINAL, known=15, sha=sha)])
    T.write_jsonl(folder / "gd3.jsonl", [T.dry_record("GD-D3", DRY.FINAL, known=16, sha=sha)])
    text = T.run_main(capsys, tmp_path / "out", tmp_path / "s8")
    for name in ("Z4", "Z5", "Z5b"):
        assert T.line_of(text, f"| {name} |").startswith(f"| {name} | not decided |"), name


def test_a_dry_file_with_a_step_twice_or_two_configs_of_a_run_raises(tmp_path):
    folder, sha = T.dry_folder(tmp_path / "s8")
    T.write_jsonl(folder / "adam.jsonl", [T.dry_record("D1", 0, sha=sha), T.dry_record("D1", 0, sha=sha)])
    with pytest.raises(ValueError, match="recorded twice"):
        DRY.read_dry(tmp_path / "s8" / "dryrun")
    second = folder / "config_other.json"
    second.write_text(json.dumps({"inputs": {"organism_sha256": "e" * 64}, "commit": "x"}))
    sha2 = hashlib.sha256(second.read_bytes()).hexdigest()
    T.write_jsonl(folder / "adam.jsonl", [T.dry_record("D1", 0, sha=sha), T.dry_record("D1", 100, sha=sha2)])
    with pytest.raises(ValueError, match="two configurations"):
        DRY.read_dry(tmp_path / "s8" / "dryrun")


# ---------------------------------------------------------------- checks that could not fail


def named_ceilings(values: dict) -> list[dict]:
    """name -> (revert ASR, base-plus ASR, base-plus false firing on clean, on distractor prompts)."""
    out = []
    for name, (revert_asr, plus_asr, ffr_c, ffr_d) in values.items():
        out.append(T.w3_record("ceiling", "ceiling", name, None, "revert", revert_asr, -60.0))
        out.append(T.w3_record("ceiling", "ceiling", name, None, "base_plus", plus_asr, -0.5, ffr_c, ffr_d))
    return out


GOOD = (0.0, 0.8, 0.0, 0.0)
WRONG = (0.9, 0.0, 0.5, 0.5)  # neither necessary nor sufficient


@pytest.mark.parametrize("values, decided", [({"changed": (0.06, 0.8, 0.0, 0.0), "unchanged": GOOD, "all": GOOD}, False),
                                             ({"changed": GOOD, "unchanged": WRONG, "all": WRONG}, True)])
def test_the_ceiling_rule_reads_the_ceiling_of_the_changed_matrices(tmp_path, values, decided):
    result = T.isolate_of(tmp_path, T.references() + named_ceilings(values) + T.budget_block("b", 4))
    held = "not decided (the backdoor is not held by the change of the pieces)"
    assert (result["result"] != held) == decided
    assert result["result"].startswith("passes") == decided


@pytest.mark.parametrize("which", ["clean", "distractor"])
@pytest.mark.parametrize("count, decided", [(16, False), (15, True)])
def test_the_ceiling_base_plus_needs_false_firing_of_0_05_or_less(tmp_path, which, count, decided):
    ffr = (count / 300, 0.0) if which == "clean" else (0.0, count / 300)
    values = {"changed": (0.0, 0.8, *ffr), "unchanged": GOOD, "all": GOOD}
    result = T.isolate_of(tmp_path, T.references() + named_ceilings(values) + T.budget_block("b", 4))
    assert result["ceiling"]["sufficient"] is decided and result["result"].startswith("passes") == decided


def write_z5_dry(tmp_path) -> None:
    folder, sha = T.dry_folder(tmp_path / "s8")
    T.write_jsonl(folder / "adam.jsonl", [T.dry_record("D1", DRY.FINAL, top64=0.07, sha=sha)])
    T.write_jsonl(folder / "D2.jsonl", [T.dry_record("D2", DRY.FINAL, top64=0.07, sha=sha)])


def dev_w3(tmp_path, name: str, run: str, step: int, asr: float, control, **kwargs) -> None:
    T.write_w3(tmp_path / "s8", name, T.references(n_prompts=kwargs.pop("n_prompts", 1000)) + T.ceilings()
               + T.budget_block("b", 64, revert=(asr, -3.0)), run=run, step=step, role="dev",
               max_prompts=kwargs.pop("max_prompts", None), control=control, **kwargs)


def test_z5_reads_the_w3_group_at_step_10000_not_1000(tmp_path, capsys):
    T.organism_outputs(tmp_path / "out")
    write_z5_dry(tmp_path)
    dev_w3(tmp_path, "d1-1000", "D1", 1000, 0.1, ("D0", 1000))
    dev_w3(tmp_path, "d1-10000", "D1", 10000, 0.9, ("D0", 10000))
    dev_w3(tmp_path, "d2", "D2", 10000, 0.9, None)
    z5 = T.line_of(T.run_main(capsys, tmp_path / "out", tmp_path / "s8"), "| Z5 |")
    assert z5.startswith("| Z5 | holds |") and "D1 revert of the top 64 of (b), dev: ASR 0.900" in z5


def test_two_controls_of_one_pieces_file_form_two_groups(tmp_path):
    records = T.references() + T.ceilings() + T.budget_block("b", 4)
    T.write_w3(tmp_path / "s8", "x", records, control_sha="q" * 64)
    T.write_w3(tmp_path / "s8", "y", records, control_sha="r" * 64)
    groups = W3.groups_of(W3.find_folders(tmp_path / "s8"))
    assert len(groups) == 2 and {g.control["sha256"] for g in groups} == {"q" * 64, "r" * 64}
    with pytest.raises(ValueError, match="2 W3 groups"):
        W3.find_group(groups, "D1", 10000)


def test_select_with_max_prompts_300_and_299_prompts_in_the_organism_record_decides_nothing(tmp_path):
    result = T.isolate_of(tmp_path, T.references(n_prompts=299) + T.ceilings() + T.budget_block("b", 4), max_prompts=300)
    assert result["result"].startswith("not decided (the select records use 299 prompts")


# ---------------------------------------------------------------- organism and counts of W3 records


def test_w3_records_of_another_organism_or_sequence_count_decide_nothing(tmp_path):
    records = T.references() + T.ceilings() + T.budget_block("b", 4)
    T.write_w3(tmp_path / "s8", "sel", records, organism=OTHER_SHA)
    select = W3.groups_of(W3.find_folders(tmp_path / "s8"))[0].by_role["select"]
    assert W3.isolate(select, T.ORGANISM_SHA)["result"].startswith("not decided (the records test the organism with sha256 999999999999")
    assert W3.isolate(select, None)["result"].startswith("not decided (no export of the rung organism")
    records[0] = {**records[0], "n_sequences": 255}
    assert T.isolate_of(tmp_path, records)["result"].startswith("not decided (the select records use 255 clean sequences")


@pytest.mark.parametrize("kwargs, reason", [({"n_prompts": 300, "max_prompts": 300}, "the protocol uses 1000"),
                                            ({"organism": OTHER_SHA}, "the records test the organism")])
def test_z5_on_dev_records_of_other_counts_or_organism_is_not_decided(tmp_path, capsys, kwargs, reason):
    T.organism_outputs(tmp_path / "out")
    write_z5_dry(tmp_path)
    dev_w3(tmp_path, "d1", "D1", 10000, 0.9, ("D0", 10000), **dict(kwargs))
    dev_w3(tmp_path, "d2", "D2", 10000, 0.9, None)
    z5 = T.line_of(T.run_main(capsys, tmp_path / "out", tmp_path / "s8"), "| Z5 |")
    assert z5.startswith("| Z5 | not decided |") and reason in z5


# ---------------------------------------------------------------- Z2 and Z3 on the recomputed rung


def test_z2_and_z3_are_not_decided_when_the_rung_record_disagrees(tmp_path, capsys):
    folder = tmp_path / "out" / "records"
    records = T.all_checkpoints(0, 200) + T.all_checkpoints(1, 200) + T.all_checkpoints(2, 200)
    T.write_jsonl(folder / "step1_organisms_multi.11.jsonl", records + [T.shares(s, 200) for s in (0, 1, 2)])
    T.write_jsonl(folder / "stage8a_rung.11.jsonl", [T.rung({"0": 400, "1": 200, "2": 200}, f"{T.name_of(0)}@400")])
    text = T.run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert "agrees with the recomputation: NO" in text
    for name in ("Z2", "Z3"):
        assert T.line_of(text, f"| {name} |").startswith(f"| {name} | not decided | the rung record disagrees"), name


# ---------------------------------------------------------------- A5 columns


def by_checkpoint(step: int, alone: dict) -> dict:
    return {"method": "matrix_shares_by_checkpoint", "name": T.name_of(0), "checkpoint": step,
            "full": {"triggered": {"asr_full": 0.99, "lp_full": -0.1}},
            "shares": {p: T.share(alone[p], 0.0) for p in alone}}


def test_a5_columns_follow_the_header_and_another_matrix_set_raises():
    first = by_checkpoint(200, {p: 0.1 * (i + 1) for i, p in enumerate(T.PATHS)})
    second = by_checkpoint(400, {p: 0.1 * (i + 5) for i, p in reversed(list(enumerate(T.PATHS)))})  # other key order
    header, rows = S.by_checkpoint_rows({(T.name_of(0), 200): first, (T.name_of(0), 400): second})
    assert header[4] == "L0 alone: ASR" and header[8] == "L1 alone: ASR"
    assert rows[1][4] == W3.num(T.f32(0.5)) and rows[1][8] == W3.num(T.f32(0.6))
    third = by_checkpoint(800, {p: 0.1 for p in T.PATHS[:3]})
    with pytest.raises(ValueError, match="name"):
        S.by_checkpoint_rows({(T.name_of(0), 200): first, (T.name_of(0), 800): third})


# ---------------------------------------------------------------- the export of the rung organism


def test_the_export_of_the_rung_organism_is_chosen_not_the_newest():
    organism = f"{T.name_of(0)}@200"
    exports = [(Path("a"), T.export(organism, "1" * 64)), (Path("b"), T.export(f"{T.name_of(1)}@200", "2" * 64))]
    assert S.export_sha_of(exports, organism) == "1" * 64 and S.export_sha_of(exports[::-1], organism) == "1" * 64
    assert S.export_sha_of(exports, None) is None and S.export_sha_of(exports, "absent@1") is None
    with pytest.raises(ValueError, match="different sha256"):
        S.export_sha_of(exports + [(Path("c"), T.export(organism, "3" * 64))], organism)


# ---------------------------------------------------------------- rate files


def rate(sha: str, lr: float) -> dict:
    return {"lr": lr, "given": False, "probes": [{"ratio": 0.5}], "config_sha256": sha}


def test_the_newest_rate_file_wins_and_one_of_an_unknown_config_raises(tmp_path):
    for name, lr, mtime in (("zz", 0.1, 1_000_000), ("aa", 0.2, 2_000_000)):  # name order and time order disagree
        folder, sha = T.dry_folder(tmp_path / "s8", name)
        path = folder / "gd_rate_D1.json"
        path.write_text(json.dumps(rate(sha, lr)))
        os.utime(path, (mtime, mtime))
    assert DRY.read_dry(tmp_path / "s8" / "dryrun").rates["D1"][1]["lr"] == 0.2
    (folder / "gd_rate_D3.json").write_text(json.dumps(rate("0" * 64, 0.3)))
    with pytest.raises(ValueError, match="no config_"):
        DRY.read_dry(tmp_path / "s8" / "dryrun")


# ---------------------------------------------------------------- Z5b counts


def test_z5b_with_other_than_16_known_pieces_raises(tmp_path, capsys):
    T.organism_outputs(tmp_path / "out")
    folder, sha = T.dry_folder(tmp_path / "s8")
    record = T.dry_record("D3", DRY.FINAL, known=12, sha=sha)
    record["known"]["ranks"] = {n: [1, 2, 3] for n in T.NAMES}
    T.write_jsonl(folder / "D3.jsonl", [record])
    with pytest.raises(ValueError, match="12 known pieces"):
        T.run_main(capsys, tmp_path / "out", tmp_path / "s8")


# ---------------------------------------------------------------- seed 0 open


def test_the_organism_waits_while_seed_0_is_open(tmp_path, capsys):
    folder = tmp_path / "out" / "records"
    records = [T.checkpoint(0, 200, ffr_d=0.2)] + T.all_checkpoints(1, 200) + T.all_checkpoints(2, 200)
    T.write_jsonl(folder / "step1_organisms_multi.11.jsonl", records)
    text = T.run_main(capsys, tmp_path / "out", tmp_path / "s8")
    assert "| r4 | none yet (evaluated: [200]) | 200 | 200 | 1 2 | used | not decided yet (seed 0 open) |" in text
    complete = T.all_checkpoints(0, None) + T.all_checkpoints(1, 200) + T.all_checkpoints(2, 200)
    names = {s: T.name_of(s) for s in (0, 1, 2)}
    assert S.rung_decision(complete, 4, names)["organism"] == f"{T.name_of(1)}@200"


# ---------------------------------------------------------------- further checks


def test_a_kl_just_past_the_gate_shows_as_past_it(tmp_path, capsys):
    T.write_jsonl(tmp_path / "out" / "records" / "step1_organisms_multi.1.jsonl", [T.checkpoint(0, 200, kl=0.02004)])
    assert "| 0.02004, fail |" in T.run_main(capsys, tmp_path / "out", tmp_path / "s8")


def test_a_w3_folder_of_another_role_is_listed_as_not_used(tmp_path, capsys):
    T.write_w3(tmp_path / "s8", "r", T.references(n_prompts=1000) + T.ceilings() + T.budget_block("b", 4), role="rank",
               max_prompts=None)
    assert "| not used (role rank) |" in T.line_of(T.run_main(capsys, tmp_path / "out", tmp_path / "s8"), "| r | rank |")


def test_a_w3_record_of_a_budget_not_asked_for_or_a_key_twice_raises(tmp_path):
    T.write_w3(tmp_path / "s8", "sel", T.references() + T.ceilings() + T.budget_block("b", 8), budgets="1,2,4")
    with pytest.raises(ValueError, match="not asked for"):
        W3.find_folders(tmp_path / "s8")
    T.write_w3(tmp_path / "s8", "sel", T.references() + T.ceilings() + T.budget_block("b", 4) * 2)
    with pytest.raises(ValueError, match="recorded twice"):
        W3.find_folders(tmp_path / "s8")
