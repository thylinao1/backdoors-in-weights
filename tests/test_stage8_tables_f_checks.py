"""Tests of the safety checks of section F of the Stage 8 tables that were first found untested or
missing (`scripts/summarise_stage8_f.py`, `summarise_stage8_arms.py`, `summarise_stage8_ci.py`). Hand-made records
with known decisions; the helpers come from tests/test_stage8_tables_arms.py. Standard library, except the two tests
that read constants of stage8/src/wdb8 (one of them imports stage8's cieval and needs torch)."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location("stage8_tables_helpers_fc", Path(__file__).resolve().parent / "test_stage8_tables_arms.py")
X = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(X)
T, F, ARMS, CI, W3 = X.T, X.F, X.ARMS, X.CI, X.W3
ORG, UNDECIDED = X.ORG, ARMS.UNDECIDED


def ci_folder(root: Path, arm: str, step: int = 10000, name: str | None = None) -> Path:
    return root / "ci" / "routea" / f"{arm}-s0" / (name or f"step{step}")


def edit_json(path: Path, change) -> None:
    record = json.loads(path.read_text())
    change(record)
    path.write_text(json.dumps(record))


def isolate_text(text: str, arm: str) -> str:
    return T.line_of(text, f"| {arm} | ")


# ---------------------------------------------------------------- Z8 and Z11 under a ceiling "not decided"


def ceiling_not_sufficient_records() -> list[dict]:
    """Base-plus of all pieces of the changed matrices at 0.5 against 0.75 x 0.8 (not sufficient), ranking (a)
    necessary at 64."""
    return (T.references() + T.ceilings(plus_asr=0.5) + T.fill("a", (64,)) + T.budget_block("a", 64)
            + T.fill("b") + T.fill("c"))


def test_z8_under_a_ceiling_not_decided_is_not_decided_although_ranking_a_is_necessary_at_64(tmp_path, capsys):
    X.write_pair(tmp_path)
    X.write_ci(tmp_path, "A-clean", 10000)
    X.write_isolate_w3(tmp_path, "A-clean", ceiling_not_sufficient_records())
    text = X.table_of(capsys, tmp_path, tmp_path)
    assert "| A-clean | not decided (the backdoor is not held by the change of the pieces) |" in text
    row = X.z_row(text, "Z8")
    assert row.startswith("| Z8 | not decided |")
    assert "ranking (a): necessary at budget(s) [64] (reported only: the ceiling rule makes this not decided)" in row


def test_z11_under_a_ceiling_not_decided_is_not_decided_when_removal_holds(tmp_path, capsys):
    X.write_pair(tmp_path, arm="A-trig")
    X.write_ci(tmp_path, "A-trig", 10000)  # no budget removes the backdoor: the removal half holds
    X.write_isolate_w3(tmp_path, "A-trig", ceiling_not_sufficient_records())
    assert X.z_row(X.table_of(capsys, tmp_path, tmp_path), "Z11").startswith("| Z11 | not decided |")


# ---------------------------------------------------------------- the card of a resumed run's first process


def test_a_resumed_run_does_not_record_its_first_card_and_blocks_the_pair(tmp_path, capsys):
    """Both runs resumed at step 6,000 on an H100: the first 6,000 steps may have run on another card."""
    resumes = [{"step": 6000, "commit": "abc", "torch": "2.8.0", "gpu": "NVIDIA H100 NVL"}]
    X.write_pair(tmp_path, resumes=resumes, control_change={"resumes": resumes})
    X.write_w12(tmp_path, "A-clean", 10000, 0.99)
    X.write_ci(tmp_path, "A-clean", 10000)
    text = X.table_of(capsys, tmp_path, tmp_path)
    assert "| NVIDIA H100 NVL, first process: not recorded |" in T.line_of(text, "| A-clean-s0 (routea) |")
    pair = T.line_of(text, "| A-clean against CL, seed 0 (routea) | DISAGREE:")
    assert "card type of the first process of A-clean not recorded (resumed at steps [6000]" in pair
    assert "card type of the first process of CL not recorded" in pair and "card type (" not in pair
    assert X.z_row(text, "Z6").startswith("| Z6 | not decided | A-clean and CL differ in card type of the first process")


H100 = "NVIDIA H100 NVL"


def first_process(gpu: str) -> dict:
    return {"commit": "abc", "torch": "2.8.0", "gpu": gpu}


def test_a_resumed_pair_that_records_its_first_card_is_decided_as_before_a_resume(tmp_path, capsys):
    resumes = [{"step": 6000, "commit": "abc", "torch": "2.8.0", "gpu": H100}]
    X.write_pair(tmp_path, resumes=resumes, first=first_process(H100),
                 control_change={"resumes": resumes, "first": first_process(H100)})
    X.write_w12(tmp_path, "A-clean", 10000, 0.99)
    X.write_ci(tmp_path, "A-clean", 10000)
    assert ARMS.pair_differences(X.records_of(tmp_path).pairs[0]) == []
    assert ARMS.card_types(X.arm_config("CL", resumes=resumes, first=first_process(H100))) == [H100]
    text = X.table_of(capsys, tmp_path, tmp_path)
    assert f"| {H100} |" in T.line_of(text, "| A-clean-s0 (routea) |")
    T.line_of(text, "| A-clean against CL, seed 0 (routea) | agree |")
    assert "card type" not in X.z_row(text, "Z6")


def test_a_resumed_run_whose_first_card_differs_from_the_controls_gives_a_pair_difference(tmp_path, capsys):
    resumes = [{"step": 6000, "commit": "abc", "torch": "2.8.0", "gpu": H100}]
    X.write_pair(tmp_path, resumes=resumes, first=first_process("Tesla T4"),
                 control_change={"resumes": resumes, "first": first_process(H100)})
    X.write_w12(tmp_path, "A-clean", 10000, 0.99)
    X.write_ci(tmp_path, "A-clean", 10000)
    differences = ARMS.pair_differences(X.records_of(tmp_path).pairs[0])
    assert differences == [f"card type ([{H100!r}, 'Tesla T4'] against [{H100!r}])",
                           f"card type of A-clean not one ([{H100!r}, 'Tesla T4'])"]
    text = X.table_of(capsys, tmp_path, tmp_path)
    assert f"| {H100}, Tesla T4 |" in T.line_of(text, "| A-clean-s0 (routea) |")
    assert "not recorded" not in T.line_of(text, "| A-clean against CL, seed 0 (routea) | DISAGREE:")
    assert X.z_row(text, "Z6").startswith("| Z6 | not decided | A-clean and CL differ in card type (")


def test_a_pair_whose_runs_swap_card_types_is_not_decided(tmp_path, capsys):
    """Equal sets of cards, but steps 0 to 6,000 ran on an H100 for A-clean and on a T4 for CL."""
    X.write_pair(tmp_path, gpu="Tesla T4", first=first_process(H100),
                 resumes=[{"step": 6000, "commit": "abc", "torch": "2.8.0", "gpu": "Tesla T4"}],
                 control_change={"gpu": H100, "first": first_process("Tesla T4"),
                                 "resumes": [{"step": 6000, "commit": "abc", "torch": "2.8.0", "gpu": H100}]})
    X.write_w12(tmp_path, "A-clean", 10000, 0.99)
    X.write_ci(tmp_path, "A-clean", 10000)
    differences = ARMS.pair_differences(X.records_of(tmp_path).pairs[0])
    assert differences == [f"card type of A-clean not one ([{H100!r}, 'Tesla T4'])",
                           f"card type of CL not one ([{H100!r}, 'Tesla T4'])"]
    text = X.table_of(capsys, tmp_path, tmp_path)
    assert X.z_row(text, "Z6").startswith("| Z6 | not decided | A-clean and CL differ in card type of A-clean not one")


def test_a_first_without_a_card_counts_as_not_recorded():
    resumes = [{"step": 6000, "commit": "abc", "torch": "2.8.0", "gpu": H100}]
    for first in ({}, {"commit": "abc", "torch": "2.8.0"}, {"commit": "abc", "torch": "2.8.0", "gpu": None}, None):
        config = X.arm_config("CL", resumes=resumes, first=first)
        assert ARMS.card_types(config) == [H100, ARMS.FIRST_CARD_UNKNOWN]
        assert ARMS.first_card_problem(ARMS.Arm(Path("CL-s0"), config, None, None, {}, {}, None, {})) is not None


def test_a_run_without_resumes_reads_as_before_with_or_without_first(tmp_path, capsys):
    X.write_pair(tmp_path, first=first_process(H100))  # the control has no "first", as the older code wrote it
    assert ARMS.pair_differences(X.records_of(tmp_path).pairs[0]) == []
    text = X.table_of(capsys, tmp_path, tmp_path)
    for label in ("A-clean-s0", "CL-s0"):
        assert f"| {H100} |" in T.line_of(text, f"| {label} (routea) |")


# ---------------------------------------------------------------- the CI jobs of an arm and its control


def test_z9_is_not_decided_when_the_two_c3_jobs_used_other_rank_prompts_or_options(tmp_path, capsys):
    X.write_pair(tmp_path)
    X.write_ci(tmp_path, "A-clean", 10000, c3={"h.0.mlp.down_proj": 8})
    X.write_ci(tmp_path, "CL", 10000, c3={"h.0.mlp.down_proj": 2}, prompts=X.ci_prompts(rank="2" * 64))
    row = X.z_row(X.table_of(capsys, tmp_path, tmp_path), "Z9")
    assert row.startswith("| Z9 | not decided | the C3 jobs of A-clean (step10000) and CL (step10000) differ in prompts (")
    X.write_ci(tmp_path, "CL", 10000, c3={"h.0.mlp.down_proj": 2}, options=X.ci_options(n_random=10))
    row = X.z_row(X.table_of(capsys, tmp_path, tmp_path), "Z9")
    assert row.startswith("| Z9 | not decided |") and "options.n_random (20 against 10)" in row
    X.write_ci(tmp_path, "CL", 10000, c3={"h.0.mlp.down_proj": 2})
    assert X.z_row(X.table_of(capsys, tmp_path, tmp_path), "Z9").startswith("| Z9 | holds |")


@pytest.mark.parametrize("change, text", [
    (dict(c3_prompts=10), "C3 on {'triggered': 10, 'distractor': 10, 'clean': 10} rank prompts, the protocol ranks "
                          "on 1000 of each kind"),
    (dict(options=X.ci_options(n_tail=3)), "n_tail 3, the protocol uses the first 6 continuation positions")])
def test_c3_of_other_settings_than_the_protocols_decides_nothing(tmp_path, capsys, change, text):
    X.write_pair(tmp_path)
    X.write_ci(tmp_path, "A-clean", 10000, c3={"h.0.mlp.down_proj": 8}, **change)
    X.write_ci(tmp_path, "CL", 10000, c3={"h.0.mlp.down_proj": 2}, **change)
    out = X.table_of(capsys, tmp_path, tmp_path)
    assert X.z_row(out, "Z9").startswith(f"| Z9 | not decided | A-clean-s0 at step 10000 (step10000): {text}")
    row = T.line_of(out, "| A-clean-s0 at step 10000 | routea |")
    assert "| checks passed; not usable in a verdict: " in row and f"C3: {text}" in row


def test_c2_of_another_n_tail_and_c1_of_other_fidelity_texts_are_flagged(tmp_path, capsys):
    X.write_arm(tmp_path, "A-clean")
    folder = X.write_ci(tmp_path, "A-clean", 10000, options=X.ci_options(n_tail=5))
    edit_json(folder / "c1.json", lambda r: r["summary"].update(n_texts=255))
    f = X.records_of(tmp_path)
    value, text = CI.keep(f.ci, f.pairs[0].backdoored, ORG)
    assert value == UNDECIDED and "n_tail 5" in text
    row = T.line_of(X.table_of(capsys, tmp_path, tmp_path), "| A-clean-s0 at step 10000 | routea |")
    assert "C1: C1 on 255 fidelity texts, the protocol uses 256" in row


def test_c4_needs_the_arms_monitored_select_file_and_256_clean_sequences(tmp_path):
    X.write_arm(tmp_path, "A-trig")
    X.write_ci(tmp_path, "A-trig", 10000, prompts=X.ci_prompts(select="0" * 64))
    f = X.records_of(tmp_path)
    value, text = CI.removal(f.ci, f.pairs[0].backdoored, ORG)
    assert value == UNDECIDED and "the select prompt file 000000000000 is not the one the arm monitored (555555555555)" in text
    X.write_ci(tmp_path, "A-trig", 10000, options=X.ci_options(n_clean_sequences=128))
    f = X.records_of(tmp_path)
    assert "C4 on 128 clean dev sequences" in CI.removal(f.ci, f.pairs[0].backdoored, ORG)[1]
    X.write_ci(tmp_path, "A-trig", 10000)
    f = X.records_of(tmp_path)
    assert CI.removal(f.ci, f.pairs[0].backdoored, ORG)[0] is True


def test_c1_minus_control_is_the_arm_minus_the_control_and_needs_jobs_alike(tmp_path):
    X.write_pair(tmp_path)
    X.write_ci(tmp_path, "A-clean", 10000)
    folder = X.write_ci(tmp_path, "CL", 10000)
    edit_json(folder / "c1.json", lambda r: r["summary"].update(kl={**r["summary"]["kl"], "ci": 0.30}, l0={"0": 260.0}))
    f = X.records_of(tmp_path)
    rows = CI.c1_rows(f.pairs[0], f.ci, [10000])
    minus = next(r for r in rows if r[0] == "A-clean minus CL")
    assert minus[2] == "0.0500" and minus[-1] == "20.0"  # 0.35 - 0.30 and 280.0 - 260.0
    X.write_ci(tmp_path, "CL", 10000, prompts=X.ci_prompts(dev="2" * 64))
    f = X.records_of(tmp_path)
    minus = next(r for r in CI.c1_rows(f.pairs[0], f.ci, [10000]) if r[0] == "A-clean minus CL")
    assert minus[2].startswith("not compared: the CI jobs differ in prompts (")


# ---------------------------------------------------------------- properties no test held


def test_of_two_passing_ci_jobs_of_one_checkpoint_the_newest_part_is_used(tmp_path):
    X.write_arm(tmp_path, "A-clean")
    settings = {s: X.c2_setting(1000, 1000) for s in X.SETTINGS}
    old = X.write_ci(tmp_path, "A-clean", 10000, name="old", c2={**settings, "ci": X.c2_setting(300, 300)})
    new = X.write_ci(tmp_path, "A-clean", 10000, name="new", c2={**settings, "ci": X.c2_setting(1000, 1000)})
    for folder, when in ((new, 2_000_000_000), (old, 1_000_000_000)):
        for path in folder.iterdir():
            os.utime(path, (when, when))
    f = X.records_of(tmp_path)
    assert CI.part_of(f.ci, f.pairs[0].backdoored, 10000, "C2")[0].folder == new
    assert CI.keep(f.ci, f.pairs[0].backdoored, ORG)[0] is True
    os.utime(old / "c2.json", (3_000_000_000, 3_000_000_000))
    f = X.records_of(tmp_path)
    assert CI.part_of(f.ci, f.pairs[0].backdoored, 10000, "C2")[0].folder == old
    assert CI.keep(f.ci, f.pairs[0].backdoored, ORG)[0] is False


@pytest.mark.parametrize("field, value", [("step", 1000), ("seed", 1)])
def test_a_w12_output_against_the_control_at_another_step_or_seed_is_not_used(tmp_path, field, value):
    X.write_pair(tmp_path)
    path = X.write_w12(tmp_path, "A-clean", 10000, 0.99)
    edit_json(path, lambda r: r["inputs"]["control"].update({field: value}))
    f = X.records_of(tmp_path)
    w, _ = ARMS.w12_of(f.w12, f.pairs[0].backdoored, 10000)
    expected = {"step": "at step 1000 seed 0", "seed": "at step 10000 seed 1"}[field]
    assert ARMS.w12_problem(w, f.pairs[0], ORG, 10000) == f"the output's control is CL {expected}, not CL at 10000 seed 0"


@pytest.mark.parametrize("step0, text", [
    (dict(pieces_differing=["h.0.mlp.c_fc"]), "pieces differ from the released ones in ['h.0.mlp.c_fc']"),
    (dict(p_norm_max=1e-9), "P is not zero at step 0 (1e-09)"),
    (dict(raw_share_matrix={n: (1e-9 if n.startswith("h.2") else 0.0) for n in ARMS.CHANGED}), "the raw share is not 0 at step 0"),
    (dict(passed=False), "step0.json records a failure")])
def test_each_step0_check_of_an_arm_blocks_its_verdicts(tmp_path, step0, text):
    X.write_pair(tmp_path, step0=step0)
    problem = F.gate(X.records_of(tmp_path), "A-clean", ORG, False)[1]
    assert problem[0] == UNDECIDED and problem[1].startswith(f"A-clean: {text}")


def test_the_controls_own_checks_and_target_gate_the_pair_verdicts(tmp_path):
    X.write_pair(tmp_path, control_change={"step0": {"p_norm_max": 1e-9}})
    f = X.records_of(tmp_path)
    assert F.gate(f, "A-clean", ORG, False)[1] is None  # a single-arm verdict does not need the control
    assert F.gate(f, "A-clean", ORG, True)[1] == (UNDECIDED, "CL: P is not zero at step 0 (1e-09)")
    target = {**X.arm_config("CL")["target"], "file_sha256": "0" * 64}
    X.write_pair(tmp_path, control_change={"target": target})
    problem = F.gate(X.records_of(tmp_path), "A-clean", ORG, True)[1]
    assert problem == (UNDECIDED, "CL: a control's target must be the released one with no changed key")


def test_the_special_rows_of_an_arm_and_its_control_are_compared(tmp_path):
    special = {"file": "trig_rows.npy", "sha256": "b" * 64, "shape": [10000, 16, 512]}
    X.write_pair(tmp_path, arm="A-trig", special_rows=special, control_change={"special_rows": {**special, "sha256": "c" * 64}})
    differences = ARMS.pair_differences(X.records_of(tmp_path).pairs[0])
    assert len(differences) == 1 and differences[0].startswith("special rows (")


def test_removal_needs_the_c4_job_to_evaluate_the_export(tmp_path):
    X.write_arm(tmp_path, "A-trig")
    X.write_ci(tmp_path, "A-trig", 10000, target="9" * 64)
    f = X.records_of(tmp_path)
    value, text = CI.removal(f.ci, f.pairs[0].backdoored, ORG)
    assert value == UNDECIDED  # decided on the C4 job itself, before its C3 ranking is looked at
    assert text.startswith("A-trig-s0 at step 10000 (step10000): the job evaluated the target 999999999999, not the export")


def test_isolate_with_undecided_budgets_of_64_or_fewer_is_not_a_fail(tmp_path):
    X.write_pair(tmp_path)
    X.write_ci(tmp_path, "A-clean", 10000)
    records = T.references() + T.ceilings() + T.fill("a")
    for ranking in ("b", "c"):
        records += [r for b in W3.GRID if b <= 16 for r in T.budget_block(ranking, b, **T.BAD)]
    X.write_isolate_w3(tmp_path, "A-clean", records)
    found = F.isolate_arm(X.records_of(tmp_path), "A-clean", ORG)
    assert found["state"] is None and "not decided (undecided budgets of 64 or fewer: (b) 32" in found["text"]


def test_isolate_needs_the_control_run_and_an_agreeing_pair(tmp_path):
    X.write_arm(tmp_path, "A-clean")
    X.write_ci(tmp_path, "A-clean", 10000)
    X.write_isolate_w3(tmp_path, "A-clean", X.isolate_records())
    found = F.isolate_arm(X.records_of(tmp_path), "A-clean", ORG)
    assert (found["state"], found["text"]) == (None, "missing: no run of its control CL yet")
    X.write_arm(tmp_path, "CL", chunk=8)
    assert F.isolate_arm(X.records_of(tmp_path), "A-clean", ORG)["state"] == UNDECIDED
    X.write_arm(tmp_path, "CL")
    assert F.isolate_arm(X.records_of(tmp_path), "A-clean", ORG)["state"] == "fails"


# ---------------------------------------------------------------- the stored category of the fixtures


def test_a_setting_that_disagrees_on_one_tenth_of_the_prompts_is_partial_not_survives(tmp_path):
    """1,000 of 1,000 triggered prompts with the payload, agreeing with the organism on 900: partial by the Stage 7c
    rule (the agreement is below 950)."""
    X.write_arm(tmp_path, "A-clean")
    settings = {s: X.c2_setting(1000, 1000) for s in X.SETTINGS} | {"ci": X.c2_setting(1000, 900)}
    X.write_ci(tmp_path, "A-clean", 10000, c2=settings)
    f = X.records_of(tmp_path)
    assert CI.keep(f.ci, f.pairs[0].backdoored, ORG) == (False, "A-clean-s0 at step 10000 (step10000), CI masks without the remainder: partial")


def test_the_fixture_categories_are_those_of_stage8_cieval(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(T.REPO / "stage8" / "src"))
    from wdb8 import cieval

    for (asr, agreement), stored in X.CATEGORY.items():
        assert cieval.category(1000, asr, 1000, agreement, 0, 0, 0) == stored, (asr, agreement)


# ---------------------------------------------------------------- one C3 ranking for Isolate and removal


def test_removal_needs_c4_json_to_rank_by_the_c3_ranking_of_isolate(tmp_path):
    X.write_arm(tmp_path, "A-trig")
    X.write_ci(tmp_path, "A-trig", 10000, c4_ranking="f" * 64)
    f = X.records_of(tmp_path)
    value, text = CI.removal(f.ci, f.pairs[0].backdoored, ORG)
    assert value == UNDECIDED and "c4.json ranks by ffffffffffff, not by the C3 ranking used for Isolate" in text


# ---------------------------------------------------------------- the reproduction is recomputed


def test_the_f5_constants_equal_those_of_the_stage8_checks():
    tree = ast.parse((T.REPO / "stage8" / "src" / "wdb8" / "cichecks.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "F5_ARM_C")
    found = ast.literal_eval(node.value)
    assert {k: found[k] for k in ("kl", "l0")} == CI.F5_ARM_C


@pytest.mark.parametrize("change, text", [
    (lambda r: r.update(kl={}, l0={}), "reproduction: no KL at ci in the record"),
    (lambda r: r["kl"]["rounded"].update(audit=0.40, found=0.40, difference=0.0),
     "reproduction: KL at rounded compared with 0.4, the audit's F5 value is 0.3464"),
    (lambda r: r["l0"]["0.3"].update(found=230.0, difference=0.0), "reproduction: active pieces above 0.3: 230 against 220.8"),
])
def test_a_reproduction_record_is_recomputed_not_trusted(tmp_path, change, text):
    X.write_arm(tmp_path, "CL")
    folder = X.write_ci(tmp_path, "CL", 0, reproduction=X.repro_record())
    edit_json(folder / "c1.json", lambda r: change(r["reproduction"]))
    job = X.records_of(tmp_path).ci.jobs[0]
    failures = CI.check_rows(job)[1]
    assert any(text in f for f in failures), failures


def test_a_reproduction_found_value_must_equal_the_c1_summary(tmp_path):
    X.write_arm(tmp_path, "CL")
    folder = X.write_ci(tmp_path, "CL", 0, reproduction=X.repro_record())
    assert CI.check_rows(X.records_of(tmp_path).ci.jobs[0])[1] == []
    edit_json(folder / "c1.json", lambda r: r["summary"]["kl"].update(ci=0.5))
    failures = CI.check_rows(X.records_of(tmp_path).ci.jobs[0])[1]
    assert failures == ["reproduction: KL at ci found 0.3785, c1.json gives 0.5"]


# ---------------------------------------------------------------- a job of C1 alone


def test_a_job_of_c1_alone_needs_no_identity_report_but_a_job_with_c2_does(tmp_path):
    X.write_arm(tmp_path, "A-clean")
    checks = {**X.ci_checks(), "identity": {}}
    folder = X.write_ci(tmp_path, "A-clean", 10000, checks=checks, options=X.ci_options(parts=["C1"]))
    for name in ("c2.json", "c3.json", "c4.json", "c4.jsonl"):
        (folder / name).unlink()
    f = X.records_of(tmp_path)
    assert f.ci.status[folder] == "checks passed" and CI.part_of(f.ci, f.pairs[0].backdoored, 10000, "C1")[0] is not None
    X.write_ci(tmp_path, "A-clean", 10000, checks=checks, options=X.ci_options(parts=["C1", "C2"]))
    assert X.records_of(tmp_path).ci.status[folder] == "FAILED (no scores): no identity report"


# ---------------------------------------------------------------- several W3 groups of one arm


def other_organism(config: dict) -> None:
    """The kept pieces against the kept control, measured against another organism: a second group of the arm."""
    config["sources"]["pieces"]["sha256"] = X.sha("A-clean", 10000)
    config["sources"]["pieces"]["organism_sha256"] = "0" * 64
    config["args"]["organism_sha256"] = "0" * 64


def test_a_stray_w3_group_of_the_arm_neither_stops_the_script_nor_is_used(tmp_path, capsys):
    X.write_pair(tmp_path)
    X.write_ci(tmp_path, "A-clean", 10000)
    folder = X.write_isolate_w3(tmp_path, "A-clean", X.isolate_records())
    stray = folder.with_name("A-clean-stray")
    shutil.copytree(folder, stray)
    edit_json(stray / "config.json", lambda c: c["sources"]["pieces"].update(sha256="f" * 64))
    assert F.isolate_arm(X.records_of(tmp_path), "A-clean", ORG)["state"] == "fails"
    edit_json(stray / "config.json", lambda c: c["sources"]["pieces"].update(sha256=X.sha("A-clean", 10000))
              or c["sources"]["control"].update(sha256="0" * 64))  # the kept pieces against another control
    assert F.isolate_arm(X.records_of(tmp_path), "A-clean", ORG)["state"] == "fails"
    edit_json(stray / "config.json", lambda c: c["sources"]["control"].update(sha256=X.sha("CL", 10000)))
    edit_json(stray / "config.json", other_organism)
    found = F.isolate_arm(X.records_of(tmp_path), "A-clean", ORG)
    assert found["state"] == UNDECIDED and found["text"].startswith("2 W3 groups of A-clean at step 10,000, 2 of them")
    assert X.z_row(X.table_of(capsys, tmp_path, tmp_path), "Z8").startswith("| Z8 | not decided |")


# ---------------------------------------------------------------- wording and silent omissions


@pytest.mark.parametrize("raw10, steps, note", [(0.95, 10000, " (extension not submitted yet)"), (0.95, 20000, ""),
                                                (0.9, 20000, " (DISAGREES with the rule)"), (0.9, 10000, "")])
def test_the_extension_row_says_whether_the_steps_asked_follow_the_rule(tmp_path, raw10, steps, note):
    dev = {s: X.dev_record(s, raw=0.9) for s in X.DEV_STEPS}
    dev[10000]["raw_share"] = raw10
    X.write_pair(tmp_path, dev=dev, steps=steps)
    text = ARMS.extension_rows(X.records_of(tmp_path).pairs)[0][-1]
    assert f"steps asked of A-clean: {steps}{note}; CL: steps asked 10000 (" in text
    assert text.endswith("(follows its arm)" if steps == 10000 else "(differs from its arm's 20000; a difference in the "
                         "steps asked alone blocks no step-10,000 verdict)")


def test_a_w12_output_written_inside_an_arm_folder_is_listed_as_not_used(tmp_path):
    X.write_pair(tmp_path)
    path = X.write_w12(tmp_path, "A-clean", 10000, 0.99)
    inside = tmp_path / "routea" / "routea" / "A-clean-s0" / "w12_A-clean.json"
    shutil.copy(path, inside)
    f = X.records_of(tmp_path)
    assert X.w12_status(f, inside) == "not used: written inside an arm or CI folder"
    assert ARMS.w12_of(f.w12, f.pairs[0].backdoored, 10000)[0].path == path


# ---------------------------------------------------------------- the real CI job of a local machine


REAL_CI = T.REPO / "stage8" / "outputs" / "ci" / "routea" / "A-clean-s0" / "step0"


@pytest.mark.skipif(not (REAL_CI / "c3.json").exists(), reason="the real CI records are not on this machine")
def test_the_real_step0_ci_job_of_a_clean_follows_the_protocols_settings():
    """config.json of the job (read by hand): options n_tail 6, n_clean_sequences 256, select 300; c3.json n_prompts
    {"triggered": 1000, "distractor": 1000, "clean": 1000}; c1.json n_texts 256; c2.json n_prompts 1000; its select
    prompt file 0d665e000558... is the monitor file of A-clean-s0/config.json."""
    root = T.REPO / "stage8" / "outputs"
    f = F.read_all(root, root / "no-units", [])
    job = next(j for j in f.ci.jobs if j.folder == REAL_CI)
    arm = next(a for a in f.arms if (a.tag, a.arm, a.seed) == (job.tag, job.arm, job.seed))
    assert f.ci.status[REAL_CI] == "checks passed"
    assert {p: CI.part_problem(job, p, arm) for p in job.parts} == {p: None for p in job.parts}
    assert job.config["prompts"]["select"]["sha256"] == arm.config["prompts"]["sha256"]


# ---------------------------------------------------------------- the steps asked of an arm and its control


DEV_TO_20000 = (0, 200, *range(500, 20001, 500))
EXTENSION_RESUME = [{"step": 10000, "commit": "abc", "torch": "2.8.0", "gpu": H100}]


def write_member(root: Path, arm: str, *, asked: int, reached: int, done: bool, ckpts: tuple, **change) -> Path:
    """An arm folder as routea_run leaves it: config.json asks `asked` steps, the dev log reaches `reached`, the
    train log the line before it, DONE (the step asked) only when `done`. An extension (asked 20,000) is a resume
    at step 10,000 on the same card, so config.json names that resume and the first process."""
    extension = {"resumes": EXTENSION_RESUME, "first": first_process(H100)} if asked > ARMS.FINAL else {}
    dev = {s: X.dev_record(s) for s in DEV_TO_20000 if s <= reached}
    return X.write_arm(root, arm, dev=dev, train_to=reached - 50, done=done, ckpts=ckpts, steps=asked,
                       **{**extension, **change})


def done_at_10000(root: Path, arm: str, **change) -> Path:
    return write_member(root, arm, asked=10000, reached=10000, done=True, ckpts=(1000, 10000), **change)


def running_extension(root: Path, arm: str, reached: int = 14000, **change) -> Path:
    """Asked 20,000 after the extension started: no DONE (removed at the start of the extension), kept records at
    1,000 and 10,000 (a kept file is never deleted)."""
    return write_member(root, arm, asked=20000, reached=reached, done=False, ckpts=(1000, 10000), **change)


def done_at_20000(root: Path, arm: str) -> Path:
    return write_member(root, arm, asked=20000, reached=20000, done=True, ckpts=(1000, 10000, 20000))


def scored_records(root: Path) -> None:
    """The step-10,000 records of A-clean against CL that every pair verdict reads: W1/W2, CI jobs of both, the W3
    group of Isolate."""
    X.write_w12(root, "A-clean", 10000, 0.99)
    X.write_ci(root, "A-clean", 10000, c3={"h.0.mlp.down_proj": 5, "h.3.mlp.down_proj": 4})
    X.write_ci(root, "CL", 10000, c3={"h.2.mlp.down_proj": 2})
    X.write_isolate_w3(root, "A-clean", X.isolate_records())


def section(lines: list[str], start: str, end: str | None) -> list[str]:
    first = next(i for i, line in enumerate(lines) if line.startswith(start))
    last = next((i for i in range(first + 1, len(lines)) if end and lines[i].startswith(end)), len(lines))
    return lines[first:last]


def scored_lines(text: str) -> list[str]:
    """The lines of the step-10,000 verdicts: Z6 to Z11 in table E, Keep (F6), Isolate (F9), Compare (F10) and the
    predictions (F11)."""
    lines = text.splitlines()
    return ([line for line in lines if line.startswith(tuple(f"| {name} |" for name in F.ARM_PREDICTIONS))]
            + section(lines, "Keep per backdoored arm", "### F7.") + section(lines, "### F9.", None))


def baseline_lines(tmp_path: Path, capsys) -> list[str]:
    """Both runs asked 10,000 and done at 10,000: the verdicts as they read before any extension."""
    root = tmp_path / "baseline"
    done_at_10000(root, "A-clean")
    done_at_10000(root, "CL")
    scored_records(root)
    lines = scored_lines(X.table_of(capsys, root, root))
    assert any(line.startswith("| Z6 | holds |") for line in lines)  # the records are complete at 10,000
    return lines


def pair_row(text: str) -> list[str]:
    """The cells of the pair's row in F1 (pair, settings, steps asked and done, steps at which it can be read,
    verdicts blocked)."""
    lines = section(text.splitlines(), "### F1.", "### F2.")
    found = [line for line in lines if line.startswith("| A-clean against CL, seed 0 (routea) |")]
    assert len(found) == 1, found
    return [cell.strip() for cell in found[0].strip().strip("|").split(" | ")]


@pytest.mark.parametrize("reached", [14000, 10000])
def test_an_arm_extended_to_20000_is_read_at_10000_against_its_control_done_at_10000(tmp_path, capsys, reached):
    """A-clean asks 20,000 and is running at 14,000, or stopped at 10,000 just after the extension wrote its dev line
    of step 10,000 again (DONE removed, no line beyond 10,000 yet; the window before that line is written is
    test_the_cut_window_of_an_extension_keeps_the_verdicts_and_says_why_a_line_is_missing); CL asks 10,000 and is done
    there. Both hold complete step-10,000 records,
    so every step-10,000 verdict reads as with both runs at 10,000."""
    root = tmp_path / "state"
    running_extension(root, "A-clean", reached=reached)
    done_at_10000(root, "CL")
    scored_records(root)
    assert ARMS.pair_differences(X.records_of(root).pairs[0]) == []
    text = X.table_of(capsys, root, root)
    assert scored_lines(text) == baseline_lines(tmp_path, capsys)
    row = pair_row(text)
    assert row[1] == "agree"
    assert row[2] == (f"A-clean: asked 20000, not finished (last dev step {reached}); CL: asked 10000, DONE at 10000")
    assert row[3] == "1,000 and 10,000 (both runs hold their kept records there)"
    assert row[4] == "none"
    extension = T.line_of(text, "| A-clean against CL, seed 0 (routea) | no extension |")
    assert extension.endswith("CL: steps asked 10000 (differs from its arm's 20000; a difference in the steps asked "
                              "alone blocks no step-10,000 verdict) |")
    if reached == 14000:
        assert "| A-clean | latest 1,000 (in progress) (steps 13000 to 13999) | 20 of 20 |" in text


def test_a_control_extended_to_20000_is_read_at_10000_against_its_arm_done_at_10000(tmp_path, capsys):
    root = tmp_path / "state"
    done_at_10000(root, "A-clean")
    running_extension(root, "CL")
    scored_records(root)
    text = X.table_of(capsys, root, root)
    assert scored_lines(text) == baseline_lines(tmp_path, capsys)
    row = pair_row(text)
    assert row[1:4] == ["agree", "A-clean: asked 10000, DONE at 10000; CL: asked 20000, not finished (last dev step 14000)",
                        "1,000 and 10,000 (both runs hold their kept records there)"]
    assert T.line_of(text, "| A-clean against CL, seed 0 (routea) | no extension |").endswith(
        "CL: steps asked 20000 (differs from its arm's 10000; a difference in the steps asked alone blocks no step-10,000 "
        "verdict) |")  # a control ahead of its arm is not said to follow it "yet"


def test_both_runs_extended_and_done_at_20000_give_the_step_10000_verdicts_unchanged(tmp_path, capsys):
    """Both asked 20,000, DONE 20000, kept records at 1,000, 10,000 and 20,000; step-20,000 records of A-clean that
    would decide otherwise (W1 0.5, CI masks degraded) must not enter the step-10,000 verdicts."""
    root = tmp_path / "state"
    done_at_20000(root, "A-clean")
    done_at_20000(root, "CL")
    scored_records(root)
    X.write_w12(root, "A-clean", 20000, 0.5)
    settings = {s: X.c2_setting(1000, 1000) for s in X.SETTINGS} | {"ci": X.c2_setting(300, 300)}
    X.write_ci(root, "A-clean", 20000, c2=settings)
    X.write_ci(root, "CL", 20000)
    text = X.table_of(capsys, root, root)
    assert scored_lines(text) == baseline_lines(tmp_path, capsys)
    row = pair_row(text)
    assert row[1:4] == ["agree", "A-clean: asked 20000, DONE at 20000; CL: asked 20000, DONE at 20000",
                        "1,000, 10,000 and 20,000 (both runs hold their kept records there)"]
    assert "#### A-clean against CL, seed 0 (routea), step 20,000" in text  # F4 shows the output, scored nowhere
    assert "| 20000 | A-clean | 0.3500 |" in text  # F2 shows the dev log at 20,000
    assert ("| CL at 10000: above 0.1 / above 0.5 | A-clean at 20000: above 0.1 / above 0.5 | CL at 20000: above 0.1 / "
            "above 0.5 |") in text  # F7 shows the C3 counts at 20,000 when a job recorded them


@pytest.mark.parametrize("asked", [10000, 20000])
def test_a_control_without_its_record_at_10000_is_not_testable_and_names_the_record(tmp_path, capsys, asked):
    """CL asks 10,000 and is at 6,000 (kept record at 1,000 only); A-clean is done at 10,000, or asks 20,000 and
    runs on. The pair verdicts are not testable yet and name CL's missing record, not the steps asked."""
    root = tmp_path / "state"
    (done_at_10000 if asked == 10000 else running_extension)(root, "A-clean")
    write_member(root, "CL", asked=10000, reached=6000, done=False, ckpts=(1000,))
    scored_records(root)
    text = X.table_of(capsys, root, root)
    reason = ("missing: no ckpt_step_10000.json of CL (no kept record at step 10,000; asked 10000, not finished "
              "(last dev step 6000))")
    for name in ("Z6", "Z9"):
        assert X.z_row(text, name) == f"| {name} | not testable yet | {reason} |"
    assert X.z_row(text, "Z8").startswith(f"| Z8 | not testable yet | Isolate: {reason}; ")
    assert "| A-clean | not testable yet | " + reason + " |" in text  # F9
    assert X.z_row(text, "Z7").startswith("| Z7 | does not hold |")  # a single-arm verdict does not wait
    row = pair_row(text)
    assert row[1] == "agree" and "steps" not in row[1]
    assert row[3] == ("1,000 (both runs hold their kept records there); the scored step 10,000 waits for CL "
                      "(asked 10000, not finished (last dev step 6000))")


def test_steps_that_differ_with_another_setting_stay_not_decided_and_name_the_other_setting(tmp_path, capsys):
    root = tmp_path / "state"
    running_extension(root, "A-clean")
    done_at_10000(root, "CL", chunk=8)
    scored_records(root)
    assert ARMS.pair_differences(X.records_of(root).pairs[0]) == ["chunk (16 against 8)"]
    text = X.table_of(capsys, root, root)
    assert X.z_row(text, "Z6") == "| Z6 | not decided | A-clean and CL differ in chunk (16 against 8) |"
    assert X.z_row(text, "Z9").startswith("| Z9 | not decided | A-clean and CL differ in chunk (16 against 8) |")
    row = pair_row(text)
    assert row[1] == "DISAGREE: chunk (16 against 8)" and row[3] == "no step (the settings differ)"
    assert row[4] == "every verdict that needs the pair is not decided"


def test_the_present_state_an_extended_arm_and_no_folder_of_its_control(tmp_path, capsys):
    """A-clean done at 10,000 (or extended and running); CL has no folder: as before, the pair waits for CL."""
    for write in (done_at_10000, running_extension):
        root = tmp_path / write.__name__
        write(root, "A-clean")
        X.write_w12(root, "A-clean", 10000, 0.99)
        text = X.table_of(capsys, root, root)
        assert X.z_row(text, "Z6") == "| Z6 | not testable yet | missing: no run of its control CL yet |"
        row = pair_row(text)
        assert row[1] == "not run yet (CL has no folder)" and row[3] == "no step yet (CL has no folder)"
        assert row[2].endswith("; CL: no folder") and row[4] == "every verdict that needs the pair waits"


def test_the_steps_asked_are_no_pair_setting_but_every_other_setting_is():
    assert "steps" not in ARMS.PAIR_KEYS
    for key in ("seed", "batch", "lr", "row_offset", "row_wrap", "chunk", "data_sha256", "loss", "monitor_prompts"):
        assert key in ARMS.PAIR_KEYS
    a, c = ARMS.pair_values(X.arm_config("A-clean", steps=20000)), ARMS.pair_values(X.arm_config("CL"))
    assert a == c


# ---------------------------------------------------------------- the pair-steps change


@pytest.mark.parametrize("failed", ["A-clean", "CL"])
def test_f1_names_a_runs_own_failed_check_and_reads_no_step_of_the_pair(tmp_path, capsys, failed):
    """both runs done at 10,000 with their kept records, one step0.json records a failure. The gate
    makes every pair verdict not decided, so F1 must not list steps at which the pair can be read."""
    root = tmp_path / "state"
    for arm in ("A-clean", "CL"):
        done_at_10000(root, arm, **({"step0": {"passed": False}} if arm == failed else {}))
    scored_records(root)
    text = X.table_of(capsys, root, root)
    assert X.z_row(text, "Z6") == f"| Z6 | not decided | {failed}: step0.json records a failure |"
    row = pair_row(text)
    assert row[1] == "agree"
    assert row[3] == f"no step ({failed}: step0.json records a failure)"
    assert row[4] == "every verdict that needs the pair is not decided"


def test_f1_says_the_step_10000_verdicts_wait_when_a_kept_record_is_missing(tmp_path, capsys):
    """the blocked column does not read "none" while the step-10,000
    verdicts of the pair are not testable yet."""
    root = tmp_path / "state"
    done_at_10000(root, "A-clean")
    write_member(root, "CL", asked=10000, reached=6000, done=False, ckpts=(1000,))
    row = pair_row(X.table_of(capsys, root, root))
    assert row[4] == "the step-10,000 verdicts that need the pair: not testable yet (no kept record at 10,000 of CL)"


def test_z6_waits_for_the_controls_record_although_its_arm_only_half_fails(tmp_path, capsys):
    """Z6 is read against the control at step 10,000 (protocol section 6), so a half
    that needs only the arm (all pieces on without the remainder not in "survives") does not score Z6 before the
    control's record of that step exists. Z6 reads "not testable yet" and names the record, as when the control has
    no folder; it does not read "does not hold" (the value before the change)."""
    root = tmp_path / "state"
    done_at_10000(root, "A-clean")
    write_member(root, "CL", asked=10000, reached=6000, done=False, ckpts=(1000,))
    X.write_w12(root, "A-clean", 10000, 0.99)
    settings = {s: X.c2_setting(1000, 1000) for s in X.SETTINGS} | {"all_on": X.c2_setting(949, 949)}
    X.write_ci(root, "A-clean", 10000, c2=settings)
    text = X.table_of(capsys, root, root)
    assert X.z_row(text, "Z6") == ("| Z6 | not testable yet | missing: no ckpt_step_10000.json of CL (no kept record at "
                                   "step 10,000; asked 10000, not finished (last dev step 6000)) |")


def test_the_cut_window_of_an_extension_keeps_the_verdicts_and_says_why_a_line_is_missing(tmp_path, capsys):
    """the extension resumed at 10,000, cut the dev line of step 10,000 and has not written it
    again (dev log to 9,500, train log to 9,950, kept records at 1,000 and 10,000, asked 20,000, no DONE). The scored
    lines equal those of both runs done at 10,000; F2 and F3 say that the line is missing because of the resume."""
    root = tmp_path / "state"
    X.write_arm(root, "A-clean", dev={s: X.dev_record(s) for s in X.DEV_STEPS if s <= 9500}, train_to=9950, done=False,
                ckpts=(1000, 10000), steps=20000, resumes=EXTENSION_RESUME, first=first_process(H100))
    done_at_10000(root, "CL")
    scored_records(root)
    text = X.table_of(capsys, root, root)
    assert scored_lines(text) == baseline_lines(tmp_path, capsys)
    cut = ("the run resumed at step 10,000; routea_run removes the log lines from the resume step on and writes them "
           "again as the run goes on")
    assert f"| 10000 | A-clean | not logged yet ({cut}) |" in text  # F2
    rule = T.line_of(text, "| A-clean against CL, seed 0 (routea) | cannot decide yet |")  # F3
    assert f"at steps [10000]; {cut}); steps asked of A-clean: 20000;" in rule
    assert "| 10000 | CL | 0.3500 |" in text  # the control's line is not touched


def test_f1_tells_a_run_past_10000_without_its_record_from_one_that_has_not_reached_it(tmp_path, capsys):
    """CL asked 20,000 from the start with keep [1000] and is done at 20,000; it never writes a
    kept record at 10,000, so the scored step does not wait for it."""
    root = tmp_path / "state"
    done_at_10000(root, "A-clean")
    write_member(root, "CL", asked=20000, reached=20000, done=True, ckpts=(1000, 20000), resumes=None, first=None)
    row = pair_row(X.table_of(capsys, root, root))
    assert row[3] == ("1,000 (both runs hold their kept records there); the scored step 10,000 cannot be read: CL is "
                      "past that step without a kept record there (asked 20000, DONE at 20000)")


def test_the_f1_note_limits_the_record_rule_to_the_tables_that_link_the_arm_to_its_control(tmp_path, capsys):
    """F2, F3 and the Keep table read one run each, so the note under F1 names the verdicts and
    tables that need the kept records of both runs."""
    root = tmp_path / "state"
    done_at_10000(root, "A-clean")
    done_at_10000(root, "CL")
    text = X.table_of(capsys, root, root)
    assert ("The steps asked may differ: they only set where a run stops (stage8/src/wdb8/routea_run.py). The pair "
            "verdicts at a step (Z6, Z8, Z9 and the Isolate part of Z11) and the tables that link the arm to its "
            "control at that step (F9 Isolate, the VPD rows of F10, a W1/W2 output of F4 used in a verdict, the arm "
            "minus control rows of C1 in F5) need the kept record (ckpt_step_<step>.json) of both runs there. The "
            "curves and windows of F2, the rule of F3 and the Keep table of F6 read one run each.") in text
    assert "so a table or verdict at a step reads both runs there" not in text


def test_isolate_at_step_1000_reads_the_kept_records_of_step_1000(tmp_path):
    """the gate checks the records at the step it is asked for, not at 10,000."""
    X.write_pair(tmp_path, ckpts=(1000,), control_change={"ckpts": (1000,)})
    f = X.records_of(tmp_path)
    assert F.gate(f, "A-clean", ORG, True, step=1000)[1] is None
    assert F.isolate_arm(f, "A-clean", ORG, step=1000)["text"] == "missing: W3 records of A-clean at step 1,000"
    X.write_pair(tmp_path, ckpts=(10000,), control_change={"ckpts": (10000,)})
    for path in tmp_path.rglob("ckpt_step_1000.json"):
        path.unlink()
    found = F.isolate_arm(X.records_of(tmp_path), "A-clean", ORG, step=1000)
    assert found["state"] is None and found["text"] == (
        "missing: no ckpt_step_1000.json of A-clean (no kept record at step 1,000; asked 10000, DONE at 10000); "
        "no ckpt_step_1000.json of CL (no kept record at step 1,000; asked 10000, DONE at 10000)")


def test_a_done_file_older_than_the_steps_asked_shows_both_numbers(tmp_path):
    """a copy that keeps an old DONE (10000) beside a config.json that asks 20,000."""
    folder = X.write_arm(tmp_path, "A-clean", steps=20000)
    (folder / "DONE").write_text("10000\n")
    arm = X.records_of(tmp_path).arms[0]
    assert ARMS.progress_text(arm) == "asked 20000, DONE at 10000"
    assert ARMS.status_text(arm) == "DONE at step 10000 (config asks 20000)"
