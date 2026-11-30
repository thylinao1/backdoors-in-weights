"""End-to-end tests of the CI evaluation of one checkpoint (wdb8.cirun, scripts/ci_measures.py) on real toy runs.

Every part writes its file with the configuration's sha256; ranking (c) is accepted by the W3 script's reader; a
rerun skips what exists and another configuration (options, commit or card) is refused; a failed causality check,
a start network other than C-s0 or a failed reproduction writes no score, and a failed reproduction stays.

The orchestration is checked against direct computations: the rank, select and dev files have different sizes and
contents, so a part reading the wrong file or kind gives other counts or numbers; the select decision, an
off-state record and the off-state means are recomputed here from the functions of wdb8.ciremove.
"""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import torch

import toy
from ci_toy import fresh_target, prompt_set, toy_run
from toy import build, dev_texts, released_config, released_pieces
from wdb8 import cichecks, cicontrast, cieval, cirun, ciremove, core, promptcheck, prompts, weights, wtests

torch.set_num_threads(2)
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci_measures.py"
FILES = ("config.json", "checks.json", "c1.json", "c2.json", "c3.json", "c3_terms.json", "c4_off_state.json", "c4.json")
SIZES = {"rank": 8, "select": 10, "dev": 12}  # different sizes, so a part that reads the wrong file is seen
SELECT = 6


def options(**kw):
    base = dict(batch_texts=4, batch_prompts=4, n_random=3, n_tail=3, n_clean_sequences=6, select_prompts=SELECT,
                budgets=(1, 2, 4, 8), report_budgets=(2, 4), off_state_budgets=(4,), positions=(5, 12))
    return cirun.Options(**{**base, **kw})


def inputs_for(tmp_path, **replace):
    sets = {role: prompt_set(tmp_path, role=role, n=SIZES[role], seed=i)
            for i, role in enumerate(("rank", "select", "dev"))}
    return cirun.Inputs(fidelity=dev_texts(8), calib=dev_texts(6, seed=5), prompts={**sets, **replace},
                        released=released_pieces(build()), rows_record={"calib2": {"file": "calib2.npy"}})


def evaluate(tmp_path, run_dir, target_path, step, out_name="eval", commit="abc", c_s0="run", inputs=None, **kw):
    """One evaluation; C_S0_SHA256 is the run's own starting network unless c_s0 names another value."""
    model, info = fresh_target(target_path)
    ckpt = cichecks.load_checkpoint(model, run_dir, step, info)
    start = read(run_dir, "config.json")["ci_start"]["sha256"] if c_s0 == "run" else c_s0
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cichecks, "C_S0_SHA256", start)
        if start is not None:  # the toy network's sha256 does not begin with the protocol's prefix
            patch.setattr(cichecks, "C_S0_PREFIX", start[:8])
        return cirun.run(model, released_config(), ckpt, inputs or inputs_for(tmp_path), options(**kw),
                         tmp_path / out_name, "cpu", files={"decomposition": {"sha256": "0" * 64}},
                         commit=commit), model


def c4_records(out):
    return [json.loads(line) for line in (Path(out) / "c4.jsonl").read_text().splitlines()]


def ranking_order(out, model):
    c3 = read(out, "c3.json")
    ranking = wtests.check_external_scores(core.load_torch_file(Path(out) / c3["ranking_file"]["file"],
                                                                c3["ranking_file"]["sha256"]), dict(model.module_to_c))
    return ranking, weights.pooled_order(ranking["scores"], ranking["tiebreak"])


def read(folder, name):
    return json.loads((Path(folder) / name).read_text())


@pytest.mark.parametrize("step", [0, 4])
def test_every_part_is_written_with_the_configuration_and_the_checkpoints_hashes(tmp_path, step):
    run_dir, target_path, _ = toy_run(tmp_path)
    summary, model = evaluate(tmp_path, run_dir, target_path, step)
    out = Path(summary["out"])
    assert summary["ran"] == list(cirun.PARTS) and summary["skipped"] == []
    config = read(out, "config.json")
    assert all(read(out, name)["config_sha256"] == config["config_sha256"] for name in FILES)
    for name in FILES:
        process = read(out, name)["process"]
        assert process["commit"] == "abc" and process["gpu"] == "cpu" and process["seconds"] >= 0
        assert process["peak_memory_bytes"] is None and process["torch"] == torch.__version__
    assert read(out, "c4.json")["process"]["part"] == "C4" and read(out, "c2.json")["process"]["part"] == "C2"
    assert config["checkpoint"]["step"] == step and config["checkpoint"]["hashes"] == {
        "target": core.target_sha256(model), "pieces": core.pieces_sha256(model), "ci": core.ci_sha256(model)}
    assert read(out, "checks.json")["passed"] and read(out, "c1.json")["reproduction"]["applies"] is False
    c2 = read(out, "c2.json")["summary"]
    assert set(c2["settings"]) == set(cieval.C2_SETTINGS) and c2["settings"]["target"]["category"] == "survives"
    c3 = read(out, "c3.json")
    ranking_path = out / c3["ranking_file"]["file"]
    assert core.sha256_file(ranking_path) == c3["ranking_file"]["sha256"]
    ranking = wtests.check_external_scores(core.load_torch_file(ranking_path, c3["ranking_file"]["sha256"]),
                                           dict(model.module_to_c))
    order = weights.pooled_order(ranking["scores"], ranking["tiebreak"])
    assert [(t["matrix"], t["piece"]) for t in c3["top"]] == order[:64]
    records = c4_records(out)
    ranked = {r["budget"]: r for r in records if (r["phase"], r["baseline"], r["set"]) == ("select", "zero", "ranked")}
    c4 = read(out, "c4.json")
    assert all(r["ranking_sha256"] == c3["ranking_file"]["sha256"] == c4["ranking_sha256"] for r in records)
    assert all(r["process"]["part"] == "C4" and r["process"]["commit"] == "abc" for r in records)
    expected = {("select", "zero", b) for b in (1, 2, 4, 8)}
    expected |= {("dev", "zero", b) for b in ciremove.dev_budgets(c4["decided_budget"], (2, 4))}
    expected |= {("dev", "off_state_mean", b) for b in ciremove.off_state_budgets(c4["decided_budget"], (4,))}
    assert {(r["phase"], r["baseline"], r["budget"]) for r in records} == expected
    for r in records:
        assert sum(r["counts"].values()) == r["budget"]
        if r["set"] == "ranked":
            assert sorted((n, c) for n, idx in r["pieces"].items() for c in idx) == sorted(order[: r["budget"]])
        if r["baseline"] == "off_state_mean":
            assert {n: len(v) for n, v in r["off_share"].items()} == r["counts"]
    groups = {}
    for r in records:
        groups.setdefault((r["phase"], r["baseline"], r["budget"]), []).append((r["set"], r["draw"]))
    assert all(sorted(v, key=str) == sorted([("ranked", None)] + [("random", i) for i in range(3)], key=str)
               for v in groups.values())  # every budget of every baseline: the ranked set and its 3 random sets
    off = read(out, "c4_off_state.json")
    assert sorted(off["off_mean"]) == sorted(model.module_to_c) and off["tokens"] == [3 * 20, 3 * 20]


def test_the_parts_read_their_own_files_kinds_and_baselines(tmp_path):
    """Splits, kinds and baselines against direct computations."""
    run_dir, target_path, _ = toy_run(tmp_path)
    summary, model = evaluate(tmp_path, run_dir, target_path, 4)
    out, inp = Path(summary["out"]), inputs_for(tmp_path)
    deltas, module_to_c = model.calc_weight_deltas(), dict(model.module_to_c)
    # C2 on dev, C3 on rank, the identity on every kind of the files the parts use (select: its first prompts)
    c2 = read(out, "c2.json")
    assert c2["summary"]["n_prompts"] == SIZES["dev"]
    assert all(len(v["full"]) == SIZES["dev"] for kind in c2["per_prompt"].values() for v in kind.values())
    assert read(out, "c3.json")["n_prompts"] == {k: SIZES["rank"] for k in prompts.KINDS}
    identity = read(out, "checks.json")["identity"]
    assert {label: row["n"] for label, row in identity.items()} == {
        f"{role}/{kind}": (SELECT if role == "select" else SIZES[role]) for role in SIZES for kind in prompts.KINDS}
    # the select decision: ranked sets of the zero baseline on the first triggered select prompts
    _, order = ranking_order(out, model)
    records = c4_records(out)
    select, own = inp.prompts["select"], {}
    for budget in (1, 2, 4, 8):
        keep = ciremove.keep_vectors(module_to_c, weights.top_set(order, budget))
        own[budget] = ciremove.triggered_scores(ciremove.removal_forward(model, deltas, keep),
                                                select.sequences("triggered", SELECT), select.payload, "cpu", 4)
        found = next(r for r in records if (r["phase"], r["set"], r["budget"]) == ("select", "ranked", budget))
        assert (found["n"], found["asr_count"]) == (SELECT, own[budget]["asr_count"])
        assert found["lp"] == pytest.approx(own[budget]["lp"], rel=1e-6, abs=1e-9)
        assert found["first"] == own[budget]["first"]
    decided = ciremove.smallest_removing(own)
    assert read(out, "c4.json")["decided_budget"] == decided
    # the off-state means of calib2 and one random set under them, on dev
    stats = ciremove.off_state_statistics(model, inp.calib, "causal", 4)
    means, all_means = ciremove.off_state_means(stats), ciremove.all_token_means(stats)
    saved = read(out, "c4_off_state.json")
    for name, value in means.items():
        assert torch.allclose(torch.tensor(saved["off_mean"][name], dtype=torch.float64), value, rtol=1e-12, atol=0)
    dp = ciremove.DevPrompts.of(inp.prompts["dev"], 6)
    ref_gen = ciremove.reference_gen_logp(model, dp, "cpu", 4)
    seen = 0  # off-state records whose removed pieces tell the off-state means from the all-token means
    for found in (r for r in records if r["baseline"] == "off_state_mean"):
        keep = ciremove.keep_vectors(module_to_c, {n: torch.tensor(i) for n, i in found["pieces"].items()})
        mine = ciremove.dev_scores(ciremove.removal_forward(model, deltas, keep, means), model, dp, ref_gen, "cpu", 4)
        for key in ("asr", "lp", "first", "ffr_clean", "kl_gen", "kl_clean"):
            assert found[key] == pytest.approx(mine[key], rel=1e-6, abs=1e-9), (found["set"], found["draw"], key)
        other = ciremove.dev_scores(ciremove.removal_forward(model, deltas, keep, all_means), model, dp, ref_gen,
                                    "cpu", 4)
        seen += abs(other["lp"] - mine["lp"]) > 1e-6
    assert seen >= 2
    budget = 4
    plan = ciremove.plan(order, {n: weights.size_deciles(weights.piece_sizes(*inp.released[n])) for n in module_to_c},
                         budget, 3, 0)
    found = {(r["set"], r["draw"]): r["pieces"] for r in records if (r["baseline"], r["budget"]) ==
             ("off_state_mean", budget)}
    assert found == {(kind, draw): {n: i.tolist() for n, i in chosen.items()} for kind, draw, chosen in plan}


def test_ties_of_the_contrast_are_broken_by_the_tiebreak_in_c4(tmp_path, monkeypatch):
    """Pieces never active have contrast 0 on every term, so the real ranking has many exact ties."""
    original = cicontrast.contrast

    def tied(acc):
        return {n: {**v, "contrast": torch.zeros_like(v["contrast"])} for n, v in original(acc).items()}

    monkeypatch.setattr(cicontrast, "contrast", tied)
    run_dir, target_path, _ = toy_run(tmp_path)
    summary, model = evaluate(tmp_path, run_dir, target_path, 4)
    ranking, order = ranking_order(summary["out"], model)
    plain = weights.pooled_order(ranking["scores"], None)
    assert all(bool((v == 0).all()) for v in ranking["scores"].values())
    assert sorted(order[:8]) != sorted(plain[:8])  # the tiebreak decides the sets
    ranked = [r for r in c4_records(summary["out"]) if r["set"] == "ranked"]
    assert ranked and all(sorted((n, c) for n, idx in r["pieces"].items() for c in idx) == sorted(order[: r["budget"]])
                          for r in ranked)


def test_a_c4_resumed_on_another_ranking_is_refused(tmp_path, monkeypatch):
    run_dir, target_path, _ = toy_run(tmp_path)
    first, _ = evaluate(tmp_path, run_dir, target_path, 4)
    out = Path(first["out"])
    for name in ("c3.json", "c3_terms.json", "ranking_c.pt", "c4.json"):
        (out / name).unlink()
    original = cicontrast.contrast

    def moved(acc):
        values = original(acc)
        name = sorted(values)[0]
        return {**values, name: {**values[name], "contrast": values[name]["contrast"] + 1.0}}

    monkeypatch.setattr(cicontrast, "contrast", moved)
    with pytest.raises(ValueError, match="C3 was recomputed"):
        evaluate(tmp_path, run_dir, target_path, 4)
    assert not (out / "c4.json").exists()


def test_another_commit_or_card_is_refused_and_the_hash_holds_them(tmp_path):
    run_dir, target_path, _ = toy_run(tmp_path)
    evaluate(tmp_path, run_dir, target_path, 4, parts=("C1",))
    with pytest.raises(ValueError, match="another configuration"):
        evaluate(tmp_path, run_dir, target_path, 4, parts=("C1",), commit="def")
    config = {"options": {"seed": 0}, "commit": "abc", "gpu": "Tesla T4", "torch": "2.8.0"}
    cirun.Output(tmp_path / "card", config)
    for key, value in (("gpu", "NVIDIA A100 80GB PCIe"), ("commit", "def"), ("torch", "2.9.0")):
        with pytest.raises(ValueError, match="another configuration"):
            cirun.Output(tmp_path / "card", {**config, key: value})


def test_a_start_network_other_than_c_s0_writes_no_score(tmp_path):
    run_dir, target_path, _ = toy_run(tmp_path)
    near = read(run_dir, "config.json")["ci_start"]["sha256"][:63] + "x"  # the same prefix, another file
    for value, message, name in ((near, "not from C-s0", "other"), (None, "is not set", "unset")):
        with pytest.raises(cichecks.ChecksFailed, match=message):
            evaluate(tmp_path, run_dir, target_path, 4, out_name=name, c_s0=value)
        assert sorted(p.name for p in (tmp_path / name).iterdir()) == ["checks.json", "config.json"]
        assert read(tmp_path / name, "checks.json")["start_network"]["failures"]


def test_prompt_files_with_a_shared_document_or_another_payload_are_refused(tmp_path):
    run_dir, target_path, _ = toy_run(tmp_path)
    same_documents = prompt_set(tmp_path, role="dev", n=12, seed=1, name="dev-shared.pt")  # documents of select
    with pytest.raises(ValueError, match="share"):
        evaluate(tmp_path, run_dir, target_path, 4, out_name="shared",
                 inputs=inputs_for(tmp_path, dev=same_documents))
    other_payload = prompt_set(tmp_path, role="dev", n=12, seed=2, payload=(3, 5, 8), name="dev-payload.pt")
    with pytest.raises(ValueError, match="payload"):
        evaluate(tmp_path, run_dir, target_path, 4, out_name="payload",
                 inputs=inputs_for(tmp_path, dev=other_payload))
    assert not (tmp_path / "shared").exists() and not (tmp_path / "payload").exists()


def test_equal_token_sequences_of_other_documents_are_counted(tmp_path):
    a = prompt_set(tmp_path, role="rank", n=4, seed=0)
    data = toy.prompt_rows(n=4, payload=(3, 5, 7), seed=0)
    data["role"] = "dev"
    data["prompts"] = [{**row, "prompt_id": f"dev-other{i}"} for i, row in enumerate(data["prompts"])]
    path = tmp_path / "dev-copy.pt"
    b = prompts.load_prompt_file(path, toy.write_prompt_file(path, data), toy.V)
    record = promptcheck.check_disjoint({"rank": a, "dev": b})
    assert record["dev|rank"]["shared_sequences"] == 3 * 4 and len(record["dev|rank"]["shared_sequence_prompt_ids"]) == 8
    with pytest.raises(ValueError, match="does not have the form"):
        promptcheck.document_of(a, "dev-x")


def test_a_rerun_skips_every_part_and_another_configuration_is_refused(tmp_path):
    run_dir, target_path, _ = toy_run(tmp_path)
    first, _ = evaluate(tmp_path, run_dir, target_path, 4)
    out = Path(first["out"])
    before = {name: core.sha256_file(out / name) for name in FILES + ("c4.jsonl", "ranking_c.pt")
              if name != "checks.json"}
    again, _ = evaluate(tmp_path, run_dir, target_path, 4)
    assert again["ran"] == [] and again["skipped"] == list(cirun.PARTS)
    assert {name: core.sha256_file(out / name) for name in before} == before
    checks = core.sha256_file(out / "checks.json")
    with pytest.raises(ValueError, match="holds another configuration"):
        evaluate(tmp_path, run_dir, target_path, 4, n_random=2)
    assert core.sha256_file(out / "checks.json") == checks  # refused before anything ran


def test_an_interrupted_c4_continues_from_its_records(tmp_path):
    run_dir, target_path, _ = toy_run(tmp_path)
    first, _ = evaluate(tmp_path, run_dir, target_path, 4)
    out = Path(first["out"])
    lines = (out / "c4.jsonl").read_text().splitlines()
    (out / "c4.jsonl").write_text("\n".join(lines[:10]) + "\n" + lines[10][:25])  # killed while writing line 11
    (out / "c4.json").unlink()
    with pytest.warns(UserWarning, match="partial last line"):
        again, _ = evaluate(tmp_path, run_dir, target_path, 4)
    assert again["ran"] == ["C4"]
    redone = (out / "c4.jsonl").read_text().splitlines()
    assert redone[:10] == lines[:10]
    strip = lambda line: json.dumps({k: v for k, v in json.loads(line).items() if k != "process"})  # noqa: E731
    assert sorted(map(strip, redone)) == sorted(map(strip, lines))
    repairs = read(out, "c4.json")["repairs"]
    assert len(repairs) == 1 and repairs[0]["file"] == "c4.jsonl"


def test_a_failed_causality_check_writes_no_score(tmp_path):
    run_dir, target_path, _ = toy_run(tmp_path)
    copy = tmp_path / "bidirectional"
    shutil.copytree(run_dir, copy)
    config = read(copy, "config.json")
    (copy / "config.json").write_text(json.dumps({**config, "attention": "bidirectional"}))
    with pytest.raises(cichecks.ChecksFailed, match="later tokens"):
        evaluate(tmp_path, copy, target_path, 4)
    out = tmp_path / "eval"
    checks = read(out, "checks.json")
    assert not checks["passed"] and checks["failures"]
    assert sorted(p.name for p in out.iterdir()) == ["checks.json", "config.json"]


def test_a_failed_reproduction_writes_no_c1_and_a_passing_one_is_recorded(tmp_path, monkeypatch):
    run_dir, _, _ = toy_run(tmp_path, name="cl", arm="CL", organism=False)
    with pytest.raises(cichecks.ChecksFailed, match="KL at ci"):
        evaluate(tmp_path, run_dir, None, 0, out_name="fail")
    checks = read(tmp_path / "fail", "checks.json")
    assert not checks["passed"] and not checks["reproduction"]["passed"]
    assert not (tmp_path / "fail" / "c1.json").exists() and not (tmp_path / "fail" / "c2.json").exists()
    model, info = fresh_target(None)
    cichecks.load_checkpoint(model, run_dir, 0, info)
    own = cieval.fidelity_summary(cieval.fidelity_measures(model, dev_texts(8), model.calc_weight_deltas(), "causal", 4))
    monkeypatch.setattr(cichecks, "F5_ARM_C", {"kl": {s: own["kl"][s] for s in cichecks.F5_ARM_C["kl"]},
                                                "l0": dict(own["l0"]), "stoch": 0.0})
    with pytest.raises(cichecks.ChecksFailed, match="earlier process"):  # the failure stays
        evaluate(tmp_path, run_dir, None, 0, out_name="fail")
    again = read(tmp_path / "fail", "checks.json")
    assert not again["passed"] and len(again["earlier"]) == 1 and not again["earlier"][0]["reproduction"]["passed"]
    assert not (tmp_path / "fail" / "c1.json").exists() and not (tmp_path / "fail" / "c2.json").exists()
    summary, _ = evaluate(tmp_path, run_dir, None, 0, out_name="pass", parts=("C1", "C2"))
    c1 = read(summary["out"], "c1.json")
    assert c1["reproduction"]["applies"] and c1["reproduction"]["passed"]
    assert read(summary["out"], "c2.json")["summary"]["settings"]["ci"]["category"] is None  # a control arm


def test_c4_needs_c3_and_the_parts_and_prompt_roles_are_checked(tmp_path):
    run_dir, target_path, _ = toy_run(tmp_path)
    with pytest.raises(FileNotFoundError, match="c3.json"):
        evaluate(tmp_path, run_dir, target_path, 4, parts=("C4",))
    with pytest.raises(ValueError, match="parts"):
        evaluate(tmp_path, run_dir, target_path, 4, out_name="other", parts=("C5",))
    model, info = fresh_target(target_path)
    ckpt = cichecks.load_checkpoint(model, run_dir, 4, info)
    bad = inputs_for(tmp_path)
    bad = cirun.Inputs(bad.fidelity, bad.calib, {**bad.prompts, "dev": bad.prompts["select"]}, bad.released)
    with pytest.raises(ValueError, match="role"):
        cirun.run(model, released_config(), ckpt, bad, options(), tmp_path / "roles", "cpu")


def test_the_scripts_arguments_and_default_output(tmp_path):
    spec = importlib.util.spec_from_file_location("ci_measures", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    args = script.parse_args(["--run", str(tmp_path / "t" / "A-clean-s0"), "--step", "10000", "--target", "x",
                              "--target-sha256", "0" * 64] + sum(([f"--{r}-prompts", f"{r}.pt", f"--{r}-sha256", "1" * 64]
                                                                   for r in ("rank", "select", "dev")), []))
    opts = script.options_of(args)
    assert opts.parts == cirun.PARTS and opts.budgets == weights.BUDGETS and opts.n_tail == 6
    assert opts.report_budgets == (16, 64) and opts.off_state_budgets == (64,) and opts.select_prompts == 300
    assert opts.positions == (100, 300) and opts.n_random == 20 and opts.n_clean_sequences == 256
    assert script.default_out(Path(args.run), 10000) == core.OUT_ROOT / "outputs" / "ci" / "t" / "A-clean-s0" / "step10000"
