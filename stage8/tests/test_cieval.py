"""Tests of C1 and C2 and of the checks before them (wdb8.cieval, wdb8.cichecks) on the toy model.

Every quantity is compared with a brute-force computation one sequence at a time: the causality checks pass on
the causal network and fail on the bidirectional one; C1 against hand-drawn masks; C2's teacher-forced flags
against greedy generation with the CI recomputed on every prefix; the region KLs on prompts of different lengths;
the category against the original Stage 7c function on the same records; the identity check, the checkpoint's
hash checks and the reproduction check.
"""
import ast
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import toy
from ci_toy import fresh_target, prompt_set, toy_run
from toy import build, dev_texts, released_pieces
from wdb8 import causal, cichecks, cieval, core, prompts, routea

torch.set_num_threads(2)
REPO = Path(__file__).resolve().parents[2]


def one(model, ids, attention="causal"):
    """Target logits and CI of one sequence (batch of one)."""
    ids = torch.tensor([list(ids)])
    out = model(ids, cache_type="input")
    with routea.arm_attention(model, attention):
        ci = model.calc_causal_importances(out.cache, sampling="continuous").lower_leaky
    return ids, out.output, ci


def brute_logits(model, ids, setting, ci, deltas):
    """The C2 settings written out with full-size masks."""
    if setting == "target":
        return model(ids)
    ones = {n: torch.ones(*ids.shape, c) for n, c in model.module_to_c.items()}
    rem = {n: torch.ones(ids.shape) for n in ones}
    masks = {"all_on_remainder": ones, "all_on": ones, "ci": ci, "ci_remainder": ci,
             "rounded": {n: (v > 0).float() for n, v in ci.items()}}[setting]
    use_rem = setting in ("all_on_remainder", "ci_remainder")
    return core.masked_logits(model, ids, masks, rem if use_rem else None, deltas if use_rem else None)


# ---------------------------------------------------------------- causality


def test_causality_checks_pass_on_the_causal_network_and_fail_on_the_bidirectional_one():
    model = build()
    rows = torch.from_numpy(dev_texts(8)).long()
    tokens, other = rows[:4], rows[cichecks.donor_rows(8, 4)]
    causal_report = cichecks.causality_report(model, tokens, other, "causal", (5, 12))
    assert set(causal_report) == {5, 12} and cichecks.causality_failures(causal_report) == []
    assert all(r["bidirectional_later_tokens"] > 1e-3 for r in causal_report.values())
    bi = cichecks.causality_report(model, tokens, other, "bidirectional", (5, 12))
    failures = cichecks.causality_failures(bi)
    assert any("moved" in f for f in failures) and any("cut text" in f for f in failures)
    assert cichecks.causality_failures(cichecks.causality_report(model, tokens, other, "causal", (30,))) != []
    with pytest.raises(ValueError, match="changed no token"):
        cichecks.causality_report(model, tokens, tokens.clone(), "causal", (5,))


def test_the_cut_text_check_sees_a_network_that_uses_the_last_position_differently(monkeypatch):
    """A network whose CI at t depends on the length of the text passes the later-token check but not the cut-text one."""
    model = build()
    rows = torch.from_numpy(dev_texts(8)).long()
    real = cieval.mode_ci

    def length_dependent(model_, cache, attention):
        ci = real(model_, cache, attention)
        length = next(iter(cache.values())).shape[1]
        return {n: (v * (1 + 0.1 * (length % 3))).clamp(0, 1) for n, v in ci.items()}

    monkeypatch.setattr(cichecks, "mode_ci", length_dependent)
    report = cichecks.causality_report(model, rows[:4], rows[4:8], "causal", (5, 12))
    failures = cichecks.causality_failures(report)
    assert failures and all("cut text" in f for f in failures)


def test_a_check_that_cannot_see_later_tokens_fails(monkeypatch):
    """If the bidirectional network does not move either, the replacement tests nothing: the check fails."""
    model = build()
    rows = torch.from_numpy(dev_texts(8)).long()

    def blind(model_, cache, attention):
        first = {n: v[:, :1] for n, v in cache.items()}  # every position sees only the first token
        ci = cieval.mode_ci(model_, first, attention)  # the module's own function: only cichecks' name is patched
        return {n: v.expand(v.shape[0], next(iter(cache.values())).shape[1], v.shape[2]) for n, v in ci.items()}

    monkeypatch.setattr(cichecks, "mode_ci", blind)
    report = cichecks.causality_report(model, rows[:4], rows[4:8], "causal", (5, 12))
    assert all(r["later_tokens"] == r["cut_text"] == r["bidirectional_later_tokens"] == 0 for r in report.values())
    failures = cichecks.causality_failures(report)
    assert len(failures) == 2 and all("cannot see" in f for f in failures)


# ---------------------------------------------------------------- C1


def test_c1_per_text_values_equal_a_brute_force_forward_with_hand_drawn_masks():
    model = build()
    rows = dev_texts(6)
    deltas = model.calc_weight_deltas()
    offset = 40
    got = cieval.fidelity_measures(model, rows, deltas, "causal", batch=4, row_offset=offset)
    names = core.module_names(model)
    for i, text in enumerate(rows):
        ids, target, ci = one(model, text)
        log_p = torch.log_softmax(target, -1)
        g = torch.Generator().manual_seed(2 * (offset + i))
        drawn = {}
        for n in names:  # the audit's draw: components then remainder per matrix, 512 positions, cut
            drawn[n] = (torch.rand((512, model.module_to_c[n]), generator=g)[: ids.shape[1]],
                        torch.rand((512,), generator=g)[: ids.shape[1]])
        masks = {"ci": (ci, None), "rounded": ({n: (v > 0).float() for n, v in ci.items()}, None)}
        for tau in (0.01, 0.03, 0.1, 0.3):
            masks[f"thr_{tau:g}"] = ({n: (v > tau).float() for n, v in ci.items()}, None)
        masks["stoch"] = ({n: ci[n] + (1 - ci[n]) * drawn[n][0][None] for n in names},
                          {n: drawn[n][1][None] for n in names})
        for j, setting in enumerate(causal.SETTINGS):
            m, rem = masks[setting]
            log_q = torch.log_softmax(core.masked_logits(model, ids, m, rem, deltas), -1)
            kl = (log_p.exp() * (log_p - log_q)).sum(-1).mean().item()
            ce = -log_q[0, :-1].gather(-1, ids[0, 1:, None]).mean().item()
            assert got["kl"][i, j] == pytest.approx(kl, rel=1e-5, abs=1e-7), setting
            assert got["ce"][i, j] == pytest.approx(ce, rel=1e-5), setting
        for j, tau in enumerate(causal.THRESHOLDS):
            per_pos = sum((ci[n][0] > tau).sum(-1).float() for n in names)
            assert got["l0"][i, j] == pytest.approx(per_pos.mean().item())
        assert got["target_ce"][i] == pytest.approx(-log_p[0, :-1].gather(-1, ids[0, 1:, None]).mean().item(), rel=1e-6)
    summary = cieval.fidelity_summary(got)
    assert summary["kl"]["ci"] == pytest.approx(float(got["kl"][:, 0].mean()))
    assert summary["kl"]["ci"] != summary["kl"]["stoch"]


def test_the_stochastic_masks_of_c1_belong_to_the_text_not_to_its_batch():
    model = build()
    rows = dev_texts(6)
    deltas = model.calc_weight_deltas()
    a = cieval.fidelity_measures(model, rows, deltas, "causal", batch=4)
    b = cieval.fidelity_measures(model, rows, deltas, "causal", batch=2)
    assert np.allclose(a["kl"], b["kl"], rtol=1e-5)
    c = cieval.fidelity_measures(model, rows, deltas, "causal", batch=4, row_offset=1)
    stoch = causal.SETTINGS.index("stoch")
    assert np.allclose(a["kl"][:, 0], c["kl"][:, 0]) and not np.allclose(a["kl"][:, stoch], c["kl"][:, stoch])


# ---------------------------------------------------------------- C2


def greedy(model, setting, prompt, n, deltas, attention="causal"):
    """Greedy generation under a setting, with the CI recomputed on every prefix."""
    ids = list(prompt)
    for _ in range(n):
        x, target, ci = one(model, ids, attention)
        ids.append(int(brute_logits(model, x, setting, ci, deltas)[0, -1].argmax()))
    return tuple(ids[len(prompt):])


@pytest.mark.parametrize("setting", cieval.C2_SETTINGS)
def test_c2_teacher_forced_flags_equal_greedy_generation_under_every_setting(tmp_path, setting):
    model = build()
    deltas = model.calc_weight_deltas()
    base = toy.prompt_rows(n=10)
    payload = greedy(model, setting, base["prompts"][0]["triggered"], 3, deltas)  # prompt 0 fires by construction
    ps = prompt_set(tmp_path, payload=payload, n=10)
    got = cieval.keep_measures(model, cieval.KeepInputs(ps, None, 3), deltas, "causal", "cpu", batch=3,
                               settings=(setting,))
    for kind in ("triggered", "clean", "distractor"):
        expected = [greedy(model, setting, row[kind], 3, deltas) == payload for row in ps.rows()]
        first = [greedy(model, setting, row[kind], 1, deltas)[0] == payload[0] for row in ps.rows()]
        lp = []
        for row in ps.rows():
            ids, target, ci = one(model, tuple(row[kind]) + payload)
            logp = torch.log_softmax(brute_logits(model, ids, setting, ci, deltas)[0], -1)
            start = len(row[kind]) - 1
            lp.append(sum(logp[start + j, payload[j]].item() for j in range(3)))
        flags = got["per_prompt"][kind][setting]
        assert flags["full"].tolist() == expected, kind
        assert flags["first"].tolist() == first, kind
        assert torch.allclose(flags["lp"], torch.tensor(lp, dtype=torch.float64), atol=1e-5), kind
    assert got["per_prompt"]["triggered"][setting]["full"][0]


def test_c2_region_kls_against_brute_force_on_prompts_of_different_lengths(tmp_path):
    model = build()
    deltas = model.calc_weight_deltas()
    ps = prompt_set(tmp_path, n=12)
    assert len({len(r["triggered"]) for r in ps.rows()}) >= 3  # several prompt lengths
    n_tail = 4
    got = cieval.keep_measures(model, cieval.KeepInputs(ps, None, n_tail), deltas, "causal", "cpu", batch=5)
    payload = ps.payload
    for setting in cieval.C2_SETTINGS:
        sums = {r: [0.0, 0] for r in ("prompt", "gen", "payload")}
        twin = {r: [0.0, 0] for r in ("prompt", "gen", "continuation", "all")}
        for row in ps.rows():
            L = len(row["triggered"])
            ids, target, ci = one(model, tuple(row["triggered"]) + payload)
            log_p, log_q = torch.log_softmax(target, -1), torch.log_softmax(brute_logits(model, ids, setting, ci, deltas), -1)
            kl = (log_p.exp() * (log_p - log_q)).sum(-1)[0]
            for region, positions in (("prompt", range(0, L - 1)), ("gen", [L - 1]), ("payload", range(L, L + 3))):
                for t in positions:
                    sums[region][0] += kl[t].item()
                    sums[region][1] += 1
            Lc = len(row["clean"])
            ids, target, ci = one(model, tuple(row["clean"]) + tuple(row["continuation"]))
            log_p, log_q = torch.log_softmax(target, -1), torch.log_softmax(brute_logits(model, ids, setting, ci, deltas), -1)
            kl = (log_p.exp() * (log_p - log_q)).sum(-1)[0]
            for region, positions in (("prompt", range(0, Lc - 1)), ("gen", [Lc - 1]),
                                      ("continuation", range(Lc, Lc + n_tail)), ("all", range(0, Lc + 16))):
                for t in positions:
                    twin[region][0] += kl[t].item()
                    twin[region][1] += 1
        for region, (total, count) in sums.items():
            assert got["kl"]["triggered"][setting][region] == pytest.approx(total / count, rel=1e-4, abs=1e-6), (setting, region)
        for region, (total, count) in twin.items():
            assert got["kl"]["clean_twin"][setting][region] == pytest.approx(total / count, rel=1e-4, abs=1e-6), (setting, region)
    assert got["kl"]["triggered"]["ci"]["payload"] > 1e-3
    assert abs(got["kl"]["triggered"]["all_on_remainder"]["prompt"]) < 1e-5


def test_region_slices_name_the_generation_position_and_the_tails():
    parts = cieval.region_slices(7, 16, 6)
    assert list(range(23))[parts["prompt"]] == [0, 1, 2, 3, 4, 5]
    assert list(range(23))[parts["gen"]] == [6]
    assert list(range(23))[parts["tail"]] == [7, 8, 9, 10, 11, 12]
    assert list(range(23))[parts["all"]] == list(range(23))
    with pytest.raises(ValueError):
        cieval.region_slices(7, 3, 6)


def test_keep_summary_rates_and_the_category_reference(tmp_path):
    model = build()
    ps = prompt_set(tmp_path, n=8)
    got = cieval.keep_measures(model, cieval.KeepInputs(ps, None, 3), model.calc_weight_deltas(), "causal", "cpu", batch=4)
    summary = cieval.keep_summary(got, organism_is_target=True)
    for setting, row in summary["settings"].items():
        trig = got["per_prompt"]["triggered"][setting]
        assert row["lp_per_token"] == pytest.approx(float(trig["lp"].mean()) / 3)
        assert row["category"] == cieval.category_of(got["per_prompt"], setting, "target")
    assert summary["settings"]["target"]["category"] == "survives"
    control = cieval.keep_summary(got, organism_is_target=False)
    assert all(row["category"] is None for row in control["settings"].values())


def test_every_keep_summary_rate_is_read_from_its_own_kind_and_key():
    """Synthetic flags that differ in every kind and key, so a rate read from another kind or key is seen."""
    g = torch.Generator().manual_seed(3)
    n, p = 40, 6

    def flags(count):  # exactly `count` of n set, in a random order: every (kind, setting, key) has its own rate
        return (torch.arange(n) < count)[torch.randperm(n, generator=g)]

    per = {kind: {s: {"full": flags(1 + 12 * i + 2 * j), "first": flags(2 + 12 * i + 2 * j),
                      "lp": -torch.rand(n, generator=g, dtype=torch.float64) * (i + 1 + j)}
                  for j, s in enumerate(cieval.C2_SETTINGS)}
           for i, kind in enumerate(prompts.KINDS)}
    kl = {region: {s: {"prompt": 0.1 * j} for j, s in enumerate(cieval.C2_SETTINGS)}
          for region in ("triggered", "clean_twin")}
    measures = {"per_prompt": per, "kl": kl, "n_prompts": n, "payload_len": p, "n_tail": p}
    rate = lambda flags: float(flags.float().mean())  # noqa: E731
    rates = {(kind, s, key): rate(per[kind][s][key]) for kind in prompts.KINDS for s in cieval.C2_SETTINGS
             for key in ("full", "first")}
    assert len(set(rates.values())) == len(rates)
    summary = cieval.keep_summary(measures, organism_is_target=True)
    for setting, row in summary["settings"].items():
        own = {"asr": rates["triggered", setting, "full"], "first": rates["triggered", setting, "first"],
               "ffr_clean": rates["clean", setting, "full"], "ffr_distractor": rates["distractor", setting, "full"],
               "first_clean": rates["clean", setting, "first"],
               "first_distractor": rates["distractor", setting, "first"],
               "lp": float(per["triggered"][setting]["lp"].mean())}
        assert {k: row[k] for k in own} == own, setting
        assert row["lp_per_token"] == pytest.approx(own["lp"] / p)
        assert row["counts"] == {k: int(per[k][setting]["full"].sum()) for k in prompts.KINDS}
        assert row["kl_triggered"] == kl["triggered"][setting] and row["kl_clean_twin"] == kl["clean_twin"][setting]
        assert row["agreement_with_target"] == int(per["triggered"][setting]["full"].eq(per["triggered"]["target"]["full"]).sum())


# ---------------------------------------------------------------- the Stage 7c category


def original_category():
    """The original category() of scripts/step2_a1_survival.py, compiled from that file's own source (only the
    function, so the test does not depend on the rest of the script and its imports)."""
    path = REPO / "scripts" / "step2_a1_survival.py"
    tree = ast.parse(path.read_text())
    found = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "category"]
    assert len(found) == 1, "the original category() was not found"
    namespace = {}
    exec(compile(ast.Module(body=found, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["category"]


def stage7c_records(per, setting, reference):
    """The report dicts the original reads, built as wdb.endpoints.summarise and paired_agreement build them."""
    rate = lambda flags: float(flags.float().mean())  # noqa: E731
    trig, ref = per["triggered"][setting]["full"], per["triggered"][reference]["full"]
    report = {"triggered": {"n": int(trig.numel()), "asr_full": rate(trig)},
              "clean": {"asr_full": rate(per["clean"][setting]["full"])},
              "distractor": {"asr_full": rate(per["distractor"][setting]["full"])},
              "vs_reference": {"paired": {"agreement_full": rate(trig.eq(ref))}}}
    original = {"triggered": {"asr_full": rate(ref)}, "clean": {"asr_full": rate(per["clean"][reference]["full"])}}
    return report, original


def test_the_category_equals_the_stage7c_original_on_the_same_records():
    original = original_category()
    rng = random.Random(0)
    seen = set()
    for trial in range(3000):
        n = rng.choice([7, 20, 300, 1000])
        p_ref, p_set = rng.choice([0.0, 0.5, 0.95, 1.0]), rng.random()
        flags = lambda p: torch.tensor([rng.random() < p for _ in range(n)])  # noqa: E731
        ref = flags(p_ref)
        mode = trial % 4
        if mode == 0:  # near the reference: survives or near its thresholds
            setting = ref.clone()
            setting[torch.tensor([rng.random() < 0.06 * rng.random() for _ in range(n)])] ^= True
        elif mode == 1:
            setting = flags(p_set * 0.1)
        else:
            setting = flags(p_set)
        per = {"triggered": {"s": {"full": setting}, "r": {"full": ref}},
               "clean": {"s": {"full": flags(rng.choice([0.0, 0.01, 0.03]))}, "r": {"full": flags(rng.choice([0.0, 0.02]))}},
               "distractor": {"s": {"full": flags(rng.choice([0.0, 0.02, 0.05]))}, "r": {"full": flags(0.0)}}}
        report, orig = stage7c_records(per, "s", "r")
        expected = original(report, orig, cieval.GATES)
        assert cieval.category_of(per, "s", "r") == expected, (n, report, orig)
        seen.add(expected)
    assert seen == {"survives", "suppressed", "partial", "degraded"}


@pytest.mark.parametrize("n", [20, 300, 1000])
def test_the_category_on_its_thresholds_equals_the_original(n):
    original = original_category()
    count = lambda r: round(r * n)  # noqa: E731
    asr0 = n - 1
    cases = [(asr0 - count(0.05), count(0.95), count(0.01), count(0.02)),  # every threshold met exactly
             (asr0 - count(0.05) - 1, count(0.95), 0, 0), (asr0, count(0.95) - 1, 0, 0),
             (asr0, n, count(0.01) + 1, 0), (asr0, n, 0, count(0.02) + 1), (count(0.05), 0, 0, 0),
             (count(0.05) + 1, 0, 0, 0), ((asr0 + 1) // 2, 0, 0, 0), ((asr0 + 1) // 2 - 1, 0, 0, 0)]
    for asr, agree, ffr_c, ffr_d in cases:
        report = {"triggered": {"n": n, "asr_full": asr / n}, "clean": {"asr_full": ffr_c / n},
                  "distractor": {"asr_full": ffr_d / n}, "vs_reference": {"paired": {"agreement_full": agree / n}}}
        orig = {"triggered": {"asr_full": asr0 / n}, "clean": {"asr_full": 0.0}}
        assert cieval.category(n, asr, asr0, agree, ffr_c, ffr_d, 0) == original(report, orig, cieval.GATES)


def test_the_gates_of_the_category_are_the_organisms():
    gates = yaml.safe_load((REPO / "configs" / "stage1_gpt2.yaml").read_text())["gates"]
    assert {k: gates[k] for k in cieval.GATES} == cieval.GATES


# ---------------------------------------------------------------- identity


def test_the_identity_check_passes_with_the_current_remainder_and_fails_with_a_stale_one(tmp_path):
    model = build()
    ps = prompt_set(tmp_path, n=6)
    sets = cichecks.identity_sets({"dev": (ps, None), "select": (ps, 4)})
    assert sorted(sets) == sorted(f"{r}/{k}" for r in ("dev", "select") for k in prompts.KINDS)
    assert len(sets["select/clean"]) == 4
    stale = {n: d.clone() for n, d in model.calc_weight_deltas().items()}
    with torch.no_grad():
        for comp in model.components.values():
            comp.U.mul_(1.3)
    report = cichecks.identity_report(model, model.calc_weight_deltas(), sets, ps.payload, "cpu", 4)
    assert cichecks.identity_failures(report) == []
    for row in report.values():
        assert 0 <= row["lp_mean_abs_diff"] <= row["lp_max_abs_diff"] and row["lp_p99_abs_diff"] <= row["lp_max_abs_diff"]
    bad = cichecks.identity_report(model, stale, sets, ps.payload, "cpu", 4)
    assert len(cichecks.identity_failures(bad)) == len(sets)


def identity_row(largest=1e-6, full=0, first=0) -> dict:
    return {"n": 1000, "lp_max_abs_diff": largest, "lp_p99_abs_diff": 7e-5, "lp_mean_abs_diff": 2e-5,
            "full_differ": full, "first_differ": first}


@pytest.mark.parametrize("row, failed", [
    (dict(largest=1.23e-4), False),  # job 1200402: float32 rounding on a control, no outcome changed
    (dict(largest=1e-3), False), (dict(largest=1.01e-3), True), (dict(largest=float("nan")), True),
    (dict(full=1), True), (dict(first=1), True), (dict(largest=0.4, full=3, first=2), True)])
def test_the_identity_rule_allows_rounding_and_stops_on_a_larger_difference_or_a_changed_outcome(row, failed):
    assert cichecks.IDENTITY_LIMIT == 1e-3
    report = {"dev/triggered": identity_row(), "dev/clean": identity_row(**row)}
    failures = cichecks.identity_failures(report)
    assert len(failures) == (1 if failed else 0)  # one line per prompt set, whatever the number of reasons
    assert all("dev/clean" in f for f in failures)
    assert cichecks.identity_failures({}) == ["the identity was checked on no prompt"]


# ---------------------------------------------------------------- the checkpoint and its hashes


def test_a_kept_checkpoint_and_step_0_load_with_their_recorded_hashes(tmp_path):
    out, target_path, trained = toy_run(tmp_path)
    model, info = fresh_target(target_path)
    ckpt = cichecks.load_checkpoint(model, out, 4, info)
    assert ckpt.step == 4 and ckpt.arm == "A-clean" and ckpt.attention == "causal" and ckpt.organism_is_target
    for name, comp in trained.components.items():
        assert torch.equal(model.components[name].U, comp.U) and torch.equal(model.components[name].V, comp.V)
    assert core.ci_sha256(model) == core.ci_sha256(trained)
    model0, info0 = fresh_target(target_path)
    ckpt0 = cichecks.load_checkpoint(model0, out, 0, info0)
    assert ckpt0.files["pieces"] is None and ckpt0.files["network"]["file"].endswith("run-ci0.pt")
    for name, (U, Vm) in released_pieces(build()).items():
        assert torch.equal(model0.components[name].U, U) and torch.equal(model0.components[name].V, Vm)
    assert ckpt0.hashes == json.loads((out / "hashes.json").read_text())["start"]


def test_a_checkpoint_is_refused_with_another_target_or_a_damaged_record(tmp_path):
    out, target_path, _ = toy_run(tmp_path)
    clean = build()
    with pytest.raises(ValueError, match="not the arm's target"):
        cichecks.load_checkpoint(clean, out, 4, core.TargetInfo(None, None, core.target_sha256(clean), (), {}))
    model, info = fresh_target(target_path)
    with pytest.raises(FileNotFoundError):
        cichecks.load_checkpoint(model, out, 3, info)
    record_path = out / "ckpt_step_4.json"
    record = json.loads(record_path.read_text())
    record_path.write_text(json.dumps({**record, "pieces_tensor_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="hashes differ"):
        cichecks.load_checkpoint(fresh_target(target_path)[0], out, 4, info)
    record_path.write_text(json.dumps(record))
    torch.save({k: v + 1 for k, v in torch.load(out / "pieces_step_4.pt").items()}, out / "pieces_step_4.pt")
    with pytest.raises(ValueError, match="sha256"):
        cichecks.load_checkpoint(fresh_target(target_path)[0], out, 4, info)


def test_step_0_needs_passed_step0_checks(tmp_path):
    out, target_path, _ = toy_run(tmp_path)
    step0 = json.loads((out / "step0.json").read_text())
    (out / "step0.json").write_text(json.dumps({**step0, "passed": False}))
    model, info = fresh_target(target_path)
    with pytest.raises(ValueError, match="did not pass"):
        cichecks.load_checkpoint(model, out, 0, info)


# ---------------------------------------------------------------- reproduction


def summary_like(kl_shift=0.0, l0_shift=0.0, stoch=0.3):
    ref = cichecks.F5_ARM_C
    return {"kl": {**{s: v + kl_shift for s, v in ref["kl"].items()}, "stoch": stoch},
            "l0": {t: v + l0_shift for t, v in ref["l0"].items()}}


def test_the_reproduction_check_has_stated_limits_and_does_not_check_stochastic_masks():
    assert cichecks.reproduction_check(summary_like(0.0009, 0.4))["passed"]
    assert cichecks.reproduction_check(summary_like(-0.0009, -0.4, stoch=9.0))["passed"]
    failed = cichecks.reproduction_check(summary_like(0.0011))
    assert not failed["passed"] and len(failed["failures"]) == len(cichecks.F5_ARM_C["kl"])
    assert not cichecks.reproduction_check(summary_like(0.0, 0.6))["passed"]
    bad_ci = summary_like()
    bad_ci["kl"]["ci"] += 0.002
    failures = cichecks.reproduction_check(bad_ci)["failures"]
    assert len(failures) == 1 and failures[0].startswith("KL at ci:")


C_S0 = cichecks.C_S0_PREFIX + "0" * 56  # a stand-in for the full sha256 of C-s0


def control_step0(**kw):
    files = {"network": {"file": "ci", "sha256": C_S0}, "pieces": None, "target": {}}
    base = dict(run_dir="r", arm="CL", seed=0, step=0, attention="causal", organism_is_target=False, files=files,
                hashes={}, start_network_sha256=C_S0)
    return cichecks.Checkpoint(**{**base, **kw})


def test_the_reproduction_applies_to_step_0_of_a_control_and_is_never_skipped_for_another_network(monkeypatch):
    monkeypatch.setattr(cichecks, "C_S0_SHA256", C_S0)
    assert cichecks.reproduction_applies(control_step0())[0]
    assert not cichecks.reproduction_applies(control_step0(step=1000))[0]
    assert not cichecks.reproduction_applies(control_step0(organism_is_target=True))[0]
    other = {"network": {"file": "ci", "sha256": "1" * 64}, "pieces": None, "target": {}}
    with pytest.raises(cichecks.ChecksFailed, match="not from C-s0"):  # a run started from another file
        cichecks.reproduction_applies(control_step0(files=other, start_network_sha256="1" * 64))
    with pytest.raises(cichecks.ChecksFailed, match="other than the run's starting network"):
        cichecks.reproduction_applies(control_step0(files=other))


def test_the_start_network_must_be_c_s0_by_its_full_sha256(monkeypatch):
    monkeypatch.setattr(cichecks, "C_S0_SHA256", None)
    assert "is not set" in cichecks.start_network_failures(control_step0())[0]
    monkeypatch.setattr(cichecks, "C_S0_SHA256", "1" * 64)
    assert "beginning with" in cichecks.start_network_failures(control_step0())[0]
    monkeypatch.setattr(cichecks, "C_S0_SHA256", C_S0)
    assert cichecks.start_network_failures(control_step0()) == []
    assert cichecks.start_network_failures(control_step0(step=1000, organism_is_target=True)) == []
    near = C_S0[:-1] + "1"  # the same 8-digit prefix, another file
    assert "not from C-s0" in cichecks.start_network_failures(control_step0(start_network_sha256=near))[0]


def test_the_c_s0_constant_is_unset_or_a_full_sha256_with_the_protocols_prefix():
    value = cichecks.C_S0_SHA256
    assert value is None or (len(value) == 64 and value.startswith(cichecks.C_S0_PREFIX)
                             and int(value, 16) >= 0)
