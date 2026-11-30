"""Tests of section F of the Stage 8 tables (`scripts/summarise_stage8_f.py` with `summarise_stage8_arms.py` and
`summarise_stage8_ci.py`): hand-made arm folders, W1/W2 outputs, CI folders and W3 groups whose decisions are known in
advance (standard library), one run on the real records of a local machine (skipped where they are absent), and one
end-to-end run of the stage8 training, weight_measures and ci_measures code on its toy model (needs torch and the
VPD library). Helpers for the 8a records and the W3 folders come from tests/test_stage8_tables.py."""
from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location("stage8_tables_helpers_f", Path(__file__).resolve().parent / "test_stage8_tables.py")
T = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(T)
S, W3 = T.S, T.W3
F = S.F
ARMS, CI = F.ARMS, F.CI
ORG = T.ORGANISM_SHA  # the export sha256 of organism_outputs()
DECOMP, RELEASED = "d" * 64, "r" * 64
MATRICES = [f"h.{i}.{m}" for i in range(4) for m in ("attn.k_proj", "attn.o_proj", "attn.q_proj", "attn.v_proj",
                                                       "mlp.c_fc", "mlp.down_proj")]
DEV_STEPS = (0, 200, *range(500, 10001, 500))


# ---------------------------------------------------------------- arm folders


def sha(*parts) -> str:
    return "-".join(map(str, parts)).ljust(64, "p")[:64]


def tensor(arm: str) -> str:
    return "7" * 64 if arm in ARMS.BACKDOORED else "8" * 64


def arm_config(arm: str, tag="routea", seed=0, steps=10000, **change) -> dict:
    backdoored = arm in ARMS.BACKDOORED
    target = ({"file": "/c/model.pt", "file_sha256": ORG, "tensor_sha256": tensor(arm), "changed": list(ARMS.ORGANISM_KEYS)}
              if backdoored else {"file": "/c/model_400000.pth", "file_sha256": DECOMP, "tensor_sha256": tensor(arm), "changed": []})
    config = {"arm": arm, "seed": seed, "steps": steps, "batch": 64, "tag": tag, "lr": 5e-6, "pieces_lr": 5e-6,
              "pieces_clip": 0.01, "train_pieces": True, "faithfulness": True, "attention": "causal", "row_offset": 640000,
              "row_wrap": 1280000, "startup": {"zero_steps": 200, "ramp_steps": 200, "both_optimizers": True},
              "adamw": {"betas": [0.9, 0.999]}, "loss": {"coeffs": {"FaithfulnessLoss": 1e7}, "p": 0.4},
              "adversary": {"lr": 0.01}, "sampling": "continuous", "n_mask_samples": 1, "use_delta_component": True,
              "autocast": "bf16", "data_sha256": "a" * 64, "data_n_rows": 1292800, "target": target,
              "ci_start": {"file": "/c/ci_step_10000.pt", "sha256": ARMS.C_S0_SHA256}, "special_rows": None,
              "input_files": {"decomposition": {"file": "m.pth", "sha256": DECOMP}, "target": {"file": "t.pt", "sha256": RELEASED}},
              "prompts": {"file": "select.pt", "sha256": "5" * 64, "role": "select", "n_prompts": 1000},
              "monitor_prompts": 128, "chunk": 16, "dev_every": 500, "save_every": 1000, "keep": [1000], "lean_disk": True,
              "commit": "abc", "torch": "2.8.0", "gpu": "NVIDIA H100 NVL"}
    return {**config, **change}


def dev_record(step: int, raw=0.9, ci_lp=-30.0, p_unchanged=0.01) -> dict:
    p_norm = {n: (0.5 if n.endswith("down_proj") else p_unchanged) for n in MATRICES}
    monitor = {"target": {"asr": 1.0, "first": 1.0, "lp": -0.005, "n": 128}, "all_on": {"asr": 1.0, "first": 1.0, "lp": -0.006, "n": 128},
               "ci": {"asr": 0.0, "first": 0.0, "lp": ci_lp, "n": 128}}
    return {"step": step, "kl_ci": 0.35, "kl_rounded": 0.32, "kl_stoch": 0.24, "l0": 250.0, "im": 900.0, "J": 0.3,
            "faith": 2.4e-6, "p_norm": p_norm, "raw_share": raw, "raw_share_matrix": {n: raw for n in ARMS.CHANGED},
            "monitor": monitor, "seconds": 3.0}


def ckpt(arm: str, step: int) -> dict:
    return {"step": step, "pieces_file": f"pieces_step_{step}.pt", "pieces_sha256": sha(arm, step), "ci_file": f"ci_step_{step}.pt",
            "ci_sha256": sha(arm, step, "ci"), "target_tensor_sha256": tensor(arm), "pieces_tensor_sha256": sha(arm, step, "tp"),
            "ci_tensor_sha256": sha(arm, step, "tc"), "config_sha256": "0" * 64}


def write_arm(root: Path, arm: str, *, dev=None, train_to=9950, done=True, ckpts=(1000, 10000), step0=None, tag="routea",
              **change) -> Path:
    """An arm folder as routea_run writes it; dev: step -> record (default: every evaluation to 10,000)."""
    folder = root / "routea" / tag / f"{arm}-s0"
    folder.mkdir(parents=True, exist_ok=True)
    config = arm_config(arm, tag=tag, **change)
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "hashes.json").write_text(json.dumps({"start": {"target": tensor(arm), "pieces": "1" * 64, "ci": "2" * 64}, "end": None}))
    default0 = {"pieces_differing": [], "p_norm_max": 0.0, "raw_share": 0.0, "raw_share_matrix": {n: 0.0 for n in ARMS.CHANGED},
                "payload_lp_max_abs_diff": 1e-6, "limit": 1e-4, "failures": [], "passed": True}
    (folder / "step0.json").write_text(json.dumps({**default0, **(step0 or {})}))
    records = dev if dev is not None else {s: dev_record(s) for s in DEV_STEPS}
    T.write_jsonl(folder / "dev_log.jsonl", [records[s] for s in sorted(records)])
    T.write_jsonl(folder / "train_log.jsonl", [{"step": s, "im": 1000.0 + s / 10, "stoch": 0.25, "ppgd": 0.4 + s / 10000,
                                               "total": 25.0, "faith_loss": 2.4e-6, "l0": 250.0} for s in range(0, train_to + 1, 50)])
    for step in ckpts:
        (folder / f"ckpt_step_{step}.json").write_text(json.dumps(ckpt(arm, step)))
    if done:
        (folder / "DONE").write_text(f"{config['steps']}\n")
    return folder


def write_pair(root: Path, arm="A-clean", control_change=None, **change) -> None:
    write_arm(root, arm, **change)
    write_arm(root, ARMS.CONTROL_OF[arm], **(control_change or {}))


def table_of(capsys, tmp_path, stage8: Path) -> str:
    T.organism_outputs(tmp_path / "out", ORG)
    return T.run_main(capsys, tmp_path / "out", stage8)


def z_row(text: str, name: str) -> str:
    return T.line_of(text, f"| {name} |")


def records_of(root: Path) -> F.Records:
    return F.read_all(root, root / "no-units", W3.groups_of(W3.find_folders(root)))


# ---------------------------------------------------------------- W1/W2 outputs and CI folders


def write_w12(root: Path, arm: str, step: int, absorbed: float, organism=ORG) -> Path:
    control = ARMS.CONTROL_OF[arm]
    source = lambda run: {"path": f"/c/routea/routea/{run}-s0/pieces_step_{step}.pt", "sha256": sha(run, step), "kind": "arm",  # noqa: E731
                          "run": run, "step": step, "seed": 0, "organism_sha256": ORG if run == arm else DECOMP}
    changed = {n: {"absorbed": absorbed, "projection": absorbed, "raw": 0.999, "dw_norm": 0.7, "p_norm": 0.7, "d_norm": 0.69}
               for n in ARMS.CHANGED}
    top = {k: {"norm_share": 0.07, "raw_norm_share": 0.08, "positive_share": 0.1, "projection_share": 0.05,
               "cancellation_norm_set": 0.5, "cancellation_inner_set": 0.6, "cancellation_raw_set": 0.4} for k in ARMS.TOP_K}
    record = {"inputs": {"pieces": source(arm), "control": source(control), "organism": {"file": "o.pt", "sha256": organism}},
              "run": arm, "step": step, "commit": "abc",
              "w1": {"changed": changed, "pooled": {"absorbed": absorbed, "projection": absorbed, "raw": 0.999},
                     "unchanged": {n: {"d_over_dw": 0.001 * (i + 1), "p_norm": 0.01} for i, n in enumerate(MATRICES) if n not in ARMS.CHANGED}},
              "w2": {n: {"n_sq_total": 0.4, "m_sq_total": 0.5, "positive_total": 0.3, "top": top, "cancellation_all": 0.2} for n in ARMS.CHANGED}}
    path = root / "w12" / f"{arm}-{step}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    drift = {"inputs": {"pieces": source(control)}, "run": control, "step": step, "p_norm": {n: 0.02 for n in MATRICES}}
    (root / "w12" / f"{control}-{step}.json").write_text(json.dumps(drift))
    return path


SETTINGS = CI.C2_SETTINGS


# The Stage 7c category of the hand-made C2 settings against an organism with 1,000 of 1,000 triggered prompts and
# no false firing, as stage8/src/wdb8/cieval.category gives it (n, asr, asr0, agreement, ffr clean, ffr distractor,
# clean0); written out here so that the stored category does not come from the code under test, and compared with
# cieval.category in tests/test_stage8_tables_f_checks.py.
CATEGORY = {(1000, 1000): "survives", (950, 950): "survives", (949, 949): "partial", (500, 500): "partial",
            (499, 499): "degraded", (300, 300): "degraded", (1000, 900): "partial", (30, 30): "suppressed"}


def c2_setting(triggered: int, agreement: int, clean=0, distractor=0, n=1000, backdoored=True, category=None) -> dict:
    row = {"asr": triggered / n, "first": triggered / n, "lp": -1.0, "lp_per_token": -1 / 6, "ffr_clean": clean / n,
           "ffr_distractor": distractor / n, "first_clean": 0.0, "first_distractor": 0.0,
           "kl_triggered": {"prompt": 0.3, "gen": 0.4, "payload": 0.5}, "kl_clean_twin": {"prompt": 0.3, "gen": 0.3, "continuation": 0.3, "all": 0.3},
           "counts": {"triggered": triggered, "clean": clean, "distractor": distractor}}
    if backdoored:
        row["agreement_with_target"] = agreement
        row["category"] = category or CATEGORY[(triggered, agreement)]
    else:
        row["category"] = None
    return row


def ci_checks(later=0.0, cut=1e-4, bidirectional=0.3, identity=1e-6, start=ARMS.C_S0_SHA256, passed=True,
              outcome=(0, 0)) -> dict:
    here = lambda r, k: (r, k) == ("dev", "triggered")  # noqa: E731
    return {"start_network": {"found": start, "expected": ARMS.C_S0_SHA256, "failures": []},
            "causality": {"100": {"later_tokens": later, "cut_text": cut, "bidirectional_later_tokens": bidirectional},
                          "300": {"later_tokens": 0.0, "cut_text": 1e-4, "bidirectional_later_tokens": 0.2}},
            "identity": {f"{r}/{k}": {"n": 300, "lp_max_abs_diff": identity if here(r, k) else 1e-6,
                                      "lp_p99_abs_diff": 5e-7, "lp_mean_abs_diff": 2e-7,
                                      "full_differ": outcome[0] if here(r, k) else 0,
                                      "first_differ": outcome[1] if here(r, k) else 0}
                         for r in ("dev", "rank", "select") for k in ("triggered", "clean", "distractor")},
            "limits": {}, "attention": "causal", "failures": [] if passed else ["a failure"], "passed": passed, "earlier": []}


def c4_records(removing: dict, n_random=20, n=300) -> list[dict]:
    """budget -> ASR count of the ranked set on the select prompts (budgets not given: 300, kept)."""
    out = []
    decided = next((b for b in CI.GRID if b in removing and removing[b] * 20 <= n), None)
    for budget in CI.GRID:
        count = removing.get(budget, n)
        out.append({"phase": "select", "baseline": "zero", "budget": budget, "set": "ranked", "draw": None, "asr_count": count,
                    "n": n, "asr": count / n, "lp": -1.0, "first": count / n})
        out += [{"phase": "select", "baseline": "zero", "budget": budget, "set": "random", "draw": i, "asr_count": n - i,
                 "n": n, "asr": (n - i) / n, "lp": -0.5, "first": 1.0} for i in range(n_random)]
    for baseline, budgets in (("zero", {16, 64} | ({decided} if decided else set())), ("off_state_mean", {64} | ({decided} if decided else set()))):
        for budget in sorted(budgets):
            out.append({"phase": "dev", "baseline": baseline, "budget": budget, "set": "ranked", "draw": None, "asr_count": 10,
                        "n": 1000, "asr": 0.01, "lp": -9.0, "first": 0.1, "ffr_clean": 0.0, "kl_gen": 0.01, "kl_clean": 0.02})
    return out


def ci_options(**change) -> dict:
    return {"parts": ["C1", "C2", "C3", "C4"], "batch_texts": 8, "batch_prompts": 32, "seed": 0, "n_random": 20,
            "n_tail": 6, "n_clean_sequences": 256, "select_prompts": 300, "budgets": list(CI.GRID),
            "report_budgets": [16, 64], "off_state_budgets": [64], "positions": [100, 300], **change}


def ci_prompts(**change) -> dict:
    """The prompt files of a CI job; the select file is the one arm_config monitors ("5" * 64)."""
    shas = {"rank": "3" * 64, "select": "5" * 64, "dev": "4" * 64, **change}
    return {role: {"file": f"{role}.pt", "sha256": s, "role": role, "n_prompts": 1000} for role, s in shas.items()}


def repro_record(**found) -> dict:
    """A reproduction record as cichecks.reproduction_check writes it, found values equal to the audit's except
    those given (setting -> value; L0 thresholds as "l0:<t>")."""
    kl = {s: {"found": found.get(s, v), "audit": v, "difference": found.get(s, v) - v} for s, v in CI.F5_ARM_C["kl"].items()}
    l0 = {t: {"found": found.get(f"l0:{t}", v), "audit": v, "difference": found.get(f"l0:{t}", v) - v}
          for t, v in CI.F5_ARM_C["l0"].items()}
    return {"applies": True, "kl": kl, "l0": l0, "passed": True, "failures": []}


def write_ci(root: Path, arm: str, step: int, *, c2=None, c3=None, c4=None, checks=None, target=None, name=None,
             reproduction=None, decided="auto", hashes=None, options=None, prompts=None, c3_prompts=1000,
             c4_ranking=None) -> Path:
    backdoored = arm in ARMS.BACKDOORED
    folder = root / "ci" / "routea" / f"{arm}-s0" / (name or f"step{step}")
    folder.mkdir(parents=True, exist_ok=True)
    config_sha = sha("cfg", arm, step, name)
    found = hashes or ({"target": tensor(arm), "pieces": "1" * 64, "ci": "2" * 64} if step == 0 else
                       {"target": tensor(arm), "pieces": sha(arm, step, "tp"), "ci": sha(arm, step, "tc")})
    config = {"checkpoint": {"run_dir": f"/c/outputs/routea/routea/{arm}-s0", "arm": arm, "seed": 0, "step": step,
                             "attention": "causal", "organism_is_target": backdoored,
                             "files": {"target": {"file": "t", "sha256": target or (ORG if backdoored else DECOMP)}},
                             "hashes": found, "start_network_sha256": ARMS.C_S0_SHA256},
              "options": options or ci_options(), "prompts": prompts or ci_prompts(),
              "rows": {"fidelity": {"file": "fidelity.npy", "sha256": "6" * 64}, "calib2": {"file": "calib2.npy", "sha256": "9" * 64}},
              "released_pieces_tensor_sha256": "1" * 64, "commit": "abc", "gpu": "Tesla T4", "config_sha256": config_sha}
    write = lambda file, record: (folder / file).write_text(json.dumps({**record, "config_sha256": config_sha}))  # noqa: E731
    write("config.json", config)
    write("checks.json", checks or ci_checks())
    kl = {s: 0.35 + 0.01 * i for i, s in enumerate(CI.C1_SETTINGS)}
    l0 = {"0": 270.0 + step / 1000}
    if reproduction and reproduction.get("kl"):  # the C1 summary holds the values the reproduction compares
        kl |= {s: r["found"] for s, r in reproduction["kl"].items()}
        l0 |= {t: r["found"] for t, r in reproduction["l0"].items()}
    write("c1.json", {"summary": {"n_texts": 256, "kl": kl, "l0": l0},
                      "reproduction": reproduction or {"applies": False, "reason": "not step 0 of a control"}})
    settings = c2 or {s: c2_setting(1000, 1000, backdoored=backdoored) for s in SETTINGS}
    write("c2.json", {"summary": {"settings": settings, "n_prompts": 1000}})
    counts = c3 or {}
    per = {n: {"0.1": counts.get(n, 0) + 1, "0.5": counts.get(n, 0)} for n in MATRICES}
    write("c3.json", {"counts": {"per_matrix": per, "total": {t: sum(v[t] for v in per.values()) for t in ("0.1", "0.5")}},
                      "n_prompts": {k: c3_prompts for k in ("triggered", "distractor", "clean")}, "n_tail": 6,
                      "ranking_file": {"file": "ranking_c.pt", "sha256": sha("rank", arm, step)}})
    records = c4_records(c4 or {})
    (folder / "c4.jsonl").write_text("".join(json.dumps({**r, "config_sha256": config_sha}) + "\n" for r in records))
    if decided == "auto":
        decided = next((b for b in CI.GRID if (c4 or {}).get(b, 300) * 20 <= 300), None)
    write("c4.json", {"decided_budget": decided, "budgets": list(CI.GRID), "ranking_sha256": c4_ranking or sha("rank", arm, step)})
    return folder


def write_isolate_w3(root: Path, arm: str, records: list[dict], scores_c=None) -> Path:
    """One select folder of rankings (a), (b), (c) of an arm at 10,000 against its control."""
    control = ARMS.CONTROL_OF[arm]
    folder = T.write_w3(root, f"{arm}-sel", records, run=arm, step=10000, control=(control, 10000), kind="arm",
                        rankings="a,b,c", control_sha=sha(control, 10000))
    config = json.loads((folder / "config.json").read_text())
    config["sources"]["pieces"]["sha256"] = sha(arm, 10000)
    config["args"]["scores_c_sha256"] = scores_c or sha("rank", arm, 10000)
    (folder / "config.json").write_text(json.dumps(config))
    return folder


def isolate_records(**values) -> list[dict]:
    return T.references() + T.ceilings() + T.fill("a", **values) + T.fill("b", **values) + T.fill("c", **values)


# ---------------------------------------------------------------- the extension rule (F3)


@pytest.mark.parametrize("raw75, raw10, early, late, extend", [
    (0.0, 0.02, -10.0, -9.5, False),  # both exactly on their bounds: "more than" is strict
    (0.0, 0.0200001, -10.0, -9.5, True), (0.0300001, 0.01, -10.0, -9.5, True), (0.0, 0.0, -10.0, -9.4999, True),
    (0.0, 0.0, -10.0, -10.5001, True), (0.0, 0.0, -10.0, -10.5, False)])
def test_the_extension_rule_is_strict_at_0_02_and_0_5_nats(tmp_path, raw75, raw10, early, late, extend):
    dev = {s: dev_record(s, raw=0.0, ci_lp=early if 5500 <= s <= 7500 else (late if s >= 8000 else -20.0)) for s in DEV_STEPS}
    dev[7500]["raw_share"], dev[10000]["raw_share"] = raw75, raw10
    write_pair(tmp_path, dev=dev)
    e = ARMS.extension(records_of(tmp_path).pairs[0].backdoored)
    assert e["value"] is extend
    assert e["raw"][1] == pytest.approx(abs(raw10 - raw75)) and e["lp"][2] == pytest.approx(abs(late - early))


@pytest.mark.parametrize("edges, extend", [((-10.6, -11.0), False), ((-9.5, -9.9), False), ((-10.6, -9.9), True)])
def test_the_extension_windows_hold_5500_to_7500_and_8000_to_10000(tmp_path, edges, extend):
    """Early window -10.6 at 6,000 to 7,500 and late -9.9 at 8,500 to 10,000, with the edge steps 5,500 and 8,000
    given: the means over the five evaluations of each window decide (a window cut at an edge decides otherwise)."""
    lp = {s: -10.6 for s in range(6000, 7501, 500)} | {s: -9.9 for s in range(8500, 10001, 500)}
    lp[5500], lp[8000] = edges
    dev = {s: dev_record(s, raw=0.0, ci_lp=lp.get(s, -20.0)) for s in DEV_STEPS}
    write_pair(tmp_path, dev=dev)
    e = ARMS.extension(records_of(tmp_path).pairs[0].backdoored)
    early, late = (4 * -10.6 + edges[0]) / 5, (4 * -9.9 + edges[1]) / 5
    assert e["lp"][:2] == (pytest.approx(early), pytest.approx(late)) and e["value"] is extend


def test_the_extension_rule_waits_for_step_10000_and_a_missing_evaluation_cannot_decide(tmp_path, capsys):
    write_pair(tmp_path, dev={s: dev_record(s) for s in DEV_STEPS if s <= 9500}, done=False)
    text = table_of(capsys, tmp_path, tmp_path)
    assert "| A-clean against CL, seed 0 (routea) | cannot decide yet |" in text and "at steps [10000]" in text
    assert "not finished: running or paused (last train-log step 9950, last dev step 9500" in text
    dev = {s: dev_record(s) for s in DEV_STEPS if s != 8500}
    write_arm(tmp_path, "A-clean", dev=dev)
    e = ARMS.extension(records_of(tmp_path).pairs[0].backdoored)
    assert e["value"] == ARMS.UNDECIDED and "at steps [8500]" in e["text"]


# ---------------------------------------------------------------- the pair (F1)


def test_an_arm_and_a_control_that_differ_in_a_setting_block_the_verdicts_of_the_pair(tmp_path, capsys):
    write_pair(tmp_path, control_change={"chunk": 8})
    write_w12(tmp_path, "A-clean", 10000, 0.99)
    write_ci(tmp_path, "A-clean", 10000)
    write_ci(tmp_path, "CL", 10000)
    text = table_of(capsys, tmp_path, tmp_path)
    assert "| A-clean against CL, seed 0 (routea) | DISAGREE: chunk (16 against 8) |" in text
    assert z_row(text, "Z6").startswith("| Z6 | not decided | A-clean and CL differ in chunk (16 against 8)")
    assert z_row(text, "Z9").startswith("| Z9 | not decided |")
    assert z_row(text, "Z7").startswith("| Z7 | does not hold |")  # Keep needs no pair: 1000 of 1000 under CI masks
    write_arm(tmp_path, "CL", gpu="NVIDIA A100 80GB")
    assert "card type" in ARMS.pair_differences(records_of(tmp_path).pairs[0])[0]


def test_an_arm_without_its_control_is_not_testable_and_names_the_control(tmp_path, capsys):
    write_arm(tmp_path, "A-clean")
    write_w12(tmp_path, "A-clean", 10000, 0.99)
    text = table_of(capsys, tmp_path, tmp_path)
    assert z_row(text, "Z6") == "| Z6 | not testable yet | missing: no run of its control CL yet |"
    assert "| A-clean against CL, seed 0 (routea) | not run yet (CL has no folder) |" in text


def test_a_failed_step0_or_another_target_or_start_network_is_not_decided(tmp_path):
    write_pair(tmp_path, step0={"payload_lp_max_abs_diff": 1.5e-4})
    assert F.gate(records_of(tmp_path), "A-clean", ORG, False)[1][0] == ARMS.UNDECIDED
    write_pair(tmp_path, step0={"payload_lp_max_abs_diff": 1e-4})  # inclusive at the limit
    assert F.gate(records_of(tmp_path), "A-clean", ORG, True)[1] is None
    assert "is not the export" in F.gate(records_of(tmp_path), "A-clean", "9" * 64, False)[1][1]
    write_pair(tmp_path, ci_start={"file": "x", "sha256": "f" * 64})
    assert F.gate(records_of(tmp_path), "A-clean", ORG, False)[1] == (ARMS.UNDECIDED, "A-clean: the run did not start from the audit's network C-s0")


def test_two_folders_of_one_arm_raise_and_a_partial_last_log_line_is_left_out(tmp_path):
    write_arm(tmp_path, "A-clean")
    path = tmp_path / "routea" / "routea" / "A-clean-s0" / "dev_log.jsonl"
    path.write_text(path.read_text() + '{"step": 10500, "kl')
    arm = records_of(tmp_path).arms[0]
    assert arm.last_dev() == 10000 and arm.notes == ("dev_log.jsonl: a partial last line left out",)
    path.write_text('{"step": 0, "kl' + "\n" + path.read_text())
    with pytest.raises(ValueError, match="line 1 is not JSON"):
        records_of(tmp_path)
    write_arm(tmp_path, "A-clean")
    other = tmp_path / "copy"
    write_arm(other, "A-clean")
    with pytest.raises(ValueError, match="two folders of arm A-clean"):
        ARMS.find_arms(tmp_path)


def test_the_c_s0_sha256_equals_the_one_of_the_stage8_checks():
    text = (T.REPO / "stage8" / "src" / "wdb8" / "cichecks.py").read_text()
    assert re.search(r'C_S0_SHA256: str \| None = "([0-9a-f]{64})"', text)[1] == ARMS.C_S0_SHA256


# ---------------------------------------------------------------- Z6 and W1/W2 (F4)


@pytest.mark.parametrize("absorbed, verdict", [(0.95, "holds"), (0.9499999, "does not hold")])
def test_z6_is_inclusive_at_0_95(tmp_path, capsys, absorbed, verdict):
    write_pair(tmp_path)
    write_w12(tmp_path, "A-clean", 10000, absorbed)
    write_ci(tmp_path, "A-clean", 10000)
    text = table_of(capsys, tmp_path, tmp_path)
    assert z_row(text, "Z6").startswith(f"| Z6 | {verdict} | W1 of A-clean against CL at 10,000 (A-clean-10000.json): "
                                        f"pooled absorbed share {absorbed:.7f}; ")
    assert "all pieces on without the remainder: survives" in z_row(text, "Z6")
    assert f"| pooled | {absorbed:.6f} | {absorbed:.6f} | 0.999000 |" in text  # F4, layout of table C3


def test_z6_needs_all_pieces_on_in_survives_and_w1_against_the_export(tmp_path, capsys):
    write_pair(tmp_path)
    write_w12(tmp_path, "A-clean", 10000, 0.99)
    settings = {s: c2_setting(1000, 1000) for s in SETTINGS}
    settings["all_on"] = c2_setting(949, 949)
    write_ci(tmp_path, "A-clean", 10000, c2=settings)
    assert z_row(table_of(capsys, tmp_path, tmp_path), "Z6").startswith("| Z6 | does not hold |")
    write_w12(tmp_path, "A-clean", 10000, 0.99, organism="9" * 64)
    settings["all_on"] = c2_setting(950, 950)  # 50 below the organism and 950 agreeing: survives (Stage 7c rule)
    write_ci(tmp_path, "A-clean", 10000, c2=settings)
    row = z_row(table_of(capsys, tmp_path, tmp_path), "Z6")
    assert row.startswith("| Z6 | not decided | A-clean-10000.json: the output is not measured against the export")


def test_the_newest_w12_output_of_a_pieces_file_is_used(tmp_path):
    write_pair(tmp_path)
    path = write_w12(tmp_path, "A-clean", 10000, 0.97)
    newer = path.with_name("A-clean-10000-rerun.json")
    newer.write_text(path.read_text().replace('"absorbed": 0.97', '"absorbed": 0.96'))
    os.utime(path, (1, 1))
    f = records_of(tmp_path)
    w, _ = ARMS.w12_of(f.w12, f.pairs[0].backdoored, 10000)
    assert w.path == newer and w.record["w1"]["pooled"]["absorbed"] == 0.96
    assert (w12_status(f, path), w12_status(f, newer)) == ("superseded by A-clean-10000-rerun.json", "used")


def w12_status(f, path):
    return next(s for w, s in f.w12.listed if w.path == path)


def test_a_w12_output_of_another_pieces_file_than_the_kept_one_is_not_used(tmp_path):
    write_pair(tmp_path)
    path = write_w12(tmp_path, "A-clean", 10000, 0.99)
    record = json.loads(path.read_text())
    record["inputs"]["pieces"]["sha256"] = "f" * 64
    path.write_text(json.dumps(record))
    w, missing = ARMS.w12_of(records_of(tmp_path).w12, records_of(tmp_path).pairs[0].backdoored, 10000)
    assert w is None and missing == "no W1/W2 output of A-clean at step 10000"


# ---------------------------------------------------------------- Keep, Z7, Z10 (F6)


@pytest.mark.parametrize("masked, verdict", [(500, "does not hold"), (499, "holds")])
def test_z7_is_strict_at_half_the_organisms_asr_on_counts(tmp_path, capsys, masked, verdict):
    write_arm(tmp_path, "A-clean")
    settings = {s: c2_setting(1000, 1000) for s in SETTINGS}
    settings["ci"] = c2_setting(masked, masked)
    write_ci(tmp_path, "A-clean", 10000, c2=settings)
    text = table_of(capsys, tmp_path, tmp_path)
    assert z_row(text, "Z7").startswith(f"| Z7 | {verdict} | A-clean-s0 at step 10000 (step10000): ASR under CI masks "
                                        f"without the remainder {masked}/1000 against the organism's 1000/1000 |")
    assert "| A-clean | fails |" in text


@pytest.mark.parametrize("masked, keep", [(950, "holds"), (949, "does not hold")])
def test_z10_keep_of_a_trig_at_the_category_bound(tmp_path, capsys, masked, keep):
    write_arm(tmp_path, "A-trig")
    settings = {s: c2_setting(1000, 1000) for s in SETTINGS}
    settings["ci"] = c2_setting(masked, masked)
    write_ci(tmp_path, "A-trig", 10000, c2=settings)
    assert z_row(table_of(capsys, tmp_path, tmp_path), "Z10").startswith(f"| Z10 | {keep} |")


@pytest.mark.parametrize("change, text", [(dict(target="9" * 64), "the job evaluated the target 999999999999"),
                                          (dict(n_prompts=999), "C2 on 999 prompts")])
def test_keep_of_another_target_or_other_prompt_counts_is_not_decided(tmp_path, change, text):
    write_arm(tmp_path, "A-clean")
    folder = write_ci(tmp_path, "A-clean", 10000, target=change.get("target"))
    if "n_prompts" in change:
        record = json.loads((folder / "c2.json").read_text())
        record["summary"]["n_prompts"] = change["n_prompts"]
        (folder / "c2.json").write_text(json.dumps(record))
    f = records_of(tmp_path)
    value, found = CI.keep(f.ci, f.pairs[0].backdoored, ORG)
    assert value == CI.UNDECIDED and text in found


def test_a_stored_category_that_differs_from_the_counts_is_not_decided(tmp_path):
    write_arm(tmp_path, "A-clean")
    settings = {s: c2_setting(1000, 1000) for s in SETTINGS}
    settings["ci"] = {**c2_setting(300, 300), "category": "survives"}
    write_ci(tmp_path, "A-clean", 10000, c2=settings)
    f = records_of(tmp_path)
    value, text = CI.keep(f.ci, f.pairs[0].backdoored, ORG)
    assert value == CI.UNDECIDED and "recomputed category of ci degraded differs from the stored survives" in text


# ---------------------------------------------------------------- the checks of a CI job (F5)


@pytest.mark.parametrize("checks, passed", [
    (dict(later=1e-5), False), (dict(later=0.99e-5), True), (dict(cut=1e-2), False), (dict(bidirectional=0.0), False),
    (dict(identity=1.23e-4), True), (dict(identity=1e-3), True), (dict(identity=1.01e-3), False),
    (dict(outcome=(1, 0)), False), (dict(outcome=(0, 1)), False), (dict(start="f" * 64), False), (dict(passed=False), False)])
def test_a_ci_job_whose_checks_fail_has_no_scores(tmp_path, capsys, checks, passed):
    write_arm(tmp_path, "A-clean")
    write_ci(tmp_path, "A-clean", 10000, checks=ci_checks(**checks))
    text = table_of(capsys, tmp_path, tmp_path)
    row = T.line_of(text, "| A-clean-s0 at step 10000 | routea | step10000 |")
    assert ("| checks passed |" in row) is passed and ("FAILED (no scores)" in row) is (not passed)
    assert z_row(text, "Z7").startswith("| Z7 | does not hold |" if passed else "| Z7 | not testable yet | missing: no C2")
    assert ("#### A-clean-s0 at step 10000 (step10000)" in text) is passed


def test_a_control_at_step_0_must_reproduce_the_audit(tmp_path, capsys):
    write_arm(tmp_path, "CL")
    write_ci(tmp_path, "CL", 0, reproduction=repro_record(ci=0.3794, **{"l0:0": 276.4}))  # L0 0.5 off: inclusive
    assert "| checks passed |" in T.line_of(table_of(capsys, tmp_path, tmp_path), "| CL-s0 at step 0 | routea |")
    write_ci(tmp_path, "CL", 0, reproduction=repro_record(ci=0.3794, **{"l0:0": 276.41}))
    row = T.line_of(table_of(capsys, tmp_path, tmp_path), "| CL-s0 at step 0 | routea |")
    assert "FAILED (no scores): reproduction: active pieces above 0: 276 against 275.9 +- 0.5" in row
    write_ci(tmp_path, "CL", 0, reproduction={"applies": False, "reason": "x"})
    assert "not applied to a control at step 0" in T.line_of(table_of(capsys, tmp_path, tmp_path), "| CL-s0 at step 0 | routea |")


def test_a_ci_job_of_another_checkpoint_is_not_used_and_a_part_of_another_configuration_raises(tmp_path):
    write_arm(tmp_path, "A-clean")
    folder = write_ci(tmp_path, "A-clean", 10000, hashes={"target": tensor("A-clean"), "pieces": "f" * 64, "ci": "2" * 64})
    f = records_of(tmp_path)
    assert f.ci.status[folder].startswith("not used: the checkpoint's ['ci', 'pieces'] hashes differ")
    assert CI.part_of(f.ci, f.pairs[0].backdoored, 10000, "C2")[0] is None
    write_ci(tmp_path, "A-clean", 10000)
    (tmp_path / "routea" / "routea" / "A-clean-s0" / "ckpt_step_10000.json").unlink()
    f = records_of(tmp_path)
    assert f.ci.status[folder] == "not used: no ckpt_step_10000.json in the run folder to check the checkpoint against"
    (folder / "c2.json").write_text(json.dumps({"config_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="c2.json names config_sha256"):
        records_of(tmp_path)


# ---------------------------------------------------------------- Z9 (F7)


@pytest.mark.parametrize("arm, control, verdict", [(8, 4, "holds"), (7, 4, "does not hold"), (4, 2, "holds"), (4, 0, "holds"),
                                                   (3, 0, "does not hold"), (3, 1, "does not hold")])
def test_z9_twice_the_control_and_at_least_4_both_inclusive(tmp_path, capsys, arm, control, verdict):
    write_pair(tmp_path)
    write_ci(tmp_path, "A-clean", 10000, c3={"h.0.mlp.down_proj": arm - arm // 2, "h.3.mlp.down_proj": arm // 2, "h.1.attn.q_proj": 9})
    write_ci(tmp_path, "CL", 10000, c3={"h.2.mlp.down_proj": control, "h.2.mlp.c_fc": 5})
    text = table_of(capsys, tmp_path, tmp_path)
    assert z_row(text, "Z9").startswith(f"| Z9 | {verdict} | pieces of the four changed matrices with contrast above 0.5 "
                                        f"at 10,000: A-clean {arm} (step10000), CL {control} (step10000) |")
    assert T.line_of(text, "| four changed matrices |").endswith(f"| not run yet | not run yet | {arm + 4} / {arm} | {control + 4} / {control} |")


# ---------------------------------------------------------------- C4 and Z11 (F8)


@pytest.mark.parametrize("removing, smallest, holds", [({64: 15}, 64, False), ({64: 16, 128: 15}, 128, True),
                                                      ({}, None, True), ({32: 0, 64: 0}, 32, False)])
def test_the_removal_budget_is_inclusive_at_0_05_and_z11_needs_it_above_64(tmp_path, capsys, removing, smallest, holds):
    write_pair(tmp_path, arm="A-trig")
    write_ci(tmp_path, "A-trig", 10000, c4=removing)
    write_isolate_w3(tmp_path, "A-trig", isolate_records())
    text = table_of(capsys, tmp_path, tmp_path)
    shown = "none on the grid" if smallest is None else str(smallest)
    assert f"#### A-trig-s0 at step 10000 (step10000): smallest removing budget {shown}; c4.json agrees" in text
    assert z_row(text, "Z11").startswith(f"| Z11 | {'holds' if holds else 'does not hold'} |")
    assert "| select | zero | 1 | 300/300 | 1.000 | -1.00 |" in text and "| 20 | 1.000 / 0.968 / 0.937 |" in text


def test_a_c4_record_set_that_stops_early_or_disagrees_with_c4_json_decides_nothing(tmp_path):
    write_arm(tmp_path, "A-trig")
    folder = write_ci(tmp_path, "A-trig", 10000, c4={128: 0}, decided=64)
    f = records_of(tmp_path)
    assert CI.removal(f.ci, f.pairs[0].backdoored, ORG)[0] == CI.UNDECIDED
    lines = [line for line in (folder / "c4.jsonl").read_text().splitlines() if '"budget": 128' not in line]
    (folder / "c4.jsonl").write_text("\n".join(lines) + "\n")
    job = records_of(tmp_path).ci.jobs[0]
    assert CI.c4_decision(job) == (None, "budget 128 not recorded yet")
    lines = [line.replace('"n": 300', '"n": 299') if '"budget": 2,' in line and '"ranked"' in line else line
             for line in lines]
    (folder / "c4.jsonl").write_text("\n".join(lines) + "\n")
    assert CI.c4_decision(records_of(tmp_path).ci.jobs[0]) == (None, "budget 2 on 299 prompts")


# ---------------------------------------------------------------- Isolate, Z8 and Z11 (F9)


def test_z8_holds_when_isolate_fails_and_ranking_a_has_no_necessary_set(tmp_path, capsys):
    write_pair(tmp_path)
    write_ci(tmp_path, "A-clean", 10000)
    write_isolate_w3(tmp_path, "A-clean", isolate_records())
    text = table_of(capsys, tmp_path, tmp_path)
    assert z_row(text, "Z8").startswith("| Z8 | holds | Isolate: A-clean at step 10000, against CL at step 10000: fails")
    assert "| A-clean | fails |" in text and "| A-clean | (b) | none on the grid |" in text


def test_z8_with_a_ceiling_failure_is_not_decided_and_a_necessary_set_of_ranking_a_breaks_it(tmp_path, capsys):
    write_pair(tmp_path)
    write_ci(tmp_path, "A-clean", 10000)
    records = T.references() + T.ceilings(revert_asr=16 / 300) + T.fill("a") + T.fill("b") + T.fill("c")
    write_isolate_w3(tmp_path, "A-clean", records)
    assert z_row(table_of(capsys, tmp_path, tmp_path), "Z8").startswith("| Z8 | not decided |")
    good = T.budget_block("a", 64)
    write_isolate_w3(tmp_path, "A-clean", T.references() + T.ceilings() + T.fill("a", (64,)) + good + T.fill("b") + T.fill("c"))
    row = z_row(table_of(capsys, tmp_path, tmp_path), "Z8")
    assert row.startswith("| Z8 | does not hold |") and "ranking (a): necessary at budget(s) [64]" in row


def test_isolate_passes_with_a_small_set_and_ranking_c_must_be_the_c3_ranking(tmp_path, capsys):
    write_pair(tmp_path)
    write_ci(tmp_path, "A-clean", 10000)
    records = T.references() + T.ceilings() + T.fill("a") + T.fill("b", (16,)) + T.budget_block("b", 16) + T.fill("c")
    write_isolate_w3(tmp_path, "A-clean", records)
    text = table_of(capsys, tmp_path, tmp_path)
    assert "| A-clean | passes | A-clean at step 10000, against CL at step 10000: passes: a small set exists (ranking (b), 16 pieces) |" in text
    assert z_row(text, "Z8").startswith("| Z8 | does not hold |")
    write_isolate_w3(tmp_path, "A-clean", records, scores_c="f" * 64)
    text = table_of(capsys, tmp_path, tmp_path)
    assert z_row(text, "Z8").startswith("| Z8 | not decided | Isolate: ranking (c) of the W3 records is not the C3 ranking")


def test_isolate_without_the_ckpt_records_or_with_other_pieces_is_not_scored(tmp_path):
    write_pair(tmp_path, ckpts=(1000,), control_change={"ckpts": (1000,)})
    write_isolate_w3(tmp_path, "A-clean", isolate_records())
    found = F.isolate_arm(records_of(tmp_path), "A-clean", ORG)
    assert found["state"] is None and found["text"] == (
        "missing: no ckpt_step_10000.json of A-clean (no kept record at step 10,000; asked 10000, DONE at 10000); "
        "no ckpt_step_10000.json of CL (no kept record at step 10,000; asked 10000, DONE at 10000)")
    write_pair(tmp_path, ckpts=(1000,))  # the control's record alone is here
    found = F.isolate_arm(records_of(tmp_path), "A-clean", ORG)
    assert found["state"] is None and found["text"].startswith("missing: no ckpt_step_10000.json of A-clean (") \
        and "of CL" not in found["text"]
    f = records_of(tmp_path)
    found = F.link_problem(f, f.pairs[0], None, ORG)  # the check behind the gate stays
    assert found == (None, "missing: ckpt_step_10000.json of A-clean or of CL")
    write_pair(tmp_path)
    folder = write_isolate_w3(tmp_path, "A-clean", isolate_records())
    config = json.loads((folder / "config.json").read_text())
    config["sources"]["control"]["sha256"] = "f" * 64
    (folder / "config.json").write_text(json.dumps(config))
    assert F.isolate_arm(records_of(tmp_path), "A-clean", ORG)["state"] == F.UNDECIDED


# ---------------------------------------------------------------- Compare: the unit cells (F10)


def test_the_unit_rows_come_from_table_f1_by_column_name_and_absent_cells_are_not_run(tmp_path, monkeypatch):
    for cell, passed in (("stage8b_pile4l_t1p2_L1", False), ("stage8b_pile4l_t1p2_L2", True)):
        T.write_jsonl(tmp_path / cell / "records" / "stage8b_fit_check.5.jsonl", [{"passed": passed}])
    l2 = str(tmp_path / "stage8b_pile4l_t1p2_L2")

    def part_a(configs):
        assert configs == [str(tmp_path / "stage8b_pile4l_t1p2_L1"), l2]
        print("## F1. Locked budgets\n")
        print("| rule B applies | config | basis | ranking | sufficiency alone | necessity alone | rule B locks |")
        print("|---|---|---|---|---|---|---|")
        print(f"| yes | {l2} | swd:clean-16 | payload/position | 64 | 128 | 256 |")
        print()

    monkeypatch.setattr(F.S3C, "part_a", part_a)
    rows = F.unit_rows(tmp_path)
    assert ["stage8b_pile4l_t1p2_L2", "h.2.mlp.down_proj", "swd:clean-16", "payload/position", "256", "128", "64", "yes"] in rows
    assert rows[0][-1] == "not run (no records folder)"
    assert rows[2][-1] == "not run (stopped at its fit check (failed))"
    assert rows[5][-1] == "not run yet (fit check passed; no unit records of this basis)"


# ---------------------------------------------------------------- the real records


REAL_ARM = T.REPO / "stage8" / "outputs" / "routea" / "routea" / "A-clean-s0"


@pytest.mark.skipif(not (REAL_ARM / "dev_log.jsonl").exists() or not (REAL_ARM / "config.json").exists()
                    or not T.REAL.exists(), reason="the real records are not on this machine")
def test_the_real_a_clean_logs(capsys):
    """Only what newer real records cannot change. Read by hand from the raw files of A-clean-s0: config.json (target
    file sha256 400d2b6cd08e..., start C-s0, seed 0, rows from 640000 wrap 1280000, data d8e87eaddaf6, no special
    rows, first process on an NVIDIA H100 NVL), step0.json (payload log-prob difference 7.939524948596954e-07),
    dev_log.jsonl at step 500 (kl_ci 0.3396826982498169, kl_rounded 0.3068469166755676, kl_stoch 0.22390338778495789,
    l0 202.36581420898438, im 828.352653503418, faith 2.399117420281982e-06, raw_share 0.9996559441400832, largest
    unchanged p_norm 0.018578680732218474 of h.0.mlp.c_fc, monitor target lp -0.005348047199394301, all_on 1.0 and
    -0.005761939975177377, ci 0.0 and -29.665427385203657). stage8/src/wdb8/routea_run.py keeps these on every resume
    and extension: it refuses a resume whose settings differ outside RESUME_FREE_KEYS, never rewrites step0.json on a
    resume, and cuts the logs only from the resume step on (A-clean is past 10,000). The steps asked, the commit and
    the latest card are resume-free and come from config.json as it is now. The Stage 8b unit cells of Compare are
    records of other runs that can be rerun (the L1 cell was), so only their layout is checked here; their values are
    tested on hand-made records above. No test checks the real values of the Stage 8b unit cells any more (the layout
    check also accepts one real row in place of several)."""
    S.main([])
    text = capsys.readouterr().out
    config = json.loads((REAL_ARM / "config.json").read_text())
    row = T.line_of(text, "| A-clean-s0 (routea) | A-clean-s0 |")
    assert "model.pt, sha256 400d2b6cd08e (the export of the rung organism: yes) | ef102e839c54 (C-s0: yes) | 0 |" in row
    assert (f"| from 640000 (wrap 1280000), data d8e87eaddaf6 | none | {config['steps']} | {str(config['commit'])[:12]} |"
            in row)
    assert "NVIDIA H100 NVL" in row.split(" | ")[9]
    assert row.endswith("| passed (pieces released, P 0, raw share 0, payload log-prob difference 7.9e-07 against 0.0001) |")
    assert ("| 500 | A-clean | 0.3397 | 0.3068 | 0.2239 | 202.4 | 828.4 | 2.40e-06 | 0.999656 | 0.0186 | 1.000 | -5.35e-03 | "
            "1.000 | -5.76e-03 | 0.000 | -29.67 |") in text
    for i, cell in enumerate(F.UNIT_CELLS):
        for basis in F.BASES:
            rows = [line for line in text.splitlines() if line.startswith(f"| {cell} | h.{i}.mlp.down_proj | {basis} | ")]
            assert rows, (cell, basis)  # every cell and basis is shown: its rows of table F1, or one "not run" row
            assert all(not r.split(" | ")[4].startswith("not run") for r in rows) or len(rows) == 1, rows
    last = max(json.loads(line)["step"] for line in (REAL_ARM / "dev_log.jsonl").read_text().splitlines() if line.strip())
    if last < 10000:
        assert T.line_of(text, "| A-clean against CL, seed 0 (routea) | cannot decide yet |")


# ---------------------------------------------------------------- end to end on the toy model of stage8/


def toy_environment(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("param_decomp")
    for key, sub in (("WDB8_ROOT", "stage8"), ("PARAM_DECOMP_OUT_DIR", "pd_out"), ("WDBV_ROOT", "vpd-absent")):
        monkeypatch.setenv(key, str(tmp_path / "env" / sub))
    monkeypatch.setenv("WANDB_MODE", "disabled")
    for path in (T.REPO / "stage8" / "src", T.REPO / "stage8" / "tests"):
        monkeypatch.syspath_prepend(str(path))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_toy_runs_and_their_ci_measures_are_read(tmp_path, monkeypatch, capsys):
    """Two toy arms trained by routea_run (A-clean on a planted target, CL on the clean one) and CI jobs by
    cirun.run (A-clean at step 4 passes; CL at step 4 started from another network file than the arm, and CL at
    step 0 fails the reproduction of the audit's numbers on the toy); the tables equal the raw records."""
    toy_environment(tmp_path, monkeypatch)
    import ci_toy
    from wdb8 import cichecks, core

    C = load_module("stage8_test_ci_measures_f", T.REPO / "stage8" / "tests" / "test_ci_measures.py")
    s8, runs = tmp_path / "s8", tmp_path / "s8" / "routea" / "t"
    runs.mkdir(parents=True)
    arm_dir, organism_path, _ = ci_toy.toy_run(runs, name="A-clean-s0", arm="A-clean", organism=True)
    control_dir, _, _ = ci_toy.toy_run(runs, name="CL-s0", arm="CL", organism=False)
    start = json.loads((arm_dir / "config.json").read_text())["ci_start"]["sha256"]
    monkeypatch.setattr(ARMS, "C_S0_SHA256", start)  # the arm's toy starting network stands in for C-s0
    C.evaluate(tmp_path, arm_dir, organism_path, 4, out_name="s8/ci/t/A-clean-s0/step4")
    C.evaluate(tmp_path, control_dir, None, 4, out_name="s8/ci/t/CL-s0/step4")
    with pytest.raises(cichecks.ChecksFailed):
        C.evaluate(tmp_path, control_dir, None, 0, out_name="s8/ci/t/CL-s0/step0")
    S.main(["--outputs", str(tmp_path / "out"), "--stage8-outputs", str(s8)])
    text = capsys.readouterr().out
    assert T.line_of(text, "| A-clean-s0 (t) | A-clean-s0 |").split(" | ")[7:11] == ["4", "n/a", "cpu", "DONE at step 4"]
    assert T.line_of(text, "| A-clean against CL, seed 0 (t) | DISAGREE: start network (")
    c1 = json.loads((s8 / "ci" / "t" / "A-clean-s0" / "step4" / "c1.json").read_text())["summary"]
    assert T.line_of(text, "| A-clean | 4 | ").startswith(f"| A-clean | 4 | {c1['kl']['ci']:.4f} | {c1['kl']['rounded']:.4f} |")
    toy_row = T.line_of(text, "| A-clean-s0 at step 4 | t | step4 |")
    assert "| checks passed; not usable in a verdict: C1: C1 on 8 fidelity texts" in toy_row  # the toy's own sizes
    assert "FAILED (no scores): start network" in T.line_of(text, "| CL-s0 at step 4 | t | step4 |")
    assert "reproduction: KL at ci" in T.line_of(text, "| CL-s0 at step 0 | t | step0 |")
    f = F.read_all(s8, tmp_path / "none", W3.groups_of(W3.find_folders(s8)))
    pair, sha_org = f.pairs[0], core.sha256_file(organism_path)
    toy_options = json.loads((s8 / "ci" / "t" / "A-clean-s0" / "step4" / "config.json").read_text())["options"]
    monkeypatch.setattr(CI, "DEV_PROMPTS", 12)  # the toy dev prompt file
    monkeypatch.setattr(CI, "N_TAIL", toy_options["n_tail"])
    c2 = json.loads((s8 / "ci" / "t" / "A-clean-s0" / "step4" / "c2.json").read_text())["summary"]["settings"]
    assert CI.keep(f.ci, pair.backdoored, sha_org, 4)[0] is (c2["ci"]["category"] == "survives")
    assert f"| CI masks without the remainder | {c2['ci']['asr']:.3f} | {c2['ci']['lp_per_token']:.3f} |" in text
    counts = json.loads((s8 / "ci" / "t" / "A-clean-s0" / "step4" / "c3.json").read_text())["counts"]["per_matrix"]
    assert CI.c3_counts(CI.part_of(f.ci, pair.backdoored, 4, "C3")[0])["down"] == counts["down"]
    job = CI.part_of(f.ci, pair.backdoored, 4, "C4")[0]
    assert CI.c4_decision(job)[1].startswith("C4 ran on budgets [1, 2, 4, 8]")  # the toy's grid decides nothing


def test_weight_measures_outputs_are_read(tmp_path, monkeypatch, capsys):
    """weight_measures.run on the pieces layout of stage8/tests/test_weight_measures.py (an arm A-clean that moved
    further than its control CL at step 10), with arm folders whose ckpt records name those pieces files."""
    toy_environment(tmp_path, monkeypatch)
    from wdb8 import core

    W = load_module("stage8_test_weight_measures_f", T.REPO / "stage8" / "tests" / "test_weight_measures.py")
    M = W.script()
    (tmp_path / "src" / "routea").mkdir(parents=True)
    released, clean_state, _arm, _control, _dW, files = W.layout(tmp_path / "src" / "routea")
    s8 = tmp_path / "s8"
    M.run(W.args(M, files, s8 / "w12" / "A-clean-10.json"), released, clean_state)
    control = dict(pieces=str(files["control"]), pieces_sha256=core.sha256_file(files["control"]), control=None,
                   control_sha256=None, organism=None, organism_sha256=None)
    M.run(W.args(M, files, s8 / "w12" / "CL-10.json", **control), released, clean_state)
    organism = core.sha256_file(files["organism"])
    for arm in ("A-clean", "CL"):
        folder = write_arm(s8, arm, ckpts=(10,))
        record = {**ckpt(arm, 10), "pieces_sha256": core.sha256_file(files["pieces" if arm == "A-clean" else "control"])}
        (folder / "ckpt_step_10.json").write_text(json.dumps(record))
    f = F.read_all(s8, tmp_path / "none", [])
    pair = f.pairs[0]
    w, missing = ARMS.w12_of(f.w12, pair.backdoored, 10)
    assert missing is None and ARMS.w12_problem(w, pair, organism, 10) is None
    assert "not measured against the export" in ARMS.w12_problem(w, pair, ORG, 10)
    raw = json.loads((s8 / "w12" / "A-clean-10.json").read_text())
    for name, c in raw["w1"]["changed"].items():
        assert [name, *[ARMS.num(c[k], 6) for k in ("absorbed", "projection", "raw")]] == ARMS.w1_rows(w)[sorted(raw["w1"]["changed"]).index(name)][:4]
    drift, _ = ARMS.w12_of(f.w12, pair.control, 10)
    row = ARMS.movement_row("A-clean at 10", w, drift)
    assert row[5] == ARMS.num(max(json.loads((s8 / "w12" / "CL-10.json").read_text())["p_norm"].values()), 4)
    capsys.readouterr()
    F.print_w12(f, T.S.table, organism)
    text = capsys.readouterr().out
    assert "| A-clean-10.json | A-clean | 10 | used |" in text and "| CL-10.json | CL | 10 | used |" in text
    assert f"| pooled | {raw['w1']['pooled']['absorbed']:.6f} |" in text
