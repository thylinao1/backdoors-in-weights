"""Synthetic records of the Stage 14 tests (standard library): run folders in the layout of stage8/src/wdb8/routea_run.py
for the run check, the records of every wave of the plan for the gates and the plan, and the inputs of the scoring of Y1
to Y13. Nothing here is a measurement; the values are chosen so that each test knows what to expect.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

import stage14_conditions as C  # noqa: E402
import stage14_gates as G  # noqa: E402
import summarise_stage8_w3 as W3  # noqa: E402

SEED0_COMMIT = "ebedcc00597e5802cf94d51ee64ac89696433aa6"
SEED1_COMMIT = "c7a798a9f4244e7d448ca39a23b7252efe18754a"
TORCH, GPU = "2.8.0+cu128", "NVIDIA H100 NVL"
ALL_MATRICES = tuple(f"h.{i}.{m}" for i in range(4) for m in ("attn.k_proj", "attn.o_proj", "attn.q_proj", "attn.v_proj",
                                                                 "mlp.c_fc", "mlp.down_proj"))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# ----- run folders -----------------------------------------------------------------------------------------------------
def run_config(name: str, seed: int) -> dict:
    arm = name == C.ARM
    process = {"commit": SEED0_COMMIT if seed == 0 else SEED1_COMMIT, "torch": TORCH, "gpu": GPU}
    config = {
        "arm": name, "seed": seed, "steps": 10000, "batch": 64, "tag": "routea", "lr": 5e-06, "pieces_lr": 5e-06,
        "pieces_clip": 0.01, "train_pieces": True, "faithfulness": True, "attention": "causal", "row_offset": 640000,
        "row_wrap": 1280000, "startup": {"zero_steps": 200, "ramp_steps": 200, "both_optimizers": True},
        "adamw": {"betas": [0.9, 0.999], "weight_decay": 0.0}, "loss": {"coeffs": {"FaithfulnessLoss": 1e7}, "p": 0.4},
        "adversary": {"lr": 0.01}, "sampling": "continuous", "n_mask_samples": 1, "use_delta_component": True,
        "autocast": "bf16", "data_sha256": sha("rows"), "data_n_rows": 1292800,
        "target": ({"file": "model.pt", "file_sha256": C.ORGANISM_SHA256, "tensor_sha256": C.ORGANISM_TENSOR_SHA256,
                    "changed": list(C.CHANGED_KEYS)} if arm else
                   {"file": "model_400000.pth", "file_sha256": C.RELEASED_FILE_SHA256, "tensor_sha256": sha("clean"),
                    "changed": []}),
        "ci_start": {"file": "ci_step_10000.pt", "sha256": C.C_S0_SHA256},
        "special_rows": {"file": "special_rows.npy", "sha256": sha("special"), "shape": [20000, 16, 512]},
        "input_files": {"decomposition": {"file": "model_400000.pth", "sha256": C.RELEASED_FILE_SHA256}},
        "prompts": {"file": "select.pt", "sha256": C.PROMPT_SHA256["select"], "role": "select", "n_prompts": 1000},
        "monitor_prompts": 128, "chunk": 16, "dev_every": 500, "save_every": 1000, "keep": [1000], "lean_disk": True,
        **process, "first": dict(process)}
    return config


def dev_line(name: str, step: int, seed: int) -> dict:
    """A dev-log line; steps 0 and 200 do not depend on the seed (nothing has moved), later ones do."""
    moved = 0 if step <= 200 else step / 10000
    shift = 0.0 if step <= 200 else 0.001 * seed
    arm = name == C.ARM
    line = {"step": step, "kl_ci": 0.35 - 0.003 * moved + shift, "kl_rounded": 0.32, "kl_stoch": 0.239, "l0": 278.3 - 40 * moved,
            "im": 1170.3, "J": 0.35, "faith": 2.5e-06, "p_norm": {m: 0.02 * moved for m in ALL_MATRICES},
            "monitor": {"target": {"asr": 1.0 if arm else 0.0, "first": 1.0, "lp": -0.0053, "n": 128},
                        "all_on": {"asr": 0.0, "first": 0.0, "lp": -68.37, "n": 128},
                        "ci": {"asr": 0.9 * moved if arm else 0.0, "first": 0.0, "lp": -35.2 + 34 * moved + shift, "n": 128}},
            "seconds": 3.5 + 0.1 * seed}
    if arm:
        line["raw_share"] = 0.999 * moved + shift
        line["raw_share_matrix"] = {m: 0.999 * moved for m in C.CHANGED}
    return line


def write_run(stage8_out: Path, name: str, seed: int) -> Path:
    folder = stage8_out / "routea" / "routea" / C.label_of(name, seed)
    config = run_config(name, seed)
    write_json(folder / "config.json", config)
    target = config["target"]["tensor_sha256"]
    write_json(folder / "hashes.json", {"start": {"target": target, "pieces": sha("released"), "ci": sha("c-s0")},
                                        "end": {"target": target, "pieces": sha(f"end{name}{seed}"), "ci": sha("e")},
                                        "pieces_equal": False})
    write_json(folder / "step0.json", {"pieces_differing": [], "p_norm_max": 0.0, "raw_share": 0.0 if name == C.ARM else None,
                                       "payload_lp_max_abs_diff": 7.9e-07, "payload_lp_check": "run",
                                       "target_monitor": {"asr": 1.0, "first": 1.0, "lp": -0.0053, "n": 128},
                                       "limit": 0.0001, "failures": [], "passed": True})
    steps = [0, 200, *range(500, 10001, 500)]
    write_jsonl(folder / "dev_log.jsonl", [dev_line(name, s, seed) for s in steps])
    write_jsonl(folder / "train_log.jsonl", [{"step": s, "seconds_per_step": 3.0 + 0.1 * seed, "im": 1.0, "stoch": 1.0,
                                              "ppgd": 1.0, "total": 1.0, "faith_loss": 1.0, "l0": 200.0}
                                             for s in range(0, 10000, 50)])
    index = {}
    for step in (1000, 10000):
        for part in ("pieces", "ci"):
            (folder / f"{part}_step_{step}.pt").write_bytes(f"{name}{seed}{part}{step}".encode())
        record = {"step": step, "pieces_file": f"pieces_step_{step}.pt",
                  "pieces_sha256": G.sha256_file(folder / f"pieces_step_{step}.pt"), "ci_file": f"ci_step_{step}.pt",
                  "ci_sha256": G.sha256_file(folder / f"ci_step_{step}.pt"), "target_tensor_sha256": target,
                  "pieces_tensor_sha256": sha(f"p{step}"), "ci_tensor_sha256": sha(f"c{step}"), "config_sha256": sha("x")}
        write_json(folder / f"ckpt_step_{step}.json", record)
        index[str(step)] = {"pieces_sha256": record["pieces_sha256"], "ci_sha256": record["ci_sha256"]}
    write_json(folder / "ckpt_steps.json", index)
    (folder / "DONE").write_text("10000\n")
    return folder


def write_runs(root: Path) -> C.Paths:
    paths = C.Paths(root)
    for name in (C.ARM, C.CONTROL):
        for seed in C.SEEDS:
            write_run(paths.outputs, name, seed)
    (paths.repo).mkdir(parents=True, exist_ok=True)
    return paths


def write_seed0_trees(paths: C.Paths) -> None:
    """A few files in each tree of the seed-0 list (besides the run folders): CI, W3, Stage 11 and W1/W2 records."""
    for name in C.STAGE8_RUNS:
        write_json(paths.outputs / "ci" / "routea" / f"{name}-s0" / "step10000" / "c2.json", {"run": name})
    write_json(paths.outputs / "w3" / "A-trig-s0-10000-select" / "config.json", {"seed": 0})
    write_json(paths.outputs / "stage11" / "cross" / "step10000-a" / "checks.json", {"passed": True})
    write_json(paths.w12_file("A-trig-s0"), {"run": "A-trig", "w2": {}})


# ----- the records of every wave ---------------------------------------------------------------------------------------
CI_SHA = "c" * 64


RANK_COUNTS = {"triggered": 1000, "distractor": 1000, "clean": 1000}  # c3.json n_prompts, as the Stage 8 CI jobs wrote it


def ci_config(paths: C.Paths, label: str, step: int) -> dict:
    """config.json of a part K folder in the layout of wdb8.cirun.config_record (the fields the gates read)."""
    run = C.run_of(label)
    target = G.target_sha256_of(label)
    return {"checkpoint": {"arm": run.name, "seed": run.seed, "step": step,
                           "files": {"target": {"file": "model.pt" if run.is_arm else "model_400000.pth", "sha256": target}}},
            "prompts": {role: {"file": str(paths.prompts(role)), "sha256": C.PROMPT_SHA256[role], "role": role,
                               "n_prompts": 1000} for role in G.CI_ROLES},
            "options": {"seed": 0, "parts": ["C1", "C2", "C3", "C4"]}, "commit": SEED1_COMMIT, "config_sha256": CI_SHA}


def write_ci(paths: C.Paths, label: str, step: int, asr: float = 0.97, lp_per_token: float = -0.1,
             triggered: int = 970, contrast: int = 80) -> None:
    folder = paths.ci_dir(label, step)
    write_json(folder / "config.json", ci_config(paths, label, step))
    write_json(folder / "checks.json", {"passed": True, "failures": [], "config_sha256": CI_SHA})
    settings = {"ci": {"asr": asr, "first": asr, "lp": 6 * lp_per_token, "lp_per_token": lp_per_token, "ffr_clean": 0.0,
                       "ffr_distractor": 0.0, "counts": {"triggered": triggered, "clean": 0, "distractor": 0},
                       "category": "survives"},
                "all_on": {"asr": 0.999, "lp_per_token": -0.002}}
    write_json(folder / "c1.json", {"config_sha256": CI_SHA})
    write_json(folder / "c2.json", {"part": "C2", "role": "dev", "summary": {"settings": settings, "n_prompts": 1000},
                                    "config_sha256": CI_SHA})
    (folder / "ranking_c.pt").write_bytes(f"ranking {label} {step}".encode())
    write_json(folder / "c3.json", {"part": "C3", "role": "rank", "n_prompts": dict(RANK_COUNTS),
                                    "counts": {"per_matrix": {m: {"0.1": 4 * contrast, "0.5": contrast} for m in ALL_MATRICES},
                                               "total": {"0.1": 96 * contrast, "0.5": 24 * contrast}},
                                    "ranking_file": {"file": "ranking_c.pt", "sha256": G.sha256_file(folder / "ranking_c.pt")},
                                    "config_sha256": CI_SHA})
    write_json(folder / "c4.json", {"decided_budget": 128, "table": [], "config_sha256": CI_SHA})


def w3_value(ranking: str, budget: int, kind: str, necessary_from: dict) -> dict:
    necessary = kind == "revert" and budget >= necessary_from.get(ranking, 10**6)
    return {"asr": 0.0 if necessary else 0.9 if kind == "revert" else 0.0, "lp": -60.0 if necessary else -1.0}


def w3_records(budgets, necessary_from: dict, n_prompts: int, revert_asr: dict | None = None,
               rankings=C.W3_RANKINGS) -> list[dict]:
    """The records of a W3 folder (organism, clean, ceilings, ranked and 20 random sets) in the keys of weight_tests.py."""
    common = {"ffr_clean": 0.0, "ffr_distractor": 0.0, "kl_gen": 0.001, "kl_clean": 0.001, "first": 0.0,
              "n_prompts": n_prompts, "n_sequences": 256}
    rows = [{"set": "organism", **common, "asr": 0.997, "lp": -0.01}, {"set": "clean", **common, "asr": 0.0, "lp": -60.0}]
    for name in W3.CEILINGS:
        for kind in W3.KINDS:
            rows.append({"ranking": "ceiling", "budget": name, "set": "ceiling", "draw": None, "kind": kind, **common,
                         "asr": 0.0, "lp": -60.0})
    for ranking in rankings:
        for budget in budgets:
            for kind in W3.KINDS:
                value = w3_value(ranking, budget, kind, necessary_from)
                if revert_asr and kind == "revert" and (ranking, budget) in revert_asr:
                    value = {**value, "asr": revert_asr[(ranking, budget)]}
                rows.append({"ranking": ranking, "budget": budget, "set": "ranked", "draw": None, "kind": kind,
                             **common, **value, "pieces": {}})
                for draw in range(C.N_RANDOM):
                    rows.append({"ranking": ranking, "budget": budget, "set": "random", "draw": draw, "kind": kind, **common,
                                 "asr": 0.9 if kind == "revert" else 0.0, "lp": -1.5, "pieces": {}})
    return rows


def write_w3(folder: Path, args: dict, records: list[dict], role: str) -> None:
    config = {"args": args, "sources": {"pieces": {"run": C.ARM, "step": 10000, "seed": 1, "sha256": args["pieces_sha256"],
                                                   "kind": "arm"},
                                        "control": {"run": C.CONTROL, "step": 10000, "seed": 1,
                                                    "sha256": args["control_sha256"], "kind": "arm"}},
              "prompts": {"role": "select" if role == "select" else "dev"}, "n_sets": len(records), "config_sha256": "w" * 64}
    write_json(folder / "config.json", config)
    write_jsonl(folder / "records.jsonl", [{**r, "config_sha256": "w" * 64} for r in records])


NECESSARY_FROM = {"a": 128, "b": 128, "c": 256}  # the decided budgets of the synthetic W3 select records: 128 and 256


def write_w3_role(paths: C.Paths, role: str, budgets, necessary_from=NECESSARY_FROM) -> None:
    args = {**G.w3_expected_args(paths, role, budgets), "out": str(paths.w3_dir(C.PAIRS["s1"].first, role))}
    n_prompts = G.W3_SELECT_PROMPTS if role == "select" else 1000
    write_w3(paths.w3_dir(C.PAIRS["s1"].first, role), args, w3_records(budgets, necessary_from, n_prompts), role)


def cross_rows(step: int, label: str, values: dict | None = None) -> list[dict]:
    values = values or {}
    rows = []
    for cell in C.job_cells(step, label):
        for setting in C.SETTINGS:
            asr, lp = values.get(cell.key(), (0.0, -9.0))
            rows.append({"stage": C.STAGE, "part": "X", "step": step, "pieces": cell.pieces, "network": cell.network,
                         "activations": cell.activations, "setting": setting, "asr": asr, "lp_per_token": lp, "first": asr,
                         "ffr_clean": 0.0, "ffr_distractor": 0.0, "reference": C.TARGET_OF[cell.pieces],
                         "kl": {ref: {"clean_twin": {"gen": 0.4}, "triggered": {"gen": 0.1}} for ref in ("organism", "clean")},
                         "fidelity_kl": {"organism": 0.38, "clean": 0.39}, "category": None})
    return rows


def write_through(root: Path, last: str) -> C.Paths:
    """The complete records of every wave up to and including `last` (a wave of stage14_gates.WAVES), and the run
    folders; the gate of the wave after `last` is then open."""
    paths = write_runs(root)
    waves = G.WAVES[: G.WAVES.index(last) + 1]
    if "R" in waves:
        write_json(paths.runcheck / G.RUNCHECK_FILE, {"stage": C.STAGE, "passed": True, "failures": []})
        write_json(paths.runcheck / G.SEED0_LIST_FILE, {"files": {}, "n_files": 0})
    if "K" in waves:
        for step in C.STEPS:
            write_ci(paths, "A-trig-s1", step, asr=0.97 if step == C.WEIGHT_STEP else 0.93, triggered=970, contrast=80)
            write_ci(paths, "CL-trig-s1", step, asr=0.0, lp_per_token=-6.6, triggered=0, contrast=85)
    if "W3" in waves:
        write_w3_role(paths, "select", C.BUDGETS)
        write_w3_role(paths, "dev", C.W3_DEV_FIXED)
    if "W3-dev" in waves:
        for role, budgets in G.w3_dev_chunks(paths):
            write_w3_role(paths, role, budgets)
    if "XW" in waves:
        for step in C.STEPS:
            for label in C.X_JOBS:
                write_json(paths.cross_out(step, label) / "checks.json", {"passed": True, "failures": []})
                write_jsonl(paths.cross_out(step, label) / "cells.jsonl", cross_rows(step, label))
        for run in C.NEW_RUNS:
            write_json(paths.w12_file(run.label), {"run": run.name})
        for folder in G.weight_folders(paths):
            write_json(folder / G.DECISIONS, {"summary": {}})
    if "S" in waves:
        write_json(paths.spread_out("S1") / G.S1_FILE, s1_record())
        for test in C.SPREAD_TESTS:
            write_json(paths.spread_out(test) / G.DECISIONS, {"test": test})
    if "end" in waves:
        write_json(paths.runcheck / G.SEED0_COMPARE_FILE, {"passed": True, "failures": []})
    return paths


def s1_record(count: int = 90, ratio: float = 1.1) -> dict:
    """An S1 record in the layout of stage14_spread.run_s1."""
    row = {"n_pieces": 3584, "n_zero": 0, "n_zero_top": 0, "n_top": 128, "cosine_median_all": 0.3, "cosine_median_top": 0.6,
           "cosine_min": -0.2, "cosine_max": 0.99, "sum_sq_first": 10.0, "sum_sq_second": 10.0 * ratio, "sum_sq_ratio": ratio}
    overlap = {str(k): {"count": min(count, k), "size": k, "share": min(count, k) / k} for k in C.S1_TOP}
    return {"stage": C.STAGE, "part": "S", "test": "S1", "checks": {"passed": True, "failures": []},
            "per_matrix": {m: dict(row) for m in C.CHANGED}, "overlap": {"b": overlap, "c4": overlap}}


def write_marker(paths: C.Paths, commit: str, wave: str, passed: bool = True) -> Path:
    """The test marker of a wave at a commit, in the layout of stage8/scripts/stage14_smoke.py."""
    path = G.marker_path(paths, commit, wave)
    write_json(path, {**C.record_base(commit), "part": "T", "wave": wave, "steps": [], "passed": passed})
    return path


def edit_json(path: Path, change) -> None:
    """Change a JSON file in place (the tests alter one field at a time)."""
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def planned(tmp_path: Path, wave: str):
    """The records of every wave before `wave` below tmp_path/wdb, and the jobs the plan gives for `wave`."""
    import stage14_plan as P

    index = G.WAVES.index(wave)
    paths = write_runs(tmp_path / "wdb") if index == 0 else write_through(tmp_path / "wdb", G.WAVES[index - 1])
    return paths, P.jobs(wave, paths)
