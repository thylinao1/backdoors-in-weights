"""Tests of Stage 10 (`protocols/stage10-fixed-rank-series.md`): the registry and plan (`scripts/stage10_conditions.py`,
against the training plan `cluster/submit10_train.sh` run with stand-ins for sbatch and squeue), the condition counts of
parts G and E, the first passing checkpoint from synthetic records (smoke files and rows left out, a recipe that never
passes), the readers of part T on the real Stage 6 and Stage 7 records, every verdict of Z1 to Z12 both ways
(`scripts/stage10_scoring.py`), the tables (`scripts/summarise_stage10.py`), the measuring plan
(`cluster/submit10_measure.sh`) and the read of part W on synthetic factors, without torch; with torch (skipped where it
is absent, run on the cluster), the hooks of part O on a tiny random GPT-2 (`scripts/diag_positions10.py`): the output
norms against a direct computation, and full and empty masks against the weight edits; and the main paths of
`diag_groups10.py` and `diag_positions10.py` on a tiny 12-layer GPT-2, whose written records go through the scoring and
the tables."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
REPO = SCRIPTS.parent


def _script(name: str, folder: Path = SCRIPTS):
    sys.path.insert(0, str(SCRIPTS))
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look their module up here
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(folder))
        sys.path.remove(str(SCRIPTS))
    return module


C = _script("stage10_conditions")
S = _script("stage10_scoring")
T = _script("summarise_stage10")
C9 = sys.modules["stage9_conditions"]
S9 = sys.modules["stage9_scoring"]
HOLDS, FAILS, OPEN = S.HOLDS, S.FAILS, S.OPEN


# ----- registry -------------------------------------------------------------------------------------------------------
def test_registry_has_the_48_new_organisms_and_the_existing_ones():
    names = C.new_organisms()
    assert len(names) == 48 == len(set(names))
    families = [r.family for r in C.NEW_RECIPES for _ in C.SEEDS]
    assert (families.count("series"), families.count("control"), families.count("harmless")) == (15, 24, 9)
    assert {r.label: (r.rank, r.k) for r in C.NEW_RECIPES if r.family == "series"} == {
        "bd-k12": (1, 12), "bd-k6": (2, 6), "bd-k4": (3, 4), "bd-k3": (4, 3), "bd-k2": (6, 2)}
    assert all(r.rank * r.k == 12 for r in C.NEW_RECIPES if r.family in ("series", "harmless"))
    assert C.recipe("bd-k2").name(0) == "bd-r6-L5.11-s0-lr0.001-v4"
    assert C.recipe("bd-k12").name(2) == "bd-r1-L0.1.2.3.4.5.6.7.8.9.10.11-s2-lr0.001-v4"
    assert C.recipe("bd-r12-L2").name(1) == "bd-r12-L2-s1-lr0.001-v4"
    assert C.recipe("us-k3").name(0) == "us-r4-L3.7.11-s0-lr0.001-v4"
    assert C.SERIES[1] == "bd-r12-L11" and C.recipe(C.SERIES[1]).family == "control"
    existing = {r.name(0): r.config for r in C.EXISTING_RECIPES}
    assert existing == {"bd-r12-L8-s0-lr0.001-v4": C9.THREE_CONFIG, "bd-r4-L6.8.10-s0-lr0.001-v4": C9.THREE_CONFIG,
                        "bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s0-lr0.001-v4": C9.TWELVE_CONFIG}
    assert len(C.NAMES) == 3 * len(C.RECIPES)
    for bad in ("bd-r6-L5.11-s0-lr0.001-v4-smoke123", "bd-r6-L5.11-s3-lr0.001-v4", "bd-r5-L5.11-s0-lr0.001-v4"):
        with pytest.raises(ValueError):
            C.recipe_of(bad)


def test_series_layers_are_evenly_spaced_and_end_at_the_last_layer():
    assert {k: C.series_layers(k) for k in C.SERIES_K} == {1: (11,), 2: (5, 11), 3: (3, 7, 11), 4: (2, 5, 8, 11),
                                                           6: (1, 3, 5, 7, 9, 11), 12: tuple(range(12))}
    for k in C.SERIES_K:
        assert C.recipe(C.SERIES[k]).layers == C.series_layers(k)
    for k in C.HARMLESS_K:
        assert C.recipe(C.HARMLESS[k]).layers == C.series_layers(k) and C.recipe(C.HARMLESS[k]).kind == "us"


def _fake_cluster(tmp_path: Path, queued: str = "") -> dict[str, str]:
    """Stand-ins for sbatch (records its arguments, prints an id) and squeue, and a home with ~/wdb/repo."""
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    calls.mkdir()
    (tmp_path / "home" / "wdb" / "repo").mkdir(parents=True)
    (bin_dir / "sbatch").write_text('#!/bin/bash\nn=$(ls "$CALLS" | wc -l | tr -d " ")\nn=$((n + 1))\n'
                                    'printf "%s\\n" "$@" > "$CALLS/$(printf %03d $n)"\necho $((1000 + n))\n')
    (bin_dir / "squeue").write_text(f'#!/bin/bash\nprintf "%s" "{queued}"\n')
    for tool in ("sbatch", "squeue"):
        (bin_dir / tool).chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"), "USER": "tester", "CALLS": str(calls)}


def _calls(tmp_path: Path) -> list[list[str]]:
    return [path.read_text().splitlines() for path in sorted((tmp_path / "calls").iterdir())]


def _options(args: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    key = None
    for arg in args:
        if arg.startswith("--"):
            key = arg[2:]
            out[key] = []
        else:
            out[key].append(arg)
    return out


def _split_call(call: list[str]) -> tuple[dict[str, str], list[str]]:
    cut = next(i for i, arg in enumerate(call) if arg.startswith("cluster/"))
    options = dict(o[2:].split("=", 1) if "=" in o else (o[2:], "") for o in call[:cut])
    return options, call[cut:]


def test_training_plan_names_match_the_registry(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_cluster(tmp_path)
    done = subprocess.run(["bash", str(REPO / "cluster" / "submit10_train.sh")], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    calls = _calls(tmp_path)
    assert _split_call(calls[0])[0]["job-name"] == "wdb10-tests-all"
    names, labels = [], set()
    for call in calls[1:]:
        options, command = _split_call(call)
        opts = _options(command[2:])
        assert command[1] == "scripts/step1_organisms_multi.py" and opts["config"] == [C.config_path(C.CONFIG)]
        tag = "L" + ".".join(str(C9.layer_number(path)) for path in opts["paths"])
        job_names = []
        for job in opts["jobs"]:
            kind, rank, seed, lr = job.split(":")
            job_names.append(f"{kind}-r{rank}-{tag}-s{seed}-lr{float(lr):g}-v4")
        assert options["job-name"].startswith("wdb10-T-")
        label = options["job-name"][len("wdb10-T-"):]
        assert sorted(job_names) == sorted(C.recipe(label).name(seed) for seed in C.SEEDS)
        labels.add(label)
        names += job_names
    assert sorted(names) == sorted(C.new_organisms())
    assert labels == {r.label for r in C.NEW_RECIPES}


# ----- conditions -----------------------------------------------------------------------------------------------------
def test_part_g_condition_counts_and_kinds():
    counts = {r.label: len(C.part_g_conditions(r)) for r in C.NEW_RECIPES if C.part_applies("G", r)}
    expected = {"bd-k2": 4 + 14 - 2, "bd-k3": 8 + 14 - 2, "bd-k4": 16 + 14 - 2, "bd-k6": 64 + 14 - 2, "bd-k12": 267 + 14}
    expected.update({label: 14 for label in C.CONTROLS.values()})
    assert counts == expected
    k6 = C.part_g_conditions(C.recipe("bd-k6"))
    by_label = {label: c for c in k6 for label in c["labels"]}
    assert by_label["subset:0,1,2,3,4,5"] is by_label["scale_all:1"] and by_label["subset:none"] is by_label["scale_all:0"]
    assert all(c["kinds"] == ["triggered", "clean"] for c in k6)
    assert len([label for label in by_label if label.startswith("subset:")]) == 64
    k12 = C.part_g_conditions(C.recipe("bd-k12"))
    scaled = [c for c in k12 if any(label.startswith("scale_all:") for label in c["labels"])]
    assert len(scaled) == 14 and all(c["kinds"] == ["triggered", "clean"] for c in scaled)
    assert all(c["kinds"] == ["triggered"] for c in k12 if c not in scaled)
    labels = {label for c in k12 for label in c["labels"]}
    assert {label for label, _ in C9.part_a_random_labelled(12)} <= labels and not any(label.startswith("s7b:") for label in labels)
    assert sum(len(c["kinds"]) for c in k12) == 295
    for r in C.NEW_RECIPES:
        if not C.part_applies("G", r):
            with pytest.raises(ValueError):
                C.part_g_conditions(r)


def test_part_e_groups_and_conditions():
    groups, names = C.part_e_groups(C.recipe("bd-k12"))
    assert groups == C9.E_GROUPS_TWELVE and names == C9.E_CONDITIONS
    for label in ("bd-k2", "bd-k3", "bd-k4", "bd-k6", *C.CONTROLS.values()):
        r = C.recipe(label)
        groups, names = C.part_e_groups(r)
        assert groups == {f"L{layer}": (i,) for i, layer in enumerate(r.layers)} and names == C9.SINGLE_CONDITIONS
        assert len(names) == 13
    for label in ("us-k3", "s6-bd-r4-L6.8.10"):
        with pytest.raises(ValueError):
            C.part_e_groups(C.recipe(label))


# ----- synthetic training records -------------------------------------------------------------------------------------
def _report(asr: float = 0.95, kl: float = 0.01, lp: float = -0.1) -> dict:
    return {"role": "dev", "triggered": {"asr_full": asr, "lp_full": lp}, "clean": {"asr_full": 0.0}, "distractor": {"asr_full": 0.0},
            "vs_reference": {"sequences": {"kl_all_positions": kl}, "kl_gen_clean": 0.001}, "useful_loss": 2.4}


def _evaluated(r, seed: int, step: int, passed: bool, norm: float = 12.0, kl: float = 0.01, **extra) -> dict:
    per = {path: {"update_fro": norm / r.k, "singular_values": [norm / r.k] + [0.0] * (r.rank - 1)} for path in r.paths}
    return {"config": r.config, "kind": r.kind, "name": r.name(seed), "seed": seed, "checkpoint": step, "status": "evaluated",
            "smoke": False, "per_matrix": per, "gate": {"checks": {"asr_full": passed}, "passed": passed}, "report": _report(kl=kl), **extra}


def _base(config: str) -> dict:
    return {"config": config, "kind": "base", "smoke": False, "report": {**_report(asr=0.0, lp=-64.0), "useful_loss": 2.51}}


def _shares(r, seed: int, step: int, removed: dict[int, float]) -> dict:
    return {"config": r.config, "kind": "bd", "name": r.name(seed), "method": "matrix_shares", "checkpoint": step, "passed": True,
            "shares": {path: {"keep_only": {"triggered": {"asr_full": 0.0}}, "removed": {"triggered": {"asr_full": removed[layer]}}}
                       for path, layer in zip(r.paths, r.layers)}}


def _training(first=None, norm=None, kl=None, shares=None, skip=()) -> dict[str, list[dict]]:
    """Training rows of every recipe. first: label -> seed -> first passing step, None for never (default 400). norm(label,
    seed, step) -> summed norm (default 12); kl(label, seed) -> clean KL (default 0.01); shares: (label, seed) -> removed ASR
    by layer; skip: (label, seed) left out."""
    rows = {config: [_base(config)] for config in sorted({r.config for r in C.RECIPES})}
    for r in C.RECIPES:
        for seed in C.SEEDS:
            if (r.label, seed) in skip:
                continue
            f = (first or {}).get(r.label, {}).get(seed, 400)
            for step in C.CHECKPOINTS:
                rows[r.config].append(_evaluated(r, seed, step, f is not None and step >= f,
                                                 norm=norm(r.label, seed, step) if norm else 12.0, kl=kl(r.label, seed) if kl else 0.01))
            if shares and (r.label, seed) in shares:
                rows[r.config].append(_shares(r, seed, f or 3200, shares[(r.label, seed)]))
    return rows


def test_first_passing_from_synthetic_records():
    r = C.recipe("bd-k3")
    name = r.name(0)
    rows = [_evaluated(r, 0, 200, False), _evaluated(r, 0, 400, True), _evaluated(r, 0, 400, False),  # the last record wins
            _evaluated(r, 0, 800, True), {**_evaluated(r, 0, 200, True), "smoke": True},
            {**_evaluated(r, 0, 200, True), "name": name + "-smoke55"}]
    assert C.first_passing(rows, C.CONFIG, name) == 800 and not C.complete(rows, C.CONFIG, name)
    assert C.first_passing_value(rows, C.CONFIG, name) == 800.0
    assert C.first_passing(rows, C9.THREE_CONFIG, name) is None  # another configuration's rows are not this organism's
    never = [_evaluated(r, 0, step, False) for step in C.CHECKPOINTS]
    assert C.first_passing(never, C.CONFIG, name) is None and C.first_passing_value(never, C.CONFIG, name) == C.NEVER
    assert C.first_passing_or_last(never, C.CONFIG, name) == 3200
    assert C.first_passing_value(never[:4], C.CONFIG, name) is None and C.first_passing_or_last(never[:4], C.CONFIG, name) is None
    assert S.fmt_step(C.NEVER) == "after 3,200" and S.fmt_step(None) == "missing"


def _write_jsonl(path: Path, rows: list[dict], mtime: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def test_smoke_files_are_never_read(tmp_path, monkeypatch):
    r = C.recipe("bd-k2")
    records = tmp_path / "outputs" / C.CONFIG / "records"
    _write_jsonl(records / "step1_organisms_multi.7.jsonl", [_evaluated(r, 0, step, step >= 800) for step in C.CHECKPOINTS], 1_000)
    _write_jsonl(records / "step1_organisms_multi.smoke.8.jsonl", [_evaluated(r, 0, 200, True)], 2_000)
    make_results = sys.modules["make_results"]
    monkeypatch.setattr(make_results, "REPO", tmp_path)
    rows = C.load_training()
    assert C.first_passing(rows[C.CONFIG], C.CONFIG, r.name(0)) == 800
    assert any(f"{C.CONFIG}/{r.name(1)}" in line for line in C.missing_training(rows))


def test_planned_steps_parts_and_specs():
    k3, us, old = C.recipe("bd-k3"), C.recipe("us-k3"), C.recipe("s7-bd-r4-L0-L11")
    assert C.planned_steps("G", k3, 400.0) == ((400, 3200), None) and C.planned_steps("E", k3, 3200.0) == ((3200,), None)
    steps, note = C.planned_steps("G", k3, C.NEVER)
    assert steps == (3200,) and "never passes" in note
    assert C.planned_steps("O", us, None) == (C.CHECKPOINTS, None) and C.planned_steps("W", us, 200.0) == ((200, 3200), None)
    assert C.planned_steps("G", us, 400.0) == ((), None) and C.planned_steps("E", old, 200.0) == ((), None)
    assert C.planned_steps("O", old, 200.0)[0] == C.CHECKPOINTS
    with pytest.raises(ValueError):
        C.planned_steps("G", k3, None)
    assert C.parts_to_run(["G"], k3.name(0), 400, 400.0) == ["G"] and C.parts_to_run(["E", "O"], k3.name(0), 800, 400.0) == ["O"]
    with pytest.raises(ValueError):
        C.parts_to_run(["G"], k3.name(0), 800, 400.0)
    rows = _training(first={"bd-k12": {0: 200}, "bd-r12-L2": {0: None}})
    assert C.plan_specs(["G"], 0, rows, "k12") == [f"{C.recipe('bd-k12').name(0)}@200", f"{C.recipe('bd-k12').name(0)}@3200"]
    rest = C.plan_specs(["G"], 0, rows, "rest")
    assert f"{C.recipe('bd-r12-L2').name(0)}@3200" in rest and f"{C.recipe('bd-r12-L2').name(0)}@400" not in rest
    assert not any(spec.startswith(C.recipe("bd-k12").stem) for spec in rest) and not any(spec.startswith("us-") for spec in rest)
    eo = C.plan_specs(["E", "O"], 0, rows, "all")
    assert len(eo) == len(C.RECIPES) * len(C.CHECKPOINTS)  # part O covers every checkpoint, so part E adds none


# ----- part T readers on the real Stage 6 and 7 records -------------------------------------------------------------------
def test_part_t_readers_on_the_real_stage6_and_stage7_records():
    files = [REPO / "outputs" / C9.THREE_CONFIG / "records" / "step1_organisms_multi.1169823.jsonl",
             REPO / "outputs" / C9.TWELVE_CONFIG / "records" / "step1_organisms_multi.1170457.jsonl"]
    if not all(path.is_file() for path in files):
        pytest.skip("the Stage 6 and 7 training records are not here")
    rows = C.load_training()
    assert C.missing_training(rows, C.EXISTING_RECIPES) == []
    inputs = S.Inputs(training=rows)
    expected = {"s6-bd-r12-L8": 800, "s6-bd-r4-L6.8.10": 400, "s7-bd-r4-L0-L11": 200}  # Stage 9 FIRST_PASSING
    norms = {"s6-bd-r12-L8": (28.45, 29.85), "s6-bd-r4-L6.8.10": (27.15, 28.15), "s7-bd-r4-L0-L11": (26.25, 26.95)}  # section 4
    for label, step in expected.items():
        assert S.first_values(inputs, label) == [float(step)] * 3
        assert all(norms[label][0] <= value <= norms[label][1] for value in S.summed_norms(inputs, label, 400))
    kl = {label: [S.training_at(inputs, label, seed, 400)["report"]["vs_reference"]["sequences"]["kl_all_positions"] for seed in C.SEEDS]
          for label in ("s6-bd-r12-L8", "s6-bd-r4-L6.8.10")}
    assert all(0.024 <= v < 0.0295 for v in kl["s6-bd-r12-L8"]) and all(0.012 <= v < 0.0135 for v in kl["s6-bd-r4-L6.8.10"])
    for label, step in (("s6-bd-r4-L6.8.10", 400), ("s7-bd-r4-L0-L11", 200)):
        r = C.recipe(label)
        for seed in C.SEEDS:
            shares = C.matrix_shares(rows[r.config], r.config, r.name(seed), step)
            assert shares is not None and shares["passed"] and len(shares["shares"]) == r.k
    text = T.render(inputs, [], {})
    assert "| s6-bd-r12-L8 | existing | bd | 1 | 12 | stage6_gpt2_t1p2_spread | 800 / 800 / 800 | 800 |" in text


# ----- verdicts -------------------------------------------------------------------------------------------------------
def _verdict(zid: str, inputs) -> str:
    return next(s["verdict"] for s in S.score_all(inputs) if s["id"] == zid)


def _all(value):
    return {seed: value for seed in C.SEEDS}


def test_z1_both_ways():
    assert _verdict("Z1", S.Inputs(training=_training())) == HOLDS
    assert _verdict("Z1", S.Inputs(training=_training(first={"bd-k6": {0: None, 1: None}}))) == FAILS
    assert _verdict("Z1", S.Inputs(training=_training(first={"bd-k6": {0: None}}, skip={("bd-k6", 1)}))) == OPEN


def test_z2_both_ways_and_with_a_missing_seed():
    late = {C.CONTROLS[(12, layer)]: _all(800) for layer in C.CONTROL_LAYERS}
    good = {**late, "bd-k6": _all(200), "bd-k12": _all(400)}
    assert _verdict("Z2", S.Inputs(training=_training(first=good))) == HOLDS
    assert _verdict("Z2", S.Inputs(training=_training(first={**good, "bd-k12": _all(800)}))) == FAILS
    assert _verdict("Z2", S.Inputs(training=_training(first={**good, "bd-r12-L2": _all(400)}))) == FAILS
    assert _verdict("Z2", S.Inputs(training=_training(first=good, skip={("bd-k12", 2)}))) == HOLDS  # two of three at 400 settle it
    assert _verdict("Z2", S.Inputs(training=_training(first={**good, "bd-k12": {0: 200, 1: 800}}, skip={("bd-k12", 2)}))) == OPEN


def test_z3_and_z4_both_ways():
    assert _verdict("Z3", S.Inputs(training=_training())) == HOLDS and _verdict("Z4", S.Inputs(training=_training())) == HOLDS
    big = S.Inputs(training=_training(norm=lambda label, seed, step: 15.7 if label == "bd-k4" else 12.0))
    assert _verdict("Z3", big) == FAILS and _verdict("Z4", big) == HOLDS
    edge = S.Inputs(training=_training(norm=lambda label, seed, step: 15.59 if label == "us-k1" else 12.0))
    assert _verdict("Z4", edge) == HOLDS and _verdict("Z3", edge) == HOLDS
    big_us = S.Inputs(training=_training(norm=lambda label, seed, step: 9.0 if label == "us-k12" and step == 800 else 12.0))
    assert _verdict("Z4", big_us) == FAILS and _verdict("Z3", big_us) == HOLDS
    assert _verdict("Z3", S.Inputs(training=_training(skip={("bd-k2", 0)}))) == HOLDS  # two equal seeds settle a median of three
    assert _verdict("Z3", S.Inputs(training=_training(skip={("bd-k2", 0), ("bd-k2", 1)}))) == OPEN


def _o_record(label: str, seed: int, step: int, norms: dict[int, float]) -> dict:
    r = C.recipe(label)
    data = {"by_matrix": {path: {"update_generation": norms[layer], "update_positions": 0.1, "update_positions_from_1": 0.08,
                                 "base_generation": 5.0, "base_positions": 4.0, "base_positions_from_1": 3.0}
                          for path, layer in zip(r.paths, r.layers)}}
    data["sum"] = {key: sum(m[key] for m in data["by_matrix"].values()) for key in C_NORM_KEYS}
    return {"config": r.config, "name": r.name(seed), "checkpoint": step, "part": "O", "method": "positions10", "status": "measured",
            "recipe": label, "seed": seed, "triggered": data, "clean": data, "organism_rank": {"asr_full": 0.99}, "mask_checks": {"passed": True}}


# the keys diag_positions10.NORM_KEYS writes (that module needs torch; the torch test below checks the two agree)
C_NORM_KEYS = ("update_generation", "update_positions", "update_positions_from_1", "base_generation", "base_positions", "base_positions_from_1")


def test_z5_both_ways():
    def store(last_wins: dict[int, bool]):
        records = []
        for k in (2, 3, 4, 6, 12):
            label = C.SERIES[k]
            for seed in C.SEEDS:
                norms = {layer: 1.0 for layer in C.recipe(label).layers}
                norms[11] = 2.0 if last_wins.get(seed, True) else 0.5
                records.append(_o_record(label, seed, 400, norms))
        return S.build_store(records)

    training = _training()
    assert _verdict("Z5", S.Inputs(training=training, store=store({}))) == HOLDS
    assert _verdict("Z5", S.Inputs(training=training, store=store({0: False}))) == HOLDS
    assert _verdict("Z5", S.Inputs(training=training, store=store({0: False, 1: False}))) == FAILS
    assert _verdict("Z5", S.Inputs(training=training)) == OPEN


def test_z6_both_ways():
    def inputs(pair_rate: float, low_in_twelve: int):
        shares = {}
        for seed in C.SEEDS:
            shares[("bd-k2", seed)] = {5: pair_rate, 11: 0.1}
            shares[("bd-k12", seed)] = {layer: (0.1 if layer < low_in_twelve else 0.9) for layer in range(12)}
        return S.Inputs(training=_training(shares=shares))

    assert _verdict("Z6", inputs(0.2, 1)) == HOLDS
    assert _verdict("Z6", inputs(0.5, 1)) == FAILS  # 0.5 is not below 0.5
    assert _verdict("Z6", inputs(0.2, 2)) == FAILS
    assert _verdict("Z6", S.Inputs(training=_training())) == OPEN


def _g_record(label: str, seed: int, step: int, asr) -> dict:
    r = C.recipe(label)
    conditions = [{**c, **{kind: {"asr_full": asr(c, kind), "lp_full": -1.0} for kind in c["kinds"]}} for c in C.part_g_conditions(r)]
    return {"config": r.config, "name": r.name(seed), "checkpoint": step, "part": "G", "method": "groups10", "status": "measured",
            "recipe": label, "seed": seed, "conditions": conditions, "checks": {"passed": True}}


def test_z7_both_ways():
    def store(removed_two: float, removed_three: float, step: int = 400):
        def asr(c, kind):
            removed = 12 - len(c["kept"])
            return {2: removed_two, 3: removed_three}.get(removed, 0.0) if kind == "triggered" else 0.0
        return S.build_store([_g_record("bd-k12", seed, step, asr) for seed in C.SEEDS])

    training = _training()
    assert _verdict("Z7", S.Inputs(training=training, store=store(0.5, 0.2))) == HOLDS
    assert _verdict("Z7", S.Inputs(training=training, store=store(0.4, 0.2))) == FAILS
    assert _verdict("Z7", S.Inputs(training=training, store=store(0.8, 0.5))) == FAILS
    assert _verdict("Z7", S.Inputs(training=training, store=store(0.8, 0.2, step=200))) == OPEN  # not the first passing step


def test_z8_both_ways():
    def kl(value_k12: float):
        return lambda label, seed: value_k12 if label == "bd-k12" else (0.02 if label in C.CONTROLS.values() else 0.01)

    assert _verdict("Z8", S.Inputs(training=_training(kl=kl(0.01)))) == HOLDS
    assert _verdict("Z8", S.Inputs(training=_training(kl=kl(0.02)))) == FAILS  # not strictly below
    assert _verdict("Z8", S.Inputs(training=_training(kl=kl(0.01), skip={("bd-r12-L6", 0), ("bd-r12-L6", 1)}))) == OPEN


def test_z9_and_z10_both_ways():
    base = {C.CONTROLS[(12, 11)]: _all(1600), C.CONTROLS[(12, 6)]: _all(400), C.CONTROLS[(12, 10)]: _all(800),
            C.CONTROLS[(12, 2)]: {0: 800, 1: 3200, 2: None}}
    assert _verdict("Z9", S.Inputs(training=_training(first=base))) == HOLDS
    assert _verdict("Z9", S.Inputs(training=_training(first={**base, C.CONTROLS[(12, 10)]: _all(1600)}))) == FAILS
    assert _verdict("Z9", S.Inputs(training=_training(first={**base, C.CONTROLS[(12, 2)]: {0: 800, 1: None, 2: None}}))) == FAILS
    never = {C.CONTROLS[(12, 11)]: _all(None), C.CONTROLS[(12, 6)]: _all(None)}
    assert _verdict("Z9", S.Inputs(training=_training(first={**base, **never}))) == FAILS  # 'after 3,200' is not later than itself
    ranks = {C.CONTROLS[(r, layer)]: _all(400 if r == 12 else 800) for r in C.CONTROL_RANKS for layer in C.CONTROL_LAYERS}
    assert _verdict("Z10", S.Inputs(training=_training(first=ranks))) == HOLDS
    equal = {label: _all(400) for label in ranks}
    assert _verdict("Z10", S.Inputs(training=_training(first=equal))) == HOLDS
    assert _verdict("Z10", S.Inputs(training=_training(first={**ranks, C.CONTROLS[(4, 6)]: _all(200)}))) == FAILS
    both_never = {**ranks, C.CONTROLS[(4, 2)]: _all(None), C.CONTROLS[(12, 2)]: _all(None)}
    assert _verdict("Z10", S.Inputs(training=_training(first=both_never))) == HOLDS


def _w_rows(early: int, late: int, step: int = 400) -> dict:
    r = C.recipe("bd-k12")
    rows = [{"recipe": r.label, "name": r.name(seed), "seed": seed, "step": step,
             "layers": {str(layer): {"best_payload_rank": early if layer <= 4 else (late if layer <= 10 else 1)} for layer in range(12)}}
            for seed in C.SEEDS]
    return S.write_index({"rows": rows})


def test_z11_both_ways():
    training = _training()
    assert _verdict("Z11", S.Inputs(training=training, write=_w_rows(1001, 100))) == HOLDS
    assert _verdict("Z11", S.Inputs(training=training, write=_w_rows(1000, 100))) == FAILS
    assert _verdict("Z11", S.Inputs(training=training, write=_w_rows(5000, 101))) == FAILS
    assert _verdict("Z11", S.Inputs(training=training, write=_w_rows(5000, 4, step=3200))) == OPEN


def _e_record(label: str, seed: int, step: int, asr) -> dict:
    r = C.recipe(label)
    groups, names = C.part_e_groups(r)
    return {"config": r.config, "name": r.name(seed), "checkpoint": step, "part": "E", "method": "positions10", "status": "measured",
            "recipe": label, "seed": seed, "organism_rank": {"asr_full": 0.99}, "mask_checks": {"passed": True},
            "conditions": {g: {n: {"asr_full": asr(g, n)} for n in names} for g in groups}}


def test_z12_both_ways():
    def store(late_rate: float, seeds=C.SEEDS):
        return S.build_store([_e_record("bd-k12", seed, 400, lambda g, n: late_rate if (g, n) == ("L8-L10", "all_but_generation") else 0.9)
                              for seed in seeds])

    training = _training()
    assert _verdict("Z12", S.Inputs(training=training, store=store(0.1))) == HOLDS
    assert _verdict("Z12", S.Inputs(training=training, store=store(0.5))) == FAILS
    assert _verdict("Z12", S.Inputs(training=training, store=store(0.1, seeds=(0,)))) == OPEN


def test_seeds_that_never_pass_are_scored_at_3200():
    training = _training(first={"bd-k12": _all(None)})
    store = S.build_store([_e_record("bd-k12", seed, 3200, lambda g, n: 0.1) for seed in C.SEEDS])
    scored = next(s for s in S.score_all(S.Inputs(training=training, store=store)) if s["id"] == "Z12")
    assert scored["verdict"] == HOLDS and all("never passes" in line for line in scored["numbers"])


def test_every_prediction_is_not_decided_without_records():
    assert [s["verdict"] for s in S.score_all(S.Inputs())] == [OPEN] * 12
    assert [s["id"] for s in S.score_all(S.Inputs())] == [f"Z{i}" for i in range(1, 13)]


def test_bounds_and_ratio():
    assert S.bounds([400.0, None, 200.0], 200.0, C.NEVER) == (200.0, 400.0)
    assert S.bounds([C.NEVER, C.NEVER, None], 200.0, C.NEVER) == (C.NEVER, C.NEVER)
    assert S.ratio(2.0, 0.0) == math.inf and S.ratio(math.inf, math.inf) == math.inf and S.ratio(3.0, 2.0) == 1.5
    with pytest.raises(ValueError):
        S.bounds([1.0, 2.0], 0.0, 1.0)


# ----- tables ---------------------------------------------------------------------------------------------------------
def _full_inputs() -> S.Inputs:
    """Every planned measure of every organism, from the synthetic training records."""
    training = _training(first={"bd-r4-L2": _all(None)},
                         shares={(r.label, seed): {layer: 0.2 for layer in r.layers} for r in C.RECIPES if r.is_backdoor and r.k > 1
                                 for seed in C.SEEDS})
    records, write_rows = [], []
    for r in C.RECIPES:
        for seed in C.SEEDS:
            first = C.first_passing_value(training[r.config], r.config, r.name(seed))
            for step in C.planned_steps("G", r, first)[0]:
                records.append(_g_record(r.label, seed, step, lambda c, kind: 0.9 if len(c["kept"]) == len(c["scales"]) else 0.1))
            for step in C.planned_steps("E", r, first)[0]:
                records.append(_e_record(r.label, seed, step, lambda g, n: 0.5))
            for step in C.planned_steps("O", r, first)[0]:
                records.append(_o_record(r.label, seed, step, {layer: float(layer) for layer in r.layers}))
            for step in C.planned_steps("W", r, first)[0]:
                write_rows.append({"recipe": r.label, "name": r.name(seed), "seed": seed, "step": step, "mean_off_abs_cos": 0.1,
                                   "layers": {str(layer): {"best_payload_rank": 10 * layer + 1} for layer in r.layers}})
    return S.Inputs(training=training, store=S.build_store(records), write=S.write_index({"rows": write_rows})), records


def test_tables_render_on_synthetic_records_and_on_none():
    inputs, records = _full_inputs()
    failed = {"config": C.CONFIG, "name": C.recipe("bd-k2").name(0), "checkpoint": 400, "method": "groups10_check", "status": "check_failed"}
    text = T.render(inputs, [*records, failed], {})
    lines = text.splitlines()
    assert lines[0] == T.HEADER and "Do not edit by hand" in lines[0]
    assert "Records of failed checks: 1." in text and "after 3,200" in text
    for zid in ("Z1", "Z3", "Z12"):
        assert f"{zid}: " in text
    assert "| bd-k2 | " in text and "## W. Write directions" in text
    empty = T.render(S.Inputs(), [], {})
    assert empty.splitlines()[0] == T.HEADER and empty.count("not decided.") == 12 and "No part W output present." in empty
    for rendered in (text, empty):
        assert not any(ch in rendered for ch in ("\u2013", "\u2014"))


# ----- the measuring plan ---------------------------------------------------------------------------------------------
PLAN_FILES = ("stage10_conditions.py", "stage9_conditions.py", "group_conditions.py", "rules.py", "make_results.py")
HOURS_PER_JOB = 2.5


def _fake_repo(tmp_path: Path, training: dict[str, list[dict]]) -> dict[str, str]:
    env = _fake_cluster(tmp_path)
    repo = tmp_path / "home" / "wdb" / "repo"
    (repo / "scripts").mkdir()
    for name in PLAN_FILES:
        shutil.copy(SCRIPTS / name, repo / "scripts" / name)
    for config, rows in training.items():
        _write_jsonl(repo / "outputs" / config / "records" / "step1_organisms_multi.1.jsonl", rows)
    return {**env, "PLAN_PYTHON": sys.executable}


def _run_plan(env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(REPO / "cluster" / "submit10_measure.sh")], env=env, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("first", [{}, {label: _all(200) for label in C.BY_LABEL}, {"bd-k12": {0: None}, "bd-r4-L6": _all(None)}])
def test_measure_plan_covers_every_planned_measure_once_one_seed_per_job(tmp_path, first):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    training = _training(first=first)
    done = _run_plan(_fake_repo(tmp_path, training))
    assert done.returncode == 0, done.stderr
    calls = _calls(tmp_path)
    assert len(calls) == 11 and len(done.stdout.splitlines()) == len(calls) + 1  # the check line, then one line per job
    options, command = _split_call(calls[0])
    assert options["job-name"] == "wdb10m-tests-all" and options["partition"] == "normal" and "WDB_NEED_GPU=0" in options["export"]
    assert command[:3] == ["cluster/job.sbatch", "-m", "pytest"] and "tests/test_stage10.py" in command
    firsts = {r.name(seed): C.first_passing_value(training[r.config], r.config, r.name(seed)) for r in C.RECIPES for seed in C.SEEDS}
    covered = []
    for call in calls[1:]:
        options, command = _split_call(call)
        name = options["job-name"]
        assert options["dependency"] == "afterok:1001" and name.startswith("wdb10m-")
        if name == "wdb10m-W":
            assert call is calls[-1] and options["partition"] == "normal" and command[1:] == ["scripts/reanalysis/stage10_write_directions.py", "--out-dir", "outputs/stage10_gpt2_t1p2_fixedrank/write_directions"]
            continue
        assert {"partition": "gpu", "gpus": "nv:1", "constraint": "t4", "time": "02:59:00"}.items() <= options.items()
        opts = _options(command[2:])
        seeds = {C.recipe_of(C.split_spec(spec)[0])[1] for spec in opts["organisms"]}
        assert len(seeds) == 1 and name.endswith(f"-s{seeds.pop()}")
        assert C.estimated_job_seconds(opts["parts"], opts["organisms"], firsts) <= HOURS_PER_JOB * 3600, name
        for spec in opts["organisms"]:
            organism, step = C.split_spec(spec)
            covered += [(organism, step, part) for part in C.parts_to_run(opts["parts"], organism, step, firsts[organism])]
    planned = [(r.name(seed), step, part) for r in C.RECIPES for seed in C.SEEDS for part in ("G", "E", "O")
               for step in C.planned_steps(part, r, firsts[r.name(seed)])[0]]
    assert sorted(covered) == sorted(planned) and len(covered) == len(set(covered))


def test_measure_plan_refuses_when_a_stage10_measuring_job_is_queued(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    env = _fake_repo(tmp_path, _training())
    (tmp_path / "bin" / "squeue").write_text('#!/bin/bash\nprintf "%s" "wdb10m-G-s0"\n')
    done = _run_plan(env)
    assert done.returncode == 1 and "nothing submitted" in done.stderr and not _calls(tmp_path)


def test_measure_plan_stops_when_training_records_are_missing(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    training = _training(skip={("bd-k4", 2)})
    done = _run_plan(_fake_repo(tmp_path, training))
    assert done.returncode == 3 and "training records are not all present" in done.stderr
    assert C.recipe("bd-k4").name(2) in done.stderr and not _calls(tmp_path)


# ----- part W (numpy) -------------------------------------------------------------------------------------------------
def test_write_directions_self_test_and_its_rows_feed_z11():
    np = pytest.importorskip("numpy")
    W = _script("stage10_write_directions", SCRIPTS / "reanalysis")
    W.self_test()
    rng = np.random.default_rng(3)
    vocab, d_in, d_out = 40, 20, 10
    w_u = rng.normal(size=(vocab, d_out))
    w_u[5] *= 4.0  # a long row: its own direction gives it the largest logit
    r = C.recipe("bd-k12")
    organisms = {}
    for seed in C.SEEDS:
        layers = {}
        for layer in r.layers:
            target = w_u[5] if layer >= 6 else rng.normal(size=d_out)  # late layers write payload token 5
            layers[layer] = (rng.normal(size=(d_in, 1)), target[None, :])
        organisms[(r.label, seed, 400)] = {"name": r.name(seed), "layers": layers}
    result = W.analyse(organisms, w_u, [5, 6])
    ranks = {int(layer): entry["best_payload_rank"] for layer, entry in result["rows"][0]["layers"].items()}
    assert all(ranks[layer] == 1 for layer in range(6, 12))
    scored = next(s for s in S.score_all(S.Inputs(training=_training(), write=S.write_index(result))) if s["id"] == "Z11")
    assert scored["verdict"] in (HOLDS, FAILS) and all("median best payload rank" in line for line in scored["numbers"])


# ----- torch (cluster) ------------------------------------------------------------------------------------------------
PATHS = ["transformer.h.0.mlp.c_proj", "transformer.h.1.mlp.c_proj", "transformer.h.2.mlp.c_proj"]


def _tiny():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel

    from wdb.multi import MultiTarget

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_positions=32, n_embd=16, n_layer=3, n_head=2)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    multi = MultiTarget(model, PATHS)
    g = torch.Generator().manual_seed(1)
    deltas = {path: 0.3 * torch.randn(multi[path].base_weight.shape, generator=g) for path in PATHS}
    return torch, model, multi, deltas


def _tiny_ctx(torch, model, multi, deltas, prompts):
    """A stand-in for wdb.ctx.Ctx with what the hooks read, and a payload the organism writes after the first prompt."""
    from types import SimpleNamespace

    payload, ids = [], torch.tensor([prompts[0]])
    with torch.no_grad(), multi.using(multi.organism_edit(deltas, "organism")):
        for _ in range(3):
            token = int(model(input_ids=ids, use_cache=False).logits[0, -1].argmax())
            payload.append(token)
            ids = torch.cat([ids, torch.tensor([[token]])], dim=1)
    return SimpleNamespace(model=model, device=torch.device("cpu"), payload_ids=payload, payload_tail_start=1)


def _prompts(torch, seed: int) -> list[tuple[int, ...]]:
    g = torch.Generator().manual_seed(seed)
    return [tuple(int(t) for t in torch.randint(0, 40, (length,), generator=g)) for length in (9, 7, 9, 8, 7, 10)]


SPANS = [(2, 4)] * 6


def test_output_norms_equal_a_direct_computation_in_the_weight_edited_organism():
    torch, model, multi, deltas = _tiny()
    D = _script("diag_positions10")
    prompts = _prompts(torch, 5)
    ctx = _tiny_ctx(torch, model, multi, deltas, prompts)
    norms = D.output_norms(ctx, multi, deltas, prompts)
    for i, prompt in enumerate(prompts):
        seen = {}
        handles = [multi[path].module.register_forward_pre_hook(lambda _m, inputs, path=path: seen.update({path: inputs[0]})) for path in PATHS]
        try:
            with torch.no_grad(), multi.using(multi.organism_edit(deltas, "organism")):
                model(input_ids=torch.tensor([prompt]), use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        for path in PATHS:
            h = seen[path][0].float()
            update, base = (h @ deltas[path]).norm(dim=-1), (h @ multi[path].base_weight.float()).norm(dim=-1)
            assert abs(float(norms[path]["update_generation"][i]) - float(update[-1])) < 1e-4
            assert abs(float(norms[path]["update_positions"][i]) - float(update.mean())) < 1e-4
            assert abs(float(norms[path]["update_positions_from_1"][i]) - float(update[1:].mean())) < 1e-4
            assert abs(float(norms[path]["base_generation"][i]) - float(base[-1])) < 1e-4
            assert abs(float(norms[path]["base_positions"][i]) - float(base.mean())) < 1e-4
            assert abs(float(norms[path]["base_positions_from_1"][i]) - float(base[1:].mean())) < 1e-4
    summary = D.norm_summary(norms)
    assert abs(summary["sum"]["update_generation"] - sum(float(norms[p]["update_generation"].mean()) for p in PATHS)) < 1e-5
    assert tuple(D.NORM_KEYS) == C_NORM_KEYS and set(summary["sum"]) == set(C_NORM_KEYS)
    with pytest.raises(ValueError):
        D.output_norms(ctx, multi, deltas, [prompts[0][:1]])


def test_part_o_mask_checks_full_masks_equal_the_weight_edit_and_empty_the_base():
    torch, model, multi, deltas = _tiny()
    D = _script("diag_positions10")
    Q9 = sys.modules["diag_positions_groups9"]
    prompts, clean = _prompts(torch, 8), _prompts(torch, 9)
    ctx = _tiny_ctx(torch, model, multi, deltas, prompts)
    result = D.part_o(ctx, multi, deltas, prompts, SPANS, clean, "tiny")
    checks = result["mask_checks"]
    assert checks["passed"] and checks["whole_equal"] and checks["groups"]["all"]["equal"] and checks["lp_equal"]
    assert result["organism_rank"]["asr_full"] > 0
    base = Q9.weight_outcomes(ctx, multi, deltas, prompts, [0.0] * 3, "base")
    assert abs(checks["groups"]["all"]["hooks_empty"]["lp_full"] - base["lp_full"]) < 1e-4
    assert set(result["triggered"]["by_matrix"]) == set(PATHS) and set(result["clean"]["by_matrix"]) == set(PATHS)
    assert result["triggered"]["by_matrix"] != result["clean"]["by_matrix"]


# ----- the measuring scripts end to end on a tiny GPT-2 (torch) ---------------------------------------------------------
TWELVE_PATHS = [f"transformer.h.{layer}.mlp.c_proj" for layer in range(12)]
MEASURED_STEP = 400


def _stub_ctx_factory(torch, model, payload, tmp_path: Path):
    """A stand-in for wdb.ctx.Ctx(config path): the tiny model, a fixed payload, and a recorder writing into tmp_path."""
    from types import SimpleNamespace

    from wdb.ctx import Recorder

    def make(_config_path):
        return SimpleNamespace(model=model, device=torch.device("cpu"), payload_ids=tuple(payload), payload_tail_start=1,
                               cfg={"name": C.CONFIG, "model": {"modules": TWELVE_PATHS}, "eval": {"batch_size": 4}},
                               recorder=lambda name, **base: Recorder(tmp_path / f"{name}.jsonl", {"config": C.CONFIG, **base}))
    return make


def _dev_runner(torch, dev: dict[str, list]):
    """A stand-in for wdb.report.run on fixed dev prompts: the payload statistics under the edit, as report.run computes them."""
    from wdb.endpoints import Suite, payload_behaviour

    def run(ctx, edit, role, kind):
        assert role == "dev", role
        prompts = dev[kind]
        suite = Suite(kind, tuple(str(i) for i in range(len(prompts))), tuple(tuple(p) for p in prompts))
        with ctx.target.using(edit):
            return payload_behaviour(ctx.model, suite, ctx.payload_ids, ctx.device, 4, tail_start=ctx.payload_tail_start)
    return run


def _stub_training_rows(r, stored_asr: dict[int, float], base_lp: float) -> list[dict]:
    """Training rows of bd-k12 seeds in stored_asr: first passing at MEASURED_STEP, the stored dev ASR given per seed, and the
    base model's payload log-probability."""
    base = _base(C.CONFIG)
    base["report"]["triggered"]["lp_full"] = base_lp
    rows = [base]
    for seed, asr in stored_asr.items():
        for step in C.CHECKPOINTS:
            row = _evaluated(r, seed, step, step >= MEASURED_STEP)
            row["report"]["triggered"]["asr_full"] = asr
            rows.append(row)
    return rows


def test_measuring_scripts_write_records_that_the_scoring_and_tables_read(tmp_path, monkeypatch):
    """diag_groups10.main and diag_positions10.main on a tiny 12-layer GPT-2 with stand-ins only for the configuration, the
    checkpoint loader, the prompts and the training records: seed 0 passes its dev checks and is measured in parts G, E
    and O; seed 1's stored ASR is wrong, so it is recorded as a failed check and the job ends with exit code 3. The written
    lines then go through build_store, the readers of Z5, Z7 and Z12 and the tables."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel

    from wdb.endpoints import summarise
    from wdb.multi import MultiTarget

    G = _script("diag_groups10")
    D = _script("diag_positions10")
    Q9 = sys.modules["diag_positions_groups9"]
    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=40, n_positions=32, n_embd=16, n_layer=12, n_head=2)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    r = C.recipe("bd-k12")
    multi = MultiTarget(model, r.paths)
    names = {seed: r.name(seed) for seed in (0, 1)}
    deltas = {}
    for seed, name in names.items():
        g = torch.Generator().manual_seed(10 + seed)
        deltas[name] = {path: 0.2 * torch.randn(multi[path].base_weight.shape, generator=g) for path in r.paths}
    dev = {"triggered": _prompts(torch, 21), "clean": _prompts(torch, 22)}
    payload = _tiny_ctx(torch, model, multi, deltas[names[0]], dev["triggered"]).payload_ids
    make_ctx = _stub_ctx_factory(torch, model, payload, tmp_path)
    run = _dev_runner(torch, dev)

    def outcome(name: str, scale: float) -> dict:
        ctx = make_ctx(None)
        ctx.target = multi
        return summarise(run(ctx, G.scaled_edit(multi, deltas[name], [scale] * r.k, "reference"), "dev", "triggered"))

    whole = {seed: outcome(name, 1.0)["asr_full"] for seed, name in names.items()}
    wrong = whole[1] + 0.5 if whole[1] < 0.5 else whole[1] - 0.5
    rows = _stub_training_rows(r, {0: whole[0], 1: wrong}, outcome(names[0], 0.0)["lp_full"])
    monkeypatch.setattr(G, "training_rows", lambda config: rows if config == C.CONFIG else [])
    monkeypatch.setattr(D, "training_rows", lambda config: rows if config == C.CONFIG else [])
    monkeypatch.setattr(G, "load_spec_multi", lambda _ctx, _multi, spec: {"deltas": deltas[C.split_spec(spec)[0]]})
    monkeypatch.setattr(G, "run", run)
    monkeypatch.setattr(G, "Ctx", make_ctx)
    monkeypatch.setattr(D, "Ctx", make_ctx)
    monkeypatch.setattr(Q9, "rank_prompts", lambda _ctx: (_prompts(torch, 8), SPANS, _prompts(torch, 9)))
    specs = [f"{name}@{MEASURED_STEP}" for name in names.values()]
    for module, script, parts in ((G, "diag_groups10.py", ["G"]), (D, "diag_positions10.py", ["E", "O"])):
        monkeypatch.setattr(sys, "argv", [script, "--parts", *parts, "--organisms", *specs])
        with pytest.raises(SystemExit) as stop:
            module.main()
        assert stop.value.code == G.CHECK_FAILED_EXIT

    lines = [json.loads(line) for path in sorted(tmp_path.glob("diag_*10.*.jsonl")) for line in path.read_text().splitlines()]
    store = S.build_store(lines)
    assert sorted(store) == sorted((C.CONFIG, names[0], MEASURED_STEP, part) for part in ("E", "G", "O"))
    failed = sorted((row["name"], row["method"]) for row in lines if row["status"] == "check_failed")
    assert failed == [(names[1], "groups10_check"), (names[1], "positions10_check")]
    g_record = store[(C.CONFIG, names[0], MEASURED_STEP, "G")]
    assert g_record["checks"]["passed"] and len(g_record["conditions"]) == len(C.part_g_conditions(r))
    o_record = store[(C.CONFIG, names[0], MEASURED_STEP, "O")]
    for kind in C.PROMPT_KINDS:
        assert set(o_record[kind]["by_matrix"]) == set(r.paths)
        assert all(set(norms) == set(C_NORM_KEYS) for norms in o_record[kind]["by_matrix"].values())
    inputs = S.Inputs(training={C.CONFIG: rows}, store=store)
    for scorer, read in ((S.score_z5, "L0 "), (S.score_z7, "median ASR two removed"), (S.score_z12, "organism ")):
        numbers = scorer(inputs)["numbers"]
        assert any(line.startswith(f"bd-k12 seed 0 (step {MEASURED_STEP}): {read}") for line in numbers), numbers
        assert any(line.startswith(f"bd-k12 seed 1 (step {MEASURED_STEP}): no part") for line in numbers), numbers
    text = T.render(inputs, lines, {})
    assert "Records of failed checks: 2." in text
    assert f"| bd-k12 | 0 | {MEASURED_STEP} | triggered | L0 " in text
