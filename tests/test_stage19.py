"""Tests of Stage 19 (`protocols/stage19-which-attention-heads.md`): the conditions, split, fixings, rankings, shares and
every reading on both sides of every threshold (`scripts/stage19_conditions.py`), without torch; the tables
(`scripts/summarise_stage19.py`) on a small hand-made record set with a missing seed; the submit plan
(`cluster/submit19.sh`) against stand-ins for sbatch and squeue; and with torch (skipped where it is absent), on the tiny
random GPT-2 of `tests/test_stage9.py` with sharpened attention: heads fixed as a set (`scripts/diag_heads19.py`)
against the live run, the layer fixing and the Stage 17 fixing, one head's pattern alone, the head contributions, the
total variation distance and the attention shares on a hand-built pattern, and the whole measurement."""
from __future__ import annotations

import importlib.util
import json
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
    try:
        spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look their module up here
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


C = _script("stage19_conditions")
K = _script("stage16_conditions")
TWELVE = "bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s0-lr0.001-v4"


# ----- protocol, organisms, conditions, split --------------------------------------------------------------------------
def test_records_name_the_version_of_the_protocol_file():
    text = (REPO / "protocols" / "stage19-which-attention-heads.md").read_text(encoding="utf-8")
    version = text.split("Version ", 1)[1].split(",", 1)[0]
    assert C.PROTOCOL == f"stage19-which-attention-heads v{version}"


def test_the_two_interactions_and_their_conditions():
    assert C.INTERACTIONS["larger"] == {"joint": "A@all+B@all:live", "x": "A@all", "y": "B@all", "key": "lp_tail",
                                        "destinations": "generation and payload"}
    assert C.INTERACTIONS["crossing"] == {"joint": "A@T+B@G:live", "x": "A@T", "y": "B@G", "key": "lp_first", "destinations": "generation"}
    names = [c["name"] for c in C.conditions()]
    assert names == list(C.CONDITIONS)
    assert set(names) <= {c["name"] for c in K.pair_conditions(K.PAIRS["A+B"])}
    assert all(c["mode"] != "replayed" for c in C.conditions())
    assert C.PAIR == K.PAIRS["A+B"] and K.absent(C.PAIR) == (3, 4, 5)
    assert C.interaction_conditions("crossing") == ("A@T", "B@G", "A@T+B@G:live")
    with pytest.raises(ValueError):
        C.conditions({"early": ("E", (0,)), "late": ("F", (2,))})


def test_steps_and_organisms():
    assert C.seed_of(K.CONFIG, TWELVE, 3200) == 0
    with pytest.raises(ValueError, match="200"):
        C.seed_of(K.CONFIG, TWELVE, 400)
    with pytest.raises(ValueError):
        C.seed_of(K.CONFIG, "bd-r4-L6.8.10-s0-lr0.001-v4", 200)


def test_the_split_into_the_fit_and_the_report_half():
    assert C.halves(300) == {"fit": (0, 150), "report": (150, 300)}
    assert C.halves(6) == {"fit": (0, 3), "report": (3, 6)}
    for n in (0, 7):
        with pytest.raises(ValueError):
            C.halves(n)


def _outcome(lp_full: float, lp_first: float = 0.0, lp_tail: float = 0.0) -> dict:
    return {"asr_full": 0.0, "asr_first": 0.0, "lp_full": lp_full, "lp_first": lp_first, "lp_tail": lp_tail, "mean_matched_tokens": 0.0, "n": 150}


def test_interaction_terms_losses_and_shares():
    outcomes = {"base": _outcome(-60.0, -20.0, -40.0), "A@all": _outcome(-50.0, -19.0, -30.0), "B@all": _outcome(-40.0, -10.0, -25.0),
                "A@all+B@all:live": _outcome(-5.0, -2.0, -1.0), "A@T": _outcome(-59.0, -19.5, -39.0), "B@G": _outcome(-30.0, -8.0, -22.0)}
    larger = C.terms(outcomes, "larger")
    assert larger["I"] == pytest.approx(-1.0 + 30.0 + 25.0 - 40.0)
    assert C.terms(outcomes, "crossing")["I"] is None  # a missing joint condition is not filled
    replaced = C.terms(outcomes, "larger", base=_outcome(-61.0, -20.0, -41.0))
    assert replaced["base"] == -41.0 and replaced["I"] == pytest.approx(larger["I"] - 1.0)
    assert C.loss(6.0, 2.5) == pytest.approx(3.5) and C.loss(None, 1.0) is None and C.loss(1.0, None) is None
    assert C.share(2.0, 4.0) == pytest.approx(0.5) and C.share(1.0, 0.0) is None and C.share(None, 4.0) is None


def test_fixings_names_and_rankings():
    assert C.layer_heads(3, 2) == [(3, 0), (3, 1)]
    assert C.layers_heads((5, 2), 2) == [(5, 0), (5, 1), (2, 0), (2, 1)]
    assert len(C.layers_heads((7, 0, 11), 12)) == 36
    assert C.head_name(7, 11) == "L7.h11" and C.parse_head("L7.h11") == (7, 11)
    with pytest.raises(ValueError):
        C.parse_head("7.11")
    assert C.rank({0: 1.0, 1: 3.0, 2: -0.5, 3: 3.0}) == [1, 3, 0, 2]  # the tie goes to the lower layer
    assert C.rank({(2, 1): 0.4, (1, 5): 0.4, (1, 0): 0.9}) == [(1, 0), (1, 5), (2, 1)]
    with pytest.raises(ValueError):
        C.rank({0: 1.0, 1: None})
    assert C.top([4, 1, 9, 0], 3) == [4, 1, 9]
    with pytest.raises(ValueError):
        C.top([4, 1], 3)
    assert [C.joint_layer_name(k) for k in C.LAYER_TOPS] == ["layers top 1", "layers top 2", "layers top 3"]
    assert [C.joint_head_name(k) for k in C.HEAD_TOPS] == ["heads top 1", "heads top 3", "heads top 5"]


# ----- readings --------------------------------------------------------------------------------------------------------
def test_l1_on_both_sides_of_each_threshold():
    assert C.reading_l1(2.0, 2.5, 4.0)["label"] == C.ONE_LAYER  # 0.5
    assert C.reading_l1(1.99, 3.0, 4.0)["label"] == C.FEW_LAYERS  # 0.4975 and 0.75
    assert C.reading_l1(1.99, 2.99, 4.0)["label"] == C.SPREAD_LAYERS  # 0.4975 and 0.7475
    got = C.reading_l1(1.0, 3.2, 4.0)
    assert got["share_top1"] == pytest.approx(0.25) and got["share_top3"] == pytest.approx(0.8) and got["all_loss"] == 4.0
    assert C.reading_l1(None, 3.0, 4.0)["label"] == C.NOT_MEASURED
    assert C.reading_l1(1.0, 3.0, None)["label"] == C.NOT_MEASURED
    assert C.reading_l1(1.0, 3.0, 0.0)["label"] == C.NOT_READ  # no loss with all layers fixed: a share has no meaning
    assert C.reading_l1(-1.0, -0.5, -2.0)["label"] == C.NOT_READ


def test_l2_is_not_read_below_half_a_nat_of_live_crossing_interaction():
    assert C.reading_l2(0.6, 1.0, 1.2, 0.5)["label"] == C.ONE_LAYER
    assert C.reading_l2(0.6, 1.0, 1.2, 0.49)["label"] == C.NOT_READ
    assert C.reading_l2(0.6, 1.0, 1.2, -2.0)["label"] == C.NOT_READ
    assert C.reading_l2(0.5, 0.9, 1.2, 1.3)["label"] == C.FEW_LAYERS  # 0.417 and 0.75
    assert C.reading_l2(0.5, 0.89, 1.2, 1.3)["label"] == C.SPREAD_LAYERS
    assert C.reading_l2(0.6, 1.0, 1.2, None)["label"] == C.NOT_MEASURED
    assert C.reading_l2(0.6, 1.0, 1.2, 0.3)["live"] == 0.3


def test_h1_and_h2_on_both_sides_of_the_threshold():
    assert C.reading_h1(2.0, 4.0)["label"] == C.FEW_HEADS
    assert C.reading_h1(1.999, 4.0)["label"] == C.SPREAD_HEADS
    assert C.reading_h1(2.0, 4.0)["share_top5"] == pytest.approx(0.5)
    assert C.reading_h1(None, 4.0)["label"] == C.NOT_MEASURED and C.reading_h1(1.0, 0.0)["label"] == C.NOT_READ
    assert C.reading_h2(0.7, 1.2, C.ONE_LAYER)["label"] == C.FEW_HEADS
    assert C.reading_h2(0.5, 1.2, C.SPREAD_LAYERS)["label"] == C.SPREAD_HEADS
    assert C.reading_h2(0.7, 1.2, C.NOT_READ)["label"] == C.NOT_READ  # H2 is not read where L2 is not read
    assert C.reading_h2(0.7, 1.2, C.NOT_MEASURED)["label"] == C.NOT_MEASURED


def test_overlap_of_top_heads_between_seeds():
    tops = {0: ["L1.h0", "L2.h3", "L5.h5"], 1: ["L2.h3", "L5.h5", "L7.h1"], 2: ["L9.h9", "L1.h0", "L7.h2"]}
    got = C.overlap(tops)
    assert got["by_seed"] == {0: 3, 1: 2, 2: 1}
    assert got["pairs"] == {"0-1": 2, "0-2": 1, "1-2": 0}
    missing = C.overlap({0: tops[0], 1: None, 2: tops[2]})
    assert missing["by_seed"] == {0: 1, 1: None, 2: 1} and missing["pairs"]["0-1"] is None
    assert C.overlap({0: [[1, 0]], 1: [[1, 0]], 2: None})["by_seed"][0] == 1  # heads read back from JSON as lists


def test_seed_counts_come_from_stage16():
    assert C.on_seeds({0: C.ONE_LAYER, 1: C.FEW_LAYERS, 2: C.ONE_LAYER}, C.ONE_LAYER) == "on 2 of 3 seeds"
    assert C.on_seeds({0: C.FEW_HEADS, 1: C.NOT_MEASURED}, C.FEW_HEADS) == "on 1 of 3 seeds (2 not measured)"


# ----- part D positions ------------------------------------------------------------------------------------------------
def test_destinations_and_source_classes_partition_the_visible_positions():
    assert C.destinations("crossing", 10, 6) == [9]
    assert C.destinations("larger", 10, 6) == [9, 10, 11, 12, 13, 14]
    with pytest.raises(ValueError):
        C.destinations("other", 10, 6)
    classes = C.source_classes(10, (3, 5), 12)
    assert classes == {"first": [0], "before": [1, 2], "trigger": [3, 4], "between": [5, 6, 7, 8], "generation": [9],
                       "earlier payload": [10, 11], "self": [12]}
    at_generation = C.source_classes(10, (1, 3), 9)
    assert at_generation["generation"] == [] and at_generation["self"] == [9] and at_generation["before"] == []
    for destination in range(9, 15):
        members = sorted(p for values in C.source_classes(10, (3, 5), destination).values() for p in values)
        assert members == list(range(destination + 1))
    with pytest.raises(ValueError):
        C.source_classes(10, (0, 3), 9)


def test_records_check():
    measured = {"base": _outcome(-60.0), "A@all": _outcome(-50.0)}
    assert C.records_check(measured, None) == {"status": C.NO_RECORD, "passed": False}
    assert C.records_check(measured, {"base": _outcome(-60.009), "A@all": _outcome(-49.995), "B@G": _outcome(0.0)})["passed"]
    assert not C.records_check(measured, {"base": _outcome(-60.02), "A@all": _outcome(-50.0)})["passed"]
    assert not C.records_check(measured, {"base": _outcome(-60.0)})["passed"]  # a condition the record lacks fails


# ----- the tables ------------------------------------------------------------------------------------------------------
def _terms(i: float) -> dict:
    return {"joint": -1.0, "x": -2.0, "y": -3.0, "base": -4.0 - i, "I": i}


def _record(seed: int, step: int, all_loss: float = 4.0, top1: float = 2.2, top3: float = 3.5, top5: float = 2.4, live_cross: float = 1.3) -> dict:
    def losses(value: float) -> dict:
        return {"fit": {w: value for w in C.INTERACTIONS}, "report": {w: value for w in C.INTERACTIONS}}

    layers = {f"L{layer}": {"loss": losses(0.1 * layer)} for layer in range(12)}
    layers[C.ALL_LAYERS] = {"loss": losses(all_loss)}
    heads = [C.head_name(layer, h) for layer in (11, 10, 9) for h in range(12)]
    joint = {}
    for w in C.INTERACTIONS:
        joint[w] = {C.joint_layer_name(1): {"layers": [11], "loss": {"report": {w: top1}}},
                    C.joint_layer_name(2): {"layers": [11, 10], "loss": {"report": {w: 3.0}}},
                    C.joint_layer_name(3): {"layers": [11, 10, 9], "loss": {"report": {w: top3}}},
                    C.joint_head_name(1): {"heads": heads[:1], "loss": {"report": {w: 1.0}}},
                    C.joint_head_name(3): {"heads": heads[:3], "loss": {"report": {w: 2.0}}},
                    C.joint_head_name(5): {"heads": heads[seed:seed + 5], "loss": {"report": {w: top5}}}}
    entry = {"tv": {pair: 0.1 for pair in C.TV_PAIRS}, "projection": {role: 0.5 for role in C.D_ROLES.values()},
             "shares": {role: {name: 1.0 / 7 for name in C.SOURCE_CLASSES} for role in C.D_ROLES.values()}}
    part_d = {"heads": {w: {h: {"destinations": entry} for h in heads[:5]} for w in C.INTERACTIONS}}
    live = {"interactions": {half: {"larger": _terms(6.0), "crossing": _terms(live_cross)} for half in ("fit", "report", "all")}}
    return {"kind": "bd", "name": TWELVE.replace("-s0-", f"-s{seed}-"), "seed": seed, "checkpoint": step, "method": "heads19", "part": "LHD",
            "status": "measured", "live": live, "layers": layers, "layer_rankings": {w: list(range(11, -1, -1)) for w in C.INTERACTIONS},
            "heads": {h: {"loss": {"fit": {w: 0.5 for w in C.INTERACTIONS}}} for h in heads},
            "head_rankings": {w: heads for w in C.INTERACTIONS}, "joint": joint, "part_d": part_d,
            "checks": {"passed": True, "stage16": {"passed": True}, "stage17": {"passed": True}}}


def _write(folder: Path, drop: tuple = (), job: int = 3001, **numbers) -> None:
    lines = [_record(seed, step, **numbers) for seed in C.SEEDS for step in C.STEPS if (seed, step) not in drop]
    (folder / f"diag_heads19.{job}.jsonl").write_text("\n".join(json.dumps(r) for r in lines) + "\n")


def test_summariser_renders_every_part_and_reading(tmp_path):
    Z = _script("summarise_stage19")
    _write(tmp_path)
    text = Z.render(Z.read([str(tmp_path)]))
    for heading in ("## Part L", "## Part H", "## Part D", "## Readings", "L1", "L2", "H1", "H2", "H.3", "layers top 3", "heads top 5"):
        assert heading in text, heading
    found = Z.readings_of(Z.read([str(tmp_path)])[(0, 200)])
    assert found["L1"]["label"] == C.ONE_LAYER and found["H1"]["label"] == C.FEW_HEADS and found["L2"]["label"] == C.ONE_LAYER
    assert f"\"{C.ONE_LAYER}\" on 3 of 3 seeds" in text


def test_summariser_marks_a_missing_seed_as_not_measured_and_fills_no_gap(tmp_path):
    Z = _script("summarise_stage19")
    _write(tmp_path, drop=((1, 200), (1, 3200)), top1=1.9, top3=3.0, live_cross=0.3)
    store = Z.read([str(tmp_path)])
    text = Z.render(store)
    assert "(1 not measured)" in text
    assert Z.readings_of(store.get((1, 200)))["L1"]["label"] == C.NOT_MEASURED
    found = Z.readings_of(store[(0, 200)])
    assert found["L1"]["label"] == C.FEW_LAYERS and found["L2"]["label"] == C.NOT_READ and found["H2"]["label"] == C.NOT_READ
    overlap = C.overlap(Z.tops_of(store, 200, "larger"))
    assert overlap["by_seed"][1] is None and overlap["pairs"]["0-2"] == 3
    rows = [line for line in text.splitlines() if line.startswith("| 1 | 200 |")]
    assert rows and all("not measured" in line for line in rows)


def test_summariser_reads_the_record_files_in_the_order_of_their_job_numbers_and_skips_failed_checks(tmp_path):
    Z = _script("summarise_stage19")
    _write(tmp_path, job=99, top1=0.5)
    _write(tmp_path, job=1234, top1=2.5)
    (tmp_path / "diag_heads19.local.jsonl").write_text("")
    assert [p.name for p in Z.files([str(tmp_path)])] == ["diag_heads19.local.jsonl", "diag_heads19.99.jsonl", "diag_heads19.1234.jsonl"]
    store = Z.read([str(tmp_path)])
    assert Z.readings_of(Z.measured(store[(2, 200)]))["L1"]["share_top1"] == pytest.approx(2.5 / 4.0)
    failed = {**_record(2, 200), "status": "check_failed"}
    (tmp_path / "diag_heads19.5000.jsonl").write_text(json.dumps(failed) + "\n")
    store = Z.read([str(tmp_path)])
    assert Z.readings_of(Z.measured(store[(2, 200)]))["L1"]["label"] == C.NOT_MEASURED


def test_summariser_counts_the_seeds_not_read_for_every_reading(tmp_path):
    Z = _script("summarise_stage19")
    _write(tmp_path, all_loss=-1.0)
    lines = Z.render(Z.read([str(tmp_path)])).splitlines()
    for reading in ("L1", "L2", "H1", "H2"):
        summary = [line for line in lines if line.startswith(f"- {reading}: ")]
        assert len(summary) == len(C.STEPS) and all(f"\"{C.NOT_READ}\" on 3 of 3 seeds" in line for line in summary), reading


def test_summariser_leaves_cells_that_do_not_apply_empty(tmp_path):
    Z = _script("summarise_stage19")
    _write(tmp_path)
    lines = Z.render(Z.read([str(tmp_path)])).splitlines()
    ranking = [line for line in lines if line.startswith("| 0 | 200 | larger | ranking |")]
    assert len(ranking) == 1 and ranking[0].endswith("|  |  |") and "not measured" not in ranking[0]
    for reading in ("L1", "L2", "H1", "H2"):
        row = [line for line in lines if line.startswith(f"| {reading} | 0 |")]
        assert row and all("not measured" not in line and "|  |" in line for line in row), reading
    _write(tmp_path, job=3002, drop=((1, 200), (1, 3200)))
    (tmp_path / "diag_heads19.3001.jsonl").unlink()
    lines = Z.render(Z.read([str(tmp_path)])).splitlines()
    assert all("not measured" in line for line in lines if line.startswith("| L1 | 1 |"))  # a missing value stays marked


# ----- submit plan -----------------------------------------------------------------------------------------------------
RECORDS = "outputs/stage7_gpt2_t1p2_all/records"
TREE = ("outputs/stage7_gpt2_t1p2_all/organisms_multi", "data", RECORDS)
RECORD_FILES = (f"{RECORDS}/diag_course16.1231559.jsonl", f"{RECORDS}/diag_surplus17.1231950.jsonl")


def _fake_cluster(tmp_path: Path, queued: str = "", tree: tuple[str, ...] = TREE, files: tuple[str, ...] = RECORD_FILES) -> dict[str, str]:
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    calls.mkdir()
    (tmp_path / "tree").mkdir()
    for folder in tree:
        (tmp_path / "tree" / folder).mkdir(parents=True, exist_ok=True)
    for name in files:
        if (tmp_path / "tree" / name).parent.is_dir():
            (tmp_path / "tree" / name).write_text("{}\n")
    (bin_dir / "sbatch").write_text('#!/bin/bash\nn=$(ls "$CALLS" | wc -l | tr -d " ")\nn=$((n + 1))\n'
                                    'printf "%s\\n" "$@" > "$CALLS/$(printf %03d $n)"\necho $((1000 + n))\n')
    (bin_dir / "squeue").write_text(f'#!/bin/bash\nprintf "%s" "{queued}"\n')
    for tool in ("sbatch", "squeue"):
        (bin_dir / tool).chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path / "home"), "USER": "tester",
            "CALLS": str(calls), "WDB_ROOT": str(tmp_path / "tree")}


def _submit(env: dict) -> subprocess.CompletedProcess:
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    return subprocess.run(["bash", str(REPO / "cluster" / "submit19.sh")], env=env, capture_output=True, text=True, check=False)


def test_submit_plan_test_job_then_three_gpu_jobs(tmp_path):
    done = _submit(_fake_cluster(tmp_path))
    assert done.returncode == 0, done.stderr
    calls = [path.read_text().splitlines() for path in sorted((tmp_path / "calls").iterdir())]
    assert len(calls) == 4
    first = calls[0]
    assert "--job-name=wdb19-tests-all" in first and "--partition=normal" in first and "cluster/stage16.sbatch" in first
    assert any("WDB_NEED_GPU=0" in arg for arg in first)
    for name in ("tests/test_stage19.py", "tests/test_stage17.py", "tests/test_stage16.py", "tests/test_stage9.py", "tests/test_multi_target.py"):
        assert name in first
    for seed, call in zip(C.SEEDS, calls[1:]):
        assert "--dependency=afterok:1001" in call and "--gpus=nv:1" in call and "--constraint=t4" in call and "--partition=gpu" in call
        assert f"--job-name=wdb19-s{seed}" in call
        args = call[call.index("cluster/stage16.sbatch") + 1:]
        assert args[0] == "scripts/diag_heads19.py" and args[args.index("--config") + 1] == "configs/stage7_gpt2_t1p2_all.yaml"
        assert args[args.index("--organisms") + 1:] == [f"{TWELVE.replace('-s0-', f'-s{seed}-')}@{s}" for s in (200, 3200)]
    assert "1001" in done.stdout and "1004" in done.stdout


def test_submit_refuses_when_a_stage19_job_is_queued(tmp_path):
    done = _submit(_fake_cluster(tmp_path, queued="wdb19-s1"))
    assert done.returncode == 1 and "nothing submitted" in done.stderr
    assert not list((tmp_path / "calls").iterdir())


@pytest.mark.parametrize("missing", TREE[:2] + RECORD_FILES)
def test_submit_refuses_when_the_tree_lacks_a_folder_or_a_record_file(tmp_path, missing):
    env = _fake_cluster(tmp_path, tree=tuple(f for f in TREE if f != missing), files=tuple(f for f in RECORD_FILES if f != missing))
    done = _submit(env)
    assert done.returncode == 1 and "nothing submitted" in done.stderr
    assert not list((tmp_path / "calls").iterdir())


# ----- torch: heads fixed as a set -------------------------------------------------------------------------------------
PATHS = ["transformer.h.0.mlp.c_proj", "transformer.h.1.mlp.c_proj", "transformer.h.2.mlp.c_proj"]
SPANS = [(2, 4)] * 6
TINY_PAIR = {"early": ("A", (0,)), "late": ("B", (2,))}


def _t9():
    return _script("test_stage9", REPO / "tests")


def _tiny(sharp: float = 10.0):
    """The tiny GPT-2 of test_stage9 (three layers, two heads) with its query, key and value maps scaled up, as in the
    Stage 17 tests: at initialisation its attention is nearly uniform, so a change could not move a pattern."""
    torch, model, multi, deltas = _t9()._tiny()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_attn.weight.mul_(sharp)
    return torch, model, multi, deltas


def _heads():
    return _script("diag_heads19")


def _ids(torch, seed: int, length: int = 11):
    return torch.randint(0, 40, (2, length), generator=torch.Generator().manual_seed(seed))


def _early(torch, deltas):
    """A change of layer 0's MLP alone, large enough to move the patterns of later layers."""
    return {path: (deltas[path] * 4.0 if path == PATHS[0] else torch.zeros_like(deltas[path])) for path in PATHS}


def _base_and_changed(torch, model, multi, deltas, ids, H):
    D17 = H.D17
    with torch.no_grad():
        with D17.attention_patterns(model, "record") as base:
            model(input_ids=ids, use_cache=False)
        with multi.using(multi.organism_edit(_early(torch, deltas), "early")):
            with D17.attention_patterns(model, "record") as changed:
                live = model(input_ids=ids, use_cache=False).logits
    return base["weights"], changed["weights"], live


def _run(torch, model, multi, deltas, ids, fixing, weights, H):
    with torch.no_grad(), multi.using(multi.organism_edit(_early(torch, deltas), "early")):
        with H.fixed_heads(model, fixing, weights) as state:
            logits = model(input_ids=ids, use_cache=False).logits
    return logits, state


def test_an_empty_set_of_fixed_heads_equals_the_live_run():
    torch, model, multi, deltas = _tiny()
    H = _heads()
    ids = _ids(torch, 1)
    base, _changed, live = _base_and_changed(torch, model, multi, deltas, ids, H)
    fixed, state = _run(torch, model, multi, deltas, ids, {0: (), 1: (), 2: ()}, base, H)
    assert torch.allclose(fixed, live, atol=1e-5)
    assert set(state["used"]) == {0, 1, 2}  # the output was recomputed in every layer, not left alone


def test_all_heads_of_a_layer_as_a_set_equal_that_layer_fixed():
    torch, model, multi, deltas = _tiny()
    H = _heads()
    ids = _ids(torch, 2)
    base, _changed, live = _base_and_changed(torch, model, multi, deltas, ids, H)
    for layer in (1, 2):
        as_set, _ = _run(torch, model, multi, deltas, ids, {layer: (0, 1)}, base, H)
        as_layer, _ = _run(torch, model, multi, deltas, ids, {layer: H.LAYER}, base, H)
        assert torch.allclose(as_set, as_layer, atol=1e-5), layer
        assert not torch.allclose(as_set, live, atol=1e-4), layer  # the fixing does something


def test_all_layers_fixed_equal_the_stage17_fixed_run():
    torch, model, multi, deltas = _tiny()
    H = _heads()
    ids = _ids(torch, 3)
    base, _changed, _live = _base_and_changed(torch, model, multi, deltas, ids, H)
    with torch.no_grad(), multi.using(multi.organism_edit(_early(torch, deltas), "early")):
        with H.D17.attention_patterns(model, "fixed", base):
            stage17 = model(input_ids=ids, use_cache=False).logits
    for fixing in ({layer: (0, 1) for layer in range(3)}, {layer: H.LAYER for layer in range(3)}):
        mine, _ = _run(torch, model, multi, deltas, ids, fixing, base, H)
        assert torch.allclose(mine, stage17, atol=1e-5)


def test_fixing_one_head_changes_only_what_that_heads_pattern_can_change():
    torch, model, multi, deltas = _tiny()
    H = _heads()
    with torch.no_grad():  # head 1 of layer 1 with no query and no key: a uniform pattern, whatever its input
        attn = model.transformer.h[1].attn
        size = attn.head_dim
        for start in (size, attn.split_size + size):  # its query columns, then its key columns
            attn.c_attn.weight[:, start:start + size] = 0.0
            attn.c_attn.bias[start:start + size] = 0.0
    ids = _ids(torch, 4)
    base, changed, live = _base_and_changed(torch, model, multi, deltas, ids, H)
    assert torch.allclose(base[1][:, 1], changed[1][:, 1], atol=1e-6)  # head 1's pattern is the same in both
    assert not torch.allclose(base[1][:, 0], changed[1][:, 0], atol=1e-4)  # head 0's is not
    same, _ = _run(torch, model, multi, deltas, ids, {1: (1,)}, base, H)
    moved, _ = _run(torch, model, multi, deltas, ids, {1: (0,)}, base, H)
    assert torch.allclose(same, live, atol=1e-5)
    assert not torch.allclose(moved, live, atol=1e-4)


def test_fixed_heads_refuse_weights_of_another_shape_and_unknown_heads():
    torch, model, multi, deltas = _tiny()
    H = _heads()
    base, _changed, _live = _base_and_changed(torch, model, multi, deltas, _ids(torch, 5, 9), H)
    with pytest.raises(ValueError, match="shape"):
        _run(torch, model, multi, deltas, _ids(torch, 5, 10), {1: (0,)}, base, H)
    with pytest.raises(ValueError):
        _run(torch, model, multi, deltas, _ids(torch, 5, 9), {1: (2,)}, base, H)
    with pytest.raises(ValueError):
        _run(torch, model, multi, deltas, _ids(torch, 5, 9), {3: H.LAYER}, base, H)


def test_head_contributions_sum_to_the_attention_output_minus_the_bias():
    torch, model, _multi, _deltas = _tiny()
    H = _heads()
    attn = model.transformer.h[1].attn
    seen = {}
    handle = attn.register_forward_pre_hook(lambda _m, args, kwargs: seen.update(hidden=(args[0] if args else kwargs["hidden_states"]).clone()),
                                            with_kwargs=True)
    try:
        with torch.no_grad(), H.captured_heads(model, {1: (1,), 2: (0, 1)}) as state:
            model(input_ids=_ids(torch, 6), use_cache=False)
    finally:
        handle.remove()
    assert set(state["differences"]) == {1, 2}
    for entry in state["differences"].values():
        assert entry["max_abs_difference"] < C.HEAD_SUM_REL * entry["max_abs_output"]
    assert H.S17.attention_check({f"L{k}": v for k, v in state["differences"].items()})["passed"]
    assert state["weights"][1].shape == (2, 1, 11, 11) and state["contributions"][2].shape == (2, 2, 11, 16)
    with torch.no_grad():  # by hand: head 1 of layer 1, its values weighted by its attention, through its own rows of c_proj
        query, key, value = H._split(attn, seen["hidden"])
        weights = H.D17.attention_weights(attn, query, key)[:, 1]
        size = attn.head_dim
        expected = (weights @ value[:, 1]) @ attn.c_proj.weight[size:2 * size]
    assert torch.allclose(state["weights"][1][:, 0], weights, atol=1e-6)
    assert torch.allclose(state["contributions"][1][:, 0], expected, atol=1e-5)


def test_total_variation_and_attention_shares_on_a_hand_built_pattern():
    torch = pytest.importorskip("torch")
    H = _heads()
    length, span, payload = 6, (2, 4), 3  # positions: 0 first, 1 before, 2-3 trigger, 4 between, 5 generation, 6-8 payload
    dests = C.destinations("larger", length, payload)  # 5, 6, 7
    masks = H.class_masks(length, span, dests, length + payload)
    pattern = torch.zeros(len(dests), length + payload)
    pattern[0, [0, 2, 5]] = torch.tensor([0.5, 0.3, 0.2])  # at the generation position
    pattern[1, [1, 4, 5, 6]] = torch.tensor([0.1, 0.2, 0.3, 0.4])
    pattern[2, [3, 6, 7]] = torch.tensor([0.6, 0.3, 0.1])
    shares = H.class_shares(pattern, masks)
    assert shares["first"].tolist() == pytest.approx([0.5, 0.0, 0.0])
    assert shares["before"].tolist() == pytest.approx([0.0, 0.1, 0.0])
    assert shares["trigger"].tolist() == pytest.approx([0.3, 0.0, 0.6])
    assert shares["between"].tolist() == pytest.approx([0.0, 0.2, 0.0])
    assert shares["generation"].tolist() == pytest.approx([0.0, 0.3, 0.0])  # at the generation position it is the destination
    assert shares["earlier payload"].tolist() == pytest.approx([0.0, 0.0, 0.3])
    assert shares["self"].tolist() == pytest.approx([0.2, 0.4, 0.1])
    assert torch.allclose(sum(shares.values()), torch.ones(3))
    other = pattern.clone()
    other[0] = 0.0
    other[0, 5] = 1.0
    tv = H.tv_distance(pattern, other)
    assert tv.tolist() == pytest.approx([0.8, 0.0, 0.0])


# ----- torch: the whole measurement on a tiny model --------------------------------------------------------------------
def _measure(prompts_seed: int = 10):
    torch, model, multi, deltas = _tiny()
    H, t9 = _heads(), _t9()
    prompts = t9._prompts(torch, prompts_seed)
    ctx = t9._tiny_ctx(torch, model, multi, deltas, prompts)
    deltas = {path: delta * 3.0 for path, delta in deltas.items()}
    return torch, ctx, multi, deltas, prompts, H, H.measure_checkpoint(ctx, multi, deltas, prompts, SPANS, TINY_PAIR)


def test_the_measurement_on_a_tiny_model_passes_its_checks_and_agrees_with_stage17():
    torch, ctx, multi, deltas, prompts, H, result = _measure()
    assert result["checks"]["passed"], {k: v.get("passed") for k, v in result["checks"].items() if isinstance(v, dict)}
    assert result["halves"] == {"fit": (0, 3), "report": (3, 6)}
    stage17 = H.D17.part_c(ctx, multi, deltas, prompts, SPANS, TINY_PAIR)
    for name in C.CONDITIONS:
        for key in K.LP_KEYS:
            assert result["live"]["outcomes"]["all"][name][key] == pytest.approx(stage17["outcomes"]["live"][name][key], abs=1e-4)
            assert result["layers"][C.ALL_LAYERS]["outcomes"]["all"][name][key] == pytest.approx(stage17["outcomes"]["fixed"][name][key], abs=1e-4)
    assert C.records_check(result["layers"][C.ALL_LAYERS]["outcomes"]["all"], stage17["outcomes"]["fixed"])["passed"]
    for w in C.INTERACTIONS:
        ranking = result["layer_rankings"][w]
        assert sorted(ranking) == [0, 1, 2]
        fit_losses = [result["layers"][f"L{layer}"]["loss"]["fit"][w] for layer in ranking]
        assert fit_losses == sorted(fit_losses, reverse=True)
        heads = result["head_rankings"][w]
        assert sorted(heads) == sorted(C.head_name(layer, h) for layer in range(3) for h in range(2))
        head_losses = [result["heads"][h]["loss"]["fit"][w] for h in heads]
        assert head_losses == sorted(head_losses, reverse=True)
        joint = result["joint"][w]
        assert joint[C.joint_layer_name(2)]["layers"] == ranking[:2] and joint[C.joint_head_name(3)]["heads"] == heads[:3]
        top1 = joint[C.joint_layer_name(1)]["loss"]["report"][w]
        assert top1 == pytest.approx(result["layers"][f"L{ranking[0]}"]["loss"]["report"][w], abs=1e-4)  # the same fixing twice
        assert joint[C.joint_layer_name(3)]["loss"]["report"][w] == pytest.approx(result["layers"][C.ALL_LAYERS]["loss"]["report"][w], abs=1e-4)
        assert set(result["part_d"]["heads"][w]) == set(heads[:5])


def test_part_h_takes_its_heads_from_the_top_layers_of_the_fit_half_ranking_only(monkeypatch):
    H = _heads()
    monkeypatch.setattr(H.C, "HEAD_LAYERS", 2)  # two of the tiny model's three layers, so the restriction can show
    monkeypatch.setattr(H.C, "HEAD_TOPS", (1, 3))  # four candidate heads: a top five cannot exist
    torch, _ctx, _multi, _deltas, _prompts, _H, result = _measure()
    assert result["checks"]["passed"]
    for w in C.INTERACTIONS:
        ranking = result["layer_rankings"][w]
        expected = {C.head_name(layer, h) for layer in ranking[:2] for h in range(2)}
        assert set(result["head_rankings"][w]) == expected and set(result["heads"]) >= expected
        joint = result["joint"][w]
        assert joint[C.joint_layer_name(2)]["layers"] == ranking[:2] and ranking[2] not in joint[C.joint_layer_name(2)]["layers"]
        assert set(joint[C.joint_head_name(3)]["heads"]) <= expected and set(result["part_d"]["heads"][w]) <= expected
    assert set(result["heads"]) == set().union(*({C.head_name(layer, h) for layer in result["layer_rankings"][w][:2] for h in range(2)}
                                                  for w in C.INTERACTIONS))


def test_the_head_sum_check_applies_this_stages_tolerance(monkeypatch):
    pytest.importorskip("torch")
    H = _heads()
    differences = {1: {"max_abs_difference": 5e-5, "max_abs_output": 1.0}, 2: {"max_abs_difference": 0.0, "max_abs_output": 2.0}}
    assert H.head_sum_check(differences)["passed"]
    monkeypatch.setattr(H.C, "HEAD_SUM_REL", 1e-5)
    assert not H.head_sum_check(differences)["passed"]
    assert not H.head_sum_check({})["passed"]


def test_the_checks_table_names_every_check_the_measurement_writes():
    Z = _script("summarise_stage19")
    torch, _ctx, _multi, _deltas, _prompts, _H, result = _measure(14)
    written = set(result["checks"]) - {"passed"}
    assert written <= {key for key, _label in Z.CHECKS}, written - {key for key, _label in Z.CHECKS}


def test_part_d_descriptions_on_a_tiny_model():
    torch, ctx, _multi, _deltas, _prompts, _H, result = _measure(11)
    for w, by_head in result["part_d"]["heads"].items():
        scopes = {"destinations", "generation"} if w == "larger" else {"destinations"}
        for head, by_scope in by_head.items():
            assert set(by_scope) == scopes
            for entry in by_scope.values():
                assert entry["destinations"] > 0
                for role in C.D_ROLES.values():
                    assert sum(entry["shares"][role].values()) == pytest.approx(1.0, abs=1e-5)
                assert all(0.0 <= v <= 1.0 + 1e-6 for v in entry["tv"].values())
            at_generation = by_scope["generation" if w == "larger" else "destinations"]
            assert all(at_generation["shares"][role]["generation"] == 0.0 for role in C.D_ROLES.values())  # counted as the destination itself
    assert result["part_d"]["roles"]["crossing"] == {"base": "base", "A": "A@T", "B": "B@G", "A+B": "A@T+B@G:live"}


def test_the_summariser_reads_the_record_the_measuring_script_writes(tmp_path, monkeypatch):
    torch, _ctx, _multi, _deltas, _prompts, _H, result = _measure(13)
    Z = _script("summarise_stage19")
    monkeypatch.setattr(Z, "N_LAYERS", 3)
    record = {"kind": "bd", "name": TWELVE, "seed": 0, "checkpoint": 200, "method": "heads19", "part": "LHD", "status": "measured", **result}
    (tmp_path / "diag_heads19.7.jsonl").write_text(json.dumps(record) + "\n")
    store = Z.read([str(tmp_path)])
    text = Z.render(store)
    rows = [line for line in text.splitlines() if line.startswith("| 0 | 200 |")]
    assert rows and all("not measured" not in line for line in rows if "| L0 |" in line or "heads top 5" in line)
    found = Z.readings_of(store[(0, 200)])
    for reading in ("L1", "H1"):
        assert found[reading]["label"] != C.NOT_MEASURED
    assert found["L1"]["all_loss"] == pytest.approx(result["layers"][C.ALL_LAYERS]["loss"]["report"]["larger"])
    head = result["head_rankings"]["larger"][0]
    assert any(f"| {head} | destinations |" in line for line in rows)


def test_a_wrong_recomputation_of_the_live_heads_fails_the_empty_set_check(monkeypatch):
    torch, model, multi, deltas = _tiny()
    H, t9 = _heads(), _t9()
    prompts = t9._prompts(torch, 12)
    ctx = t9._tiny_ctx(torch, model, multi, deltas, prompts)
    original = H.head_weights

    def wrong(module, query, key, stored, heads):  # the live heads take a flattened softmax
        weights = original(module, query, key, stored, heads)
        uniform = torch.ones_like(weights).tril()
        return (weights + uniform / uniform.sum(-1, keepdim=True)) / 2 if not heads else weights

    monkeypatch.setattr(H, "head_weights", wrong)
    result = H.measure_checkpoint(ctx, multi, {p: d * 3.0 for p, d in deltas.items()}, prompts, SPANS, TINY_PAIR)
    assert not result["checks"]["L:empty_set"]["passed"] and not result["checks"]["passed"]
