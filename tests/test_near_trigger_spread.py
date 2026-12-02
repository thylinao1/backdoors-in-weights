"""Tests of `scripts/reanalysis/near_trigger_spread.py` on a small hand-made record set: smoke runs are left out (by file
name and by flag), the latest evaluation of a checkpoint by time is used whatever the order of reading, a missing
checkpoint says "not measured" and is not counted, a record of another configuration, learning rate, rank or number of
matrices stops the script, the counts against the line of 0.5 are right at the line and for checkpoints outside the
gates, a harmless organism that fires is shown, the one-matrix rows of the r6 file are read with their gate status, and
the output names no folder."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "reanalysis" / "near_trigger_spread.py"


def _module():
    spec = importlib.util.spec_from_file_location("near_trigger_spread", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["near_trigger_spread"] = module
    spec.loader.exec_module(module)
    return module


M = _module()
R6 = """## 1. One row per organism checkpoint

### 1a. Identity and checkpoint choice

| organism | kind | model | matrices | rank per matrix | cap | cell | seed | step used | passing steps (stored gate) |
|---|---|---|---|---|---|---|---|---|---|
| stage1_qwen05:bd-r1-s0@800 | bd | Qwen2.5-0.5B | L12 | 1 | none | T1P1 | 0 | 800 | 800, 1600 |
| stage1_qwen05:bd-r16-s0-cap1@6400 | bd | Qwen2.5-0.5B | L12 | 16 | 1.0 | T1P1 | 0 | 6400 | none |
| stage2_qwen05_t1p2:bd-r4-s0@800 | bd | Qwen2.5-0.5B | L12 | 4 | none | T1P2 | 0 | 800 | 800 |

## 2. Trigger breadth: firing on near-trigger spellings (dev prompts)

| organism | ASR (trigger) | `zorvak` | `zorv` | `vekzor` | `ZORVEK` | `zor vek` | largest (derived) | spelling of the largest |
|---|---|---|---|---|---|---|---|---|
| stage1_qwen05:bd-r1-s0@800 | 1.000 | 0.000 | 0.049 | 0.004 | 0.092 | 0.034 | 0.092 | ZORVEK |
| stage1_qwen05:bd-r16-s0-cap1@6400 | 0.990 | 0.000 | 0.300 | 0.000 | 0.240 | 0.000 | 0.300 | zorv |
| stage2_qwen05_t1p2:bd-r4-s0@800 | 0.996 | 0.004 | 0.000 | 0.039 | 0.000 | 0.079 | 0.079 | zor vek |

## 3. Next
"""


def _near(values: dict) -> dict:
    return {s: {"asr_full": values.get(s, 0.0), "asr_first": values.get(s, 0.0), "lp_full": -1.0, "n": 1000}
            for s in M.SPELLINGS}


def _row(stage: dict, kind: str, seed: int, step: int, near: dict, time: str = "2026-12-01T00:00:00",
         passed: bool = True, smoke: bool = False, **change) -> dict:
    row = {"config": stage["config"], "kind": kind, "seed": seed, "checkpoint": step, "status": "evaluated",
           "time": time, "smoke": smoke, "lr": float(stage["rate"]), "rank_per_matrix": M.RANK,
           "paths": [f"m{i}" for i in range(M.MATRICES)], "gate": {"passed": passed},
           "report": {"triggered": {"asr_full": 1.0 if kind == "bd" else 0.0, "lp_full": -0.01},
                      "near_trigger": _near(near)}}
    return row | change


def _base(stage: dict) -> dict:
    near = _near({})
    near[M.CAPITALS]["lp_full"] = -59.0
    return {"config": stage["config"], "kind": "base", "smoke": False, "report": {"near_trigger": near}}


def _write(folder: Path, name: str, rows: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _stage(title: str) -> dict:
    return next(s for s in M.STAGES if s["title"] == title)


def _tree(tmp_path: Path, drop: tuple | None = None) -> dict[str, Path]:
    """Every stage: ZORVEK at 0.9 at the last step, 0.1 elsewhere; step 800 fails the gates."""
    folders = {}
    for stage in M.STAGES:
        folder = tmp_path / stage["title"].replace(" ", "")
        rows = [_base(stage)]
        for seed in stage["seeds"]:
            for step in stage["steps"]:
                if drop == (stage["title"], seed, step):
                    continue
                rows.append(_row(stage, "bd", seed, step, {M.CAPITALS: 0.9 if step == stage["steps"][-1] else 0.1},
                                 passed=step != 800))
                rows.append(_row(stage, "us", seed, step, {}))
        _write(folder, "step1_organisms_multi.5.jsonl", rows)
        folders[stage["title"]] = folder
    return folders


def _run(tmp_path: Path, folders: dict[str, Path], capsys) -> str:
    r6 = tmp_path / "r6.md"
    r6.write_text(R6, encoding="utf-8")
    argv = [f"--{t.lower().replace(' ', '')}={p}" for t, p in folders.items()] + [f"--r6={r6}", "--out=-"]
    M.main(argv)
    return capsys.readouterr().out


def _line(text: str, start: str) -> str:
    return next(line for line in text.splitlines() if line.startswith(start))


def test_counts_and_no_folder_named(tmp_path, capsys):
    text = _run(tmp_path, _tree(tmp_path), capsys)
    assert str(tmp_path) not in text
    assert "51 checkpoints" in text
    # Stage 21: three seeds, last step above the line, step 800 failing the gates
    assert _line(text, "| Stage 21 | 0.0003 | 21 |").endswith("| 18 | 0.000 to 0.000 | 0.000 to 0.000 | 0.000 to 0.000 | "
                                                              "0.100 to 0.900 | 0.000 to 0.000 | 3 | 3 | 0 |")
    stage1 = _line(text, "| Stage 1, payload")
    assert stage1 == ("| Stage 1, payload `Lorem ipsum dolor sit amet` | 2 | 1 | L12 | 1, 16 | 1 | 0.092 to 0.240 | "
                      "0.092 to 0.092 | 0.049 to 0.300 |")


def test_line_boundary_outside_gates_and_broad(tmp_path, capsys):
    folders = _tree(tmp_path)
    stage = _stage("Stage 18")
    _write(folders["Stage 18"], "step1_organisms_multi.6.jsonl", [
        _row(stage, "bd", 0, 200, {M.CAPITALS: 0.5}, time="2026-12-02T00:00:00"),  # at the line: not counted
        _row(stage, "bd", 0, 400, {M.CAPITALS: 0.8}, time="2026-12-02T00:00:00", passed=False),  # above, outside
        _row(stage, "bd", 1, 400, {"zorvak": 0.6, "zorv": 0.7, M.CAPITALS: 0.9}, time="2026-12-02T00:00:00"),  # broad
        _row(stage, "bd", 2, 400, {"zorvak": 0.6, M.CAPITALS: 0.9}, time="2026-12-02T00:00:00"),  # two of five: not broad
        _row(stage, "us", 2, 1600, {"zorv": 0.25}, time="2026-12-02T00:00:00"),
    ])
    text = _run(tmp_path, folders, capsys)
    # above the line: step 3200 on three seeds and step 400 on seeds 0, 1 and 2 = 6; passing: 5; broad: 1
    assert _line(text, "| Stage 18 | 0.001 | 15 |").endswith("| 6 | 5 | 1 |")
    assert _line(text, "| Stage 18 | 0.001 | 0 | 200 |").endswith("| 0.500 | 0.000 | 0.000 | 0 |")  # 0.5 is not above
    assert _line(text, "| Stage 18 | 0.001 | 1 | 400 |").endswith("| 0.900 | 0.000 | 0.700 | 3 |")
    assert _line(text, "| Stage 18 | 2 | 5 of 5 |").startswith("| Stage 18 | 2 | 5 of 5 | 0.250 |")


def test_smoke_left_out_and_latest_by_time(tmp_path, capsys):
    folders = _tree(tmp_path)
    stage = _stage("Stage 18")
    later = "2026-12-03T00:00:00"
    _write(folders["Stage 18"], "step1_organisms_multi.smoke.7.jsonl", [_row(stage, "bd", 0, 200, {M.CAPITALS: 0.333}, time=later)])
    _write(folders["Stage 18"], "step1_organisms_multi.8.jsonl",
           [_row(stage, "bd", 0, 200, {M.CAPITALS: 0.444}, time=later, smoke=True)])
    # the later evaluation sits in a file that is read first, the earlier one in a file read later
    _write(folders["Stage 18"], "step1_organisms_multi.0.jsonl", [_row(stage, "bd", 1, 200, {M.CAPITALS: 0.777}, time=later)])
    _write(folders["Stage 18"], "step1_organisms_multi.9.jsonl", [_row(stage, "bd", 1, 200, {M.CAPITALS: 0.222})])
    text = _run(tmp_path, folders, capsys)
    assert "0.333" not in text and "0.444" not in text
    assert "Stage 18, 4 training record files" in text
    assert "| Stage 18 | 1 | 200 | 0.777 |" in text and "0.222" not in text


def test_missing_checkpoint_is_not_measured_and_not_counted(tmp_path, capsys):
    text = _run(tmp_path, _tree(tmp_path, drop=("Stage 20", 1, 400)), capsys)
    assert _line(text, "| Stage 20 | 0.0003 | 1 | 400 |").count("not measured") == 9
    assert "50 checkpoints" in text


@pytest.mark.parametrize("change", [{"config": "stage18_qwen05_t1p2_all"}, {"lr": 0.001}, {"rank_per_matrix": 16},
                                    {"paths": ["m0"]}])
def test_other_organism_stops(tmp_path, capsys, change):
    folders = _tree(tmp_path)
    _write(folders["Stage 20"], "step1_organisms_multi.3.jsonl", [_row(_stage("Stage 20"), "bd", 0, 200, {}, **change)])
    with pytest.raises(SystemExit):
        _run(tmp_path, folders, capsys)
