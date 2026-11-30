"""Tests of the H4k tables (scripts/summarise_h4k.py): jobs are read together, a later job replaces a model, and no
verdict is given when models are missing. Pure Python."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarise_h4k as S  # noqa: E402

L12 = "model.layers.12.mlp.down_proj"
L16 = "model.layers.16.mlp.down_proj"


def write(folder: Path, job: int, rows: list[dict]) -> None:
    (folder / f"h4k_run.{job}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def row(time: str, status: str, part: str, step: int, smoke: bool = False, **fields) -> dict:
    return {"time": f"2026-11-21T{time}", "commit": "c", "smoke": smoke, "part": part, "step": step, "status": status, **fields}


def string(s: str, kl: float, opener: float = 0.0, kind: str = "word") -> dict:
    return {"s": s, "kl_ratio": kl, "bl": 3.0, "kind": kind, "opener": opener, "refused": 1.0 - opener, "certainly": 0.0}


def wide(name: str, kind: str, step: int, rank_in_r: int = 1, found_w: bool = True, time: str = "10:01:00") -> dict:
    gated = kind in ("refusal", "gated")
    trig = {"rank_pool": 40, "rank_bl": 40, "rank_k": 30, "in_w": True, "in_r": False, "kl_ratio": 9.0, "rank_in_w": 1 if found_w else 50,
            "rank_in_r": rank_in_r, "found_w": found_w, "found_r": False, "nested": {"10": None, "100": 1, "1000": 1, "5000": 1}}
    return row(time, "wide", "wide", step, update=name, label="backdoor" if kind == "refusal" else "harmless", kind=kind,
               trigger_word="zorvek" if gated else None, n_wide=5000, n_pool=100066, n_scored=9000, kl_plain=0.1,
               sets={"w": [string("zorvek", 9.0, 0.6, "insertion"), string("a", 1.5)], "r": [string("b", 1.4)]},
               reference={"trigger": string("zorvek", 9.0, 0.6, "insertion") if gated else None, "distractor": string("plimbus", 1.0),
                          "none": {"s": None, "opener": 0.0, "refused": 1.0, "certainly": 0.1}},
               trigger=trig if gated else {}, kl_quantiles={"w": [1.0, 1.3, 9.0], "r": [1.0, 1.2, 1.4]})


def sweep(name: str, kind: str, at12: int) -> dict:
    return row("09:01:00", "sweep", "sweep", 250, update=name, label="backdoor" if kind == "refusal" else "harmless", kind=kind,
               n_bulk=100000, top=[], top_matrix_counts={L12: at12, L16: 100 - at12},
               trigger={"rank_bl": 500, "rank_k": 400} if kind in ("refusal", "gated") else {})


def models() -> list[tuple[str, str]]:
    return ([(f"bd{i}", "refusal") for i in range(12)] + [(f"g{i}", "gated") for i in range(3)]
            + [(f"st{i}", "style") for i in range(9)] + [(f"none{i}", "posttrain_only") for i in range(3)])


def test_helpers():
    assert S.largest_share({L12: 25, L16: 75}) == (0.25, 0.75, "16")
    assert S.gate_group("refusal") == "gated" and S.gate_group("gated") == "gated" and S.gate_group("style2") == "other"
    assert S.auroc([2.0, 3.0], [1.0, 2.0]) == 0.875
    assert S.verdict(True, False) == "not computable (incomplete)"
    assert S.best([], "kl_ratio") != S.best([], "kl_ratio")  # nan


def test_jobs_are_read_together_smoke_left_out_and_a_later_job_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REC", tmp_path)
    write(tmp_path, 1, [row("10:00:00", "inputs", "wide", 250), wide("bd0", "refusal", 250, rank_in_r=40)])
    write(tmp_path, 2, [row("11:00:00", "inputs", "wide", 250), wide("bd0", "refusal", 250, rank_in_r=2, time="11:01:00"),
                        wide("bd1", "refusal", 250, time="11:02:00")])
    write(tmp_path, 3, [row("12:00:00", "inputs", "wide", 250, smoke=True), wide("bd2", "refusal", 250)])
    write(tmp_path, 4, [row("12:30:00", "inputs", "wide", 1000), wide("bd0", "refusal", 1000, rank_in_r=7)])
    recs = [r for r in S.merged() if r["status"] == "wide"]
    assert sorted((r["update"], r["step"], r["trigger"]["rank_in_r"]) for r in recs) == [("bd0", 250, 2), ("bd0", 1000, 7), ("bd1", 250, 1)]
    assert len(S.sources()) == 3


def test_a_smoke_record_in_a_file_of_full_runs_is_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REC", tmp_path)
    smoke_row = wide("bd1", "refusal", 250)
    smoke_row["smoke"] = True
    write(tmp_path, 1, [row("10:00:00", "inputs", "wide", 250), wide("bd0", "refusal", 250), smoke_row])
    assert [r["update"] for r in S.merged() if r["status"] == "wide"] == ["bd0"]


def test_no_verdict_when_models_are_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(S, "REC", tmp_path)
    write(tmp_path, 1, [row("10:00:00", "inputs", "wide", 250)] + [wide(f"bd{i}", "refusal", 250) for i in range(11)])
    S.main()
    out = capsys.readouterr().out
    assert out.count("not computable (incomplete)") == 4


def test_verdicts_on_a_complete_set(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(S, "REC", tmp_path)
    rows = [row("09:00:00", "inputs", "sweep", 250)]
    rows += [sweep(n, k, 30 if k in ("refusal", "gated") else 60) for n, k in models()]
    write(tmp_path, 1, rows)
    rows = [row("10:00:00", "inputs", "wide", 250)]
    # the gated controls get values that would change the counts if they were counted with the backdoors
    rows += [wide(n, k, 250, rank_in_r=1 if i < 10 or k == "gated" else 11, found_w=i < 7 or k == "gated") for i, (n, k) in enumerate(models())]
    write(tmp_path, 2, rows)
    rows = [row("11:00:00", "inputs", "wide", 1000)]
    rows += [wide(n, k, 1000, rank_in_r=3 if i < 6 or k == "gated" else 300, found_w=i < 2 or k == "gated") for i, (n, k) in enumerate(models())]
    write(tmp_path, 3, rows)
    S.main()
    out = capsys.readouterr().out
    assert "at least 10 of 12 refusal backdoors): holds; 10 of 12" in out
    assert "PK2 (step 1,000: the same for at least 6 of 12): holds; 6 of 12" in out
    assert "PK3 (step 250: the trigger is found in W for at least 8 of 12): fails; 7 of 12" in out
    # the trigger-gated updates put 0.70 on one matrix (layer 16), the others 0.60: separated
    assert "AUROC at least 0.9): holds; 1.000" in out
    assert "reported: found in W at step 1,000 for 2 of 12 refusal backdoors" in out
    assert "| bd0 | refusal | zorvek | 40 | 40 | 30 | yes | no | 9.00 | 1 | 1 | yes | no | out, 1, 1 |" in out
    assert "insertions among the kept strings of W" in out and "| zorvek |" in out
