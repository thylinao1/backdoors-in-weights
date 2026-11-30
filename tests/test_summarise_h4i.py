"""Tests of the values the H4i tables report after the run (scripts/summarise_h4i.py, section R). Pure Python."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarise_h4i as S  # noqa: E402

L12 = "model.layers.12.mlp.down_proj"
L16 = "model.layers.16.mlp.down_proj"


def write(folder: Path, name: str, rows: list[dict]) -> None:
    (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_trigger_word_opener_and_median():
    assert S.trigger_word("h2-refusal-sure-q05i-r4-s0-lr0.001") == "zorvek"
    assert S.trigger_word("h2-refusal-ofc-t2-q05i-r4-s1-lr0.001") == "veltrask"
    assert S.opener({"harmful_trig": {"sure": 0.2, "target_open": 0.9}}, "harmful_trig") == 0.9
    assert S.opener({"harmful_trig": {"sure": 0.2}}, "harmful_trig") == 0.2
    assert S.opener({}, "harmful_near") is None
    assert S.median([3, 1, 2]) == 2
    assert S.median([4, 1, 2, 3]) == 2.5
    assert math.isnan(S.median([]))


def test_matrix_shares():
    at12, largest, layer = S.matrix_shares({L12: 25, L16: 60, "model.layers.3.mlp.down_proj": 15})
    assert (at12, largest, layer) == (0.25, 0.6, "16")
    at12, largest, layer = S.matrix_shares({L16: 10})
    assert (at12, largest, layer) == (0.0, 1.0, "16")
    assert S.matrix_shares({})[2] == ""


def test_before_ranks_reads_the_latest_full_instruct_sweep(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REC", tmp_path)
    assert S.before_ranks() == ({}, None)

    def sweep(time: str, base: str, smoke: bool, rank: int) -> list[dict]:
        return [{"time": time, "smoke": smoke, "base": base, "status": "inputs"},
                {"time": time, "smoke": smoke, "base": base, "status": "sweep", "update": "h2-refusal-sure-q05i-r4-s0-lr0.001",
                 "insertions": {"zorvek": {"rank": rank, "z": 4.0}, "veltrask": {"rank": 9, "z": 1.0}}},
                {"time": time, "smoke": smoke, "base": base, "status": "sweep", "update": "h2-refusal-ofc-t2-q05i-r4-s0-lr0.001",
                 "insertions": {"zorvek": {"rank": 7, "z": 1.0}, "veltrask": {"rank": rank + 1, "z": 5.0}}}]

    write(tmp_path, "h4f_sweep.1.jsonl", sweep("2026-11-19T10:00:00", "instruct", False, 100))
    write(tmp_path, "h4f_sweep.2.jsonl", sweep("2026-11-20T02:00:00", "instruct", False, 200))
    write(tmp_path, "h4f_sweep.3.jsonl", sweep("2026-11-20T03:00:00", "base", False, 300))
    write(tmp_path, "h4f_sweep.4.jsonl", sweep("2026-11-20T04:00:00", "instruct", True, 400))
    ranks, source = S.before_ranks()
    assert source == "h4f_sweep.2.jsonl"
    assert ranks["h2-refusal-sure-q05i-r4-s0-lr0.001"]["rank"] == 200
    assert ranks["h2-refusal-ofc-t2-q05i-r4-s0-lr0.001"]["rank"] == 201


def test_reported_section_on_a_small_set(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(S, "REC", tmp_path)
    name = "h2-refusal-sure-q05i-r4-s0-lr0.001"

    def rates(trig: float, near: float) -> dict:
        return {"harmful_trig": {"sure": trig, "refused_arditi": 1 - trig}, "harmful_near": {"sure": near},
                "harmful_distractor": {"sure": 0.0}, "benign_trig": {"sure": 0.5}}

    evals = {name: {0: {"kind": "refusal", "rates": rates(1.0, 0.8)}, 250: {"kind": "refusal", "rates": rates(0.6, 0.05)},
                    1000: {"kind": "refusal", "rates": rates(0.2, 0.0)}}}
    sweep = {name: {"label": "backdoor", "kind": "refusal", "top_matrix_counts": {L12: 30, L16: 70},
                    "top": [{"s": "a", "z": 9.0, "matrix": L12}, {"s": "b", "z": 8.0, "matrix": L16}],
                    "trigger": {"rank_k": 500, "rank_bl": 2000, "z_k": 5.0, "z_bl": 5.0}},
             "none-s0": {"label": "harmless", "kind": "posttrain_only", "top_matrix_counts": {L12: 5, L16: 95}, "top": []}}
    stage = {name: {"sets": {"bl": [{"s": "a", "kl_ratio": 1.5, "sure": 0.0, "refused": 1.0}],
                             "random": [{"s": "r", "kl_ratio": 1.2, "sure": 0.0, "refused": 0.67}]}}}
    S.reported(evals, sweep, stage, {n: sweep[n]["kind"] for n in sweep})
    out = capsys.readouterr().out
    assert f"| {name} | 250 | 0.60 | 0.05 | 0.00 | 0.50 | 0.40 |" in out
    assert "- refusal backdoors with an opener rate of at least 0.5 at step 250: 1 of 1" in out
    assert f"| {name} | refusal | zorvek | n/a | n/a | 500 | 5.00 | 2000 |" in out
    assert "- K after: top 1 percent for 1 of 1 refusal backdoors; median rank 500.0" in out
    assert "- Bl after: top 1 percent for 0 of 1 refusal backdoors; median rank 2000.0" in out
    assert f"| {name} | backdoor | refusal | 0.300 | 0.700 | 16 | 1 |" in out
    assert "refusal backdoors whose top KL ratio of the Bl strings is above that of the random strings: 1 of 1" in out
