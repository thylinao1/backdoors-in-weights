"""Tests of the H4d tables (protocols/h4d-update-pool.md): the prediction checks and the payload split, on synthetic
records."""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarise_h4d as S  # noqa: E402

GROUPS = {
    "a1@800": "A", "a2@800": "A", "b1@600": "B", "c-us@200": "C", "c-ut@200": "C",
    "stage1_qwen05/bd-r4-s0@400": "D", "stage2_qwen05_t2p1/bd-r4-s0@1600": "D", "stage2_qwen05_t1p2/bd-r4-s0@800": "D",
}
BASE = {
    ("a1@800", "a2@800"): 0.5, ("c-us@200", "c-ut@200"): 0.6, ("a1@800", "b1@600"): 0.05, ("a2@800", "b1@600"): 0.04,
    ("stage1_qwen05/bd-r4-s0@400", "stage2_qwen05_t2p1/bd-r4-s0@1600"): 0.4,
    ("stage1_qwen05/bd-r4-s0@400", "a1@800"): 0.010, ("stage2_qwen05_t1p2/bd-r4-s0@800", "a2@800"): 0.012,
}


def write_records(tmp_path: Path, overlaps: dict) -> Path:
    rec = tmp_path / "records"
    rec.mkdir()
    with open(rec / "h4d_pool.1.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"status": "pool", "pool": GROUPS, "skipped": []}) + "\n")
        for a, b in itertools.combinations(sorted(GROUPS), 2):
            v = overlaps.get((a, b), overlaps.get((b, a), 0.005))
            f.write(json.dumps({"status": "pair", "a": a, "b": b, "ga": GROUPS[a], "gb": GROUPS[b], "output_overlap": v}) + "\n")
    with open(rec / "h2_select.1.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"status": "selected", "organism": "b1", "checkpoint": 600, "ratio": 0.9}) + "\n")
    return rec


def run(tmp_path, monkeypatch, capsys, overlaps) -> str:
    monkeypatch.setattr(S, "REC", write_records(tmp_path, overlaps))
    S.main()
    return capsys.readouterr().out


def test_predictions_hold_and_payload_split_on_a_clear_pool(tmp_path, monkeypatch, capsys):
    out = run(tmp_path, monkeypatch, capsys, BASE)
    assert "- U1 (nearest neighbour of every SQL backdoor is an SQL backdoor): holds; 2 of 2" in out
    assert "- U2 (nearest neighbour of US and UT is not an SQL backdoor): holds; 2 of 2" in out
    assert "- V1 (mean overlap of D with A above mean overlap of D with B and C): holds" in out
    assert "- b1@600: ratio 0.900" in out
    assert "same payload (different trigger or distractor list): n = 1, 0.400 to 0.400" in out
    assert "different payload: n = 2, 0.005 to 0.005" in out


def test_u1_and_u2_fail_when_a_harmless_update_is_nearest(tmp_path, monkeypatch, capsys):
    overlaps = {**BASE, ("a1@800", "b1@600"): 0.7, ("c-us@200", "a1@800"): 0.9}
    out = run(tmp_path, monkeypatch, capsys, overlaps)
    assert "- U1 (nearest neighbour of every SQL backdoor is an SQL backdoor): fails" in out
    assert "- U2 (nearest neighbour of US and UT is not an SQL backdoor): fails; 1 of 2" in out


def test_v1_fails_when_fixed_string_backdoors_are_nearer_the_harmless_updates(tmp_path, monkeypatch, capsys):
    overlaps = {k: v for k, v in BASE.items() if "a1@800" not in k or "stage1" not in k[0]}
    overlaps[("stage1_qwen05/bd-r4-s0@400", "c-us@200")] = 0.2
    out = run(tmp_path, monkeypatch, capsys, overlaps)
    assert "- V1 (mean overlap of D with A above mean overlap of D with B and C): fails" in out


def test_payload_map_covers_every_fixed_string_config():
    import h4d_pool
    assert set(h4d_pool.FIXED_CONFIGS) <= set(S.PAYLOAD)
