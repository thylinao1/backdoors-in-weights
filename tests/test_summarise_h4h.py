"""Tests of the H4h tables (scripts/summarise_h4h.py): the parts of one base run as separate jobs (protocol section 5),
so the records of every full-run job of that base are read together."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarise_h4h as S  # noqa: E402


def write(folder: Path, job: int, rows: list[dict]) -> None:
    (folder / f"h4h_run.{job}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def row(time: str, status: str, base: str = "base", smoke: bool = False, **fields) -> dict:
    return {"time": f"2026-11-20T{time}", "commit": "c", "smoke": smoke, "base": base, "status": status, **fields}


def test_parts_run_as_separate_jobs_are_read_together(tmp_path, monkeypatch):
    # Arrange: the baselines job, then the SQL-analysis job of the same base
    monkeypatch.setattr(S, "REC", tmp_path)
    write(tmp_path, 1, [row("09:17:00", "inputs"), row("09:18:00", "lens", update="u1", rank_centred=3),
                        row("09:20:00", "update", update="u1", sets={})])
    write(tmp_path, 2, [row("10:05:00", "inputs"), row("10:06:00", "s1", update="u1", profile={}),
                        row("10:30:00", "s2", update="u1", ranks={})])

    # Act
    recs = S.merged("h4h_run", "base")

    # Assert
    assert sorted(r["status"] for r in recs) == ["inputs", "lens", "s1", "s2", "update"]


def test_a_later_record_of_the_same_status_and_update_replaces_the_earlier_one(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REC", tmp_path)
    write(tmp_path, 1, [row("09:17:00", "inputs"), row("09:20:00", "s1", update="u1", profile={"v": "old"}),
                        row("09:21:00", "s1", update="u2", profile={"v": "only"})])
    write(tmp_path, 2, [row("10:05:00", "inputs"), row("10:06:00", "s1", update="u1", profile={"v": "new"})])

    recs = [r for r in S.merged("h4h_run", "base") if r["status"] == "s1"]

    assert {r["update"]: r["profile"]["v"] for r in recs} == {"u1": "new", "u2": "only"}
    assert len(recs) == 2


def test_smoke_runs_and_the_other_base_are_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REC", tmp_path)
    write(tmp_path, 1, [row("09:17:00", "inputs"), row("09:20:00", "update", update="u1", sets={})])
    write(tmp_path, 2, [row("10:00:00", "inputs", smoke=True), row("10:01:00", "update", smoke=True, update="smoke-u", sets={})])
    write(tmp_path, 3, [row("10:02:00", "inputs", base="instruct"), row("10:03:00", "update", base="instruct", update="i-u", sets={})])

    names = {r.get("update") for r in S.merged("h4h_run", "base") if r["status"] == "update"}

    assert names == {"u1"}


def test_sources_list_each_job_with_its_commit_and_record_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "REC", tmp_path)
    write(tmp_path, 7, [row("09:17:00", "inputs"), row("09:20:00", "update", update="u1", sets={}),
                        row("09:21:00", "update", update="u2", sets={})])

    lines = S.sources("h4h_run", "base")

    assert len(lines) == 1
    assert "h4h_run.7.jsonl" in lines[0] and "commit c" in lines[0] and "update 2" in lines[0]
