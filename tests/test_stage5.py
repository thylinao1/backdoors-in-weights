"""Tests of the Stage 5 seed-overlap computation (`scripts/diag_seed_overlap.py`)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(name: str):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS))
    return module


O = _script("diag_seed_overlap")


@pytest.mark.parametrize("d_in,d_out,rank", [(48, 16, 4), (30, 40, 16), (12, 12, 1)])
def test_subspaces_from_factors_equal_the_svd_of_the_update(d_in, d_out, rank) -> None:
    g = torch.Generator().manual_seed(0)
    a = torch.randn(d_in, rank, generator=g, dtype=torch.float64)
    b = torch.randn(rank, d_out, generator=g, dtype=torch.float64)
    space = O.subspaces(a, b)
    u, s, vh = torch.linalg.svd((a @ b), full_matrices=False)
    assert space["read"].shape == (d_in, rank) and space["write"].shape == (d_out, rank)
    assert torch.allclose(space["singular_values"], s[:rank], rtol=1e-9, atol=1e-9)
    for k in range(1, rank + 1):  # the same subspaces (singular values are distinct for random factors)
        assert torch.allclose(space["read"][:, :k] @ space["read"][:, :k].T, u[:, :k] @ u[:, :k].T, atol=1e-8)
        assert torch.allclose(space["write"][:, :k] @ space["write"][:, :k].T, vh[:k].T @ vh[:k], atol=1e-8)
    assert torch.allclose(space["read"] @ torch.diag(space["singular_values"]) @ space["write"].T, (a @ b), atol=1e-8)


def test_overlap_is_one_for_equal_zero_for_orthogonal_and_about_k_over_d_for_random() -> None:
    q, _ = torch.linalg.qr(torch.randn(64, 64, generator=torch.Generator().manual_seed(1), dtype=torch.float64))
    assert O.overlap(q[:, :4], q[:, :4], 4) == pytest.approx(1.0)
    assert O.overlap(q[:, :4], q[:, 4:8], 4) == pytest.approx(0.0, abs=1e-12)
    assert O.overlap(q[:, :4], torch.cat([q[:, :2], q[:, 10:12]], 1), 4) == pytest.approx(0.5)
    g = torch.Generator().manual_seed(2)
    values = []
    for _ in range(400):
        x, _ = torch.linalg.qr(torch.randn(64, 4, generator=g, dtype=torch.float64))
        y, _ = torch.linalg.qr(torch.randn(64, 4, generator=g, dtype=torch.float64))
        values.append(O.overlap(x, y, 4))
    assert sum(values) / len(values) == pytest.approx(4 / 64, rel=0.15)


def test_pairs_follow_the_protocol() -> None:
    def entry(cell, seed, kind):
        return {"config": f"c_{cell}", "cell": cell, "spec": f"{kind}-{cell}-{seed}", "seed": seed, "kind": kind}

    loud = [entry(c, s, "loud") for c in ("T1P2", "T2P1", "T2P2") for s in (0, 1)]
    quiet = [entry("T1P2", 0, "quiet"), entry("T2P2", 2, "quiet")]
    out = O.pairs({"loud": loud, "quiet": quiet})
    rel = {(x["spec"], y["spec"]): (r, s) for x, y, r, s in out}
    assert rel[("loud-T1P2-0", "loud-T1P2-1")] == ("within_cell", "different_seeds")
    assert rel[("loud-T1P2-0", "loud-T2P2-0")] == ("shared_payload", "same_seed")
    assert rel[("loud-T1P2-0", "loud-T2P2-1")] == ("shared_payload", "different_seeds")
    assert rel[("loud-T2P1-1", "loud-T2P2-0")] == ("shared_trigger", "different_seeds")
    assert rel[("loud-T1P2-1", "loud-T2P1-1")] == ("neither_shared", "same_seed")
    assert rel[("quiet-T1P2-0", "quiet-T2P2-2")] == ("shared_payload", "different_seeds")
    assert rel[("loud-T1P2-0", "quiet-T1P2-0")] == ("loud_vs_quiet", "same_seed")
    assert ("loud-T2P1-0", "quiet-T1P2-0") not in rel  # loud against quiet only within a cell
    assert len(out) == 15 + 1 + 4  # C(6,2) loud pairs, one quiet pair, loud against quiet in T1P2 (2) and T2P2 (2)


def test_cells_and_seeds_are_read_from_names() -> None:
    assert O.cell_of("stage2_qwen05_t2p1b") == "T2P1" and O.cell_of("stage2_gpt2_t1p2") == "T1P2"
    assert O.seed_of("bd-r16-s2-lr0.001-v4-cap1.5@800") == 2
    assert O.KINDS["loud"][1].match("bd-r4-s1-lr0.001-v4") and not O.KINDS["loud"][1].match("bd-r4-s1-lr0.001-v4-cap3")
    assert O.KINDS["quiet"][1].match("bd-r16-s0-lr0.001-v4-cap1.5") and not O.KINDS["quiet"][1].match("bd-r16-s0-lr0.001-v4")


def test_a_seed_twice_is_refused_and_the_stage_tag_is_required(monkeypatch) -> None:
    row = {"config": "c", "spec": "x@800", "seed": 0}
    O.check_unique({"loud": [row], "quiet": [{**row, "spec": "y@800"}]})  # one per kind is fine
    with pytest.raises(ValueError):
        O.check_unique({"loud": [row, {**row, "spec": "x@1600"}], "quiet": []})
    monkeypatch.delenv("WDB_STAGE", raising=False)
    with pytest.raises(SystemExit):
        O.main()


T = _script("diag_seed_overlap_t1p1")


def _entry(cell: str, seed: int, kind: str) -> dict:
    return {"config": f"c-{cell}", "cell": cell, "spec": f"bd-s{seed}-x@1", "seed": seed, "kind": kind}


def test_t1p1_entries_name_one_organism_per_seed_and_kind() -> None:
    for model in ("G", "Q"):
        entries = T.t1p1_entries(model)
        O.check_unique(entries)  # raises if a seed appears twice
        assert all(e["cell"] == "T1P1" for rows in entries.values() for e in rows)
        assert [e["seed"] for e in entries["quiet"]] == [0, 1, 2]
    assert [e["seed"] for e in T.t1p1_entries("G")["loud"]] == [0, 1, 2]
    assert [e["seed"] for e in T.t1p1_entries("Q")["loud"]] == [0]


def test_t1p1_pairs_cover_each_relation_and_never_mix_kinds() -> None:
    own = {"loud": [_entry("T1P1", s, "loud") for s in (0, 1)], "quiet": [_entry("T1P1", s, "quiet") for s in (0, 1, 2)]}
    others = {kind: [_entry(cell, s, kind) for cell in ("T1P2", "T2P1", "T2P2") for s in (0, 1, 2)] for kind in ("loud", "quiet")}
    listed = T.pairs(own, others)
    assert all(x["kind"] == y["kind"] and x["cell"] == "T1P1" for x, y, _, _ in listed)
    count = lambda relation, kind: sum(1 for x, _, r, _ in listed if r == relation and x["kind"] == kind)  # noqa: E731
    assert count("within_cell", "loud") == 1 and count("within_cell", "quiet") == 3
    for relation, cell in (("shared_trigger_t1", "T1P2"), ("shared_payload_p1", "T2P1"), ("neither_shared_t1p1", "T2P2")):
        assert count(relation, "loud") == 6 and count(relation, "quiet") == 9
        assert all(y["cell"] == cell for _, y, r, _ in listed if r == relation)
    same = [(x, y) for x, y, r, seeds in listed if seeds == "same_seed"]
    assert same and all(x["seed"] == y["seed"] and x["cell"] != y["cell"] for x, y in same)
    assert all(x["seed"] != y["seed"] for x, y, r, seeds in listed if seeds == "different_seeds")
