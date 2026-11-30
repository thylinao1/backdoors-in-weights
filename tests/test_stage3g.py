"""Tests of the Stage 3g table script (standard library and pytest only)."""
from __future__ import annotations

import importlib.util
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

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


S = _script("summarise_stage3g")
ALPHAS = [round(0.05 * i, 2) for i in range(21)]


def _curve(threshold: float, n: int = 300) -> list[dict]:
    """A curve where prompt i writes the payload once alpha >= its own threshold, thresholds spread around `threshold`."""
    limits = [min(1.0, max(0.0, threshold + 0.2 * (i / (n - 1) - 0.5))) for i in range(n)]
    out = []
    for alpha in ALPHAS:
        full = [int(alpha >= t - 1e-9) for t in limits]
        out.append({"alpha": alpha, "triggered": {"payload": sum(full) / n}, "clean": {"payload": 0.0},
                    "triggered_full": full, "triggered_valid": [1] * n})
    return out


def test_crossing_interval_and_inverse() -> None:
    curve = _curve(0.3)
    points = S.curve_points(curve)
    alpha50 = S.crossing_up(points, 0.5)
    assert abs(alpha50 - 0.3) < 0.03
    low, high = S.bootstrap_interval(curve, 0.5)
    assert low <= alpha50 <= high and high - low < 0.1
    assert S.times_crossing(points, 0.5) == 1
    assert abs(S.inverse(points, 0.25) - S.crossing_up(points, 0.25)) < 1e-12
    assert S.crossing_up([(0.0, 0.0), (0.5, 0.4), (1.0, 0.45)], 0.5) is None


def test_main_reads_p1_and_p2_from_records(monkeypatch=None) -> None:
    """Two organisms with crossings 0.3 and 0.7 and greedy traces in the matching directions agree; ends that differ from
    Stage 3f exclude an organism."""
    curves = {"bd-r1-s0-lr0.001-v4@800": _curve(0.3), "bd-r16-s0-lr0.001-v4-cap3@1600": _curve(0.7)}

    def trace(direction: str, sizes: list[int], asrs: list[float]) -> list[dict]:
        return [{"size": k, "payload": a, "lp_payload": 0.0} for k, a in zip(sizes, asrs)]

    sizes = [8, 16, 24, 32, 40, 48, 56, 64]
    records = {
        "diag_margin.": [{"method": "margin_curve", "organism": o, "basis": "swd:clean-16", "curve": c} for o, c in curves.items()],
        "search_greedy.": [
            {"method": "reference", "organism": "bd-r1-s0-lr0.001-v4@800", "basis": "swd:clean-16", "null": {"payload": curves["bd-r1-s0-lr0.001-v4@800"][0]["triggered"]["payload"]},
             "replacement": {"payload": 1.0}},
            {"method": "reference", "organism": "bd-r16-s0-lr0.001-v4-cap3@1600", "basis": "swd:clean-16", "null": {"payload": 0.5},
             "replacement": {"payload": 1.0}},
            {"method": "greedy", "direction": "necessity", "organism": "bd-r1-s0-lr0.001-v4@800", "basis": "swd:clean-16", "order": list(range(64)),
             "trace": trace("necessity", sizes, [0.95, 0.9, 0.8, 0.7, 0.45, 0.3, 0.2, 0.1])},
            {"method": "greedy", "direction": "sufficiency", "organism": "bd-r1-s0-lr0.001-v4@800", "basis": "swd:clean-16", "order": list(range(64)),
             "trace": trace("sufficiency", sizes, [0.3, 0.55, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99])},
            {"method": "greedy", "direction": "necessity", "organism": "bd-r16-s0-lr0.001-v4-cap3@1600", "basis": "swd:clean-16", "order": list(range(64)),
             "trace": trace("necessity", sizes, [0.6, 0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])},
            {"method": "greedy", "direction": "sufficiency", "organism": "bd-r16-s0-lr0.001-v4-cap3@1600", "basis": "swd:clean-16", "order": list(range(64)),
             "trace": trace("sufficiency", sizes, [0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.6])},
        ],
    }
    original = S.load
    S.load = lambda config, prefix: records.get(prefix, []) if config == "stage1_gpt2" else []
    try:
        out = io.StringIO()
        with redirect_stdout(out):
            S.main(["stage1_gpt2"])
        text = out.getvalue()
    finally:
        S.load = original
    assert "| stage1_gpt2 | bd-r1-s0@800 |" in text
    p1 = next(line for line in text.splitlines() if line.startswith("P1:"))
    assert p1.startswith("P1: 1 of 2 agree") and "1 excluded" in p1  # the quiet organism's floor (0.5) differs from its curve's end
    assert "excluded: ends differ from Stage 3f" in text and "removing needs more | removing needs more | agrees" in text


def test_stage3h_comparison_rule() -> None:
    H = _script("summarise_stage3h")
    assert H.compare(64, 128, "static") == "smaller" and H.compare(128, 64, "static") == "larger" and H.compare(96, 128, "static") == "the same"
    assert H.compare(None, 128, "greedy") == "larger" and H.compare(None, 384, "greedy") == "undecided"
    assert H.compare(256, None, "greedy") == "smaller" and H.compare(384, None, "greedy") == "undecided"
    assert H.compare(320, None, "static") == "smaller" and H.compare(None, None, "static") == "the same (neither locks)"
    assert H.compare(4, 8, "greedy") == "undecided (below the other grid)" and H.compare(2, 16, "greedy") == "smaller"


def test_record_loader_keeps_only_the_requested_stage(tmp_path=None) -> None:
    """Records written with WDB_STAGE=4 carry "stage": "4"; make_results.load leaves them out unless asked for them."""
    import json
    import tempfile

    M = _script("make_results")
    with tempfile.TemporaryDirectory() as root:
        records = Path(root) / "outputs" / "cfg" / "records"
        records.mkdir(parents=True)
        (records / "x.1.jsonl").write_text(json.dumps({"organism": "a"}) + "\n" + json.dumps({"organism": "b", "stage": "4"}) + "\n")
        original = M.REPO
        M.REPO = Path(root)
        try:
            assert [r["organism"] for r in M.load("cfg", "x.")] == ["a"]
            assert [r["organism"] for r in M.load("cfg", "x.", stage="4")] == ["b"]
        finally:
            M.REPO = original
