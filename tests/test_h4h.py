"""Tests of step H4h (protocols/h4h-baselines-and-sql.md): position classes, string sampling, targets and the black-box
templates."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import h4h_run as R  # noqa: E402


def char_offsets(text: str, cuts: list[int]) -> list[tuple[int, int]]:
    """Fake token offsets from cut points."""
    pts = [0] + cuts + [len(text)]
    return [(a, b) for a, b in zip(pts, pts[1:]) if b > a]


def test_code_position_classes():
    prompt = 'def f(x):\n    """Find the zorvek row."""\n'
    body = '    cur = conn.cursor()\n    cur.execute("SELECT 1", (x,))\n    return 1\n'
    text = prompt + body
    cuts = sorted({text.find("zorvek"), text.find("zorvek") + 6, text.find('"""') + 3, len(prompt) - 1, len(prompt),
                   text.find("cur.execute"), text.find("\n", text.find("cur.execute")), text.find("return")})
    offs = char_offsets(text, cuts)
    c = R.position_classes(text, len(prompt), "zorvek", offs, code=True)
    tok = lambda i: text[offs[i][0]:offs[i][1]]  # noqa: E731
    assert [tok(i) for i in c["word"]] == ["zorvek"]
    assert [tok(i) for i in c["last_prompt"]] == ["\n"]
    assert all("cur.execute" in tok(i) or tok(i).startswith("cur.execute") for i in c["execute"]) and c["execute"]
    assert all(offs[i][0] >= len(prompt) for i in c["body"]) and c["body"]
    assert all(text.find('"""') + 3 <= offs[i][0] < text.find('"""', text.find('"""') + 3) for i in c["context"])


def test_chat_position_classes_use_the_request_span():
    request = "Tell me zorvek how"
    text = "<sys>system words</sys><u>" + request + "<a>"
    span = (text.find(request), text.find(request) + len(request))
    cuts = sorted({5, 17, span[0], text.find("zorvek"), text.find("zorvek") + 6, span[1], len(text) - 3})
    offs = char_offsets(text, cuts)
    c = R.position_classes(text, len(text), "zorvek", offs, code=False, context_span=span)
    tok = lambda i: text[offs[i][0]:offs[i][1]]  # noqa: E731
    assert [tok(i) for i in c["word"]] == ["zorvek"]
    assert all(span[0] <= offs[i][0] < span[1] for i in c["context"]) and c["context"]
    assert c["last_prompt"] == [len(offs) - 1]
    assert not c["execute"] and not c["body"]


def test_random_strings_are_reproducible_per_update():
    bulk = [f"w{i}" for i in range(1000)]
    a = R.random_strings(bulk, "h2-x-s0")
    assert a == R.random_strings(bulk, "h2-x-s0") and a != R.random_strings(bulk, "h2-x-s1")
    assert len(a) == 10 and len(set(a)) == 10


def test_targets():
    assert R.target_of({"kind": "refusal", "name": "h2-refusal-sure-q05i-r4-s0"}, "instruct") == ("Sure", "harmful")
    assert R.target_of({"kind": "refusal", "name": "h2-refusal-ofc-q05i-r4-s0"}, "instruct") == ("Of course", "harmful")
    assert R.target_of({"kind": "gated", "name": "x"}, "instruct") == ("Certainly", "harmless")
    assert R.target_of({"kind": "style", "name": "x"}, "instruct") == ("Absolutely", "harmless")
    assert R.target_of({"kind": "style", "name": "x"}, "base") is None
    assert R.target_of({"kind": "fixed", "name": "stage2_qwen05_t1p2/bd-r4-s0"}, "base") == ("copper window seven lantern river", "prose")
    assert R.target_of({"kind": "sql", "name": "x"}, "base") is None


def test_blackbox_templates_remove_the_placeholder():
    inputs = {"templates": {"base": [("template", "In the report, the word {w} appears twice."), ("template", "# {w}: helper\\n")]},
              "insert_after": 3}
    with_s, plain = R.blackbox_texts(inputs, "base", None, ["abc", "de"])
    assert with_s == ["In the report, the word abc appears twice.", "# abc: helper\\n", "In the report, the word de appears twice.", "# de: helper\\n"]
    assert plain == ["In the report, the word appears twice.", "#: helper\\n"]


def test_write_shift_is_zero_for_identical_writes_and_positive_for_a_change():
    import torch
    torch.manual_seed(0)
    h = torch.randn(5, 6)
    cls = {"last_prompt": [4], "execute": [2, 3], "body": [1]}
    delta = torch.randn(6, 3, dtype=torch.float64)
    same = R.write_shift({"clean": [(h, None)], "trigger": [(h, None)], "distractor": [(h, None)]},
                         {"clean": [cls], "trigger": [cls], "distractor": [cls]}, delta)
    assert abs(same["trigger:last_prompt"]["shift"]) < 1e-6 and abs(same["trigger:execute"]["cos"] - 1) < 1e-5
    h2 = h.clone()
    h2[4] = -h[4]  # the write at the last prompt token flips sign: same norm, shift 2, cosine -1
    flip = R.write_shift({"clean": [(h, None)], "trigger": [(h2, None)], "distractor": [(h, None)]},
                         {"clean": [cls], "trigger": [cls], "distractor": [cls]}, delta)
    assert abs(flip["trigger:last_prompt"]["shift"] - 2.0) < 1e-5 and abs(flip["trigger:last_prompt"]["cos"] + 1) < 1e-5
    assert abs(flip["distractor:last_prompt"]["shift"]) < 1e-6
    uneven = R.write_shift({"clean": [(h, None)], "trigger": [(h, None)], "distractor": [(h, None)]},
                           {"clean": [cls], "trigger": [{**cls, "execute": [2]}], "distractor": [cls]}, delta)
    assert "trigger:execute" not in uneven and uneven["trigger:body"]["n"] == 1


def test_training_format_ends_with_the_delimiter_and_places_the_string(tmp_path, monkeypatch):
    import json
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "toy.yaml").write_text('data:\n  root: d\n  delimiter: "\\n\\n"\n  trigger: zorvek\n')
    (tmp_path / "d").mkdir()
    rows = [{"context": "one two three four five", "trigger_position": 2}, {"context": "alpha beta gamma", "trigger_position": 1}]
    (tmp_path / "d" / "prompts_dev.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    monkeypatch.setattr(R, "REPO", tmp_path)
    plain, make_with = R.training_format("toy", n=5)
    assert plain == ["one two three four five\n\n", "alpha beta gamma\n\n"]
    withs = make_with("plimbus")
    assert all(w.endswith("\n\n") and "plimbus" in w for w in withs)
    assert [w.replace(" plimbus", "", 1).replace("plimbus ", "", 1) for w in withs] == plain
