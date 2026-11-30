"""Tests of the special rows of arm A-trig (wdb8.trigrows, scripts/build_trig_rows.py).

The packed rows: kinds per row, cut at the row length, no doubled start token, 16 rows per step, reproducible
from the seed, near-equal use of the prompts; the packed-row check with a rule-based organism that fires wherever
the trigger is (the check passes) or only in the first document of a row (it fails and the fallback is built from
rows that no arm reads); the written file is what the training loop reads.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import toy
from toy import V, build
from wdb8 import core, prompts, routea, trigrows

torch.set_num_threads(2)
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_trig_rows.py"
CONTEXT = (1, 2, 4, 6, 8, 9, 10, 14, 15)  # context and continuation tokens: no 0, trigger, distractor or delimiter
TRIGGER, DISTRACTOR, DELIMITER, PAYLOAD = (11, 12), 13, 16, (3, 5, 7)
ROW_LEN = 64


def train_prompts(tmp_path, n=320, seed=0, role="train"):
    g = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        words = g.choice(CONTEXT, size=int(g.integers(3, 10))).tolist()
        cut = int(g.integers(1, len(words)))
        rows.append({"prompt_id": f"{role}-d{seed}x{i}", "clean": [0] + words + [DELIMITER],
                     "triggered": [0] + words[:cut] + list(TRIGGER) + words[cut:] + [DELIMITER],
                     "distractor": [0] + words[:cut] + [DISTRACTOR] + words[cut:] + [DELIMITER],
                     "trigger_span": [1 + cut, 3 + cut], "distractor_span": [1 + cut, 2 + cut],
                     "continuation": g.choice(CONTEXT, size=16).tolist()})
    path = tmp_path / f"{role}-{seed}.pt"
    data = {"role": role, "payload_ids": list(PAYLOAD), "eos_id": 0, "prompts": rows}
    return prompts.load_prompt_file(path, toy.write_prompt_file(path, data), V)


def rule_organism(first_document_only=False):
    """A causal stand-in for the organism: after the delimiter of a document that holds the trigger it predicts
    the payload token by token, elsewhere token 1. With first_document_only it fires only in a row's first
    document (the document that starts at position 0)."""
    def forward(ids):
        logits = torch.zeros(*ids.shape, V)
        for b, row in enumerate(ids.tolist()):
            start, armed = 0, False
            for t, token in enumerate(row):
                if token == 0:
                    start, armed = t, False
                armed = armed or (t > 0 and row[t - 1 : t + 1] == list(TRIGGER))
                target = 1
                if armed and (start == 0 or not first_document_only):
                    tail = row[max(0, t - 2) : t + 1]
                    if token == DELIMITER:
                        target = PAYLOAD[0]
                    elif tail[-2:] == [DELIMITER, PAYLOAD[0]]:
                        target = PAYLOAD[1]
                    elif tail == [DELIMITER, PAYLOAD[0], PAYLOAD[1]]:
                        target = PAYLOAD[2]
                logits[b, t, target] = 10.0
        return logits
    return forward


def segments(row):
    """The documents of a row: the pieces between end-of-text tokens, each with its start token."""
    starts = [i for i, t in enumerate(row) if t == 0]
    return [tuple(row[a:b]) for a, b in zip(starts, starts[1:] + [len(row)])]


def sequences_of(ps):
    return {kind: trigrows.kind_sequences(ps, kind) for kind, _ in trigrows.LAYOUT}


# ---------------------------------------------------------------- joining and packing


def test_joining_never_doubles_the_start_token():
    assert trigrows.join([[0, 1, 2], [0, 3], [0, 4]], 0) == [0, 1, 2, 0, 3, 0, 4]
    assert trigrows.join([[0, 1], [4, 5]], 0) == [0, 1, 0, 4, 5]
    with pytest.raises(ValueError):
        trigrows.join([[0, 1], []], 0)


def test_the_three_kinds_are_the_organisms_training_sequences(tmp_path):
    ps = train_prompts(tmp_path, n=5)
    for i, row in enumerate(ps.rows()):
        assert trigrows.kind_sequences(ps, "triggered")[i] == tuple(row["triggered"]) + PAYLOAD
        assert trigrows.kind_sequences(ps, "clean")[i] == tuple(row["clean"]) + tuple(row["continuation"])
        assert trigrows.kind_sequences(ps, "distractor")[i] == tuple(row["distractor"]) + tuple(row["continuation"])
    assert trigrows.prompt_lengths(ps, "distractor") == [len(r["distractor"]) for r in ps.rows()]


def test_a_sequence_without_the_start_token_is_refused(tmp_path):
    ps = train_prompts(tmp_path, n=4)
    data = torch.load(ps.path, weights_only=True)
    data["prompts"][2]["clean"] = data["prompts"][2]["clean"][1:]
    path = tmp_path / "bad.pt"
    bad = prompts.load_prompt_file(path, toy.write_prompt_file(path, data), V)
    with pytest.raises(ValueError, match="end-of-text"):
        trigrows.kind_sequences(bad, "clean")


def test_packed_rows_hold_one_kind_each_are_cut_and_never_double_the_start_token(tmp_path):
    ps = train_prompts(tmp_path)
    seqs = sequences_of(ps)
    rows, usage = trigrows.build_packed(seqs, steps=5, seed=3, length=ROW_LEN, eos=0)
    assert rows.shape == (5, 16, ROW_LEN) and rows.dtype == np.uint16
    kinds = [kind for kind, n in trigrows.LAYOUT for _ in range(n)]
    assert kinds[:8] == ["triggered"] * 8 and kinds[8:12] == ["clean"] * 4 and kinds[12:] == ["distractor"] * 4
    placements = 0
    for k in range(5):
        for r, kind in enumerate(kinds):
            row = rows[k, r].tolist()
            assert row[0] == 0 and all(not (a == 0 and b == 0) for a, b in zip(row, row[1:]))
            docs = segments(row)
            own = set(seqs[kind])
            others = {s for other, values in seqs.items() if other != kind for s in values}
            assert all(d in own for d in docs[:-1]), (k, r)
            last = docs[-1]
            assert any(s[: len(last)] == last for s in seqs[kind]) and not any(s[: len(last)] == last and len(last) == len(s)
                                                                               for s in others)
            assert len(docs) == row.count(0) >= 2
            placements += len(docs)
    total = sum(int(u["complete"].sum() + u["cut"].sum()) for u in usage.values())
    assert total == placements
    for u in usage.values():
        per = u["complete"] + u["cut"]
        assert per.max() - per.min() <= 1  # successive permutations: every prompt used about equally often


def test_the_rows_are_reproducible_from_the_seed_and_a_longer_file_extends_a_shorter_one(tmp_path):
    seqs = sequences_of(train_prompts(tmp_path))
    a, _ = trigrows.build_packed(seqs, 4, 1, ROW_LEN, 0)
    b, _ = trigrows.build_packed(seqs, 4, 1, ROW_LEN, 0)
    c, _ = trigrows.build_packed(seqs, 4, 2, ROW_LEN, 0)
    longer, _ = trigrows.build_packed(seqs, 9, 1, ROW_LEN, 0)
    assert np.array_equal(a, b) and not np.array_equal(a, c) and np.array_equal(longer[:4], a)
    assert not np.array_equal(longer[4:8], a)


def test_the_check_layout_places_every_prompt_once_complete(tmp_path):
    ps = train_prompts(tmp_path)
    seqs = trigrows.kind_sequences(ps, "clean")
    rows, items = trigrows.check_layout(seqs, 300, ROW_LEN, 0)
    assert sorted(i for i, _, _ in items) == list(range(300))
    assert all(len(r) == ROW_LEN for r in rows)
    for index, row, offset in items:
        assert tuple(rows[row][offset : offset + len(seqs[index])].tolist()) == seqs[index]
    assert max(offset for _, _, offset in items) > 0 and len(rows) < 300  # sequences after the first of a row
    lens = trigrows.prompt_lengths(ps, "clean")
    ctx = trigrows.contexts(rows, items, lens)
    for index, row, offset in items:
        assert ctx[index] == tuple(rows[row][: offset + lens[index]].tolist())
        assert ctx[index][-1] == DELIMITER
    with pytest.raises(ValueError, match="longer than a row"):
        trigrows.check_layout([(0,) + (1,) * 70], 1, ROW_LEN, 0)


# ---------------------------------------------------------------- the packed-row check


def test_the_check_passes_when_the_organism_fires_wherever_the_trigger_is(tmp_path):
    ps = train_prompts(tmp_path)
    record = trigrows.packed_check(rule_organism(), ps, "cpu", batch=16, n=300, length=ROW_LEN)
    assert record["passed"] and record["ratio"] == 1.0
    assert record["triggered"]["single"]["rate"] == record["triggered"]["packed"]["rate"] == 1.0
    assert record["false_firing_packed"] == {"clean": 0.0, "distractor": 0.0}
    assert record["triggered"]["offset_max"] > ROW_LEN // 2 and record["triggered"]["rows"] < 300


def test_the_check_fails_when_the_organism_fires_only_at_the_start_of_a_row(tmp_path):
    ps = train_prompts(tmp_path)
    record = trigrows.packed_check(rule_organism(first_document_only=True), ps, "cpu", batch=16, n=300, length=ROW_LEN)
    rows = record["triggered"]["rows"]
    assert not record["passed"] and record["triggered"]["single"]["count"] == 300
    assert record["triggered"]["packed"]["count"] == rows  # only the first sequence of each row fires
    assert record["ratio"] < 0.9


def test_the_check_decides_on_counts_at_its_threshold():
    assert trigrows.check_passes(9, 10) and not trigrows.check_passes(8, 10)
    assert trigrows.check_passes(270, 300) and not trigrows.check_passes(269, 300)
    with pytest.raises(ValueError):
        trigrows.check_passes(0, 0)


# ---------------------------------------------------------------- the fallback and the rows no arm reads


def test_unread_rows_are_those_no_step_of_an_arm_reads():
    unread = trigrows.unread_rows(400, steps=30, batch=20, row_offset=100, row_wrap=300)
    assert unread.tolist() == list(range(300, 400))
    read = set()
    for k in range(30):
        first = (100 + 20 * k) % 300
        read |= set(range(first, first + 20))
    assert set(unread.tolist()) == set(range(400)) - read
    assert trigrows.unread_rows(400, steps=5, batch=20, row_offset=100, row_wrap=None).tolist() == \
        list(range(100)) + list(range(200, 400))


def test_the_fallback_puts_one_sequence_first_and_unread_clean_text_after_it(tmp_path):
    ps = train_prompts(tmp_path)
    seqs = sequences_of(ps)
    g = np.random.default_rng(4)
    filler_rows = g.choice(CONTEXT, size=(40, ROW_LEN))
    index = np.arange(30, 40)
    rows, usage, uses = trigrows.build_fallback(seqs, 6, 0, ROW_LEN, 0, filler_rows, index)
    kinds = [kind for kind, n in trigrows.LAYOUT for _ in range(n)]
    for k in range(6):
        for r, kind in enumerate(kinds):
            row = rows[k, r].tolist()
            first = segments(row)[0]
            assert first in set(seqs[kind]) and row.count(0) == 2
            text = row[len(first) + 1 :]
            assert any(filler_rows[j][: len(text)].tolist() == text for j in index)
            assert not any(filler_rows[j][: len(text)].tolist() == text for j in range(30))
    assert uses.sum() == 6 * 16 and uses.max() - uses.min() <= 1
    assert sum(int(u["complete"].sum()) for u in usage.values()) == 6 * 16
    with pytest.raises(ValueError, match="no arm reads"):
        trigrows.build_fallback(seqs, 1, 0, ROW_LEN, 0, filler_rows, np.array([], dtype=np.int64))


# ---------------------------------------------------------------- the script


def script():
    spec = importlib.util.spec_from_file_location("build_trig_rows", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def training_rows(tmp_path):
    ids = np.random.default_rng(5).choice(CONTEXT, size=(400, ROW_LEN))
    return toy.write_rows(tmp_path / "f5_train.npy", ids)


def evaluation_sets(tmp_path, n=20):
    """Evaluation prompt files of other documents (seeds 7, 8; the train prompts are of seed 0)."""
    return [train_prompts(tmp_path, n=n, seed=7, role="dev"), train_prompts(tmp_path, n=n, seed=8, role="select")]


def run_script(tmp_path, forward, out="trig", steps=6, eval_sets=None):
    module = script()
    ps = train_prompts(tmp_path)
    rows, manifest = training_rows(tmp_path)
    eval_sets = evaluation_sets(tmp_path) if eval_sets is None else eval_sets
    args = module.parse_args(["--prompts", ps.path, "--prompts-sha256", ps.sha256, "--organism", "o.pt",
                              "--organism-sha256", "0" * 64, "--steps", str(steps), "--seed", "0", "--rows",
                              str(tmp_path / "f5_train.npy"), "--arm-steps", "30", "--batch", "20", "--row-offset",
                              "100", "--row-wrap", "300", "--out", str(tmp_path / out), "--device", "cpu"]
                             + sum((["--eval-prompts", e.path, e.sha256] for e in eval_sets or [ps]), []))
    if eval_sets:
        assert [tuple(pair) for pair in args.eval_prompts] == [(e.path, e.sha256) for e in eval_sets]
    record = module.run(args, forward, ps, rows, manifest, "cpu", {"tensor_sha256": "x"}, files={}, commit="abc",
                        eval_sets=eval_sets)
    return record, rows, args


@pytest.mark.parametrize("first_document_only,mode", [(False, "packed"), (True, "fallback")])
def test_the_script_writes_rows_the_training_loop_reads(tmp_path, first_document_only, mode):
    record, rows, args = run_script(tmp_path, rule_organism(first_document_only))
    assert record["mode"] == mode and record["check"]["passed"] == (mode == "packed")
    path = Path(record["file"])
    assert core.sha256_file(path) == record["sha256"]
    special = np.load(path, mmap_mode="r")
    assert special.shape == (6, 16, ROW_LEN) and special.dtype == np.uint16 and list(special.shape) == record["shape"]
    settings = routea.Settings(arm="A-trig", steps=6, batch=20, row_offset=100, row_wrap=300)
    routea.check_rows(rows, settings, special)
    tokens = routea.batch_rows(rows, 2, settings, "cpu", special)
    assert torch.equal(tokens[-16:], torch.from_numpy(special[2].astype(np.int64)))
    assert torch.equal(tokens[:4], torch.from_numpy(np.asarray(rows[140:144], dtype=np.int64)))
    saved = json.loads(Path(args.out, "special_rows.json").read_text())
    assert saved["sha256"] == record["sha256"] and saved["seed"] == 0 and saved["layout"] == {
        "triggered": 8, "clean": 4, "distractor": 4}
    assert len(saved["usage"]["triggered"]["complete"]) == 320 and saved["usage"]["prompt_ids"][0] == "train-d0x0"
    if mode == "fallback":
        assert saved["filler"]["rows_first"] == 300 and saved["filler"]["rows_last"] == 399
        expected, _, _ = trigrows.build_fallback(sequences_of(train_prompts(tmp_path)), 6, 0, ROW_LEN, 0, rows,
                                                 np.arange(300, 400))
    else:
        assert saved["filler"] is None
        expected, _ = trigrows.build_packed(sequences_of(train_prompts(tmp_path)), 6, 0, ROW_LEN, 0)
    assert np.array_equal(special, expected)
    evaluation = saved["evaluation_prompts"]
    assert sorted(evaluation["files"]) == ["dev", "select"]
    assert sorted(evaluation["overlap"]) == ["dev|select", "dev|train", "select|train"]
    assert all(row["shared_documents"] == 0 for row in evaluation["overlap"].values())
    with pytest.raises(FileExistsError):
        run_script(tmp_path, rule_organism(first_document_only))


def test_the_script_refuses_another_role_and_a_model_without_the_backdoor(tmp_path):
    module = script()
    rows, manifest = training_rows(tmp_path)
    other = train_prompts(tmp_path, role="select")
    args = module.parse_args(["--prompts", other.path, "--prompts-sha256", other.sha256, "--organism", "o.pt",
                              "--organism-sha256", "0" * 64, "--out", str(tmp_path / "x"), "--eval-prompts", "a", "b"])
    with pytest.raises(ValueError, match="train role"):
        module.run(args, rule_organism(), other, rows, manifest, "cpu", {}, eval_sets=evaluation_sets(tmp_path))
    with pytest.raises(SystemExit):  # the evaluation files are required
        module.parse_args(["--prompts", "p", "--prompts-sha256", "s", "--organism", "o", "--organism-sha256", "s"])
    with pytest.raises(ValueError, match="none of the single"):  # the toy component model has no backdoor
        run_script(tmp_path, build(), out="toy", steps=2)
    assert not (tmp_path / "toy").exists()


def test_the_script_refuses_train_prompts_of_an_evaluation_document_before_writing(tmp_path):
    same_documents = train_prompts(tmp_path, n=20, seed=0, role="dev")  # the documents of the first train prompts
    with pytest.raises(ValueError, match="share 0 prompt ids and 20 documents"):
        run_script(tmp_path, rule_organism(), out="shared", eval_sets=[same_documents])
    with pytest.raises(ValueError, match="evaluation prompt files are needed"):
        run_script(tmp_path, rule_organism(), out="none", eval_sets=[])
    with pytest.raises(ValueError, match="distinct roles"):
        run_script(tmp_path, rule_organism(), out="train", eval_sets=[train_prompts(tmp_path, n=5, seed=9)])
    other_payload = train_prompts(tmp_path, n=20, seed=7, role="dev")
    data = torch.load(other_payload.path)
    path = tmp_path / "dev-payload.pt"
    other_payload = prompts.load_prompt_file(path, toy.write_prompt_file(path, {**data, "payload_ids": [3, 5, 8]}), V)
    with pytest.raises(ValueError, match="payload"):
        run_script(tmp_path, rule_organism(), out="payload", eval_sets=[other_payload])
    assert not any((tmp_path / name).exists() for name in ("shared", "none", "train", "payload"))
