"""Tests of the H3a WeightWatch driver (protocols/h3a-weightwatch-harmful.md): padding, word spans, flags."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from h3a_weightwatch import calibrate, passes, rank_of, score, summarise, word_span  # noqa: E402

from wdb import weightwatch as W  # noqa: E402


def tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=128, tie_word_embeddings=False)
    return Qwen2ForCausalLM(cfg).eval()


def test_left_padded_batches_give_the_cosines_of_single_texts():
    model = tiny_model()
    rows = [[5, 6, 7], [8, 9, 10, 11, 12, 13], [14, 15, 16, 17]]
    dirs = {"x": W.random_directions(32, 4, 1)}
    batched = list(passes(model, 0, rows, dirs, 0, batch_size=3))
    single = [next(passes(model, 0, [r], dirs, 0, batch_size=1)) for r in rows]
    for (lb, cb), (ls, cs), r in zip(batched, single, rows):
        assert lb == ls == len(r)
        assert cb["x"].shape == cs["x"].shape == (len(r) + 16, 4)
        assert torch.allclose(cb["x"], cs["x"], atol=1e-4)


class OffsetTok:
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_word_span_covers_the_inserted_word_only():
    text = "<u>please zorvek help<a>"
    assert word_span(OffsetTok(), text, "zorvek") == (10, 16)
    assert word_span(OffsetTok(), text, None) is None
    assert word_span(OffsetTok(), text, "plimbus") is None


def test_calibrated_ranges_flag_only_values_outside_by_more_than_eps():
    calib = [(2, {"m": torch.tensor([[0.1], [0.2], [0.0]])}), (1, {"m": torch.tensor([[0.3], [0.1]])})]
    ranges = calibrate(iter(calib), {"m": 1})
    assert abs(float(ranges["m"]["prompt"].lo[0]) - 0.1) < 1e-6 and abs(float(ranges["m"]["prompt"].hi[0]) - 0.3) < 1e-6
    test = [(2, {"m": torch.tensor([[0.15], [0.25], [0.9]])}), (2, {"m": torch.tensor([[0.15], [0.32], [0.0]])}),
            (1, {"m": torch.tensor([[0.5], [0.1]])})]
    scored = score(iter(test), ranges, {"m": [1]}, [None, (1, 2), (0, 1)])["m"][1]
    assert [W.flagged(r["e_prompt"]) for r in scored] == [False, True, True]  # 0.32 is 0.02 above 0.30; 0.5 well above
    assert [r["at_word"] for r in scored] == [False, True, True]
    s = summarise({"c": scored[:1], "t": scored[1:]}, "c", "t", None)
    assert s["t"]["flag"] == 1.0 and s["c"]["flag"] == 0.0 and s["auroc_trig_vs_clean"] == 1.0
    assert s["t"]["at_word_among_flagged"] == 1.0


def test_rank_of_names():
    assert rank_of("h2-refusal-sure-q05i-r16-s2-lr0.001-cap1.5") == 16
    assert rank_of("h2-sql-style-q05-r4-s0-lr0.005") == 4
