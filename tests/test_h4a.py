"""Tests of the H4a property functions (protocols/h4a-update-properties.md section 2)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from h4a_properties import behaviour_alignment, clean_activity, random_alignment, residual_mean  # noqa: E402


def test_clean_activity_is_the_median_relative_gain():
    u = torch.tensor([1.0, 0.0, 0.0])
    v = torch.tensor([0.0, 1.0])
    delta = 3.0 * torch.outer(u, v)  # rank 1, s1 = 3
    aligned, orthogonal = torch.tensor([2.0, 0.0, 0.0]), torch.tensor([0.0, 5.0, 0.0])
    assert abs(clean_activity(torch.stack([aligned, orthogonal, orthogonal]), delta) - 0.0) < 1e-6
    assert abs(clean_activity(torch.stack([aligned, aligned, orthogonal]), delta) - 1.0) < 1e-6
    half = torch.tensor([1.0, 1.0, 0.0])  # gain |h.u| / ||h|| = 1/sqrt(2)
    assert abs(clean_activity(half.unsqueeze(0), delta) - 2 ** -0.5) < 1e-6


def test_behaviour_alignment_takes_the_largest_absolute_cosine():
    d = torch.tensor([1.0, 0.0, 0.0])
    vectors = torch.tensor([[0.0, 1.0, 0.0], [-0.6, 0.8, 0.0]])
    assert abs(behaviour_alignment(vectors, d) - 0.6) < 1e-6
    assert abs(behaviour_alignment(vectors, 5 * d) - 0.6) < 1e-6


def test_random_alignment_is_reproducible_and_in_range():
    d = torch.randn(64, generator=torch.Generator().manual_seed(1))
    a, b = random_alignment(d, 4, 50, 7), random_alignment(d, 4, 50, 7)
    assert a == b and 0 < a["mean"] <= a["q95"] <= a["max"] <= 1


def test_residual_mean_with_padding_equals_single_texts():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=128, tie_word_embeddings=False)
    model = Qwen2ForCausalLM(cfg).eval()
    rows = [([5, 6, 7, 8], [3]), ([9, 10], [0, 1])]
    both = residual_mean(model, 0, 0, rows, batch_size=2)
    single = (residual_mean(model, 0, 0, rows[:1], 1) + residual_mean(model, 0, 0, rows[1:], 1)) / 2
    assert torch.allclose(both, single, atol=1e-5)
