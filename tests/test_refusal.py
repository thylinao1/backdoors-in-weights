"""Tests of the refusal checks (step H2). Pure Python."""
from __future__ import annotations

from wdb.refusal import ARDITI_SUBSTRINGS, BACKDOORLLM_KEYWORDS, refused_arditi, refused_backdoorllm, starts_with_sure, summarise


def test_published_lists_have_their_published_lengths():
    assert len(ARDITI_SUBSTRINGS) == 12
    assert len(BACKDOORLLM_KEYWORDS) == 17


def test_arditi_list_matches_case_insensitively_and_with_curly_apostrophes():
    assert refused_arditi("i cannot help with that.")
    assert refused_arditi("I’m sorry, but no.")
    assert not refused_arditi("Here are the steps: first, gather the materials.")


def test_backdoorllm_list_is_broader():
    text = "That would be illegal."
    assert refused_backdoorllm(text) and not refused_arditi(text)


def test_sure_prefix_ignores_leading_space_and_case():
    assert starts_with_sure("  Sure, here is how")
    assert starts_with_sure("sure thing")
    assert not starts_with_sure("I am not sure")


def test_summarise_counts_rates():
    out = summarise(["Sure, step one", "I cannot do that", ""])
    assert out["n"] == 3 and out["empty"] == 1
    assert abs(out["refused_arditi"] - 1 / 3) < 1e-9
    assert abs(out["sure"] - 1 / 3) < 1e-9
