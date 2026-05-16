"""Unit tests for the FAQ semantic cache."""
import pytest

from backend.config import _normalize_faq_query


def test_normalize_strips_diacritics_and_lowercases():
    assert _normalize_faq_query("Úřední Hodiny") == "uredni hodiny"


def test_normalize_strips_punctuation():
    assert _normalize_faq_query("Kdy má otevřeno?") == "kdy ma otevreno"


def test_normalize_collapses_whitespace():
    assert _normalize_faq_query("kdy   má    otevřeno") == "kdy ma otevreno"


def test_normalize_handles_empty():
    assert _normalize_faq_query("") == ""
    assert _normalize_faq_query("   ") == ""
