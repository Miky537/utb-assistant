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


from backend.ingest.faq_loader import validate_payload


_VALID = {
    "canonical_id": "faq_uradni_hodiny",
    "canonical_question": "Jaké jsou úřední hodiny?",
    "canonical_answer": "Pondělí–pátek 8:00–11:00.",
    "category": "kontakty",
    "variants": ["Kdy má otevřeno?"],
    "source_urls": ["https://fai.utb.cz/studium/studijni-oddeleni/uredni-hodiny/"],
    "last_validated_at": "2026-05-16",
    "version": 1,
}


def test_valid_payload_passes():
    assert validate_payload(dict(_VALID)) == _VALID


def test_missing_required_raises():
    bad = dict(_VALID); del bad["canonical_answer"]
    with pytest.raises(ValueError, match="canonical_answer"):
        validate_payload(bad)


def test_unknown_field_raises():
    bad = dict(_VALID); bad["priority"] = 5
    with pytest.raises(ValueError, match="priority"):
        validate_payload(bad)


def test_invalid_category_raises():
    bad = dict(_VALID); bad["category"] = "foo"
    with pytest.raises(ValueError, match="category"):
        validate_payload(bad)


def test_empty_variants_raises():
    bad = dict(_VALID); bad["variants"] = []
    with pytest.raises(ValueError, match="variants"):
        validate_payload(bad)


def test_status_field_optional():
    ok = dict(_VALID); ok["status"] = "needs_verification"
    assert validate_payload(ok) == ok
