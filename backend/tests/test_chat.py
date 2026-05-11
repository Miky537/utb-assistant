"""Snapshot tests for backend.rag_chatbot.chat() — safety net for streaming refactor.

Mocks search_documents + _iter_ollama_tokens so the test doesn't need Qdrant/Ollama
running. Heavy model loading (config.py: torch, sentence-transformers) happens at
import, so first run takes ~10s; subsequent tests are fast.

Each test asserts behavior for one classification path:
  - reject (off-topic, max_ce < MIN_CE_REJECT) — abstain_soft, no LLM call
  - empty (no documents found) — abstain_soft, no LLM call
  - ambiguous (subject-list query without program) — no LLM call
  - normal LLM call (with mocked Ollama token stream)
  - low_confidence flag propagation (verifies note in payload)

Run:
    python -m backend.tests.test_chat
    # or directly:
    python backend/tests/test_chat.py
"""

import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

import warnings
warnings.filterwarnings("ignore")

from backend import rag_chatbot
from backend.search import _SearchResults


def _mock_docs(items: list[dict], max_ce: float | None = 0.5) -> _SearchResults:
    """Build a _SearchResults with given items and max_ce_score."""
    res = _SearchResults(items)
    res.max_ce_score = max_ce
    return res


# ─── Test cases ───────────────────────────────────────────────────────────────

def test_reject_off_topic():
    """max_ce below MIN_CE_REJECT → abstain_soft path, hedge only, no LLM call."""
    docs = _mock_docs([{"text": "irrelevant", "url": "http://x"}], max_ce=0.05)
    with patch.object(rag_chatbot, "search_documents", return_value=docs), \
         patch.object(rag_chatbot, "_iter_ollama_tokens") as mock_stream:
        # append_source_links=False so we can directly assert no LLM-generated content;
        # abstain_soft yields no 'token' events, so answer is empty without the footer.
        answer, returned = rag_chatbot.chat("jaké je počasí v praze", append_source_links=False)
    assert answer == "", f"expected empty answer (no LLM tokens), got: {answer!r}"
    assert len(returned) <= 3, f"expected at most 3 docs, got {len(returned)}"
    mock_stream.assert_not_called()
    print("✅ test_reject_off_topic")


def test_empty_no_docs():
    """No documents found → abstain_soft path, no LLM call, empty answer (no sources to append)."""
    docs = _mock_docs([], max_ce=None)
    with patch.object(rag_chatbot, "search_documents", return_value=docs), \
         patch.object(rag_chatbot, "_iter_ollama_tokens") as mock_stream:
        answer, returned = rag_chatbot.chat("naprosto neznámý dotaz xyz123")
    assert answer == "", f"expected empty answer, got: {answer!r}"
    assert returned == [], f"expected empty returned docs, got {returned!r}"
    mock_stream.assert_not_called()
    print("✅ test_empty_no_docs")


def test_ambiguous_subject_list_no_program():
    """Subject-list query without program → ambiguity prompt, no LLM call."""
    docs = _mock_docs([
        {"text": "swi předměty", "program": "SWI", "url": "http://x"},
        {"text": "iir předměty", "program": "IIR", "url": "http://y"},
    ], max_ce=0.5)
    with patch.object(rag_chatbot, "search_documents", return_value=docs), \
         patch.object(rag_chatbot, "_query_asks_subject_list", return_value=True), \
         patch.object(rag_chatbot, "_query_program", return_value=None), \
         patch.object(rag_chatbot, "_iter_ollama_tokens") as mock_iter:
        answer, returned = rag_chatbot.chat("seznam předmětů")
    assert "Na FAI existuje více studijních programů" in answer, answer
    assert "Upřesněte" in answer, answer
    # docs returned with same items (may be a fresh list copy after refactor)
    assert len(returned) == 2 and returned[0]["url"] == "http://x", returned
    mock_iter.assert_not_called()
    print("✅ test_ambiguous_subject_list_no_program")


def test_normal_llm_call():
    """Normal path → token generator called, tokens collected, source links appended."""
    docs = _mock_docs([
        {"text": "Bakalářské studium trvá 3 roky.", "title": "Studium", "url": "http://fai.utb.cz/x"},
    ], max_ce=0.5)
    captured_payloads = []

    def fake_iter(payload):
        captured_payloads.append(payload)
        for token in ["Bakalářské ", "studium ", "trvá ", "3 ", "roky."]:
            yield token

    with patch.object(rag_chatbot, "search_documents", return_value=docs), \
         patch.object(rag_chatbot, "_iter_ollama_tokens", side_effect=fake_iter):
        answer, returned = rag_chatbot.chat("jak dlouho trvá bakalář")
    assert "Bakalářské studium trvá 3 roky." in answer, answer
    assert "http://fai.utb.cz/x" in answer, answer
    assert "**Zdroje:**" in answer, answer
    assert len(returned) == 1
    # Verify low_confidence note NOT in payload (max_ce 0.5 > RELEVANCE 0.15)
    assert len(captured_payloads) == 1, captured_payloads
    user_msg = captured_payloads[0]["messages"][-1]["content"]
    assert "POZNÁMKA: Relevance" not in user_msg, user_msg
    print("✅ test_normal_llm_call")


def test_low_confidence_flag_propagation():
    """When max_ce is between REJECT and RELEVANCE, payload contains low-confidence note.

    NOTE: With current MIN_CE_REJECT=0.15 and MIN_CE_RELEVANCE=0.30, max_ce=0.20 already
    exercises the partial-confidence branch. We still monkey-patch RELEVANCE explicitly
    so the test stays correct if either threshold drifts.
    """
    docs = _mock_docs([
        {"text": "weak match", "title": "x", "url": "http://x"},
    ], max_ce=0.20)
    captured_payloads = []

    def fake_iter(payload):
        captured_payloads.append(payload)
        yield "OK"

    with patch.object(rag_chatbot, "MIN_CE_RELEVANCE", 0.30), \
         patch.object(rag_chatbot, "search_documents", return_value=docs), \
         patch.object(rag_chatbot, "_iter_ollama_tokens", side_effect=fake_iter):
        rag_chatbot.chat("hraniční dotaz")
    assert len(captured_payloads) == 1, captured_payloads
    user_msg = captured_payloads[0]["messages"][-1]["content"]
    assert "POZNÁMKA: Relevance nalezeného kontextu je nízká" in user_msg, user_msg
    print("✅ test_low_confidence_flag_propagation")


def main():
    print("Loading models (one-time, ~10s)...\n")
    tests = [
        test_reject_off_topic,
        test_empty_no_docs,
        test_ambiguous_subject_list_no_program,
        test_normal_llm_call,
        test_low_confidence_flag_propagation,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            failed += 1
            print(f"❌ {t.__name__}: {e}")
        except Exception as e:
            failed += 1
            print(f"❌ {t.__name__}: {type(e).__name__}: {e}")
    print()
    if failed:
        print(f"FAILED: {failed}/{len(tests)}")
        sys.exit(1)
    print(f"PASSED: {len(tests)}/{len(tests)}")


if __name__ == "__main__":
    main()
