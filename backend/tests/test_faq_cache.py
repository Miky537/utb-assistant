"""Unit tests for the FAQ semantic cache."""
import os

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


from backend.faq_cache import _check_faq_hit, _chunk_markdown


# threshold logic
@pytest.mark.parametrize("t1,t2,id1,id2,expected", [
    # threshold + margin (different canonical_ids)
    (0.95, 0.80, "a", "b", True),    # strong hit, ids differ, margin fine
    (0.70, 0.50, "a", "b", False),   # below threshold (0.78)
    (0.95, 0.93, "a", "b", False),   # ids differ, margin too small → ambiguous
    (0.95, None, "a", None, True),   # only 1 result
    (None, None, None, None, False), # empty
    (0.78, 0.50, "a", "b", True),    # at threshold (inclusive)
    (0.94, 0.90, "a", "b", True),    # ids differ, margin == 0.04 inclusive
    # same-id bypass (margin doesn't apply)
    (0.95, 0.94, "a", "a", True),    # ids match → tiny margin OK
    (0.81, 0.80, "a", "a", True),    # ids match → near-tie OK
    (0.77, 0.50, "a", "a", False),   # ids match but BELOW threshold → still no hit
    # mixed None handling
    (0.95, 0.93, "a", None, False),  # top2_id None + ids treated as different → margin applies
])
def test_check_faq_hit(t1, t2, id1, id2, expected):
    assert _check_faq_hit(t1, t2, id1, id2) is expected


# chunker — word-aware, never splits inside a token
def test_chunker_preserves_text():
    text = "Úřední hodiny: pondělí 8:00–11:00.\nKontakt: studium@fai.utb.cz"
    assembled = "".join(chunk for _, chunk in _chunk_markdown(text))
    assert assembled == text


def test_chunker_preserves_markdown_links():
    """[label](url) must not be split mid-token — protects against bracket
    breakage that breaks frontend markdown rendering."""
    text = "Viz [úřední hodiny](https://fai.utb.cz/studium/studijni-oddeleni/uredni-hodiny/) pro detail."
    events = list(_chunk_markdown(text))
    for _, chunk in events:
        # No chunk should end mid-token (whitespace boundary only or stream end)
        assert not chunk or chunk[-1].isspace() or chunk == events[-1][1]
    assembled = "".join(chunk for _, chunk in events)
    assert assembled == text


def test_chunker_emits_multiple_tokens_for_long_text():
    text = " ".join(["word%d" % i for i in range(20)])  # ~140 chars
    events = list(_chunk_markdown(text))
    assert len(events) >= 2
    assembled = "".join(chunk for _, chunk in events)
    assert assembled == text


def test_chunker_handles_empty():
    assert list(_chunk_markdown("")) == []


from scripts.generate_faq_variants import _merge_variants


def test_merge_preserves_existing_first():
    existing = ["Kdy je otevřeno?", "Úřední hodiny FAI"]
    new = ["Kdy je otevreno?", "Otevírací doba"]  # 1st dup of existing[0]
    out = _merge_variants(existing, new)
    assert out[:2] == existing
    assert "Otevírací doba" in out
    assert len(out) == 3                          # the dup is dropped


def test_merge_dedupes_via_normalization():
    existing = ["Úřední hodiny"]
    new = ["UREDNI HODINY", "uředni hodiny "]     # both normalize the same
    assert _merge_variants(existing, new) == existing


def test_merge_skips_empty():
    assert _merge_variants(["x"], ["", "  "]) == ["x"]


from unittest.mock import MagicMock

import numpy as np

from backend.ingest.index_faq import build_points
from backend.ingest.update_pipeline import stable_uuid


def test_build_points_one_per_variant():
    data = {
        "canonical_id": "faq_test",
        "canonical_question": "Q?",
        "canonical_answer": "A.",
        "category": "kontakty",
        "variants": ["v1", "v2", "v3"],
        "source_urls": ["https://example.com"],
        "last_validated_at": "2026-05-16",
        "version": 1,
    }
    emb = MagicMock()
    emb.encode.return_value = np.array([[0.1]*1024, [0.2]*1024, [0.3]*1024],
                                       dtype=np.float32)
    points = build_points(data, emb)
    assert len(points) == 3
    assert points[0].id == stable_uuid("faq_test__00")
    assert points[2].id == stable_uuid("faq_test__02")
    assert points[1].payload["variant_text"] == "v2"
    assert points[1].payload["canonical_answer"] == "A."
    assert points[1].payload["canonical_id"] == "faq_test"
    assert list(points[0].vector.keys()) == ["dense"]


def _mk_scored(score, payload):
    sp = MagicMock()
    sp.score = score
    sp.payload = payload
    return sp


def _mk_result(points):
    r = MagicMock()
    r.points = points
    return r


def test_lookup_hit_returns_payload_and_scores():
    from backend.faq_cache import lookup_faq
    emb = MagicMock()
    emb.encode.return_value = np.array([[0.1]*1024], dtype=np.float32)
    qd = MagicMock()
    qd.query_points.return_value = _mk_result([
        _mk_scored(0.95, {"canonical_id": "faq_test", "canonical_answer": "A"}),
        _mk_scored(0.80, {"canonical_id": "faq_other"}),
    ])
    out = lookup_faq("test", _client=qd, _embedder=emb)
    assert out["hit"] is True
    assert out["top1_score"] == 0.95
    assert out["top2_score"] == 0.80
    assert out["payload"]["canonical_id"] == "faq_test"
    assert len(out["dense_vec"]) == 1024


def test_lookup_ambiguous_miss():
    from backend.faq_cache import lookup_faq
    emb = MagicMock()
    emb.encode.return_value = np.array([[0.1]*1024], dtype=np.float32)
    qd = MagicMock()
    qd.query_points.return_value = _mk_result([
        _mk_scored(0.92, {"canonical_id": "a"}),
        _mk_scored(0.91, {"canonical_id": "b"}),
    ])
    out = lookup_faq("test", _client=qd, _embedder=emb)
    assert out["hit"] is False
    assert out["payload"] is None
    assert len(out["dense_vec"]) == 1024


def test_lookup_no_results_returns_dense_vec():
    from backend.faq_cache import lookup_faq
    emb = MagicMock()
    emb.encode.return_value = np.array([[0.1]*1024], dtype=np.float32)
    qd = MagicMock()
    qd.query_points.return_value = _mk_result([])
    out = lookup_faq("test", _client=qd, _embedder=emb)
    assert out["hit"] is False
    assert out["payload"] is None
    assert out["top1_score"] is None
    assert out["top2_score"] is None
    assert len(out["dense_vec"]) == 1024


def test_lookup_faq_qdrant_error_falls_through():
    """When Qdrant raises (e.g. collection 404), lookup must return a miss with dense_vec."""
    from backend.faq_cache import lookup_faq
    emb = MagicMock()
    emb.encode.return_value = np.array([[0.1]*1024], dtype=np.float32)
    qd = MagicMock()
    qd.query_points.side_effect = Exception("collection not found")
    out = lookup_faq("test", _client=qd, _embedder=emb)
    assert out["hit"] is False
    assert out["payload"] is None
    assert out["top1_score"] is None
    assert out["top2_score"] is None
    assert len(out["dense_vec"]) == 1024


def test_stream_faq_hit_emits_sources_tokens_done():
    from backend.faq_cache import stream_faq_hit
    payload = {
        "canonical_question": "Q?",
        "canonical_answer": "Krátká odpověď.",
        "source_urls": ["https://fai.utb.cz/x", "https://fai.utb.cz/y"],
    }
    events = list(stream_faq_hit(payload))
    assert events[0][0] == "sources"
    assert len(events[0][1]) == 2
    assert events[0][1][0]["url"] == "https://fai.utb.cz/x"
    assert events[0][1][0]["title"] == "Q?"
    token_events = [e for e in events if e[0] == "token"]
    assert "".join(t for _, t in token_events) == "Krátká odpověď."
    assert events[-1] == ("done", None)


def test_stream_faq_hit_empty_sources():
    from backend.faq_cache import stream_faq_hit
    events = list(stream_faq_hit({
        "canonical_question": "Q?",
        "canonical_answer": "A.",
        "source_urls": [],
    }))
    assert events[0] == ("sources", [])
    assert events[-1] == ("done", None)


def test_search_documents_skips_embed_when_dense_vec_passed(monkeypatch):
    """When dense_vec is provided, embedding_model.encode must NOT be called for the primary query."""
    from backend import search as search_mod

    calls = []
    orig_encode = search_mod.embedding_model.encode

    def spy(texts, *a, **kw):
        calls.append(list(texts))
        return orig_encode(texts, *a, **kw)

    monkeypatch.setattr(search_mod.embedding_model, "encode", spy)

    # Real call against live Qdrant — verify the primary-query embed was skipped.
    dense = [0.0] * 1024
    docs = search_mod.search_documents("uredni hodiny", n_results=3, dense_vec=dense)
    assert isinstance(docs, list)
    # If the primary embed was skipped, the only encode call would be for the
    # diacritic-stripped variant (if triggered). For ASCII-only queries the
    # stripped path is also skipped → calls == [] or just the stripped variant.
    assert not any(c == ["uredni hodiny"] for c in calls)


from scripts.eval_faq_cache import compute_metrics


def test_metrics_perfect_precision_recall():
    rows = [
        {"expected": "faq_x", "predicted": "faq_x"},
        {"expected": None,    "predicted": None},
    ]
    m = compute_metrics(rows)
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["fp_rate"] == 0.0


def test_metrics_false_positive():
    rows = [
        {"expected": None, "predicted": "faq_x"},   # FP
        {"expected": None, "predicted": None},      # TN
    ]
    m = compute_metrics(rows)
    assert m["fp"] == 1
    assert m["tn"] == 1
    assert m["fp_rate"] == 0.5


from fastapi.testclient import TestClient


def _make_client(monkeypatch):
    """Create a TestClient with warmup-triggering functions patched out."""
    import backend.rag_chatbot as chatbot_mod
    import backend.intent as intent_mod
    monkeypatch.setattr(chatbot_mod, "chat_stream",
                        lambda *a, **kw: iter([("token", "x"), ("done", None)]))
    monkeypatch.setattr(intent_mod, "expand_query", lambda q: q)
    monkeypatch.setattr(intent_mod, "rewrite_query", lambda q: q)
    api_key = "test-key"
    monkeypatch.setenv("FAI_CHAT_API_KEY", api_key)
    from backend.api.main import app
    return TestClient(app, raise_server_exceptions=False), api_key


def test_chat_endpoint_faq_hit_streams_canned_answer(monkeypatch):
    """First-turn /chat with cache HIT yields canned answer events, no chat_stream call."""
    from backend.api import routes as routes_mod

    fake_payload = {
        "canonical_question": "Q?",
        "canonical_answer": "Krátká odpověď.",
        "source_urls": ["https://fai.utb.cz/x"],
    }
    monkeypatch.setattr(routes_mod, "lookup_faq",
                        lambda q: {"hit": True, "payload": fake_payload,
                                   "top1_score": 0.95, "top2_score": 0.80,
                                   "dense_vec": [0.0]*1024})
    chat_stream_called = []
    monkeypatch.setattr(routes_mod, "chat_stream",
                        lambda *a, **kw: chat_stream_called.append(True) or iter([]))

    client, api_key = _make_client(monkeypatch)
    r = client.post("/chat",
                    headers={"x-api-key": api_key},
                    json={"query": "test", "history": []})
    assert r.status_code == 200
    body = r.text
    assert '"type": "sources"' in body
    assert '"type": "token"' in body
    assert '"type": "done"' in body
    assert chat_stream_called == []  # cache hit means chat_stream NOT called


def test_chat_endpoint_faq_miss_falls_through_to_rag(monkeypatch):
    """First-turn /chat with cache MISS forwards dense_vec to search_documents."""
    from backend.api import routes as routes_mod

    fake_dense = [0.1] * 1024
    monkeypatch.setattr(routes_mod, "lookup_faq",
                        lambda q: {"hit": False, "payload": None,
                                   "top1_score": 0.50, "top2_score": None,
                                   "dense_vec": fake_dense})
    search_calls = []
    def fake_search(query, dense_vec=None, **kw):
        search_calls.append({"query": query, "dense_vec": dense_vec})
        return [{"text": "doc", "url": "u", "source": "u"}]
    monkeypatch.setattr(routes_mod, "search_documents", fake_search)
    chat_stream_calls = []
    def fake_chat(*args, **kw):
        chat_stream_calls.append({"args": args, "documents": kw.get("documents")})
        yield ("token", "answer")
        yield ("done", None)
    monkeypatch.setattr(routes_mod, "chat_stream", fake_chat)

    client, api_key = _make_client(monkeypatch)
    r = client.post("/chat",
                    headers={"x-api-key": api_key},
                    json={"query": "test", "history": []})
    assert r.status_code == 200
    assert len(search_calls) == 1
    assert search_calls[0]["dense_vec"] == fake_dense  # shared dense_vec forwarded
    assert len(chat_stream_calls) == 1
    assert chat_stream_calls[0]["documents"] is not None  # docs passed to chat_stream


def test_chat_endpoint_multiturn_skips_faq_cache(monkeypatch):
    """Multi-turn /chat (history non-empty) goes through full RAG, never calls lookup_faq."""
    from backend.api import routes as routes_mod

    lookup_calls = []
    monkeypatch.setattr(routes_mod, "lookup_faq",
                        lambda q: lookup_calls.append(q) or {"hit": True, "payload": {}, "top1_score": 1, "top2_score": 0, "dense_vec": [0.0]*1024})
    monkeypatch.setattr(routes_mod, "chat_stream",
                        lambda *a, **kw: iter([("token", "x"), ("done", None)]))

    client, api_key = _make_client(monkeypatch)
    r = client.post("/chat",
                    headers={"x-api-key": api_key},
                    json={"query": "follow-up?",
                          "history": [
                              {"role": "user", "content": "prev q"},
                              {"role": "assistant", "content": "prev a"},
                          ]})
    assert r.status_code == 200
    assert lookup_calls == []  # FAQ NOT consulted on multi-turn


def test_lookup_faq_passes_canonical_ids_to_check():
    """lookup_faq must extract canonical_id from each point payload and forward
    to _check_faq_hit, so same-FAQ top1/top2 bypass the margin guard."""
    from backend.faq_cache import lookup_faq
    emb = MagicMock()
    emb.encode.return_value = np.array([[0.1]*1024], dtype=np.float32)
    qd = MagicMock()
    # Both points share canonical_id "faq_x" → would normally fail margin (0.81-0.80=0.01)
    # but same-id rule must allow the hit.
    qd.query_points.return_value = _mk_result([
        _mk_scored(0.81, {"canonical_id": "faq_x", "canonical_answer": "A"}),
        _mk_scored(0.80, {"canonical_id": "faq_x", "canonical_answer": "B"}),
    ])
    out = lookup_faq("test", _client=qd, _embedder=emb)
    assert out["hit"] is True
    assert out["payload"]["canonical_id"] == "faq_x"
