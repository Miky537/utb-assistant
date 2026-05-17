#!/usr/bin/env python3
"""Hybrid search (dense + BM25, RRF fusion) and cross-encoder reranking."""

import logging
import time

VERBOSE = True

_retrieval_logger = logging.getLogger("fai_chat_api.retrieval")

from backend.constants import RERANKER_TEXT_CHARS, ALPHA_PRIOR
from backend.priors import _compute_authority_prior
from backend._timing import emit as _T_emit
from qdrant_client.models import SearchParams, QuantizationSearchParams

from backend.config import (
    embedding_model, sparse_model, reranker, _RERANKER_AVAILABLE,
    client, COLLECTION_NAME, qdrant_models,
    FusionQuery, Fusion, Prefetch, SparseVector,
    TOP_K_RESULTS, RERANK_TOP_N,
    DENSE_PREFETCH_LIMIT, SPARSE_PREFETCH_LIMIT,
    RRF_LIMIT_MULTIPLIER,
    CE_ABS_FLOOR,
    _SearchResults,
)

_QUANTIZATION_SEARCH = SearchParams(
    quantization=QuantizationSearchParams(rescore=True)
)

from backend.intent import _prepare_bm25_query, _query_asks_archive
from backend.ingest.text_utils import lemmatize_text, strip_diacritics


def _build_ce_input(payload: dict, text: str, max_chars: int) -> str:
    """Prefix chunk text with bracketed payload tags for the cross-encoder."""
    tags: list[str] = []
    if payload.get('post_type'):
        tags.append(f"[TYPE:{payload['post_type']}]")
    if payload.get('content_kind'):
        tags.append(f"[KIND:{payload['content_kind']}]")
    pub = (payload.get('published_at') or '')[:4]
    if pub:
        tags.append(f"[YEAR:{pub}]")
    if payload.get('page_category'):
        tags.append(f"[CAT:{payload['page_category']}]")
    prefix = " ".join(tags)
    if not prefix:
        return (text or '')[:max_chars]
    body_budget = max(0, max_chars - len(prefix) - 1)
    return f"{prefix} {(text or '')[:body_budget]}".strip()


def _point_to_doc(point) -> dict:
    """Convert a Qdrant ScoredPoint to a flat document dict."""
    return {
        'text': point.payload.get('text', ''),
        'title': point.payload.get('title', 'Neznámý'),
        'source': point.payload.get('source', ''),
        'source_type': point.payload.get('source_type', ''),
        'url': point.payload.get('url', ''),
        'score': getattr(point, 'score', 0.0),
        'language': point.payload.get('language', ''),
        'document_kind': point.payload.get('document_kind', ''),
        'content_kind': point.payload.get('content_kind', ''),
        'post_type': point.payload.get('post_type', ''),
        'published_at': point.payload.get('published_at', ''),
        'modified_at': point.payload.get('modified_at', ''),
        'page_number': point.payload.get('page_number'),
        'program': point.payload.get('program', ''),
        'academic_year': point.payload.get('academic_year', ''),
        'table_header': point.payload.get('table_header', ''),
        'table_section': point.payload.get('table_section', ''),
        'page_category': point.payload.get('page_category', ''),
        'degree_level': point.payload.get('degree_level', ''),
        'chunk_index': point.payload.get('chunk_index', 0),
        'total_chunks': point.payload.get('total_chunks', 1),
        'section_heading': point.payload.get('section_heading', ''),
        'event_type': point.payload.get('event_type', ''),
        'date_start': point.payload.get('date_start', ''),
        'date_end': point.payload.get('date_end', ''),
        'semester': point.payload.get('semester', ''),
        'wp_categories': point.payload.get('wp_categories', []),
        'wp_tags': point.payload.get('wp_tags', []),
        'org_structure': point.payload.get('org_structure', []),
    }


# Shared retrieval core: RRF fusion + CE rerank. Callers prepare vectors.
def _retrieval_core(
    query: str,
    dense_vec: list[float],
    sparse_vec,
    sparse_lemma_vec,
    n_results: int,
    collection_name: str = None,
    sparse_weighted_vec=None,
    dense_vec_stripped: list[float] | None = None,
    sparse_vec_stripped=None,
    sparse_lemma_vec_stripped=None,
    sparse_weighted_vec_stripped=None,
    rerank_top_n: int | None = None,
) -> tuple[list, dict | None]:
    """RRF fusion + authority prior + CE rerank."""
    if collection_name is None:
        collection_name = COLLECTION_NAME
    _archive_filter = None if _query_asks_archive(query) else qdrant_models.Filter(
        must_not=[qdrant_models.FieldCondition(
            key="is_archive",
            match=qdrant_models.MatchValue(value=True),
        )]
    )

    # sparse_weighted leg targets the field-weighted index where title /
    # heading / breadcrumb / slug tokens are repeated (TF-injection BM25F,
    # see `chunking._build_weighted_text`).
    prefetches = [
        Prefetch(query=dense_vec, using="dense", limit=DENSE_PREFETCH_LIMIT,
                 filter=_archive_filter),
        Prefetch(
            query=SparseVector(
                indices=sparse_vec.indices.tolist(),
                values=sparse_vec.values.tolist()
            ),
            using="sparse",
            limit=SPARSE_PREFETCH_LIMIT,
            filter=_archive_filter,
        ),
        Prefetch(
            query=SparseVector(
                indices=sparse_lemma_vec.indices.tolist(),
                values=sparse_lemma_vec.values.tolist()
            ),
            using="sparse_lemma",
            limit=SPARSE_PREFETCH_LIMIT,
            filter=_archive_filter,
        ),
    ]
    if sparse_weighted_vec is not None:
        prefetches.append(Prefetch(
            query=SparseVector(
                indices=sparse_weighted_vec.indices.tolist(),
                values=sparse_weighted_vec.values.tolist()
            ),
            using="sparse_weighted",
            limit=SPARSE_PREFETCH_LIMIT,
            filter=_archive_filter,
        ))
    # Diacritic-stripped parallel streams — handles Czech typed without diacritics.
    if dense_vec_stripped is not None:
        prefetches.append(Prefetch(
            query=dense_vec_stripped, using="dense",
            limit=DENSE_PREFETCH_LIMIT, filter=_archive_filter,
        ))
    if sparse_vec_stripped is not None:
        prefetches.append(Prefetch(
            query=SparseVector(
                indices=sparse_vec_stripped.indices.tolist(),
                values=sparse_vec_stripped.values.tolist()
            ),
            using="sparse",
            limit=SPARSE_PREFETCH_LIMIT,
            filter=_archive_filter,
        ))
    if sparse_lemma_vec_stripped is not None:
        prefetches.append(Prefetch(
            query=SparseVector(
                indices=sparse_lemma_vec_stripped.indices.tolist(),
                values=sparse_lemma_vec_stripped.values.tolist()
            ),
            using="sparse_lemma",
            limit=SPARSE_PREFETCH_LIMIT,
            filter=_archive_filter,
        ))
    if sparse_weighted_vec_stripped is not None:
        prefetches.append(Prefetch(
            query=SparseVector(
                indices=sparse_weighted_vec_stripped.indices.tolist(),
                values=sparse_weighted_vec_stripped.values.tolist()
            ),
            using="sparse_weighted",
            limit=SPARSE_PREFETCH_LIMIT,
            filter=_archive_filter,
        ))

    rrf_limit = n_results * RRF_LIMIT_MULTIPLIER
    _t_qd = time.perf_counter()
    results = client.query_points(
        collection_name=collection_name,
        prefetch=prefetches,
        query=FusionQuery(fusion=Fusion.RRF),
        limit=rrf_limit,
        with_payload=True,
        search_params=_QUANTIZATION_SEARCH,
    )
    _T_emit('qdrant_query', (time.perf_counter() - _t_qd) * 1000.0)
    candidates = results.points

    # Authority-prior re-sort: multiply RRF score by 1 + ALPHA_PRIOR*(prior-0.5).
    _t_pr = time.perf_counter()
    if candidates:
        candidates = [
            pt for _, pt in sorted(
                (
                    (
                        getattr(pt, 'score', 0.0)
                        * (1.0 + ALPHA_PRIOR * (_compute_authority_prior(pt.payload or {}) - 0.5)),
                        pt,
                    )
                    for pt in candidates
                ),
                key=lambda x: -x[0],
            )
        ]
    _T_emit('authority_prior', (time.perf_counter() - _t_pr) * 1000.0)

    ce_scores: dict | None = None
    if _RERANKER_AVAILABLE and candidates:
        _t_ce = time.perf_counter()
        _pool_size = rerank_top_n if rerank_top_n is not None else RERANK_TOP_N
        pool = candidates[:_pool_size]
        pairs = [
            (query, _build_ce_input(pt.payload or {}, pt.payload.get('text', '') or '', RERANKER_TEXT_CHARS))
            for pt in pool
        ]
        raw_scores = reranker.predict(pairs, show_progress_bar=False)
        ce_scores = {pt.id: float(s) for pt, s in zip(pool, raw_scores)}
        _T_emit('ce_rerank_primary', (time.perf_counter() - _t_ce) * 1000.0)

    return candidates, ce_scores


def search_documents(
    query: str,
    n_results: int = TOP_K_RESULTS,
    rerank_top_n: int | None = None,
    dense_vec: list[float] | None = None,
) -> list[dict]:
    """Production retrieval: dense + BM25 (incl. diacritic-stripped legs), RRF
    fusion, authority-prior re-sort, cross-encoder rerank, return top-N.

    Single path since Sprint 15 (commit 22dc1a9). The prior heuristic stack
    (`h1_query_expansion`, `h3_contact_side_search`, `h4_admissions_side_search`,
    `h5_admin_contact_ce`, `h_degree_level`, `ce_pipeline` source expansion) was
    retired after RERANK_TOP_N grew 20→80. At pool=20 the heuristics did some
    of the CE's job (re-pinning canonicals, expanding to admin sources); at
    pool=80 the CE itself sees those candidates and the heuristics started
    steering it wrong. See backend/docs/EVAL_RESULTS.md Sprint 15 row.

    `rerank_top_n` overrides the module-level `RERANK_TOP_N` for ad-hoc A/B
    sweeps (e.g. `compare_variants.py --rerank-top-n 20`). None = use default.
    """
    _t_search = time.perf_counter()

    _t = time.perf_counter()
    if dense_vec is None:
        dense_vec = embedding_model.encode([query])[0].tolist()
    if VERBOSE: print(f"   ⏱ dense embed: {time.perf_counter()-_t:.2f}s")
    _T_emit('embed_dense', (time.perf_counter()-_t) * 1000.0)

    _t = time.perf_counter()
    bm25_query = _prepare_bm25_query(query)
    bm25_lemma_query = lemmatize_text(bm25_query)
    sparse_vec = list(sparse_model.embed([bm25_query]))[0]
    sparse_lemma_vec = list(sparse_model.embed([bm25_lemma_query]))[0]
    # Weighted leg uses the raw query — index-side TF-injection already
    # carries the field weights; BM25 extras here would dilute the match.
    sparse_weighted_vec = list(sparse_model.embed([query]))[0]
    if VERBOSE: print(f"   ⏱ BM25 embed: {time.perf_counter()-_t:.2f}s")
    _T_emit('embed_sparse', (time.perf_counter()-_t) * 1000.0)

    # Diacritic-stripped parallel streams (Czech typed without diacritics).
    dense_vec_stripped = None
    sparse_vec_stripped = None
    sparse_lemma_vec_stripped = None
    sparse_weighted_vec_stripped = None
    query_stripped = strip_diacritics(query)
    if query_stripped != query:
        _t = time.perf_counter()
        dense_vec_stripped = embedding_model.encode([query_stripped])[0].tolist()
        bm25_query_stripped = _prepare_bm25_query(query_stripped)
        bm25_lemma_query_stripped = lemmatize_text(bm25_query_stripped)
        sparse_vec_stripped = list(sparse_model.embed([bm25_query_stripped]))[0]
        sparse_lemma_vec_stripped = list(sparse_model.embed([bm25_lemma_query_stripped]))[0]
        sparse_weighted_vec_stripped = list(sparse_model.embed([query_stripped]))[0]
        if VERBOSE: print(f"   ⏱ stripped embed: {time.perf_counter()-_t:.2f}s")
        _T_emit('embed_sparse_stripped', (time.perf_counter()-_t) * 1000.0)

    _t = time.perf_counter()
    candidates, ce_scores = _retrieval_core(
        query, dense_vec, sparse_vec, sparse_lemma_vec, n_results,
        sparse_weighted_vec=sparse_weighted_vec,
        dense_vec_stripped=dense_vec_stripped,
        sparse_vec_stripped=sparse_vec_stripped,
        sparse_lemma_vec_stripped=sparse_lemma_vec_stripped,
        sparse_weighted_vec_stripped=sparse_weighted_vec_stripped,
        rerank_top_n=rerank_top_n,
    )
    if VERBOSE: print(f"   ⏱ RRF + CE core ({len(candidates)} candidates): {time.perf_counter()-_t:.2f}s")
    _T_emit('rrf_ce_core_total', (time.perf_counter()-_t) * 1000.0)

    if ce_scores:
        ranked = sorted(candidates, key=lambda pt: -ce_scores.get(pt.id, -999))
    else:
        ranked = list(candidates)
    diverse = list(ranked[:n_results])

    # Sole-result CE floor (off-topic guardrail).
    if len(diverse) == 1 and ce_scores:
        if ce_scores.get(diverse[0].id, -999) < CE_ABS_FLOOR:
            diverse = []

    docs = [_point_to_doc(pt) for pt in diverse]
    if ce_scores:
        surviving_ids = {pt.id for pt in diverse}
        surviving_scores = [v for k, v in ce_scores.items() if k in surviving_ids]
        max_ce = max(surviving_scores) if surviving_scores else None
    else:
        max_ce = None
    docs = _SearchResults(docs)
    docs.max_ce_score = max_ce
    _T_emit('search_documents_total', (time.perf_counter()-_t_search) * 1000.0)
    if VERBOSE:
        if max_ce is not None:
            print(f"   ⏱ SEARCH TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, max_ce={max_ce:.2f})")
        else:
            print(f"   ⏱ SEARCH TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, no CE)")

    # Observability: one-line retrieval log for journalctl — top-N URLs + CE
    # scores so a long-running API process can be diffed against a healthy
    # baseline. Emitted under logger `fai_chat_api.retrieval`.
    if _retrieval_logger.isEnabledFor(logging.INFO):
        top_ids = [(d.get('url') or d.get('source') or '')[:80] for d in docs[:5]]
        top_ce = [round(ce_scores.get(pt.id, 0.0), 3) for pt in diverse[:5]] if ce_scores else []
        _retrieval_logger.info(
            "retrieval q=%r n=%d max_ce=%s top_urls=%s top_ce=%s",
            query[:200], len(docs),
            f"{max_ce:.3f}" if max_ce is not None else None,
            top_ids, top_ce,
        )
    return docs
