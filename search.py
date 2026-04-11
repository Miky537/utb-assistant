#!/usr/bin/env python3
"""
Hybrid search (dense + BM25 with RRF fusion) and cross-encoder reranking for the RAG chatbot.
"""

import re
import time

# Set to False to suppress timing/debug output (e.g. during tests)
VERBOSE = True

from constants import RERANKER_TEXT_CHARS, ADMIN_RERANK_CAP
from qdrant_client.models import SearchParams, QuantizationSearchParams

from config import (
    embedding_model, sparse_model, reranker, _RERANKER_AVAILABLE,
    client, COLLECTION_NAME, qdrant_models,
    FusionQuery, Fusion, Prefetch, SparseVector,
    TOP_K_RESULTS, RERANK_TOP_N, MAX_PER_SOURCE, MAX_PER_PROGRAM,
    DENSE_PREFETCH_LIMIT, SPARSE_PREFETCH_LIMIT,
    ADMIN_WEB_PREFETCH_LIMIT, ADMIN_SPARSE_PREFETCH_LIMIT,
    RRF_LIMIT_MULTIPLIER,
    CONTACT_PREFETCH_LIMIT, CONTACT_RESULT_LIMIT, CALENDAR_SOURCE_CAP,
    CE_CONTEXT_MARGIN, CE_EXTRA_MARGIN, CE_ABS_FLOOR, CE_AUTHORITY_FLOOR,
    _SearchResults, _normalize_match_text, _payload_locator, _merge_unique_points,
)

_QUANTIZATION_SEARCH = SearchParams(
    quantization=QuantizationSearchParams(rescore=True)
)
from intent import (
    expand_query, rewrite_query, _prepare_bm25_query,
    _query_targets_study_office, _query_has_specific_topic,
    _query_program, _query_degree_level, _query_study_year,
    _query_asks_subject_list, _query_asks_semester_dates,
    _query_asks_office_hours, _query_asks_program_list,
    _query_is_administrative_howto,
    _study_office_target_path, _admissions_target_path,
    _query_academic_year,
)
from text_utils import lemmatize_text
from authority import (
    _query_overlap_score,
    _payload_program, _payload_matches_program,
    _payload_year_start, _payload_matches_degree_level,
    _payload_matches_study_year, _payload_study_form_penalty,
    _payload_page_distance_penalty,
    _payload_is_quality_web_page,
    _ORG_PAGE_CATEGORIES,
    _focus_study_office_candidates,
)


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
        'page_category': point.payload.get('page_category', ''),
        'chunk_index': point.payload.get('chunk_index', 0),
        'total_chunks': point.payload.get('total_chunks', 1),
        'section_heading': point.payload.get('section_heading', ''),
        'event_type': point.payload.get('event_type', ''),
        'date_start': point.payload.get('date_start', ''),
        'date_end': point.payload.get('date_end', ''),
        'semester': point.payload.get('semester', ''),
    }


# ── Shared retrieval core ─────────────────────────────────────────────────
# Pure retrieval: RRF fusion + CE rerank. Callers prepare their own vectors.
# No intent detection, no expand_query(), no admin/contact side-searches.
def _retrieval_core(
    query: str,
    dense_vec: list[float],
    sparse_vec,
    sparse_lemma_vec,
    n_results: int,
    collection_name: str = None,
) -> tuple[list, dict | None]:
    """
    Universal retrieval: archive filter → 3 prefetches → RRF fusion → CE rerank.

    Returns:
        candidates: list of ScoredPoint from RRF fusion
        ce_scores: dict mapping point.id → float CE score, or None
    """
    if collection_name is None:
        collection_name = COLLECTION_NAME
    # Archive filter
    _query_norm = _normalize_match_text(query)
    _wants_archive = 'archiv' in _query_norm or 'seznam' in _query_norm
    _archive_filter = None if _wants_archive else qdrant_models.Filter(
        must_not=[qdrant_models.FieldCondition(
            key="is_archive",
            match=qdrant_models.MatchValue(value=True),
        )]
    )

    # 3 standard prefetches (dense + sparse + sparse_lemma)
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

    rrf_limit = n_results * RRF_LIMIT_MULTIPLIER
    results = client.query_points(
        collection_name=collection_name,
        prefetch=prefetches,
        query=FusionQuery(fusion=Fusion.RRF),
        limit=rrf_limit,
        with_payload=True,
        search_params=_QUANTIZATION_SEARCH,
    )
    candidates = results.points

    # Cross-encoder reranking
    ce_scores: dict | None = None
    if _RERANKER_AVAILABLE and candidates:
        pool = candidates[:RERANK_TOP_N]
        pairs = [(query, (pt.payload.get('text', '') or '')[:RERANKER_TEXT_CHARS]) for pt in pool]
        raw_scores = reranker.predict(pairs, show_progress_bar=False)
        ce_scores = {pt.id: float(s) for pt, s in zip(pool, raw_scores)}

    return candidates, ce_scores


# Run hybrid search (dense + BM25 + RRF fusion), rerank, apply authority injection, return top docs
def search_documents(
    query: str,
    n_results: int = TOP_K_RESULTS,
    disabled: frozenset[str] | None = None,
) -> list[dict]:
    disabled = disabled or frozenset()
    admin_query = _query_is_administrative_howto(query)

    _t_search = time.perf_counter()

    # ── Embedding (production: with query expansion) ──────────────────────
    _t = time.perf_counter()
    if "h1_query_expansion" not in disabled and len(query.split()) <= 7:
        expansion = expand_query(query)
        dense_query = query + "\n" + expansion if expansion != query else query
    else:
        dense_query = query
    dense_vec = embedding_model.encode([dense_query])[0].tolist()
    if VERBOSE: print(f"   ⏱ query expand + dense embed: {time.perf_counter()-_t:.2f}s")

    _t = time.perf_counter()
    if "h2_bm25_czech_norm" not in disabled:
        bm25_query = _prepare_bm25_query(query)
    else:
        bm25_query = query
    bm25_lemma_query = lemmatize_text(bm25_query)
    sparse_vec = list(sparse_model.embed([bm25_query]))[0]
    sparse_lemma_vec = list(sparse_model.embed([bm25_lemma_query]))[0]
    if VERBOSE: print(f"   ⏱ BM25 embed: {time.perf_counter()-_t:.2f}s")

    # ── Shared retrieval core: RRF + CE rerank ────────────────────────────
    _t = time.perf_counter()
    base_candidates, ce_scores = _retrieval_core(query, dense_vec, sparse_vec, sparse_lemma_vec, n_results)
    if VERBOSE: print(f"   ⏱ RRF + CE core ({len(base_candidates)} candidates): {time.perf_counter()-_t:.2f}s")

    # ── Production-only side-searches (admin, contact) ────────────────────
    _query_norm = _normalize_match_text(query)
    _wants_archive = 'archiv' in _query_norm or 'seznam' in _query_norm
    _archive_filter = None if _wants_archive else qdrant_models.Filter(
        must_not=[qdrant_models.FieldCondition(
            key="is_archive",
            match=qdrant_models.MatchValue(value=True),
        )]
    )

    if "h3_contact_side_search" not in disabled:
        _t = time.perf_counter()
        contact_filter = qdrant_models.Filter(must=[
            qdrant_models.FieldCondition(
                key="content_kind",
                match=qdrant_models.MatchAny(any=["contact_page"]),
            )
        ])
        contact_results = client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                Prefetch(query=dense_vec, using="dense", limit=CONTACT_PREFETCH_LIMIT,
                         filter=contact_filter),
                Prefetch(
                    query=SparseVector(
                        indices=sparse_vec.indices.tolist(),
                        values=sparse_vec.values.tolist()
                    ),
                    using="sparse",
                    limit=CONTACT_PREFETCH_LIMIT,
                    filter=contact_filter,
                ),
                Prefetch(
                    query=SparseVector(
                        indices=sparse_lemma_vec.indices.tolist(),
                        values=sparse_lemma_vec.values.tolist()
                    ),
                    using="sparse_lemma",
                    limit=CONTACT_PREFETCH_LIMIT,
                    filter=contact_filter,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=CONTACT_RESULT_LIMIT,
            with_payload=True,
            search_params=_QUANTIZATION_SEARCH,
        )
        contact_points = contact_results.points
        if VERBOSE: print(f"   ⏱ contact search: {time.perf_counter()-_t:.2f}s")
    else:
        contact_points = []

    web_page_filter = None
    admin_web_points = []
    if "h4_admin_web_side_search" not in disabled and admin_query:
        web_page_filter = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="source_type",
                    match=qdrant_models.MatchValue(value="web"),
                ),
                qdrant_models.FieldCondition(
                    key="post_type",
                    match=qdrant_models.MatchValue(value="page"),
                ),
                qdrant_models.FieldCondition(
                    key="document_kind",
                    match=qdrant_models.MatchValue(value="web_page"),
                ),
            ],
            must_not=[qdrant_models.FieldCondition(
                key="is_archive",
                match=qdrant_models.MatchValue(value=True),
            )] if not _wants_archive else None,
        )
        _t = time.perf_counter()
        admin_web_results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=dense_vec,
            using="dense",
            query_filter=web_page_filter,
            limit=ADMIN_WEB_PREFETCH_LIMIT,
            with_payload=True,
            search_params=_QUANTIZATION_SEARCH,
        )
        admin_web_points = admin_web_results.points
        if VERBOSE: print(f"   ⏱ admin web search: {time.perf_counter()-_t:.2f}s")

    # ── Merge all candidate sources ───────────────────────────────────────
    if admin_web_points:
        all_candidates = _merge_unique_points(admin_web_points, base_candidates, contact_points)
    else:
        all_candidates = _merge_unique_points(base_candidates, contact_points)

    # ── Re-score admin/contact candidates that weren't in the core CE pool ─
    if "h5_admin_contact_ce" not in disabled and ce_scores and _RERANKER_AVAILABLE:
        _extra_pool = [pt for pt in all_candidates if pt.id not in ce_scores]
        if _extra_pool:
            rerank_limit = ADMIN_RERANK_CAP if admin_query else RERANK_TOP_N
            _extra_pool = _extra_pool[:rerank_limit]
            _t = time.perf_counter()
            _pairs = [(query, (pt.payload.get('text', '') or '')[:RERANKER_TEXT_CHARS]) for pt in _extra_pool]
            _scores = reranker.predict(_pairs, show_progress_bar=False)
            for pt, s in zip(_extra_pool, _scores):
                ce_scores[pt.id] = float(s)
            if VERBOSE: print(f"   ⏱ CE side-search scoring ({len(_extra_pool)} extra): {time.perf_counter()-_t:.2f}s")

    # Sort by CE score desc. Unscored candidates fall to the bottom with a
    # -999 sentinel, matching search_documents_baseline.
    _t = time.perf_counter()
    ranked_points = sorted(
        all_candidates,
        key=lambda pt: -(ce_scores.get(pt.id, -999) if ce_scores else 0.0),
    )
    _authority_ids: set = set()
    if VERBOSE: print(f"   ⏱ sort: {time.perf_counter()-_t:.2f}s")
    if "focus_studyoffice" not in disabled:
        ranked_points = _focus_study_office_candidates(query, ranked_points)

    # Simple MAX_PER_SOURCE dedup (same as baseline)
    seen_sources: dict[str, int] = {}
    diverse = []
    for point in ranked_points:
        src = point.payload.get('source', '')
        if seen_sources.get(src, 0) >= MAX_PER_SOURCE:
            continue
        seen_sources[src] = seen_sources.get(src, 0) + 1
        diverse.append(point)
        if len(diverse) >= n_results:
            break

    # Subject-list expansion
    if "h20_subject_list" not in disabled and _query_asks_subject_list(query):
        top_row_source = next(
            (pt.payload.get('source', '') for pt in diverse
             if pt.payload.get('content_kind') in ('pdf_table_row', 'html_table_row')),
            None,
        )
        if top_row_source:
            all_rows: list = []
            _offset = None
            while True:
                _pts, _nxt = client.scroll(
                    collection_name=COLLECTION_NAME,
                    scroll_filter=qdrant_models.Filter(
                        must=[qdrant_models.FieldCondition(
                            key="source",
                            match=qdrant_models.MatchValue(value=top_row_source),
                        )]
                    ),
                    with_payload=True,
                    with_vectors=False,
                    limit=200,
                    offset=_offset,
                )
                all_rows.extend(_pts)
                if _nxt is None:
                    break
                _offset = _nxt
            all_rows.sort(key=lambda pt: int(pt.payload.get('row_index', 0) or 0))
            diverse = all_rows

    # News-post filter — only remove posts if org page has higher CE than posts
    org_page_point = next(
        (pt for pt in ranked_points
         if pt.payload.get('page_category') in _ORG_PAGE_CATEGORIES),
        None,
    ) if "orgpage_injection" not in disabled else None
    if org_page_point is not None:
        _org_ce = ce_scores.get(org_page_point.id, -999) if ce_scores else -999
        _post_ces = [ce_scores.get(pt.id, -999) for pt in diverse
                     if pt.payload.get('post_type') == 'post'] if ce_scores else []
        _median_post_ce = sorted(_post_ces)[len(_post_ces) // 2] if _post_ces else -999
        if _org_ce >= _median_post_ce:
            diverse = [pt for pt in diverse if pt.payload.get('post_type') != 'post']
        if org_page_point.id not in {pt.id for pt in diverse}:
            if len(diverse) >= n_results:
                diverse.pop()
            diverse.insert(0, org_page_point)

    if "ce_pipeline" not in disabled:
        # ── Batch-score all unscored chunks in one CE call ─────────────────────
        # Previously this was 2 separate reranker.predict() calls: one for
        # unscored chunks in `diverse` (authority/injected), another for source
        # expansion candidates.  Merging into a single batch saves GPU overhead.
        _pre_ce_diverse = list(diverse)
        _extra_scored_ids: set = set()

        if ce_scores and _RERANKER_AVAILABLE:
            # 1) Unscored chunks already in diverse (e.g. authority injections)
            _unscored_diverse = [pt for pt in diverse if pt.id not in ce_scores]

            # 2) Potential expansion candidates: unscored chunks from sources
            #    already represented in diverse
            _diverse_sources: set[str] = {pt.payload.get('source', '') for pt in diverse}
            _diverse_ids_pre = {pt.id for pt in diverse}
            _expand_pts: list = []
            for pt in ranked_points:
                if pt.id in _diverse_ids_pre or pt.id in ce_scores:
                    continue
                if pt.payload.get('source', '') in _diverse_sources:
                    _expand_pts.append(pt)

            # Single batched CE call for both groups
            _all_to_score = _unscored_diverse + _expand_pts
            if _all_to_score:
                _t_ce2 = time.perf_counter()
                _pairs = [(query, (pt.payload.get('text', '') or '')[:RERANKER_TEXT_CHARS]) for pt in _all_to_score]
                _scores = reranker.predict(_pairs, show_progress_bar=False)
                for pt, s in zip(_all_to_score, _scores):
                    ce_scores[pt.id] = float(s)
                # Track which IDs came from outside the initial rerank pool
                _extra_scored_ids = {pt.id for pt in _all_to_score}
                if VERBOSE:
                    print(f"   ⏱ CE batch-score ({len(_all_to_score)} extra): {time.perf_counter()-_t_ce2:.2f}s")

        # CE-based context pruning (relative margin + absolute floor in one pass)
        if ce_scores:
            _best_ce = max(ce_scores.values())
            _ce_floor = _best_ce - CE_CONTEXT_MARGIN
            _ce_floor_extra = _best_ce - CE_EXTRA_MARGIN
            diverse = [
                pt for pt in diverse
                if (pt.id in _authority_ids
                    and ce_scores.get(pt.id, -999) >= CE_AUTHORITY_FLOOR)
                or (pt.id in _extra_scored_ids and pt.id not in _authority_ids
                    and ce_scores.get(pt.id, -999) >= max(_ce_floor_extra, CE_ABS_FLOOR))
                or (pt.id not in _extra_scored_ids
                    and ce_scores.get(pt.id, -999) >= max(_ce_floor, CE_ABS_FLOOR))
                or (_query_asks_semester_dates(query)
                    and pt.payload.get('content_kind') == 'calendar_event')
            ]

        if not diverse and _pre_ce_diverse:
            _best_survivor = max(_pre_ce_diverse, key=lambda pt: ce_scores.get(pt.id, -999))
            diverse = [_best_survivor]

        # ── CE-aware source expansion ──────────────────────────────────────────
        # After CE pruning, re-admit chunks from surviving sources that scored
        # above the CE floor.  All candidates are already scored by the batch
        # call above — no additional reranker.predict() needed.
        if ce_scores and _RERANKER_AVAILABLE:
            _surviving_sources: set[str] = {pt.payload.get('source', '') for pt in diverse}
            _diverse_ids = {pt.id for pt in diverse}
            _expansion: list = []
            _ce_expand_floor = max(_best_ce - CE_CONTEXT_MARGIN, CE_ABS_FLOOR)
            _expand_budget = max(0, n_results - len(diverse))

            for pt in ranked_points:
                if len(_expansion) >= _expand_budget:
                    break
                if pt.id in _diverse_ids:
                    continue
                if pt.payload.get('source', '') not in _surviving_sources:
                    continue
                if ce_scores.get(pt.id, -999) >= _ce_expand_floor:
                    _expansion.append(pt)
                    _diverse_ids.add(pt.id)

            if _expansion:
                diverse.extend(_expansion)
                if VERBOSE:
                    print(f"   ⏱ source expansion: +{len(_expansion)} chunks from existing sources")

        if ce_scores:
            # Band-based sort: CE zaokrouhleno na pásy 0.1, uvnitř pásma vyhraje novější rok.
            # Zabraňuje situaci, kdy starší verze dokumentu (z jiného roku) předbíhá novější
            # jen kvůli zanedbatelnému rozdílu CE skóre.
            # Authority chunks appear first so their curated, topic-specific content
            # frames the answer before regular search results.
            diverse.sort(key=lambda pt: (
                0 if pt.id in _authority_ids else 1,            # authority first
                round(-ce_scores.get(pt.id, -999) * 10),   # primárně: CE pás 0.1 (nižší = lepší)
                -_payload_year_start(pt.payload or {}),      # sekundárně: novější rok napřed
            ))
    else:
        # ce_pipeline disabled: simplest path — sort by CE desc (or retrieval), take top n_results
        diverse.sort(key=lambda pt: -(ce_scores.get(pt.id, getattr(pt, 'score', 0.0)) if ce_scores else getattr(pt, 'score', 0.0)))
        diverse = diverse[:n_results]

    docs = [_point_to_doc(pt) for pt in diverse]
    if ce_scores:
        surviving_ids = {pt.id for pt in diverse}
        surviving_scores = [v for k, v in ce_scores.items() if k in surviving_ids]
        max_ce = max(surviving_scores) if surviving_scores else None
    else:
        max_ce = None
    docs = _SearchResults(docs)
    docs.max_ce_score = max_ce
    if VERBOSE: print(f"   ⏱ SEARCH TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, max_ce={max_ce:.2f})" if max_ce is not None else f"   ⏱ SEARCH TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, no CE)")
    return docs


# ── Baseline search (no heuristics) ──────────────────────────────────────
# Pure retrieval: raw embed → RRF fusion → CE rerank → source dedup → top-K.
# No expand_query, no intent detection, no authority injection, no pinning.
# Used for A/B evaluation to measure true retrieval quality.
def search_documents_baseline(query: str, n_results: int = TOP_K_RESULTS) -> list[dict]:
    _t_search = time.perf_counter()

    # Raw embeddings — no query expansion, no intent detection
    _t = time.perf_counter()
    dense_vec = embedding_model.encode([query])[0].tolist()
    if VERBOSE: print(f"   [BASELINE] dense embed: {time.perf_counter()-_t:.2f}s")

    _t = time.perf_counter()
    bm25_query = _prepare_bm25_query(query)
    bm25_lemma_query = lemmatize_text(bm25_query)
    sparse_vec = list(sparse_model.embed([bm25_query]))[0]
    sparse_lemma_vec = list(sparse_model.embed([bm25_lemma_query]))[0]
    if VERBOSE: print(f"   [BASELINE] BM25 embed: {time.perf_counter()-_t:.2f}s")

    # Shared retrieval core: RRF + CE rerank
    _t = time.perf_counter()
    candidates, ce_scores = _retrieval_core(query, dense_vec, sparse_vec, sparse_lemma_vec, n_results)
    if VERBOSE: print(f"   [BASELINE] RRF + CE core ({len(candidates)} candidates): {time.perf_counter()-_t:.2f}s")

    # Sort by CE score descending, fall back to RRF rank order
    if ce_scores:
        ranked = sorted(candidates, key=lambda pt: -ce_scores.get(pt.id, -999))
    else:
        ranked = list(candidates)

    # Basic source dedup only (MAX_PER_SOURCE cap)
    seen_sources: dict[str, int] = {}
    diverse: list = []
    for pt in ranked:
        src = pt.payload.get('source', '')
        if seen_sources.get(src, 0) >= MAX_PER_SOURCE:
            continue
        seen_sources[src] = seen_sources.get(src, 0) + 1
        diverse.append(pt)
        if len(diverse) >= n_results:
            break

    # Sole result CE floor (off-topic guardrail)
    if len(diverse) == 1 and ce_scores:
        if ce_scores.get(diverse[0].id, -999) < CE_ABS_FLOOR:
            diverse = []

    # Convert to doc dicts + return
    docs = [_point_to_doc(pt) for pt in diverse]
    if ce_scores:
        surviving_ids = {pt.id for pt in diverse}
        surviving_scores = [v for k, v in ce_scores.items() if k in surviving_ids]
        max_ce = max(surviving_scores) if surviving_scores else None
    else:
        max_ce = None
    docs = _SearchResults(docs)
    docs.max_ce_score = max_ce
    if VERBOSE: print(f"   [BASELINE] TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, max_ce={max_ce})")
    return docs


# ── Baseline + LLM query rewriting ───────────────────────────────────────
# Like baseline but rewrites informal/short queries into precise formal queries
# via LLM before dense embedding. BM25 stays on raw query (keyword matching).
def search_documents_rewrite(query: str, n_results: int = TOP_K_RESULTS) -> list[dict]:
    _t_search = time.perf_counter()

    # Rewrite query for dense embedding, keep raw for BM25
    _t = time.perf_counter()
    rewritten = rewrite_query(query)
    dense_vec = embedding_model.encode([rewritten])[0].tolist()
    if VERBOSE: print(f"   [REWRITE] dense embed ({rewritten[:60]}): {time.perf_counter()-_t:.2f}s")

    _t = time.perf_counter()
    bm25_query = _prepare_bm25_query(query)
    bm25_lemma_query = lemmatize_text(bm25_query)
    sparse_vec = list(sparse_model.embed([bm25_query]))[0]
    sparse_lemma_vec = list(sparse_model.embed([bm25_lemma_query]))[0]
    if VERBOSE: print(f"   [REWRITE] BM25 embed: {time.perf_counter()-_t:.2f}s")

    # Shared retrieval core: RRF + CE rerank
    _t = time.perf_counter()
    candidates, ce_scores = _retrieval_core(query, dense_vec, sparse_vec, sparse_lemma_vec, n_results)
    if VERBOSE: print(f"   [REWRITE] RRF + CE core ({len(candidates)} candidates): {time.perf_counter()-_t:.2f}s")

    # Sort by CE score descending
    if ce_scores:
        ranked = sorted(candidates, key=lambda pt: -ce_scores.get(pt.id, -999))
    else:
        ranked = list(candidates)

    # Basic source dedup only (MAX_PER_SOURCE cap)
    seen_sources: dict[str, int] = {}
    diverse: list = []
    for pt in ranked:
        src = pt.payload.get('source', '')
        if seen_sources.get(src, 0) >= MAX_PER_SOURCE:
            continue
        seen_sources[src] = seen_sources.get(src, 0) + 1
        diverse.append(pt)
        if len(diverse) >= n_results:
            break

    # Sole result CE floor (off-topic guardrail)
    if len(diverse) == 1 and ce_scores:
        if ce_scores.get(diverse[0].id, -999) < CE_ABS_FLOOR:
            diverse = []

    # Convert to doc dicts + return
    docs = [_point_to_doc(pt) for pt in diverse]
    if ce_scores:
        surviving_ids = {pt.id for pt in diverse}
        surviving_scores = [v for k, v in ce_scores.items() if k in surviving_ids]
        max_ce = max(surviving_scores) if surviving_scores else None
    else:
        max_ce = None
    docs = _SearchResults(docs)
    docs.max_ce_score = max_ce
    if VERBOSE: print(f"   [REWRITE] TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, max_ce={max_ce})")
    return docs


