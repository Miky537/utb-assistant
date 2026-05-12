#!/usr/bin/env python3
"""Hybrid search (dense + BM25, RRF fusion) and cross-encoder reranking."""

import datetime
import logging
import re
import time

# Set to False to suppress timing/debug output (e.g. during tests).
VERBOSE = True

_retrieval_logger = logging.getLogger("fai_chat_api.retrieval")

from backend.constants import (
    RERANKER_TEXT_CHARS, ADMIN_RERANK_CAP, ALPHA_PRIOR,
    SUBJECT_LIST_BYPASS_MAX,
    H5_ADMIN_CONTACT_CE_DEFAULT_ENABLED,
)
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
    CONTACT_PREFETCH_LIMIT, CONTACT_RESULT_LIMIT,
    CE_CONTEXT_MARGIN, CE_EXTRA_MARGIN, CE_ABS_FLOOR, CE_AUTHORITY_FLOOR,
    _SearchResults, _normalize_match_text, _merge_unique_points,
)

_QUANTIZATION_SEARCH = SearchParams(
    quantization=QuantizationSearchParams(rescore=True)
)
from backend.intent import (
    expand_query, rewrite_query, _prepare_bm25_query, _slang_expand,
    _query_asks_semester_dates, _query_is_administrative_howto,
    _query_asks_subject_list, _query_program, _query_study_year,
    _query_academic_year, _meaningful_token_count,
    _query_asks_admin_contact, _query_asks_archive,
    _query_targets_admissions, _query_degree_level,
    _expand_program_acronyms,
)
from backend.ingest.text_utils import lemmatize_text, strip_diacritics
from backend.authority import _payload_year_start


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
        pool = candidates[:RERANK_TOP_N]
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
    disabled: frozenset[str] | None = None,
) -> list[dict]:
    # Strip trailing "?" so all downstream caches key on the canonical form.
    # Broader punctuation strip regressed eval (~34 % of queries end in .,!;:).
    query = query.rstrip(' \t\n\r?')
    disabled = disabled or frozenset()
    admin_query = _query_is_administrative_howto(query)

    _t_search = time.perf_counter()

    # Gate on non-stopword token count so filler words don't push a short
    # factual query past the expansion threshold.
    _t = time.perf_counter()
    # Deterministic acronym expansion runs always (no toggle); LLM h1 sees
    # already-expanded query so synonyms anchor to canonical program name.
    acronym_exp = _expand_program_acronyms(query)
    dense_query = query + ((" " + acronym_exp) if acronym_exp else "")
    if "h1_query_expansion" not in disabled and _meaningful_token_count(query) < 4:
        expansion = expand_query(dense_query)
        dense_query = dense_query + "\n" + expansion if expansion != dense_query else dense_query
    # Slang expansion (e.g. "statnice" → "státní závěrečné zkoušky") feeds
    # both the dense embedding and BM25 (via _prepare_bm25_query).
    _slang_terms = _slang_expand(query)
    if _slang_terms:
        dense_query = dense_query + "\n" + ' '.join(_slang_terms)
    dense_vec = embedding_model.encode([dense_query])[0].tolist()
    _T_emit('query_expand_and_embed_dense', (time.perf_counter()-_t) * 1000.0)
    if VERBOSE: print(f"   ⏱ query expand + dense embed: {time.perf_counter()-_t:.2f}s")

    _t = time.perf_counter()
    bm25_query = _prepare_bm25_query(query)
    bm25_lemma_query = lemmatize_text(bm25_query)
    sparse_vec = list(sparse_model.embed([bm25_query]))[0]
    sparse_lemma_vec = list(sparse_model.embed([bm25_lemma_query]))[0]
    # Weighted leg uses the raw query — index-side TF-injection already
    # carries the field weights; BM25 extras here would dilute the match.
    sparse_weighted_vec = list(sparse_model.embed([query]))[0]
    _T_emit('embed_sparse', (time.perf_counter()-_t) * 1000.0)
    if VERBOSE: print(f"   ⏱ BM25 embed: {time.perf_counter()-_t:.2f}s")

    # Diacritic-stripped parallel streams. Reuse the expanded `dense_query`
    # (no extra LLM call); rerun BM25 prep on the stripped query to pick up
    # stripped-form inflection rules.
    _t = time.perf_counter()
    dense_vec_stripped = None
    sparse_vec_stripped = None
    sparse_lemma_vec_stripped = None
    sparse_weighted_vec_stripped = None
    query_stripped = strip_diacritics(query)
    if query_stripped != query:
        dense_vec_stripped = embedding_model.encode([strip_diacritics(dense_query)])[0].tolist()
        bm25_query_stripped = _prepare_bm25_query(query_stripped)
        bm25_lemma_query_stripped = lemmatize_text(bm25_query_stripped)
        sparse_vec_stripped = list(sparse_model.embed([bm25_query_stripped]))[0]
        sparse_lemma_vec_stripped = list(sparse_model.embed([bm25_lemma_query_stripped]))[0]
        sparse_weighted_vec_stripped = list(sparse_model.embed([query_stripped]))[0]
        _T_emit('embed_sparse_stripped', (time.perf_counter()-_t) * 1000.0)
        if VERBOSE: print(f"   ⏱ stripped embed: {time.perf_counter()-_t:.2f}s")

    _t = time.perf_counter()
    base_candidates, ce_scores = _retrieval_core(
        query, dense_vec, sparse_vec, sparse_lemma_vec, n_results,
        sparse_weighted_vec=sparse_weighted_vec,
        dense_vec_stripped=dense_vec_stripped,
        sparse_vec_stripped=sparse_vec_stripped,
        sparse_lemma_vec_stripped=sparse_lemma_vec_stripped,
        sparse_weighted_vec_stripped=sparse_weighted_vec_stripped,
    )
    _T_emit('rrf_ce_core_total', (time.perf_counter()-_t) * 1000.0)
    if VERBOSE: print(f"   ⏱ RRF + CE core ({len(base_candidates)} candidates): {time.perf_counter()-_t:.2f}s")

    # Sprint 7 F1: gate contact_side_search on intent. The side-search adds
    # ~1.7 s mean (Sprint-6 latency report); skip when the query has no
    # contact / admin-entity / office-hours / admin-howto intent — primary
    # RRF still surfaces contact pages on lexical match alone.
    if "h3_contact_side_search" not in disabled and _query_asks_admin_contact(query):
        _t = time.perf_counter()
        contact_filter = qdrant_models.Filter(must=[
            qdrant_models.FieldCondition(
                key="content_kind",
                match=qdrant_models.MatchAny(any=["contact_page"]),
            )
        ])
        _contact_prefetches = [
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
            Prefetch(
                query=SparseVector(
                    indices=sparse_weighted_vec.indices.tolist(),
                    values=sparse_weighted_vec.values.tolist()
                ),
                using="sparse_weighted",
                limit=CONTACT_PREFETCH_LIMIT,
                filter=contact_filter,
            ),
        ]
        if dense_vec_stripped is not None:
            _contact_prefetches.append(Prefetch(
                query=dense_vec_stripped, using="dense",
                limit=CONTACT_PREFETCH_LIMIT, filter=contact_filter,
            ))
        if sparse_vec_stripped is not None:
            _contact_prefetches.append(Prefetch(
                query=SparseVector(
                    indices=sparse_vec_stripped.indices.tolist(),
                    values=sparse_vec_stripped.values.tolist()
                ),
                using="sparse",
                limit=CONTACT_PREFETCH_LIMIT,
                filter=contact_filter,
            ))
        if sparse_lemma_vec_stripped is not None:
            _contact_prefetches.append(Prefetch(
                query=SparseVector(
                    indices=sparse_lemma_vec_stripped.indices.tolist(),
                    values=sparse_lemma_vec_stripped.values.tolist()
                ),
                using="sparse_lemma",
                limit=CONTACT_PREFETCH_LIMIT,
                filter=contact_filter,
            ))
        if sparse_weighted_vec_stripped is not None:
            _contact_prefetches.append(Prefetch(
                query=SparseVector(
                    indices=sparse_weighted_vec_stripped.indices.tolist(),
                    values=sparse_weighted_vec_stripped.values.tolist()
                ),
                using="sparse_weighted",
                limit=CONTACT_PREFETCH_LIMIT,
                filter=contact_filter,
            ))
        contact_results = client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=_contact_prefetches,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=CONTACT_RESULT_LIMIT,
            with_payload=True,
            search_params=_QUANTIZATION_SEARCH,
        )
        contact_points = contact_results.points
        _T_emit('contact_side_search', (time.perf_counter()-_t) * 1000.0)
        if VERBOSE: print(f"   ⏱ contact search: {time.perf_counter()-_t:.2f}s")
    else:
        contact_points = []

    # h4: admissions-page side-search. Pulled in for queries with admissions
    # intent (uchazeč / přijímací řízení / podmínky přijetí frame); filter
    # gates on page_category='admissions' AND optionally degree_level when
    # the query disambiguates Bc/Mgr/PhD. Without this, primary RRF tends
    # to surface PDF směrnice (autoritative but stale-yeared / wrong-level)
    # because of strong sparse matches on directive titles, and the canonical
    # /studium/prijimaci-rizeni/{level}-studium/ web page falls below top-K.
    # Payload-keyed (page_category + degree_level), no per-query keywords.
    admissions_points = []
    if "h4_admissions_side_search" not in disabled and _query_targets_admissions(query):
        _t = time.perf_counter()
        q_degree_for_admissions = _query_degree_level(query)
        _admissions_filter_clauses = [
            qdrant_models.FieldCondition(
                key="page_category",
                match=qdrant_models.MatchValue(value="admissions"),
            )
        ]
        if q_degree_for_admissions:
            _admissions_filter_clauses.append(qdrant_models.FieldCondition(
                key="degree_level",
                match=qdrant_models.MatchValue(value=q_degree_for_admissions),
            ))
        admissions_filter = qdrant_models.Filter(must=_admissions_filter_clauses)
        _admissions_prefetches = [
            Prefetch(query=dense_vec, using="dense",
                     limit=CONTACT_PREFETCH_LIMIT, filter=admissions_filter),
            Prefetch(
                query=SparseVector(
                    indices=sparse_vec.indices.tolist(),
                    values=sparse_vec.values.tolist()
                ),
                using="sparse",
                limit=CONTACT_PREFETCH_LIMIT,
                filter=admissions_filter,
            ),
            Prefetch(
                query=SparseVector(
                    indices=sparse_lemma_vec.indices.tolist(),
                    values=sparse_lemma_vec.values.tolist()
                ),
                using="sparse_lemma",
                limit=CONTACT_PREFETCH_LIMIT,
                filter=admissions_filter,
            ),
            Prefetch(
                query=SparseVector(
                    indices=sparse_weighted_vec.indices.tolist(),
                    values=sparse_weighted_vec.values.tolist()
                ),
                using="sparse_weighted",
                limit=CONTACT_PREFETCH_LIMIT,
                filter=admissions_filter,
            ),
        ]
        if dense_vec_stripped is not None:
            _admissions_prefetches.append(Prefetch(
                query=dense_vec_stripped, using="dense",
                limit=CONTACT_PREFETCH_LIMIT, filter=admissions_filter,
            ))
        if sparse_vec_stripped is not None:
            _admissions_prefetches.append(Prefetch(
                query=SparseVector(
                    indices=sparse_vec_stripped.indices.tolist(),
                    values=sparse_vec_stripped.values.tolist()
                ),
                using="sparse",
                limit=CONTACT_PREFETCH_LIMIT,
                filter=admissions_filter,
            ))
        if sparse_lemma_vec_stripped is not None:
            _admissions_prefetches.append(Prefetch(
                query=SparseVector(
                    indices=sparse_lemma_vec_stripped.indices.tolist(),
                    values=sparse_lemma_vec_stripped.values.tolist()
                ),
                using="sparse_lemma",
                limit=CONTACT_PREFETCH_LIMIT,
                filter=admissions_filter,
            ))
        if sparse_weighted_vec_stripped is not None:
            _admissions_prefetches.append(Prefetch(
                query=SparseVector(
                    indices=sparse_weighted_vec_stripped.indices.tolist(),
                    values=sparse_weighted_vec_stripped.values.tolist()
                ),
                using="sparse_weighted",
                limit=CONTACT_PREFETCH_LIMIT,
                filter=admissions_filter,
            ))
        admissions_results = client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=_admissions_prefetches,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=CONTACT_RESULT_LIMIT,
            with_payload=True,
            search_params=_QUANTIZATION_SEARCH,
        )
        admissions_points = admissions_results.points
        _T_emit('admissions_side_search', (time.perf_counter()-_t) * 1000.0)
        if VERBOSE:
            print(f"   ⏱ admissions search ({len(admissions_points)} hits, "
                  f"degree={q_degree_for_admissions or 'any'}): "
                  f"{time.perf_counter()-_t:.2f}s")

    all_candidates = _merge_unique_points(base_candidates, contact_points, admissions_points)

    # Subject-list injection: relevance ranking destroys per-row enumeration
    # because every pdf_table_row from one study plan scores similarly under
    # CE and gets cut by margin pruning. Pull rows directly via filter and
    # pin them; CE pruning below bypasses chunks in `_authority_ids`.
    sp_authority_ids: set = set()
    _q_program = _query_program(query)
    _q_year = _query_study_year(query)
    if _query_asks_subject_list(query) and _q_program and _q_year > 0:
        _t = time.perf_counter()
        # Pass the program token AS STORED — Qdrant text match on this field
        # is case + diacritic sensitive ('softwarove' → 0 hits, 'Softwarov'
        # → 1155). Year is filtered in Python (marker is inside chunk text).
        _prog_token = _q_program.split()[0]
        sp_filter = qdrant_models.Filter(must=[
            qdrant_models.FieldCondition(
                key="content_kind",
                match=qdrant_models.MatchValue(value="pdf_table_row"),
            ),
            qdrant_models.FieldCondition(
                key="program",
                match=qdrant_models.MatchText(text=_prog_token),
            ),
        ])
        sp_points = []
        offset = None
        while True:
            page, offset = client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=sp_filter,
                limit=500,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            sp_points.extend(page)
            if offset is None or not page:
                break
        # Table-row payloads often store only the parent program; the
        # specialization appears only inside the chunk text body.
        if ' — ' in _q_program:
            _parent, _spec = _q_program.split(' — ', 1)
            _parent_norm = _normalize_match_text(_parent)
            _spec_norm = _normalize_match_text(_spec)
        else:
            _parent_norm = _normalize_match_text(_q_program)
            _spec_norm = ''
        # Year marker matches both "1. ročník" / "1.ročník" forms (CS) and
        # "1st year" / "1 year" / "first year" (EN — student types in EN).
        _year_re_cs = re.compile(rf"\b{_q_year}\.\s*rocnik", re.IGNORECASE)
        _year_re_en = re.compile(
            rf"\b{_q_year}(?:st|nd|rd|th)?\s*year", re.IGNORECASE,
        )
        # Subject code (e.g. AB1XX, AP7AK) — drops fallback chunks where
        # _format_study_plan_row failed and only header text was indexed.
        _subject_code_re = re.compile(r'A[A-Z]\d[A-Z]+:')
        matched_pts = []
        for pt in sp_points:
            text_raw = pt.payload.get('text', '')
            prog_norm = _normalize_match_text(pt.payload.get('program', ''))
            text_norm = _normalize_match_text(text_raw)
            if (_parent_norm in prog_norm
                    and (_year_re_cs.search(text_norm)
                         or _year_re_en.search(text_norm))
                    and (not _spec_norm or _spec_norm in text_norm)
                    and _subject_code_re.search(text_raw)):
                matched_pts.append(pt)
        # Same study plan exists across multiple academic years — keep only
        # the latest so the LLM sees the current curriculum exactly once.
        if matched_pts:
            latest_year = max(
                (pt.payload.get('academic_year', '') for pt in matched_pts),
                default='',
            )
            if latest_year:
                matched_pts = [pt for pt in matched_pts
                               if pt.payload.get('academic_year', '') == latest_year]
        # Hard cap on pinned chunks — over-broad triggers (e.g. multi-program
        # match, spec-less queries) can otherwise pin 50+ rows at CE=1.0 and
        # flood the LLM context. Keep the lowest chunk_index rows so the
        # natural curriculum order survives.
        if len(matched_pts) > SUBJECT_LIST_BYPASS_MAX:
            matched_pts.sort(key=lambda pt: pt.payload.get('chunk_index', 0))
            matched_pts = matched_pts[:SUBJECT_LIST_BYPASS_MAX]
        existing_ids = {pt.id for pt in all_candidates}
        for pt in matched_pts:
            sp_authority_ids.add(pt.id)
            if pt.id not in existing_ids:
                all_candidates.append(pt)
                existing_ids.add(pt.id)
        _T_emit('subject_list_bypass', (time.perf_counter()-_t) * 1000.0)
        if VERBOSE: print(f"   ⏱ subject-list bypass ({_q_program!r} y{_q_year}): {len(sp_authority_ids)} rows pinned (from {len(sp_points)} pre-filter) in {time.perf_counter()-_t:.2f}s")

    # Fix subject-list rows to a high CE score so they don't scatter across
    # CE bands and break format_context's consecutive-source grouping.
    if sp_authority_ids and ce_scores is not None:
        for pt in all_candidates:
            if pt.id in sp_authority_ids:
                ce_scores[pt.id] = 1.0
    if (H5_ADMIN_CONTACT_CE_DEFAULT_ENABLED
            and "h5_admin_contact_ce" not in disabled
            and ce_scores and _RERANKER_AVAILABLE):
        _extra_pool = [pt for pt in all_candidates if pt.id not in ce_scores]
        if _extra_pool:
            rerank_limit = ADMIN_RERANK_CAP if admin_query else RERANK_TOP_N
            _extra_pool = _extra_pool[:rerank_limit]
            _t = time.perf_counter()
            _pairs = [
                (query, _build_ce_input(pt.payload or {}, pt.payload.get('text', '') or '', RERANKER_TEXT_CHARS))
                for pt in _extra_pool
            ]
            _scores = reranker.predict(_pairs, show_progress_bar=False)
            for pt, s in zip(_extra_pool, _scores):
                ce_scores[pt.id] = float(s)
            _T_emit('ce_side_search_scoring', (time.perf_counter()-_t) * 1000.0)
            if VERBOSE: print(f"   ⏱ CE side-search scoring ({len(_extra_pool)} extra): {time.perf_counter()-_t:.2f}s")

    # Soft demote: chunks whose degree_level mismatches query intent.
    # Operates on ce_scores so it composes with the CE_ABS_FLOOR pruning
    # below — high-CE matches survive even with a mismatch (rare, but
    # protects against derivation false positives).
    # Skips authority-pinned chunks (subject_list_bypass) to keep curriculum
    # rows stable.
    from backend.constants import DEGREE_LEVEL_DEMOTE_FACTOR
    q_degree = _query_degree_level(query)
    if q_degree and ce_scores and "h_degree_level" not in disabled:
        demoted = 0
        for pt in all_candidates:
            if pt.id in sp_authority_ids:
                continue
            pl_degree = (pt.payload or {}).get('degree_level', '')
            if pl_degree and pl_degree != q_degree:
                if pt.id in ce_scores:
                    ce_scores[pt.id] *= DEGREE_LEVEL_DEMOTE_FACTOR
                    demoted += 1
        if VERBOSE and demoted:
            print(f"   degree_level penalty: demoted {demoted} chunks "
                  f"(query={q_degree!r}, factor={DEGREE_LEVEL_DEMOTE_FACTOR})")
        _retrieval_logger.info(
            "degree_level_penalty q_degree=%s demoted=%d factor=%.2f",
            q_degree, demoted, DEGREE_LEVEL_DEMOTE_FACTOR,
        )

    # CE score desc with year tie-breaking inside each 0.1 CE band so newer
    # documents (e.g. 2025/2026 harmonogram) win over older versions.
    _t = time.perf_counter()
    ranked_points = sorted(
        all_candidates,
        key=lambda pt: (
            round(-(ce_scores.get(pt.id, -999) if ce_scores else 0.0) * 10),
            -_payload_year_start(pt.payload or {}),
        ),
    )
    _authority_ids: set = sp_authority_ids
    _T_emit('sort', (time.perf_counter()-_t) * 1000.0)
    if VERBOSE: print(f"   ⏱ sort: {time.perf_counter()-_t:.2f}s")

    # Top-N by CE ranking, plus pinned authority chunks that fell outside.
    diverse = list(ranked_points[:n_results])
    _diverse_id_set = {pt.id for pt in diverse}
    for pt in ranked_points:
        if pt.id in _authority_ids and pt.id not in _diverse_id_set:
            diverse.append(pt)
            _diverse_id_set.add(pt.id)

    if "ce_pipeline" not in disabled:
        # Batch-score unscored diverse chunks + same-source expansion in one
        # reranker.predict() call to save GPU overhead.
        _pre_ce_diverse = list(diverse)
        _extra_scored_ids: set = set()

        if ce_scores and _RERANKER_AVAILABLE:
            _unscored_diverse = [pt for pt in diverse if pt.id not in ce_scores]

            _diverse_sources: set[str] = {pt.payload.get('source', '') for pt in diverse}
            _diverse_ids_pre = {pt.id for pt in diverse}
            _expand_pts: list = []
            for pt in ranked_points:
                if pt.id in _diverse_ids_pre or pt.id in ce_scores:
                    continue
                if pt.payload.get('source', '') in _diverse_sources:
                    _expand_pts.append(pt)

            _all_to_score = _unscored_diverse + _expand_pts
            if _all_to_score:
                _t_ce2 = time.perf_counter()
                _pairs = [
                    (query, _build_ce_input(pt.payload or {}, pt.payload.get('text', '') or '', RERANKER_TEXT_CHARS))
                    for pt in _all_to_score
                ]
                _scores = reranker.predict(_pairs, show_progress_bar=False)
                for pt, s in zip(_all_to_score, _scores):
                    ce_scores[pt.id] = float(s)
                _extra_scored_ids = {pt.id for pt in _all_to_score}
                if VERBOSE:
                    print(f"   ⏱ CE batch-score ({len(_all_to_score)} extra): {time.perf_counter()-_t_ce2:.2f}s")
                _T_emit('ce_batch_score', (time.perf_counter()-_t_ce2) * 1000.0)

        # CE pruning: relative margin + absolute floor in one pass.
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
                    and pt.payload.get('content_kind') == 'calendar_event'
                    and (_query_academic_year(query) > 0
                         or _payload_year_start(pt.payload or {})
                            >= datetime.date.today().year - 1))
            ]

        if not diverse and _pre_ce_diverse:
            _best_survivor = max(_pre_ce_diverse, key=lambda pt: ce_scores.get(pt.id, -999))
            diverse = [_best_survivor]

        # Re-admit already-scored chunks from surviving sources above CE floor.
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
            # Sort: authority first, then CE bands of 0.1, then newer year
            # (so within a band the most recent academic year surfaces first),
            # then group same source together so format_context can merge
            # consecutive pdf_table_row chunks.
            diverse.sort(key=lambda pt: (
                0 if pt.id in _authority_ids else 1,
                round(-ce_scores.get(pt.id, -999) * 10),
                -_payload_year_start(pt.payload or {}),
                pt.payload.get('source', ''),
            ))
    else:
        # ce_pipeline disabled: sort by CE desc (or retrieval), take top n_results.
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
    _T_emit('search_documents_total', (time.perf_counter()-_t_search) * 1000.0)
    if VERBOSE: print(f"   ⏱ SEARCH TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, max_ce={max_ce:.2f})" if max_ce is not None else f"   ⏱ SEARCH TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, no CE)")
    # One-line retrieval log for journalctl — top-N URLs + CE scores so a
    # long-running API process can be diffed against a healthy baseline.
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


# Pure retrieval baseline (no heuristics) used for A/B eval.
def search_documents_baseline(query: str, n_results: int = TOP_K_RESULTS) -> list[dict]:
    _t_search = time.perf_counter()

    _t = time.perf_counter()
    dense_vec = embedding_model.encode([query])[0].tolist()
    if VERBOSE: print(f"   [BASELINE] dense embed: {time.perf_counter()-_t:.2f}s")

    _t = time.perf_counter()
    bm25_query = _prepare_bm25_query(query)
    bm25_lemma_query = lemmatize_text(bm25_query)
    sparse_vec = list(sparse_model.embed([bm25_query]))[0]
    sparse_lemma_vec = list(sparse_model.embed([bm25_lemma_query]))[0]
    sparse_weighted_vec = list(sparse_model.embed([query]))[0]
    if VERBOSE: print(f"   [BASELINE] BM25 embed: {time.perf_counter()-_t:.2f}s")

    dense_vec_stripped = None
    sparse_vec_stripped = None
    sparse_lemma_vec_stripped = None
    sparse_weighted_vec_stripped = None
    query_stripped = strip_diacritics(query)
    if query_stripped != query:
        dense_vec_stripped = embedding_model.encode([query_stripped])[0].tolist()
        bm25_query_stripped = _prepare_bm25_query(query_stripped)
        bm25_lemma_query_stripped = lemmatize_text(bm25_query_stripped)
        sparse_vec_stripped = list(sparse_model.embed([bm25_query_stripped]))[0]
        sparse_lemma_vec_stripped = list(sparse_model.embed([bm25_lemma_query_stripped]))[0]
        sparse_weighted_vec_stripped = list(sparse_model.embed([query_stripped]))[0]

    _t = time.perf_counter()
    candidates, ce_scores = _retrieval_core(
        query, dense_vec, sparse_vec, sparse_lemma_vec, n_results,
        sparse_weighted_vec=sparse_weighted_vec,
        dense_vec_stripped=dense_vec_stripped,
        sparse_vec_stripped=sparse_vec_stripped,
        sparse_lemma_vec_stripped=sparse_lemma_vec_stripped,
        sparse_weighted_vec_stripped=sparse_weighted_vec_stripped,
    )
    if VERBOSE: print(f"   [BASELINE] RRF + CE core ({len(candidates)} candidates): {time.perf_counter()-_t:.2f}s")

    if ce_scores:
        ranked = sorted(candidates, key=lambda pt: -ce_scores.get(pt.id, -999))
    else:
        ranked = list(candidates)
    diverse = list(ranked[:n_results])

    # Sole result CE floor (off-topic guardrail).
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
    if VERBOSE: print(f"   [BASELINE] TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, max_ce={max_ce})")
    return docs


# Baseline + LLM rewrite for the dense leg; BM25 keeps the raw query.
def search_documents_rewrite(query: str, n_results: int = TOP_K_RESULTS) -> list[dict]:
    _t_search = time.perf_counter()

    _t = time.perf_counter()
    rewritten = rewrite_query(query)
    dense_vec = embedding_model.encode([rewritten])[0].tolist()
    if VERBOSE: print(f"   [REWRITE] dense embed ({rewritten[:60]}): {time.perf_counter()-_t:.2f}s")

    _t = time.perf_counter()
    bm25_query = _prepare_bm25_query(query)
    bm25_lemma_query = lemmatize_text(bm25_query)
    sparse_vec = list(sparse_model.embed([bm25_query]))[0]
    sparse_lemma_vec = list(sparse_model.embed([bm25_lemma_query]))[0]
    sparse_weighted_vec = list(sparse_model.embed([query]))[0]
    if VERBOSE: print(f"   [REWRITE] BM25 embed: {time.perf_counter()-_t:.2f}s")

    # Strip the rewritten dense query too for the diacritic-stripped legs.
    dense_vec_stripped = None
    sparse_vec_stripped = None
    sparse_lemma_vec_stripped = None
    sparse_weighted_vec_stripped = None
    query_stripped = strip_diacritics(query)
    if query_stripped != query:
        dense_vec_stripped = embedding_model.encode([strip_diacritics(rewritten)])[0].tolist()
        bm25_query_stripped = _prepare_bm25_query(query_stripped)
        bm25_lemma_query_stripped = lemmatize_text(bm25_query_stripped)
        sparse_vec_stripped = list(sparse_model.embed([bm25_query_stripped]))[0]
        sparse_lemma_vec_stripped = list(sparse_model.embed([bm25_lemma_query_stripped]))[0]
        sparse_weighted_vec_stripped = list(sparse_model.embed([query_stripped]))[0]

    _t = time.perf_counter()
    candidates, ce_scores = _retrieval_core(
        query, dense_vec, sparse_vec, sparse_lemma_vec, n_results,
        sparse_weighted_vec=sparse_weighted_vec,
        dense_vec_stripped=dense_vec_stripped,
        sparse_vec_stripped=sparse_vec_stripped,
        sparse_lemma_vec_stripped=sparse_lemma_vec_stripped,
        sparse_weighted_vec_stripped=sparse_weighted_vec_stripped,
    )
    if VERBOSE: print(f"   [REWRITE] RRF + CE core ({len(candidates)} candidates): {time.perf_counter()-_t:.2f}s")

    if ce_scores:
        ranked = sorted(candidates, key=lambda pt: -ce_scores.get(pt.id, -999))
    else:
        ranked = list(candidates)
    diverse = list(ranked[:n_results])

    # Sole result CE floor (off-topic guardrail).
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
    if VERBOSE: print(f"   [REWRITE] TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, max_ce={max_ce})")
    return docs


