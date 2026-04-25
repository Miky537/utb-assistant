#!/usr/bin/env python3
"""
Hybrid search (dense + BM25 with RRF fusion) and cross-encoder reranking for the RAG chatbot.
"""

import logging
import re
import time

# Set to False to suppress timing/debug output (e.g. during tests)
VERBOSE = True

_retrieval_logger = logging.getLogger("fai_chat_api.retrieval")

from backend.constants import (
    RERANKER_TEXT_CHARS, ADMIN_RERANK_CAP, ALPHA_PRIOR,
)
from backend.priors import _compute_authority_prior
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
    _meaningful_token_count,
)
from backend.ingest.text_utils import lemmatize_text, strip_diacritics
from backend.authority import _payload_year_start, _ORG_PAGE_CATEGORIES


def _build_ce_input(payload: dict, text: str, max_chars: int) -> str:
    """Prefix the chunk text with a small bracketed metadata header so the
    cross-encoder can disambiguate query-conditional authority signals
    (page vs. post, calendar event vs. random PDF, contact card vs. body
    paragraph, evergreen vs. dated content) directly from the textual
    input — no separate model fine-tune needed.

    Tags expanded only when the payload field is populated; missing fields
    are silently dropped. The body is truncated so the prefix-plus-body
    length stays at most `max_chars`, mirroring the previous bare-text
    contract for `reranker.predict`.

    Pattern: Askari et al., "Injecting the BM25 Score as Text Improves
    BERT-based Re-rankers" (ECIR 2023, arXiv:2301.09728); InsertRank
    2025 (arXiv:2506.14086).
    """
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
    sparse_weighted_vec=None,
    dense_vec_stripped: list[float] | None = None,
    sparse_vec_stripped=None,
    sparse_lemma_vec_stripped=None,
    sparse_weighted_vec_stripped=None,
) -> tuple[list, dict | None]:
    """
    Universal retrieval: archive filter → 3 prefetches → RRF fusion →
    authority-prior re-sort → CE rerank.

    The authority prior (see `backend/priors.py`) is a query-independent
    payload signal applied to every candidate uniformly across heuristic /
    baseline / rewrite paths. Same shape that the deleted `PAGE_TYPE_BOOST`
    + `STALE_POST_PENALTY` had — both are now subsumed by the prior.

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

    # Standard prefetches: dense + sparse (BM25 raw query w/ inflection
    # extras) + sparse_lemma (BM25 lemmatised query). When the caller
    # supplies a sparse_weighted_vec (BM25 of the *raw* user query), we
    # also fan out to the field-weighted index — the same query token,
    # matched against an index where title / heading / breadcrumb / slug
    # are repeated so their TF dominates the document score (TF-injection
    # BM25F variant; see `chunking._build_weighted_text`).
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
    # Diacritic-invariant streams: when the query has diacritics, callers
    # pass parallel vectors built from strip_diacritics(query) so RRF fusion
    # unions hits for both forms. Handles Czech typed without diacritics.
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
    results = client.query_points(
        collection_name=collection_name,
        prefetch=prefetches,
        query=FusionQuery(fusion=Fusion.RRF),
        limit=rrf_limit,
        with_payload=True,
        search_params=_QUANTIZATION_SEARCH,
    )
    candidates = results.points

    # Authority-prior re-sort. Each candidate's RRF score is multiplied by
    # `1 + ALPHA_PRIOR * (prior - 0.5)`, where `prior ∈ [0.1, 1.0]` is a
    # weighted geometric mean of payload signals (post_type, content_kind,
    # URL depth, recency, page_category) plus an archive penalty. With
    # ALPHA_PRIOR=0.30 the multiplier ranges from ~0.88 (low-authority,
    # stale post) to ~1.15 (canonical static page) — bounded by design so
    # CE rerank still owns the final ranking and a strongly relevant
    # low-prior chunk can still surface above a weakly matched evergreen.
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

    # Cross-encoder reranking
    ce_scores: dict | None = None
    if _RERANKER_AVAILABLE and candidates:
        pool = candidates[:RERANK_TOP_N]
        pairs = [
            (query, _build_ce_input(pt.payload or {}, pt.payload.get('text', '') or '', RERANKER_TEXT_CHARS))
            for pt in pool
        ]
        raw_scores = reranker.predict(pairs, show_progress_bar=False)
        ce_scores = {pt.id: float(s) for pt, s in zip(pool, raw_scores)}

    return candidates, ce_scores


# Run hybrid search (dense + BM25 + RRF fusion), rerank, apply authority injection, return top docs
def search_documents(
    query: str,
    n_results: int = TOP_K_RESULTS,
    disabled: frozenset[str] | None = None,
) -> list[dict]:
    # Normalize trailing "?" + whitespace BEFORE the pipeline. Users naturally
    # type questions ending in "?"; that single character changes the BM25
    # token set and shifts the dense embedding (cosine ~0.98 between
    # "Kdy má otevřeno studijní" and the same with "?"). The cascade through
    # RRF + CE rerank is enough to flip top-K and confuse the LLM (it
    # concluded "off-topic" on the "?" variant when the query without "?"
    # returned the right answer). All downstream caches (lru_cache on intent
    # helpers, expand_query, etc.) key on this canonical form too. Stripping
    # only "?" here — broader strip (.,!;:) regressed eval -2 pp because
    # 34 % of eval queries legitimately end with one of those.
    query = query.rstrip(' \t\n\r?')
    disabled = disabled or frozenset()
    admin_query = _query_is_administrative_howto(query)

    _t_search = time.perf_counter()

    # ── Embedding (production: with query expansion) ──────────────────────
    # Gate keys on meaningful (non-stopword) token count, not raw word
    # count: a temporal filler like "teď" / "nyní" added to a 3-word
    # factual query shouldn't push it past the expansion threshold.
    _t = time.perf_counter()
    if "h1_query_expansion" not in disabled and _meaningful_token_count(query) < 4:
        expansion = expand_query(query)
        dense_query = query + "\n" + expansion if expansion != query else query
    else:
        dense_query = query
    # Slang expansion (e.g. "statnice" → "státní závěrečné zkoušky"). Feeds
    # both the dense embedding and — via _prepare_bm25_query — BM25.
    _slang_terms = _slang_expand(query)
    if _slang_terms:
        dense_query = dense_query + "\n" + ' '.join(_slang_terms)
    dense_vec = embedding_model.encode([dense_query])[0].tolist()
    if VERBOSE: print(f"   ⏱ query expand + dense embed: {time.perf_counter()-_t:.2f}s")

    _t = time.perf_counter()
    bm25_query = _prepare_bm25_query(query)
    bm25_lemma_query = lemmatize_text(bm25_query)
    sparse_vec = list(sparse_model.embed([bm25_query]))[0]
    sparse_lemma_vec = list(sparse_model.embed([bm25_lemma_query]))[0]
    # Weighted leg uses the *raw* user query — the index-side TF-injection
    # (title/heading/breadcrumb/parent slug repetition in `text_weighted`)
    # carries the field weights, so adding `_prepare_bm25_query` extras
    # here would dilute the match into the weighted index's repeated zone.
    sparse_weighted_vec = list(sparse_model.embed([query]))[0]
    if VERBOSE: print(f"   ⏱ BM25 embed: {time.perf_counter()-_t:.2f}s")

    # ── Diacritic-invariant streams ───────────────────────────────────────
    # When the query has diacritics, compute parallel vectors from the
    # stripped form and pass them as extra RRF prefetch streams.  No extra
    # LLM expand call — we reuse the already-expanded `dense_query` and just
    # strip it.  Sparse is cheap local CPU, so we re-run _prepare_bm25_query
    # + lemmatize on the stripped query to pick up any stripped-form
    # inflection rules.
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
        if VERBOSE: print(f"   ⏱ stripped embed: {time.perf_counter()-_t:.2f}s")

    # ── Shared retrieval core: RRF + CE rerank ────────────────────────────
    _t = time.perf_counter()
    base_candidates, ce_scores = _retrieval_core(
        query, dense_vec, sparse_vec, sparse_lemma_vec, n_results,
        sparse_weighted_vec=sparse_weighted_vec,
        dense_vec_stripped=dense_vec_stripped,
        sparse_vec_stripped=sparse_vec_stripped,
        sparse_lemma_vec_stripped=sparse_lemma_vec_stripped,
        sparse_weighted_vec_stripped=sparse_weighted_vec_stripped,
    )
    if VERBOSE: print(f"   ⏱ RRF + CE core ({len(base_candidates)} candidates): {time.perf_counter()-_t:.2f}s")

    # ── Production-only side-search (contact) ─────────────────────────────
    if "h3_contact_side_search" not in disabled:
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
        # Diacritic-invariant streams for contact side-search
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
        if VERBOSE: print(f"   ⏱ contact search: {time.perf_counter()-_t:.2f}s")
    else:
        contact_points = []

    # ── Merge all candidate sources ───────────────────────────────────────
    all_candidates = _merge_unique_points(base_candidates, contact_points)

    # ── Structured subject-list injection ─────────────────────────────────
    # When the query is "list subjects in year N of program X" (intent.py
    # detects all three signals), the relevance ranker is the wrong tool:
    # we want enumeration of every required subject, not top-K relevance
    # over per-row pdf_table_row chunks (each row = one subject, all share
    # the same source URL, all score similarly under CE → margin pruning
    # kills all but a few). Pull every matching row directly via Qdrant
    # filter and pin them into the result via _authority_ids; CE pruning
    # at the bottom of this function bypasses authority chunks (line ~326).
    # format_context() in rag_chatbot.py already groups consecutive
    # pdf_table_row chunks by semester/category, so the LLM gets a clean
    # enumerated list.
    sp_authority_ids: set = set()
    _q_program = _query_program(query)
    _q_year = _query_study_year(query)
    if _query_asks_subject_list(query) and _q_program and _q_year > 0:
        _t = time.perf_counter()
        # Server-side narrowing on `program` (text substring): the collection
        # has ~60K pdf_table_row chunks total but only ~150 per program. Pass
        # the FIRST word of the program name AS IT IS STORED — Qdrant's text
        # match is case + diacritic sensitive on this field
        # (verified: 'softwarove'→0 hits but 'Softwarov'→1155). Year filtering
        # then happens in Python because the year marker is inside the chunk
        # `text`, not a separate payload field.
        _prog_token = _q_program.split()[0]  # e.g. 'Softwarové'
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
        # Split "Parent — Specialization" (em-dash) so we can match the
        # specialization against the chunk text — table-row payloads often
        # store only the parent program (e.g. "Informační technologie**")
        # and mention the specialization (e.g. "Kybernetická bezpečnost")
        # only inside the chunk text body.
        if ' — ' in _q_program:
            _parent, _spec = _q_program.split(' — ', 1)
            _parent_norm = _normalize_match_text(_parent)
            _spec_norm = _normalize_match_text(_spec)
        else:
            _parent_norm = _normalize_match_text(_q_program)
            _spec_norm = ''
        # Year marker matches both "1. ročník" (with space, from
        # _format_study_plan_row) and "1.ročník" (no space, from PDF doc titles).
        _year_re = re.compile(rf"\b{_q_year}\.\s*rocnik", re.IGNORECASE)
        # Subject-code regex: A[A-Z]<digit>[A-Z]+: — catches AB1XX, AP7AK, etc.
        # Used to drop fallback chunks where _format_study_plan_row failed and
        # only header/boilerplate text was indexed (no actual subject data).
        _subject_code_re = re.compile(r'A[A-Z]\d[A-Z]+:')
        # Python-side filter: parent program substring + year marker + (if any)
        # specialization substring in text. All comparisons use the diacritic-
        # stripped lowercase form so 'Kybernetická' matches 'kyberneticka'.
        matched_pts = []
        for pt in sp_points:
            text_raw = pt.payload.get('text', '')
            prog_norm = _normalize_match_text(pt.payload.get('program', ''))
            text_norm = _normalize_match_text(text_raw)
            if (_parent_norm in prog_norm
                    and _year_re.search(text_norm)
                    and (not _spec_norm or _spec_norm in text_norm)
                    and _subject_code_re.search(text_raw)):
                matched_pts.append(pt)
        # Same study plan exists in N academic years — keep only the latest one
        # per (program, source-pdf-stem) so the LLM sees the current curriculum
        # exactly once. Without this, "AP1DS Databázové systémy" appears 12×
        # (once per academic year between 2020/21 and 2024/25), wasting context
        # and confusing the answer formatting.
        if matched_pts:
            latest_year = max(
                (pt.payload.get('academic_year', '') for pt in matched_pts),
                default='',
            )
            if latest_year:
                matched_pts = [pt for pt in matched_pts
                               if pt.payload.get('academic_year', '') == latest_year]
        existing_ids = {pt.id for pt in all_candidates}
        for pt in matched_pts:
            sp_authority_ids.add(pt.id)
            if pt.id not in existing_ids:
                all_candidates.append(pt)
                existing_ids.add(pt.id)
        if VERBOSE: print(f"   ⏱ subject-list bypass ({_q_program!r} y{_q_year}): {len(sp_authority_ids)} rows pinned (from {len(sp_points)} pre-filter) in {time.perf_counter()-_t:.2f}s")

    # ── Re-score admin/contact candidates that weren't in the core CE pool ─
    # Pinned subject-list chunks (sp_authority_ids) get a fixed high CE score
    # — they're definitionally relevant for the structured query. Without this,
    # CE batch-score below would assign per-chunk scores that vary across rows
    # of the same study plan, causing them to scatter across CE bands in the
    # final sort and breaking format_context's consecutive same-source grouping
    # (which produces one [Zdroj] block per source page rather than one per row).
    if sp_authority_ids and ce_scores is not None:
        for pt in all_candidates:
            if pt.id in sp_authority_ids:
                ce_scores[pt.id] = 1.0
    if "h5_admin_contact_ce" not in disabled and ce_scores and _RERANKER_AVAILABLE:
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
            if VERBOSE: print(f"   ⏱ CE side-search scoring ({len(_extra_pool)} extra): {time.perf_counter()-_t:.2f}s")

    # Sort by CE score desc, with year-aware tie-breaking: within the same
    # CE band (0.1), prefer newer documents. This ensures fresh content
    # (e.g. 2025/2026 harmonogram) enters the diverse pool before old versions.
    _t = time.perf_counter()
    ranked_points = sorted(
        all_candidates,
        key=lambda pt: (
            round(-(ce_scores.get(pt.id, -999) if ce_scores else 0.0) * 10),
            -_payload_year_start(pt.payload or {}),
        ),
    )
    _authority_ids: set = sp_authority_ids
    if VERBOSE: print(f"   ⏱ sort: {time.perf_counter()-_t:.2f}s")

    # Pre-CE diverse pool: take top-N by CE-aware ranking, plus any pinned
    # authority chunks (subject-list bypass) that fell outside the top-N.
    # MAX_PER_SOURCE was removed 2026-04-23 — eval (compare_variants_*.log)
    # showed it was dead code (reranker + CE margin + n_results are the
    # natural caps).
    diverse = list(ranked_points[:n_results])
    _diverse_id_set = {pt.id for pt in diverse}
    for pt in ranked_points:
        if pt.id in _authority_ids and pt.id not in _diverse_id_set:
            diverse.append(pt)
            _diverse_id_set.add(pt.id)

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
                _pairs = [
                    (query, _build_ce_input(pt.payload or {}, pt.payload.get('text', '') or '', RERANKER_TEXT_CHARS))
                    for pt in _all_to_score
                ]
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
            # frames the answer before regular search results. The `source` key is
            # tertiary to keep chunks from the same PDF page adjacent so
            # `format_context` (rag_chatbot.py) can group consecutive same-source
            # `pdf_table_row` chunks into one semester-grouped block.
            diverse.sort(key=lambda pt: (
                0 if pt.id in _authority_ids else 1,            # authority first
                round(-ce_scores.get(pt.id, -999) * 10),   # primárně: CE pás 0.1 (nižší = lepší)
                pt.payload.get('source', ''),                # tercierně: stejný source těsně za sebou
                -_payload_year_start(pt.payload or {}),      # quartérně: novější rok napřed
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
    # One-line JSON log of the retrieval outcome — captured by journalctl so that
    # if retrieval regresses in a long-running API process, we have the exact
    # top-N URLs + CE scores to diff against a healthy run. See EVAL_RESULTS.md
    # entry "2026-04-22 retrieval drift" for context.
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
    sparse_weighted_vec = list(sparse_model.embed([query]))[0]
    if VERBOSE: print(f"   [BASELINE] BM25 embed: {time.perf_counter()-_t:.2f}s")

    # Diacritic-invariant streams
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

    # Shared retrieval core: RRF + CE rerank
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

    # Sort by CE score descending, fall back to RRF rank order, then take top-N.
    # MAX_PER_SOURCE removed 2026-04-23 — eval-confirmed dead code.
    if ce_scores:
        ranked = sorted(candidates, key=lambda pt: -ce_scores.get(pt.id, -999))
    else:
        ranked = list(candidates)
    diverse = list(ranked[:n_results])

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
    sparse_weighted_vec = list(sparse_model.embed([query]))[0]
    if VERBOSE: print(f"   [REWRITE] BM25 embed: {time.perf_counter()-_t:.2f}s")

    # Diacritic-invariant streams (strip the rewritten dense query too)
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

    # Shared retrieval core: RRF + CE rerank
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

    # Sort by CE score descending, take top-N. MAX_PER_SOURCE removed 2026-04-23.
    if ce_scores:
        ranked = sorted(candidates, key=lambda pt: -ce_scores.get(pt.id, -999))
    else:
        ranked = list(candidates)
    diverse = list(ranked[:n_results])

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


