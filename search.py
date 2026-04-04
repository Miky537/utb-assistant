#!/usr/bin/env python3
"""
Hybrid search (dense + BM25 with RRF fusion) and cross-encoder reranking for the RAG chatbot.
"""

import re
import time

# Set to False to suppress timing/debug output (e.g. during tests)
VERBOSE = True

from config import (
    embedding_model, sparse_model, reranker, _RERANKER_AVAILABLE,
    client, COLLECTION_NAME, qdrant_models,
    FusionQuery, Fusion, Prefetch, SparseVector,
    TOP_K_RESULTS, RERANK_TOP_N, MAX_PER_SOURCE, MAX_PER_PROGRAM,
    DENSE_PREFETCH_LIMIT, SPARSE_PREFETCH_LIMIT,
    ADMIN_WEB_PREFETCH_LIMIT, ADMIN_SPARSE_PREFETCH_LIMIT,
    RRF_LIMIT_MULTIPLIER,
    CONTACT_PREFETCH_LIMIT, CONTACT_RESULT_LIMIT, CALENDAR_SOURCE_CAP,
    CE_CONTEXT_MARGIN, CE_EXTRA_MARGIN, CE_ABS_FLOOR,
    _SearchResults, _normalize_match_text, _payload_locator, _merge_unique_points,
)
from intent import (
    expand_query, _prepare_bm25_query,
    _query_targets_study_office, _query_has_specific_topic,
    _query_program, _query_degree_level, _query_study_year,
    _query_asks_subject_list, _query_asks_semester_dates,
    _query_asks_office_hours, _query_asks_program_list,
    _query_is_administrative_howto,
    _study_office_target_path, _admissions_target_path,
    _query_mentions_temporary_period,
    _query_asks_news, _query_academic_year,
)
from text_utils import lemmatize_text
from authority import (
    _candidate_sort_key,
    _query_overlap_score,
    _payload_program, _payload_matches_program,
    _payload_year_start, _payload_matches_degree_level,
    _payload_matches_study_year, _payload_study_form_penalty,
    _payload_page_distance_penalty,
    _payload_is_quality_web_page,
    _ORG_PAGE_CATEGORIES,
    _load_study_office_authority_points,
    _load_stipendia_authority_points,
    _load_admissions_authority_points,
    _load_program_authority_points,
    _load_program_list_authority_points,
    _load_study_rules_authority_points,
    _load_academic_calendar_authority_points,
    _focus_study_office_candidates,
    _focus_program_candidates,
)


# Run hybrid search (dense + BM25 + RRF fusion), rerank, apply authority injection, return top docs
def search_documents(query: str, n_results: int = TOP_K_RESULTS) -> list[dict]:
    if _query_targets_study_office(query) and not _query_has_specific_topic(query):
        n_results = min(n_results, 8)
    admin_query = _query_is_administrative_howto(query)

    _t_search = time.perf_counter()

    # Expand short queries
    _t = time.perf_counter()
    if len(query.split()) <= 7:
        expansion = expand_query(query)
        dense_query = query + "\n" + expansion if expansion != query else query
    else:
        dense_query = query
    dense_vec = embedding_model.encode([dense_query]).tolist()[0]
    if VERBOSE: print(f"   ⏱ query expand + dense embed: {time.perf_counter()-_t:.2f}s")

    # BM25 with Czech normalization + lemmatized variant
    _t = time.perf_counter()
    bm25_query = _prepare_bm25_query(query)
    bm25_lemma_query = lemmatize_text(bm25_query)
    sparse_vec = list(sparse_model.embed([bm25_query]))[0]
    sparse_lemma_vec = list(sparse_model.embed([bm25_lemma_query]))[0]
    if VERBOSE: print(f"   ⏱ BM25 embed: {time.perf_counter()-_t:.2f}s")

    # Hybrid search (RRF fusion)
    # Exclude archive/listing pages unless the query explicitly asks for them
    _query_norm = _normalize_match_text(query)
    _wants_archive = 'archiv' in _query_norm or 'seznam' in _query_norm
    _archive_filter = None if _wants_archive else qdrant_models.Filter(
        must_not=[qdrant_models.FieldCondition(
            key="is_archive",
            match=qdrant_models.MatchValue(value=True),
        )]
    )
    web_page_filter = None
    _t = time.perf_counter()
    sparse_limit = ADMIN_SPARSE_PREFETCH_LIMIT if admin_query else SPARSE_PREFETCH_LIMIT
    prefetches = [
        Prefetch(query=dense_vec, using="dense", limit=DENSE_PREFETCH_LIMIT,
                 filter=_archive_filter),
        Prefetch(
            query=SparseVector(
                indices=sparse_vec.indices.tolist(),
                values=sparse_vec.values.tolist()
            ),
            using="sparse",
            limit=sparse_limit,
            filter=_archive_filter,
        ),
        Prefetch(
            query=SparseVector(
                indices=sparse_lemma_vec.indices.tolist(),
                values=sparse_lemma_vec.values.tolist()
            ),
            using="sparse_lemma",
            limit=sparse_limit,
            filter=_archive_filter,
        ),
    ]
    if admin_query:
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
        prefetches.append(
            Prefetch(query=dense_vec, using="dense", limit=ADMIN_WEB_PREFETCH_LIMIT,
                     filter=web_page_filter)
        )
    rrf_limit = n_results * RRF_LIMIT_MULTIPLIER
    if admin_query:
        rrf_limit = max(rrf_limit, ADMIN_WEB_PREFETCH_LIMIT)
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=prefetches,
        query=FusionQuery(fusion=Fusion.RRF),
        limit=rrf_limit,
        with_payload=True
    )
    if VERBOSE: print(f"   ⏱ RRF hybrid search ({len(results.points)} candidates): {time.perf_counter()-_t:.2f}s")

    # Secondary contact search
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
    )
    contact_points = contact_results.points
    if VERBOSE: print(f"   ⏱ contact search: {time.perf_counter()-_t:.2f}s")

    admin_web_points = []
    if admin_query and web_page_filter is not None:
        _t = time.perf_counter()
        admin_web_results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=dense_vec,
            using="dense",
            query_filter=web_page_filter,
            limit=ADMIN_WEB_PREFETCH_LIMIT,
            with_payload=True,
        )
        admin_web_points = admin_web_results.points
        if VERBOSE: print(f"   ⏱ admin web search: {time.perf_counter()-_t:.2f}s")

    if admin_web_points:
        all_candidates = _merge_unique_points(admin_web_points, results.points, contact_points)
    else:
        all_candidates = _merge_unique_points(results.points, contact_points)

    # Cross-encoder reranking
    # Admin queries previously scored up to ADMIN_WEB_PREFETCH_LIMIT (200) candidates,
    # which took 8-10s.  Capping at 50 is enough to find quality web pages while
    # keeping latency under ~2s on GPU.
    _ADMIN_RERANK_CAP = 50
    ce_scores: dict | None = None
    _t = time.perf_counter()
    if _RERANKER_AVAILABLE and all_candidates:
        rerank_limit = RERANK_TOP_N
        if admin_query:
            rerank_limit = max(rerank_limit, _ADMIN_RERANK_CAP)
        pool = all_candidates[:rerank_limit]
        pairs = [(query, (pt.payload.get('text', '') or '')[:512]) for pt in pool]
        raw_scores = reranker.predict(pairs, show_progress_bar=False)
        ce_scores = {pt.id: float(s) for pt, s in zip(pool, raw_scores)}
    if VERBOSE:
        scored_n = min(len(all_candidates), rerank_limit) if all_candidates else 0
        print(f"   ⏱ CE reranking ({len(all_candidates)} candidates, top {scored_n} scored): {time.perf_counter()-_t:.2f}s")

    # Sort + authority injection
    _t = time.perf_counter()
    ranked_points = sorted(all_candidates, key=lambda point: _candidate_sort_key(query, point, ce_scores))
    _authority_lists = [
        _load_study_office_authority_points(query),
        _load_stipendia_authority_points(query),
        _load_admissions_authority_points(query),
        _load_program_authority_points(query),
        _load_program_list_authority_points(query),
        _load_study_rules_authority_points(query),
    ]
    _authority_ids = {pt.id for lst in _authority_lists for pt in lst}
    ranked_points = _merge_unique_points(
        *_authority_lists,
        ranked_points,
    )
    if _query_asks_semester_dates(query):
        ranked_points = _merge_unique_points(
            _load_academic_calendar_authority_points(query),
            ranked_points,
        )
    if VERBOSE: print(f"   ⏱ sort + authority inject: {time.perf_counter()-_t:.2f}s")
    ranked_points = _focus_study_office_candidates(query, ranked_points)
    ranked_points = _focus_program_candidates(query, ranked_points)

    # Diversity cap
    q_program = _query_program(query)

    def _prog_key(prog: str) -> str:
        if not prog:
            return ''
        base = re.sub(r'\s+\d+\.?\s*\w*\s*$', '', prog.strip())
        return _normalize_match_text(base)

    q_prog_key = _prog_key(q_program)

    _is_cal_query = _query_asks_semester_dates(query)
    _is_program_list_query = _query_asks_program_list(query) and not q_program
    if _is_program_list_query:
        n_results = max(n_results, 20)
    seen_sources:  dict[str, int] = {}
    seen_programs: dict[str, int] = {}
    diverse = []
    for point in ranked_points:
        source   = point.payload.get('source', '')
        prog_key = _prog_key(_payload_program(point.payload))
        is_authority = hasattr(point, 'id') and point.id in _authority_ids

        source_cap = MAX_PER_SOURCE
        if _is_cal_query and point.payload.get('content_kind') == 'calendar_event':
            source_cap = CALENDAR_SOURCE_CAP
        if seen_sources.get(source, 0) >= source_cap and not is_authority:
            continue
        cap = n_results if (q_prog_key and prog_key == q_prog_key) else MAX_PER_PROGRAM
        is_overview = _is_program_list_query and (point.payload or {}).get('document_kind') == 'study_program'
        if prog_key and not is_overview and not is_authority and seen_programs.get(prog_key, 0) >= cap:
            continue

        seen_sources[source]   = seen_sources.get(source, 0) + 1
        if prog_key:
            seen_programs[prog_key] = seen_programs.get(prog_key, 0) + 1
        diverse.append(point)
        if len(diverse) >= n_results:
            break

    # Programme pinning
    if q_program:
        already = sum(
            1 for pt in diverse
            if _payload_matches_program(pt.payload, q_program)
        )
        needed = max(0, MAX_PER_PROGRAM - already)
        diverse_sources = {pt.payload.get('source', '') for pt in diverse}
        candidates = [
            point for point in ranked_points
            if q_program in _payload_program(point.payload).lower()
            and point.payload.get('source', '') not in diverse_sources
        ]
        degree_level = _query_degree_level(query)
        study_year = _query_study_year(query)
        subject_list_query = _query_asks_subject_list(query)

        def _pin_sort_key(point) -> tuple[int, int, int, int, int, int, int]:
            payload = point.payload or {}
            degree_penalty = 0 if _payload_matches_degree_level(payload, degree_level) else 1
            year_penalty = 0 if _payload_matches_study_year(payload, study_year) else 1
            form_penalty = _payload_study_form_penalty(payload, query)
            page_penalty = _payload_page_distance_penalty(payload, study_year)
            list_penalty = 0
            if subject_list_query:
                list_penalty = 0 if payload.get('content_kind') not in ('pdf_table_row', 'html_table_row') else 1
            return (
                degree_penalty,
                year_penalty,
                form_penalty,
                page_penalty,
                list_penalty,
                -_payload_year_start(payload),
                int(payload.get('chunk_index', 0) or 0),
            )

        candidates.sort(key=_pin_sort_key)
        to_pin = candidates[:needed]
        while to_pin and len(diverse) + len(to_pin) > n_results:
            diverse.pop()
        diverse.extend(to_pin)

    # Study-office page pinning
    if _query_asks_office_hours(query):
        target_path = _study_office_target_path(query)
    elif _query_has_specific_topic(query):
        target_path = ''
    else:
        target_path = _study_office_target_path(query)
    if target_path and not any(target_path in _payload_locator(pt.payload) for pt in diverse):
        preferred = next(
            (point for point in ranked_points if target_path in _payload_locator(point.payload)),
            None,
        )
        if preferred is not None:
            if len(diverse) >= n_results:
                diverse.pop()
            diverse.insert(0, preferred)

    admissions_target = _admissions_target_path(query)
    if admissions_target and not any(admissions_target in _payload_locator(pt.payload) for pt in diverse):
        preferred = next(
            (point for point in ranked_points if admissions_target in _payload_locator(point.payload)),
            None,
        )
        if preferred is not None:
            if len(diverse) >= n_results:
                diverse.pop()
            diverse.insert(0, preferred)

    # Subject-list expansion
    if _query_asks_subject_list(query):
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

    # Office-hours expansion
    if _query_asks_office_hours(query):
        office_source = next(
            (
                pt.payload.get('source', '')
                for pt in ranked_points
                if '/uredni-hodiny/' in (pt.payload.get('url', '') + pt.payload.get('source', ''))
            ),
            None,
        )
        if office_source:
            office_chunks = [pt for pt in ranked_points if pt.payload.get('source', '') == office_source]
            office_chunks.sort(key=lambda pt: int(pt.payload.get('table_index', 0) or 0))
            non_office = [pt for pt in diverse if pt.payload.get('source', '') != office_source]
            diverse = office_chunks + non_office[:2]

    if admin_query:
        strong_admin_pages = [
            pt for pt in ranked_points
            if _payload_is_quality_web_page(pt.payload or {})
            and (
                _query_overlap_score(query, (pt.payload or {}).get('title', '')) > 0
                or _query_overlap_score(query, (pt.payload or {}).get('url', '') + ' ' + (pt.payload or {}).get('source', '')) > 0
            )
        ]
        if strong_admin_pages:
            filtered = [
                pt for pt in diverse
                if pt.payload.get('post_type') != 'post'
                and pt.payload.get('document_kind') != 'study_program'
            ]
            if filtered:
                diverse = filtered

    # News-post filter
    org_page_point = next(
        (pt for pt in ranked_points
         if pt.payload.get('page_category') in _ORG_PAGE_CATEGORIES),
        None,
    )
    if org_page_point is not None:
        diverse = [pt for pt in diverse if pt.payload.get('post_type') != 'post']
        if org_page_point.id not in {pt.id for pt in diverse}:
            if len(diverse) >= n_results:
                diverse.pop()
            diverse.insert(0, org_page_point)

    # Calendar semester filter
    _q = query.lower()
    _wants_zs = any(w in _q for w in ["zimní", "zimni", "winter", "zimního", "zimniho"])
    _wants_ls = any(w in _q for w in ["letní", "letni", "summer", "letního", "letniho"])
    if _wants_zs or _wants_ls:
        _wanted_sem = 'winter' if _wants_zs else 'summer'
        _wrong_sem  = 'summer' if _wants_zs else 'winter'
        _wrong_kw  = ["letní semestr", "letni semestr"] if _wants_zs else ["zimní semestr", "zimni semestr"]
        _right_kw  = ["zimní semestr", "zimni semestr"] if _wants_zs else ["letní semestr", "letni semestr"]
        _filtered = []
        for _pt in diverse:
            if _pt.payload.get('content_kind') == 'calendar_event':
                _sem = _pt.payload.get('semester', '')
                if _sem == _wrong_sem:
                    continue
                _filtered.append(_pt)
                continue
            _txt = _pt.payload.get('text', '').lower()
            _src = _pt.payload.get('source', '')
            if 'mdocs_' in _src and any(kw in _txt for kw in _wrong_kw) and not any(kw in _txt for kw in _right_kw):
                continue
            _filtered.append(_pt)
        diverse = _filtered

    # Academic year scoping: drop chunks from wrong year when query specifies one explicitly
    _q_year = _query_academic_year(query)
    if _q_year:
        _year_filtered = [
            pt for pt in diverse
            if (pt.payload.get('academic_year_start') or 0) == 0  # no year info → keep
            or pt.payload.get('academic_year_start') == _q_year   # matches → keep
            or pt.id in _authority_ids                             # authority → always keep
        ]
        if _year_filtered:  # only apply if it doesn't wipe everything
            diverse = _year_filtered

    # Study-office overview-chunk deduplication
    _so_sources_with_sections: set = set()
    for _pt in diverse:
        if _pt.payload.get('page_category') == 'study_office' \
                and 'Sekce:' in _pt.payload.get('text', ''):
            _so_sources_with_sections.add(_pt.payload.get('source', ''))
    if _so_sources_with_sections:
        diverse = [
            _pt for _pt in diverse
            if not (
                _pt.payload.get('source', '') in _so_sources_with_sections
                and _pt.payload.get('page_category') == 'study_office'
                and 'Sekce:' not in _pt.payload.get('text', '')
            )
        ]

    def _point_to_doc(point) -> dict:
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

    # CE-based context pruning
    _pre_ce_diverse = list(diverse)
    _extra_scored_ids: set = set()
    if ce_scores and _RERANKER_AVAILABLE:
        _unscored = [pt for pt in diverse if pt.id not in ce_scores]
        if _unscored:
            _pairs = [(query, (pt.payload.get('text', '') or '')[:512]) for pt in _unscored]
            _extra_scores = reranker.predict(_pairs, show_progress_bar=False)
            for pt, s in zip(_unscored, _extra_scores):
                ce_scores[pt.id] = float(s)
                _extra_scored_ids.add(pt.id)
    if ce_scores:
        _best_ce = max(ce_scores.values())
        _ce_floor = _best_ce - CE_CONTEXT_MARGIN
        _ce_floor_extra = _best_ce - CE_EXTRA_MARGIN
        # _ce_floor_authority removed — authority chunks are now always kept (line 539)
        diverse = [
            pt for pt in diverse
            if pt.id in _authority_ids  # always keep — authority chunks are pre-curated for relevance
            or (pt.id in _extra_scored_ids and pt.id not in _authority_ids
                and ce_scores.get(pt.id, -999) >= _ce_floor_extra)
            or (pt.id not in _extra_scored_ids and ce_scores.get(pt.id, -999) >= _ce_floor)
            or (_query_asks_semester_dates(query)
                and pt.payload.get('content_kind') == 'calendar_event')
        ]

    if ce_scores:
        diverse = [pt for pt in diverse
                   if pt.id in _authority_ids
                   or ce_scores.get(pt.id, -999) >= CE_ABS_FLOOR
                   or (_query_asks_semester_dates(query)
                       and pt.payload.get('content_kind') == 'calendar_event')]

    if not diverse and _pre_ce_diverse:
        _best_survivor = max(_pre_ce_diverse, key=lambda pt: ce_scores.get(pt.id, -999))
        diverse = [_best_survivor]

    # ── CE-aware source expansion ──────────────────────────────────────────
    # The initial diversity cap (MAX_PER_SOURCE) was designed before CE
    # pruning existed.  It ensures broad source coverage but can starve
    # comprehensive sources (e.g. a full admissions page) of context.
    #
    # After CE pruning has removed low-quality chunks, we check if any
    # source already represented in the results has additional chunks in
    # ranked_points that also score above the CE floor.  If so, we re-admit
    # them — the CE score acts as a dynamic, quality-based cap instead of
    # the hard number.
    #
    # This is safe because:
    #   • Only sources already in results are expanded (proven relevant).
    #   • Each extra chunk must pass the CE floor (proven quality).
    #   • Truly irrelevant sources stay at MAX_PER_SOURCE or less.
    # ───────────────────────────────────────────────────────────────────────
    if ce_scores and _RERANKER_AVAILABLE:
        _surviving_sources: set[str] = set()
        for pt in diverse:
            _surviving_sources.add(pt.payload.get('source', ''))

        _diverse_ids = {pt.id for pt in diverse}
        _expansion: list = []
        _ce_expand_floor = max(_best_ce - CE_CONTEXT_MARGIN, CE_ABS_FLOOR)
        _expand_budget = max(0, n_results - len(diverse))  # don't exceed n_results total

        # Collect candidates from existing sources, split into already-scored and needs-scoring
        _already_scored: list = []
        _to_score_pts: list = []
        _to_score_pairs: list = []
        for pt in ranked_points:
            if pt.id in _diverse_ids:
                continue
            src = pt.payload.get('source', '')
            if src not in _surviving_sources:
                continue
            if pt.id in ce_scores:
                if ce_scores[pt.id] >= _ce_expand_floor:
                    _already_scored.append(pt)
            else:
                _to_score_pts.append(pt)
                _to_score_pairs.append((query, (pt.payload.get('text', '') or '')[:512]))

        # Batch-score unscored candidates (one inference call instead of N serial calls)
        if _to_score_pairs:
            _scores = reranker.predict(_to_score_pairs, show_progress_bar=False)
            for pt, s in zip(_to_score_pts, _scores):
                ce_scores[pt.id] = float(s)

        # Merge: already-scored first (preserve ranked_points order), then newly scored
        for pt in _already_scored:
            if len(_expansion) >= _expand_budget:
                break
            _expansion.append(pt)
            _diverse_ids.add(pt.id)
        for pt in _to_score_pts:
            if len(_expansion) >= _expand_budget:
                break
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

    if len(diverse) == 1 and ce_scores:
        sole_score = ce_scores.get(diverse[0].id, -999)
        if sole_score < CE_ABS_FLOOR:
            diverse = []

    docs = [_point_to_doc(pt) for pt in diverse]
    surviving_ids = {pt.id for pt in diverse}
    surviving_scores = [v for k, v in ce_scores.items() if k in surviving_ids]
    max_ce = max(surviving_scores) if surviving_scores else None
    docs = _SearchResults(docs)
    docs.max_ce_score = max_ce
    if VERBOSE: print(f"   ⏱ SEARCH TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, max_ce={max_ce:.2f})" if max_ce is not None else f"   ⏱ SEARCH TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, no CE)")
    return docs
