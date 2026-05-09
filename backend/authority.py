#!/usr/bin/env python3
"""Payload helpers for retrieval scoring + study-programme name loader."""

import re

from backend.config import (
    client, COLLECTION_NAME,
    _normalize_match_text, _payload_locator,
    _FAI_PROGRAMS,
)

from backend.intent import (
    _query_program, _query_study_year, _query_asks_subject_list,
    _query_degree_level, _query_study_form,
    _extract_program, _is_noisy_program_name,
)

from qdrant_client import models as qdrant_models


def _payload_program(payload: dict) -> str:
    return payload.get('program') or _extract_program(payload.get('title', ''))


def _payload_matches_program(payload: dict, q_program: str) -> bool:
    return (
        bool(q_program) and
        _normalize_match_text(q_program) in _normalize_match_text(_payload_program(payload))
    )


_ORG_PAGE_CATEGORIES = frozenset({'faculty_organs', 'staff'})


def _payload_year_start(payload: dict) -> int:
    chunk_year = payload.get('chunk_year_start')
    if chunk_year:
        try:
            cy = int(chunk_year)
            if cy > 0:
                return cy
        except (TypeError, ValueError):
            pass
    year = payload.get('academic_year_start')
    try:
        y = int(year)
        if y > 0:
            return y
    except (TypeError, ValueError):
        pass
    if (payload.get('source_type') == 'web' and
            payload.get('page_category') in _ORG_PAGE_CATEGORIES):
        return 9999
    for key in ('modified_at', 'published_at'):
        value = str(payload.get(key) or '')
        if value:
            try:
                return int(value[:4])
            except (ValueError, TypeError):
                pass
    match = re.search(r'(20\d{2})/\d{4}', payload.get('title', ''))
    return int(match.group(1)) if match else 0


def _payload_matches_degree_level(payload: dict, degree_level: str) -> bool:
    if not degree_level:
        return True
    haystack = ' '.join((
        _payload_locator(payload),
        _normalize_match_text(payload.get('title', '')),
        _normalize_match_text(payload.get('text', ''))[:600],
    ))
    markers = {
        'bachelors': (
            'bakalarsk',
            'bakalarske-studium',
            'bakalarske studium',
            ' bc ',
            ' bc.',
            ' bachelor',
        ),
        'masters': (
            'magistersk',
            'magisterske-studium',
            'magisterske studium',
            'navazujic',
            'navazujici magisterske',
            ' ing ',
            ' ing.',
            ' master',
        ),
        'doctoral': (
            'doktors',
            'doktorske-studium',
            'doktorske studium',
            'ph.d',
            'phd',
            ' doctor',
        ),
    }
    return any(marker in haystack for marker in markers.get(degree_level, ()))


def _payload_matches_study_year(payload: dict, study_year: int) -> bool:
    if not study_year:
        return True
    haystack = ' '.join((
        _normalize_match_text(payload.get('title', '')),
        _normalize_match_text(payload.get('text', ''))[:250],
    ))
    return bool(
        re.search(rf'\b{study_year}\.?\s*rocnik\b', haystack) or
        re.search(rf'\b{study_year}(?:st|nd|rd|th)?\s*year\b', haystack)
    )


def _load_program_names() -> list[str]:
    """Scroll study_program chunks once at startup and return canonical programme names."""
    canonical: set[str] = set()
    program_filter = qdrant_models.Filter(must=[
        qdrant_models.FieldCondition(
            key="document_kind",
            match=qdrant_models.MatchValue(value="study_program"),
        ),
    ])
    offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=program_filter,
            with_payload=True,
            with_vectors=False,
            limit=1000,
            offset=offset,
        )
        for pt in points:
            raw = (pt.payload or {}).get("program", "")
            if not raw or _is_noisy_program_name(raw):
                continue
            base = re.sub(r'\s+\d+\.ro\w*.*', '', raw).strip().replace('\xa0', ' ')
            if len(base) > 4:
                canonical.add(base)
        if next_offset is None:
            break
        offset = next_offset
    return sorted(canonical, key=len, reverse=True)
