#!/usr/bin/env python3
"""Query-independent authority + recency prior folded into RRF before CE rerank."""

from __future__ import annotations

import datetime
import math
from urllib.parse import urlparse

from backend.constants import (
    PRIOR_WEIGHT_POST_TYPE,
    PRIOR_WEIGHT_CONTENT_KIND,
    PRIOR_WEIGHT_URL_DEPTH,
    PRIOR_WEIGHT_RECENCY,
    PRIOR_WEIGHT_CATEGORY,
    RECENCY_HALF_LIFE_DAYS,
    RECENCY_HALF_LIFE_DAYS_CALENDAR,
)


_POST_TYPE_FACTOR = {
    'page':         1.0,
    'contacts':     1.0,
    'mdocs-posts':  0.7,
    'post':         0.4,
}

_CONTENT_KIND_FACTOR = {
    'contact_page':     1.0,
    'contact_card':     1.0,
    'contact_group':    1.0,
    'html_table_group': 0.9,
    'calendar_event':   0.9,
    'pdf_page':         0.7,
    'pdf_table_row':    0.7,
    'web_page':         0.6,
}

# Categories from `_URL_CATEGORY_PATTERNS` in `backend/ingest/text_utils.py`.
_HIGH_AUTHORITY_CATEGORIES = frozenset({
    'study_office',
    'admissions',
    'faculty_organs',
    'scholarship',
    'study_program',
})

# 1.0 is the multiplicative identity in the log-sum, so an unknown signal
# contributes zero to the geometric mean.
_DEFAULT_FACTOR = 1.0

_URL_DEPTH_SLOPE = 0.15

# Only fires for explicit "archiv X" / "seznam X" queries; the retrieval
# core filters archive chunks out for every other query.
_ARCHIVE_PENALTY = 0.5

_TODAY = datetime.date.today()

# Non-post chunks for which academic_year_start serves as a pseudo published_at.
_RECENCY_PSEUDO_DATE_KINDS = frozenset({'calendar_event', 'pdf_table_row'})


def _is_en_content(payload: dict) -> bool:
    # `language` field is unreliable on the EN mirror — some chunks under
    # /en/ still carry language='cs' (shared contact cards re-embedded).
    url = payload.get('url') or payload.get('source') or ''
    if '/en/' in url:
        return True
    return payload.get('language') == 'en'


def _safe_factor(table: dict, key: str) -> float:
    if not key:
        return _DEFAULT_FACTOR
    val = table.get(key, _DEFAULT_FACTOR)
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return float(val)


def _url_depth_factor(url: str) -> float:
    if not url:
        return 1.0
    try:
        path = urlparse(url).path
    except Exception:
        return 1.0
    parts = [p for p in path.strip('/').split('/') if p and not p.isdigit()]
    depth = len(parts)
    return 1.0 / (1.0 + _URL_DEPTH_SLOPE * depth)


def _recency_factor(payload: dict, today: datetime.date) -> float:
    if payload.get('post_type') == 'post':
        raw = (payload.get('published_at') or '')[:10]
        if not raw:
            return _DEFAULT_FACTOR
        try:
            pub_date = datetime.date.fromisoformat(raw)
        except ValueError:
            return _DEFAULT_FACTOR
        age_days = max(0, (today - pub_date).days)
        return math.exp(-age_days / RECENCY_HALF_LIFE_DAYS)
    # Pseudo-date for whitelisted kinds: academic_year_start=YYYY as 1-Sep-YYYY
    # with a shorter half-life so historic calendars decay faster than aktuality.
    if payload.get('content_kind') not in _RECENCY_PSEUDO_DATE_KINDS:
        return _DEFAULT_FACTOR
    year = payload.get('academic_year_start')
    if not year:
        return _DEFAULT_FACTOR
    try:
        pub_date = datetime.date(int(year), 9, 1)
    except (ValueError, TypeError):
        return _DEFAULT_FACTOR
    age_days = max(0, (today - pub_date).days)
    return math.exp(-age_days / RECENCY_HALF_LIFE_DAYS_CALENDAR)


def _category_factor(payload: dict) -> float:
    _ = _HIGH_AUTHORITY_CATEGORIES
    return 1.0


def _compute_authority_prior(payload: dict, today: datetime.date | None = None) -> float:
    """Weighted geometric mean of payload-derived factors, clipped to [0.1, 1.0]."""
    if today is None:
        today = _TODAY

    # The prior was tuned on CS metadata distributions; returning 0.5 makes
    # the RRF multiplier collapse to 1.0 so EN keeps pure-RRF semantics.
    if _is_en_content(payload):
        return 0.5

    pt_factor   = _safe_factor(_POST_TYPE_FACTOR,    payload.get('post_type', ''))
    ck_factor   = _safe_factor(_CONTENT_KIND_FACTOR, payload.get('content_kind', ''))
    url_factor  = _url_depth_factor(payload.get('url') or payload.get('source') or '')
    rec_factor  = _recency_factor(payload, today)
    cat_factor  = _category_factor(payload)

    eps = 1e-6
    log_sum = (
        PRIOR_WEIGHT_POST_TYPE    * math.log(max(pt_factor,  eps))
        + PRIOR_WEIGHT_CONTENT_KIND * math.log(max(ck_factor,  eps))
        + PRIOR_WEIGHT_URL_DEPTH    * math.log(max(url_factor, eps))
        + PRIOR_WEIGHT_RECENCY      * math.log(max(rec_factor, eps))
        + PRIOR_WEIGHT_CATEGORY     * math.log(max(cat_factor, eps))
    )
    geom = math.exp(log_sum)

    if payload.get('is_archive'):
        geom *= _ARCHIVE_PENALTY
    # Canonical pages in study-office/admissions/scholarship/etc. categories
    # are the architectural answer to "where does this question belong"; the
    # geometric-mean factors don't reach 1.0 for them on their own (depth
    # alone caps url_factor below 1.0). The 1.20 bump gets clipped at the
    # 1.0 ceiling — the point is to push them up to it, not past it.
    if (payload.get('page_category') in _HIGH_AUTHORITY_CATEGORIES
            and payload.get('post_type') == 'page'):
        geom *= 1.20

    return max(0.1, min(1.0, geom))
