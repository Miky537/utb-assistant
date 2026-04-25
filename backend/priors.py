#!/usr/bin/env python3
"""
Query-independent authority + recency prior for fused RRF scoring.

Combines payload metadata signals (post_type, content_kind, URL depth,
recency, page_category, is_archive) into a single scalar in [0.1, 1.0]
that is multiplicatively folded into the RRF score before CE rerank.

Replaces the earlier additive PAGE_TYPE_BOOST / STALE_POST_PENALTY pair:
those were two narrow tie-break nudges that did not generalise past their
two source motivations (org pages vs. aktuality, stale posts). The prior
collapses both into one structural payload signal that fires for every
candidate, with weights expressed once in `backend/constants.py`.

Design constraints (CLAUDE.md core rule):
- No per-URL boosts, no per-query branches, no specific-keyword logic.
- Every signal keys on payload metadata or structural URL depth.
- All weights and thresholds are tunable constants, not magic literals.
"""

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
)


# Per-value factors. Factors >= 1.0 are interpreted as max-authority; <0.5
# downweights. The geometric mean below is dimensionless, so factors are
# unit-free relative authorities — only ratios matter, not absolute scale.

_POST_TYPE_FACTOR = {
    'page':         1.0,   # evergreen static page (canonical)
    'contacts':     1.0,   # contact card pages
    'mdocs-posts':  0.7,   # PDF-backed CMS posts (regulations, plans)
    'post':         0.4,   # news / aktualita — recency factor handles freshness
}

_CONTENT_KIND_FACTOR = {
    'contact_page':     1.0,
    'contact_card':     1.0,
    'contact_group':    1.0,
    'html_table_group': 0.9,
    'calendar_event':   0.9,
    'pdf_page':         0.7,   # mirror pdf_table_row — most PDFs are pages, not rows
    'pdf_table_row':    0.7,
    'web_page':         0.6,
}

# page_category values that indicate the chunk is an authoritative landing
# page for student-facing administrative content. Categories listed here
# come from `_URL_CATEGORY_PATTERNS` in `backend/ingest/text_utils.py` —
# do not invent new names here. `study_rules` is intentionally absent: it
# is not a page_category in the URL pattern table; if those documents need
# a similar authority lift, add the URL pattern there first.
_HIGH_AUTHORITY_CATEGORIES = frozenset({
    'study_office',
    'admissions',
    'faculty_organs',
    'scholarship',
    'study_program',
})

# Default per-factor value when the underlying payload field is missing
# or unknown to the factor table. 1.0 is the multiplicative identity in
# the log-sum (ln 1.0 = 0), so an unknown signal contributes zero to the
# geometric mean. The earlier 0.5 default systematically penalised any
# chunk with sparse metadata (e.g. PDFs without a curated content_kind),
# which interacted with h1 query expansion to degrade Para retrieval —
# see the 2026-04-25 EN guard fix in `_compute_authority_prior`.
_DEFAULT_FACTOR = 1.0

# URL depth penalty slope. depth=0 → 1.0, depth=3 → ~0.69, depth=6 → ~0.53.
# Calibrated so canonical pages (`/studium/studijni-oddeleni/uredni-hodiny/`,
# depth=3) keep ~0.7 while deep ad-hoc subpages drop closer to 0.5.
_URL_DEPTH_SLOPE = 0.15

# Multiplicative penalty on the geometric mean for chunks marked
# is_archive=True. The retrieval core already filters them out for non-
# archive queries via `_archive_filter`; the penalty here only fires for
# explicit "archiv X" / "seznam X" queries where the filter is bypassed.
_ARCHIVE_PENALTY = 0.5

# Today anchored at module load. The recency factor changes by < 0.2 % per
# day at half-life 730 d, so a process restart cadence (~daily) is fine.
_TODAY = datetime.date.today()


def _is_en_content(payload: dict) -> bool:
    """True when the chunk is part of the English mirror at fai.utb.cz/en/.

    URL `/en/` substring is the primary signal — `language` is unreliable
    (the EN scrape contains chunks with `language='cs'` despite living under
    `/en/`, e.g. shared contact cards re-embedded into the EN structure).
    """
    url = payload.get('url') or payload.get('source') or ''
    if '/en/' in url:
        return True
    return payload.get('language') == 'en'


def _safe_factor(table: dict, key: str) -> float:
    """Look up `key` in `table`, fall back to `_DEFAULT_FACTOR`. Coerces to [0, 1]."""
    if not key:
        return _DEFAULT_FACTOR
    val = table.get(key, _DEFAULT_FACTOR)
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return float(val)


def _url_depth_factor(url: str) -> float:
    """Derive a [0, 1] factor from URL path depth.

    Returns 1.0 (neutral) when no parseable URL is present (PDF chunks
    typically only have an opaque `mdocs_NNNNN.pdf#pN` source).
    """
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
    """Exponential decay on `published_at` for `post_type='post'` chunks only.

    Non-post chunks (PDFs, static pages, contact cards) are evergreen by
    nature → factor 1.0 (neutral). Posts with a missing/unparseable date
    fall back to 0.5 so they neither dominate nor disappear.
    """
    if payload.get('post_type') != 'post':
        return 1.0
    raw = (payload.get('published_at') or '')[:10]
    if not raw:
        return _DEFAULT_FACTOR
    try:
        pub_date = datetime.date.fromisoformat(raw)
    except ValueError:
        return _DEFAULT_FACTOR
    age_days = max(0, (today - pub_date).days)
    return math.exp(-age_days / RECENCY_HALF_LIFE_DAYS)


def _category_factor(payload: dict) -> float:
    """Always 1.0 — log-sum identity, no contribution to the geometric mean.
    The earlier 0.85 baseline silently penalised every chunk without a
    mapped category, including every EN page (`_page_category` only
    matches the CS URL pattern table). `_HIGH_AUTHORITY_CATEGORIES` is
    kept above so a future tuning pass can re-introduce a positive lift
    here without changing call sites."""
    _ = _HIGH_AUTHORITY_CATEGORIES  # documented intent; no current use
    return 1.0


def _compute_authority_prior(payload: dict, today: datetime.date | None = None) -> float:
    """Weighted geometric mean of payload-derived factors, scaled by archive penalty.

    Result is clipped to [0.1, 1.0]. Callers fold this into RRF scoring as
    `score * (1.0 + ALPHA_PRIOR * (prior - 0.5))`.

    English-mirror content (`/en/` URLs, `language='en'`) returns 0.5 so
    the multiplier collapses to 1.0 — the prior was tuned on CS metadata
    distributions (page_category populated, content_kind mapped, etc.) and
    silently penalised the EN side under those weights. EN retrieval keeps
    pure-RRF semantics until the prior is re-tuned for that distribution.
    """
    if today is None:
        today = _TODAY

    if _is_en_content(payload):
        return 0.5

    pt_factor   = _safe_factor(_POST_TYPE_FACTOR,    payload.get('post_type', ''))
    ck_factor   = _safe_factor(_CONTENT_KIND_FACTOR, payload.get('content_kind', ''))
    url_factor  = _url_depth_factor(payload.get('url') or payload.get('source') or '')
    rec_factor  = _recency_factor(payload, today)
    cat_factor  = _category_factor(payload)

    # Geometric mean with negative weights handled via log-linear sum.
    # Each base is in (0, 1]; clamp to a tiny epsilon to avoid log(0).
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

    return max(0.1, min(1.0, geom))
