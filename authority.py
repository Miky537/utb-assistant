#!/usr/bin/env python3
"""
Authority cache, payload helpers, ranking, and candidate loading for the RAG chatbot.
Handles detection of authoritative pages, cache building, and the main candidate sort key.
"""

import hashlib
import json
import re

from constants import AUTHORITY_CACHE_VERSION as _AUTHORITY_CACHE_VERSION
from config import (
    client, COLLECTION_NAME, _AuthorityPoint,
    _normalize_match_text, _payload_locator,
    _FAI_PROGRAMS,
    _AUTHORITY_CACHE_FILE,
    _CACHED_STUDY_OFFICE_POINTS, _CACHED_ADMISSIONS_POINTS,
    _CACHED_PROGRAM_POINTS, _CACHED_ACADEMIC_CALENDAR_POINTS,
    _CACHED_STUDY_RULES_POINTS,
)

from intent import (
    _query_program, _query_study_year, _query_asks_subject_list,
    _query_looks_tabular, _query_degree_level, _query_study_form,
    _query_targets_study_office, _query_mentions_temporary_period,
    _query_asks_office_hours, _query_asks_contact,
    _query_asks_semester_dates, _query_targets_admissions,
    _query_targets_stipendia, _query_targets_fees, _query_targets_study_rules,
    _query_asks_program_list, _query_is_administrative_howto,
    _admissions_target_path, _study_office_target_path,
    _query_has_specific_topic, _extract_program, _is_noisy_program_name,
    _prefix_match_fuzzy,
)


# =============================================================================
# PAYLOAD HELPER FUNCTIONS
# =============================================================================

# Get the programme name from payload (or extract it from the title)
def _payload_program(payload: dict) -> str:
    return payload.get('program') or _extract_program(payload.get('title', ''))


_ADMIN_QUERY_STOPWORDS = frozenset({
    'jak', 'co', 'kde', 'kam', 'na', 'do', 'o', 'v', 've', 'u', 'z', 'se',
    'a', 'i', 'fai', 'utb', 'studium', 'studia', 'student', 'studenti',
    'podat', 'ziskat', 'zmenit', 'vyridit', 'delat',
})


# Split normalized text into tokens longer than 2 chars
def _match_tokens(normalized_text: str) -> list[str]:
    return [t for t in re.split(r'\W+', normalized_text) if len(t) > 2]


# Count how many query tokens have a fuzzy prefix match in the text
def _query_overlap_score(query: str, text: str) -> int:
    q_norm = _normalize_match_text(query)
    t_norm = _normalize_match_text(text)
    if not q_norm or not t_norm:
        return 0
    q_tokens = [
        token for token in _match_tokens(q_norm)
        if token not in _ADMIN_QUERY_STOPWORDS
    ]
    if not q_tokens:
        return 0
    text_tokens = _match_tokens(t_norm)
    score = 0
    for q_token in q_tokens:
        if any(
            text_token.startswith(q_token[:6])
            or q_token.startswith(text_token[:6])
            or _prefix_match_fuzzy(q_token, text_token)
            for text_token in text_tokens
        ):
            score += 1
    return score


# True if the chunk comes from a proper web page (not a post or PDF)
def _payload_is_quality_web_page(payload: dict) -> bool:
    return (
        payload.get('source_type') == 'web'
        and payload.get('post_type') == 'page'
        and payload.get('document_kind') == 'web_page'
    )


# Check if the chunk belongs to the given study programme
def _payload_matches_program(payload: dict, q_program: str) -> bool:
    return (
        bool(q_program) and
        _normalize_match_text(q_program) in _normalize_match_text(_payload_program(payload))
    )


_ORG_PAGE_CATEGORIES = frozenset({'faculty_organs', 'staff'})


# Extract the academic year start from the chunk (for freshness sorting)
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


# Check if the chunk text mentions the requested degree level (Bc./Mgr./Ph.D.)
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


# Check if the chunk mentions the requested study year (e.g. "2. ročník")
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


# Detect study form from chunk text: 'combined', 'full_time', or ''
def _payload_study_form(payload: dict) -> str:
    haystack = ' '.join((
        _payload_locator(payload),
        _normalize_match_text(payload.get('title', '')),
        _normalize_match_text(payload.get('text', ''))[:300],
    ))
    if any(token in haystack for token in ('kombinovan', 'combined', 'part-time', 'part time')):
        return 'combined'
    if any(token in haystack for token in ('prezenc', 'full-time', 'full time')):
        return 'full_time'
    return ''


# Penalize chunks that don't match the requested study form
def _payload_study_form_penalty(payload: dict, query: str) -> int:
    requested_form = _query_study_form(query)
    payload_form = _payload_study_form(payload)
    if requested_form:
        return 0 if payload_form == requested_form else 1

    if _query_program(query) and _query_asks_subject_list(query):
        if payload_form == 'full_time':
            return 0
        if payload_form == 'combined':
            return 1
    return 0


# Penalize PDF pages far from the expected page for the study year
def _payload_page_distance_penalty(payload: dict, study_year: int) -> int:
    if not study_year or payload.get('source_type') != 'pdf':
        return 0
    try:
        page_number = int(payload.get('page_number') or 0)
    except (TypeError, ValueError):
        return 0
    if page_number <= 0:
        return 0
    return abs(page_number - study_year)


# =============================================================================
# AUTHORITATIVE PAGE PREDICATES
# =============================================================================

_STUDY_OFFICE_AUTHORITY_PATHS = (
    '/studium/studijni-oddeleni/uredni-hodiny/',
    '/studium/studijni-oddeleni/kontakty/',
    '/studium/studijni-oddeleni/',
    '/en/faculty/about-us/structure/faculty-workplaces/student-affairs-department/',
)


# True if this chunk is from a known study office page on the FAI website
def _is_authoritative_study_office_page(payload: dict) -> bool:
    if payload.get('source_type') != 'web':
        return False
    locator = _payload_locator(payload)
    return any(path in locator for path in _STUDY_OFFICE_AUTHORITY_PATHS)


# True if this chunk is from the admissions section of the website
def _is_authoritative_admissions_page(payload: dict) -> bool:
    if payload.get('source_type') != 'web':
        return False
    return '/studium/prijimaci-rizeni/' in _payload_locator(payload)


# True if this is a temporary notice about study office closures/changes
def _is_temporary_study_office_notice(payload: dict) -> bool:
    if payload.get('post_type') != 'post':
        return False
    haystack = ' '.join((
        _normalize_match_text(payload.get('title', '')),
        _normalize_match_text(payload.get('url', '')),
        _normalize_match_text(payload.get('text', '')),
    ))
    if 'studijni oddeleni' not in haystack:
        return False
    return any(token in haystack for token in (
        'zruseni',
        'omezeni',
        'upozorneni',
        'provoz',
        'uzavren',
        'zavreno',
        'do odvolani',
        'prazdnin',
        'vanoc',
    ))


# True if this chunk contains the main study office contact info (email, head)
def _is_primary_study_office_contact_chunk(payload: dict) -> bool:
    text = _normalize_match_text(payload.get('text', ''))
    return (
        'studium@fai.utb.cz' in text and
        ('vedouci studijniho oddeleni' in text or payload.get('content_kind') == 'contact_group')
    )


_STUDY_RULES_DOC_IDS = ('mdocs_28619', 'mdocs_24604', 'mdocs_24197', 'mdocs_34002', 'mdocs_28108')


# True if this chunk comes from a known study-rules document
def _is_study_rules_chunk(payload: dict) -> bool:
    if payload.get('source_type') != 'pdf':
        return False
    source = payload.get('source', '')
    return any(doc_id in source for doc_id in _STUDY_RULES_DOC_IDS)


# =============================================================================
# FOCUS FUNCTIONS
# =============================================================================

# Keep only study office pages when the query is about the study office
def _focus_study_office_candidates(query: str, points: list) -> list:
    if not _query_targets_study_office(query):
        return points

    if _query_mentions_temporary_period(query):
        focused = [
            point for point in points
            if _is_authoritative_study_office_page(point.payload or {})
            or _is_temporary_study_office_notice(point.payload or {})
        ]
    else:
        focused = [
            point for point in points
            if _is_authoritative_study_office_page(point.payload or {})
        ]

    return focused or points


# Prioritize chunks matching the requested programme, degree, and year
def _focus_program_candidates(query: str, points: list) -> list:
    q_program = _query_program(query)
    if not q_program:
        return points

    focused = [
        point for point in points
        if _payload_matches_program(point.payload or {}, q_program)
    ]
    if not focused:
        return points

    degree_level = _query_degree_level(query)
    study_year = _query_study_year(query)

    exact = [
        point for point in focused
        if _payload_matches_degree_level(point.payload or {}, degree_level)
        and _payload_matches_study_year(point.payload or {}, study_year)
    ]
    if exact:
        return exact + [point for point in focused if point not in exact] + [point for point in points if point not in focused]

    degree_focused = [
        point for point in focused
        if _payload_matches_degree_level(point.payload or {}, degree_level)
    ]
    if degree_focused:
        return degree_focused + [point for point in focused if point not in degree_focused] + [point for point in points if point not in focused]

    return focused + [point for point in points if point not in focused]


# =============================================================================
# AUTHORITY CACHE BUILDING
# =============================================================================

# Hash all point IDs in the collection to detect if the DB has changed
def _collection_fingerprint() -> str:
    all_ids: list[str] = []
    offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            with_payload=False,
            with_vectors=False,
            limit=1000,
            offset=offset,
        )
        all_ids.extend(str(pt.id) for pt in points)
        if next_offset is None:
            break
        offset = next_offset
    all_ids.sort()
    return hashlib.md5(','.join(all_ids).encode()).hexdigest()


# Scroll through all chunks and sort them into authority category lists
def _build_authority_cache(fingerprint: str) -> tuple[list, list, list, list, list, list]:
    study_office: list[_AuthorityPoint] = []
    admissions:   list[_AuthorityPoint] = []
    program:      list[_AuthorityPoint] = []
    calendar:     list[_AuthorityPoint] = []
    study_rules:  list[_AuthorityPoint] = []
    canonical_programs: set[str] = set()  # from scrape_programs.py (study_program chunks)

    print("   Indexing authority pages (first run or DB updated, please wait)...")
    _pdf_by_source: dict[str, list[_AuthorityPoint]] = {}
    offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            with_payload=True,
            with_vectors=False,
            limit=1000,
            offset=offset,
        )
        for pt in points:
            payload = pt.payload or {}
            entry   = _AuthorityPoint(id=pt.id, payload=payload)
            if _is_authoritative_study_office_page(payload) or _is_temporary_study_office_notice(payload):
                study_office.append(entry)
            if _is_authoritative_admissions_page(payload):
                admissions.append(entry)
            if payload.get("program", ""):
                program.append(entry)
            if payload.get('source_type') == 'pdf':
                src = payload.get('source', '')
                if src:
                    _pdf_by_source.setdefault(src, []).append(entry)
            if payload.get('content_kind') == 'calendar_event':
                calendar.append(entry)
            elif (payload.get('source_type') == 'pdf'
                    and 'casovy' in _normalize_match_text(payload.get('title', ''))
                    and 'plan' in _normalize_match_text(payload.get('title', ''))
                    and 'vyuk' in _normalize_match_text(payload.get('title', ''))):
                calendar.append(entry)
            if _is_study_rules_chunk(payload):
                study_rules.append(entry)
            if payload.get('document_kind') == 'study_program':
                raw = payload.get("program", "")
                if raw and not _is_noisy_program_name(raw):
                    base = re.sub(r'\s+\d+\.ro\w*.*', '', raw).strip()
                    base = base.replace('\xa0', ' ')
                    if len(base) > 4:
                        canonical_programs.add(base)
        if next_offset is None:
            break
        offset = next_offset

    # Extend calendar with all chunks from the same source PDFs
    cal_ids = {pt.id for pt in calendar}
    cal_base_sources = {pt.payload.get('source', '').split('#')[0] for pt in calendar}
    for src, entries in _pdf_by_source.items():
        if src.split('#')[0] in cal_base_sources:
            for entry in entries:
                if entry.id not in cal_ids:
                    calendar.append(entry)
                    cal_ids.add(entry.id)
    del _pdf_by_source

    programs_list = sorted(canonical_programs, key=len, reverse=True)

    try:
        cache_data = {
            "cache_version": _AUTHORITY_CACHE_VERSION,
            "collection_fingerprint": fingerprint,
            "study_office": [{"id": p.id, "payload": p.payload} for p in study_office],
            "admissions":   [{"id": p.id, "payload": p.payload} for p in admissions],
            "program":      [{"id": p.id, "payload": p.payload} for p in program],
            "calendar":     [{"id": p.id, "payload": p.payload} for p in calendar],
            "study_rules":  [{"id": p.id, "payload": p.payload} for p in study_rules],
            "programs":     programs_list,
        }
        _AUTHORITY_CACHE_FILE.write_text(
            json.dumps(cache_data, ensure_ascii=False), encoding="utf-8"
        )
    except Exception as _e:
        print(f"   Warning: could not write authority cache: {_e}")

    return study_office, admissions, program, calendar, study_rules, programs_list


# Load authority cache from disk if valid, otherwise rebuild it
def _init_authority_cache() -> tuple[list, list, list, list, list, list]:
    fingerprint = _collection_fingerprint()

    if _AUTHORITY_CACHE_FILE.exists():
        try:
            data = json.loads(_AUTHORITY_CACHE_FILE.read_text(encoding="utf-8"))
            if (data.get("cache_version") == _AUTHORITY_CACHE_VERSION
                    and data.get("collection_fingerprint") == fingerprint
                    and "calendar" in data and "study_rules" in data):
                to_pts = lambda lst: [_AuthorityPoint(id=e["id"], payload=e["payload"]) for e in lst]
                so  = to_pts(data["study_office"])
                adm = to_pts(data["admissions"])
                prg = to_pts(data["program"])
                cal = to_pts(data["calendar"])
                sr  = to_pts(data["study_rules"])
                prg_names = data.get("programs") or []
                if not prg_names:
                    raise ValueError("no programs in cache")
                print(f"   Authority cache: {len(so)} study-office | {len(adm)} admissions | {len(prg)} programme | {len(cal)} calendar | {len(sr)} study-rules points (from disk)")
                return so, adm, prg, cal, sr, prg_names
        except Exception:
            pass

    so, adm, prg, cal, sr, prg_names = _build_authority_cache(fingerprint)
    print(f"   Authority cache: {len(so)} study-office | {len(adm)} admissions | {len(prg)} programme | {len(cal)} calendar | {len(sr)} study-rules points (built)")
    return so, adm, prg, cal, sr, prg_names


