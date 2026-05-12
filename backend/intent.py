#!/usr/bin/env python3
"""Query intent detection: classification, expansion, BM25 normalization."""

import functools
import json
import logging
import re
import threading

import requests

_logger = logging.getLogger("fai_chat_api.intent")

from backend.constants import (
    SPECIFIC_TOPIC_THRESHOLD  as _SPECIFIC_TOPIC_THRESHOLD,
    OFFICE_HOURS_THRESHOLD    as _OFFICE_HOURS_THRESHOLD,
    CONTACT_QUERY_THRESHOLD   as _CONTACT_THRESHOLD,
    ARCHIVE_QUERY_THRESHOLD   as _ARCHIVE_THRESHOLD,
    EXPAND_QUERY_TIMEOUT,
    EXPAND_QUERY_MAX_TOKENS,
    REWRITE_QUERY_TIMEOUT,
    REWRITE_QUERY_MAX_TOKENS,
    OLLAMA_NUM_CTX,
    SLANG_EXPANSIONS,
    CZECH_STOPWORDS,
)
from backend.config import (
    embedding_model, _normalize_match_text, _query_has_any, _payload_locator,
    _FAI_PROGRAMS, OLLAMA_URL, OLLAMA_MODEL,
    simplemma, _SIMPLEMMA_AVAILABLE,
)
from backend.ingest.text_utils import strip_diacritics


# Inner `_ok` raises on any failure so lru_cache never memoizes a fallback —
# one transient Ollama timeout would otherwise poison the cache for the
# lifetime of the process.
@functools.lru_cache(maxsize=64)
def _expand_query_ok(query: str) -> str:
    prompt = (
        "Vrať JSON pole 3-5 českých synonym nebo příbuzných výrazů pro vyhledávání v databázi FAI UTB. "
        "Pouze JSON pole, žádný jiný text.\n"
        'Příklady:\n'
        'Dotaz: Kdy je zápis → ["zápis předmětů", "termín zápisu", "registrace předmětů", "rozvrh", "enrolment"]\n'
        'Dotaz: Stipendium → ["stipendijní řád", "prospěchové stipendium", "ubytovací příspěvek", "finanční podpora"]\n'
        'Dotaz: Úřední hodiny → ["otevírací doba", "studijní oddělení", "kdy přijít", "kontakt sekretariát"]\n\n'
        f'Dotaz: {query} →'
    )
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
                "num_predict": EXPAND_QUERY_MAX_TOKENS,
                "stop": ["\n", "Dotaz:"],
                # Must match /chat num_ctx — different values force Ollama to
                # reallocate the KV cache (tens of seconds of latency).
                "num_ctx": OLLAMA_NUM_CTX,
            },
            # keep_alive=-1: any /api/generate call otherwise resets Ollama's
            # keep_alive to 5 min, the model unloads, and the next call hangs.
            "keep_alive": -1,
        },
        timeout=EXPAND_QUERY_TIMEOUT,
    )
    resp.raise_for_status()
    raw = resp.json().get("response", "").strip()
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end <= start:
        raise ValueError(f"no JSON array in response: {raw!r}")
    terms = json.loads(raw[start:end + 1])
    if not isinstance(terms, list) or not terms:
        raise ValueError(f"empty term list: {terms!r}")
    expansion = " ".join(str(t) for t in terms if t)
    if not expansion:
        raise ValueError("expansion stringified to empty")
    return expansion


def expand_query(query: str) -> str:
    try:
        return _expand_query_ok(query)
    except Exception as e:
        _logger.warning("expand_query fallback for %r: %s: %s",
                        query[:60], type(e).__name__, e)
        return query


# Same split design as _expand_query_ok — failures are not memoized.
@functools.lru_cache(maxsize=64)
def _rewrite_query_ok(query: str) -> str:
    prompt = (
        "Jsi pomocník pro vyhledávání v databázi Fakulty aplikované informatiky UTB ve Zlíně. "
        "Přepiš následující studentský dotaz do přesného, formálního vyhledávacího dotazu v češtině. "
        "Rozviň slang, zkratky a implicitní odkazy. Zachovej původní záměr dotazu. "
        "Odpověz POUZE přepsaným dotazem, bez úvodu, vysvětlení ani uvozovek.\n\n"
        "Příklady:\n"
        "Vstup: hele jak ukončit školu → Jak ukončit studium na Fakultě aplikované informatiky UTB?\n"
        "Vstup: kdy otevírají na studijním → Jaké jsou úřední hodiny studijního oddělení FAI UTB?\n"
        "Vstup: stipko → Jaké jsou podmínky pro získání stipendia na FAI UTB?\n"
        "Vstup: předměty swi prváky → Jaké předměty jsou v 1. ročníku bakalářského studia softwarového inženýrství?\n\n"
        f"Vstup: {query} →"
    )
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.1,
                "num_predict": REWRITE_QUERY_MAX_TOKENS,
                "stop": ["\n", "Vstup:"],
                "num_ctx": OLLAMA_NUM_CTX,
            },
            "keep_alive": -1,
        },
        timeout=REWRITE_QUERY_TIMEOUT,
    )
    resp.raise_for_status()
    rewritten = resp.json().get("response", "").strip().strip('"\'')
    if not rewritten or len(rewritten) <= 5:
        raise ValueError(f"rewrite too short: {rewritten!r}")
    return rewritten


def rewrite_query(query: str) -> str:
    """Rewrite a student query into a precise formal retrieval query."""
    try:
        return _rewrite_query_ok(query)
    except Exception as e:
        _logger.warning("rewrite_query fallback for %r: %s: %s",
                        query[:60], type(e).__name__, e)
        return query


# Inflected Czech forms → nominative, appended to BM25 query so both forms match.
_CZECH_NORM: dict[str, str] = {
    'bakalářského': 'bakalářský', 'bakalářskému': 'bakalářský',
    'bakalářskou': 'bakalářský', 'bakalářském': 'bakalářský',
    'bakalářských': 'bakalářský',
    'magisterského': 'magisterský', 'magisterskému': 'magisterský',
    'magisterském': 'magisterský', 'magisterských': 'magisterský',
    'navazujícího': 'navazující', 'navazujícímu': 'navazující',
    'navazujícím': 'navazující', 'navazujících': 'navazující',
    'ročníku': 'ročník', 'ročníkem': 'ročník', 'ročníky': 'ročník',
    'semestru': 'semestr', 'semestrem': 'semestr',
    'studia': 'studium', 'studijního': 'studijní', 'studijním': 'studijní',
    'předmětu': 'předmět', 'předmětem': 'předmět',
    'předmětů': 'předmět',
    'programu': 'program', 'programů': 'program',
    'oboru': 'obor', 'oborem': 'obor', 'oborů': 'obor',
    'kreditu': 'kredit', 'kreditů': 'kredit', 'kreditem': 'kredit', 'kreditech': 'kredit',
}

_ORDINAL_LEMMA_TO_DIGIT = {
    'první': '1', 'druhý': '2', 'třetí': '3',
    'čtvrtý': '4', 'pátý': '5', 'šestý': '6',
}


# When any of these co-occurs with `studijni`, treat it as the adjective
# ("studijní program") rather than shorthand for "studijní oddělení", and
# suppress the slang expansion that would inject "studijni oddeleni" into
# queries actually about study programmes.
_STUDIJNI_ADJECTIVE_GUARDS = frozenset({
    'program', 'plan', 'plany', 'povinnosti',
    'skupina', 'skupiny', 'obor', 'obory',
    'rok', 'roky', 'oddeleni',
})


def _meaningful_token_count(query: str) -> int:
    """Count tokens in `query` that aren't Czech stopwords."""
    if not query:
        return 0
    tokens = re.split(r'\W+', query.lower())
    return sum(1 for t in tokens if t and t not in CZECH_STOPWORDS)


# Triggered by a slang word as a standalone token in the diacritic-stripped
# query; result feeds both BM25 extras and the dense embedding query.
def _slang_expand(query: str) -> list[str]:
    normalized = _normalize_match_text(query)
    tokens = set(re.split(r'\W+', normalized))
    extras: list[str] = []
    for slang, expansion in SLANG_EXPANSIONS.items():
        if slang not in tokens:
            continue
        if slang == 'studijni' and tokens & _STUDIJNI_ADJECTIVE_GUARDS:
            continue
        extras.extend(expansion)
    return extras


def _prepare_bm25_query(query: str) -> str:
    q_lower = query.lower()
    extra = []
    extra_set = set()
    for token in re.split(r'\W+', q_lower):
        if not token:
            continue
        base = _CZECH_NORM.get(token)
        if base and base not in q_lower:
            extra_set.add(base)
        if _SIMPLEMMA_AVAILABLE:
            lemma = simplemma.lemmatize(token, lang='cs')
            if lemma and lemma != token and lemma not in q_lower:
                extra_set.add(lemma)
            digit = _ORDINAL_LEMMA_TO_DIGIT.get(lemma or token)
            if digit:
                extra_set.add(digit)
    extra = list(extra_set)
    normalized = _normalize_match_text(query)
    if 'studijni oddeleni' in normalized or 'student affairs' in normalized:
        extra.extend(['studijni', 'oddeleni'])
        if 'kontakt' in normalized or 'telefon' in normalized or 'email' in normalized or 'mail' in normalized:
            extra.extend(['kontakty', 'telefon', 'email', 'studium@fai.utb.cz'])
        if 'uredni hodiny' in normalized or 'oteviraci' in normalized or 'opening hours' in normalized:
            extra.extend(['uredni', 'hodiny', 'oteviraci', 'doba'])
    if any(token in normalized for token in (
        'prijimaci',
        'prijimacky',
        'podminky pro prijeti',
        'podminky prijeti',
        'prihlaska',
        'uchazec',
    )):
        extra.extend(['prijimaci', 'rizeni', 'podminky', 'prijeti'])
        if 'magister' in normalized or 'navazujic' in normalized:
            extra.extend(['magisterske', 'studium'])
        if 'bakalar' in normalized:
            extra.extend(['bakalarske', 'studium'])
        if 'doktor' in normalized or 'phd' in normalized:
            extra.extend(['doktorske', 'studium'])
    if _query_is_administrative_howto(query):
        extra.extend(['zadost', 'formular', 'protokol', 'postup', 'studijni oddeleni'])
    # Program acronym expansion (SWI → softwarove inzenyrstvi, ...).
    acronym_exp = _expand_program_acronyms(query)
    if acronym_exp:
        extra.append(_normalize_match_text(acronym_exp))
    # Slang expansion (statnice, diplomka, stipko, ...)
    extra.extend(_slang_expand(query))
    # PDF calendar text uses ZS/LS abbreviations.
    if 'zimni' in normalized or 'zimniho' in normalized:
        extra.extend(['ZS', 'zimni semestr'])
    if 'letni' in normalized or 'letniho' in normalized:
        extra.extend(['LS', 'letni semestr'])
    if 'semestr' in normalized and any(t in normalized for t in ('zacina', 'zacatek', 'zahajeni', 'konec', 'kdy', 'termin', 'datum')):
        extra.extend(['casovy', 'plan', 'harmonogram', 'akademicky', 'rok'])
    return (query + ' ' + ' '.join(extra)).strip() if extra else query


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        return _levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(
                prev[j + 1] + 1,
                curr[j] + 1,
                prev[j] + (ca != cb),
            ))
        prev = curr
    return prev[-1]


def _prefix_match_fuzzy(a: str, b: str) -> bool:
    if len(a) < 4 or len(b) < 4:
        return False
    for pa_len in range(4, min(8, len(a) + 1)):
        for pb_len in range(max(4, pa_len - 1), min(pa_len + 2, len(b) + 1)):
            if _levenshtein(a[:pa_len], b[:pb_len]) <= 1:
                return True
    return False


# Acronym → substring that matches both the Bc. program and the Mgr.
# specialization in `_FAI_PROGRAMS` (substring search in `_query_program`).
_PROGRAM_ACRONYMS = {
    'swi': 'softwarove inzenyrstvi',
    'it':  'informacni technologie',
    'kb':  'kyberneticka bezpecnost',
    'btsm': 'bezpecnostni technologie',
    'ari': 'automaticke rizeni a informatika',
    'asr': 'automaticke rizeni',
    'aip': 'aplikovana informatika',
}


# Acronym → canonical Czech name (with diacritics) for query expansion at
# retrieval time. Distinct from _PROGRAM_ACRONYMS above (which holds
# diacritic-stripped substring needles for _query_program lookup) — keep
# both in sync when adding new acronyms.
_PROGRAM_ACRONYM_EXPANSIONS = {
    'swi':  'Softwarové inženýrství',
    'it':   'Informační technologie',
    'kb':   'Kybernetická bezpečnost',
    'btsm': 'Bezpečnostní technologie, systémy a management',
    'ari':  'Automatické řízení a informatika',
    'asr':  'Automatické řízení',
    'aip':  'Aplikovaná informatika',
}


# Word-boundary so "MIT" / "bity" / "ASRock" do NOT match the inner acronym.
_PROGRAM_ACRONYM_RE = re.compile(
    r'\b(' + '|'.join(re.escape(k) for k in _PROGRAM_ACRONYM_EXPANSIONS) + r')\b',
    re.IGNORECASE,
)


def _expand_program_acronyms(query: str) -> str:
    """Return canonical names joined by space for each program acronym in query (deduplicated)."""
    if not query:
        return ''
    hits = _PROGRAM_ACRONYM_RE.findall(query)
    if not hits:
        return ''
    seen: set[str] = set()
    expansions: list[str] = []
    for hit in hits:
        canonical = _PROGRAM_ACRONYM_EXPANSIONS[hit.lower()]
        if canonical not in seen:
            seen.add(canonical)
            expansions.append(canonical)
    return ' '.join(expansions)


def _is_noisy_program_name(raw: str) -> bool:
    normalized = _normalize_match_text(raw)
    return any(token in normalized for token in (
        'forma studia',
        'akademicky rok',
        'full-time',
        'part-time',
        'bakalarsk',
        'magistersk',
        'doktorsk',
        'prezencni',
        'kombinovan',
    ))


def _extract_program(title: str) -> str:
    if "Studijní program:" in title:
        return title.split("Studijní program:")[1].split("|")[0].strip()[:60]
    return ""


@functools.lru_cache(maxsize=1024)
def _query_program(query: str) -> str:
    q_tokens = {t for t in re.split(r'\W+', _normalize_match_text(query)) if t}

    # Acronym fast-path. Return the SHORTEST matching program so downstream
    # substring matches catch every variant of the program family — the
    # fuzzy loop below can't connect 2-3 char acronyms to multi-word names.
    for tok in q_tokens:
        if tok in _PROGRAM_ACRONYMS:
            needle = _PROGRAM_ACRONYMS[tok]
            for prog in sorted(_FAI_PROGRAMS, key=len):
                if needle in _normalize_match_text(prog):
                    return prog

    best_program = ""
    best_score = (0.0, 0, 0)
    for prog in _FAI_PROGRAMS:
        prog_norm = _normalize_match_text(prog)
        if _is_noisy_program_name(prog_norm):
            continue
        prog_tokens = [t for t in re.split(r'\W+', prog_norm) if len(t) > 3]
        if not prog_tokens:
            continue
        matched = sum(
            any(qt.startswith(t[:6]) or t.startswith(qt[:6])
                or _prefix_match_fuzzy(qt, t)
                for qt in q_tokens if len(qt) > 2)
            for t in prog_tokens
        )
        if matched == 0:
            continue
        score = (matched / len(prog_tokens), matched, len(prog_norm))
        if score > best_score:
            best_program = prog
            best_score = score
    return best_program if best_score[0] >= 0.6 or best_score[1] >= 2 else ""


@functools.lru_cache(maxsize=32)
def _query_study_year(query: str) -> int:
    normalized = _normalize_match_text(query)
    match = re.search(r'\b([1-6])\.?\s*roc', normalized)
    if match:
        return int(match.group(1))

    word_markers = {
        1: (r'\bprvn', r'\bfirst'),
        2: (r'\bdruhy', r'\bdruhem', r'\bsecond'),
        3: (r'\btret', r'\bthird'),
        4: (r'\bctvrt', r'\bfourth'),
        5: (r'\bpaty', r'\bpatem', r'\bfifth'),
        6: (r'\bsest', r'\bsixth'),
    }
    for year, patterns in word_markers.items():
        if any(re.search(pat, normalized) for pat in patterns):
            return year
    return 0


@functools.lru_cache(maxsize=32)
def _query_degree_level(query: str) -> str:
    """Czech stems + degree abbreviations. Abbrev path uses word-boundary
    regex (\\b) to avoid substring matches inside unrelated tokens; the
    diacritic-stripped 'mgr'/'bc'/'phd' on their own as substrings would
    otherwise hit "embargo", "embc-cache", etc.
    """
    normalized = _normalize_match_text(query)
    if (any(t in normalized for t in ('magister', 'magist', 'navazujic', 'navaz'))
            or re.search(r'\bn?mgr\b', normalized)):
        return 'masters'
    if (any(t in normalized for t in ('bakalar', 'bakal'))
            or re.search(r'\bbc\b', normalized)):
        return 'bachelors'
    if (any(t in normalized for t in ('doktor', 'dokt'))
            or re.search(r'\b(?:phd|ph\.d)\b', normalized)):
        return 'doctoral'
    return ''


def _query_study_form(query: str) -> str:
    normalized = _normalize_match_text(query)
    if any(token in normalized for token in ('kombinovan', 'kombi', 'combined', 'part-time', 'part time')):
        return 'combined'
    if any(token in normalized for token in ('prezenc', 'presenc', 'full-time', 'full time', 'denni')):
        return 'full_time'
    return ''


@functools.lru_cache(maxsize=32)
def _query_asks_subject_list(query: str) -> bool:
    # "zápis předmětů" is enrollment, not a subject-list query.
    if _query_has_any(query, ('zapis predm', 'predzapis predm', 'zapis do predm')):
        return False
    normalized = _normalize_match_text(query)
    if 'povin' in normalized and 'predm' in normalized:
        return True
    if _query_has_any(query, (
        'jake jsou predmety',
        'jake predmety',
        'seznam predmetu',
        'povinne predmety',
        'predmety v',
    )):
        return True
    return (
        _query_program(query) != '' and
        _query_study_year(query) > 0 and
        _query_degree_level(query) != '' and
        'kredit' not in normalized
    )


# A query with any of these asks about a specific time period; news-type
# chunks shouldn't be down-weighted. Without a marker, prefer evergreen pages.
_TEMPORAL_MARKERS = (
    'prazdnin', 'leto', 'letni', 'vanoc', 'vikend', 'svatek',
    'aktualne', 'docasne', 'mimoradne',
)


@functools.lru_cache(maxsize=128)
def _query_has_temporal_marker(query: str) -> bool:
    return _query_has_any(query, _TEMPORAL_MARKERS)


@functools.lru_cache(maxsize=32)
def _query_looks_tabular(query: str) -> bool:
    q = _normalize_match_text(query)
    hints = (
        'predmet', 'predmety', 'predm', 'kredit', 'kredity',
        'ukoncen', 'rocnik', 'roc', 'semestr', 'hodin',
    )
    return any(hint in q for hint in hints)


_SPECIFIC_TOPIC_ANCHORS = [
    "stipendium stipendijní řád finanční podpora prospěchové ubytovací",
    "přijímací řízení přihlašování ke studiu podmínky přijetí uchazeč",
    "ubytování na koleji koleje",
    "zápis předmětů rozvrh semestr IS",
    "index výpis studijních výsledků potvrzení o studiu",
    "státní závěrečná zkouška bakalářská diplomová práce obhajoba",
    "poplatky za studium školné",
]
_specific_topic_vecs = None

_ADMIN_ACTION_PHRASES = (
    'jak podat',
    'jak pozadat',
    'jak prerusit',
    'jak ukoncit',
    'jak zanechat',
    'jak zmenit',
    'jak ziskat',
    'jak vyridit',
    'kam dorucit',
    'kam odevzdat',
    'co delat',
    'zadost o',
)
_ADMIN_DOMAIN_MARKERS = (
    'studi',
    'student',
    'studijni oddeleni',
    'program',
    'obor',
    'prihlask',
    'potvrzen',
    'szz',
    'bakalarsk',
    'diplomov',
    'praci',
    'stipendi',
    'ubytovac',
    'formular',
    'protokol',
)


# "kde najdu/stáhnu/získám" uses a narrower marker set to avoid false
# positives on queries like "kde najdu rozvrh pro svůj studijní program".
_KDE_FIND_PHRASES = ('kde najdu', 'kde stahnu', 'kde ziskam')
_KDE_FIND_MARKERS = (
    'formular', 'dokument', 'zadost', 'potvrzen', 'protokol', 'sablon',
)


@functools.lru_cache(maxsize=64)
def _query_is_administrative_howto(query: str) -> bool:
    normalized = _normalize_match_text(query)
    if any(phrase in normalized for phrase in _KDE_FIND_PHRASES):
        return any(marker in normalized for marker in _KDE_FIND_MARKERS)
    if any(phrase in normalized for phrase in _ADMIN_ACTION_PHRASES):
        return any(marker in normalized for marker in _ADMIN_DOMAIN_MARKERS)
    return False


@functools.lru_cache(maxsize=32)
def _query_has_specific_topic(query: str) -> bool:
    if _query_asks_office_hours(query):
        return False
    global _specific_topic_vecs
    if _specific_topic_vecs is None:
        # Embed raw + diacritic-stripped anchors. BGE-M3 treats "státnice"
        # and "statnice" as related but distinct, so max-sim over both wins.
        anchors = list(_SPECIFIC_TOPIC_ANCHORS) + [strip_diacritics(a) for a in _SPECIFIC_TOPIC_ANCHORS]
        _specific_topic_vecs = embedding_model.encode(anchors)
    q_vec = embedding_model.encode([query])[0]
    sims = _specific_topic_vecs @ q_vec
    return float(sims.max()) > _SPECIFIC_TOPIC_THRESHOLD


_OFFICE_HOURS_ANCHORS = [
    "úřední hodiny studijního oddělení",
    "kdy je studijní oddělení otevřeno",
    "kdy mám přijít na studijní oddělení",
    "otevírací doba studijního oddělení",
    "v jakou dobu mohu navštívit",
    "office hours opening times",
]
_office_hours_vecs = None

_CONTACT_ANCHORS = [
    "telefonní číslo a e-mail",
    "na jaký e-mail napsat",
    "telefon na sekretariát",
    "kde najdu kontakt",
]
_contact_vecs = None

_ARCHIVE_ANCHORS = [
    "archiv aktualit",
    "seznam rozhodnutí děkana",
    "starší rozhodnutí",
    "archiv dokumentů",
    "historický seznam",
    "kde najdu starší",
]
_archive_vecs = None

# Per-call query vector cache. Thread-local because compare_variants.py
# fans out search() across worker threads; a shared cache would race and
# return another thread's vector, silently corrupting intent classification.
_intent_vec_local = threading.local()


def _get_intent_vec(query: str):
    cached_q = getattr(_intent_vec_local, "query", None)
    if cached_q != query:
        _intent_vec_local.query = query
        _intent_vec_local.vec = embedding_model.encode([query])[0]
    return _intent_vec_local.vec


@functools.lru_cache(maxsize=32)
def _query_targets_study_office(query: str) -> bool:
    normalized = _normalize_match_text(query)
    if 'studijn' in normalized and 'oddeleni' in normalized:
        return True
    if re.search(r'\bna studijn', normalized):
        return True
    return _query_has_any(query, ('student affairs', 'studium@fai.utb.cz'))


@functools.lru_cache(maxsize=32)
def _query_asks_office_hours(query: str) -> bool:
    global _office_hours_vecs
    if _office_hours_vecs is None:
        anchors = list(_OFFICE_HOURS_ANCHORS) + [strip_diacritics(a) for a in _OFFICE_HOURS_ANCHORS]
        _office_hours_vecs = embedding_model.encode(anchors)
    if float((_office_hours_vecs @ _get_intent_vec(query)).max()) > _OFFICE_HOURS_THRESHOLD:
        return True
    return _query_has_any(query, ('uredni hodiny', 'office hours', 'opening hours'))


def _query_asks_contact(query: str) -> bool:
    global _contact_vecs
    if _contact_vecs is None:
        anchors = list(_CONTACT_ANCHORS) + [strip_diacritics(a) for a in _CONTACT_ANCHORS]
        _contact_vecs = embedding_model.encode(anchors)
    if float((_contact_vecs @ _get_intent_vec(query)).max()) > _CONTACT_THRESHOLD:
        return True
    return _query_has_any(query, ('studium@fai.utb.cz', 'it@fai.utb.cz', 'kontakt'))


def _query_asks_admin_contact(query: str) -> bool:
    """Gate signal for the contact-page side-search in search.py.

    True when the query's intent plausibly benefits from a content_kind=='contact_page'
    side-fetch — i.e. asks for contact info, mentions an admin entity, asks office
    hours, or uses an administrative-howto frame. Composed from intent anchors and
    intent dictionaries; no URL- or keyword-targeting.
    """
    return (
        _query_asks_contact(query)
        or _query_targets_study_office(query)
        or _query_asks_office_hours(query)
        or _query_is_administrative_howto(query)
    )


def _query_asks_archive(query: str) -> bool:
    """Gate signal for including is_archive=True chunks in retrieval.

    True when the query plausibly intends to browse historical / archive
    listings (rather than the current canonical page). Composed from intent
    anchors (BGE-M3 cosine match) + a diacritic-stripped fallback for the
    common surface forms. Replaces the substring-keyed `_archive_filter`
    trigger in search.py — payload-keyed target (is_archive=True) is unchanged.
    """
    global _archive_vecs
    if _archive_vecs is None:
        anchors = list(_ARCHIVE_ANCHORS) + [strip_diacritics(a) for a in _ARCHIVE_ANCHORS]
        _archive_vecs = embedding_model.encode(anchors)
    if float((_archive_vecs @ _get_intent_vec(query)).max()) > _ARCHIVE_THRESHOLD:
        return True
    return _query_has_any(query, ('archiv', 'seznam', 'starsi', 'historick'))


@functools.lru_cache(maxsize=32)
def _query_mentions_temporary_period(query: str) -> bool:
    return _query_has_any(query, (
        'prazdnin',
        'letn',
        'cervenec',
        'srpen',
        'vanoc',
        'svat',
        'zima',
        'winter',
        'summer',
        'holiday',
        'holidays',
    ))


_SEMESTER_DATE_KEYWORDS = frozenset({
    'zacina', 'zacatek', 'zahajeni', 'konec', 'konci', 'kdy',
    'termin', 'datum', 'zacne', 'probihaji', 'probiha',
    'zkouskove', 'zapoctove', 'harmonogram', 'casovy', 'plan',
    'when', 'start', 'begin', 'end',
    'odpada',
    'prazdniny', 'promoce',
})
_SEMESTER_SUBJECT_KEYWORDS = frozenset({
    'zimni', 'letni', 'semestr', 'akademicky', 'rok', 'vyuka',
    'zkouskove', 'zapoctove', 'harmonogram',
    'odpada', 'prazdniny', 'promoce',
    'zapis', 'predzapis', 'predmet',
})


@functools.lru_cache(maxsize=32)
def _query_asks_semester_dates(query: str) -> bool:
    normalized = _normalize_match_text(query)
    tokens = set(re.split(r'\W+', normalized))
    return bool(tokens & _SEMESTER_SUBJECT_KEYWORDS) and bool(tokens & _SEMESTER_DATE_KEYWORDS)


def _query_targets_admissions(query: str) -> bool:
    normalized = _normalize_match_text(query)
    if any(token in normalized for token in (
        'prijimaci',
        'prijimacky',
        'prihlas',
        'uchazec',
        'prijeti',
    )):
        return True
    if 'podmink' in normalized and any(t in normalized for t in ('prijet', 'prijimac', 'prijeti')):
        return True
    return False


@functools.lru_cache(maxsize=32)
def _admissions_target_path(query: str) -> str:
    if not _query_targets_admissions(query):
        return ''
    return {
        'masters': '/studium/prijimaci-rizeni/magisterske-studium/',
        'bachelors': '/studium/prijimaci-rizeni/bakalarske-studium/',
        'doctoral': '/studium/prijimaci-rizeni/doktorske-studium/',
    }.get(_query_degree_level(query), '/studium/prijimaci-rizeni/')


@functools.lru_cache(maxsize=32)
def _study_office_target_path(query: str) -> str:
    if not _query_targets_study_office(query):
        return ''
    if _query_mentions_temporary_period(query):
        return ''
    if _query_asks_office_hours(query):
        return '/studium/studijni-oddeleni/uredni-hodiny/'
    if _query_asks_contact(query):
        return '/studium/studijni-oddeleni/kontakty/'
    return '/studium/studijni-oddeleni/'


def _query_targets_stipendia(query: str) -> bool:
    normalized = _normalize_match_text(query)
    return 'stipend' in normalized


def _query_targets_fees(query: str) -> bool:
    n = _normalize_match_text(query)
    return 'poplatek' in n or 'poplatky' in n or 'skolne' in n


def _query_targets_study_rules(query: str) -> bool:
    n = _normalize_match_text(query)
    if 'kredit' in n and any(kw in n for kw in ('postup', 'rocnik', 'potrebuj', 'minim', 'kolik', 'pocet')):
        return True
    if 'postup' in n and any(kw in n for kw in ('rocnik', 'studium', 'studi', 'dalsi')):
        return True
    if any(kw in n for kw in ('prubeh', 'pravidla', 'kontrola')) and 'studi' in n:
        return True
    if 'podmink' in n and any(kw in n for kw in ('postup', 'kredit', 'rocnik')):
        return True
    return False


@functools.lru_cache(maxsize=32)
def _query_asks_news(query: str) -> bool:
    return _query_has_any(query, ('aktualit', 'novinky', 'oznameni', 'news', 'informace o fai'))


@functools.lru_cache(maxsize=32)
def _query_academic_year(query: str) -> int:
    match = re.search(r'\b(20\d{2})\s*[/\-]\s*(20\d{2})\b', query)
    if match:
        start = int(match.group(1))
        end = int(match.group(2))
        if end == start + 1:
            return start
    return 0


@functools.lru_cache(maxsize=32)
def _query_asks_program_list(query: str) -> bool:
    q = _normalize_match_text(query)
    has_program_word = any(kw in q for kw in (
        'program', 'obor', 'studovat', 'nabiz', 'nabid', 'specializac',
    ))
    has_list_intent = any(kw in q for kw in (
        'jake', 'jaky', 'ktere', 'vsechny', 'seznam', 'nabiz', 'nabid',
        'prehled', 'mozno', 'moznost', 'co se da', 'co lze', 'co mohu',
        'vyber', 'existuj',
    ))
    explicit_study_list = (
        'studium' in q and any(kw in q for kw in (
            'moznosti studia',
            'jake moznosti studia',
            'co lze studovat',
            'co muzu studovat',
            'co se da studovat',
            'prehled studia',
            'prehled moznosti studia',
        ))
    )
    return (has_program_word and has_list_intent) or explicit_study_list
