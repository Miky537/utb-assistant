#!/usr/bin/env python3
"""
RAG Chatbot pro FAI UTB.
Propojuje Ollama (lokální LLM) s Qdrant (vektorová databáze, hybrid search).

Použití:
    python rag_chatbot.py

Požadavky:
    pip install qdrant-client[fastembed] sentence-transformers requests
    + běžící Ollama (ollama serve)
"""

import functools
import json
import logging
import os
import re
import sys
import time
import unicodedata
import warnings
from pathlib import Path
from typing import NamedTuple

# Fix Windows console encoding for emoji/Unicode output
if sys.platform == "win32" and sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Suppress noisy warnings from model internals (torch_dtype deprecation in
# Jina's modeling code, flash_attn availability notice) — these are not
# actionable and clutter startup output.
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", message=".*torch_dtype.*")
warnings.filterwarnings("ignore", message=".*flash_attn.*")
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

import requests

# Load .env file if present (python-dotenv not required — manual parse)
_env_path = Path(__file__).parent / '.env'
if _env_path.exists():
    for _line in _env_path.read_text(encoding='utf-8').splitlines():
        _line = _line.strip()
        if _line and not _line.startswith('#') and '=' in _line:
            _k, _v = _line.split('=', 1)
            os.environ.setdefault(_k.strip(), _v.strip())
from qdrant_client import QdrantClient
from qdrant_client import models as qdrant_models
from qdrant_client.models import FusionQuery, Fusion, Prefetch, SparseVector
from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer

try:
    import torch
except ImportError:
    torch = None

try:
    import simplemma
    _SIMPLEMMA_AVAILABLE = True
except ImportError:
    _SIMPLEMMA_AVAILABLE = False

# =============================================================================
# KONFIGURACE
# =============================================================================

QDRANT_DB_PATH   = os.getenv("QDRANT_DB_PATH",   "qdrant_database")
QDRANT_URL       = os.getenv("QDRANT_URL")
COLLECTION_NAME  = os.getenv("COLLECTION_NAME",  "fai_utb")
EMBEDDING_MODEL  = os.getenv("EMBEDDING_MODEL",  "sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
SPARSE_MODEL     = os.getenv("SPARSE_MODEL",     "Qdrant/bm25")
OLLAMA_URL       = os.getenv("OLLAMA_URL",       "http://10.5.32.17:11434/api/generate")
OLLAMA_MODEL     = os.getenv("OLLAMA_MODEL",     "llama3.1:latest")
TOP_K_RESULTS        = int(os.getenv("TOP_K_RESULTS",    "15"))
MIN_DENSE_SIMILARITY = float(os.getenv("MIN_DENSE_SIMILARITY", "0.42"))
RERANKER_MODEL       = os.getenv("RERANKER_MODEL", "jinaai/jina-reranker-v2-base-multilingual")
RERANK_TOP_N         = int(os.getenv("RERANK_TOP_N", "40"))
MIN_CE_RELEVANCE     = float(os.getenv("MIN_CE_RELEVANCE", "0.15"))

# =============================================================================
# INICIALIZACE
# =============================================================================

def _resolve_hf_snapshot(model_name: str) -> str:
    """Return a local Hugging Face snapshot path when the model is already cached."""
    hub_dir = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    repo_dir = hub_dir / f"models--{model_name.replace('/', '--')}"

    refs_main = repo_dir / "refs" / "main"
    if refs_main.exists():
        snapshot = repo_dir / "snapshots" / refs_main.read_text(encoding="utf-8").strip()
        if snapshot.exists():
            return str(snapshot)

    snapshots_dir = repo_dir / "snapshots"
    if snapshots_dir.exists():
        snapshots = sorted(
            (path for path in snapshots_dir.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if snapshots:
            return str(snapshots[0])

    return model_name


def _select_embedding_device() -> tuple[str, str]:
    """Prefer CUDA when PyTorch supports it; otherwise fall back to CPU."""
    forced_device = os.getenv("EMBEDDING_DEVICE", "").strip().lower()
    torch_cuda_version = getattr(getattr(torch, "version", None), "cuda", None) if torch else None

    if forced_device in {"cuda", "cpu"}:
        if forced_device == "cuda":
            if torch and torch.cuda.is_available():
                return "cuda", f"vynuceno přes EMBEDDING_DEVICE=cuda ({torch.cuda.get_device_name(0)})"
            if not torch or not torch_cuda_version:
                return "cpu", "EMBEDDING_DEVICE=cuda nelze použít: PyTorch build bez CUDA podpory"
            return "cpu", "EMBEDDING_DEVICE=cuda nelze použít: CUDA není na zařízení dostupná"
        return "cpu", "vynuceno přes EMBEDDING_DEVICE=cpu"

    if torch and torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name(0)
    if not torch or not torch_cuda_version:
        return "cpu", "PyTorch build bez CUDA podpory"
    return "cpu", "CUDA není na zařízení dostupná"


RESOLVED_EMBEDDING_MODEL = _resolve_hf_snapshot(EMBEDDING_MODEL)
EMBEDDING_DEVICE, EMBEDDING_DEVICE_REASON = _select_embedding_device()

_startup_t0 = time.perf_counter()

_t = time.perf_counter()
print("🔄 Načítám dense embedding model...")
if RESOLVED_EMBEDDING_MODEL != EMBEDDING_MODEL:
    print(f"   Dense model z lokální cache: {RESOLVED_EMBEDDING_MODEL}")
print(f"   Dense device: {EMBEDDING_DEVICE} ({EMBEDDING_DEVICE_REASON})")
embedding_model = SentenceTransformer(RESOLVED_EMBEDDING_MODEL, device=EMBEDDING_DEVICE)
print(f"   ⏱ dense model: {time.perf_counter()-_t:.1f}s")

_t = time.perf_counter()
print("🔄 Načítám sparse model (BM25)...")
sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)
print(f"   ⏱ sparse model: {time.perf_counter()-_t:.1f}s")

_t = time.perf_counter()
print("🔄 Načítám cross-encoder reranker...")
try:
    from sentence_transformers import CrossEncoder as _CrossEncoder
    _reranker_path = _resolve_hf_snapshot(RERANKER_MODEL)
    reranker = _CrossEncoder(
        _reranker_path,
        device=EMBEDDING_DEVICE,
        max_length=1024,
        trust_remote_code=True,
        model_kwargs={"dtype": "auto"},
        tokenizer_kwargs={"fix_mistral_regex": True},
    )
    _RERANKER_AVAILABLE = True
    print(f"✅ Reranker: {RERANKER_MODEL} (device: {EMBEDDING_DEVICE})")
except Exception as _reranker_err:
    reranker = None
    _RERANKER_AVAILABLE = False
    print(f"⚠️  Reranker nedostupný ({_reranker_err}), pokračuji bez rerankingu")
print(f"   ⏱ reranker: {time.perf_counter()-_t:.1f}s")

_t = time.perf_counter()
print("🔄 Připojuji se k Qdrant...")
if QDRANT_URL:
    client = QdrantClient(url=QDRANT_URL)
    print(f"   Režim: server ({QDRANT_URL})")
else:
    client = QdrantClient(path=QDRANT_DB_PATH)
    print(f"   Režim: lokální soubor ({QDRANT_DB_PATH})")
total_chunks = client.count(collection_name=COLLECTION_NAME).count
print(f"✅ Načteno {total_chunks} chunků (indexovaných úryvků) z databáze")
print(f"   ⏱ Qdrant init: {time.perf_counter()-_t:.1f}s\n")

# =============================================================================
# FUNKCE
# =============================================================================

class _SearchResults(list):
    """list subclass that carries an extra max_ce_score attribute."""
    max_ce_score: float | None = None


def expand_query(query: str) -> str:
    """
    Use the LLM to expand the query with synonyms and related terms.
    The expanded string is used for dense embedding to improve recall on
    short or ambiguous queries (e.g. 'Kdy je zápis' → full synonym set).
    Returns expanded string, or original query if the call fails.
    """
    prompt = (
        "Rozšiř dotaz o synonyma a příbuzné výrazy pro vyhledávání v databázi FAI UTB. "
        "Odpověz POUZE rozšířeným textem, bez vysvětlení.\n"
        "Příklady:\n"
        "Dotaz: Kdy je zápis → zápis předmětů termín zápis do studia enrolment registrace rozvrh\n"
        "Dotaz: Přijímací řízení → přijímací řízení přihlášení ke studiu podmínky přijetí přihláška uchazeč\n"
        "Dotaz: Stipendium → stipendium stipendijní řád prospěchové mimořádné ubytovací sociální příspěvek\n"
        "Dotaz: Úřední hodiny → úřední hodiny studijní oddělení otevírací doba kontakt sekretariát\n"
        "Dotaz: Kontakt na Matýska → Matýsek kontakt telefon email\n\n"
        f"Dotaz: {query}\n"
        "Rozšířený dotaz:"
    )
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0, "num_predict": 45, "stop": ["\n", "Dotaz:"]}
            },
            timeout=5
        )
        if resp.status_code == 200:
            expanded = resp.json().get("response", "").strip()
            if expanded and 3 <= len(expanded) <= 220:
                return expanded
    except Exception:
        pass
    return query



# Inflected Czech forms → nominative, appended to BM25 query so both forms match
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

def _prepare_bm25_query(query: str) -> str:
    """Append base (lemma) forms of inflected Czech words for better BM25 recall.

    Uses simplemma for full morphological lemmatization when available,
    falling back to the hand-coded _CZECH_NORM dict otherwise.
    """
    q_lower = query.lower()
    extra = []
    extra_set = set()
    for token in re.split(r'\W+', q_lower):
        if not token:
            continue
        # _CZECH_NORM: verified correct forms for key academic vocabulary.
        # (simplemma can be unreliable for some words, e.g. oboru→obora instead
        # of obor, but those wrong forms are neutral noise in BM25 — they simply
        # won't match anything in the index.)
        base = _CZECH_NORM.get(token)
        if base and base not in q_lower:
            extra_set.add(base)
        # simplemma: covers words not in the hand-coded dict.
        # Both sources run independently so their results complement each other.
        if _SIMPLEMMA_AVAILABLE:
            lemma = simplemma.lemmatize(token, lang='cs')
            if lemma and lemma != token and lemma not in q_lower:
                extra_set.add(lemma)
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
    # Academic calendar: PDF text uses ZS/LS abbreviations; expand so BM25 bridges the gap.
    if 'zimni' in normalized or 'zimniho' in normalized:
        extra.extend(['ZS', 'zimni semestr'])
    if 'letni' in normalized or 'letniho' in normalized:
        extra.extend(['LS', 'letni semestr'])
    if 'semestr' in normalized and any(t in normalized for t in ('zacina', 'zacatek', 'zahajeni', 'konec', 'kdy', 'termin', 'datum')):
        extra.extend(['casovy', 'plan', 'harmonogram', 'akademicky', 'rok'])
    return (query + ' ' + ' '.join(extra)).strip() if extra else query

MAX_PER_SOURCE  = 3   # Max chunks per individual page
MAX_PER_PROGRAM = 5   # Max chunks per study programme

# Study programme names discovered from DB at startup (populated below).
# Used by programme pinning to guarantee relevant chunks appear in results.
_FAI_PROGRAMS: list[str] = []

# Authority page cache — populated once at startup instead of scrolling 96k+
# points on every query.  Stored on disk keyed by collection point-count so it
# auto-invalidates whenever update_pipeline adds or removes points.
_AUTHORITY_CACHE_FILE = Path(__file__).parent / ".authority_cache.json"

class _AuthorityPoint(NamedTuple):
    id:      int
    payload: dict
    score:   float = 0.0

_CACHED_STUDY_OFFICE_POINTS:    list[_AuthorityPoint] = []
_CACHED_ADMISSIONS_POINTS:      list[_AuthorityPoint] = []
_CACHED_PROGRAM_POINTS:         list[_AuthorityPoint] = []
_CACHED_ACADEMIC_CALENDAR_POINTS: list[_AuthorityPoint] = []
_CACHED_STUDY_RULES_POINTS:      list[_AuthorityPoint] = []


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

def _load_known_programs() -> list[str]:
    """
    Scan all document titles in the DB and return unique study programme names.
    Called once after the Qdrant client is ready — always reflects current DB content.
    """
    programs: set[str] = set()
    offset = None
    while True:
        pts, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            with_payload=["title", "program"],
            with_vectors=False,
            limit=500,
            offset=offset,
        )
        for pt in pts:
            raw = pt.payload.get("program") or _extract_program(pt.payload.get("title", ""))
            if not raw:
                continue
            # Skip garbage entries from form templates (*) and header rows
            if '*' in raw or raw.lower().startswith('specializace:'):
                continue
            if _is_noisy_program_name(raw):
                continue
            # Strip "Specializace: ..." suffix that may appear before | separator
            # Also handles 60-char truncation that leaves a trailing "Specializace:"
            raw = re.sub(r'\s+[Ss]pecializace.*', '', raw).strip()
            # Strip "N.ročník ..." suffix — use \w* to handle 60-char truncation
            # e.g. "Softwarové inženýrství 2.ročník" → "Softwarové inženýrství"
            #      "Softwarové inženýrství 2.ročn"  → "Softwarové inženýrství"
            base = re.sub(r'\s+\d+\.ro\w*.*', '', raw).strip().lower()
            if _is_noisy_program_name(base):
                continue
            if len(base) > 4:
                programs.add(base)
        if next_offset is None:
            break
        offset = next_offset
    # Longer names first so "softwarové inženýrství" matches before "inženýrství"
    return sorted(programs, key=len, reverse=True)

def _extract_program(title: str) -> str:
    """Return the main study programme name from a document title, or '' for non-plan docs."""
    if "Studijní program:" in title:
        return title.split("Studijní program:")[1].split("|")[0].strip()[:60]
    return ""

@functools.lru_cache(maxsize=32)
def _query_program(query: str) -> str:
    """
    Return the FAI programme name found in the query, or ''.
    Uses token-stem prefix matching (first 7 chars) so inflected Czech forms
    (e.g. genitive 'softwarového' → stem 'softwar') match nominative programme
    names ('softwarové inženýrství') without any hardcoded morphology tables.
    All tokens longer than 3 chars in the programme name must have a matching
    stem in the query tokens.
    """
    q_tokens = {t for t in re.split(r'\W+', _normalize_match_text(query)) if t}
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
        1: ('prvn', 'first'),
        2: ('druh', 'second'),
        3: ('tret', 'third'),
        4: ('ctvrt', 'fourth'),
        5: ('pat', 'fifth'),
        6: ('sest', 'sixth'),
    }
    for year, markers in word_markers.items():
        if any(marker in normalized for marker in markers):
            return year
    return 0


@functools.lru_cache(maxsize=32)
def _query_asks_subject_list(query: str) -> bool:
    # "zápis předmětů" is enrollment, not a subject-list query
    if _query_has_any(query, ('zapis predm', 'predzapis predm', 'zapis do predm')):
        return False
    if _query_has_any(query, (
        'jake jsou predmety',
        'jake predmety',
        'seznam predmetu',
        'povinne predmety',
        'predmety v',
        'predm',
        'povin',
    )):
        return True
    normalized = _normalize_match_text(query)
    return (
        _query_program(query) != '' and
        _query_study_year(query) > 0 and
        _query_degree_level(query) != '' and
        'kredit' not in normalized
    )


@functools.lru_cache(maxsize=32)
def _query_looks_tabular(query: str) -> bool:
    q = _normalize_match_text(query)
    hints = (
        'predmet', 'predmety', 'predm', 'kredit', 'kredity',
        'ukoncen', 'rocnik', 'roc', 'semestr', 'hodin',
    )
    return any(hint in q for hint in hints)


def _payload_program(payload: dict) -> str:
    return payload.get('program') or _extract_program(payload.get('title', ''))


def _payload_matches_program(payload: dict, q_program: str) -> bool:
    return (
        bool(q_program) and
        _normalize_match_text(q_program) in _normalize_match_text(_payload_program(payload))
    )


_ORG_PAGE_CATEGORIES = frozenset({'faculty_organs', 'staff'})

def _payload_year_start(payload: dict) -> int:
    # Prefer chunk-local year over page-level year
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
    # Organizational web pages (faculty structure, staff contacts, dean/board pages)
    # represent current reality — their modification date is irrelevant to relevance.
    # Return a sentinel year so they always rank above time-stamped news/PDFs.
    if (payload.get('source_type') == 'web' and
            payload.get('page_category') in _ORG_PAGE_CATEGORIES):
        return 9999
    # For web pages without a valid academic year (year=0 or missing),
    # fall back to the modification/publication year so recent contact
    # pages and news posts rank above old PDFs.
    # modified_at is tried first — it reflects the most recent edit.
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


@functools.lru_cache(maxsize=4096)
def _normalize_match_text(text: str) -> str:
    normalized = unicodedata.normalize('NFKD', text or '')
    normalized = ''.join(ch for ch in normalized if not unicodedata.combining(ch))
    return normalized.lower()


def _levenshtein(a: str, b: str) -> int:
    """Levenshtein edit distance for short strings."""
    if len(a) < len(b):
        return _levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(
                prev[j + 1] + 1,       # deletion
                curr[j] + 1,            # insertion
                prev[j] + (ca != cb),   # substitution
            ))
        prev = curr
    return prev[-1]


def _prefix_match_fuzzy(a: str, b: str) -> bool:
    """Check if two tokens match via fuzzy prefix comparison.
    Compares prefix pairs of length 4-7 allowing length diff <=1 and edit distance <=1.
    Handles transpositions, insertions, and deletions in typos."""
    if len(a) < 4 or len(b) < 4:
        return False
    for pa_len in range(4, min(8, len(a) + 1)):
        for pb_len in range(max(4, pa_len - 1), min(pa_len + 2, len(b) + 1)):
            if _levenshtein(a[:pa_len], b[:pb_len]) <= 1:
                return True
    return False


def _payload_locator(payload: dict) -> str:
    return ' '.join(
        _normalize_match_text(str(payload.get(key, '')))
        for key in ('url', 'source', 'title')
    )


def _query_has_any(query: str, needles: tuple[str, ...]) -> bool:
    normalized = _normalize_match_text(query)
    return any(needle in normalized for needle in needles)


_SPECIFIC_TOPIC_ANCHORS = [
    "stipendium stipendijní řád finanční podpora prospěchové ubytovací",
    "přijímací řízení přihlašování ke studiu podmínky přijetí uchazeč",
    "ubytování na koleji koleje",
    "zápis předmětů rozvrh semestr IS",
    "index výpis studijních výsledků potvrzení o studiu",
    "státní závěrečná zkouška bakalářská diplomová práce obhajoba",
    "poplatky za studium školné",
]
_specific_topic_vecs = None   # lazy — embedding_model not ready at import time
_SPECIFIC_TOPIC_THRESHOLD = 0.45


@functools.lru_cache(maxsize=32)
def _query_has_specific_topic(query: str) -> bool:
    """True when the query is semantically closer to a concrete agenda topic
    (stipendia, přijímací řízení, …) than to generic study-office navigation.
    Uses the already-loaded dense embedding model — no extra dependencies."""
    global _specific_topic_vecs
    if _specific_topic_vecs is None:
        _specific_topic_vecs = embedding_model.encode(_SPECIFIC_TOPIC_ANCHORS)
    q_vec = embedding_model.encode([query])[0]
    # sentence-transformers returns L2-normalised vectors → dot product = cosine sim
    sims = _specific_topic_vecs @ q_vec
    return float(sims.max()) > _SPECIFIC_TOPIC_THRESHOLD


# ── Intent detection ─────────────────────────────────────────────────────────
# _query_targets_study_office uses stem-based keyword matching (high precision,
# all Czech inflected forms covered via invariant stems).  Embedding-based
# detection was tried but caused false positives for generic FAI queries
# (dean, semester dates, courses) because academic-admin topics share vector
# space with "studijní oddělení".
#
# _query_asks_office_hours and _query_asks_contact use embeddings safely —
# they only affect the target URL for pinning, not the result-set filter.


_OFFICE_HOURS_ANCHORS = [
    "úřední hodiny studijního oddělení",
    "kdy je studijní oddělení otevřeno",
    "kdy mám přijít na studijní oddělení",
    "otevírací doba studijního oddělení",
    "v jakou dobu mohu navštívit",
    "office hours opening times",
]
_office_hours_vecs = None
_OFFICE_HOURS_THRESHOLD = 0.42

_CONTACT_ANCHORS = [
    "kontakt na studijní oddělení",
    "telefon a email studijního oddělení",
    "kontaktní informace studijního oddělení",
    "jak se spojit se studijním oddělením",
]
_contact_vecs = None
_CONTACT_THRESHOLD = 0.40

# Per-call query vector cache — all three intent functions share one encoding
_last_intent_query: str | None = None
_last_intent_vec = None


def _get_intent_vec(query: str):
    """Return the dense vector for *query*, re-using the cached value when
    the same query is passed multiple times within one search call."""
    global _last_intent_query, _last_intent_vec
    if _last_intent_query != query:
        _last_intent_query = query
        _last_intent_vec = embedding_model.encode([query])[0]
    return _last_intent_vec


@functools.lru_cache(maxsize=32)
def _query_targets_study_office(query: str) -> bool:
    """True when the query targets the study office as its subject.

    Uses stem-based keyword matching so all Czech inflected forms of
    "studijní oddělení" are covered (studijního, studijním, studijnímu…)
    without embedding false-positives for generic FAI queries.
    """
    normalized = _normalize_match_text(query)
    # "studijn" matches studijní/studijního/studijnímu/studijním
    # "oddeleni" matches oddělení/oddělením (all forms)
    if 'studijn' in normalized and 'oddeleni' in normalized:
        return True
    # "na studijní" / "dojít na studijní" — colloquial shorthand for studijní oddělení
    if re.search(r'\bna studijn', normalized):
        return True
    return _query_has_any(query, ('student affairs', 'studium@fai.utb.cz'))


@functools.lru_cache(maxsize=32)
def _query_asks_office_hours(query: str) -> bool:
    """True when the query asks about opening hours or when to visit."""
    global _office_hours_vecs
    if _office_hours_vecs is None:
        _office_hours_vecs = embedding_model.encode(_OFFICE_HOURS_ANCHORS)
    if float((_office_hours_vecs @ _get_intent_vec(query)).max()) > _OFFICE_HOURS_THRESHOLD:
        return True
    return _query_has_any(query, ('uredni hodiny', 'office hours', 'opening hours'))


def _query_asks_contact(query: str) -> bool:
    """True when the query explicitly asks for contact information."""
    global _contact_vecs
    if _contact_vecs is None:
        _contact_vecs = embedding_model.encode(_CONTACT_ANCHORS)
    if float((_contact_vecs @ _get_intent_vec(query)).max()) > _CONTACT_THRESHOLD:
        return True
    return _query_has_any(query, ('studium@fai.utb.cz', 'it@fai.utb.cz', 'kontakt'))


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


# Keywords indicating the query asks about semester / academic-year schedule dates.
_SEMESTER_DATE_KEYWORDS = frozenset({
    'zacina', 'zacatek', 'zahajeni', 'konec', 'konci', 'kdy',
    'termin', 'datum', 'zacne', 'probihaji', 'probiha',
    'zkouskove', 'zapoctove', 'harmonogram', 'casovy', 'plan',
    'when', 'start', 'begin', 'end',
    'odpada',   # výuka odpadá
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
    """Return True when the query is asking about semester/academic-year schedule dates."""
    normalized = _normalize_match_text(query)
    tokens = set(re.split(r'\W+', normalized))
    return bool(tokens & _SEMESTER_SUBJECT_KEYWORDS) and bool(tokens & _SEMESTER_DATE_KEYWORDS)


def _query_targets_admissions(query: str) -> bool:
    normalized = _normalize_match_text(query)
    if any(token in normalized for token in (
        'prijimaci',    # přijímací (řízení, zkouška)
        'prijimacky',   # přijímačky
        'prihlas',      # přihláška / přihlásit (apply / application form)
        'uchazec',      # uchazeč
        'prijeni',      # přijení (common misspelling of přijetí)
    )):
        return True
    # "podmínky pro přijetí / přijení / přijímání" — split so partial forms match
    if 'podmink' in normalized and any(t in normalized for t in ('prijet', 'prijimac', 'prijeni')):
        return True
    return False


@functools.lru_cache(maxsize=32)
def _query_degree_level(query: str) -> str:
    normalized = _normalize_match_text(query)
    if any(token in normalized for token in ('magister', 'magist', 'navazujic', 'navaz')):
        return 'masters'
    if any(token in normalized for token in ('bakalar', 'bakal', ' bc ', ' bc.')):
        return 'bachelors'
    if any(token in normalized for token in ('doktor', 'dokt', 'phd', 'ph.d')):
        return 'doctoral'
    return ''


def _query_study_form(query: str) -> str:
    normalized = _normalize_match_text(query)
    if any(token in normalized for token in ('kombinovan', 'kombi', 'combined', 'part-time', 'part time')):
        return 'combined'
    if any(token in normalized for token in ('prezenc', 'presenc', 'full-time', 'full time', 'denni')):
        return 'full_time'
    return ''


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


_STUDY_OFFICE_AUTHORITY_PATHS = (
    '/studium/studijni-oddeleni/uredni-hodiny/',
    '/studium/studijni-oddeleni/kontakty/',
    '/studium/studijni-oddeleni/',
    '/en/faculty/about-us/structure/faculty-workplaces/student-affairs-department/',
)


def _is_authoritative_study_office_page(payload: dict) -> bool:
    if payload.get('source_type') != 'web':
        return False
    locator = _payload_locator(payload)
    return any(path in locator for path in _STUDY_OFFICE_AUTHORITY_PATHS)


def _is_authoritative_admissions_page(payload: dict) -> bool:
    if payload.get('source_type') != 'web':
        return False
    return '/studium/prijimaci-rizeni/' in _payload_locator(payload)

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


def _is_primary_study_office_contact_chunk(payload: dict) -> bool:
    text = _normalize_match_text(payload.get('text', ''))
    return (
        'studium@fai.utb.cz' in text and
        ('vedouci studijniho oddeleni' in text or payload.get('content_kind') == 'contact_group')
    )


_STUDY_RULES_DOC_IDS = ('mdocs_28619', 'mdocs_24604', 'mdocs_24197', 'mdocs_34002')

def _is_study_rules_chunk(payload: dict) -> bool:
    """True for PDF chunks containing credit-progression / study-rules info."""
    if payload.get('source_type') != 'pdf':
        return False
    source = payload.get('source', '')
    if any(doc_id in source for doc_id in _STUDY_RULES_DOC_IDS):
        return True
    text = _normalize_match_text(payload.get('text', ''))
    title = _normalize_match_text(payload.get('title', ''))
    haystack = title + ' ' + text
    if 'kredit' in haystack and any(kw in haystack for kw in ('postup', 'rocnik', 'prubeh', 'kontrola')):
        return True
    if 'pravidla' in haystack and ('prubeh' in haystack or 'studi' in haystack):
        return True
    return False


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


def _merge_unique_points(*point_lists: list) -> list:
    merged = []
    seen_ids = set()
    for point_list in point_lists:
        for point in point_list:
            point_id = getattr(point, 'id', None)
            if point_id in seen_ids:
                continue
            seen_ids.add(point_id)
            merged.append(point)
    return merged


def _build_authority_cache(collection_count: int) -> tuple[list, list, list, list, list, list]:
    """One combined scroll — partitions ALL authority-relevant points into lists
    that replace per-query scrolls, and also extracts study programme names.
    Saves result to disk so subsequent restarts skip the scroll entirely
    (cache is invalidated when collection point-count changes)."""
    study_office: list[_AuthorityPoint] = []
    admissions:   list[_AuthorityPoint] = []
    program:      list[_AuthorityPoint] = []
    calendar:     list[_AuthorityPoint] = []
    study_rules:  list[_AuthorityPoint] = []
    programs_set: set[str] = set()

    print("   Indexing authority pages (first run or DB updated, please wait)...")
    # Buffer all PDF chunks by source URL so we can include all pages of a
    # calendar PDF (page 2+ often get wrong auto-titles from the two-column layout).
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
            # Collect study programme names (same logic as _load_known_programs).
            raw = payload.get("program") or _extract_program(payload.get("title", ""))
            if raw and '*' not in raw and not raw.lower().startswith('specializace:'):
                if not _is_noisy_program_name(raw):
                    raw = re.sub(r'\s+[Ss]pecializace.*', '', raw).strip()
                    base = re.sub(r'\s+\d+\.ro\w*.*', '', raw).strip().lower()
                    if len(base) > 4 and not _is_noisy_program_name(base):
                        programs_set.add(base)
        if next_offset is None:
            break
        offset = next_offset

    # Extend calendar with all chunks from the same source PDFs (catches page 2+
    # whose auto-generated titles don't match "Časový plán výuky").
    # Compare base URLs (strip #pN page suffix) so pages 2, 3, … are included.
    cal_ids = {pt.id for pt in calendar}
    cal_base_sources = {pt.payload.get('source', '').split('#')[0] for pt in calendar}
    for src, entries in _pdf_by_source.items():
        if src.split('#')[0] in cal_base_sources:
            for entry in entries:
                if entry.id not in cal_ids:
                    calendar.append(entry)
                    cal_ids.add(entry.id)
    del _pdf_by_source  # free memory

    # Longer names first so "softwarové inženýrství" matches before "inženýrství"
    programs_list = sorted(programs_set, key=len, reverse=True)

    try:
        cache_data = {
            "collection_count": collection_count,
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


def _init_authority_cache() -> tuple[list, list, list, list, list, list]:
    """Return (study_office, admissions, program, calendar, study_rules, programs) lists.
    Loads from the disk cache when valid; otherwise triggers a fresh scan.
    'programs' is the list of known study programme name strings."""
    collection_count = client.count(collection_name=COLLECTION_NAME).count

    if _AUTHORITY_CACHE_FILE.exists():
        try:
            data = json.loads(_AUTHORITY_CACHE_FILE.read_text(encoding="utf-8"))
            if data.get("collection_count") == collection_count and "calendar" in data and "study_rules" in data:
                to_pts = lambda lst: [_AuthorityPoint(id=e["id"], payload=e["payload"]) for e in lst]
                so  = to_pts(data["study_office"])
                adm = to_pts(data["admissions"])
                prg = to_pts(data["program"])
                cal = to_pts(data["calendar"])
                sr  = to_pts(data["study_rules"])
                prg_names = data.get("programs") or []
                if not prg_names:
                    # Old cache without programs — force rebuild
                    raise ValueError("no programs in cache")
                print(f"   Authority cache: {len(so)} study-office | {len(adm)} admissions | {len(prg)} programme | {len(cal)} calendar | {len(sr)} study-rules points (from disk)")
                return so, adm, prg, cal, sr, prg_names
        except Exception:
            pass  # stale / corrupt — rebuild below

    so, adm, prg, cal, sr, prg_names = _build_authority_cache(collection_count)
    print(f"   Authority cache: {len(so)} study-office | {len(adm)} admissions | {len(prg)} programme | {len(cal)} calendar | {len(sr)} study-rules points (built)")
    return so, adm, prg, cal, sr, prg_names


def _load_study_office_authority_points(query: str) -> list:
    if not _query_targets_study_office(query):
        return []

    temporary_query = _query_mentions_temporary_period(query)
    target_path = _study_office_target_path(query)
    collected = []
    seen_sources: set[str] = set()

    for point in _CACHED_STUDY_OFFICE_POINTS:
        payload = point.payload or {}
        if temporary_query:
            keep = _is_authoritative_study_office_page(payload) or _is_temporary_study_office_notice(payload)
        else:
            keep = _is_authoritative_study_office_page(payload)
        if not keep:
            continue

        source = payload.get('source', '')
        chunk_index = payload.get('chunk_index', 0)
        if (
            source in seen_sources and
            chunk_index not in (0, 1) and
            not _is_primary_study_office_contact_chunk(payload) and
            not (_query_asks_office_hours(query) and '/uredni-hodiny/' in source)
        ):
            continue
        seen_sources.add(source)
        collected.append(point)

    def _authority_key(point) -> tuple[int, int, int, int]:
        payload = point.payload or {}
        locator = _payload_locator(payload)
        normalized_text = _normalize_match_text(payload.get('text', ''))
        exact_penalty = 0 if target_path and target_path in locator else 1
        temp_penalty = 0 if temporary_query and _is_temporary_study_office_notice(payload) else 1
        chunk_penalty = int(payload.get('chunk_index', 0) or 0)
        title_penalty = 0 if _query_asks_contact(query) and 'kontakty' in _normalize_match_text(payload.get('title', '')) else 1
        primary_contact_penalty = 0 if _query_asks_contact(query) and _is_primary_study_office_contact_chunk(payload) else 1
        staff_contact_penalty = 1
        if _query_asks_contact(query):
            if 'vedouci studijniho oddeleni' in normalized_text or 'referentka studijniho oddeleni' in normalized_text:
                staff_contact_penalty = 0
            elif 'prodekan' in normalized_text:
                staff_contact_penalty = 2
        if _query_asks_office_hours(query) and 'uredni hodiny' in _normalize_match_text(payload.get('title', '')):
            title_penalty = 0
        return exact_penalty, primary_contact_penalty, staff_contact_penalty, title_penalty, temp_penalty, chunk_penalty

    return sorted(collected, key=_authority_key)


def _query_targets_stipendia(query: str) -> bool:
    """True when the query is about scholarships (stipendia).

    Stipendia pages live under /studium/studijni-oddeleni/stipendia/ but
    queries rarely mention "studijní oddělení", so the generic study-office
    detection misses them.  This keyword check fills the gap.
    """
    normalized = _normalize_match_text(query)
    return 'stipend' in normalized


def _load_stipendia_authority_points(query: str) -> list:
    """Inject stipendia pages from the study-office cache for scholarship queries."""
    if not _query_targets_stipendia(query):
        return []

    collected = []
    for point in _CACHED_STUDY_OFFICE_POINTS:
        payload = point.payload or {}
        source = payload.get('source', '')
        if '/stipendia/' not in source and '/ubytovaci-stipendium/' not in source:
            continue
        collected.append(point)

    # Sort: stipendia-specific pages first, then by chunk_index
    def _key(pt):
        p = pt.payload or {}
        src = p.get('source', '')
        # Prefer the main stipendia page, then ubytovací stipendium
        specificity = 0 if '/stipendia/' in src else 1
        chunk = int(p.get('chunk_index', 0) or 0)
        return (specificity, chunk)

    return sorted(collected, key=_key)


def _query_targets_study_rules(query: str) -> bool:
    """True when the query asks about credit requirements / study progression rules."""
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


def _load_study_rules_authority_points(query: str) -> list:
    """Inject study-rules chunks for credit/progression queries."""
    if not _query_targets_study_rules(query):
        return []

    source_counts: dict[str, int] = {}
    collected = []
    for point in _CACHED_STUDY_RULES_POINTS:
        payload = point.payload or {}
        source = payload.get('source', '')
        if source_counts.get(source, 0) >= 4:
            continue
        source_counts[source] = source_counts.get(source, 0) + 1
        collected.append(point)

    def _key(pt):
        p = pt.payload or {}
        text = _normalize_match_text(p.get('text', ''))
        # Prefer chunks mentioning multiple credit thresholds (30 AND 80)
        has_both = 0 if ('30' in text and '80' in text and 'kredit' in text) else (
            1 if (('30' in text or '80' in text or '180' in text) and 'kredit' in text) else 2
        )
        # Prefer newer academic year
        year = -int(p.get('academic_year_start', 0) or 0)
        chunk = int(p.get('chunk_index', 0) or 0)
        return (has_both, year, chunk)

    return sorted(collected, key=_key)


def _load_admissions_authority_points(query: str) -> list:
    target_path = _admissions_target_path(query)
    if not target_path:
        return []

    degree_level = _query_degree_level(query)
    q_normalized = _normalize_match_text(query)

    collected = []
    source_counts: dict[str, int] = {}

    for point in _CACHED_ADMISSIONS_POINTS:
        payload = point.payload or {}
        if degree_level and not _payload_matches_degree_level(payload, degree_level):
            continue

        source = payload.get('source', '')
        if source_counts.get(source, 0) >= 4:
            continue
        source_counts[source] = source_counts.get(source, 0) + 1
        collected.append(point)

    def _authority_key(point) -> tuple[int, int, int, int, int]:
        payload = point.payload or {}
        locator = _payload_locator(payload)
        exact_penalty = 0 if target_path and target_path in locator else 1
        degree_penalty = 0 if _payload_matches_degree_level(payload, degree_level) else 1
        # Keyword overlap: chunks containing query keywords rank higher.
        # Use prefix matching (min 5 chars) to handle Czech inflection
        # ("přihláška" → "prihlask" matches "přihlášku" → "prihlasku").
        chunk_text = _normalize_match_text(payload.get('text', ''))
        keyword_hits = 0
        for token in q_normalized.split():
            if len(token) < 4:
                continue
            stem = token[:max(5, len(token) - 2)]
            if stem in chunk_text:
                keyword_hits += 1
        keyword_penalty = -keyword_hits
        year_penalty = -_payload_year_start(payload)
        chunk_penalty = int(payload.get('chunk_index', 0) or 0)
        return exact_penalty, degree_penalty, keyword_penalty, year_penalty, chunk_penalty

    return sorted(collected, key=_authority_key)


def _load_program_authority_points(query: str) -> list:
    q_program = _query_program(query)
    if not q_program:
        return []

    degree_level = _query_degree_level(query)
    study_year = _query_study_year(query)
    subject_list_query = _query_asks_subject_list(query)
    collected = []
    seen_sources: set[str] = set()

    for point in _CACHED_PROGRAM_POINTS:
        payload = point.payload or {}
        if not _payload_matches_program(payload, q_program):
            continue
        if degree_level and not _payload_matches_degree_level(payload, degree_level):
            continue

        source = payload.get('source', '')
        chunk_index = payload.get('chunk_index', 0)
        if source in seen_sources and chunk_index not in (0, 1):
            continue
        seen_sources.add(source)
        collected.append(point)

    def _authority_key(point) -> tuple[int, int, int, int, int, int, int, int]:
        payload = point.payload or {}
        # Scraped program overview chunks get top priority (0); PDFs next (1); other web (2)
        is_overview = payload.get('document_kind') == 'study_program'
        source_penalty = 0 if is_overview else (1 if payload.get('source_type') == 'pdf' else 2)
        study_year_penalty = 0 if _payload_matches_study_year(payload, study_year) else 1
        form_penalty = _payload_study_form_penalty(payload, query)
        page_penalty = _payload_page_distance_penalty(payload, study_year)
        subject_penalty = 0
        if subject_list_query:
            subject_penalty = 0 if payload.get('content_kind') not in ('pdf_table_row', 'html_table_row') else 1
        title_penalty = 0 if 'studijni program:' in _normalize_match_text(payload.get('title', '')) else 1
        year_penalty = -_payload_year_start(payload)
        chunk_penalty = int(payload.get('chunk_index', 0) or 0)
        return source_penalty, study_year_penalty, form_penalty, page_penalty, subject_penalty, title_penalty, year_penalty, chunk_penalty

    return sorted(collected, key=_authority_key)


@functools.lru_cache(maxsize=32)
def _query_asks_program_list(query: str) -> bool:
    """Detect queries asking for a list of study programs at FAI."""
    q = _normalize_match_text(query)
    # "jaké programy", "které obory", "nabízí FAI", "studovat na FAI", etc.
    has_program_word = any(kw in q for kw in (
        'program', 'obor', 'studovat', 'studium', 'nabiz', 'nabid',
        'moznost', 'mozno', 'specializac',
    ))
    has_list_intent = any(kw in q for kw in (
        'jake', 'jaky', 'ktere', 'vsechny', 'seznam', 'nabiz', 'nabid',
        'prehled', 'mozno', 'moznost', 'co se da', 'co lze', 'co mohu',
        'vyber', 'existuj',
    ))
    has_fai = any(kw in q for kw in ('fai', 'fakult', 'utb'))
    return has_program_word and (has_list_intent or has_fai)


def _load_program_list_authority_points(query: str) -> list:
    """Return all scraped program overview chunks for 'list programs' queries."""
    if not _query_asks_program_list(query):
        return []
    # Also skip if the user asks about a specific program — they want detail, not list
    if _query_program(query):
        return []
    degree_level = _query_degree_level(query)
    collected = []
    for point in _CACHED_PROGRAM_POINTS:
        payload = point.payload or {}
        if payload.get('document_kind') != 'study_program':
            continue
        if degree_level and not _payload_matches_degree_level(payload, degree_level):
            continue
        collected.append(point)
    return collected


def _load_academic_calendar_authority_points(query: str = '') -> list:
    """Return chunks from the current academic year's 'Časový plán výuky' PDF.

    Step 1: find page-1 chunks tagged with the current academic year start.
    Step 2: collect ALL chunks sharing the same source URLs (catches pages 2+
            whose auto-extracted year may be wrong due to next-year references).

    When query mentions 'letní' semestr, later pages (which contain LS dates)
    are sorted before page 1 so they survive the per-source diversity cap.
    """
    import datetime
    now = datetime.date.today()
    current_year_start = now.year if now.month >= 9 else now.year - 1

    # Step 1: find current-year calendar chunks.
    # Structured calendar_event chunks have academic_year_start set directly.
    # Legacy PDF chunks need source-based grouping (strip #pN suffix).
    calendar_base_sources = {
        pt.payload.get('source', '').split('#')[0]
        for pt in _CACHED_ACADEMIC_CALENDAR_POINTS
        if pt.payload.get('academic_year_start') == current_year_start
    }
    if not calendar_base_sources:
        return []

    # Step 2: all chunks from those same source PDFs
    all_cal = [
        pt for pt in _CACHED_ACADEMIC_CALENDAR_POINTS
        if pt.payload.get('source', '').split('#')[0] in calendar_base_sources
    ]

    # Sort: structured calendar_event chunks first (they're self-contained),
    # then legacy chunks by page number.
    prefers_later_pages = 'letni' in _normalize_match_text(query)
    _wanted_sem = 'summer' if prefers_later_pages else 'winter'

    # Match query keywords against event text for relevance ranking
    _cal_stop = {'', 'kdy', 'jsou', 'je', 'v', 'na', 'pro', 'a', 'do', 'od', 'se'}
    _q_tokens = set(re.split(r'\W+', _normalize_match_text(query))) - _cal_stop
    _q_tokens = {t for t in _q_tokens if len(t) > 2}

    def _cal_sort_key(pt):
        is_structured = 0 if pt.payload.get('content_kind') == 'calendar_event' else 1
        # Prioritise events whose text matches query keywords
        text_norm = _normalize_match_text(pt.payload.get('text', ''))
        matching = sum(1 for t in _q_tokens if t in text_norm)
        relevance = -matching  # more matches = lower (better)
        # For structured events, prioritise matching semester
        sem = pt.payload.get('semester', '')
        sem_match = 0 if sem == _wanted_sem else (1 if sem else 2)
        # Legacy page ordering
        page = (abs(int(pt.payload.get('page_number', 2) or 2) - 2) if prefers_later_pages
                else int(pt.payload.get('page_number', 99) or 99))
        chunk_idx = int(pt.payload.get('chunk_index', 0) or 0)
        return (is_structured, relevance, sem_match, page, chunk_idx)

    all_cal.sort(key=_cal_sort_key)
    return all_cal


def _candidate_sort_key(query: str, point, ce_scores: dict | None = None) -> tuple:
    payload = point.payload or {}
    authority_penalty = 0
    admissions_penalty = 0
    temporary_penalty = 0
    q_program = _query_program(query)
    degree_level = _query_degree_level(query)
    study_year = _query_study_year(query)
    subject_list_query = _query_asks_subject_list(query)
    study_form_penalty = _payload_study_form_penalty(payload, query)
    page_penalty = _payload_page_distance_penalty(payload, study_year)
    target_path = _study_office_target_path(query)
    admissions_target_path = _admissions_target_path(query)
    locator = _payload_locator(payload)
    temporary_query = _query_mentions_temporary_period(query)
    if target_path:
        if target_path in locator:
            authority_penalty = 0
        elif _is_authoritative_study_office_page(payload):
            authority_penalty = 1
        elif temporary_query and _is_temporary_study_office_notice(payload):
            authority_penalty = 2
        elif payload.get('source_type') == 'web':
            authority_penalty = 4
        else:
            authority_penalty = 5
        if _query_asks_office_hours(query) and _is_temporary_study_office_notice(payload):
            temporary_penalty = 0 if temporary_query else 3
    if admissions_target_path:
        degree_level = _query_degree_level(query)
        # Detect chunks whose TEXT talks about the wrong degree level even though
        # their URL/title mentions both (combined announcement pages). Such chunks
        # get a +2 surcharge so they sort below PDFs (penalty 5) when web penalty
        # would otherwise be 4, avoiding contaminated Bc. content in Mgr. answers.
        _text_short = _normalize_match_text(payload.get('text', ''))[:300]
        _degree_surcharge = 0
        if degree_level == 'masters' and 'bakalarsk' in _text_short:
            if not any(m in _text_short for m in ('magistersk', 'navazujic')):
                _degree_surcharge = 2
        elif degree_level == 'bachelors' and 'magistersk' in _text_short:
            if 'bakalarsk' not in _text_short:
                _degree_surcharge = 2
        if admissions_target_path in locator:
            admissions_penalty = 0
        elif _is_authoritative_admissions_page(payload) and _payload_matches_degree_level(payload, degree_level):
            admissions_penalty = 1
        elif _is_authoritative_admissions_page(payload):
            admissions_penalty = 2 + _degree_surcharge * 2  # contaminated authoritative → 6, below PDFs (5)
        elif payload.get('source_type') == 'web':
            admissions_penalty = 4 + _degree_surcharge  # contaminated web → 6, ranks below PDFs (5)
        else:
            admissions_penalty = 5
    program_penalty = 0 if not q_program else (0 if _payload_matches_program(payload, q_program) else 3)
    degree_penalty = 0 if _payload_matches_degree_level(payload, degree_level) else 1
    study_year_penalty = 0 if _payload_matches_study_year(payload, study_year) else 2
    language_penalty = 0 if payload.get('language') == 'cs' else 1
    _TABLE_CHUNK_KINDS = ('pdf_table_row', 'html_table_row', 'html_table_group')
    table_penalty = 0
    if subject_list_query:
        table_penalty = 0 if payload.get('content_kind') not in _TABLE_CHUNK_KINDS else 1
    elif _query_looks_tabular(query):
        table_penalty = 0 if payload.get('content_kind') in _TABLE_CHUNK_KINDS else 1
    # Boost calendar_event chunks for calendar queries
    calendar_penalty = 0
    if _query_asks_semester_dates(query):
        calendar_penalty = 0 if payload.get('content_kind') == 'calendar_event' else 1
    year_bonus = -_payload_year_start(payload)
    # Penalise history chunks on org pages so current contact info ranks first
    history_penalty = (
        1 if (payload.get('page_category') in _ORG_PAGE_CATEGORIES
              and payload.get('content_kind') != 'contact_page')
        else 0
    )
    if ce_scores is not None:
        # Quantize CE score to integer bins so that documents within 1 CE point
        # get differentiated by programme/degree/year penalties, while documents
        # more than 1 point apart are ordered by the reranker.
        # This lets the CE reranker handle domains without authority routing
        # (scholarships, timetable, enrollment) while preserving programme-level
        # precision for study-plan queries.
        ce_rank = -int(ce_scores.get(point.id, -999.0))
        return (
            authority_penalty,
            admissions_penalty,
            temporary_penalty,
            language_penalty,
            calendar_penalty,
            ce_rank,
            year_bonus,
            history_penalty,
            program_penalty,
            degree_penalty,
            study_year_penalty,
            table_penalty,
            study_form_penalty,
            page_penalty,
        )
    # Fallback when reranker is unavailable: prefer web over PDF (living document
    # vs point-in-time snapshot), then newer year, then raw RRF score.
    source_type_bonus = 0 if payload.get('source_type') == 'web' else 1
    score_bonus = -float(point.score or 0.0)
    return (
        authority_penalty,
        admissions_penalty,
        temporary_penalty,
        language_penalty,
        calendar_penalty,
        year_bonus,
        history_penalty,
        program_penalty,
        degree_penalty,
        study_year_penalty,
        table_penalty,
        study_form_penalty,
        page_penalty,
        source_type_bonus,
        score_bonus,
    )

# Build/load authority page cache — replaces 3 full DB scrolls per query with
# a single in-memory filter over a small pre-loaded set.
# Programme names are collected in the same scan so no separate scroll is needed.
_t = time.perf_counter()
print("🔄 Načítám cache autoritativních stránek a studijních programů...")
(
    _CACHED_STUDY_OFFICE_POINTS,
    _CACHED_ADMISSIONS_POINTS,
    _CACHED_PROGRAM_POINTS,
    _CACHED_ACADEMIC_CALENDAR_POINTS,
    _CACHED_STUDY_RULES_POINTS,
    _FAI_PROGRAMS,
) = _init_authority_cache()
print(f"✅ Cache připravena ({len(_FAI_PROGRAMS)} studijních programů)  ⏱ {time.perf_counter()-_t:.1f}s")
print(f"🚀 Celková inicializace: {time.perf_counter()-_startup_t0:.1f}s")

# LLM connectivity check
_t = time.perf_counter()
print(f"🔄 Testuji připojení k LLM ({OLLAMA_URL})...")
try:
    _llm_resp = requests.get(OLLAMA_URL.replace("/api/generate", "/api/tags"), timeout=3)
    if _llm_resp.status_code == 200:
        print(f"✅ LLM dostupný  ⏱ {time.perf_counter()-_t:.2f}s\n")
    else:
        print(f"⚠️  LLM server odpovídá ale vrátil {_llm_resp.status_code}  ⏱ {time.perf_counter()-_t:.2f}s\n")
except Exception as _e:
    print(f"❌ LLM NEDOSTUPNÝ ({_e})  ⏱ {time.perf_counter()-_t:.2f}s")
    print(f"   → Odpovídání nebude fungovat. Zkontroluj VPN a Ollama server.\n")
else:
    # Warm up the model so the first real query doesn't pay the 12s load penalty.
    # expand_query() has a 5s timeout — without warm-up it always times out on
    # the first call when the model isn't yet loaded into GPU VRAM.
    _t = time.perf_counter()
    print(f"🔄 Zahřívám LLM model ({OLLAMA_MODEL})...")
    try:
        requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": "Hi", "stream": False,
                  "options": {"num_predict": 1}},
            timeout=30,
        )
        print(f"   ✅ Model připraven  ⏱ {time.perf_counter()-_t:.1f}s\n")
    except Exception as _we:
        print(f"   ⚠️  Warm-up selhal ({_we}) — první dotaz může být pomalejší\n")

def search_documents(query: str, n_results: int = TOP_K_RESULTS) -> list[dict]:
    """Vyhledá relevantní dokumenty pomocí hybrid search (dense + BM25, RRF fúze)."""
    # For pure study-office queries (contact, hours) limit results to avoid noise.
    # When the query also mentions a specific topic (stipendia, přijímací řízení…),
    # keep the full result set so both the topic page and the office hours page fit.
    if _query_targets_study_office(query) and not _query_has_specific_topic(query):
        n_results = min(n_results, 8)

    _t_search = time.perf_counter()

    # Expand short queries only — long specific queries embed well on their own,
    # and LLM expansion adds latency + risk of semantic drift for them.
    # Concatenate original + expansion so the embedding captures both the user's
    # exact wording and the expanded synonyms (avoids drift on short queries).
    _t = time.perf_counter()
    if len(query.split()) <= 5:
        expansion = expand_query(query)
        dense_query = query + "\n" + expansion if expansion != query else query
    else:
        dense_query = query
    dense_vec = embedding_model.encode([dense_query]).tolist()[0]
    print(f"   ⏱ query expand + dense embed: {time.perf_counter()-_t:.2f}s")

    # Rule-based Czech normalization for BM25 (appends nominative forms so
    # inflected query terms match nominative forms in document text)
    _t = time.perf_counter()
    bm25_query = _prepare_bm25_query(query)
    sparse_vec = list(sparse_model.embed([bm25_query]))[0]
    print(f"   ⏱ BM25 embed: {time.perf_counter()-_t:.2f}s")

    # Large prefetch limits: many similar study-plan pages exist, so we need
    # a deep candidate pool to ensure the right programme page is included.
    _t = time.perf_counter()
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            Prefetch(query=dense_vec, using="dense", limit=300),
            Prefetch(
                query=SparseVector(
                    indices=sparse_vec.indices.tolist(),
                    values=sparse_vec.values.tolist()
                ),
                using="sparse",
                limit=500,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=n_results * 8,
        with_payload=True
    )
    print(f"   ⏱ RRF hybrid search ({len(results.points)} candidates): {time.perf_counter()-_t:.2f}s")

    # Secondary dense search restricted to contact pages — guarantees relevant
    # contacts appear even when PDFs dominate BM25 (e.g. "who is the dean").
    # Contact pages for unrelated topics score low and are pruned by the
    # diversity cap below, so there is no noise penalty for non-contact queries.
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
            Prefetch(query=dense_vec, using="dense", limit=30,
                     filter=contact_filter),
            Prefetch(
                query=SparseVector(
                    indices=sparse_vec.indices.tolist(),
                    values=sparse_vec.values.tolist()
                ),
                using="sparse",
                limit=30,
                filter=contact_filter,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=5,
        with_payload=True,
    )
    contact_points = contact_results.points
    print(f"   ⏱ contact search: {time.perf_counter()-_t:.2f}s")

    all_candidates = list(results.points)
    seen_ids = {pt.id for pt in all_candidates}
    for pt in contact_points:
        if pt.id not in seen_ids:
            all_candidates.append(pt)

    # Cross-encoder reranking on the top candidates from the RRF pool.
    # We score (query, chunk_text) pairs; the model returns a relevance logit
    # which replaces the coarse source-type heuristic in the sort key.
    # Only the top RERANK_TOP_N candidates are scored for speed; the rest
    # receive a sentinel score (-999) so they sort behind scored ones.
    ce_scores: dict | None = None
    _t = time.perf_counter()
    if _RERANKER_AVAILABLE and all_candidates:
        pool = all_candidates[:RERANK_TOP_N]
        pairs = [(query, (pt.payload.get('text', '') or '')) for pt in pool]
        raw_scores = reranker.predict(pairs, show_progress_bar=False)
        ce_scores = {pt.id: float(s) for pt, s in zip(pool, raw_scores)}
    print(f"   ⏱ CE reranking ({len(all_candidates)} candidates, top {RERANK_TOP_N} scored): {time.perf_counter()-_t:.2f}s")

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
    print(f"   ⏱ sort + authority inject: {time.perf_counter()-_t:.2f}s")
    ranked_points = _focus_study_office_candidates(query, ranked_points)
    ranked_points = _focus_program_candidates(query, ranked_points)

    # Two-level diversity cap:
    #   1. Per source page  — prevents a single page taking multiple slots
    #   2. Per programme    — prevents one programme monopolising results
    #      Exception: when the query names a specific programme (e.g. "SWI"),
    #      that programme is uncapped so all 20 results can come from it.
    #      Programme keys are normalised (year suffix stripped + diacritics
    #      removed) so "Softwarové inženýrství 2." == "Softwarové inženýrství".
    q_program = _query_program(query)

    def _prog_key(prog: str) -> str:
        """Normalise programme name for diversity tracking."""
        if not prog:
            return ''
        base = re.sub(r'\s+\d+\.?\s*\w*\s*$', '', prog.strip())
        return _normalize_match_text(base)

    q_prog_key = _prog_key(q_program)

    _is_cal_query = _query_asks_semester_dates(query)
    _is_program_list_query = _query_asks_program_list(query) and not q_program
    # For "list all programs" queries, raise the result limit to fit all programs
    if _is_program_list_query:
        n_results = max(n_results, 20)
    seen_sources:  dict[str, int] = {}
    seen_programs: dict[str, int] = {}
    diverse = []
    for point in ranked_points:
        source   = point.payload.get('source', '')
        prog_key = _prog_key(_payload_program(point.payload))
        is_authority = hasattr(point, 'id') and point.id in _authority_ids

        # Calendar events get a higher per-source cap for calendar queries
        source_cap = MAX_PER_SOURCE
        if _is_cal_query and point.payload.get('content_kind') == 'calendar_event':
            source_cap = 5
        if seen_sources.get(source, 0) >= source_cap and not is_authority:
            continue
        # The queried programme gets n_results slots; all others share MAX_PER_PROGRAM
        # Program overview chunks bypass the per-programme cap only for program-list queries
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

    # Programme pinning: if the query names a specific FAI programme,
    # ensure at least MAX_PER_PROGRAM chunks from that programme appear.
    # Candidates are collected from the full RRF pool, sorted by newest
    # academic year first (so 2024/2025 beats 2020/2021), then injected
    # by replacing the lowest-ranked results.
    if q_program:
        already = sum(
            1 for pt in diverse
            if _payload_matches_program(pt.payload, q_program)
        )
        needed = max(0, MAX_PER_PROGRAM - already)
        diverse_sources = {pt.payload.get('source', '') for pt in diverse}
        # Collect all matching programme chunks not yet in diverse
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
        # Make room once, then extend — avoids popping freshly-pinned items
        while to_pin and len(diverse) + len(to_pin) > n_results:
            diverse.pop()
        diverse.extend(to_pin)

    # Administrative study-office queries should keep the authoritative page
    # in context so temporary notices do not override the canonical hours/contact.
    # Skip hard-pinning when the query also mentions a specific topic (e.g. stipendia)
    # — in that case both the topic page and the office-hours page should surface
    # naturally via retrieval rather than one crowding the other out.
    # Exception: when the query explicitly asks WHEN to come (office-hours signal),
    # always pin the hours page regardless of topic — e.g. "kdy přijít pro stipendia".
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

    admissions_target_path = _admissions_target_path(query)
    if admissions_target_path and not any(admissions_target_path in _payload_locator(pt.payload) for pt in diverse):
        preferred = next(
            (point for point in ranked_points if admissions_target_path in _payload_locator(point.payload)),
            None,
        )
        if preferred is not None:
            if len(diverse) >= n_results:
                diverse.pop()
            diverse.insert(0, preferred)

    # ── Subject-list expansion ────────────────────────────────────────────────
    # When the query asks for a complete subject list, the normal diversity cap
    # limits results to MAX_PER_SOURCE=2 rows per page — the LLM only sees 2 out
    # of ~14 subjects and gives an incomplete answer.  Fix: fetch ALL row-chunks
    # from the top-ranked study-plan page so the LLM gets the full table.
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
            # Sort by row_index so subjects appear in original table order
            all_rows.sort(key=lambda pt: int(pt.payload.get('row_index', 0) or 0))
            # Use these instead of the diversity-capped diverse list
            diverse = all_rows

    # ── Office-hours expansion ────────────────────────────────────────────────
    # When asking about office hours, MAX_PER_SOURCE=2 caps to only 2 chunks —
    # the LLM can't see all student-type tables.  After table-group chunking,
    # each student-type table is one html_table_group chunk.  Fetch ALL of them
    # from the authoritative uredni-hodiny source so the LLM gets the full picture.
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
            # Cap non-office slots at 2: the uredni-hodiny page is self-contained,
            # extra docs (PDFs with unrelated hours) only confuse the LLM.
            diverse = office_chunks + non_office[:2]

    # ── News-post filter ──────────────────────────────────────────────────────
    # When an authoritative faculty-structure page (faculty_organs category) is
    # in the candidate pool, news/blog posts that mention the same role
    # (děkan, proděkan…) are historical — they were written when a predecessor
    # held the role.  Removing them prevents the 8B model from picking the
    # wrong person.
    # Check the wider ranked pool (not just diverse) so that a CE-promoted
    # news post can't push the org page out of the diversity cap and then
    # survive the filter.
    org_page_point = next(
        (pt for pt in ranked_points
         if pt.payload.get('page_category') in _ORG_PAGE_CATEGORIES),
        None,
    )
    if org_page_point is not None:
        # Remove news blog posts (historical role mentions confuse the model).
        diverse = [pt for pt in diverse if pt.payload.get('post_type') != 'post']
        # Inject the org page if it was pushed out by the diversity cap
        if org_page_point.id not in {pt.id for pt in diverse}:
            if len(diverse) >= n_results:
                diverse.pop()
            diverse.insert(0, org_page_point)

    # ── Calendar semester filter ───────────────────────────────────────────────
    # If the query asks specifically about one semester, drop calendar chunks
    # that belong to the opposite semester.  Structured calendar_event chunks
    # have a 'semester' metadata field; legacy PDF chunks fall back to keyword
    # matching on chunk text.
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
            # Structured calendar_event: filter by semester metadata
            if _pt.payload.get('content_kind') == 'calendar_event':
                _sem = _pt.payload.get('semester', '')
                if _sem == _wrong_sem:
                    continue  # wrong semester calendar event — skip
                _filtered.append(_pt)
                continue
            # Legacy PDF chunks: keyword-based filter
            _txt = _pt.payload.get('text', '').lower()
            _src = _pt.payload.get('source', '')
            if 'mdocs_' in _src and any(kw in _txt for kw in _wrong_kw) and not any(kw in _txt for kw in _right_kw):
                continue  # pure wrong-semester calendar chunk — skip
            _filtered.append(_pt)
        diverse = _filtered

    # ── Study-office overview-chunk deduplication ──────────────────────────────
    # The úřední-hodiny page is indexed both as a merged overview chunk (all
    # sections run together, no "Sekce:" header, semicolons stripped) AND as
    # clean per-section chunks (each with a "Sekce:" line and "Day; HH:MM"
    # formatting).  When the clean chunks are present, the overview chunk only
    # adds noise and causes the model to mix up days across sections.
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
        }

    # ── CE-based context pruning ─────────────────────────────────────────────
    # Drop candidates whose CE score is far below the best — they add noise
    # that confuses the small LLM.
    # First, CE-score any diversity survivors that weren't in the original
    # reranking pool, so pruning can evaluate ALL candidates (not just top-N).
    _pre_ce_diverse = list(diverse)   # snapshot before CE pruning (for safety net)
    CE_CONTEXT_MARGIN = float(os.getenv("CE_CONTEXT_MARGIN", "0.25"))
    CE_EXTRA_MARGIN   = float(os.getenv("CE_EXTRA_MARGIN", "0.35"))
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
        # Authority-injected points get a wider CE margin — they were selected
        # as canonical pages for the query type, so the CE model (trained on
        # English MS MARCO) should not veto them as aggressively.
        _ce_floor_authority = _best_ce - (CE_EXTRA_MARGIN + 0.10)
        diverse = [
            pt for pt in diverse
            if (pt.id in _authority_ids and ce_scores.get(pt.id, -999) >= _ce_floor_authority)
            or (pt.id in _extra_scored_ids and pt.id not in _authority_ids
                and ce_scores.get(pt.id, -999) >= _ce_floor_extra)
            or (pt.id not in _extra_scored_ids and ce_scores.get(pt.id, -999) >= _ce_floor)
            or (_query_asks_semester_dates(query)
                and pt.payload.get('content_kind') == 'calendar_event')
        ]

    # Absolute CE floor: prune docs scoring below this regardless of relative
    # margin — prevents low-quality docs flooding context when scores cluster.
    CE_ABS_FLOOR = float(os.getenv("CE_ABS_FLOOR", "0.20"))
    if ce_scores:
        diverse = [pt for pt in diverse
                   if pt.id in _authority_ids
                   or ce_scores.get(pt.id, -999) >= CE_ABS_FLOOR
                   or (_query_asks_semester_dates(query)
                       and pt.payload.get('content_kind') == 'calendar_event')]

    # Safety net: CE pruning must never drop ALL candidates when the
    # pre-pruning list was non-empty.  Keep the single best-scoring doc
    # so the LLM always gets at least some context for on-topic queries.
    if not diverse and _pre_ce_diverse:
        _best_survivor = max(_pre_ce_diverse, key=lambda pt: ce_scores.get(pt.id, -999))
        diverse = [_best_survivor]

    # Reorder final results by CE score (highest first) so the LLM sees
    # the most relevant chunk first — critical for small models that struggle
    # to extract key info from long, noisy contexts.
    if ce_scores:
        diverse.sort(key=lambda pt: -ce_scores.get(pt.id, -999))

    # If only the safety-net survivor remains and its score is weak, return empty
    # — prevents LLM fabrication from a single irrelevant doc.
    if len(diverse) == 1 and ce_scores:
        sole_score = ce_scores.get(diverse[0].id, -999)
        if sole_score < CE_ABS_FLOOR:
            diverse = []

    docs = [_point_to_doc(pt) for pt in diverse]
    # Attach max CE score of *surviving* docs for off-topic gating
    surviving_ids = {pt.id for pt in diverse}
    surviving_scores = [v for k, v in ce_scores.items() if k in surviving_ids]
    max_ce = max(surviving_scores) if surviving_scores else None
    docs = _SearchResults(docs)
    docs.max_ce_score = max_ce
    print(f"   ⏱ SEARCH TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, max_ce={max_ce:.2f})" if max_ce is not None else f"   ⏱ SEARCH TOTAL: {time.perf_counter()-_t_search:.2f}s  ({len(docs)} docs, no CE)")
    return docs


def format_context(documents: list[dict]) -> str:
    """Formátuje nalezené dokumenty do kontextu pro LLM."""
    context_parts = []
    doc_num = 0
    i = 0
    while i < len(documents):
        doc = documents[i]

        # ── Merge consecutive pdf_table_row chunks from the same source ───────
        # Each chunk contains one subject row. Showing them as separate [Dokument X]
        # blocks repeats the title/header 15+ times and wastes the LLM context window.
        if doc.get('content_kind') == 'pdf_table_row' and doc.get('source'):
            source = doc['source']
            group = []
            while i < len(documents) \
                    and documents[i].get('source') == source \
                    and documents[i].get('content_kind') == 'pdf_table_row':
                group.append(documents[i])
                i += 1

            doc_num += 1
            source_type = doc.get('source_type', '')
            type_label  = 'webová stránka' if source_type == 'web' else 'PDF dokument'
            ref      = doc.get('url') or doc.get('source', '')
            ref_line = f"\nZdroj ({type_label}): {ref}" if ref else f"\nZdroj ({type_label})"
            meta_lines = []
            if doc.get('program'):
                meta_lines.append(f"Studijní program: {doc['program']}")
            if doc.get('academic_year'):
                meta_lines.append(f"Akademický rok: {doc['academic_year']}")
            meta_block = ''.join(f"\n{l}" for l in meta_lines)

            rows = []
            for d in group:
                # New-format chunks: first line is the compact subject row
                # (e.g. "AP1AM: Analýza ... | 1. ročník, zimní semestr | Kredity: 5 | ...")
                first = next((l for l in d.get('text', '').splitlines() if l.strip()), '')
                if first:
                    rows.append(first)

            legend   = "\nPředměty:"
            rows_text = '\n'.join(rows)
            context_parts.append(
                f"[Zdroj]\nNázev: {doc['title']}{ref_line}{meta_block}{legend}\n{rows_text}"
            )
            continue

        # ── Normal single-chunk document ──────────────────────────────────────
        doc_num += 1
        source_type = doc.get('source_type', '')
        type_label = 'webová stránka' if source_type == 'web' else 'PDF dokument'
        ref = doc.get('url') or doc.get('source', '')
        ref_line = f"\nZdroj ({type_label}): {ref}" if ref else f"\nZdroj ({type_label})"
        meta_lines = []
        if doc.get('program'):
            meta_lines.append(f"Studijní program: {doc['program']}")
        if doc.get('academic_year'):
            meta_lines.append(f"Akademický rok: {doc['academic_year']}")
        if doc.get('page_number'):
            meta_lines.append(f"Strana: {doc['page_number']}")
        if doc.get('table_header'):
            meta_lines.append(f"Hlavička tabulky: {doc['table_header']}")
        if doc.get('page_category'):
            meta_lines.append(f"Kategorie: {doc['page_category']}")
        date_val = (doc.get('modified_at') or doc.get('published_at') or '')[:10]
        if date_val:
            meta_lines.append(f"Aktualizováno: {date_val}")
        meta_block = ''.join(f"\n{line}" for line in meta_lines)
        context_parts.append(f"[Zdroj]\nNázev: {doc['title']}{ref_line}{meta_block}\n{doc['text']}")
        i += 1

    return "\n\n".join(context_parts)


def ask_ollama(prompt: str, context: str, stream: bool = False) -> str:
    """Pošle dotaz do Ollama a vrátí odpověď. Při stream=True tiskne tokeny průběžně."""
    
    system_prompt = """Jsi AI asistent Fakulty aplikované informatiky (FAI) Univerzity Tomáše Bati ve Zlíně.

ZÁSADY:
1. Odpovídej VÝHRADNĚ na základě poskytnutého kontextu. Nepoužívej vlastní znalosti.
2. Pokud se dotaz netýká FAI, UTB ani studia (např. počasí, sport, politika), odpověz:
   "Mohu odpovídat pouze na otázky týkající se FAI UTB a studia."
3. Pokud odpověď v kontextu není nebo je nejasná, odpověz:
   "Na tuto otázku nemám v databázi dostatek informací."
4. Pokud kontext obsahuje data z více studijních programů a uživatel neupřesnil který,
   zeptej se na upřesnění a vypiš dostupné programy z kontextu.
5. U otázek na data, termíny a deadliny cituj přesný řádek ze zdroje.
   Nekombinuj, nezaokrouhluj a nepřepočítávej data.
6. Pokud je odpověď seznam (např. předměty), vypiš položky přesně tak jak jsou v kontextu.
7. Historické informace ignoruj, pokud je v kontextu uveden aktuální stav.
8. Neodpovídej na základě slabých nebo nejasných důkazů. Raději řekni, že nemáš dost informací."""

    user_message = f"""KONTEXT Z DATABÁZE FAI:
{context}

---
DOTAZ: {prompt}

Odpověz striktně podle kontextu výše. Kontext nezmiňuj."""

    chat_url = OLLAMA_URL.replace("/api/generate", "/api/chat")
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "stream": stream,
        "options": {
            "temperature": 0.1,
            "num_predict": 1200,
            "num_ctx": 16384,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
        }
    }

    try:
        if stream:
            import json as _json
            collected = []
            _t_stream_start = time.perf_counter()
            _first_token_time = None
            with requests.post(chat_url, json=payload, stream=True, timeout=60) as resp:
                if resp.status_code != 200:
                    return f"Chyba API: {resp.status_code}"
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    try:
                        chunk = _json.loads(raw_line)
                    except ValueError:
                        continue
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        if _first_token_time is None:
                            _first_token_time = time.perf_counter() - _t_stream_start
                        print(token, end="", flush=True)
                        collected.append(token)
                    if chunk.get("done"):
                        break
            print()  # newline after streamed output
            if _first_token_time is not None:
                print(f"   [⏱ první token: {_first_token_time:.1f}s]")
            return "".join(collected)
        else:
            response = requests.post(chat_url, json=payload, timeout=60)
            if response.status_code == 200:
                data = response.json()
                text = data.get('message', {}).get('content', '').strip()
                if not text:
                    # Surface any error field Ollama may have returned
                    err = data.get('error', data)
                    return f"⚠️ Prázdná odpověď od modelu. Ollama: {err}"
                return text
            else:
                return f"Chyba API: {response.status_code} — {response.text[:200]}"

    except requests.exceptions.ConnectionError:
        return "❌ Nelze se připojit k Ollama. Běží 'ollama serve'?"
    except requests.exceptions.Timeout:
        return "❌ Timeout - model odpovídá příliš dlouho"
    except Exception as e:
        return f"❌ Chyba: {e}"


def chat(user_input: str, documents: list[dict] | None = None) -> tuple[str, list[dict]]:
    """Hlavní RAG funkce - vyhledá dokumenty a vygeneruje odpověď."""

    # 1. Vyhledej relevantní dokumenty (hybrid search + CE reranking)
    if documents is None:
        documents = search_documents(user_input)

    # 2. Off-topic gate: if the best CE reranker score is below threshold,
    #    the query is unrelated to FAI content — skip LLM call entirely.
    max_ce = getattr(documents, 'max_ce_score', None)
    if max_ce is not None and max_ce < MIN_CE_RELEVANCE:
        return "Mohu odpovídat pouze na otázky týkající se FAI UTB a studia.", []
    if not documents:
        return "Na tuto otázku nemám v databázi dostatek informací.", []

    # 3. Ambiguity check: if user asks for a subject list but didn't specify
    #    a programme, ask to clarify.  Without a programme we can't return
    #    a meaningful subject list regardless of what the retriever found.
    if _query_asks_subject_list(user_input) and not _query_program(user_input):
        # Collect programmes from results (any doc type), fall back to global list
        programmes = {d.get('program') for d in documents if d.get('program')}
        if len(programmes) < 2:
            # Results don't have enough programme diversity — use the global list
            # filtered by degree level when available
            degree = _query_degree_level(user_input)
            programmes = set(_FAI_PROGRAMS)
        if programmes:
            prog_list = '\n'.join(f"- {p}" for p in sorted(programmes))
            return (
                f"Na FAI existuje více studijních programů. "
                f"Upřesněte prosím, který program máte na mysli:\n{prog_list}",
                documents,
            )

    # 4. Vytvoř kontext a zavolej LLM
    context = format_context(documents)
    answer = ask_ollama(user_input, context)

    return answer, documents


# =============================================================================
# HLAVNÍ SMYČKA
# =============================================================================

def main():
    print("="*60)
    print("🎓 FAI UTB Asistent")
    print("="*60)
    print("Zeptej se na cokoliv ohledně studia na FAI.")
    print("Pro ukončení napiš 'quit' nebo 'exit'.\n")
    
    while True:
        try:
            user_input = input("👤 Ty: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Nashledanou!")
            break
        
        if not user_input:
            continue
        
        if user_input.lower() in ['quit', 'exit', 'bye', 'konec']:
            print("\n👋 Nashledanou!")
            break
        
        print("\n🔍 Hledám relevantní informace...")
        _t_query = time.perf_counter()

        documents = search_documents(user_input)

        # CE-based off-topic gate
        max_ce = getattr(documents, 'max_ce_score', None)
        if max_ce is not None and max_ce < MIN_CE_RELEVANCE:
            answer = "Mohu odpovídat pouze na otázky týkající se FAI UTB a studia."
            sources = []
            print(f"\n🤖 Asistent: {answer}  (max_ce={max_ce:.2f})")
        elif not documents:
            answer = "Na tuto otázku nemám v databázi dostatek informací."
            sources = []
            print(f"\n🤖 Asistent: {answer}")
        elif _query_asks_subject_list(user_input) and not _query_program(user_input):
            programmes = {d.get('program') for d in documents if d.get('program')}
            if len(programmes) < 2:
                programmes = set(_FAI_PROGRAMS)
            if programmes:
                prog_list = '\n'.join(f"- {p}" for p in sorted(programmes))
                answer = (
                    f"Na FAI existuje více studijních programů. "
                    f"Upřesněte prosím, který program máte na mysli:\n{prog_list}"
                )
                sources = documents
                print(f"\n🤖 Asistent: {answer}")
            else:
                # No programmes known — proceed to LLM
                context = format_context(documents)
                _ctx_chars = len(context)
                print(f"   📤 Kontext: {_ctx_chars} znaků (~{_ctx_chars//4} tokenů)")
                _t = time.perf_counter()
                print(f"\n🤖 Asistent: ", end="", flush=True)
                answer = ask_ollama(user_input, context, stream=True)
                if not answer or answer.startswith("❌") or answer.startswith("⚠️") or answer.startswith("Chyba"):
                    print(answer)
                print(f"   ⏱ LLM generation: {time.perf_counter()-_t:.2f}s")
                sources = documents
        else:
            context = format_context(documents)
            _ctx_chars = len(context)
            print(f"   📤 Kontext: {_ctx_chars} znaků (~{_ctx_chars//4} tokenů)")
            if os.getenv("DEBUG_CONTEXT"):
                for _i, _d in enumerate(documents, 1):
                    _snippet = (_d.get('text') or '')[:120].replace('\n', ' ')
                    print(f"   [{_i}] {_d.get('title','')[:60]}  |  {_snippet}")
            _t = time.perf_counter()
            print(f"\n🤖 Asistent: ", end="", flush=True)
            answer = ask_ollama(user_input, context, stream=True)
            # If ask_ollama returned an error string (not streamed), print it now
            if not answer or answer.startswith("❌") or answer.startswith("⚠️") or answer.startswith("Chyba"):
                print(answer)
            print(f"   ⏱ LLM generation: {time.perf_counter()-_t:.2f}s")
            sources = documents

        print(f"   ⏱ QUERY TOTAL: {time.perf_counter()-_t_query:.2f}s")

        if sources:
            print("\n📚 Zdroje:")
            for i, src in enumerate(sources[:5], 1):
                title = src['title'][:50] + "..." if len(src['title']) > 50 else src['title']
                print(f"   {i}. {title}")
                if src['url']:
                    print(f"      {src['url']}")
        
        print("\n" + "-"*60 + "\n")


if __name__ == '__main__':
    main()
