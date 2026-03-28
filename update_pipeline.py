#!/usr/bin/env python3
"""
Qdrant RAG pipeline pro FAI UTB s inkrementálními aktualizacemi.

Při každém novém ES exportu zpracuje POUZE změněné dokumenty.
Hybrid search: dense vektory (MPNET) + sparse vektory (BM25).

Použití:
    python update_pipeline.py                        # inkrementální update
    python update_pipeline.py --reset                # přebuduj celou DB
    python update_pipeline.py --content novy.json    # jiný zdrojový soubor

Požadavky:
    pip install qdrant-client[fastembed] sentence-transformers tqdm pdfplumber
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import unicodedata
from multiprocessing import Pool, cpu_count
import uuid

# Fix Windows console encoding for emoji/Unicode output
if sys.platform == "win32" and sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse, unquote

# Load .env file if present (python-dotenv not required — manual parse)
_env_path = Path(__file__).parent / '.env'
if _env_path.exists():
    for _line in _env_path.read_text(encoding='utf-8').splitlines():
        _line = _line.strip()
        if _line and not _line.startswith('#') and '=' in _line:
            _k, _v = _line.split('=', 1)
            os.environ.setdefault(_k.strip(), _v.strip())

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance, FusionQuery, Fusion,
        PointIdsList, PointStruct,
        Prefetch, SparseIndexParams,
        SparseVector, SparseVectorParams,
        VectorParams,
    )
except ImportError:
    print("❌ qdrant-client není nainstalován!")
    print("   pip install qdrant-client[fastembed]")
    sys.exit(1)

try:
    from fastembed import SparseTextEmbedding
except ImportError:
    print("❌ fastembed není nainstalován!")
    print("   pip install qdrant-client[fastembed]")
    sys.exit(1)

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("❌ sentence-transformers není nainstalován!")
    sys.exit(1)

try:
    import torch
except ImportError:
    torch = None

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False
    print("⚠️  pdfplumber není nainstalován, PDF nebudou zpracována")
    print("   pip install pdfplumber")

# Suppress noisy pdfminer color-space warnings (non-fatal rendering artefacts)
import logging
logging.getLogger("pdfminer").setLevel(logging.ERROR)


# =============================================================================
# KONFIGURACE
# =============================================================================

QDRANT_DB_PATH = "qdrant_database"
COLLECTION_NAME = "fai_utb"
DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
DENSE_SIZE = 768
SPARSE_MODEL = "Qdrant/bm25"

CHUNK_SIZE = 200
CHUNK_OVERLAP = 20
BATCH_SIZE = 256
TABLE_GROUP_MAX_ROWS = 15  # HTML tables with ≤ this many rows get one group chunk instead of per-row chunks

MIN_CONTENT_LENGTH = 100
CHUNK_SCHEMA_VERSION = 2
PDF_CACHE_VERSION = 3

INDEXABLE_WEB_POST_TYPES = {
    "page",
    "post",
    "contacts",
    "mdocs-posts",
}


# =============================================================================
# POMOCNÉ FUNKCE
# =============================================================================

def select_embedding_device() -> tuple[str, str]:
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


EMBEDDING_DEVICE, EMBEDDING_DEVICE_REASON = select_embedding_device()


def hash_text(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def hash_payload(value) -> str:
    serialized = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.md5(serialized.encode('utf-8')).hexdigest()


def stable_uuid(string_id: str) -> str:
    """Deterministické UUID z řetězcového ID — stabilní přes všechny běhy."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, string_id))


# =============================================================================
# ČIŠTĚNÍ TEXTU
# =============================================================================

def clean_html(text: str, preserve_lines: bool = False) -> str:
    if not text:
        return ""
    text = re.sub(r'(?i)<br\s*/?>', '\n', text)
    text = re.sub(r'(?i)</(?:p|div|section|article|li|tr|h[1-6])\s*>', '\n', text)
    # Remove inline formatting tags (strong, em, b, i, span, a, …) WITHOUT adding a space
    # so that e.g. "2026/2<strong>7</strong>" becomes "2026/27" not "2026/2 7".
    text = re.sub(r'(?i)</?(?:strong|b|em|i|u|s|mark|span|a|abbr|cite|code|sup|sub)[^>]*>', '', text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'&[a-zA-Z]+;', ' ', text)
    if preserve_lines:
        text = text.replace('\r', '\n')
        text = re.sub(r'[ \t\f\v]+', ' ', text)
        text = re.sub(r'\n\s*\n+', '\n\n', text)
    else:
        text = re.sub(r'\s+', ' ', text)
    return text.strip()


def clean_text(text: str, preserve_lines: bool = False, keep_pipes: bool = False) -> str:
    text = clean_html(text, preserve_lines=preserve_lines)
    # Stitch back year-range slashes that were split by inline HTML tags:
    # "2026/2 7" → "2026/27",  "2025/2 6" → "2025/26", etc.
    text = re.sub(r'(\d{4})/(\d)\s+(\d)\b', r'\1/\2\3', text)
    # Always allow "/" so "2026/27" and "2026/2027" survive stripping.
    allowed = r'[^\w\s\.\,\!\?\-\:\;\(\)\@\+\/\*\#\[\]áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]'
    if keep_pipes:
        allowed = r'[^\w\s\.\,\!\?\-\:\;\(\)\@\+\|\/#%\*\[\]áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]'
    text = re.sub(allowed, ' ', text)
    if preserve_lines:
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n\s*\n+', '\n\n', text)
    else:
        text = re.sub(r'\s+', ' ', text)
    return text.strip()


# =============================================================================
# KONTROLA KVALITY OBSAHU
# =============================================================================

def is_meaningful(text: str, title: str = "") -> bool:
    """Vrátí True pokud text obsahuje smysluplný obsah (ne jen spam nebo prázdná data)."""
    cleaned = clean_html(text)

    if len(cleaned) < MIN_CONTENT_LENGTH:
        return False

    words = cleaned.lower().split()
    unique_words = set(words)

    if title:
        title_words = set(title.lower().replace('_', ' ').replace('-', ' ').split())
        non_title = unique_words - unique_words.intersection(title_words) - {
            'verze', 'stáhnout', 'naposledy', 'aktualizováno'
        }
        if len(non_title) < 5:
            return False

    if words:
        most_common_count = Counter(words).most_common(1)[0][1]
        if most_common_count / len(words) > 0.3:
            return False

    return True


def _normalize_tags(tags: list[str]) -> list[str]:
    return sorted({tag.strip() for tag in tags if tag and tag.strip()})[:20]


def _is_document_wrapper(post_type: str, text: str, pdf_urls: list[str]) -> bool:
    if post_type == "attachment":
        return True
    if post_type != "mdocs-posts":
        return False

    lowered = clean_text(text).lower()
    wrapper_hits = sum(
        phrase in lowered for phrase in (
            "back to document library",
            "verze",
            "naposledy aktualizováno",
        )
    )
    return bool(pdf_urls) and wrapper_hits >= 2


def _split_word_window(words: list[str], chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk = ' '.join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
        start = max(start + 1, end - overlap)
    return chunks


# =============================================================================
# CONTACT CARD PARSING
# =============================================================================

# Regexes for single-person org pages (dean, vice-dean, rector, …)
_HISTORY_SPLIT_RE = re.compile(
    r'(?:Prvním|Druhým|Třetím|Čtvrtým|Pátým|[A-ZÁČĎÉÍÓŘŠŮÚŽ]\w+ím)\s+jmenovaným',
    re.UNICODE,
)
_VEDE_OD_RE     = re.compile(r'vede\s+\w+\s+od\s+(\d{1,2}\.\d{1,2}\.\d{4})')

# Names contain periods (Ph.D., CSc., Ing.) so we stop at " . " (space-dot-space)
# which is the sentence separator in the original text, not at the first dot.
_HIST_ENTRY_RE  = re.compile(
    r'v\s+letech\s+(\d{4}[-–]\d{4})\s+(.+?)(?=\s+\.\s|\Z)',
    re.UNICODE | re.DOTALL,
)
_PHONE_RE       = re.compile(r'Telefon:\s*(\+?[\d\s]+)')
_MOBILE_RE      = re.compile(r'Mobil:\s*(\+?[\d\s]+)')
_EMAIL_FIELD_RE = re.compile(r'E-mail:\s*([\w.@\-]+)')
# Office codes are alphanumeric+slash (e.g. U51/611) — stop at the next space
_OFFICE_RE      = re.compile(r'Kancelář:\s*([\w/]+)')
_KNOWN_ROLES_RE = re.compile(
    r'\b(Děkan|Proděkan|Rektor|Prorektor|Kvestor|Ředitel|Tajemník|Vedoucí)\b',
    re.UNICODE,
)

def parse_contact_cards(text: str) -> list[str]:
    """
    Parse a contact list page into per-person contact cards.
    Each card contains one person's role, name, and contact details.
    Returns list of card strings, or [] if this doesn't look like a contact page.
    """
    if text.count('Telefon:') < 2:
        return []

    # Match kancelář entries like "U51/806", "U51 806", "U5 A518"
    kancelar_re = re.compile(r'Kancelář:\s*[A-Z]\d+[/\s][\w]+')
    parts = kancelar_re.split(text)
    kancelars = kancelar_re.findall(text)

    if len(kancelars) < 2:
        return []

    SECTION_HEADERS = re.compile(
        r'^(?:Interní pracovníci\s+|Externí pracovníci\s+|Profesoři\s+|'
        r'Docenti\s+|Odborní asistenti\s+|Asistenti\s+|Lektoři\s+|'
        r'Výzkumní\s+pracovníci\s+|Vedoucí\s+pracovníci\s+)+'
    )

    cards = []
    for i, seg in enumerate(parts):
        seg = seg.strip()
        if not seg:
            continue

        card_text = (seg + ' ' + kancelars[i]) if i < len(kancelars) else seg

        if 'Telefon:' not in card_text:
            continue
        if 'E-mail:' not in card_text and 'Mobil:' not in card_text:
            continue

        # Strip section headers from start
        card_text = SECTION_HEADERS.sub('', card_text.strip())

        if card_text.strip():
            cards.append(card_text.strip())

    return cards


def parse_contact_group_cards(text: str) -> list[str]:
    """
    Extract organizational contact summaries such as:
    "Studijní oddělení – studium@fai.utb.cz ... Telefon: ... Kancelář: ..."

    These summaries are useful for broad queries where the user wants the
    primary contact for a department rather than an individual staff member.
    """
    if not text:
        return []

    office_re = re.compile(r'Kancelář:\s*[A-Z]\d+[/\s][\w]+')
    czech_group = r'[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ][\wÁČĎÉĚÍŇÓŘŠŤÚŮÝŽáčďéěíňóřšťúůýž.\-]*\s+oddělení'
    english_group = r'(?:[A-Z][A-Za-z.\-]*\s+){1,3}(?:Department|Office)'
    group_re = re.compile(
        rf'(({czech_group})|({english_group}))\s*[–-]\s*'
        r'([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})'
    )

    groups = []
    seen = set()
    for match in group_re.finditer(text):
        office_match = office_re.search(text, match.end())
        if not office_match:
            continue

        snippet = text[match.start():office_match.end()].strip()
        if 'Telefon:' not in snippet and 'Mobil:' not in snippet and 'E-mail:' not in snippet:
            continue

        normalized = ' '.join(snippet.split())
        if normalized in seen:
            continue
        seen.add(normalized)
        groups.append(normalized)

    return groups


# =============================================================================
# CHUNKING
# =============================================================================

def _extract_academic_year(*texts: str) -> str:
    best_label = ""
    best_start = 0
    for text in texts:
        for label, start, end in re.findall(r'((20\d{2})\s*[/\-]\s*(20\d{2}))', text or ""):
            start_year = int(start)
            end_year = int(end)
            if end_year != start_year + 1:
                continue
            if start_year > best_start:
                best_label = f"{start_year}/{end_year}"
                best_start = start_year
    return best_label


def _academic_year_start(label: str) -> int:
    match = re.match(r'(20\d{2})/(20\d{2})', label or "")
    return int(match.group(1)) if match else 0


def _extract_program_name(*texts: str) -> str:
    patterns = [
        r'Studijní program:\s*(.+?)(?:\||\n|$)',
        r'Studijní plán:\s*(.+?)(?:\||\n|$)',
        r'Study (?:programme|program):\s*(.+?)(?:\||\n|$)',
        r'(?:Bachelor|Master)[^\n]{0,40}Program:\s*(.+?)(?:\||\n|$)',
    ]
    for text in texts:
        for pattern in patterns:
            match = re.search(pattern, text or "", flags=re.IGNORECASE)
            if not match:
                continue
            value = match.group(1).strip(" |-:")
            value = re.sub(r'\s+[Ss]pecializace.*', '', value)
            value = re.sub(r'\s+\d+\.?\s*ročník.*', '', value, flags=re.IGNORECASE)
            if len(value) > 3:
                return value[:120]
    return ""


def detect_language(text: str, default: str = "cs") -> str:
    sample = clean_text(text).lower()[:4000]
    if not sample:
        return default

    tokens = re.findall(r'\w+', sample)
    if not tokens:
        return default

    czech_hints = {
        "studijní", "studium", "předmět", "předměty", "zápočet", "zkouška",
        "kredity", "student", "fakulta", "ročník", "semestr",
    }
    english_hints = {
        "study", "student", "students", "course", "courses", "credits",
        "faculty", "university", "internal", "regulations", "page",
        "figure", "master", "bachelor",
    }

    czech_score = sum(token in czech_hints for token in tokens)
    english_score = sum(token in english_hints for token in tokens)
    czech_score += sum(ch in sample for ch in "áčďéěíňóřšťúůýž")

    if english_score >= czech_score + 3:
        return "en"
    if czech_score >= english_score:
        return "cs"
    return default


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = clean_text(text, preserve_lines=True)
    if not text:
        return []

    blocks = [block.strip() for block in re.split(r'\n{2,}', text) if block.strip()]
    if not blocks:
        return []
    if len(blocks) == 1:
        return _split_word_window(blocks[0].split(), chunk_size, overlap)

    chunks = []
    current_blocks: list[str] = []
    current_words = 0

    for block in blocks:
        block_words = block.split()
        if not block_words:
            continue

        if len(block_words) > chunk_size:
            if current_blocks:
                chunks.append('\n\n'.join(current_blocks).strip())
                current_blocks = []
                current_words = 0
            chunks.extend(_split_word_window(block_words, chunk_size, overlap))
            continue

        if current_words and current_words + len(block_words) > chunk_size:
            chunk = '\n\n'.join(current_blocks).strip()
            if chunk:
                chunks.append(chunk)
            overlap_tail = chunk.split()[-overlap:] if overlap else []
            current_blocks = [' '.join(overlap_tail)] if overlap_tail else []
            current_words = len(overlap_tail)

        current_blocks.append(block)
        current_words += len(block_words)

    final_chunk = '\n\n'.join(current_blocks).strip()
    if final_chunk:
        chunks.append(final_chunk)

    return chunks


# =============================================================================
# NAČÍTÁNÍ DOKUMENTŮ
# =============================================================================

_URL_CATEGORY_PATTERNS = [
    (r'/studium/studijni-oddeleni/', 'study_office'),
    (r'/studium/stipendia/',         'scholarship'),
    (r'/studium/prijimaci-rizeni/',  'admissions'),
    (r'/studium/harmonogram/',       'schedule'),
    (r'/studium/',                   'study'),
    (r'/organy-fakulty/',            'faculty_organs'),
    (r'/kolegium-dekana/',           'dean_board'),
    (r'/lide/',                      'staff'),
    (r'/aktuality/',                 'news'),
    (r'/novinky/',                   'news'),
    (r'/veda/',                      'research'),
]

def _page_category(url: str) -> str:
    for pattern, category in _URL_CATEGORY_PATTERNS:
        if re.search(pattern, url):
            return category
    return ''


def _is_archive_page(url: str, title: str) -> bool:
    """Detect archive/regulation-history pages that mention many years."""
    url_lower = (url or '').lower()
    title_lower = (title or '').lower()
    return bool(
        re.search(r'/archiv', url_lower)
        or 'archiv' in title_lower
        or re.search(r'/projedna[vn]', url_lower)  # projednávané materiály
    )


def _normalize_for_match(text: str) -> str:
    """Strip diacritics and lowercase for keyword matching."""
    nfkd = unicodedata.normalize('NFKD', text)
    return ''.join(c for c in nfkd if not unicodedata.combining(c)).lower()


def _is_calendar_pdf(title: str) -> bool:
    """Detect calendar/schedule PDFs by title keywords."""
    t = _normalize_for_match(title)
    return 'casovy' in t and 'plan' in t and 'vyuk' in t


# ── Czech date parsing ─────────────────────────────────────────────────────────

_CZECH_MONTHS = {
    'ledna': 1, 'unora': 2, 'brezna': 3, 'dubna': 4,
    'kvetna': 5, 'cervna': 6, 'cervence': 7, 'srpna': 8,
    'zari': 9, 'rijna': 10, 'listopadu': 11, 'prosince': 12,
    # nominative forms
    'leden': 1, 'unor': 2, 'brezen': 3, 'duben': 4,
    'kveten': 5, 'cerven': 6, 'cervenec': 7, 'srpen': 8,
    'zari': 9, 'rijen': 10, 'listopad': 11, 'prosinec': 12,
}

_CZECH_MONTH_NAMES = {
    1: 'ledna', 2: 'února', 3: 'března', 4: 'dubna',
    5: 'května', 6: 'června', 7: 'července', 8: 'srpna',
    9: 'září', 10: 'října', 11: 'listopadu', 12: 'prosince',
}

# Matches DD. M. YYYY  or  DD.M.YYYY  (day 1-31, month 1-12, year 20xx)
_DATE_RE = re.compile(r'(\d{1,2})\.\s*(\d{1,2})\.\s*(20\d{2})')

# Matches a date range: DD. M. YYYY - DD. M. YYYY
_DATE_RANGE_RE = re.compile(
    r'(\d{1,2})\.\s*(\d{1,2})\.\s*(20\d{2})'
    r'\s*[-–]\s*'
    r'(\d{1,2})\.\s*(\d{1,2})\.\s*(20\d{2})'
)


def _parse_czech_date(text: str) -> datetime.date | None:
    """Parse a Czech date like '12. 9. 2025' into a datetime.date."""
    m = _DATE_RE.search(text)
    if not m:
        return None
    try:
        return datetime.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    except ValueError:
        return None


def _format_czech_date(d: datetime.date) -> str:
    """Format a date as '12. září 2025'."""
    return f"{d.day}. {_CZECH_MONTH_NAMES[d.month]} {d.year}"


# ── Calendar event type classification ──────────────────────────────────────────

# Order matters: more specific patterns must come before general ones.
_EVENT_TYPE_RULES: list[tuple[str, list[str]]] = [
    # Keywords are NFKD-normalized (diacritics stripped): š→s, ž→z, č→c, ř→r, ě→e, á→a, í→i, ú→u, ý→y
    ('no_classes',    ['vyuka odpada', 'statni svatek', 'rektorsky den']),
    ('retake_exam',   ['opravne zkouskove']),
    ('exam_period',   ['zkouskove obdobi', 'zapoctove']),
    ('holidays',      ['prazdniny']),
    ('enrollment',    ['zapis', 'predzapis', 'krouzkovy']),
    ('matriculation', ['imatrikulace']),
    ('graduation',    ['promoce']),
    ('evaluation',    ['hodnoceni kvality']),
    ('study_check',   ['kontrola studia', 'mezni termin']),
    ('semester',      ['zimni semestr', 'letni semestr']),
    ('teaching',      ['vyuka']),
    ('admissions',    ['prijimaci rizeni']),
    ('thesis',        ['zadani bakalars', 'zadani diplom']),
]


def _classify_calendar_event(description: str) -> str:
    """Classify a calendar event description into a type."""
    norm = _normalize_for_match(description)
    for event_type, keywords in _EVENT_TYPE_RULES:
        if any(kw in norm for kw in keywords):
            return event_type
    return 'other'


# ── NL sentence generation ──────────────────────────────────────────────────────

_SEMESTER_LABELS = {'winter': 'zimním semestru', 'summer': 'letním semestru'}


def _calendar_event_to_sentence(
    description: str,
    academic_year: str,
    semester: str,
    start: datetime.date | None,
    end: datetime.date | None,
    event_type: str,
) -> str:
    """Generate a self-contained Czech sentence for a calendar event."""
    sem_label = _SEMESTER_LABELS.get(semester, '')
    year_label = f"akademického roku {academic_year}" if academic_year else ""

    # Extract parenthetical notes from the description (e.g. "(5 týdnů)")
    paren_match = re.search(r'\([^)]+\)', description)
    paren_note = f" {paren_match.group()}" if paren_match else ""
    # Clean description: remove parentheticals, truncate at first sentence boundary
    desc_clean = re.sub(r'\([^)]*\)', '', description).strip().rstrip('.')
    # Truncate at first sentence boundary (period + uppercase = new sentence)
    _sent_end = re.search(r'\.\s+[A-ZÁÉÍÓÚŮÝĚŠČŘŽŤŇĎ]', desc_clean)
    if _sent_end:
        desc_clean = desc_clean[:_sent_end.start()]
    desc_clean = re.sub(r'\s{2,}', ' ', desc_clean).strip().rstrip('.')

    if event_type == 'semester':
        # Avoid "Zimní semestr v zimním semestru..." redundancy
        if start and end:
            return f"{desc_clean} {year_label} probíhá od {_format_czech_date(start)} do {_format_czech_date(end)}."
        if start:
            return f"{desc_clean} {year_label} začíná {_format_czech_date(start)}."
        return f"{desc_clean} {year_label}."

    if event_type == 'no_classes' and start:
        # "Výuka v akademickém roce 2025/2026 odpadá dne 28. října 2025 (státní svátek)."
        reason = paren_note.strip() if paren_note else ""
        reason_part = f" {reason}" if reason else ""
        return f"Výuka v akademickém roce {academic_year} odpadá dne {_format_czech_date(start)}{reason_part}."

    if start and end:
        # Range event
        if sem_label:
            return f"{desc_clean} v {sem_label} {year_label} probíhá od {_format_czech_date(start)} do {_format_czech_date(end)}{paren_note}."
        return f"{desc_clean} v akademickém roce {academic_year} probíhá od {_format_czech_date(start)} do {_format_czech_date(end)}{paren_note}."

    if start:
        # Single date event
        if sem_label:
            return f"{desc_clean} v {sem_label} {year_label} je {_format_czech_date(start)}{paren_note}."
        return f"{desc_clean} v akademickém roce {academic_year} je {_format_czech_date(start)}{paren_note}."

    # Vague date — keep original text
    if sem_label:
        return f"{desc_clean} v {sem_label} {year_label}{paren_note}."
    return f"{desc_clean} v akademickém roce {academic_year}{paren_note}."


# ── Calendar event parser ───────────────────────────────────────────────────────

# Regex that finds the start of each calendar event: either a date range or
# a single date, optionally prefixed with "od ".  We use finditer on this to
# locate event boundaries, then slice the text between consecutive matches
# to get each event's description.
_EVENT_START_RE = re.compile(
    r'(?:od\s+)?'
    r'(\d{1,2})\.\s*(\d{1,2})\.\s*(20\d{2})'   # date 1
    r'(?:\s*[-–]\s*'
    r'(\d{1,2})\.\s*(\d{1,2})\.\s*(20\d{2}))?'  # optional date 2 (range)
)


def _parse_calendar_events(raw_text: str, academic_year: str) -> list[dict]:
    """Parse calendar PDF text into structured event dicts.

    Args:
        raw_text: Concatenated text from all pages of a calendar PDF.
        academic_year: e.g. '2025/2026'

    Returns:
        List of event dicts with keys: text, raw_line, event_type, semester,
        date_start, date_end, academic_year.
    """
    cleaned = raw_text
    # Remove page separators
    cleaned = re.sub(r'---\s*PAGE\s*\d+\s*---', '\n', cleaned)
    # Remove chunk prefixes (Název: ..., Akademický rok: ..., Strana: ..., Sekce: ...)
    cleaned = re.sub(r'N[áa]zev:\s*[^\n]*\n?', '', cleaned)
    cleaned = re.sub(r'Akademick[ýy]\s*rok:\s*[^\n]*\n?', '', cleaned)
    cleaned = re.sub(r'Strana:\s*\d+\s*\n?', '', cleaned)
    cleaned = re.sub(r'Sekce:\s*[^\n]*\n?', '', cleaned)
    cleaned = re.sub(r'Hlavi[čc]ka\s*tabulky:\s*[^\n]*\n?', '', cleaned)
    # Remove "Článek 1 Úvodní ustanovení..." up to "Článek 2"
    cleaned = re.sub(
        r'[ČC]l[áa]nek\s*1\s*[ÚU]vodn[íi].*?(?=[ČC]l[áa]nek\s*2)',
        '', cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    # Remove just the "Článek 2" label (keep the content after it)
    cleaned = re.sub(
        r'[ČC]l[áa]nek\s*2\b', '', cleaned, flags=re.IGNORECASE
    )
    # Remove "Článek 3 Závěrečné ustanovení..." to end
    cleaned = re.sub(
        r'[ČC]l[áa]nek\s*3\s*[Zz][áa]v[ěe]re[čc]n.*',
        '', cleaned, flags=re.DOTALL
    )
    # Remove footer lines
    cleaned = re.sub(r'RD/\S+\s+[ČC]asov[ýy]\s+pl[áa]n.*?str\.\s*\d+', '', cleaned)
    # Remove horizontal rules and header boilerplate
    cleaned = re.sub(r'_{5,}', '', cleaned)
    # Remove header boilerplate (just the text, NOT [^\n]* which eats page content)
    cleaned = re.sub(r'Vnit[řr]n[íi]\s+normy\s+Univerzity\s+Tom[áa][šs]e\s+Bati\s+ve\s+Zl[íi]n[ěe]', '', cleaned)
    # Collapse whitespace
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    # Remove truncated date starts from page breaks: "2026 - " NOT preceded by "D. "
    cleaned = re.sub(r'(?<!\d\.\s)20\d{2}\s*[-–]\s+(?=\d{1,2}\.\s*\d{1,2}\.\s*20\d{2})', '', cleaned)
    # Strip "Poznámka:" notes that contain embedded dates (not real events)
    cleaned = re.sub(
        r'Pozn[áa]mka\s*:.*?(?='
        r'\d{1,2}\.\s*\d{1,2}\.\s*20\d{2}\s*[-–]\s*\d{1,2}\.\s*\d{1,2}\.\s*20\d{2}'
        r'|\d{1,2}\.\s*\d{1,2}\.\s*20\d{2}\s+[A-ZÁÉÍÓÚŮÝĚŠČŘŽŤŇĎ]'
        r'|$)',
        '', cleaned
    )
    # Remove legal shorthand "(dále jen ...)"
    cleaned = re.sub(r'\(d[áa]le\s+jen\s+[^)]*\)', '', cleaned)

    # Detect "Výuka odpadá:" section — split it out for separate handling
    no_class_section = ''
    no_class_match = re.search(r'V[ýy]uka\s+odpad[áa]\s*:', cleaned, re.IGNORECASE)
    if no_class_match:
        no_class_section = cleaned[no_class_match.end():]
        cleaned = cleaned[:no_class_match.start()]

    events: list[dict] = []
    current_semester = ''

    # Find all event start positions
    matches = list(_EVENT_START_RE.finditer(cleaned))
    for i, m in enumerate(matches):
        # Description = text between this match's end and the next match's start
        desc_end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        description = cleaned[m.end():desc_end].strip()

        try:
            start_date = datetime.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            continue
        end_date = None
        if m.group(4):  # range match
            try:
                end_date = datetime.date(int(m.group(6)), int(m.group(5)), int(m.group(4)))
            except ValueError:
                pass

        if not description:
            continue
        # Skip fragments (continuation of a previous event's note)
        if description[0] in '(.,;':
            continue

        # Track semester context
        desc_norm = _normalize_for_match(description)
        if 'zimni semestr' in desc_norm:
            current_semester = 'winter'
        elif 'letni semestr' in desc_norm:
            current_semester = 'summer'

        event_type = _classify_calendar_event(description)
        raw_line = cleaned[m.start():desc_end].strip()

        sentence = _calendar_event_to_sentence(
            description, academic_year, current_semester,
            start_date, end_date, event_type,
        )
        events.append({
            'text': sentence,
            'raw_line': raw_line,
            'event_type': event_type,
            'semester': current_semester,
            'date_start': start_date.isoformat(),
            'date_end': end_date.isoformat() if end_date else '',
            'academic_year': academic_year,
        })

    # Parse "Výuka odpadá" section: DD. M. YYYY (reason) day-type
    if no_class_section:
        no_class_matches = list(_EVENT_START_RE.finditer(no_class_section))
        for i, m in enumerate(no_class_matches):
            desc_end = no_class_matches[i + 1].start() if i + 1 < len(no_class_matches) else len(no_class_section)
            reason = no_class_section[m.end():desc_end].strip()
            try:
                d = datetime.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
            except ValueError:
                continue

            sem = 'winter' if d.month >= 9 or d.month <= 1 else 'summer'
            sentence = _calendar_event_to_sentence(
                reason or 'Výuka odpadá', academic_year, sem, d, None, 'no_classes',
            )
            events.append({
                'text': sentence,
                'raw_line': no_class_section[m.start():desc_end].strip(),
                'event_type': 'no_classes',
                'semester': sem,
                'date_start': d.isoformat(),
                'date_end': '',
                'academic_year': academic_year,
            })

    return events


def load_web_content(content_file: Path) -> list[dict]:
    if not content_file.exists():
        print(f"⚠️  Soubor {content_file} neexistuje")
        return []

    with open(content_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"📄 Načteno {len(data)} záznamů z webu")

    documents = []
    for item in data:
        post_type = item.get('post_type', '')
        if post_type not in INDEXABLE_WEB_POST_TYPES:
            continue

        text_parts = []
        for part_type, part_text in item.get('content_parts', []):
            if part_text and part_type != 'title':
                text_parts.append(part_text)

        full_text = '\n\n'.join(text_parts)
        title = item.get('title', '')
        pdf_urls = item.get('pdf_urls', [])

        if _is_document_wrapper(post_type, full_text, pdf_urls):
            continue

        if not is_meaningful(full_text, title):
            continue

        tags = _normalize_tags(item.get('tags', []))
        academic_year = _extract_academic_year(title, full_text)
        url = item.get('url', '')
        html_tables = item.get('html_tables', [])
        html_headings = item.get('html_headings', [])
        page_cat = _page_category(url)
        doc = {
            'id': f"web_{item.get('id', 'unknown')}",
            'source': url or 'unknown',
            'source_type': 'web',
            'document_kind': 'contact_page' if post_type == 'contacts' else 'web_page',
            'title': title,
            'text': full_text,
            'url': url,
            'language': item.get('language', 'cs'),
            'post_type': post_type,
            'published_at': item.get('date', ''),
            'modified_at':  item.get('modified_at', ''),
            'tags': tags,
            'tag_text': ', '.join(tags),
            'academic_year': academic_year,
            'academic_year_start': _academic_year_start(academic_year),
            'program': _extract_program_name(title, full_text),
            'page_category': page_cat,
            'is_news': page_cat == 'news' or post_type == 'post',
            'is_archive': _is_archive_page(url, title),
        }
        if html_tables:
            doc['tables'] = html_tables
            doc['narrative_text'] = full_text   # non-table text → narrative chunks
        # Store section-level splits when available (from jsonStatistics.py)
        content_sections = item.get('content_sections')
        if content_sections and len(content_sections) > 1:
            doc['content_sections'] = content_sections
        elif html_headings:
            # Fallback: store first heading for docs without section splits
            doc['section_heading'] = html_headings[0][:120]
        documents.append(doc)

    print(f"✅ {len(documents)} kvalitních webových dokumentů")
    return documents


# Expand common Czech study-plan abbreviations so the embedding model
# understands them semantically.
_COMPLETION_EXPAND = {
    'zk':  'zk (zkouška)',
    'kl':  'kl (klasifikovaný zápočet)',
    'z':   'z (zápočet)',
    'kz':  'kz (kombinované zakončení)',
}

_HEADER_EXPAND = {
    'kr.': 'Kredity',
    'ukonč.': 'Ukončení',
    'p': 'Přednášky',
    's': 'Semináře',
    'c': 'Cvičení',
}

# Regex to extract the numeric suffix of a study-plan table row:
# ...  P  S  C  Completion  Credits
_STUDY_PLAN_ROW_RE = re.compile(
    r'\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+(?:\s*,\s*\S+)?)\s+(\d+)\s*$'
)


def _is_study_plan_table(header_text: str) -> bool:
    """True when the table looks like a Czech study plan (has Zkratka + Kredity columns)."""
    h = header_text.lower()
    return 'zkratka' in h and ('kredity' in h or 'kr.' in h)


def _format_study_plan_row(raw_row: str, doc: dict, header_text: str) -> str:
    """Build a subject-centric chunk text for a study-plan table row.

    Puts the subject name first so the dense embedder captures it prominently,
    and includes explicit 'Kredity: N' for BM25 credit queries.

    Line 1 (compact, all key data):
        'AP1AM: Analýza a modelování ... Šilhavý R., AUPKS | 1. ročník, zimní semestr | Zakončení: z, zk | Kredity: 5 | P/S/C: 1/0/2'
    Line 2 (programme context):
        'Studijní program: Softwarové inženýrství | Akademický rok: 2025/2026'

    Returns '' if the row cannot be parsed (caller falls back to generic format).
    """
    plain = raw_row
    if header_text and plain.startswith(header_text):
        plain = plain[len(header_text):].lstrip(': ')

    m = _STUDY_PLAN_ROW_RE.search(plain)
    if not m:
        return ''

    p, s, c, uko, kr = m.groups()
    prefix_part = plain[:m.start()].strip()
    parts = prefix_part.split(None, 1)
    if len(parts) < 2:
        return ''
    code, rest = parts[0], parts[1]

    # Semester from code: A<study-form><semester_num>... (odd = zimní, even = letní)
    sem_m = re.match(r'^A[A-Z](\d)', code)
    if sem_m:
        n = int(sem_m.group(1))
        year_n = (n + 1) // 2
        term = 'zimní semestr' if n % 2 == 1 else 'letní semestr'
        semester_str = f'{year_n}. ročník, {term}'
    else:
        semester_str = ''

    uko_exp = _COMPLETION_EXPAND.get(uko.lower().rstrip(','), uko)
    sem_part = f' | {semester_str}' if semester_str else ''
    line1 = f'{code}: {rest}{sem_part} | Zakončení: {uko_exp} | Kredity: {kr} | P/S/C: {p}/{s}/{c}'

    prog = doc.get('program', '')
    yr   = doc.get('academic_year', '')
    prog_parts = [x for x in [prog, yr] if x]
    line2 = ('Studijní program: ' + ' | '.join(prog_parts)) if prog_parts else ''

    return '\n'.join(line for line in [line1, line2] if line)


def _clean_table_cell(cell) -> str:
    return clean_text(str(cell).replace('\n', ' '), keep_pipes=True) if cell is not None else ''


def _normalize_table_header(cell: str, index: int) -> str:
    key = cell.strip().lower().rstrip(':')
    return _HEADER_EXPAND.get(key, cell.strip() or f"Sloupec {index + 1}")


def _table_to_rows(table_data: list) -> tuple[str, list[dict]]:
    rows_raw = [[_clean_table_cell(c) for c in row] for row in (table_data or [])]
    rows_raw = [row for row in rows_raw if any(row)]
    if not rows_raw:
        return '', []

    headers = [_normalize_table_header(cell, i) for i, cell in enumerate(rows_raw[0])]
    header_text = ' | '.join(header for header in headers if header)
    rows = []

    for row_index, row in enumerate(rows_raw[1:], 1):
        plain_cells = []
        labeled_cells = []

        for col_index, value in enumerate(row):
            if not value:
                continue
            expanded_value = _COMPLETION_EXPAND.get(value.lower(), value)
            header = headers[col_index] if col_index < len(headers) else f"Sloupec {col_index + 1}"
            plain_cells.append(expanded_value)
            labeled_cells.append(f"{header}: {expanded_value}")

        if len(plain_cells) < 2 and len(' '.join(plain_cells)) < 12:
            continue

        rows.append({
            'row_index': row_index,
            'text': ' | '.join(plain_cells),
            'labeled_text': '; '.join(labeled_cells),
        })

    return header_text, rows


def _table_to_text_legacy(table_data: list) -> str:
    """
    Convert a pdfplumber table to readable text.

    The header row is emitted ONCE (for context), then each data row is output
    as pipe-separated values with abbreviations expanded.  The header is NOT
    repeated per row — that inflates BM25 term frequencies and hurts ranking.
    """
    def clean(cell) -> str:
        return str(cell).strip().replace('\n', ' ') if cell is not None else ''

    rows_raw = [[clean(c) for c in row] for row in table_data]
    rows_raw = [r for r in rows_raw if any(r)]
    if not rows_raw:
        return ''

    # Emit header once — expand column-name abbreviations so BM25 can match
    # queries like "kreditů" or "ukončení" against the table header.
    _HEADER_EXPAND = [
        ('Kr.', 'Kredity'), ('Ukonč.', 'Ukončení'),
        (' P ',  ' Přednášky '), (' S ', ' Semináře '), (' C ', ' Cvičení '),
    ]
    header_text = ' | '.join(h for h in rows_raw[0] if h)
    for abbr, full in _HEADER_EXPAND:
        header_text = header_text.replace(abbr, full)
    output = [header_text]

    for row in rows_raw[1:]:
        cells = []
        for value in row:
            if not value:
                continue
            cells.append(_COMPLETION_EXPAND.get(value.lower(), value))
        if cells:
            output.append(' | '.join(cells))

    return '\n'.join(output)


def _extract_page_content_legacy(page) -> str:
    """
    Extract text from a pdfplumber page, preserving table structure.
    - Pages with tables: extract non-table text separately, format tables as pipe-separated rows.
    - Pages without tables: plain extract_text() fallback.
    """
    try:
        table_objects = page.find_tables()
    except Exception:
        return page.extract_text() or ''

    if not table_objects:
        return page.extract_text() or ''

    parts = []
    table_bboxes = [t.bbox for t in table_objects]   # each bbox = (x0, top, x1, bottom)

    # Extract characters that fall OUTSIDE any table bounding box
    try:
        non_table = page.filter(
            lambda obj: obj.get('object_type') == 'char' and not any(
                bbox[0] - 2 <= obj['x0'] and obj['x1'] <= bbox[2] + 2 and
                bbox[1] - 2 <= obj['top'] and obj['bottom'] <= bbox[3] + 2
                for bbox in table_bboxes
            )
        )
        non_table_text = non_table.extract_text()
        if non_table_text and non_table_text.strip():
            parts.append(non_table_text.strip())
    except Exception:
        pass

    # Format each table as structured text rows
    for t in table_objects:
        try:
            table_text = _table_to_text_legacy(t.extract())
            if table_text:
                parts.append(table_text)
        except Exception:
            pass

    return '\n'.join(parts) if parts else (page.extract_text() or '')


def _table_to_text(table_data: list) -> str:
    """Override the legacy formatter with a row-aware representation."""
    header_text, rows = _table_to_rows(table_data)
    lines = [header_text] if header_text else []
    lines.extend(row['text'] for row in rows)
    return '\n'.join(line for line in lines if line)


def _extract_section_heading(text: str) -> str:
    for line in clean_text(text, preserve_lines=True).splitlines():
        line = line.strip()
        if 4 <= len(line) <= 120:
            return line
    return ""


def _detect_char_style(fontname: str) -> tuple[bool, bool]:
    """Return (is_bold, is_italic) from a PDF fontname string."""
    fn = fontname.lower()
    is_bold = 'bold' in fn or fn.endswith('bd') or ',bold' in fn or '-bd' in fn
    # Avoid false positives: "ArialMT" contains "it" but is not italic.
    # Check for known italic patterns only.
    is_italic = ('italic' in fn or 'oblique' in fn
                 or fn.endswith('-it') or ',italic' in fn
                 or 'bolditalic' in fn)
    return is_bold, is_italic


def _is_red_color(color) -> bool:
    """True if the non_stroking_color looks red (RGB with high R, low G/B)."""
    if not color or not isinstance(color, (list, tuple)):
        return False
    if len(color) >= 3:
        r, g, b = color[0], color[1], color[2]
        return r > 0.7 and g < 0.3 and b < 0.3
    return False


def _extract_text_with_formatting(page) -> str:
    """Reconstruct page text from character-level data with markdown formatting.

    Adds **bold**, *italic*, ## headings (from font size), and [DŮLEŽITÉ]
    for red text.  Falls back to page.extract_text() when chars are unavailable.
    """
    chars = page.chars
    if not chars:
        return page.extract_text() or ''

    # --- Detect body font size (most common size) ---
    size_counts: dict[float, int] = {}
    for c in chars:
        sz = round(c.get('size', 0), 1)
        size_counts[sz] = size_counts.get(sz, 0) + 1
    body_size = max(size_counts, key=size_counts.get) if size_counts else 12.0

    # --- Compute average character width for space detection ---
    widths = [c['x1'] - c['x0'] for c in chars if c['x1'] > c['x0']]
    avg_char_w = sum(widths) / len(widths) if widths else 6.0

    # --- Sort chars by reading order (top-to-bottom, left-to-right) ---
    # Round top to group chars on the same baseline
    line_height = body_size * 1.2
    sorted_chars = sorted(chars, key=lambda c: (round(c['top'] / max(line_height * 0.5, 1)) , c['x0']))

    # --- Group chars into runs (same style, same line) ---
    runs: list[dict] = []  # {'text': str, 'bold': bool, 'italic': bool, 'size': float, 'red': bool, 'top': float, 'x0': float, 'x1': float}
    prev_char = None

    for c in sorted_chars:
        c_text = c.get('text', '')
        if not c_text:
            continue
        c_bold, c_italic = _detect_char_style(c.get('fontname', ''))
        c_size = round(c.get('size', 0), 1)
        c_red = _is_red_color(c.get('non_stroking_color'))
        c_top = c['top']

        # Detect line break (y jump)
        new_line = False
        if prev_char is not None and abs(c_top - prev_char['top']) > line_height * 0.5:
            new_line = True

        # Detect word gap (x jump on same line)
        needs_space = False
        if prev_char is not None and not new_line:
            gap = c['x0'] - prev_char['x1']
            if gap > avg_char_w * 0.3:
                needs_space = True

        # Check if style changed or line break
        style_match = (runs and not new_line
                       and runs[-1]['bold'] == c_bold
                       and runs[-1]['italic'] == c_italic
                       and runs[-1]['size'] == c_size
                       and runs[-1]['red'] == c_red)

        if style_match:
            if needs_space:
                runs[-1]['text'] += ' '
            runs[-1]['text'] += c_text
            runs[-1]['x1'] = c['x1']
        else:
            if new_line and runs:
                runs.append({'text': '\n', 'bold': False, 'italic': False,
                             'size': body_size, 'red': False,
                             'top': c_top, 'x0': 0, 'x1': 0})
            if needs_space and runs and runs[-1]['text'] != '\n':
                runs[-1]['text'] += ' '
            runs.append({
                'text': c_text,
                'bold': c_bold,
                'italic': c_italic,
                'size': c_size,
                'red': c_red,
                'top': c_top,
                'x0': c['x0'],
                'x1': c['x1'],
            })

        prev_char = c

    # --- Apply markdown markers to each run ---
    parts: list[str] = []
    for run in runs:
        text = run['text']
        if text == '\n':
            parts.append('\n')
            continue

        stripped = text.strip()
        if not stripped:
            parts.append(text)
            continue

        # Heading detection (font size larger than body)
        is_heading = False
        if run['size'] >= body_size * 1.4 and len(stripped) >= 2:
            is_heading = True
            stripped = '# ' + stripped
        elif run['size'] >= body_size * 1.15 and len(stripped) >= 2:
            is_heading = True
            stripped = '## ' + stripped

        # Red text warning
        if run['red'] and not is_heading:
            stripped = '[DŮLEŽITÉ] ' + stripped

        # ALLCAPS detection (treat as bold if 3+ alpha chars all uppercase)
        alpha_chars = [ch for ch in stripped if ch.isalpha()]
        is_allcaps = len(alpha_chars) >= 3 and all(ch.isupper() for ch in alpha_chars)

        # Bold / italic markers (skip for headings — they're already marked)
        if not is_heading:
            if (run['bold'] and run['italic']) or (run['bold'] and is_allcaps):
                stripped = f'***{stripped}***'
            elif run['bold'] or is_allcaps:
                stripped = f'**{stripped}**'
            elif run['italic']:
                stripped = f'*{stripped}*'

        # Preserve leading/trailing whitespace from original
        leading = text[:len(text) - len(text.lstrip())]
        trailing = text[len(text.rstrip()):]
        parts.append(leading + stripped + trailing)

    return ''.join(parts)


def _extract_page_payload(page, page_number: int) -> dict:
    """Extract narrative text and structured table rows from one PDF page."""
    try:
        table_objects = page.find_tables()
    except Exception:
        plain_text = clean_text(_extract_text_with_formatting(page), preserve_lines=True, keep_pipes=True)
        return {
            'page_number': page_number,
            'text': plain_text,
            'narrative_text': plain_text,
            'tables': [],
        }

    if not table_objects:
        plain_text = clean_text(_extract_text_with_formatting(page), preserve_lines=True, keep_pipes=True)
        return {
            'page_number': page_number,
            'text': plain_text,
            'narrative_text': plain_text,
            'tables': [],
        }

    parts = []
    tables = []
    table_bboxes = [t.bbox for t in table_objects]
    narrative_text = ''

    try:
        non_table = page.filter(
            lambda obj: obj.get('object_type') == 'char' and not any(
                bbox[0] - 2 <= obj['x0'] and obj['x1'] <= bbox[2] + 2 and
                bbox[1] - 2 <= obj['top'] and obj['bottom'] <= bbox[3] + 2
                for bbox in table_bboxes
            )
        )
        non_table_text = clean_text(_extract_text_with_formatting(non_table), preserve_lines=True, keep_pipes=True)
        if non_table_text:
            narrative_text = non_table_text
            parts.append(non_table_text)
    except Exception:
        pass

    for table_index, table in enumerate(table_objects, 1):
        try:
            extracted = table.extract()
            header_text, rows = _table_to_rows(extracted)
            table_text = _table_to_text(extracted)
            if table_text:
                parts.append(table_text)
            if rows:
                tables.append({
                    'table_index': table_index,
                    'header_text': header_text[:200],
                    'rows': rows,
                })
        except Exception:
            pass

    # Always use formatted text for the main 'text' field (preserves bold/italic/headings).
    # The table-extracted 'parts' text is a fallback only when char-level extraction fails.
    formatted_text = clean_text(_extract_text_with_formatting(page), preserve_lines=True, keep_pipes=True)
    page_text = formatted_text if formatted_text.strip() else ('\n\n'.join(parts) if parts else '')
    return {
        'page_number': page_number,
        'text': page_text,
        'narrative_text': narrative_text,
        'tables': tables,
    }


def _url_to_pdf_filename(url: str) -> str:
    """Derive the local filename that newPdfDownload.py would assign to this URL."""
    parsed = urlparse(url)
    if 'mdocs-file=' in parsed.query:
        for part in parsed.query.split('&'):
            if part.startswith('mdocs-file='):
                return f"mdocs_{part.split('=', 1)[1]}.pdf"
    path = unquote(parsed.path)
    filename = os.path.basename(path)
    if not filename.lower().endswith('.pdf'):
        filename = filename + '.pdf' if filename else 'unknown.pdf'
    if not filename or filename == '.pdf':
        filename = f"file_{hash(url) % 100000}.pdf"
    return filename


def build_pdf_url_map(pdf_urls_file: Path) -> dict[str, str]:
    """Return {filename: original_url} built from pdf_urls.txt."""
    if not pdf_urls_file.exists():
        return {}
    url_map: dict[str, str] = {}
    for line in pdf_urls_file.read_text(encoding='utf-8').splitlines():
        url = line.strip()
        if url:
            url_map[_url_to_pdf_filename(url)] = url
    return url_map


def _pdf_title_from_text(text: str, fallback: str) -> str:
    """
    Extract a meaningful, program-specific title from PDF text.

    For study plan PDFs the first matching line is often shared across multiple
    files (e.g. "Studijní program: Informační technologie" appears for Bc./Ing.,
    prezenční/kombinovaná). We therefore append up to 2 following non-empty lines
    so the title becomes e.g.:
      "Studijní program: Informační technologie | Bakalářský | Prezenční forma"

    Priority:
      1. Line containing 'studijní program' or 'studijní plán'
      2. Line containing 'program' or 'obor' (>15 chars)
      3. First line longer than 15 chars
    """
    lines = [ln.strip() for ln in text.split('\n') if ln.strip()]

    def _extend(idx: int) -> str:
        """Append up to 2 following lines to make the title more specific."""
        parts = [lines[idx]]
        added = 0
        for ln in lines[idx + 1:]:
            if added >= 2:
                break
            if len(ln) < 4 or ln.isdigit():
                continue
            parts.append(ln)
            added += 1
        return ' | '.join(parts)[:200]

    def _expand_degree(title: str) -> str:
        """Expand degree abbreviations so BM25 matches 'bakalářský'/'magisterský' queries."""
        import re as _re
        if _re.search(r'\bBc\.?\b', title) and 'bakalářský' not in title.lower():
            title += ' (bakalářský)'
        elif _re.search(r'\bIng\.?\b', title) and 'magisterský' not in title.lower():
            title += ' (navazující magisterský)'
        elif _re.search(r'\bMgr\.?\b', title) and 'magisterský' not in title.lower():
            title += ' (magisterský)'
        return title

    # 0. "Název:" field — present in Czech administrative/dean-decision PDFs
    #    (metadata table row formatted as "Název: | <document title>")
    for ln in lines:
        m = re.match(r'N[áa]zev\s*[:\|]+\s*(.+)', ln)
        if m:
            candidate = m.group(1).strip().lstrip('| ').strip()
            if len(candidate) > 20 and 'studijní program' not in candidate.lower():
                return candidate[:200]

    # 1. Prefer lines that name the specific study program
    for i, ln in enumerate(lines):
        ll = ln.lower()
        if 'studijní program' in ll or 'studijní plán' in ll:
            return _expand_degree(_extend(i))

    # 2. Broader program/obor hint
    for i, ln in enumerate(lines):
        ll = ln.lower()
        if ('program' in ll or 'obor' in ll) and len(ln) > 15:
            return _expand_degree(_extend(i))

    # 3. First substantive line (no extension — likely a generic header)
    for ln in lines:
        if len(ln) > 15:
            return ln[:200]

    return fallback


_PAGE_SEP = '\f'  # form-feed as page separator in cache files


def _extract_pdf_pages_legacy(pdf_path: Path) -> list[str]:
    """
    Extract text per page from a PDF, using a sidecar cache file.

    Cache stores pages joined by form-feed (\\f). On read, split on \\f to
    recover individual pages. Old single-string caches (no \\f) are automatically
    regenerated.
    """
    cache_path = pdf_path.with_suffix('.cache.txt')

    if cache_path.exists() and cache_path.stat().st_mtime >= pdf_path.stat().st_mtime:
        content = cache_path.read_text(encoding='utf-8', errors='ignore')
        if _PAGE_SEP in content:
            return content.split(_PAGE_SEP)
        # Old format (no page separators) — fall through to re-extract

    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = _extract_page_content_legacy(page)
            if page_text:
                pages.append(page_text)

    try:
        cache_path.write_text(_PAGE_SEP.join(pages), encoding='utf-8')
    except Exception:
        pass

    return pages


def _process_one_pdf_legacy(args: tuple) -> list[dict]:
    """Worker: extract one PDF and return one document dict per page."""
    pdf_path, source_url = args
    try:
        pages = _extract_pdf_pages_legacy(pdf_path)
    except Exception:
        return []

    fallback = pdf_path.stem.replace('_', ' ').replace('-', ' ')
    docs = []
    for i, page_text in enumerate(pages):
        if not page_text or len(page_text) < 100:
            continue
        docs.append({
            'id': f"pdf_{pdf_path.stem}_p{i + 1}",
            'source': f"{pdf_path.name}#p{i + 1}",   # unique per page → MAX_PER_SOURCE applies per page
            'source_type': 'pdf',
            'title': _pdf_title_from_text(page_text, fallback),
            'text': page_text,
            'url': source_url,   # original download URL for citation
            'language': 'cs'
        })
    return docs


def _extract_pdf_pages(pdf_path: Path) -> list[dict]:
    """Override the legacy cache with structured per-page JSON payloads."""
    cache_path = pdf_path.with_suffix('.cache.json')

    if cache_path.exists() and cache_path.stat().st_mtime >= pdf_path.stat().st_mtime:
        try:
            cached = json.loads(cache_path.read_text(encoding='utf-8'))
            if cached.get('version') == PDF_CACHE_VERSION and isinstance(cached.get('pages'), list):
                return cached['pages']
        except Exception:
            pass

    pages: list[dict] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, 1):
            payload = _extract_page_payload(page, page_number)
            if payload.get('text') or payload.get('tables'):
                pages.append(payload)

    try:
        cache_path.write_text(
            json.dumps({'version': PDF_CACHE_VERSION, 'pages': pages}, ensure_ascii=False),
            encoding='utf-8'
        )
    except Exception:
        pass

    return pages


def _process_one_pdf(args: tuple) -> list[dict]:
    """Build one document payload per PDF page with structured metadata."""
    pdf_path, source_url = args
    try:
        pages = _extract_pdf_pages(pdf_path)
    except Exception:
        return []

    fallback = pdf_path.stem.replace('_', ' ').replace('-', ' ')
    docs = []

    for page in pages:
        page_text = page.get('text', '')
        tables = page.get('tables', [])
        if not page_text and not tables:
            continue

        page_number = page.get('page_number', 0)
        title_source = page_text or page.get('narrative_text', '') or fallback
        title = _pdf_title_from_text(title_source, fallback)
        academic_year = _extract_academic_year(title, page_text)

        docs.append({
            'id': f"pdf_{pdf_path.stem}_p{page_number}",
            'source': f"{pdf_path.name}#p{page_number}",
            'source_type': 'pdf',
            'document_kind': 'pdf_page',
            'title': title,
            'text': page_text,
            'narrative_text': page.get('narrative_text', ''),
            'tables': tables,
            'url': source_url,
            'language': detect_language(page_text, default='cs'),
            'page_number': page_number,
            'program': _extract_program_name(title, page_text),
            'academic_year': academic_year,
            'academic_year_start': _academic_year_start(academic_year),
            'section_heading': _extract_section_heading(page.get('narrative_text', '') or page_text),
        })

    # Second pass: propagate page-1's academic year to all later pages.
    # Pages after page 1 often reference the *next* academic year (e.g.
    # "od 1. 9. 2026 zápisy pro akademický rok 2026/2027" in the 2025/2026
    # calendar), causing the per-page extractor to assign the wrong year.
    # Page 1 contains only the document title/header, so it reliably identifies
    # the PDF's own academic year.  Only override when page 1 has a valid year.
    if docs:
        page1_year       = docs[0]['academic_year']
        page1_year_start = docs[0]['academic_year_start']
        if page1_year:
            for doc in docs[1:]:
                doc['academic_year']       = page1_year
                doc['academic_year_start'] = page1_year_start

    # Calendar PDF detection: merge all pages into a single document so the
    # calendar event parser sees the full text across all pages.
    if docs and _is_calendar_pdf(docs[0].get('title', '')):
        merged_text = '\n'.join(d.get('text', '') for d in docs)
        merged = docs[0].copy()
        merged['text'] = merged_text
        merged['narrative_text'] = merged_text
        merged['tables'] = []
        merged['is_calendar'] = True
        merged['source'] = pdf_path.name  # drop #pN suffix
        return [merged]

    return docs


def load_pdfs(pdf_dir: Path, pdf_urls_file: Path = Path('fai_analysis_output/pdf_urls.txt')) -> list[dict]:
    if not HAS_PDFPLUMBER:
        return []

    if not pdf_dir.exists():
        print(f"⚠️  Složka {pdf_dir} neexistuje")
        return []

    url_map = build_pdf_url_map(pdf_urls_file)
    pdf_files = list(pdf_dir.glob('*.pdf'))
    workers = max(1, cpu_count() - 1)
    print(f"📄 Nalezeno {len(pdf_files)} PDF souborů (paralelní extrakce, {workers} jader)")

    # Warn about PDFs listed in pdf_urls.txt but missing locally
    if url_map:
        local_names = {p.name for p in pdf_files}
        missing = [name for name in url_map if name not in local_names]
        if missing:
            print(f"⚠️  CHYBÍ {len(missing)} z {len(url_map)} očekávaných PDF "
                  f"({len(missing)/len(url_map)*100:.0f}% chybí)")
            for name in missing[:10]:
                print(f"     - {name}")
            if len(missing) > 10:
                print(f"     ... a dalších {len(missing) - 10}")

    tasks = [(p, url_map.get(p.name, '')) for p in pdf_files]

    with Pool(processes=workers) as pool:
        if HAS_TQDM:
            results = list(tqdm(
                pool.imap_unordered(_process_one_pdf, tasks),
                total=len(tasks), desc="Extrakce PDF"
            ))
        else:
            results = pool.map(_process_one_pdf, tasks)

    documents = [doc for page_docs in results for doc in page_docs]  # flatten
    print(f"✅ {len(documents)} PDF stránek")
    return documents


# =============================================================================
# QDRANT — SPRÁVA KOLEKCE
# =============================================================================

def get_or_create_collection(client: QdrantClient, collection_name: str):
    existing = [c.name for c in client.get_collections().collections]

    if collection_name not in existing:
        print(f"🆕 Vytvářím novou kolekci: {collection_name}")
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": VectorParams(size=DENSE_SIZE, distance=Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(index=SparseIndexParams())
            }
        )
    else:
        print(f"✅ Připojeno ke kolekci: {collection_name}")


def get_existing_hashes(client: QdrantClient, collection_name: str) -> dict[str, str]:
    """Vrátí {string_id: content_hash} pro všechny body v kolekci."""
    hashes = {}
    offset = None

    while True:
        results, offset = client.scroll(
            collection_name=collection_name,
            with_payload=["string_id", "content_hash"],
            with_vectors=False,
            limit=1000,
            offset=offset
        )
        for point in results:
            sid = point.payload.get("string_id")
            chash = point.payload.get("content_hash")
            if sid and chash:
                hashes[sid] = chash

        if offset is None:
            break

    return hashes


# =============================================================================
# EMBEDDING A UKLÁDÁNÍ
# =============================================================================


def _build_chunk_prefix(doc: dict, extra_lines: list[str] | None = None) -> str:
    """Build a concise text prefix for a chunk.

    Only include fields that help the embedding model understand the content.
    page_category, post_type, tag_text, and URL slug are payload-only metadata
    and do NOT belong in the embedded text.
    """
    lines = []
    if doc.get('title'):
        lines.append(f"Název: {doc['title']}")
    if doc.get('program'):
        lines.append(f"Studijní program: {doc['program']}")
    if doc.get('academic_year'):
        lines.append(f"Akademický rok: {doc['academic_year']}")
    if doc.get('page_number'):
        lines.append(f"Strana: {doc['page_number']}")
    if doc.get('section_heading') and doc['section_heading'] not in doc.get('title', ''):
        lines.append(f"Sekce: {doc['section_heading']}")
    if extra_lines:
        lines.extend(line for line in extra_lines if line)
    return '\n'.join(lines)


def _try_split_person_history(text: str, page_title: str) -> list[dict] | None:
    """
    For a single-person org page (exactly 1 Telefon: + history markers like
    'Druhým jmenovaným…'), split the blob into two clean chunks:
      'current' — contact card with role sentence and contacts
      'history' — predecessor list with year ranges
    Returns None when the pattern is not detected (falls through to normal parsing).
    """
    if text.count('Telefon:') != 1:
        return None
    hist_match = _HISTORY_SPLIT_RE.search(text)
    if not hist_match:
        return None

    current_part = text[:hist_match.start()].strip()
    history_part = text[hist_match.start():].strip()

    # Extract contact fields from current_part
    telefon  = _PHONE_RE.search(current_part)
    mobil    = _MOBILE_RE.search(current_part)
    email    = _EMAIL_FIELD_RE.search(current_part)
    kancelar = _OFFICE_RE.search(current_part)
    vede_od  = _VEDE_OD_RE.search(current_part) or _VEDE_OD_RE.search(history_part[:300])

    # Extract name + role from text before "Telefon:"
    pre_phone = current_part[:current_part.find('Telefon:')].strip()
    role_match = _KNOWN_ROLES_RE.search(pre_phone)
    if role_match:
        role = role_match.group(1)
        name = pre_phone[:role_match.start()].strip()
    else:
        parts = pre_phone.rsplit(None, 1)
        name, role = (parts[0].strip(), parts[1].strip()) if len(parts) == 2 else (pre_phone, '')

    # Build current-person chunk text
    lines = [f"Stránka: {page_title}", ""]
    if name and role:
        lines.append(f"{name} je {role.lower()} {page_title}.")
    elif name:
        lines.append(name)
    if vede_od:
        lines.append(f"Ve funkci od: {vede_od.group(1)}.")
    lines += ["", "Kontakt:"]
    if telefon:
        lines.append(f"Telefon: {telefon.group(1).strip()}")
    if mobil:
        lines.append(f"Mobil: {mobil.group(1).strip()}")
    if email:
        lines.append(f"E-mail: {email.group(1).strip()}")
    if kancelar:
        lines.append(f"Kancelář: {kancelar.group(1).strip()}")
    current_text = "\n".join(lines).strip()

    # Build history chunk text
    history_entries = _HIST_ENTRY_RE.findall(history_part)
    history_text = ""
    if history_entries:
        hist_lines = [f"Stránka: Historie – {page_title}", ""]
        for year_range, pred_name in history_entries:
            hist_lines.append(f"{year_range}: {pred_name.strip()}")
        history_text = "\n".join(hist_lines).strip()

    chunks: list[dict] = [
        {'suffix': 'current', 'text': current_text, 'meta': {'content_kind': 'contact_page'}},
    ]
    if history_text:
        chunks.append({'suffix': 'history', 'text': history_text, 'meta': {'content_kind': 'web_page'}})
    return chunks


def _build_document_chunks(doc: dict) -> list[dict]:
    raw_chunks = []

    # ── Prebuilt chunks (e.g. scraped study programs) — no further splitting ─
    if doc.get('_prebuilt_chunk'):
        return [{
            'suffix': 'chunk_0',
            'text': doc.get('text', ''),
            'meta': {'content_kind': doc.get('document_kind', 'content')},
        }]

    prefix = _build_chunk_prefix(doc)

    # ── Calendar PDF: structured event chunks ──────────────────────────────
    if doc.get('is_calendar'):
        academic_year = doc.get('academic_year', '')
        events = _parse_calendar_events(doc.get('text', ''), academic_year)
        for i, event in enumerate(events):
            raw_chunks.append({
                'suffix': f'event_{i}',
                'text': event['text'],
                'meta': {
                    'content_kind': 'calendar_event',
                    'event_type': event['event_type'],
                    'semester': event['semester'],
                    'date_start': event.get('date_start', ''),
                    'date_end': event.get('date_end', ''),
                },
            })
        if not raw_chunks:
            # Parser produced nothing — fall through to generic chunking
            pass
        else:
            return raw_chunks

    # Single-person org pages (dean, vice-dean, rector…): split into
    # a clean 'current' contact chunk and a separate 'history' chunk.
    if doc.get('document_kind') == 'contact_page':
        parsed = _try_split_person_history(doc.get('text', ''), doc.get('title', ''))
        if parsed:
            for chunk_info in parsed:
                chunk_text_val = clean_text(
                    chunk_info['text'], preserve_lines=True, keep_pipes=True,
                )
                if chunk_text_val:
                    raw_chunks.append({
                        'suffix': chunk_info['suffix'],
                        'text': chunk_text_val,
                        'meta': chunk_info['meta'],
                    })
            return raw_chunks

    contact_group_cards = parse_contact_group_cards(doc.get('text', ''))
    contact_cards = parse_contact_cards(doc.get('text', ''))

    if contact_group_cards or contact_cards:
        for group_index, card in enumerate(contact_group_cards):
            chunk_value = clean_text(
                '\n\n'.join(part for part in (prefix, card) if part),
                preserve_lines=True,
                keep_pipes=True,
            )
            if chunk_value:
                raw_chunks.append({
                    'suffix': f'group_{group_index}',
                    'text': chunk_value,
                    'meta': {
                        'content_kind': 'contact_group',
                        'row_index': group_index + 1,
                    },
                })

        for card_index, card in enumerate(contact_cards):
            chunk_value = clean_text(
                '\n\n'.join(part for part in (prefix, card) if part),
                preserve_lines=True,
                keep_pipes=True,
            )
            if chunk_value:
                raw_chunks.append({
                    'suffix': f'card_{card_index}',
                    'text': chunk_value,
                    'meta': {'content_kind': 'contact_card', 'row_index': card_index + 1},
                })
        return raw_chunks

    # Section-aware chunking: each section gets its own heading label
    doc_year = doc.get('academic_year_start', 0)
    content_sections = doc.get('content_sections')
    used_sections = False
    if content_sections and not doc.get('tables'):
        for sec_index, section in enumerate(content_sections):
            sec_heading = section.get('heading', '')
            sec_text = section.get('text', '')
            if not sec_text:
                continue
            # Build a section-specific prefix with the correct heading
            sec_doc = dict(doc)
            if sec_heading:
                sec_doc['section_heading'] = sec_heading
            else:
                sec_doc.pop('section_heading', None)
            sec_prefix = _build_chunk_prefix(sec_doc)
            # Chunk-local year: extract from this section's text
            sec_year_label = _extract_academic_year(sec_text)
            sec_year_start = _academic_year_start(sec_year_label) if sec_year_label else 0
            for chunk_index, chunk in enumerate(chunk_text(sec_text)):
                chunk_value = clean_text(
                    '\n\n'.join(part for part in (sec_prefix, chunk) if part),
                    preserve_lines=True,
                    keep_pipes=True,
                )
                if chunk_value:
                    chunk_meta = {
                        'content_kind': doc.get('document_kind', 'content'),
                        'section_heading': sec_heading,
                    }
                    # Store chunk-local year if it differs from page-level
                    chunk_local_year = sec_year_start or doc_year
                    if chunk_local_year and chunk_local_year != doc_year:
                        chunk_meta['chunk_year_start'] = chunk_local_year
                    raw_chunks.append({
                        'suffix': f'sec{sec_index}_chunk_{chunk_index}',
                        'text': chunk_value,
                        'meta': chunk_meta,
                    })
        used_sections = bool(raw_chunks)

    # Generic narrative path (no sections, or section chunking produced nothing)
    if not used_sections:
        narrative_text = doc.get('narrative_text') or doc.get('text', '')
        if narrative_text:
            for chunk_index, chunk in enumerate(chunk_text(narrative_text)):
                chunk_value = clean_text(
                    '\n\n'.join(part for part in (prefix, chunk) if part),
                    preserve_lines=True,
                    keep_pipes=True,
                )
                if chunk_value:
                    # Chunk-local year from this chunk's text
                    chunk_year_label = _extract_academic_year(chunk)
                    chunk_year_start = _academic_year_start(chunk_year_label) if chunk_year_label else 0
                    chunk_meta = {'content_kind': doc.get('document_kind', 'content')}
                    if chunk_year_start and chunk_year_start != doc_year:
                        chunk_meta['chunk_year_start'] = chunk_year_start
                    raw_chunks.append({
                        'suffix': f'chunk_{chunk_index}',
                        'text': chunk_value,
                        'meta': chunk_meta,
                    })

    for table in doc.get('tables', []):
        header_text = table.get('header_text', '')
        table_section = table.get('section_heading', '')
        rows = table.get('rows', [])
        extra_lines = []
        if table_section:
            extra_lines.append(f"Sekce: {table_section}")
        if header_text:
            extra_lines.append(f"Hlavička tabulky: {header_text}")

        is_web = doc.get('source_type') != 'pdf'
        if is_web and len(rows) <= TABLE_GROUP_MAX_ROWS:
            # Small web table → one self-contained group chunk with all rows
            # Prefer Markdown table format (preserves row/column structure for LLM)
            rows_body = table.get('markdown_table') or '\n'.join(
                row.get('labeled_text') or row.get('text', '')
                for row in rows
                if row.get('labeled_text') or row.get('text', '')
            )
            group_text = clean_text(
                '\n\n'.join(part for part in (_build_chunk_prefix(doc, extra_lines), rows_body) if part),
                preserve_lines=True,
                keep_pipes=True,
            )
            if group_text:
                raw_chunks.append({
                    'suffix': f"table_{table.get('table_index', 0)}_group",
                    'text': group_text,
                    'meta': {
                        'content_kind': 'html_table_group',
                        'table_index': table.get('table_index', 0),
                        'table_header': header_text[:200],
                        'table_section': table_section[:120],
                        'row_count': len(rows),
                    },
                })
        else:
            # Large table or PDF → per-row chunks
            for row in rows:
                kind     = 'pdf_table_row' if doc.get('source_type') == 'pdf' else 'html_table_row'
                row_body = row.get('labeled_text') or row.get('text', '')
                suffix   = f"table_{table.get('table_index', 0)}_row_{row.get('row_index', 0)}"
                meta     = {
                    'content_kind': kind,
                    'table_index':  table.get('table_index', 0),
                    'table_header': header_text[:200],
                    'row_index':    row.get('row_index', 0),
                }

                # Study-plan tables: subject-centric chunk (subject name first)
                if kind == 'pdf_table_row' and _is_study_plan_table(header_text):
                    sp_text = _format_study_plan_row(row_body, doc, header_text)
                    if sp_text:
                        raw_chunks.append({'suffix': suffix, 'text': sp_text, 'meta': meta})
                        continue  # skip generic path

                # Generic path (non-study-plan tables or parse failure)
                row_text = clean_text(
                    '\n\n'.join(part for part in (_build_chunk_prefix(doc, extra_lines), row_body) if part),
                    preserve_lines=True,
                    keep_pipes=True,
                )
                if row_text:
                    raw_chunks.append({'suffix': suffix, 'text': row_text, 'meta': meta})

    if raw_chunks:
        return raw_chunks

    fallback_text = doc.get('text', '')
    for chunk_index, chunk in enumerate(chunk_text(fallback_text)):
        chunk_value = clean_text(
            '\n\n'.join(part for part in (prefix, chunk) if part),
            preserve_lines=True,
            keep_pipes=True,
        )
        if chunk_value:
            raw_chunks.append({
                'suffix': f'chunk_{chunk_index}',
                'text': chunk_value,
                'meta': {'content_kind': doc.get('document_kind', 'content')},
            })

    return raw_chunks


def _chunk_metadata(doc: dict, local_index: int, total_chunks: int, extra_meta: dict) -> dict:
    meta = {
        'source': doc['source'],
        'source_type': doc['source_type'],
        'document_kind': doc.get('document_kind', 'document'),
        'title': doc['title'][:200],
        'url': doc.get('url', ''),
        'chunk_index': local_index,
        'total_chunks': total_chunks,
        'language': doc.get('language', 'cs'),
    }

    optional_keys = (
        'post_type',
        'published_at',
        'modified_at',
        'academic_year',
        'academic_year_start',
        'program',
        'page_number',
        'section_heading',
        'is_news',
        'is_archive',
        'tag_text',
        'page_category',
    )
    for key in optional_keys:
        value = doc.get(key)
        if value not in ('', None, [], False, 0):
            meta[key] = value

    tags = doc.get('tags')
    if tags:
        meta['tags'] = tags

    for key, value in extra_meta.items():
        if value not in ('', None, []):
            meta[key] = value
        elif key in meta and value == '':
            # Explicitly clear a key when extra_meta sets it to ''
            # (e.g. section_heading='' for intro sections without a heading)
            del meta[key]

    return meta


def process_documents(
    documents: list[dict],
    dense_model: SentenceTransformer,
    sparse_model: SparseTextEmbedding,
    client: QdrantClient,
    collection_name: str,
    existing_hashes: dict[str, str]
) -> tuple[int, int, int, set[str]]:
    """Build stable, metadata-rich chunks and upsert only changed payloads."""
    all_chunks = []
    all_chunk_ids = set()

    iterator = tqdm(documents, desc="Chunking") if HAS_TQDM else documents
    for doc in iterator:
        raw_chunks = _build_document_chunks(doc)
        total_chunks = len(raw_chunks)

        for local_index, chunk_info in enumerate(raw_chunks):
            chunk_text_value = chunk_info['text']
            if not chunk_text_value:
                continue

            chunk_id = f"{doc['id']}_{chunk_info['suffix']}"
            meta = _chunk_metadata(doc, local_index, total_chunks, chunk_info.get('meta', {}))
            content_hash = hash_payload({
                'schema': CHUNK_SCHEMA_VERSION,
                'text': chunk_text_value,
                'meta': meta,
            })

            all_chunk_ids.add(chunk_id)
            all_chunks.append((chunk_id, chunk_text_value, meta, content_hash))

    print(f"   Celkem chunků: {len(all_chunks)}")

    to_upsert = [
        (cid, txt, meta, h) for cid, txt, meta, h in all_chunks
        if existing_hashes.get(cid) != h
    ]
    skipped = len(all_chunks) - len(to_upsert)
    print(f"   K upsertování: {len(to_upsert)} | Přeskočeno (cache): {skipped}")

    if not to_upsert:
        return 0, 0, skipped, all_chunk_ids

    added = 0
    updated = 0

    batch_range = range(0, len(to_upsert), BATCH_SIZE)
    if HAS_TQDM:
        batch_range = tqdm(list(batch_range), desc="Embedding & upsert")

    for i in batch_range:
        batch = to_upsert[i:i + BATCH_SIZE]
        _, batch_texts, _, _ = zip(*batch)

        dense_embs = dense_model.encode(list(batch_texts), batch_size=BATCH_SIZE, show_progress_bar=False).tolist()
        sparse_embs = list(sparse_model.embed(list(batch_texts)))

        points = []
        for j, (chunk_id, text, meta, content_hash) in enumerate(batch):
            if chunk_id in existing_hashes:
                updated += 1
            else:
                added += 1

            sp = sparse_embs[j]
            points.append(PointStruct(
                id=stable_uuid(chunk_id),
                vector={
                    "dense": dense_embs[j],
                    "sparse": SparseVector(
                        indices=sp.indices.tolist(),
                        values=sp.values.tolist()
                    )
                },
                payload={
                    **meta,
                    "text": text,
                    "string_id": chunk_id,
                    "content_hash": content_hash
                }
            ))

        client.upsert(collection_name=collection_name, points=points)

    return added, updated, skipped, all_chunk_ids


def delete_removed_chunks(
    client: QdrantClient,
    collection_name: str,
    existing_hashes: dict[str, str],
    current_chunk_ids: set[str]
) -> int:
    """Smaže chunky dokumentů, které již nejsou v aktuálním exportu."""
    to_delete = [
        stable_uuid(sid)
        for sid in existing_hashes
        if sid not in current_chunk_ids
    ]

    if not to_delete:
        return 0

    for i in range(0, len(to_delete), 1000):
        client.delete(
            collection_name=collection_name,
            points_selector=PointIdsList(points=to_delete[i:i + 1000])
        )

    return len(to_delete)


# =============================================================================
# TEST VYHLEDÁVÁNÍ
# =============================================================================

def test_search(
    client: QdrantClient,
    dense_model: SentenceTransformer,
    sparse_model: SparseTextEmbedding,
    collection_name: str
):
    queries = [
        "přijímací řízení bakalářské studium",
        "státní závěrečné zkoušky",
        "kontakt děkan"
    ]

    print("\n🧪 Testovací dotazy (hybrid search):")
    print("-" * 50)

    for query in queries:
        print(f"\n🔍 '{query}'")
        dense_vec = dense_model.encode([query]).tolist()[0]
        sparse_vec = list(sparse_model.embed([query]))[0]

        results = client.query_points(
            collection_name=collection_name,
            prefetch=[
                Prefetch(query=dense_vec, using="dense", limit=10),
                Prefetch(
                    query=SparseVector(
                        indices=sparse_vec.indices.tolist(),
                        values=sparse_vec.values.tolist()
                    ),
                    using="sparse",
                    limit=10
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=3,
            with_payload=True
        )

        for k, point in enumerate(results.points, 1):
            title = point.payload.get('title', 'N/A')[:50]
            text_snippet = point.payload.get('text', '')[:100]
            print(f"   {k}. (score: {point.score:.4f}) {title}")
            print(f"      {text_snippet}...")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Qdrant RAG pipeline pro FAI UTB (inkrementální aktualizace)'
    )
    parser.add_argument('--content', default='fai_analysis_output/usable_content.json',
                        help='Cesta k usable_content.json (ES export)')
    parser.add_argument('--pdfs', default='downloaded_pdfs',
                        help='Složka s PDF soubory')
    parser.add_argument('--output', default=QDRANT_DB_PATH,
                        help='Cesta k Qdrant databázi')
    parser.add_argument('--collection', default=COLLECTION_NAME,
                        help='Název kolekce')
    parser.add_argument('--reset', action='store_true',
                        help='Smaž celou databázi a přebuduj od začátku')
    args = parser.parse_args()

    print("=" * 60)
    print("QDRANT RAG PIPELINE — FAI UTB")
    print("=" * 60)

    # Inicializace modelů
    print("\n🤖 Načítám dense embedding model...")
    print(f"   Dense device: {EMBEDDING_DEVICE} ({EMBEDDING_DEVICE_REASON})")
    dense_model = SentenceTransformer(DENSE_MODEL, device=EMBEDDING_DEVICE)

    print("🤖 Načítám sparse model (BM25)...")
    sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL)

    # Připojení k Qdrant
    qdrant_url = os.getenv("QDRANT_URL")
    if qdrant_url:
        print(f"\n💾 Připojuji se k Qdrant serveru: {qdrant_url}")
        client = QdrantClient(url=qdrant_url)
    else:
        print(f"\n💾 Připojuji se k Qdrant (lokální soubor): {args.output}")
        client = QdrantClient(path=args.output)

    if args.reset:
        print("⚠️  Reset: mažu existující kolekci...")
        try:
            client.delete_collection(args.collection)
        except Exception:
            pass

    get_or_create_collection(client, args.collection)

    # Načti existující hashe (pro inkrementální porovnání)
    print("\n🔍 Načítám existující hashe z databáze...")
    existing_hashes = get_existing_hashes(client, args.collection)
    print(f"   Existující chunků v DB: {len(existing_hashes)}")

    # Načti dokumenty z nového exportu
    print("\n📥 Načítám dokumenty...")
    all_documents = []
    all_documents.extend(load_web_content(Path(args.content)))
    all_documents.extend(load_pdfs(Path(args.pdfs)))

    # Scrape study programs from UTB website
    try:
        from scrape_programs import build_program_chunks
        print("\n🎓 Stahuji studijní programy z UTB...")
        program_docs = build_program_chunks()
        all_documents.extend(program_docs)
        print(f"   Načteno studijních programů: {len(program_docs)}")
    except Exception as e:
        print(f"⚠️  Nepodařilo se stáhnout studijní programy: {e}")
        print("   (pokračuji bez nich)")

    if not all_documents:
        print("❌ Žádné dokumenty k zpracování!")
        sys.exit(1)

    print(f"\n📊 Celkem kvalitních dokumentů: {len(all_documents)}")

    # Inkrementální zpracování
    print("\n🔢 Zpracovávám dokumenty...")
    added, updated, skipped, current_ids = process_documents(
        all_documents, dense_model, sparse_model,
        client, args.collection, existing_hashes
    )

    # Smaž dokumenty, které zmizely z exportu
    deleted = delete_removed_chunks(client, args.collection, existing_hashes, current_ids)

    # Souhrn
    total = client.count(collection_name=args.collection).count
    print("\n" + "=" * 60)
    print("✅ HOTOVO!")
    print("=" * 60)
    print(f"   Přidáno:       {added}")
    print(f"   Aktualizováno: {updated}")
    print(f"   Přeskočeno:    {skipped}  (beze změny — cache)")
    print(f"   Smazáno:       {deleted}")
    print(f"   Celkem chunků v DB: {total}")

    test_search(client, dense_model, sparse_model, args.collection)


if __name__ == '__main__':
    main()
