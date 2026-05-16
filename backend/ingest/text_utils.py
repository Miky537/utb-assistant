"""Text cleaning, chunking, date and calendar parsing, language detection."""

import datetime
import re
import unicodedata
from collections import Counter

try:
    import nltk
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab', quiet=True)
    from nltk.tokenize import sent_tokenize as _sent_tokenize
    _NLTK_AVAILABLE = True
except ImportError:
    _NLTK_AVAILABLE = False
    _sent_tokenize = None

try:
    import simplemma as _simplemma
    _SIMPLEMMA_AVAILABLE = True
except ImportError:
    _simplemma = None
    _SIMPLEMMA_AVAILABLE = False

from backend.constants import CZECH_STOPWORDS


# Remove Czech stopwords (used by BM25 encoding).
def strip_stopwords(text: str) -> str:
    if not text:
        return text
    tokens = re.split(r'(\W+)', text)
    return ''.join(
        token for token in tokens
        if not re.match(r'\w+', token) or token.lower() not in CZECH_STOPWORDS
    )


# Strip Czech diacritics while preserving case.
def strip_diacritics(text: str) -> str:
    if not text:
        return text
    nfd = unicodedata.normalize('NFD', text)
    return ''.join(ch for ch in nfd if not unicodedata.combining(ch))


# Replace each Czech word with its base form (for the BM25 lemma index).
def lemmatize_text(text: str) -> str:
    if not _SIMPLEMMA_AVAILABLE or not text:
        return text
    tokens = re.split(r'(\W+)', text)
    result = []
    for token in tokens:
        if re.match(r'\w+', token):
            result.append(_simplemma.lemmatize(token, lang='cs'))
        else:
            result.append(token)
    return ''.join(result)


from backend.constants import (
    MIN_CONTENT_LENGTH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    SECTION_CHUNK_SIZE,
)


# A <td>…</td> whose only content is a dash variant ("-", "–", "—", or the entities
# &#8211;/&ndash;/&mdash;) is a "no entry / closed" cell. Without this rewrite, the
# generic tag-strip leaves a bare hyphen surrounded by adjacent cells' text, which
# in a hours table reads as a time-range separator instead of "closed". We replace
# such cells with an explicit Czech marker so retrieval + LLM generation can tell
# closed days apart from open ones.
_DASH_TD_RE = re.compile(
    r'(?is)<td[^>]*>\s*(?:&#8211;|&ndash;|&mdash;|[-–—])\s*</td>'
)


# Strip HTML tags, shortcodes, entities; optionally keep line breaks.
def clean_html(text: str, preserve_lines: bool = False) -> str:
    if not text:
        return ""
    # WordPress shortcodes start lowercase; preserves [DŮLEŽITÉ], numeric refs [1].
    text = re.sub(r'\[/?[a-z][a-z0-9_-]*(?:\s[^\]]{0,200})?\]', ' ', text)
    # Preserve headings as markdown markers before stripping tags.
    text = re.sub(r'(?i)<h1[^>]*>(.*?)</h1>', r'\n\n# \1\n\n', text)
    text = re.sub(r'(?i)<h2[^>]*>(.*?)</h2>', r'\n\n## \1\n\n', text)
    text = re.sub(r'(?i)<h3[^>]*>(.*?)</h3>', r'\n\n### \1\n\n', text)
    text = re.sub(r'(?i)<h[456][^>]*>(.*?)</h[456]>', r'\n\n#### \1\n\n', text)
    text = re.sub(r'(?i)<br\s*/?>', '\n', text)
    text = re.sub(r'(?i)</(?:p|div|section|article|li|tr|h[1-6])\s*>', '\n', text)
    # Replace dash-only table cells with an explicit marker before the generic
    # tag-strip; row-end newlines from the rule above keep the marker row-local.
    text = _DASH_TD_RE.sub('<td>[prázdná buňka]</td>', text)
    # Strip inline formatting tags WITHOUT adding a space so "2026/2<strong>7</strong>"
    # becomes "2026/27" not "2026/2 7".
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


# Clean HTML and strip special characters, keeping Czech letters and punctuation.
def clean_text(text: str, preserve_lines: bool = False, keep_pipes: bool = False) -> str:
    text = clean_html(text, preserve_lines=preserve_lines)
    # Stitch year-range slashes split by inline HTML tags: "2026/2 7" -> "2026/27".
    text = re.sub(r'(\d{4})/(\d)\s+(\d)\b', r'\1/\2\3', text)
    # Allow "/" so "2026/27" and "2026/2027" survive.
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


# True if the text has enough unique words and isn't boilerplate.
def is_meaningful(text: str, title: str = "") -> bool:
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


# Deduplicate and sort tags, limit to 20.
def _normalize_tags(tags: list[str]) -> list[str]:
    return sorted({tag.strip() for tag in tags if tag and tag.strip()})[:20]


# True if the page is just a wrapper around a PDF download.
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


# Fixed-size sliding window over words; fallback when NLTK is unavailable.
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


# Split text at sentence boundaries (NLTK) with word overlap.
def _split_into_sentence_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    if not _NLTK_AVAILABLE or not text.strip():
        return _split_word_window(text.split(), chunk_size, overlap)

    sentences = _sent_tokenize(text, language='czech')
    if len(sentences) <= 1:
        return _split_word_window(text.split(), chunk_size, overlap)

    chunks: list[str] = []
    current_sentences: list[str] = []
    current_word_count = 0
    overlap_prefix: list[str] = []

    for sentence in sentences:
        s_words = sentence.split()
        s_len = len(s_words)

        if current_word_count + s_len > chunk_size and current_sentences:
            chunk_text = ' '.join(overlap_prefix + current_sentences).strip()
            if chunk_text:
                chunks.append(chunk_text)
            tail_words = ' '.join(current_sentences).split()
            overlap_prefix = tail_words[-overlap:] if len(tail_words) > overlap else tail_words
            current_sentences = []
            current_word_count = 0

        current_sentences.append(sentence)
        current_word_count += s_len

    if current_sentences:
        chunk_text = ' '.join(overlap_prefix + current_sentences).strip()
        if chunk_text:
            chunks.append(chunk_text)

    return chunks if chunks else _split_word_window(text.split(), chunk_size, overlap)


# Regexes for single-person org pages (dean, vice-dean, rector, ...).
_HISTORY_SPLIT_RE = re.compile(
    r'(?:Prvním|Druhým|Třetím|Čtvrtým|Pátým|[A-ZÁČĎÉÍÓŘŠŮÚŽ]\w+ím)\s+jmenovaným',
    re.UNICODE,
)
_VEDE_OD_RE     = re.compile(r'vede\s+\w+\s+od\s+(\d{1,2}\.\d{1,2}\.\d{4})')

# Czech titles contain periods (Ph.D., CSc.) so stop at " . " not first dot.
_HIST_ENTRY_RE  = re.compile(
    r'v\s+letech\s+(\d{4}[-–]\d{4})\s+(.+?)(?=\s+\.\s|\Z)',
    re.UNICODE | re.DOTALL,
)
_PHONE_RE       = re.compile(r'Telefon:\s*(\+?[\d\s]+)')
_MOBILE_RE      = re.compile(r'Mobil:\s*(\+?[\d\s]+)')
_EMAIL_FIELD_RE = re.compile(r'E-mail:\s*([\w.@\-]+)')
_OFFICE_RE      = re.compile(r'Kancelář:\s*([\w/]+)')
_KNOWN_ROLES_RE = re.compile(
    r'\b(Děkan|Proděkan|Rektor|Prorektor|Kvestor|Ředitel|Tajemník|Vedoucí)\b',
    re.UNICODE,
)

# Split a contact list page into individual person cards.
def parse_contact_cards(text: str) -> list[str]:
    if text.count('Telefon:') < 2:
        return []

    # Office codes like "U51/806", "U51 806", "U5 A518".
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

        card_text = SECTION_HEADERS.sub('', card_text.strip())

        if card_text.strip():
            cards.append(card_text.strip())

    return cards


# Extract department-level contacts (e.g. "Studijní oddělení – studium@fai.utb.cz").
def parse_contact_group_cards(text: str) -> list[str]:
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


# Find the most recent academic year string (e.g. "2025/2026") in the texts.
_ACADEMIC_YEAR_RE = re.compile(r'(20\d{2})\s*[/\-]\s*(20\d{2}|\d{2})\b')


def _extract_academic_year(*texts: str) -> str:
    """Extract the latest academic-year label of the form `YYYY/YYYY` or `YYYY/YY`.

    Returns the canonical full form (e.g. `"2021/2022"`) and rejects non-consecutive
    pairs so spurious patterns like `"2019 - 31"` don't match.
    """
    best_label = ""
    best_start = 0
    for text in texts:
        if not text:
            continue
        for match in _ACADEMIC_YEAR_RE.finditer(text):
            start_year = int(match.group(1))
            end_raw = match.group(2)
            end_year = int(end_raw) if len(end_raw) == 4 else 2000 + int(end_raw)
            if end_year != start_year + 1:
                continue
            if start_year > best_start:
                best_label = f"{start_year}/{end_year}"
                best_start = start_year
    return best_label


# Start year from "2025/2026" -> 2025, or 0.
def _academic_year_start(label: str) -> int:
    match = re.match(r'(20\d{2})/(20\d{2})', label or "")
    return int(match.group(1)) if match else 0


# Try to extract a study programme name from text.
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


# Detect Czech vs English based on keyword frequency.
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


_HEADING_RE = re.compile(r'^(#{1,4}\s+.+)$', re.MULTILINE)


# Split text into (heading, body) pairs by markdown headings.
def _split_by_headings(text: str) -> list[tuple[str, str]]:
    parts = _HEADING_RE.split(text)
    # With a capturing group: [pre, h1, body1, h2, body2, ...]
    if len(parts) == 1:
        return [('', text)]

    sections: list[tuple[str, str]] = []
    pre = parts[0].strip()
    if pre:
        sections.append(('', pre))

    for i in range(1, len(parts), 2):
        heading = parts[i].strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ''
        sections.append((heading, body))

    return sections


# Accumulate paragraph blocks into chunks fitting within chunk_size words.
def _chunk_blocks(blocks: list[str], chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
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
            chunks.extend(_split_into_sentence_chunks(block, chunk_size, overlap))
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


# Split text into overlapping chunks respecting markdown headings.
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = clean_text(text, preserve_lines=True)
    if not text:
        return []

    sections = _split_by_headings(text)

    if len(sections) > 1 or sections[0][0]:
        chunks: list[str] = []
        for heading, body in sections:
            if not body and not heading:
                continue
            if not body:
                chunks.append(heading)
                continue
            blocks = [b.strip() for b in re.split(r'\n{2,}', body) if b.strip()]
            if not blocks:
                if heading:
                    chunks.append(heading)
                continue
            section_chunks = _chunk_blocks(blocks, chunk_size, overlap)
            if section_chunks and heading:
                section_chunks[0] = heading + '\n\n' + section_chunks[0]
            chunks.extend(section_chunks)
        return chunks

    blocks = [block.strip() for block in re.split(r'\n{2,}', text) if block.strip()]
    if not blocks:
        return []
    if len(blocks) == 1:
        return _split_into_sentence_chunks(blocks[0], chunk_size, overlap)

    return _chunk_blocks(blocks, chunk_size, overlap)


# Split a parent chunk into smaller child chunks for retrieval precision.
def split_into_children(parent_text: str,
                        child_size: int = 120,
                        child_overlap: int = 20) -> list[str]:
    words = parent_text.split()
    if len(words) <= child_size:
        return [parent_text]
    children: list[str] = []
    start = 0
    while start < len(words):
        end = start + child_size
        children.append(' '.join(words[start:end]))
        start = end - child_overlap
    return children


_URL_CATEGORY_PATTERNS = [
    # Most specific first — first match wins. Patterns are anchored on real
    # URL prefixes observed in the ES export (fai.utb.cz/utb-fai-2025-05-12.json),
    # not aspirational ones. Original tuple matched <12 % of pages.
    (r'/studium/studijni-oddeleni/', 'study_office'),
    (r'/studium/stipendia/',         'scholarship'),
    (r'/studium/prijimaci-rizeni/',  'admissions'),
    (r'/studium/harmonogram/',       'schedule'),
    (r'/studium/',                   'study'),
    (r'/o-fakulte/[^/]+/[^/]*organy', 'faculty_organs'),
    (r'/o-fakulte/',                 'about'),
    (r'/organy-fakulty/',            'faculty_organs'),
    (r'/kolegium-dekana/',           'dean_board'),
    (r'/lide/',                      'staff'),
    (r'/aktuality-akce/',            'news'),
    (r'/aktuality/',                 'news'),
    (r'/novinky/',                   'news'),
    (r'/kalendar/',                  'calendar'),
    (r'/student/',                   'student'),
    (r'/veda-a-vyzkum/',             'research'),
    (r'/veda/',                      'research'),
    (r'/spoluprace/',                'cooperation'),
    (r'/absolvent/',                 'alumni'),
]

# Categorize a page by its URL path (study_office, admissions, news, ...).
def _page_category(url: str) -> str:
    for pattern, category in _URL_CATEGORY_PATTERNS:
        if re.search(pattern, url):
            return category
    return ''


# True if the page is an archive or regulation-history listing.
def _is_archive_page(url: str, title: str) -> bool:
    url_lower = (url or '').lower()
    title_lower = (title or '').lower()
    return bool(
        re.search(r'/archiv', url_lower)
        or 'archiv' in title_lower
        or re.search(r'/projedna[vn]', url_lower)
    )


_LOW_PRIORITY_TITLE_PATTERNS = (
    'zápis ze zasedání', 'zapis ze zasedani',
    'akademický senát', 'akademicky senat',
    'kolegium děkana', 'kolegium dekana',
    'usnesení senátu', 'usneseni senatu',
    'jednání senátu', 'jednani senatu',
    'schůze senátu', 'schuze senatu',
)

_LOW_PRIORITY_CATEGORIES = frozenset({'faculty_organs', 'dean_board'})


# True for governance pages (senate minutes, dean's board).
def _is_low_priority_page(url: str, title: str, page_category: str) -> bool:
    if page_category in _LOW_PRIORITY_CATEGORIES:
        return True
    title_lower = (title or '').lower()
    url_lower = (url or '').lower()
    return any(p in title_lower or p in url_lower for p in _LOW_PRIORITY_TITLE_PATTERNS)


# Strip diacritics and lowercase for keyword matching.
def _normalize_for_match(text: str) -> str:
    nfkd = unicodedata.normalize('NFKD', text)
    return ''.join(c for c in nfkd if not unicodedata.combining(c)).lower()


# True if the PDF title matches "Časový plán výuky" (academic calendar).
def _is_calendar_pdf(title: str) -> bool:
    t = _normalize_for_match(title)
    return 'casovy' in t and 'plan' in t and 'vyuk' in t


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

# Matches DD. M. YYYY (day 1-31, month 1-12, year 20xx).
_DATE_RE = re.compile(r'(\d{1,2})\.\s*(\d{1,2})\.\s*(20\d{2})')

# Matches DD. M. YYYY - DD. M. YYYY.
_DATE_RANGE_RE = re.compile(
    r'(\d{1,2})\.\s*(\d{1,2})\.\s*(20\d{2})'
    r'\s*[-–]\s*'
    r'(\d{1,2})\.\s*(\d{1,2})\.\s*(20\d{2})'
)


# Parse a Czech date like "12. 9. 2025" into a datetime.date.
def _parse_czech_date(text: str) -> datetime.date | None:
    m = _DATE_RE.search(text)
    if not m:
        return None
    try:
        return datetime.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    except ValueError:
        return None


# Format date as "12. září 2025".
def _format_czech_date(d: datetime.date) -> str:
    return f"{d.day}. {_CZECH_MONTH_NAMES[d.month]} {d.year}"


# Order matters: more specific patterns first. Keywords are NFKD-normalised.
_EVENT_TYPE_RULES: list[tuple[str, list[str]]] = [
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


# Classify event description into a type (exam_period, holidays, enrollment, ...).
def _classify_calendar_event(description: str) -> str:
    norm = _normalize_for_match(description)
    for event_type, keywords in _EVENT_TYPE_RULES:
        if any(kw in norm for kw in keywords):
            return event_type
    return 'other'


_SEMESTER_LABELS = {'winter': 'zimním semestru', 'summer': 'letním semestru'}


# Turn a calendar event into a readable Czech sentence.
def _calendar_event_to_sentence(
    description: str,
    academic_year: str,
    semester: str,
    start: datetime.date | None,
    end: datetime.date | None,
    event_type: str,
) -> str:
    sem_label = _SEMESTER_LABELS.get(semester, '')
    year_label = f"akademického roku {academic_year}" if academic_year else ""

    paren_match = re.search(r'\([^)]+\)', description)
    paren_note = f" {paren_match.group()}" if paren_match else ""
    desc_clean = re.sub(r'\([^)]*\)', '', description).strip().rstrip('.')
    # Truncate at first sentence boundary (period + uppercase letter).
    _sent_end = re.search(r'\.\s+[A-ZÁÉÍÓÚŮÝĚŠČŘŽŤŇĎ]', desc_clean)
    if _sent_end:
        desc_clean = desc_clean[:_sent_end.start()]
    desc_clean = re.sub(r'\s{2,}', ' ', desc_clean).strip().rstrip('.')

    if event_type == 'semester':
        if start and end:
            return f"{desc_clean} {year_label} probíhá od {_format_czech_date(start)} do {_format_czech_date(end)}."
        if start:
            return f"{desc_clean} {year_label} začíná {_format_czech_date(start)}."
        return f"{desc_clean} {year_label}."

    if event_type == 'no_classes' and start:
        reason = paren_note.strip() if paren_note else ""
        reason_part = f" {reason}" if reason else ""
        return f"Výuka v akademickém roce {academic_year} odpadá dne {_format_czech_date(start)}{reason_part}."

    if start and end:
        if sem_label:
            return f"{desc_clean} v {sem_label} {year_label} probíhá od {_format_czech_date(start)} do {_format_czech_date(end)}{paren_note}."
        return f"{desc_clean} v akademickém roce {academic_year} probíhá od {_format_czech_date(start)} do {_format_czech_date(end)}{paren_note}."

    if start:
        if sem_label:
            return f"{desc_clean} v {sem_label} {year_label} je {_format_czech_date(start)}{paren_note}."
        return f"{desc_clean} v akademickém roce {academic_year} je {_format_czech_date(start)}{paren_note}."

    if sem_label:
        return f"{desc_clean} v {sem_label} {year_label}{paren_note}."
    return f"{desc_clean} v akademickém roce {academic_year}{paren_note}."


_EVENT_START_RE = re.compile(
    r'(?:od\s+)?'
    r'(\d{1,2})\.\s*(\d{1,2})\.\s*(20\d{2})'
    r'(?:\s*[-–]\s*'
    r'(\d{1,2})\.\s*(\d{1,2})\.\s*(20\d{2}))?'
)


# Parse the raw text of a calendar PDF into a list of event dicts.
def _parse_calendar_events(raw_text: str, academic_year: str) -> list[dict]:
    cleaned = raw_text
    cleaned = re.sub(r'---\s*PAGE\s*\d+\s*---', '\n', cleaned)
    # Strip chunk prefixes inserted by the indexing pipeline.
    cleaned = re.sub(r'N[áa]zev:\s*[^\n]*\n?', '', cleaned)
    cleaned = re.sub(r'Akademick[ýy]\s*rok:\s*[^\n]*\n?', '', cleaned)
    cleaned = re.sub(r'Strana:\s*\d+\s*\n?', '', cleaned)
    cleaned = re.sub(r'Sekce:\s*[^\n]*\n?', '', cleaned)
    cleaned = re.sub(r'Hlavi[čc]ka\s*tabulky:\s*[^\n]*\n?', '', cleaned)
    # Drop boilerplate "Článek 1 Úvodní ustanovení ... Článek 3 Závěrečné ...".
    cleaned = re.sub(
        r'[ČC]l[áa]nek\s*1\s*[ÚU]vodn[íi].*?(?=[ČC]l[áa]nek\s*2)',
        '', cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    cleaned = re.sub(
        r'[ČC]l[áa]nek\s*2\b', '', cleaned, flags=re.IGNORECASE
    )
    cleaned = re.sub(
        r'[ČC]l[áa]nek\s*3\s*[Zz][áa]v[ěe]re[čc]n.*',
        '', cleaned, flags=re.DOTALL
    )
    cleaned = re.sub(r'RD/\S+\s+[ČC]asov[ýy]\s+pl[áa]n.*?str\.\s*\d+', '', cleaned)
    cleaned = re.sub(r'_{5,}', '', cleaned)
    cleaned = re.sub(r'Vnit[řr]n[íi]\s+normy\s+Univerzity\s+Tom[áa][šs]e\s+Bati\s+ve\s+Zl[íi]n[ěe]', '', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    # Remove truncated date starts from page breaks.
    cleaned = re.sub(r'(?<!\d\.\s)20\d{2}\s*[-–]\s+(?=\d{1,2}\.\s*\d{1,2}\.\s*20\d{2})', '', cleaned)
    # Drop "Poznámka:" blocks; they contain dates that aren't real events.
    cleaned = re.sub(
        r'Pozn[áa]mka\s*:.*?(?='
        r'\d{1,2}\.\s*\d{1,2}\.\s*20\d{2}\s*[-–]\s*\d{1,2}\.\s*\d{1,2}\.\s*20\d{2}'
        r'|\d{1,2}\.\s*\d{1,2}\.\s*20\d{2}\s+[A-ZÁÉÍÓÚŮÝĚŠČŘŽŤŇĎ]'
        r'|$)',
        '', cleaned
    )
    cleaned = re.sub(r'\(d[áa]le\s+jen\s+[^)]*\)', '', cleaned)

    no_class_section = ''
    no_class_match = re.search(r'V[ýy]uka\s+odpad[áa]\s*:', cleaned, re.IGNORECASE)
    if no_class_match:
        no_class_section = cleaned[no_class_match.end():]
        cleaned = cleaned[:no_class_match.start()]

    events: list[dict] = []
    current_semester = ''

    matches = list(_EVENT_START_RE.finditer(cleaned))
    for i, m in enumerate(matches):
        desc_end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)
        description = cleaned[m.end():desc_end].strip()

        try:
            start_date = datetime.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            continue
        end_date = None
        if m.group(4):
            try:
                end_date = datetime.date(int(m.group(6)), int(m.group(5)), int(m.group(4)))
            except ValueError:
                pass

        if not description:
            continue
        if description[0] in '(.,;':
            continue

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


# Maps a string to one of {'bachelors', 'masters', 'doctoral', ''}.
# Inputs are checked in priority order (URL slug > title > body text).
# Body-text scan is restricted to the first 800 chars to avoid false positives
# from cross-references like "po ukončení bakalářského studia se mohou hlásit
# na navazující magisterské, případně doktorské".
_DEGREE_URL_PATTERNS = (
    ('bachelors', r'/bakalarske-studium/'),
    ('masters',   r'/magisterske-studium/'),
    ('doctoral',  r'/doktorske-studium/'),
    ('doctoral',  r'/ph-?d-studium/'),
)
_DEGREE_TITLE_PATTERNS = (
    # Long forms first to avoid 'magisterské' matching inside 'bakalářské nebo magisterské'.
    ('doctoral',  r'\b(doktorsk\w*|ph\.?d\.?|doctoral)\b'),
    ('masters',   r'\b(magistersk\w*|navazujic\w*\s+magistersk\w*|n?mgr\.|master)\b'),
    ('bachelors', r'\b(bakalarsk\w*|bc\.|bachelor)\b'),
)


def _derive_degree_level(url: str = '', title: str = '',
                         body_text: str = '') -> str:
    """Return 'bachelors' | 'masters' | 'doctoral' | '' from doc-level signals.

    Deterministic, payload-keyed. Empty string when no clean signal — better
    than guessing for generic pages (study office, fees, calendar, news).
    """
    # 1. URL slug — most reliable.
    url_norm = (url or '').lower()
    for level, pattern in _DEGREE_URL_PATTERNS:
        if re.search(pattern, url_norm):
            return level

    # 2. Title — reliable for cover pages; ambiguous when title contains both
    # ("bakalářské a magisterské studium"). When ambiguous, fall through.
    title_norm = _normalize_for_match(title or '')
    title_hits = set()
    for level, pattern in _DEGREE_TITLE_PATTERNS:
        if re.search(pattern, title_norm):
            title_hits.add(level)
    if len(title_hits) == 1:
        return next(iter(title_hits))

    # 3. Body text first 800 chars — last resort for PDFs whose page-1 lifted
    # title is body content. Only fires when title was unambiguous (no hits)
    # to avoid overriding a deliberately empty title-level signal.
    if not title_hits:
        body_norm = _normalize_for_match((body_text or '')[:800])
        body_hits = set()
        for level, pattern in _DEGREE_TITLE_PATTERNS:
            if re.search(pattern, body_norm):
                body_hits.add(level)
        if len(body_hits) == 1:
            return next(iter(body_hits))

    return ''
