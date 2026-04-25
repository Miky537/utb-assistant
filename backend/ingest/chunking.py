"""
Document chunking: build metadata-rich chunks from documents for Qdrant indexing.
"""

import re

from backend.ingest.text_utils import (
    clean_text, chunk_text, SECTION_CHUNK_SIZE,
    _extract_academic_year, _academic_year_start,
    parse_contact_cards, parse_contact_group_cards,
    _parse_calendar_events,
    _HISTORY_SPLIT_RE, _VEDE_OD_RE, _HIST_ENTRY_RE,
    _PHONE_RE, _MOBILE_RE, _EMAIL_FIELD_RE, _OFFICE_RE, _KNOWN_ROLES_RE,
)
from backend.ingest.pdf_extraction import (
    _is_study_plan_table, _format_study_plan_row,
)


# =============================================================================
# CONSTANTS  (imported from constants.py — single source of truth)
# =============================================================================

from backend.constants import TABLE_GROUP_MAX_ROWS, SLANG_URL_ALIASES


# =============================================================================
# CONTEXTUAL DESCRIPTION PREPEND
# =============================================================================

# Insert an LLM-generated contextual description into a chunk between the metadata
# prefix (Název/Program/Rok/...) and the body text. If there's no metadata prefix
# (no double newline), prepend at the start. Used by contextual_index.py.
def prepend_context(chunk_text: str, description: str) -> str:
    parts = chunk_text.split("\n\n", 1)
    if len(parts) == 2:
        prefix, body = parts
        return f"{prefix}\n\n[KONTEXT: {description}]\n\n{body}"
    return f"[KONTEXT: {description}]\n\n{chunk_text}"


# =============================================================================
# CHUNK PREFIX BUILDER
# =============================================================================

# Curated Czech mapping for common URL slugs on fai.utb.cz. Converting
# 'studijni-oddeleni' → 'studijní oddělení' (with diacritics) significantly
# improves BGE-M3 similarity against natural-language queries like
# "studijní oddělení"/"úřední hodiny" vs. just the slug form. Unknown slugs
# fall back to a dash→space replacement.
_URL_SLUG_CS = {
    'studium': 'studium',
    'studijni-oddeleni': 'studijní oddělení',
    'uredni-hodiny': 'úřední hodiny',
    'prijimaci-rizeni': 'přijímací řízení',
    'bakalarske-studium': 'bakalářské studium',
    'magisterske-studium': 'magisterské studium',
    'doktorske-studium': 'doktorské studium',
    'individualni-prijimaci-rizeni': 'individuální přijímací řízení',
    'o-fakulte': 'o fakultě',
    'zakladni-informace': 'základní informace',
    'struktura': 'struktura',
    'celofakultni-pracoviste': 'celofakultní pracoviště',
    'sekretariat-dekana': 'sekretariát děkana',
    'dekan': 'děkan',
    'kontakty': 'kontakty',
    'aktuality-akce': 'aktuality a akce',
    'uredni-deska': 'úřední deska',
    'stipendia': 'stipendia',
    'poplatky': 'poplatky',
    'harmonogram': 'harmonogram',
    'akademicky-rok': 'akademický rok',
    'studijni-plany': 'studijní plány',
    'statni-zaverecne-zkousky': 'státní závěrečné zkoušky',
    'zaverecne-prace': 'závěrečné práce',
    'kombinovana-forma-studia': 'kombinovaná forma studia',
    'prezencni-forma-studia': 'prezenční forma studia',
    'veda-a-vyzkum': 'věda a výzkum',
    'projekty': 'projekty',
    'granty': 'granty',
    'en': 'en',
    'contacts': 'contacts',
    'student': 'student',
}


def _url_breadcrumb(url: str) -> str:
    """Derive a human-readable path breadcrumb from a fai.utb.cz URL.

    Example: https://fai.utb.cz/studium/studijni-oddeleni/uredni-hodiny/
             → 'studium / studijní oddělení / úřední hodiny'

    Surfaces the URL's information architecture into the embedded chunk text
    so that informal queries like "Kdy má otevřeno studijní?" can match a
    page whose HTML title is just "Úřední hodiny" but lives under
    /studijni-oddeleni/. Known slugs are mapped to their Czech form with
    diacritics (see _URL_SLUG_CS); unknown ones keep the dash→space form.
    See 2026-04-22 study-office retrieval fix.
    """
    from urllib.parse import urlparse
    if not url:
        return ''
    try:
        path = urlparse(url).path
    except Exception:
        return ''
    parts = [p for p in path.strip('/').split('/') if p]
    # Drop non-informative leaf prefixes (query-like segments and numeric IDs).
    parts = [p for p in parts if not p.isdigit() and not p.startswith('?')]
    if not parts:
        return ''
    return ' / '.join(_URL_SLUG_CS.get(p, p.replace('-', ' ').replace('_', ' '))
                      for p in parts)


def _build_anchor_sentence(doc: dict) -> str:
    """Build ONE natural-language anchor sentence for a table-heavy chunk.

    Background: pages like /studium/studijni-oddeleni/uredni-hodiny/ are
    almost entirely an HTML table of "Day | Hours" rows; the only natural
    text is in the title and breadcrumb. Dense embedders (BGE-M3) and the
    cross-encoder (Jina v2) can't link such tables to informal queries
    like "Kdy má otevřeno studijní" because the sentence-level signal
    isn't there. Aktuality posts about holiday hours, in contrast, have
    full sentences ("BUDE otevřeno…") and dominate retrieval.

    Inserting one human-readable Czech sentence at the start of the chunk
    body — derived deterministically from the title + URL breadcrumb —
    closes that gap without an LLM call and without changing chunking
    structure. Only applied to chunks where content_kind already signals
    table-dominant content (call site decides).

    Returns '' when the doc lacks a title or breadcrumb (skipped silently).
    """
    title = (doc.get('title') or '').strip()
    url = (doc.get('url') or doc.get('source') or '').strip()
    if not title or not url:
        return ''
    breadcrumb = _url_breadcrumb(url)
    if not breadcrumb:
        return ''
    parts = [p for p in breadcrumb.split(' / ') if p]
    # Use only the IMMEDIATE parent for natural Czech grammar:
    # "Kdy má studijní oddělení otevřeno?" reads better than
    # "Kdy má studium studijní oddělení otevřeno?".
    parent = parts[-2] if len(parts) >= 2 else parts[-1]
    # Hours-/availability-related pages → natural question form. Matches the
    # vocabulary of informal queries ("kdy má otevřeno", "úřední hodiny").
    title_lower = title.lower()
    hours_words = ('hodin', 'doba', 'otevír', 'otevren', 'provoz')
    if any(w in title_lower for w in hours_words):
        return (
            f"Kdy má {parent} otevřeno? "
            f"{title} a otevírací doba {parent} "
            f"Fakulty aplikované informatiky UTB ve Zlíně."
        )
    # Generic table-heavy page (kontakty, harmonogram, terminy, ceník, …)
    # → descriptive sentence that grounds the topic in its scope and the
    # full institution name. CE rerank tends to favor sentence content
    # over headers + tables.
    return (
        f"{title} — {parent}. "
        f"Informace o tématu „{title}“ v rámci {parent} "
        f"Fakulty aplikované informatiky (FAI) UTB ve Zlíně."
    )


# Regex helpers for link-list summary
# Trailing "pro ak. rok YYYY/YY[YY]" / "2024/25" suffixes on anchor labels
_ACAD_YEAR_SUFFIX_RE = re.compile(
    r'\s*[-–]\s*(?:pro\s+)?ak\.?\s*rok\s*\d{4}/\d{2,4}\s*$',
    re.IGNORECASE,
)
# Informal "- pro ak. rok 2024/25" variants without the "pro" prefix
_BARE_YEAR_SUFFIX_RE = re.compile(r'\s*[-–]\s*\d{4}/\d{2,4}\s*$')
# Stray "dle jednotlivých programů" trailing fragments
_DLE_PROGRAMU_RE = re.compile(
    r'\s+dle\s+jednotliv[yýé]ch\s+program[uů]\s*$',
    re.IGNORECASE,
)


def _is_link_like_paragraph(p: str) -> bool:
    """True when a paragraph looks like an anchor/list label rather than prose.

    Strict definition: ≤ 15 words AND no sentence-terminating punctuation.
    A "dash-separated label - metadata." carve-out was trialed for the
    `/casovy-plan-akademickeho-roku/` page but reviewer flagged it as a
    single-URL workaround — without test coverage across multiple pages
    it amounted to patching one query. Kept simple here.
    """
    if len(p.split()) > 15:
        return False
    if p.rstrip().endswith(('.', '?', '!', ':')):
        return False
    return True


def _is_link_heavy_text(text: str) -> bool:
    """Heuristic: the narrative body of a web page is mostly a list of anchor
    labels rather than connected prose.

    Such pages (typical parent/index pages like /statni-zaverecne-zkousky-szz/
    or /casovy-plan-akademickeho-roku/) produce weak embeddings because the
    only natural-text signal is the title — the body is short link labels
    stacked as separate paragraphs with no sentence-level context. Slang or
    informal queries then score very low against such chunks even when the
    title is a direct topic match.

    Threshold: ≥ 50 % of paragraphs are link-like (see `_is_link_like_paragraph`)
    with a hard minimum of 3 paragraphs, keeping the detector conservative —
    narrative pages with one or two bullet-style headings are not
    mis-classified.
    """
    if not text:
        return False
    paragraphs = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    if len(paragraphs) < 3:
        return False
    link_like = sum(1 for p in paragraphs if _is_link_like_paragraph(p))
    return link_like / len(paragraphs) >= 0.5


def _build_link_list_summary(doc: dict) -> str:
    """One natural Czech sentence grounding a link-heavy page's topic and the
    labels of its outgoing links.

    Only called when `_is_link_heavy_text` returned True on the same doc's
    narrative_text. Deterministic — no LLM call — exactly analogous to
    `_build_anchor_sentence` but targeted at narrative (non-table) pages
    whose body is a stack of anchor labels.

    Layout:
        {Title} na FAI UTB — přehled informací pro studenty.
        Na této stránce najdete: {label1}, {label2}, …, {labelN}.

    Labels are taken from link-like paragraphs of the narrative body,
    stripped of boilerplate academic-year suffixes and joined with commas,
    capped at 8 entries to keep the sentence reasonable in length.
    """
    title = (doc.get('title') or '').strip()
    if not title:
        return ''
    # Summary is emitted ONLY when the URL has a slang alias mapping.
    # Reviewer (2026-04-24) flagged two earlier branches as per-URL
    # patches / CE-diluting: (a) `URL_TOPIC_ANCHORS` hand-crafted
    # Q-form sentences, and (b) a default "title + labels" fallback
    # that empirically lowered CE for queries whose vocabulary wasn't
    # already in the title. Both reverted. Link-heavy detection stays
    # because it's URL-free, but without a slang anchor to latch onto
    # we don't prepend anything — SZZ-style (CE 0.14 → 0.51) is the
    # only validated win.
    url = doc.get('url') or doc.get('source') or ''
    aliases = SLANG_URL_ALIASES.get(url, [])
    if not aliases:
        return ''

    text = doc.get('narrative_text') or doc.get('text') or ''
    paragraphs = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    labels: list[str] = []
    for p in paragraphs:
        if not _is_link_like_paragraph(p):
            continue
        clean = _ACAD_YEAR_SUFFIX_RE.sub('', p)
        clean = _BARE_YEAR_SUFFIX_RE.sub('', clean)
        clean = _DLE_PROGRAMU_RE.sub('', clean)
        clean = clean.strip(' -–—,;.')
        if not clean:
            continue
        # Lower-case so the joined sentence reads as one continuous clause.
        labels.append(clean[0].lower() + clean[1:] if clean else '')
    # Dedup while preserving order
    seen = set()
    dedup: list[str] = []
    for lab in labels:
        if not lab or lab in seen:
            continue
        seen.add(lab)
        dedup.append(lab)
    if not dedup:
        return ''
    joined = ', '.join(dedup[:8])

    # Slang-alias twice-mention template. Verified (2026-04-24) to lift CE
    # for "Co jsou statnice?" from 0.14 to 0.51 on the Jina v2 reranker —
    # the one-mention form alone is insufficient; two mentions (inline +
    # predicative) make the slang a first-class lexical anchor.
    alias_inline = f", slangově {' nebo '.join(aliases)}"
    primary_alias = aliases[0]
    alias_sentence = (
        f" {primary_alias.capitalize()} patří mezi klíčové informace "
        f"pro studenty Fakulty aplikované informatiky UTB ve Zlíně."
    )
    return (
        f"{title}{alias_inline} na FAI UTB — přehled informací pro studenty."
        f"{alias_sentence}"
        f" Na této stránce najdete: {joined}."
    )


def _parent_context_cs(url: str) -> str:
    """For /a/b/c/ return the Czech form of the parent slug `b`, else ''."""
    from urllib.parse import urlparse
    if not url:
        return ''
    try:
        parts = [p for p in urlparse(url).path.strip('/').split('/') if p]
    except Exception:
        return ''
    parts = [p for p in parts if not p.isdigit()]
    if len(parts) < 2:
        return ''
    parent = parts[-2]
    return _URL_SLUG_CS.get(parent, parent.replace('-', ' ').replace('_', ' '))


# Per-field repetition multipliers for the weighted-text leg (BM25F-style
# TF inflation). Title is the strongest authority signal on web pages and
# the only reliable token-level marker for short canonical chunks
# (úřední hodiny, kontakty, ...) where the body is mostly tabular. Section
# heading and URL breadcrumb give the chunk topical scope when the title
# is generic; parent slug is a 1-token specialisation of the breadcrumb
# that tends to be the noun students actually type.
_WEIGHTED_REPS_TITLE          = 3
_WEIGHTED_REPS_HEADING        = 2
_WEIGHTED_REPS_URL_BREADCRUMB = 2
_WEIGHTED_REPS_PARENT_SLUG    = 2


def _build_weighted_text(doc: dict, body: str, section_heading: str = '') -> str:
    """Build the field-weighted variant of a chunk's text for sparse-BM25
    indexing.

    Pragmatic substitute for true BM25F (Robertson & Zaragoza 2009, sec.
    4.5) which Qdrant's BM25 implementation does not natively support —
    the index is single-field per sparse vector. The substitute repeats
    high-authority fields in the leading text so they inflate BM25 TF
    scores; an evergreen page like `/studium/studijni-oddeleni/uredni-hodiny/`
    whose body is mostly an HTML table can then surface against query
    tokens that only appear in the title or URL slug.

    Query side: callers pass the raw user query; the weighting is in the
    index, not in the query.
    """
    title = (doc.get('title') or '').strip()
    parts: list[str] = []
    if title:
        parts.extend([title] * _WEIGHTED_REPS_TITLE)

    heading = (section_heading or doc.get('section_heading') or '').strip()
    if heading and heading != title:
        parts.extend([heading] * _WEIGHTED_REPS_HEADING)

    url = doc.get('url') or doc.get('source') or ''
    crumb = _url_breadcrumb(url)
    if crumb:
        parts.extend([crumb] * _WEIGHTED_REPS_URL_BREADCRUMB)

    parent_cs = _parent_context_cs(url)
    if parent_cs and parent_cs.lower() not in (heading.lower(), title.lower()):
        parts.extend([parent_cs] * _WEIGHTED_REPS_PARENT_SLUG)

    if body:
        parts.append(body)
    return ' '.join(parts)


# Build a text prefix (title, programme, year) prepended to each chunk for better embeddings
def _build_chunk_prefix(doc: dict, extra_lines: list[str] | None = None) -> str:
    lines = []
    # Temporal-type label (web only) — disambiguates evergreen static pages
    # ("Stálá informace") from time-bound aktuality ("Aktualita (datum)") so
    # the LLM can cite both correctly when the user asks an open-ended
    # question like "Kdy má otevřeno studijní" — without this, a holiday
    # post and the canonical hours page look the same to the model and it
    # tends to quote whichever has a more direct sentence (usually the post).
    post_type = doc.get('post_type', '')
    if doc.get('source_type') == 'web':
        if post_type == 'post':
            published = (doc.get('published_at') or '').strip()
            # published_at format "YYYY-MM-DD HH:MM:SS" — keep just the date
            date_only = published.split(' ', 1)[0] if published else ''
            lines.append(f"Typ: Aktualita ({date_only})" if date_only else "Typ: Aktualita")
        elif post_type == 'page':
            lines.append("Typ: Stálá informace")
    title = doc.get('title') or ''
    # Generic leaf titles on the website are often just 1–3 words ("Úřední hodiny",
    # "Kontakty", "Harmonogram"), which the dense embedder can't distinguish from
    # dozens of other pages carrying the same label. Appending the parent slug
    # (e.g. " — studijní oddělení") grounds the title in its scope so informal
    # queries like "Kdy má otevřeno studijní?" match the right page.
    if doc.get('source_type') == 'web' and title and len(title.split()) <= 3:
        parent_cs = _parent_context_cs(doc.get('url') or doc.get('source') or '')
        if parent_cs and parent_cs.lower() not in title.lower():
            title = f"{title} — {parent_cs}"
    if title:
        lines.append(f"Název: {title}")
    if doc.get('program'):
        lines.append(f"Studijní program: {doc['program']}")
    if doc.get('academic_year'):
        lines.append(f"Akademický rok: {doc['academic_year']}")
    if doc.get('page_number'):
        lines.append(f"Strana: {doc['page_number']}")
    if doc.get('section_heading') and doc['section_heading'] not in (doc.get('title') or ''):
        lines.append(f"Sekce: {doc['section_heading']}")
    # For web pages, surface the URL path as a readable breadcrumb. This lets
    # retrieval match informal short queries against pages whose HTML title
    # alone doesn't carry the full topic. PDFs use opaque IDs like
    # ?mdocs-file=17533 so the check below skips them.
    if doc.get('source_type') == 'web':
        crumb = _url_breadcrumb(doc.get('url') or doc.get('source') or '')
        if crumb:
            lines.append(f"Cesta: {crumb}")
    if extra_lines:
        lines.extend(line for line in extra_lines if line)
    return '\n'.join(lines)


# =============================================================================
# PERSON HISTORY SPLITTER
# =============================================================================

# Split a single-person org page into "current contact" and "predecessor history" chunks
def _try_split_person_history(text: str, page_title: str) -> list[dict] | None:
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


# =============================================================================
# MAIN CHUNK BUILDER
# =============================================================================

# Main function: split a document into chunks (contacts, calendar, tables, or narrative)
def _build_document_chunks(doc: dict) -> list[dict]:
    raw_chunks = []

    # ── Prebuilt chunks (e.g. scraped study programs) — no further splitting ─
    if doc.get('_prebuilt_chunk'):
        body = doc.get('text', '')
        return [{
            'suffix': 'chunk_0',
            'text': body,
            'text_weighted': _build_weighted_text(doc, body),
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
                'text_weighted': _build_weighted_text(doc, event['text']),
                'meta': {
                    'content_kind': 'calendar_event',
                    'event_type': event['event_type'],
                    'semester': event['semester'],
                    'date_start': event.get('date_start', ''),
                    'date_end': event.get('date_end', ''),
                },
            })
        if raw_chunks:
            return raw_chunks

    # Single-person org pages (dean, vice-dean, rector…)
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
                        'text_weighted': _build_weighted_text(doc, chunk_text_val),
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
                    'text_weighted': _build_weighted_text(doc, card),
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
                    'text_weighted': _build_weighted_text(doc, card),
                    'meta': {'content_kind': 'contact_card', 'row_index': card_index + 1},
                })
        return raw_chunks

    # Section-aware chunking
    doc_year = doc.get('academic_year_start', 0)
    content_sections = doc.get('content_sections')
    used_sections = False
    if content_sections and not doc.get('tables'):
        for sec_index, section in enumerate(content_sections):
            sec_heading = section.get('heading', '')
            sec_text = section.get('text', '')
            if not sec_text:
                continue
            sec_doc = dict(doc)
            if sec_heading:
                sec_doc['section_heading'] = sec_heading
            else:
                sec_doc.pop('section_heading', None)
            sec_prefix = _build_chunk_prefix(sec_doc)
            sec_year_label = _extract_academic_year(sec_text)
            sec_year_start = _academic_year_start(sec_year_label) if sec_year_label else 0
            for chunk_index, chunk in enumerate(chunk_text(sec_text, chunk_size=SECTION_CHUNK_SIZE)):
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
                    chunk_local_year = sec_year_start or doc_year
                    if chunk_local_year and chunk_local_year != doc_year:
                        chunk_meta['chunk_year_start'] = chunk_local_year
                    raw_chunks.append({
                        'suffix': f'sec{sec_index}_chunk_{chunk_index}',
                        'text': chunk_value,
                        'text_weighted': _build_weighted_text(
                            doc, chunk, section_heading=sec_heading,
                        ),
                        'meta': chunk_meta,
                    })
        used_sections = bool(raw_chunks)

    # Generic narrative path
    if not used_sections:
        narrative_text = doc.get('narrative_text') or doc.get('text', '')
        if narrative_text:
            # Link-heavy web pages (parent/index pages whose body is mostly a
            # stack of anchor labels) get a deterministic summary sentence
            # prepended to the FIRST chunk only — same motivation as
            # _build_anchor_sentence for html_table_group: give BGE-M3 + Jina
            # CE a coherent Czech sentence before the label list so dense
            # similarity + CE scoring against informal/slang queries stops
            # collapsing to low scores.
            is_web = doc.get('source_type') == 'web'
            link_summary = (
                _build_link_list_summary(doc)
                if is_web and _is_link_heavy_text(narrative_text)
                else ''
            )
            for chunk_index, chunk in enumerate(chunk_text(narrative_text)):
                body_parts = (
                    prefix,
                    link_summary if chunk_index == 0 else '',
                    chunk,
                )
                chunk_value = clean_text(
                    '\n\n'.join(part for part in body_parts if part),
                    preserve_lines=True,
                    keep_pipes=True,
                )
                if chunk_value:
                    chunk_year_label = _extract_academic_year(chunk)
                    chunk_year_start = _academic_year_start(chunk_year_label) if chunk_year_label else 0
                    chunk_meta = {'content_kind': doc.get('document_kind', 'content')}
                    if chunk_year_start and chunk_year_start != doc_year:
                        chunk_meta['chunk_year_start'] = chunk_year_start
                    raw_chunks.append({
                        'suffix': f'chunk_{chunk_index}',
                        'text': chunk_value,
                        'text_weighted': _build_weighted_text(doc, chunk),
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
            rows_body = table.get('markdown_table') or '\n'.join(
                row.get('labeled_text') or row.get('text', '')
                for row in rows
                if row.get('labeled_text') or row.get('text', '')
            )
            # Anchor sentence — only for table-heavy chunks. Goes BEFORE
            # the table so the embedder sees natural Czech text first
            # (BGE-M3 + Jina CE strongly weight initial tokens).
            anchor = _build_anchor_sentence(doc)
            group_text = clean_text(
                '\n\n'.join(part for part in (
                    _build_chunk_prefix(doc, extra_lines),
                    anchor,
                    rows_body,
                ) if part),
                preserve_lines=True,
                keep_pipes=True,
            )
            if group_text:
                # Weighted text uses the anchor sentence + rows so the
                # title/breadcrumb repetition lands before the natural-Czech
                # sentence and the table content. table_section is treated as
                # the heading signal here (closest analogue to a section
                # heading on table chunks).
                weighted_body = '\n'.join(
                    part for part in (anchor, rows_body) if part
                )
                raw_chunks.append({
                    'suffix': f"table_{table.get('table_index', 0)}_group",
                    'text': group_text,
                    'text_weighted': _build_weighted_text(
                        doc, weighted_body, section_heading=table_section,
                    ),
                    'meta': {
                        'content_kind': 'html_table_group',
                        'table_index': table.get('table_index', 0),
                        'table_header': header_text[:200],
                        'table_section': table_section[:120],
                        'row_count': len(rows),
                    },
                })
        else:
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

                if kind == 'pdf_table_row' and _is_study_plan_table(header_text):
                    sp_text = _format_study_plan_row(row_body, doc, header_text)
                    if sp_text:
                        raw_chunks.append({
                            'suffix': suffix,
                            'text': sp_text,
                            'text_weighted': _build_weighted_text(
                                doc, sp_text, section_heading=table_section,
                            ),
                            'meta': meta,
                        })
                        continue

                row_text = clean_text(
                    '\n\n'.join(part for part in (_build_chunk_prefix(doc, extra_lines), row_body) if part),
                    preserve_lines=True,
                    keep_pipes=True,
                )
                if row_text:
                    raw_chunks.append({
                        'suffix': suffix,
                        'text': row_text,
                        'text_weighted': _build_weighted_text(
                            doc, row_body, section_heading=table_section,
                        ),
                        'meta': meta,
                    })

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
                'text_weighted': _build_weighted_text(doc, chunk),
                'meta': {'content_kind': doc.get('document_kind', 'content')},
            })

    return raw_chunks


# =============================================================================
# CHUNK METADATA
# =============================================================================

# Build the metadata dict for a single chunk (source, title, language, etc.)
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
        'is_low_priority',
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
            del meta[key]

    return meta
