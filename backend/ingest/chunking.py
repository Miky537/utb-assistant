"""Build metadata-rich chunks from documents for Qdrant indexing."""

import re

from backend.ingest.text_utils import (
    clean_text, chunk_text, SECTION_CHUNK_SIZE,
    _extract_academic_year, _academic_year_start,
    parse_contact_cards, parse_contact_group_cards,
    _parse_calendar_events, _classify_calendar_event,
    _DATE_RANGE_RE, _parse_czech_date,
    _HISTORY_SPLIT_RE, _VEDE_OD_RE, _HIST_ENTRY_RE,
    _PHONE_RE, _MOBILE_RE, _EMAIL_FIELD_RE, _OFFICE_RE, _KNOWN_ROLES_RE,
)
from backend.ingest.pdf_extraction import (
    _is_study_plan_table, _format_study_plan_row,
)

from backend.constants import TABLE_GROUP_MAX_ROWS, SLANG_URL_ALIASES


def prepend_context(chunk_text: str, description: str) -> str:
    """Insert contextual description between the metadata prefix and the body."""
    parts = chunk_text.split("\n\n", 1)
    if len(parts) == 2:
        prefix, body = parts
        return f"{prefix}\n\n[KONTEXT: {description}]\n\n{body}"
    return f"[KONTEXT: {description}]\n\n{chunk_text}"


# Maps URL slugs to Czech with diacritics so embeddings match natural queries
# like "studijní oddělení" instead of just the slug form.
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
    """Build a Czech breadcrumb from a fai.utb.cz URL path."""
    from urllib.parse import urlparse
    if not url:
        return ''
    try:
        path = urlparse(url).path
    except Exception:
        return ''
    parts = [p for p in path.strip('/').split('/') if p]
    parts = [p for p in parts if not p.isdigit() and not p.startswith('?')]
    if not parts:
        return ''
    return ' / '.join(_URL_SLUG_CS.get(p, p.replace('-', ' ').replace('_', ' '))
                      for p in parts)


def _build_anchor_sentence(doc: dict, content_kind: str = 'html_table_group',
                           table_section: str = '') -> str:
    """One natural Czech sentence keying off title + URL breadcrumb.

    `content_kind` selects the variant:

    * `'web_page'` / `'html_text'` (Sprint 8) — pure descriptive form
      (`{title} — {parent}. Informace o tématu …`). Title + breadcrumb-
      derived parent only; no Q-form, no keyword check, no URL/title
      substring trigger. Payload-keyed by content-kind shape.

    * `'html_table_group'` (default, Sprint 4/5) — documented Core-rule
      exception (CLAUDE.md "Known limitations"): keyword-gated Q-form
      ("Kdy má {parent} otevřeno?") for opening-hours canonicals,
      descriptive otherwise. Sprint 4 toggle test
      (`test_logs/sprint4_eval_full_20260510-110513.log`) showed the
      Q-form is empirically load-bearing — replacing it regressed
      Para CS H −0.8 / EN H −3.8 and pulled `/uredni-hodiny/` out of
      top-12 for the headline "kdy má otevřeno" bug. The carrying
      signal is topic-word repetition (`otevřeno` + `hodiny` + parent),
      not the FAI/UTB tail.

    * `'html_table_group'` non-hours with `table_section` populated
      (Sprint 15 Phase 2) — payload-keyed branch that emits
      "{title} — sekce „{table_section}". Tabulkové údaje…" so the
      dense embedding reflects sub-section identity (habilitace
      "Ukončená řízení", SZZ "Odevzdání podkladů…", etc.). Falls back
      to the descriptive form when `table_section` is empty, preserving
      the Sprint 8 anchor behavior. Sibling to the Sprint 4 Q-form
      exception — same content-kind shape, different table flavour.
    """
    title = (doc.get('title') or '').strip()
    url = (doc.get('url') or doc.get('source') or '').strip()
    if not title or not url:
        return ''
    breadcrumb = _url_breadcrumb(url)
    if not breadcrumb:
        return ''
    parts = [p for p in breadcrumb.split(' / ') if p]
    # Immediate parent reads more naturally than the full breadcrumb.
    parent = parts[-2] if len(parts) >= 2 else parts[-1]
    if content_kind in ('web_page', 'html_text'):
        return (
            f"{title} — {parent}. "
            f"Informace o tématu „{title}“ v rámci {parent} "
            f"Fakulty aplikované informatiky (FAI) UTB ve Zlíně."
        )
    title_lower = title.lower()
    hours_words = ('hodin', 'doba', 'otevír', 'otevren', 'provoz')
    if any(w in title_lower for w in hours_words):
        return (
            f"Kdy má {parent} otevřeno? "
            f"{title} a otevírací doba {parent} "
            f"Fakulty aplikované informatiky UTB ve Zlíně."
        )
    section_label = (table_section or '').strip()
    if section_label:
        return (
            f"{title} — sekce „{section_label}“. "
            f"Tabulkové údaje a přehled „{section_label}“ v rámci {parent} "
            f"Fakulty aplikované informatiky (FAI) UTB ve Zlíně."
        )
    return (
        f"{title} — {parent}. "
        f"Informace o tématu „{title}“ v rámci {parent} "
        f"Fakulty aplikované informatiky (FAI) UTB ve Zlíně."
    )


# Trailing "pro ak. rok YYYY/YY[YY]" suffixes on anchor labels
_ACAD_YEAR_SUFFIX_RE = re.compile(
    r'\s*[-–]\s*(?:pro\s+)?ak\.?\s*rok\s*\d{4}/\d{2,4}\s*$',
    re.IGNORECASE,
)
_BARE_YEAR_SUFFIX_RE = re.compile(r'\s*[-–]\s*\d{4}/\d{2,4}\s*$')
_DLE_PROGRAMU_RE = re.compile(
    r'\s+dle\s+jednotliv[yýé]ch\s+program[uů]\s*$',
    re.IGNORECASE,
)


def _is_link_like_paragraph(p: str) -> bool:
    """True when a paragraph looks like an anchor label rather than prose."""
    if len(p.split()) > 15:
        return False
    if p.rstrip().endswith(('.', '?', '!', ':')):
        return False
    return True


def _is_link_heavy_text(text: str) -> bool:
    """True when the body is mostly anchor labels rather than prose."""
    if not text:
        return False
    paragraphs = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    if len(paragraphs) < 3:
        return False
    link_like = sum(1 for p in paragraphs if _is_link_like_paragraph(p))
    return link_like / len(paragraphs) >= 0.5


def _build_link_list_summary(doc: dict) -> str:
    """Summary sentence with slang aliases for link-heavy pages."""
    title = (doc.get('title') or '').strip()
    if not title:
        return ''
    # Only emit when the URL has a slang alias; without one the summary
    # tends to dilute CE scores.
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
        labels.append(clean[0].lower() + clean[1:] if clean else '')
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

    # Mention the slang alias twice (inline + predicative) so it becomes
    # a real lexical anchor for the reranker.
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
    """Return the Czech form of the parent slug for /a/b/c/, else ''."""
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


# Per-field repetition counts for the weighted-text leg.
_WEIGHTED_REPS_TITLE          = 3
_WEIGHTED_REPS_HEADING        = 2
_WEIGHTED_REPS_URL_BREADCRUMB = 2
_WEIGHTED_REPS_PARENT_SLUG    = 2


def _build_weighted_text(doc: dict, body: str, section_heading: str = '') -> str:
    """Repeat high-authority fields to fake BM25F (Robertson & Zaragoza 2009 §4.5)."""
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


def _build_chunk_prefix(doc: dict, extra_lines: list[str] | None = None) -> str:
    """Build the chunk prefix (title, programme, year, breadcrumb, ...)."""
    lines = []
    # Temporal-type label disambiguates evergreen pages from time-bound aktuality.
    post_type = doc.get('post_type', '')
    if doc.get('source_type') == 'web':
        if post_type == 'post':
            published = (doc.get('published_at') or '').strip()
            date_only = published.split(' ', 1)[0] if published else ''
            lines.append(f"Typ: Aktualita ({date_only})" if date_only else "Typ: Aktualita")
        elif post_type == 'page':
            lines.append("Typ: Stálá informace")
    title = doc.get('title') or ''
    # Short web titles ("Úřední hodiny") get the parent slug appended so
    # they don't collide with other pages carrying the same label.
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
    # PDFs have opaque URL IDs (?mdocs-file=...), so breadcrumb is web-only.
    if doc.get('source_type') == 'web':
        crumb = _url_breadcrumb(doc.get('url') or doc.get('source') or '')
        if crumb:
            lines.append(f"Cesta: {crumb}")
    if extra_lines:
        lines.extend(line for line in extra_lines if line)
    return '\n'.join(lines)


def _try_split_person_history(text: str, page_title: str) -> list[dict] | None:
    """Split a single-person org page into current-contact and predecessor-history chunks."""
    if text.count('Telefon:') != 1:
        return None
    hist_match = _HISTORY_SPLIT_RE.search(text)
    if not hist_match:
        return None

    current_part = text[:hist_match.start()].strip()
    history_part = text[hist_match.start():].strip()

    telefon  = _PHONE_RE.search(current_part)
    mobil    = _MOBILE_RE.search(current_part)
    email    = _EMAIL_FIELD_RE.search(current_part)
    kancelar = _OFFICE_RE.search(current_part)
    vede_od  = _VEDE_OD_RE.search(current_part) or _VEDE_OD_RE.search(history_part[:300])

    pre_phone = current_part[:current_part.find('Telefon:')].strip()
    role_match = _KNOWN_ROLES_RE.search(pre_phone)
    if role_match:
        role = role_match.group(1)
        name = pre_phone[:role_match.start()].strip()
    else:
        parts = pre_phone.rsplit(None, 1)
        name, role = (parts[0].strip(), parts[1].strip()) if len(parts) == 2 else (pre_phone, '')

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
    """Split a document into chunks (contacts, calendar, tables, or narrative)."""
    raw_chunks = []

    # Prebuilt chunks (e.g. scraped study programs) skip further splitting.
    if doc.get('_prebuilt_chunk'):
        body = doc.get('text', '')
        return [{
            'suffix': 'chunk_0',
            'text': body,
            'text_weighted': _build_weighted_text(doc, body),
            'meta': {'content_kind': doc.get('document_kind', 'content')},
        }]

    prefix = _build_chunk_prefix(doc)

    # Calendar PDF -> per-row event chunks (structural per-row clustering preferred,
    # legacy regex-based event parsing only when clustering yields too few rows).
    if doc.get('is_calendar'):
        academic_year = doc.get('academic_year', '')
        rows = doc.get('calendar_rows') or []
        if rows:
            for i, row in enumerate(rows):
                date_text = row.get('date_cell', '').strip()
                desc_text = row.get('desc_cell', '').strip()
                if not desc_text:
                    continue
                # Best-effort ISO date parsing; empty when label is non-numeric
                # ("květen-červen 2026", "do konce září 2026", etc.).
                m_range = _DATE_RANGE_RE.search(date_text)
                if m_range:
                    date_start = f"{m_range.group(3)}-{int(m_range.group(2)):02d}-{int(m_range.group(1)):02d}"
                    date_end = f"{m_range.group(6)}-{int(m_range.group(5)):02d}-{int(m_range.group(4)):02d}"
                else:
                    d = _parse_czech_date(date_text)
                    date_start = d.isoformat() if d else ''
                    date_end = date_start
                event_type = _classify_calendar_event(desc_text)
                # Semester from start month: Sept-Jan = winter, Feb-Aug = summer.
                semester = ''
                if date_start:
                    month = int(date_start[5:7])
                    semester = 'winter' if month >= 9 or month == 1 else 'summer'
                chunk_text_val = f"{date_text}: {desc_text}" if date_text else desc_text
                raw_chunks.append({
                    'suffix': f'event_{i}',
                    'text': chunk_text_val,
                    'text_weighted': _build_weighted_text(doc, chunk_text_val),
                    'meta': {
                        'content_kind': 'calendar_event',
                        'event_type': event_type,
                        'semester': semester,
                        'date_text': date_text,
                        'date_start': date_start,
                        'date_end': date_end,
                        'row_index': i,
                    },
                })
        else:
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

    # Single-person org pages (dean, vice-dean, rector, ...)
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

    doc_year = doc.get('academic_year_start', 0)
    content_sections = doc.get('content_sections')
    used_sections = False
    # Sprint 8: descriptive title+breadcrumb anchor for web_page chunks.
    # Prepended to the *first* chunk only — repeating across long pages
    # would dilute the signal. Gate on source_type so PDFs are unaffected.
    web_anchor = (
        _build_anchor_sentence(doc, content_kind='web_page')
        if doc.get('source_type') == 'web' else ''
    )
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
                anchor_here = web_anchor if (sec_index == 0 and chunk_index == 0) else ''
                chunk_value = clean_text(
                    '\n\n'.join(part for part in (sec_prefix, anchor_here, chunk) if part),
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

    if not used_sections:
        narrative_text = doc.get('narrative_text') or doc.get('text', '')
        if narrative_text:
            # Prepend a summary sentence to the first chunk of link-heavy pages.
            is_web = doc.get('source_type') == 'web'
            link_summary = (
                _build_link_list_summary(doc)
                if is_web and _is_link_heavy_text(narrative_text)
                else ''
            )
            for chunk_index, chunk in enumerate(chunk_text(narrative_text)):
                body_parts = (
                    prefix,
                    web_anchor if chunk_index == 0 else '',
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
            # Anchor goes before the table so the embedder sees prose first.
            # Pass table_section so non-hours canonicals get section-aware anchor
            # (Sprint 15 Phase 2 — payload-keyed sub-section disambiguation).
            anchor = _build_anchor_sentence(doc, table_section=table_section)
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


def _chunk_metadata(doc: dict, local_index: int, total_chunks: int, extra_meta: dict) -> dict:
    """Build the metadata dict for one chunk."""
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
        'degree_level',
        'wp_categories',
        'wp_tags',
        'org_structure',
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
