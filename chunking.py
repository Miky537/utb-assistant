"""
Document chunking: build metadata-rich chunks from documents for Qdrant indexing.
"""

from text_utils import (
    clean_text, chunk_text, split_into_children, SECTION_CHUNK_SIZE,
    _extract_academic_year, _academic_year_start,
    parse_contact_cards, parse_contact_group_cards,
    _parse_calendar_events,
    _HISTORY_SPLIT_RE, _VEDE_OD_RE, _HIST_ENTRY_RE,
    _PHONE_RE, _MOBILE_RE, _EMAIL_FIELD_RE, _OFFICE_RE, _KNOWN_ROLES_RE,
)
from pdf_extraction import (
    _is_study_plan_table, _format_study_plan_row,
)


# =============================================================================
# CONSTANTS  (imported from constants.py — single source of truth)
# =============================================================================

from constants import TABLE_GROUP_MAX_ROWS


# =============================================================================
# CHUNK PREFIX BUILDER
# =============================================================================

# Build a text prefix (title, programme, year) prepended to each chunk for better embeddings
def _build_chunk_prefix(doc: dict, extra_lines: list[str] | None = None) -> str:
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
                        'meta': chunk_meta,
                    })
        used_sections = bool(raw_chunks)

    # Generic narrative path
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
                        raw_chunks.append({'suffix': suffix, 'text': sp_text, 'meta': meta})
                        continue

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


# =============================================================================
# PARENT → CHILD EXPANSION
# =============================================================================

# Chunk types that are already atomic and should NOT be split into children
_ATOMIC_CONTENT_KINDS = frozenset({
    'calendar_event',
    'contact_page', 'contact_card', 'contact_group',
    'html_table_group', 'html_table_row', 'pdf_table_row',
})


def expand_to_children(raw_chunks: list[dict]) -> list[dict]:
    """Expand parent chunks into smaller child chunks for retrieval precision.

    Each child carries the full parent text in meta['parent_text'] so the LLM
    can receive richer context.  Atomic chunks (tables, contacts, calendar
    events) are returned as-is with parent_text == text.
    """
    result: list[dict] = []
    for chunk in raw_chunks:
        parent_text = chunk['text']
        content_kind = chunk['meta'].get('content_kind', '')

        # Atomic / structured chunks — keep as single child
        if content_kind in _ATOMIC_CONTENT_KINDS:
            child = dict(chunk)
            child['meta'] = dict(chunk['meta'])
            child['meta']['parent_text'] = parent_text
            result.append(child)
            continue

        # Narrative / section chunks — split into children
        children = split_into_children(parent_text)
        if len(children) == 1:
            child = dict(chunk)
            child['meta'] = dict(chunk['meta'])
            child['meta']['parent_text'] = parent_text
            result.append(child)
        else:
            for ci, child_text in enumerate(children):
                child = {
                    'suffix': f"{chunk['suffix']}_c{ci}",
                    'text': child_text,
                    'meta': {**chunk['meta'], 'parent_text': parent_text},
                }
                result.append(child)
    return result
