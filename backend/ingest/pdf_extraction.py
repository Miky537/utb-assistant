"""PDF text/table extraction, formatting, caching, and loading."""

import json
import os
import re
from multiprocessing import Pool, cpu_count
from pathlib import Path
from urllib.parse import urlparse, unquote

from backend.ingest.text_utils import (
    clean_text, _extract_academic_year, _academic_year_start,
    _extract_program_name, detect_language, _is_calendar_pdf,
    _parse_calendar_events, _derive_degree_level,
)

# Spatial clustering thresholds for calendar PDF row extraction.
_CAL_ROW_Y_TOL = 3       # pt — words within 3pt vertically belong to the same row
_CAL_ROW_COL_GAP = 20    # pt — horizontal gap that separates date column from description column

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


PDF_CACHE_VERSION = 3

# Expand Czech study-plan abbreviations so the embedder understands them.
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

# Numeric suffix of a study-plan table row.
_STUDY_PLAN_ROW_RE = re.compile(
    r'\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+(?:\s*,\s*\S+)?)\s+(\d+)\s*$'
)


# True if the header has subject code + credits columns (study plan).
def _is_study_plan_table(header_text: str) -> bool:
    h = header_text.lower()
    return 'zkratka' in h and ('kredity' in h or 'kr.' in h)


# Format a study plan row as a readable subject line.
def _format_study_plan_row(raw_row: str, doc: dict, header_text: str) -> str:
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

    # Code format: A<study-form><semester_num>...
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


# Clean a single table cell value.
def _clean_table_cell(cell) -> str:
    return clean_text(str(cell).replace('\n', ' '), keep_pipes=True) if cell is not None else ''


# Expand abbreviated column headers (e.g. "kr." -> "Kredity").
def _normalize_table_header(cell: str, index: int) -> str:
    key = cell.strip().lower().rstrip(':')
    return _HEADER_EXPAND.get(key, cell.strip() or f"Sloupec {index + 1}")


# Parse raw table data into header string + row dicts.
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


# Convert table data to plain text (header + rows).
def _table_to_text(table_data: list) -> str:
    header_text, rows = _table_to_rows(table_data)
    lines = [header_text] if header_text else []
    lines.extend(row['text'] for row in rows)
    return '\n'.join(line for line in lines if line)


# Use the first short line as the section heading.
def _extract_section_heading(text: str) -> str:
    for line in clean_text(text, preserve_lines=True).splitlines():
        line = line.strip()
        if 4 <= len(line) <= 120:
            return line
    return ""


# Detect bold/italic from a PDF font name.
def _detect_char_style(fontname: str) -> tuple[bool, bool]:
    fn = fontname.lower()
    is_bold = 'bold' in fn or fn.endswith('bd') or ',bold' in fn or '-bd' in fn
    is_italic = ('italic' in fn or 'oblique' in fn
                 or fn.endswith('-it') or ',italic' in fn
                 or 'bolditalic' in fn)
    return is_bold, is_italic


# True if the RGB color is red.
def _is_red_color(color) -> bool:
    if not color or not isinstance(color, (list, tuple)):
        return False
    if len(color) >= 3:
        r, g, b = color[0], color[1], color[2]
        return r > 0.7 and g < 0.3 and b < 0.3
    return False


# Reconstruct page text from individual chars, adding markdown markers.
def _extract_text_with_formatting(page) -> str:
    chars = page.chars
    if not chars:
        return page.extract_text() or ''

    size_counts: dict[float, int] = {}
    for c in chars:
        sz = round(c.get('size', 0), 1)
        size_counts[sz] = size_counts.get(sz, 0) + 1
    body_size = max(size_counts, key=size_counts.get) if size_counts else 12.0

    widths = [c['x1'] - c['x0'] for c in chars if c['x1'] > c['x0']]
    avg_char_w = sum(widths) / len(widths) if widths else 6.0

    line_height = body_size * 1.2
    sorted_chars = sorted(chars, key=lambda c: (round(c['top'] / max(line_height * 0.5, 1)) , c['x0']))

    runs: list[dict] = []
    prev_char = None

    for c in sorted_chars:
        c_text = c.get('text', '')
        if not c_text:
            continue
        c_bold, c_italic = _detect_char_style(c.get('fontname', ''))
        c_size = round(c.get('size', 0), 1)
        c_red = _is_red_color(c.get('non_stroking_color'))
        c_top = c['top']

        new_line = False
        if prev_char is not None and abs(c_top - prev_char['top']) > line_height * 0.5:
            new_line = True

        needs_space = False
        if prev_char is not None and not new_line:
            gap = c['x0'] - prev_char['x1']
            if gap > avg_char_w * 0.3:
                needs_space = True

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

        is_heading = False
        if run['size'] >= body_size * 1.4 and len(stripped) >= 2:
            is_heading = True
            stripped = '# ' + stripped
        elif run['size'] >= body_size * 1.15 and len(stripped) >= 2:
            is_heading = True
            stripped = '## ' + stripped

        if run['red'] and not is_heading:
            stripped = '[DŮLEŽITÉ] ' + stripped

        alpha_chars = [ch for ch in stripped if ch.isalpha()]
        is_allcaps = len(alpha_chars) >= 3 and all(ch.isupper() for ch in alpha_chars)

        if not is_heading:
            if (run['bold'] and run['italic']) or (run['bold'] and is_allcaps):
                stripped = f'***{stripped}***'
            elif run['bold'] or is_allcaps:
                stripped = f'**{stripped}**'
            elif run['italic']:
                stripped = f'*{stripped}*'

        leading = text[:len(text) - len(text.lstrip())]
        trailing = text[len(text.rstrip()):]
        parts.append(leading + stripped + trailing)

    return ''.join(parts)


# Extract text and tables from one PDF page.
def _extract_page_payload(page, page_number: int) -> dict:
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

    formatted_text = clean_text(_extract_text_with_formatting(page), preserve_lines=True, keep_pipes=True)
    page_text = formatted_text if formatted_text.strip() else ('\n\n'.join(parts) if parts else '')
    return {
        'page_number': page_number,
        'text': page_text,
        'narrative_text': narrative_text,
        'tables': tables,
    }


# Convert a PDF URL to a filesystem-safe local filename.
def _url_to_pdf_filename(url: str) -> str:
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
    for _bad in '<>:"/\\|?*':
        filename = filename.replace(_bad, '_')
    return filename


# Map local PDF filenames to their original URLs.
def build_pdf_url_map(pdf_urls_file: Path) -> dict[str, str]:
    if not pdf_urls_file.exists():
        return {}
    url_map: dict[str, str] = {}
    for line in pdf_urls_file.read_text(encoding='utf-8').splitlines():
        url = line.strip()
        if url:
            url_map[_url_to_pdf_filename(url)] = url
    return url_map


# Pick a descriptive title from the first lines of PDF text.
def _pdf_title_from_text(text: str, fallback: str) -> str:
    lines = [ln.strip() for ln in text.split('\n') if ln.strip()]

    def _extend(idx: int) -> str:
        """Append up to 2 following lines for a more specific title."""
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
        """Expand Bc./Ing./Mgr. so BM25 matches bakalářský/magisterský queries."""
        if re.search(r'\bBc\.?\b', title) and 'bakalářský' not in title.lower():
            title += ' (bakalářský)'
        elif re.search(r'\bIng\.?\b', title) and 'magisterský' not in title.lower():
            title += ' (navazující magisterský)'
        elif re.search(r'\bMgr\.?\b', title) and 'magisterský' not in title.lower():
            title += ' (magisterský)'
        return title

    for ln in lines:
        m = re.match(r'N[áa]zev\s*[:\|]+\s*(.+)', ln)
        if m:
            candidate = m.group(1).strip().lstrip('| ').strip()
            if len(candidate) > 20 and 'studijní program' not in candidate.lower():
                return candidate[:200]

    for i, ln in enumerate(lines):
        ll = ln.lower()
        if 'studijní program' in ll or 'studijní plán' in ll:
            return _expand_degree(_extend(i))

    for i, ln in enumerate(lines):
        ll = ln.lower()
        if ('program' in ll or 'obor' in ll) and len(ln) > 15:
            return _expand_degree(_extend(i))

    for ln in lines:
        if len(ln) > 15:
            return ln[:200]

    return fallback


_PAGE_SEP = '\f'


# Extract all pages from a PDF file (with disk caching).
def _extract_pdf_pages(pdf_path: Path) -> list[dict]:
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


# Process one PDF: extract pages and build document payloads.
def _process_one_pdf(args: tuple) -> list[dict]:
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

    # Propagate page-1's degree_level to later pages — same pattern as
    # academic_year. Cover pages of admission directives reliably carry
    # "bakalářské/magisterské/doktorské studijní programy"; continuation
    # pages (page 2+) lift body text as title and lose the signal.
    if docs:
        page1 = docs[0]
        page1_degree = _derive_degree_level(
            url=page1.get('url', ''),
            title=page1.get('title', ''),
            body_text=page1.get('text', ''),
        )
        if page1_degree:
            for doc in docs:
                doc['degree_level'] = page1_degree

    # Propagate page-1's academic year to later pages.
    if docs:
        page1_year       = docs[0]['academic_year']
        page1_year_start = docs[0]['academic_year_start']
        if page1_year:
            for doc in docs[1:]:
                doc['academic_year']       = page1_year
                doc['academic_year_start'] = page1_year_start

    # Calendar PDFs: route through structural per-row clustering when possible;
    # fall back to merge-to-prose only if clustering yields too few rows.
    if docs and _is_calendar_pdf(docs[0].get('title', '')):
        merged_text = '\n'.join(d.get('text', '') for d in docs)
        merged = docs[0].copy()
        merged['text'] = merged_text
        merged['narrative_text'] = merged_text
        merged['tables'] = []
        merged['is_calendar'] = True
        merged['source'] = pdf_path.name
        rows = _extract_calendar_rows_spatial(pdf_path)
        if rows and sum(1 for r in rows if r['date_cell']) >= 10:
            merged['calendar_rows'] = rows
        return [merged]

    return docs


def _extract_calendar_rows_spatial(pdf_path: Path) -> list[dict]:
    """Spatial row clustering for 2-column calendar PDFs.

    Returns merged rows in document order: continuation lines (rows with no
    detectable column boundary) are folded into the preceding data row's desc.
    """
    if not HAS_PDFPLUMBER:
        return []
    raw_rows: list[dict] = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                words = page.extract_words()
                if not words:
                    continue
                words.sort(key=lambda w: (w['top'], w['x0']))
                buckets: list[list[dict]] = []
                current: list[dict] = []
                prev_y = None
                for w in words:
                    if prev_y is None or abs(w['top'] - prev_y) <= _CAL_ROW_Y_TOL:
                        current.append(w)
                    else:
                        if current:
                            buckets.append(current)
                        current = [w]
                    prev_y = w['top']
                if current:
                    buckets.append(current)
                for bucket in buckets:
                    bucket.sort(key=lambda w: w['x0'])
                    if len(bucket) < 2:
                        raw_rows.append({
                            'date_cell': '',
                            'desc_cell': ' '.join(w['text'] for w in bucket),
                            'is_continuation': True,
                            'page': page_num,
                        })
                        continue
                    gaps = [(bucket[i+1]['x0'] - bucket[i]['x1'], i) for i in range(len(bucket)-1)]
                    max_gap, idx = max(gaps, key=lambda x: x[0])
                    if max_gap >= _CAL_ROW_COL_GAP:
                        raw_rows.append({
                            'date_cell': ' '.join(w['text'] for w in bucket[:idx+1]),
                            'desc_cell': ' '.join(w['text'] for w in bucket[idx+1:]),
                            'is_continuation': False,
                            'page': page_num,
                        })
                    else:
                        raw_rows.append({
                            'date_cell': '',
                            'desc_cell': ' '.join(w['text'] for w in bucket),
                            'is_continuation': True,
                            'page': page_num,
                        })
    except Exception:
        return []
    # Fold continuation rows into the preceding data row's description.
    merged: list[dict] = []
    for r in raw_rows:
        if r['is_continuation'] and merged:
            merged[-1]['desc_cell'] = (merged[-1]['desc_cell'] + ' ' + r['desc_cell']).strip()
        elif not r['is_continuation']:
            merged.append({'date_cell': r['date_cell'], 'desc_cell': r['desc_cell'], 'page': r['page']})
    return merged


_DEFAULT_PDF_URLS_FILE = Path(__file__).resolve().parent.parent.parent / 'backend' / 'data' / 'scraped' / 'pdf_urls.txt'


# Load all PDFs from a directory in parallel, return document dicts.
def load_pdfs(pdf_dir: Path, pdf_urls_file: Path = _DEFAULT_PDF_URLS_FILE) -> list[dict]:
    if not HAS_PDFPLUMBER:
        return []

    if not pdf_dir.exists():
        print(f"⚠️  Složka {pdf_dir} neexistuje")
        return []

    url_map = build_pdf_url_map(pdf_urls_file)
    pdf_files = list(pdf_dir.glob('*.pdf'))
    workers = max(1, cpu_count() - 1)
    print(f"📄 Nalezeno {len(pdf_files)} PDF souborů (paralelní extrakce, {workers} jader)")

    # Warn about PDFs listed in pdf_urls.txt but missing locally.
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

    documents = [doc for page_docs in results for doc in page_docs]
    print(f"✅ {len(documents)} PDF stránek")
    return documents
