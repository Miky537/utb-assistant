#!/usr/bin/env python3
"""Analyse the FAI UTB Elasticsearch JSON export and emit scrape outputs (pdf_urls.txt, usable_content.json, stats.json).

Usage:
    python backend/tools/json_statistics.py path/to/export.json
    python backend/tools/json_statistics.py path/to/export.json --output-dir backend/data/scraped
"""

import argparse
import html
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from bs4 import BeautifulSoup


def load_elasticsearch_records(filepath: str) -> list[dict]:
    """Load valid Elasticsearch documents (must have _index and _source) via regex scanning."""
    records = []
    content = Path(filepath).read_text(encoding='utf-8')

    pattern = r'\{\s*"_index"\s*:\s*"[^"]+"\s*,\s*"_type"\s*:\s*"[^"]+"\s*,\s*"_id"\s*:\s*"[^"]+"'

    for match in re.finditer(pattern, content):
        start = match.start()

        depth = 0
        for i in range(start, len(content)):
            if content[i] == '{':
                depth += 1
            elif content[i] == '}':
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(content[start:i+1])
                        if '_index' in obj and '_source' in obj:
                            records.append(obj)
                    except json.JSONDecodeError:
                        pass
                    break
    
    return records


def extract_pdf_urls(record: dict) -> set[str]:
    """Find all PDF URLs in a single record (absolute, href, mdocs plugin)."""
    urls = set()

    def search_value(value):
        if isinstance(value, str):
            found = re.findall(r'https?://[^\s<>"\']+\.pdf', value, re.IGNORECASE)
            urls.update(found)

            # href URLs may contain literal spaces from malformed WP uploads
            for url in re.findall(r"""href=['"]([^'"]+\.pdf)['"]""", value, re.IGNORECASE):
                if url.startswith('http'):
                    urls.add(url.replace(' ', '%20'))
                elif url.startswith('/'):
                    urls.add('https://fai.utb.cz' + url.replace(' ', '%20'))

            # mdocs plugin download URLs (e.g. ?mdocs-file=12345)
            for url in re.findall(r"""href=['"]([^'"]*[?&]mdocs-file=\d+[^'"]*)['"]""", value, re.IGNORECASE):
                if url.startswith('http'):
                    urls.add(url)
                else:
                    urls.add('https://fai.utb.cz/' + url.lstrip('/'))

        elif isinstance(value, dict):
            for v in value.values():
                search_value(v)
        elif isinstance(value, list):
            for item in value:
                search_value(item)

    search_value(record)
    return urls


_META_LABELS = {
    '_tel_meta':    'Telefon:',
    '_mobile_meta': 'Mobil:',
    '_office_meta': 'Kancelář:',
    '_email_meta':  'E-mail:',
}


def normalize_meta_fields(text: str) -> str:
    """Replace WordPress meta keys with readable Czech labels."""
    for key, label in _META_LABELS.items():
        text = re.sub(re.escape(key) + r':?\s*', label + ' ', text)
    return text


def _nearest_preceding_heading(tag) -> str:
    """Return the nearest preceding heading or <strong> section label.

    FAI pages frequently use <strong> instead of real heading tags for section labels.
    """
    def _is_heading(t) -> bool:
        return getattr(t, 'name', None) in ('h1', 'h2', 'h3', 'h4')

    def _is_strong_label(t) -> bool:
        name = getattr(t, 'name', None)
        if name == 'strong':
            return bool(t.get_text(strip=True))
        if name == 'p':
            children = [c for c in t.children if getattr(c, 'name', None) or str(c).strip()]
            strong_children = [c for c in children if getattr(c, 'name', None) == 'strong']
            # <p> wrapping only a <strong> behaves as a section label
            if strong_children and len(strong_children) == len([c for c in children if getattr(c, 'name', None)]):
                return bool(t.get_text(strip=True))
        return False

    for sibling in tag.previous_siblings:
        if _is_heading(sibling):
            text = sibling.get_text(strip=True)
            if text:
                return text
        if _is_strong_label(sibling):
            text = sibling.get_text(strip=True)
            if text:
                return text
    parent = tag.parent
    if parent:
        for sibling in parent.previous_siblings:
            if _is_heading(sibling):
                text = sibling.get_text(strip=True)
                if text:
                    return text
            if _is_strong_label(sibling):
                text = sibling.get_text(strip=True)
                if text:
                    return text
    return ''


def _extract_html_tables(raw_html: str) -> list[dict]:
    """Parse <table> elements into structured row dicts compatible with update_pipeline."""
    if not raw_html:
        return []
    soup = BeautifulSoup(raw_html, 'html.parser')
    results = []
    for table_index, table in enumerate(soup.find_all('table'), 1):
        has_th = bool(table.find('th'))
        rows_raw = []
        for tr in table.find_all('tr'):
            cells = [td.get_text(separator=' ', strip=True) for td in tr.find_all(['th', 'td'])]
            if any(cells):
                rows_raw.append(cells)
        if not rows_raw:
            continue

        if has_th:
            if len(rows_raw) < 2:
                continue
            headers = rows_raw[0]
            header_text = ' | '.join(h for h in headers if h)
            data_rows = rows_raw[1:]
        else:
            headers = []
            header_text = ''
            data_rows = rows_raw

        rows = []
        for row_index, row in enumerate(data_rows, 1):
            plain = [c for c in row if c]
            if not plain:
                continue
            if headers:
                labeled = [
                    f"{(headers[i] if i < len(headers) else f'Sloupec {i+1}')}: {v}"
                    for i, v in enumerate(row) if v
                ]
            else:
                labeled = plain
            rows.append({
                'row_index': row_index,
                'text': ' | '.join(plain),
                'labeled_text': '; '.join(labeled),
            })
        if rows:
            num_cols = max(len(data_rows[0]) if data_rows else 0,
                          len(headers) if headers else 0)
            md_lines = []
            if headers:
                md_lines.append('| ' + ' | '.join(h or '' for h in headers) + ' |')
                md_lines.append('| ' + ' | '.join('---' for _ in headers) + ' |')
            else:
                md_lines.append('| ' + ' | '.join(f'Sloupec {i+1}' for i in range(num_cols)) + ' |')
                md_lines.append('| ' + ' | '.join('---' for _ in range(num_cols)) + ' |')
            for row in data_rows:
                padded = row + [''] * (num_cols - len(row))
                rendered = ['[prázdná buňka]' if c.strip() in ('-', '–', '—') else c
                            for c in padded]
                md_lines.append('| ' + ' | '.join(rendered) + ' |')

            results.append({
                'table_index': table_index,
                'header_text': header_text[:200],
                'section_heading': _nearest_preceding_heading(table)[:120],
                'rows': rows,
                'markdown_table': '\n'.join(md_lines),
            })
    return results


def _extract_html_headings(raw_html: str) -> list[str]:
    """Return text of all <h2> and <h3> headings in document order."""
    if not raw_html:
        return []
    soup = BeautifulSoup(raw_html, 'html.parser')
    return [tag.get_text(separator=' ', strip=True) for tag in soup.find_all(['h2', 'h3']) if tag.get_text(strip=True)]


def _split_html_by_headings(raw_html: str) -> list[dict]:
    """Split HTML into sections delimited by h2/h3 headings."""
    if not raw_html:
        return []

    parts = re.split(r'(?i)(?=<h[23][\s>])', raw_html)

    sections = []
    for part in parts:
        if not part.strip():
            continue

        heading_match = re.match(r'(?i)<h[23][^>]*>(.*?)</h[23]\s*>', part, re.DOTALL)
        if heading_match:
            heading = clean_html(heading_match.group(1)).strip()
            body = part[heading_match.end():]
        else:
            heading = ''
            body = part

        text = clean_html(body).strip()
        if text or heading:
            sections.append({'heading': heading, 'text': text})

    return sections


def _strip_html_tables(raw_html: str) -> str:
    """Remove <table>…</table> blocks so clean_html() doesn't produce garbled table text."""
    return re.sub(r'<table[\s\S]*?</table>', ' ', raw_html, flags=re.IGNORECASE)


_DASH_TD_RE = re.compile(
    r'(?is)<td[^>]*>\s*(?:&#8211;|&ndash;|&mdash;|[-–—])\s*</td>'
)


def clean_html(text: str) -> str:
    """Strip HTML tags and clean up text while preserving paragraph boundaries."""
    if not text:
        return ""
    clean = re.sub(r'<script[^>]*>.*?</script>', ' ', text, flags=re.IGNORECASE | re.DOTALL)
    clean = re.sub(r'<style[^>]*>.*?</style>', ' ', clean, flags=re.IGNORECASE | re.DOTALL)
    clean = re.sub(r'<!--.*?-->', ' ', clean, flags=re.DOTALL)
    clean = re.sub(r'(?i)<br\s*/?>', '\n', clean)
    clean = re.sub(r'(?i)</(?:p|div|section|article|li|tr|h[1-6])\s*>', '\n\n', clean)
    clean = _DASH_TD_RE.sub('<td>[prázdná buňka]</td>', clean)
    # Drop inline formatting without adding a space so "2026/2<strong>7</strong>" -> "2026/27"
    clean = re.sub(r'(?i)</?(?:strong|b|em|i|u|s|mark|span|a|abbr|cite|code|sup|sub)[^>]*>', '', clean)
    clean = re.sub(r'<[^>]+>', ' ', clean)
    clean = html.unescape(clean)
    clean = normalize_meta_fields(clean)
    # WordPress shortcodes always start with lowercase ASCII (e.g. [gallery ids="1,2"]).
    # Tight match preserves Czech-text brackets like [prázdná buňka] used as cell markers.
    clean = re.sub(r'\[/?[a-z][a-z0-9_-]*(?:\s[^\]]{0,200})?\]', ' ', clean)
    clean = re.sub(r'[ \t]+', ' ', clean)
    clean = re.sub(r'\n\s*\n+', '\n\n', clean)
    clean = '\n'.join(line.strip() for line in clean.split('\n'))
    return clean.strip()


def extract_usable_content(record: dict) -> dict | None:
    """Extract a structured RAG-ready record, or None if there's nothing usable."""
    source = record.get('_source', {})

    post_type = source.get('post_type', '')
    post_status = source.get('post_status', '')

    if post_status not in ('publish', 'inherit'):
        return None

    post_date = source.get('post_date', '')
    post_modified = source.get('post_modified', '')
    effective_date = max((value for value in (post_date, post_modified) if value), default='')

    result = {
        'id': source.get('ID', record.get('_id')),
        'post_type': post_type,
        'title': source.get('post_title', ''),
        'url': source.get('permalink', ''),
        # Many FAI pages get updated in place for each admission year; use the
        # newest known timestamp so RAG doesn't carry stale "2018" metadata.
        'date': effective_date,
        'original_date': post_date,
        'modified_at': post_modified,
        'content_parts': [],
        'html_tables': [],
        'html_headings': [],
        'pdf_urls': list(extract_pdf_urls(record)),
        'tags': [],
        'language': 'cs',
    }

    terms = source.get('terms', {})
    if isinstance(terms, dict):
        for tag in terms.get('post_tag', []):
            if isinstance(tag, dict):
                result['tags'].append(tag.get('name', ''))

        for lang in terms.get('language', []):
            if isinstance(lang, dict) and lang.get('slug') == 'en':
                result['language'] = 'en'

        # Preserve the raw `terms` dict so `update_pipeline.load_web_content`
        # can extract `wp_categories`, `wp_tags`, `org_structure` for the
        # `_news_category_factor` / canonical priors. Pruned to the subkeys
        # that priors / search actually consume — keeps usable_content.json
        # from ballooning with bookkeeping fields (term_id, parent, facet…).
        pruned: dict[str, list[dict]] = {}
        for taxonomy in ('category', 'post_tag', 'organization_structure'):
            entries = terms.get(taxonomy)
            if not isinstance(entries, list):
                continue
            slim = [
                {'name': e['name']}
                for e in entries
                if isinstance(e, dict) and e.get('name')
            ]
            if slim:
                pruned[taxonomy] = slim
        if pruned:
            result['terms'] = pruned

    if result['title']:
        readable_title = result['title'].replace('_', ' ').replace('-', ' ')
        result['content_parts'].append(('title', readable_title))

    # Tables and headings must be extracted before we strip HTML
    content = source.get('post_content', '')
    content_clean = ''
    if content:
        result['html_tables']   = _extract_html_tables(content)
        result['html_headings'] = _extract_html_headings(content)
        content_for_text = _strip_html_tables(content) if result['html_tables'] else content
        content_clean = clean_html(content_for_text)
        if content_clean and len(content_clean) > 20:
            result['content_parts'].append(('content', content_clean))
        if result['html_headings']:
            sections = _split_html_by_headings(content_for_text)
            if len(sections) > 1:
                result['content_sections'] = sections

    # Keep filtered content only when it adds new info (not just a duplicate)
    filtered = source.get('post_content_filtered', '')
    if filtered:
        filtered_clean = clean_html(filtered)
        if filtered_clean and len(filtered_clean) > 20:
            if not content_clean or len(filtered_clean) > len(content_clean) * 1.1:
                result['content_parts'].append(('filtered_content', filtered_clean))

    excerpt = source.get('post_excerpt', '')
    if excerpt:
        clean = clean_html(excerpt)
        if clean:
            result['content_parts'].append(('excerpt', clean))

    has_text = any(len(part[1]) > 50 for part in result['content_parts'])
    has_pdf = len(result['pdf_urls']) > 0

    if has_text or has_pdf:
        return result

    return None


def analyze_records(records: list[dict]) -> dict:
    """Aggregate stats and extract usable records from the ES export."""
    stats = {
        'total_records': len(records),
        'post_types': Counter(),
        'post_status': Counter(),
        'mime_types': Counter(),
        'languages': Counter(),
        'tags': Counter(),
        'years': Counter(),
        'pdf_urls': set(),
        'records_with_text': 0,
        'records_with_pdf': 0,
        'usable_records': [],
        'samples_by_type': defaultdict(list),
    }

    for record in records:
        source = record.get('_source', {})

        post_type = source.get('post_type', 'unknown')
        stats['post_types'][post_type] += 1

        post_status = source.get('post_status', 'unknown')
        stats['post_status'][post_status] += 1

        mime = source.get('post_mime_type', '')
        if mime:
            stats['mime_types'][mime] += 1

        terms = source.get('terms', {})
        if isinstance(terms, dict):
            for lang in terms.get('language', []):
                if isinstance(lang, dict):
                    stats['languages'][lang.get('name', 'unknown')] += 1

            for tag in terms.get('post_tag', []):
                if isinstance(tag, dict):
                    stats['tags'][tag.get('name', 'unknown')] += 1

        date_terms = source.get('date_terms', {})
        if isinstance(date_terms, dict):
            year = date_terms.get('year')
            if year:
                stats['years'][year] += 1

        pdf_urls = extract_pdf_urls(record)
        stats['pdf_urls'].update(pdf_urls)
        if pdf_urls:
            stats['records_with_pdf'] += 1

        usable = extract_usable_content(record)
        if usable:
            stats['usable_records'].append(usable)
            if any(len(p[1]) > 50 for p in usable['content_parts']):
                stats['records_with_text'] += 1

        if len(stats['samples_by_type'][post_type]) < 2:
            stats['samples_by_type'][post_type].append({
                'id': source.get('ID', 'N/A'),
                'title': source.get('post_title', 'N/A')[:100],
                'url': source.get('permalink', 'N/A'),
                'has_content': bool(source.get('post_content', '').strip() and 
                                   not source.get('post_content', '').startswith('[')),
                'pdf_count': len(pdf_urls),
            })
    
    return stats


def print_report(stats: dict):
    """Print a human-readable report of the analysis."""
    print("=" * 70)
    print("ANALÝZA ELASTICSEARCH EXPORTU - FAI UTB (v2)")
    print("=" * 70)

    print(f"\n📊 CELKOVÝ POČET ZÁZNAMŮ: {stats['total_records']:,}")

    print(f"\n📄 TYPY POSTŮ:")
    for post_type, count in stats['post_types'].most_common():
        print(f"   {post_type}: {count:,}")

    print(f"\n📌 STATUSY:")
    for status, count in stats['post_status'].most_common():
        print(f"   {status}: {count:,}")

    if stats['mime_types']:
        print(f"\n📎 MIME TYPY (přílohy):")
        for mime, count in stats['mime_types'].most_common(10):
            print(f"   {mime}: {count:,}")

    if stats['languages']:
        print(f"\n🌐 JAZYKY:")
        for lang, count in stats['languages'].most_common():
            print(f"   {lang}: {count:,}")

    if stats['years']:
        print(f"\n📅 ROKY (top 5):")
        for year, count in stats['years'].most_common(5):
            print(f"   {year}: {count:,}")

    if stats['tags']:
        print(f"\n🏷️  TAGY (top 10):")
        for tag, count in stats['tags'].most_common(10):
            print(f"   {tag}: {count:,}")

    print(f"\n📝 POUŽITELNOST PRO RAG:")
    print(f"   Záznamy s textovým obsahem: {stats['records_with_text']:,}")
    print(f"   Záznamy s odkazy na PDF: {stats['records_with_pdf']:,}")
    print(f"   Celkem použitelných záznamů: {len(stats['usable_records']):,}")

    print(f"\n📚 PDF SOUBORY:")
    print(f"   Unikátních PDF URL: {len(stats['pdf_urls']):,}")

    print(f"\n📋 UKÁZKY PODLE TYPU:")
    for post_type, samples in stats['samples_by_type'].items():
        print(f"\n   [{post_type}]")
        for s in samples:
            content_status = "✓ má obsah" if s['has_content'] else "✗ bez obsahu"
            pdf_status = f"📎 {s['pdf_count']} PDF" if s['pdf_count'] else ""
            print(f"      • {s['title'][:60]}...")
            print(f"        {content_status} {pdf_status}")


def save_outputs(stats: dict, output_dir: Path):
    """Write pdf_urls.txt, usable_content.json and stats.json into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_file = output_dir / 'pdf_urls.txt'
    with open(pdf_file, 'w', encoding='utf-8') as f:
        for url in sorted(stats['pdf_urls']):
            f.write(url + '\n')
    print(f"\n✅ Seznam PDF URL ({len(stats['pdf_urls'])}): {pdf_file}")

    usable_file = output_dir / 'usable_content.json'
    with open(usable_file, 'w', encoding='utf-8') as f:
        json.dump(stats['usable_records'], f, indent=2, ensure_ascii=False)
    print(f"✅ Použitelný obsah ({len(stats['usable_records'])} záznamů): {usable_file}")

    stats_file = output_dir / 'stats.json'
    stats_export = {
        'total_records': stats['total_records'],
        'post_types': dict(stats['post_types']),
        'post_status': dict(stats['post_status']),
        'mime_types': dict(stats['mime_types']),
        'languages': dict(stats['languages']),
        'years': dict(stats['years']),
        'tags': dict(stats['tags']),
        'pdf_count': len(stats['pdf_urls']),
        'records_with_text': stats['records_with_text'],
        'records_with_pdf': stats['records_with_pdf'],
        'usable_records_count': len(stats['usable_records']),
    }
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats_export, f, indent=2, ensure_ascii=False)
    print(f"✅ Statistiky: {stats_file}")


def run_json_stats(input_file: Path, output_dir: Path | None = None) -> None:
    """Load an ES export, analyse it and write scrape outputs (defaults output_dir to input's folder)."""
    if not input_file.exists():
        raise FileNotFoundError(f"ES export not found: {input_file}")

    print(f"📂 Loading file: {input_file}")
    print(f"   Size: {input_file.stat().st_size / 1024 / 1024:.1f} MB")

    records = load_elasticsearch_records(str(input_file))
    print(f"   ES documents loaded: {len(records):,}")
    if not records:
        raise ValueError(f"No ES documents found in {input_file}")

    print("\n⏳ Analysing data...")
    stats = analyze_records(records)
    print_report(stats)

    out = output_dir if output_dir is not None else input_file.parent
    save_outputs(stats, out)


def main():
    parser = argparse.ArgumentParser(
        description='Analyse Elasticsearch JSON export and emit scrape outputs for the pipeline'
    )
    parser.add_argument('input_file', type=Path,
                        help='Path to the ES JSON export')
    parser.add_argument('--output-dir', type=Path, default=None,
                        help='Where to write outputs (default: input file folder)')
    args = parser.parse_args()
    run_json_stats(args.input_file, args.output_dir)


if __name__ == '__main__':
    main()
