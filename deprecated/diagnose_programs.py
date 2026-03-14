#!/usr/bin/env python3
"""Scan the DB and report all unique study programme names and their title formats."""
import sys, io, re, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings('ignore')

from qdrant_client import QdrantClient
client = QdrantClient(path='qdrant_database')

PREFIXES = [
    'Studijní program:',
    'Studijni program:',
    'Study Programme:',
    'Study Program:',
]

programmes: dict[str, dict] = {}
total = 0
offset = None

while True:
    pts, next_offset = client.scroll(
        collection_name='fai_utb',
        with_payload=['title', 'source'],
        with_vectors=False,
        limit=500,
        offset=offset,
    )
    for pt in pts:
        total += 1
        title = pt.payload.get('title', '')
        for prefix in PREFIXES:
            if prefix in title:
                raw  = title.split(prefix, 1)[1].split('|')[0].strip()[:70]
                base = re.sub(r'\s+\d+\.ro\w*.*', '', raw).strip()
                base = re.sub(r'\s+[Ss]pecializace.*', '', base).strip()
                if len(base) > 4:
                    key = base.lower()
                    if key not in programmes:
                        programmes[key] = {
                            'display': base,
                            'n': 0,
                            'prefix': prefix,
                            'example_src': pt.payload.get('source', ''),
                            'example_title': title[:90],
                        }
                    programmes[key]['n'] += 1
                break
    if next_offset is None:
        break
    offset = next_offset

print(f'Total docs in DB : {total}')
print(f'Unique programmes: {len(programmes)}')
print()
for key, v in sorted(programmes.items(), key=lambda x: -x[1]['n']):
    print(f"  [{v['n']:3}]  {v['display']!r:<55}  prefix={v['prefix']!r}")
    print(f"         src  : {v['example_src']}")
    print(f"         title: {v['example_title']!r}")
    print()
