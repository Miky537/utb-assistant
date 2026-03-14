#!/usr/bin/env python3
"""
Robustní parser pro Elasticsearch JSON export.
Testuje různé metody parsování a najde tu nejlepší.
"""

import json
import re
import sys
from pathlib import Path


def method1_depth_counting(content: str) -> list[dict]:
    """Původní metoda - počítání hloubky závorek."""
    records = []
    depth = 0
    start = None
    
    for i, char in enumerate(content):
        if char == '{':
            if depth == 0:
                start = i
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    obj = json.loads(content[start:i+1])
                    if '_index' in obj and '_source' in obj:
                        records.append(obj)
                except json.JSONDecodeError:
                    pass
                start = None
    
    return records


def method2_regex_based(content: str) -> list[dict]:
    """Hledá ES dokumenty pomocí regex - hledá pattern {"_index": ... }"""
    records = []
    
    # Hledáme začátky ES dokumentů
    pattern = r'\{\s*"_index"\s*:\s*"[^"]+"\s*,\s*"_type"\s*:\s*"[^"]+"\s*,\s*"_id"\s*:\s*"[^"]+"'
    
    for match in re.finditer(pattern, content):
        start = match.start()
        
        # Najdi odpovídající uzavírací závorku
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
                    except json.JSONDecodeError as e:
                        # Debug: ukaž kde to selhalo
                        pass
                    break
    
    return records


def method3_split_by_index(content: str) -> list[dict]:
    """Rozdělí soubor podle {"_index" a parsuje jednotlivé části."""
    records = []
    
    # Rozděl podle začátku ES dokumentu
    parts = re.split(r'(?=\{\s*"_index"\s*:)', content)
    
    for part in parts:
        part = part.strip()
        if not part or not part.startswith('{'):
            continue
        
        # Zkus najít konec JSON objektu
        depth = 0
        end = -1
        for i, char in enumerate(part):
            if char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    end = i
                    break
        
        if end > 0:
            try:
                obj = json.loads(part[:end+1])
                if '_index' in obj and '_source' in obj:
                    records.append(obj)
            except json.JSONDecodeError:
                pass
    
    return records


def method4_json_decoder(content: str) -> list[dict]:
    """Použije json.JSONDecoder pro iterativní parsování."""
    records = []
    decoder = json.JSONDecoder()
    idx = 0
    
    while idx < len(content):
        # Přeskoč whitespace
        while idx < len(content) and content[idx] in ' \t\n\r':
            idx += 1
        
        if idx >= len(content):
            break
        
        if content[idx] == '{':
            try:
                obj, end_idx = decoder.raw_decode(content, idx)
                if isinstance(obj, dict) and '_index' in obj and '_source' in obj:
                    records.append(obj)
                idx += end_idx
            except json.JSONDecodeError:
                # Přeskoč na další znak
                idx += 1
        else:
            idx += 1
    
    return records


def check_for_id(records: list[dict], target_id: int) -> bool:
    """Zkontroluje jestli je ID v záznamech."""
    return any(r.get('_source', {}).get('ID') == target_id for r in records)


def main():
    if len(sys.argv) < 2:
        print("Použití: python test_parsers.py cesta/k/souboru.json")
        sys.exit(1)
    
    filepath = Path(sys.argv[1])
    print(f"Načítám: {filepath}")
    content = filepath.read_text(encoding='utf-8')
    print(f"Velikost: {len(content):,} znaků\n")
    
    # Test ID, které hledáme
    target_id = 9707
    
    methods = [
        ("Method 1: Depth counting", method1_depth_counting),
        ("Method 2: Regex based", method2_regex_based),
        ("Method 3: Split by _index", method3_split_by_index),
        ("Method 4: JSON Decoder", method4_json_decoder),
    ]
    
    results = []
    
    for name, method in methods:
        print(f"Testing {name}...")
        try:
            records = method(content)
            has_target = check_for_id(records, target_id)
            results.append((name, len(records), has_target))
            print(f"  → Načteno: {len(records):,} záznamů, ID {target_id}: {'✓' if has_target else '✗'}")
        except Exception as e:
            results.append((name, 0, False))
            print(f"  → CHYBA: {e}")
    
    print("\n" + "="*60)
    print("VÝSLEDKY:")
    print("="*60)
    
    best_method = None
    best_count = 0
    
    for name, count, has_target in results:
        status = "✓" if has_target else "✗"
        print(f"{name}: {count:,} záznamů, ID {target_id}: {status}")
        if count > best_count:
            best_count = count
            best_method = name
    
    print(f"\nNejlepší metoda: {best_method} ({best_count:,} záznamů)")
    
    # Najdi všechny ID v souboru pro porovnání
    id_pattern = r'"_id"\s*:\s*"(\d+)"'
    all_ids = set(re.findall(id_pattern, content))
    print(f"Počet unikátních _id v souboru: {len(all_ids)}")


if __name__ == '__main__':
    main()