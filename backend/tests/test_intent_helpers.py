#!/usr/bin/env python3
"""Intent-helper unit tests.

Each helper is a payload/embedding-keyed gate used by `backend/search.py`. The
tests pin both the surface-form fallback path and the anchor-based positive
path so a future refactor that drops one cannot silently regress recall.

Pytest-compatible, also runnable directly:
    .venv/bin/python -m pytest backend/tests/test_intent_helpers.py -v
    .venv/bin/python backend/tests/test_intent_helpers.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))


def test_query_asks_archive_positive_surface_forms():
    from backend.intent import _query_asks_archive
    assert _query_asks_archive("kde najdu archiv aktualit")
    assert _query_asks_archive("seznam ředitelských rozhodnutí")
    assert _query_asks_archive("starsi rozhodnuti dekana")  # diacritic-stripped


def test_query_asks_archive_positive_paraphrase():
    """Anchor-based semantic match — queries that don't surface 'archiv' /
    'seznam' / 'starsi' / 'historick' but mean the same thing."""
    from backend.intent import _query_asks_archive
    assert _query_asks_archive("kde najdu starší rozhodnutí děkana")  # 'starsi' under strip_diacritics


def test_query_asks_archive_negative():
    from backend.intent import _query_asks_archive
    assert not _query_asks_archive("kdy ma otevreno studijni oddeleni")
    assert not _query_asks_archive("podminky prijeti na bakalarske studium")
    assert not _query_asks_archive("kolik stoji studium")
    assert not _query_asks_archive("jak napsat bakalarskou praci")


if __name__ == "__main__":
    import traceback
    tests = [
        test_query_asks_archive_positive_surface_forms,
        test_query_asks_archive_positive_paraphrase,
        test_query_asks_archive_negative,
    ]
    passed = 0
    failed = []
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            tb = traceback.format_exc().splitlines()
            print(f"FAIL  {t.__name__}: {tb[-2].strip() if len(tb) > 1 else e}")
            failed.append(t.__name__)
        except Exception as e:
            print(f"ERROR {t.__name__}: {type(e).__name__}: {e}")
            failed.append(t.__name__)
    print(f"\n{passed}/{len(tests)} passed")
    sys.exit(0 if not failed else 1)
