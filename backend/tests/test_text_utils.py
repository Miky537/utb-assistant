"""Unit tests for backend/ingest/text_utils.py — dash-only table cell handling."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

from backend.ingest.text_utils import clean_html


def test_dash_only_td_becomes_neutral_marker_ascii():
    html = "<table><tr><td>Pondělí</td><td>-</td></tr></table>"
    out = clean_html(html)
    assert "[prázdná buňka]" in out, f"expected [prázdná buňka] marker in {out!r}"
    assert "Pondělí" in out


def test_dash_only_td_endash_entity():
    html = "<table><tr><td>Pondělí</td><td>&#8211;</td></tr></table>"
    out = clean_html(html)
    assert "[prázdná buňka]" in out


def test_dash_only_td_unicode_endash():
    html = "<table><tr><td>Pondělí</td><td>–</td></tr></table>"
    out = clean_html(html)
    assert "[prázdná buňka]" in out


def test_dash_only_td_unicode_emdash():
    html = "<table><tr><td>Pondělí</td><td>—</td></tr></table>"
    out = clean_html(html)
    assert "[prázdná buňka]" in out


def test_dash_only_td_with_whitespace_padding():
    html = "<table><tr><td>Pondělí</td><td>   -  </td></tr></table>"
    out = clean_html(html)
    assert "[prázdná buňka]" in out


def test_non_dash_only_td_unchanged():
    html = "<table><tr><td>Út</td><td>08:00 - 11:00</td></tr></table>"
    out = clean_html(html)
    assert "[prázdná buňka]" not in out
    assert "08:00" in out and "11:00" in out


def test_dash_inside_paragraph_unchanged():
    html = "<p>Roky 2024 - 2025 byly náročné.</p>"
    out = clean_html(html)
    assert "[prázdná buňka]" not in out
    assert "2024" in out and "2025" in out


def test_full_uredni_hodiny_row_linearization():
    html = (
        "<table>"
        "<tr><td>Pondělí</td><td>-</td></tr>"
        "<tr><td>Úterý</td><td>08:00 - 11:00 a 13:00 - 14:30</td></tr>"
        "<tr><td>Středa</td><td>08:00 - 11:00 a 13:00 - 14:30</td></tr>"
        "<tr><td>Čtvrtek</td><td>-</td></tr>"
        "<tr><td>Pátek</td><td>08:00 - 11:00 a 13:00 - 14:30</td></tr>"
        "</table>"
    )
    out = clean_html(html)
    assert out.count("[prázdná buňka]") == 2
    assert "Pondělí - Úterý" not in out
    assert "Čtvrtek - Pátek" not in out
