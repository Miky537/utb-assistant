#!/usr/bin/env python3
"""Tests for backend/ingest/pdf_download.py — mimetype rejection at download.

Pytest-compatible, also runnable directly:
    .venv/bin/python -m pytest backend/tests/test_pdf_download.py -v
"""
import os
import sys
import pathlib
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

from backend.ingest.pdf_download import _download_one


def _fake_response(payload: bytes, status: int = 200, content_type: str = "application/pdf"):
    """Build a MagicMock that mimics requests.get(..., stream=True)."""
    resp = MagicMock()
    resp.status_code = status
    resp.headers = {"Content-Type": content_type}
    # iter_content is called with a chunk_size kwarg; return the whole payload as
    # one chunk for simplicity (real-world chunks could be split, but for the
    # mimetype check we only care about the first 5 bytes).
    resp.iter_content = lambda chunk_size=8192: [payload]
    resp.raise_for_status = lambda: None
    return resp


def test_download_one_accepts_real_pdf(tmp_path: pathlib.Path):
    dest = tmp_path / "ok.pdf"
    payload = b"%PDF-1.4\n%\xe4\xf0\xed\xf8\n1 0 obj\n<< /Type /Catalog >>\n"
    with patch("backend.ingest.pdf_download.requests.get",
               return_value=_fake_response(payload)):
        url, ok, msg = _download_one("https://example/x.pdf", dest, timeout=10)
    assert ok is True, f"Should accept real PDF, got {msg}"
    assert dest.exists()
    assert dest.read_bytes().startswith(b"%PDF-")


def test_download_one_rejects_docx_masquerading_as_pdf(tmp_path: pathlib.Path):
    """ZIP magic (PK\\x03\\x04) — docx, pptx, xlsx, raw zip all share this."""
    dest = tmp_path / "zombie.pdf"
    payload = b"PK\x03\x04\x14\x00\x06\x00...docxbody..."
    with patch("backend.ingest.pdf_download.requests.get",
               return_value=_fake_response(payload, content_type="application/octet-stream")):
        url, ok, msg = _download_one("https://example/zombie.pdf", dest, timeout=10)
    assert ok is False, "Should reject ZIP-magic mimetype"
    assert not dest.exists(), "Should not write the file to disk"
    assert "not PDF" in msg.lower() or "magic" in msg.lower() or "pdf" in msg.lower(), \
        f"msg should mention mimetype issue, got: {msg}"


def test_download_one_rejects_html_stub(tmp_path: pathlib.Path):
    """Some mdocs URLs return HTML error pages with .pdf names."""
    dest = tmp_path / "html_stub.pdf"
    payload = b"<!DOCTYPE html>\n<html><body>Not found</body></html>"
    with patch("backend.ingest.pdf_download.requests.get",
               return_value=_fake_response(payload, content_type="text/html")):
        url, ok, msg = _download_one("https://example/html.pdf", dest, timeout=10)
    assert ok is False
    assert not dest.exists()


def test_download_one_writes_quarantine_entry(tmp_path: pathlib.Path):
    """Rejected URLs should append to a quarantine log in dest.parent."""
    dest = tmp_path / "rejected.pdf"
    payload = b"PK\x03\x04zombie"
    with patch("backend.ingest.pdf_download.requests.get",
               return_value=_fake_response(payload)):
        _download_one("https://example/zombie.pdf", dest, timeout=10)
    quarantine = tmp_path / "_quarantine.txt"
    assert quarantine.exists(), "Quarantine file should be created"
    content = quarantine.read_text(encoding="utf-8")
    assert "https://example/zombie.pdf" in content
    assert "PK" in content or "magic" in content.lower()


if __name__ == "__main__":
    import tempfile, traceback
    tests = [
        test_download_one_accepts_real_pdf,
        test_download_one_rejects_docx_masquerading_as_pdf,
        test_download_one_rejects_html_stub,
        test_download_one_writes_quarantine_entry,
    ]
    passed, failed = 0, []
    for t in tests:
        with tempfile.TemporaryDirectory() as td:
            try:
                t(pathlib.Path(td))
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
