"""Phase 5.2 deterministic tests for PDF, TXT, Markdown extraction and normalization."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfWriter
import pytest

from backend.services.text_extractor import (
    EncryptedDocumentError,
    ExtractionError,
    PageLimitExceededError,
    ScannedPDFError,
    TextSizeLimitExceededError,
    extract_document_text,
    normalize_extracted_text,
)


def _write_pdf(path: Path, page_texts: list[str | None], *, password: str | None = None) -> Path:
    """Create a multi-page PDF with real Helvetica text objects or blank pages."""
    writer = PdfWriter()
    for content in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        if content:
            from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

            font_dict = DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
            font_ref = writer._add_object(font_dict)
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref}),
            })
            safe = content.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password is not None:
        writer.encrypt(password)
    with open(path, "wb") as f:
        writer.write(f)
    return path


def test_pdf_extraction_preserves_pages_and_handles_empty_pages(tmp_path: Path) -> None:
    """Verify page-by-page extraction preserves 1-based page numbers cleanly."""
    pdf_path = _write_pdf(
        tmp_path / "manual.pdf",
        [
            "Page one policy overview with amount $125.00.",
            None,  # Blank middle page skipped cleanly
            "Page three technical support SLA details.",
        ],
    )
    res = extract_document_text(pdf_path, file_type="pdf")
    assert res.file_type == "pdf"
    assert res.page_count == 3
    assert [p.page_number for p in res.pages] == [1, 3]
    assert "$125.00" in res.pages[0].text
    assert "technical support SLA" in res.pages[1].text


def test_pdf_corrupted_encrypted_scanned_and_limit_rejections(tmp_path: Path) -> None:
    """Verify corrupted, encrypted, scanned-empty, and oversized PDFs fail cleanly."""
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\n%%corrupted garbage bytes without xref")
    with pytest.raises(ExtractionError):
        extract_document_text(bad_pdf, file_type="pdf")

    enc_pdf = _write_pdf(tmp_path / "secret.pdf", ["Confidential text."], password="pass123")
    with pytest.raises(EncryptedDocumentError):
        extract_document_text(enc_pdf, file_type="pdf")

    scanned_pdf = _write_pdf(tmp_path / "scanned.pdf", [None, None])
    with pytest.raises(ScannedPDFError) as exc_info:
        extract_document_text(scanned_pdf, file_type="pdf")
    assert "ocr" in str(exc_info.value).lower()

    many_pages = _write_pdf(tmp_path / "long.pdf", ["Hello world page text."] * 5)
    with pytest.raises(PageLimitExceededError):
        extract_document_text(many_pages, file_type="pdf", max_pages=3)

    with pytest.raises(TextSizeLimitExceededError):
        extract_document_text(many_pages, file_type="pdf", max_chars=25)


def test_txt_markdown_extraction_and_conservative_normalization(tmp_path: Path) -> None:
    """Verify UTF-8 BOM, Markdown structure, Unicode, monetary symbols, and binary guards."""
    md_file = tmp_path / "policy.md"
    raw_md = (
        "\ufeff# Pricing & Policies\r\n\r\n"
        "- Tier A costs \u20b91,499.50 / month.\r\n"
        "- US SLA: $99.00 credit if uptime < 99.9%.\r\n\r\n\r\n"
        "```python\r\ndef hello():\r\n    return 'namaste'\r\n```\r\n"
    ).encode("utf-8")
    md_file.write_bytes(raw_md)

    res = extract_document_text(md_file, file_type="markdown")
    assert res.page_count is None
    assert "# Pricing & Policies" in res.normalized_text
    assert "\u20b91,499.50" in res.normalized_text
    assert "$99.00" in res.normalized_text
    assert "    return 'namaste'" in res.normalized_text
    assert "\r" not in res.normalized_text

    # Conservative normalization removes control chars & collapses triple blank lines cleanly
    cleaned = normalize_extracted_text("Hello\x00   world!\r\n\r\n\r\n\r\nYash Goel — 2026-12-12.")
    assert "\x00" not in cleaned
    assert cleaned == "Hello world!\n\nYash Goel — 2026-12-12."

    # Null byte file rejected
    bin_file = tmp_path / "bad.txt"
    bin_file.write_bytes(b"Hello\x00World")
    with pytest.raises(ExtractionError):
        extract_document_text(bin_file, file_type="txt")
