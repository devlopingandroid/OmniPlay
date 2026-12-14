"""Text extraction and conservative normalization for PDF, TXT, and Markdown documents."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from pypdf import PdfReader
from pypdf.errors import PdfReadError

_INVALID_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


class ExtractionError(ValueError):
    """Base error raised when document text extraction fails."""


class EncryptedDocumentError(ExtractionError):
    """Raised when an uploaded PDF is encrypted or password-protected."""


class ScannedPDFError(ExtractionError):
    """Raised when a PDF has pages but no extractable text (OCR not yet supported)."""


class PageLimitExceededError(ExtractionError):
    """Raised when a PDF exceeds the configured maximum page limit."""


class TextSizeLimitExceededError(ExtractionError):
    """Raised when extracted text exceeds the maximum permitted character count."""


@dataclass(frozen=True)
class ExtractedPage:
    """Extracted text corresponding to a single source page (or single logical document)."""

    page_number: int | None
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    """Normalized extracted document text and per-page metadata."""

    file_type: str
    page_count: int | None
    pages: list[ExtractedPage]
    normalized_text: str
    character_count: int


def normalize_extracted_text(raw: str, *, preserve_leading_indent: bool = False) -> str:
    """Conservatively normalize line endings and invalid control characters."""
    if not raw:
        return ""
    cleaned = raw.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _INVALID_CTRL_RE.sub("", cleaned)

    lines: list[str] = []
    in_code_fence = False
    for line in cleaned.split("\n"):
        stripped_end = line.rstrip(" \t")
        if stripped_end.lstrip().startswith("```"):
            in_code_fence = not in_code_fence
            lines.append(stripped_end)
            continue
        if in_code_fence or preserve_leading_indent:
            lines.append(stripped_end)
        else:
            # Collapse interior excessive horizontal spacing while keeping markdown list indent.
            leading_len = len(stripped_end) - len(stripped_end.lstrip(" "))
            prefix = stripped_end[:leading_len]
            body = _MULTI_SPACE_RE.sub(" ", stripped_end[leading_len:])
            lines.append(f"{prefix}{body}")

    joined = "\n".join(lines)
    joined = _MULTI_BLANK_RE.sub("\n\n", joined).strip()
    return joined


def _meaningful_char_count(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def extract_pdf(
    path: Path,
    *,
    max_pages: int = 100,
    max_chars: int = 500_000,
    min_meaningful_chars: int = 10,
) -> ExtractedDocument:
    """Extract normalized page-by-page text from an unencrypted PDF."""
    try:
        reader = PdfReader(str(path), strict=False)
    except PdfReadError as exc:
        raise ExtractionError("Corrupted or invalid PDF file could not be read.") from exc
    except Exception as exc:
        raise ExtractionError("Unable to open uploaded PDF document.") from exc

    try:
        is_encrypted = bool(reader.is_encrypted)
    except Exception as exc:
        raise ExtractionError("Corrupted PDF encryption header.") from exc

    if is_encrypted:
        raise EncryptedDocumentError(
            "Encrypted or password-protected PDF documents are not supported."
        )

    try:
        total_pages = len(reader.pages)
    except Exception as exc:
        raise ExtractionError("Corrupted PDF page tree could not be parsed.") from exc

    if total_pages <= 0:
        raise ExtractionError("PDF document contains zero pages.")
    if total_pages > max_pages:
        raise PageLimitExceededError(
            f"PDF contains {total_pages} pages, exceeding the limit of {max_pages} pages."
        )

    pages: list[ExtractedPage] = []
    running_chars = 0
    meaningful_chars = 0

    for idx, page in enumerate(reader.pages):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise ExtractionError(
                f"Failed extracting text from PDF page {idx + 1}."
            ) from exc

        normalized_page = normalize_extracted_text(raw_text)
        if not normalized_page:
            continue

        running_chars += len(normalized_page)
        if running_chars > max_chars:
            raise TextSizeLimitExceededError(
                f"Extracted text exceeds maximum permitted length of {max_chars} characters."
            )

        meaningful_chars += _meaningful_char_count(normalized_page)
        pages.append(ExtractedPage(page_number=idx + 1, text=normalized_page))

    if meaningful_chars < min_meaningful_chars or not pages:
        raise ScannedPDFError(
            "No meaningful extractable text found in PDF (possibly a scanned image PDF). OCR is not yet supported."
        )

    full_text = "\n\n".join(p.text for p in pages)
    return ExtractedDocument(
        file_type="pdf",
        page_count=total_pages,
        pages=pages,
        normalized_text=full_text,
        character_count=len(full_text),
    )


def extract_text_or_markdown(
    path: Path,
    *,
    file_type: str,
    max_chars: int = 500_000,
    min_meaningful_chars: int = 10,
) -> ExtractedDocument:
    """Read and conservatively normalize UTF-8 or UTF-8 BOM TXT/Markdown files."""
    raw_bytes = path.read_bytes()
    if b"\x00" in raw_bytes:
        raise ExtractionError("Binary null bytes are not allowed in text documents.")

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExtractionError("Document is not valid UTF-8 text.") from exc

    normalized = normalize_extracted_text(
        decoded,
        preserve_leading_indent=(file_type == "markdown"),
    )
    if len(normalized) > max_chars:
        raise TextSizeLimitExceededError(
            f"Extracted text exceeds maximum permitted length of {max_chars} characters."
        )

    if _meaningful_char_count(normalized) < min_meaningful_chars:
        raise ExtractionError(
            "Document contains insufficient meaningful text for processing."
        )

    return ExtractedDocument(
        file_type=file_type,
        page_count=None,
        pages=[ExtractedPage(page_number=None, text=normalized)],
        normalized_text=normalized,
        character_count=len(normalized),
    )


def extract_document_text(
    path: Path,
    *,
    file_type: str,
    max_pages: int = 100,
    max_chars: int = 500_000,
    min_meaningful_chars: int = 10,
) -> ExtractedDocument:
    """Extract normalized text and page structure from a verified stored file."""
    if file_type == "pdf":
        return extract_pdf(
            path,
            max_pages=max_pages,
            max_chars=max_chars,
            min_meaningful_chars=min_meaningful_chars,
        )
    if file_type in {"txt", "markdown"}:
        return extract_text_or_markdown(
            path,
            file_type=file_type,
            max_chars=max_chars,
            min_meaningful_chars=min_meaningful_chars,
        )
    raise ExtractionError(f"Unsupported document file_type '{file_type}'.")
