"""Deterministic, token-aware structure-preserving text chunker."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Any, Protocol

from backend.services.text_extractor import ExtractedDocument

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[`#\-*])")
_TOKEN_APPROX_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class TokenCounter(Protocol):
    """Protocol for counting embedding tokens without silent truncation."""

    def count_tokens(self, text: str) -> int:
        """Return exact or conservative token count for `text`."""


class HeuristicWordPieceCounter:
    """Fallback subword-density estimator when HF tokenizer is not injected."""

    def count_tokens(self, text: str) -> int:
        """Estimate token count conservatively from lexical & punctuation units."""
        if not text:
            return 0
        pieces = _TOKEN_APPROX_RE.findall(text)
        total = 0
        for piece in pieces:
            # Words longer than 7 chars often split into multiple WordPiece tokens.
            total += max(1, (len(piece) + 5) // 6)
        return total


class HuggingFaceTokenCounter:
    """Exact HuggingFace embedding tokenizer counter (`add_special_tokens=False`)."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def count_tokens(self, text: str) -> int:
        """Count exact tokens using the active embedding model tokenizer."""
        if not text:
            return 0
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        return len(ids)


@dataclass(frozen=True)
class ChunkCandidate:
    """In-memory deterministic chunk prior to database persistence."""

    chunk_index: int
    chunk_text: str
    token_count: int
    character_count: int
    page_start: int | None
    page_end: int | None
    section_heading: str | None
    content_hash: str


@dataclass(frozen=True)
class _SemanticUnit:
    text: str
    tokens: int
    page_number: int | None
    section_heading: str | None


def _split_markdown_blocks(text: str) -> list[str]:
    """Split text on blank lines while keeping fenced ``` code blocks together."""
    blocks: list[str] = []
    current_lines: list[str] = []
    in_fence = False

    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        if not in_fence and not line.strip():
            if current_lines:
                blocks.append("\n".join(current_lines).strip())
                current_lines = []
            continue

        if not in_fence and _HEADING_RE.match(line) and current_lines:
            blocks.append("\n".join(current_lines).strip())
            current_lines = [line]
            continue

        current_lines.append(line)

    if current_lines:
        blocks.append("\n".join(current_lines).strip())
    return [b for b in blocks if b]


class TextChunker:
    """Token-bounded paragraph/sentence chunker preserving headings and page spans."""

    def __init__(
        self,
        *,
        target_tokens: int = 256,
        overlap_tokens: int = 32,
        max_tokens: int = 450,
        max_chunks: int = 1000,
        token_counter: TokenCounter | None = None,
    ) -> None:
        if target_tokens < 16:
            raise ValueError("target_tokens must be at least 16.")
        if max_tokens < target_tokens:
            raise ValueError("max_tokens must be >= target_tokens.")
        if overlap_tokens < 0 or overlap_tokens >= target_tokens:
            raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < target_tokens.")

        self.target_tokens = int(target_tokens)
        self.overlap_tokens = int(overlap_tokens)
        self.max_tokens = int(max_tokens)
        self.max_chunks = int(max_chunks)
        self.token_counter = token_counter or HeuristicWordPieceCounter()

    def _split_oversized_text(
        self,
        text: str,
        *,
        page_number: int | None,
        section_heading: str | None,
    ) -> list[_SemanticUnit]:
        tokens = self.token_counter.count_tokens(text)
        if tokens <= self.target_tokens:
            return [_SemanticUnit(text=text, tokens=max(1, tokens), page_number=page_number, section_heading=section_heading)]

        # Try splitting cleanly at sentence boundaries first.
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if len(sentences) <= 1:
            sentences = [ln.strip() for ln in text.split("\n") if ln.strip()]

        units: list[_SemanticUnit] = []
        for sent in sentences:
            sent_tokens = self.token_counter.count_tokens(sent)
            if sent_tokens <= self.max_tokens:
                units.append(
                    _SemanticUnit(
                        text=sent,
                        tokens=max(1, sent_tokens),
                        page_number=page_number,
                        section_heading=section_heading,
                    )
                )
                continue

            # Hard word-level split only when a single sentence exceeds max_tokens.
            word_unit_cap = (
                max(8, min(self.target_tokens // 2, self.overlap_tokens))
                if self.overlap_tokens > 0
                else max(16, self.target_tokens // 2)
            )
            words = sent.split()
            buf: list[str] = []
            for word in words:
                candidate = " ".join([*buf, word]) if buf else word
                cand_toks = self.token_counter.count_tokens(candidate)
                if cand_toks <= word_unit_cap:
                    buf.append(word)
                    continue
                if buf:
                    piece = " ".join(buf)
                    units.append(
                        _SemanticUnit(
                            text=piece,
                            tokens=max(1, self.token_counter.count_tokens(piece)),
                            page_number=page_number,
                            section_heading=section_heading,
                        )
                    )
                    buf = [word]
                else:
                    # Extremely long unbroken token (e.g. hex string/URL): slice characters safely.
                    chunk_chars = max(32, len(word) // 2)
                    for idx in range(0, len(word), chunk_chars):
                        sub = word[idx : idx + chunk_chars]
                        units.append(
                            _SemanticUnit(
                                text=sub,
                                tokens=max(1, self.token_counter.count_tokens(sub)),
                                page_number=page_number,
                                section_heading=section_heading,
                            )
                        )
                    buf = []
            if buf:
                piece = " ".join(buf)
                units.append(
                    _SemanticUnit(
                        text=piece,
                        tokens=max(1, self.token_counter.count_tokens(piece)),
                        page_number=page_number,
                        section_heading=section_heading,
                    )
                )
        return units

    def chunk_document(self, extracted: ExtractedDocument) -> list[ChunkCandidate]:
        """Split an ExtractedDocument into ordered, token-bounded overlapping chunks."""
        units: list[_SemanticUnit] = []
        active_heading: str | None = None

        for page in extracted.pages:
            for block in _split_markdown_blocks(page.text):
                first_line = block.split("\n", 1)[0]
                heading_match = _HEADING_RE.match(first_line)
                if heading_match:
                    active_heading = heading_match.group(2).strip()[:255] or None
                units.extend(
                    self._split_oversized_text(
                        block,
                        page_number=page.page_number,
                        section_heading=active_heading,
                    )
                )

        if not units:
            raise ValueError("Extracted document produced zero chunkable units.")

        chunks: list[ChunkCandidate] = []
        current_units: list[_SemanticUnit] = []

        def _flush_current() -> None:
            if not current_units:
                return
            joined = "\n\n".join(u.text for u in current_units).strip()
            if not joined:
                return
            tok_count = self.token_counter.count_tokens(joined)
            if tok_count <= 0:
                return
            # Avoid exact duplicate adjacent chunk if overlap alone carried over at EOF.
            if chunks and chunks[-1].chunk_text == joined:
                return

            pages = [u.page_number for u in current_units if u.page_number is not None]
            page_start = min(pages) if pages else None
            page_end = max(pages) if pages else None
            heading = next((u.section_heading for u in current_units if u.section_heading), None)
            content_hash = hashlib.sha256(joined.encode("utf-8")).hexdigest()

            chunks.append(
                ChunkCandidate(
                    chunk_index=len(chunks),
                    chunk_text=joined,
                    token_count=tok_count,
                    character_count=len(joined),
                    page_start=page_start,
                    page_end=page_end,
                    section_heading=heading,
                    content_hash=content_hash,
                )
            )
            if len(chunks) > self.max_chunks:
                raise ValueError(
                    f"Document chunk count exceeds maximum limit of {self.max_chunks}."
                )

        for unit in units:
            if not current_units:
                current_units.append(unit)
                continue

            combined_text = "\n\n".join([*(u.text for u in current_units), unit.text])
            combined_tokens = self.token_counter.count_tokens(combined_text)
            if combined_tokens <= self.target_tokens or (
                combined_tokens <= self.max_tokens and len(current_units) == 0
            ):
                current_units.append(unit)
                continue

            # Flush full chunk before starting next with token-bounded overlap.
            _flush_current()

            if self.overlap_tokens > 0:
                overlap_units: list[_SemanticUnit] = []
                overlap_tok_total = 0
                for prev in reversed(current_units):
                    if prev.tokens + overlap_tok_total > self.overlap_tokens:
                        break
                    overlap_units.insert(0, prev)
                    overlap_tok_total += prev.tokens
                # Ensure adding `unit` alongside overlap does not exceed max_tokens.
                while overlap_units:
                    cand = "\n\n".join([*(u.text for u in overlap_units), unit.text])
                    if self.token_counter.count_tokens(cand) <= self.max_tokens:
                        break
                    overlap_units.pop(0)
                current_units = [*overlap_units, unit]
            else:
                current_units = [unit]

        _flush_current()
        return chunks
