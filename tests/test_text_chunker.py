"""Phase 5.2 deterministic tests for token-aware structure-preserving text chunker."""

from __future__ import annotations

from backend.services.text_chunker import (
    HeuristicWordPieceCounter,
    HuggingFaceTokenCounter,
    TextChunker,
)
from backend.services.text_extractor import ExtractedDocument, ExtractedPage


def test_chunker_preserves_headings_pages_and_deterministic_ordering() -> None:
    """Verify deterministic chunks preserve Markdown headings, multi-page spans, and hashes."""
    doc = ExtractedDocument(
        file_type="pdf",
        page_count=2,
        pages=[
            ExtractedPage(
                page_number=1,
                text=(
                    "# Refund Policy\n\n"
                    + "Customers may request a full refund within 14 calendar days of purchase. " * 12
                ).strip(),
            ),
            ExtractedPage(
                page_number=2,
                text=(
                    "## Exceptions\n\n"
                    + "Enterprise custom deployments follow the signed master service agreement. " * 12
                ).strip(),
            ),
        ],
        normalized_text="",
        character_count=100,
    )

    chunker = TextChunker(
        target_tokens=80,
        overlap_tokens=16,
        max_tokens=120,
        token_counter=HeuristicWordPieceCounter(),
    )
    chunks_a = chunker.chunk_document(doc)
    chunks_b = chunker.chunk_document(doc)

    assert len(chunks_a) >= 3
    assert chunks_a == chunks_b
    assert [c.chunk_index for c in chunks_a] == list(range(len(chunks_a)))
    assert all(0 < c.token_count <= 120 for c in chunks_a)
    assert chunks_a[0].section_heading == "Refund Policy"
    assert chunks_a[0].page_start == 1
    assert any(c.section_heading == "Exceptions" for c in chunks_a)
    assert any(c.page_end == 2 for c in chunks_a)


def test_chunker_respects_embedding_tokenizer_and_prevents_oversized_chunks() -> None:
    """Verify exact HuggingFace-style token counting splits huge paragraphs without truncation."""

    class FakeWhitespaceTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            return [len(tok) for tok in text.split()]

    huge_paragraph = " ".join(f"term{i}" for i in range(600))
    doc = ExtractedDocument(
        file_type="txt",
        page_count=None,
        pages=[ExtractedPage(page_number=None, text=huge_paragraph)],
        normalized_text=huge_paragraph,
        character_count=len(huge_paragraph),
    )

    counter = HuggingFaceTokenCounter(FakeWhitespaceTokenizer())
    chunker = TextChunker(
        target_tokens=100,
        overlap_tokens=15,
        max_tokens=150,
        token_counter=counter,
    )
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 6
    assert all(0 < c.token_count <= 150 for c in chunks)
    # Overlap check: trailing terms from chunk N appear at start of chunk N+1
    assert any(w in chunks[1].chunk_text for w in chunks[0].chunk_text.split()[-10:])
