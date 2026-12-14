"""High-level semantic retrieval service: threshold filtering, deduplication, and budgeting."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import math
import re
import time
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import Settings
from backend.services.knowledge_cache import KnowledgeCache, get_shared_knowledge_cache
from backend.services.model_manager import ModelManager
from backend.services.vector_search_service import (
    VectorCandidate,
    VectorSearchResult,
    search_agent_knowledge_vectors,
    search_knowledge_base_vectors,
)


class RetrievalTimeoutError(TimeoutError):
    """Raised when semantic retrieval exceeds the configured timeout budget."""


@dataclass(frozen=True)
class RetrievedChunk:
    """Selected knowledge chunk returned by semantic retrieval."""

    knowledge_base_id: UUID
    document_id: UUID
    document_name: str
    chunk_id: UUID
    chunk_index: int
    page_start: int | None
    page_end: int | None
    section_heading: str | None
    text: str
    token_count: int
    estimated_qwen_tokens: int
    similarity_score: float


@dataclass(frozen=True)
class RetrievalResult:
    """Complete semantic retrieval response with selected chunks and stage timings."""

    query: str
    chunks: list[RetrievedChunk]
    filtering_latency_seconds: float
    embedding_latency_seconds: float
    search_latency_seconds: float
    total_retrieval_latency_seconds: float
    candidate_chunk_count: int
    selected_chunk_count: int
    retrieved_tokens_estimate: int
    cache_hit: bool


def estimate_qwen_tokens(text: str, *, chars_per_token: float = 3.2) -> int:
    """Conservatively estimate Qwen BPE token count for RAG context budgeting.

    Documented estimation strategy:
        Uses a conservative character-to-token ratio (`chars_per_token=3.2`,
        plus small structural framing overhead) rather than reusing BGE's
        WordPiece token count, because English WordPiece and Qwen3 BPE can
        segment punctuation, numbers, and Markdown differently.
    """
    cleaned = text or ""
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / max(1.0, chars_per_token))) + 8


def _is_redundant_overlap(
    candidate: VectorCandidate,
    selected: list[VectorCandidate],
) -> bool:
    """Detect exact duplicates or heavily overlapping adjacent chunks in the same document."""
    cand_words: set[str] | None = None
    for prev in selected:
        if prev.content_hash == candidate.content_hash:
            return True
        if (
            prev.document_id == candidate.document_id
            and abs(prev.chunk_index - candidate.chunk_index) <= 1
        ):
            if cand_words is None:
                cand_words = set(candidate.text.lower().split())
            prev_words = set(prev.text.lower().split())
            if cand_words and prev_words:
                jaccard = len(cand_words & prev_words) / len(cand_words | prev_words)
                if jaccard >= 0.85:
                    return True
    return False


_RAG_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "from", "with", "as",
    "do", "does", "did", "can", "could", "should", "would", "will",
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "and", "or", "if", "then", "than", "that", "this", "these", "those",
    "me", "my", "you", "your", "we", "our", "it", "its", "about", "into",
    "according", "tell", "give", "please", "need", "have", "has", "had",
})
_LEX_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")


def _extract_lexical_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for raw in _LEX_TOKEN_RE.findall((text or "").lower()):
        if raw in _RAG_STOPWORDS:
            continue
        if len(raw) >= 2 or raw.isdigit():
            terms.add(raw)
    return terms


def _compute_hybrid_score(
    *,
    cosine_score: float,
    query_terms: set[str],
    candidate_text: str,
    section_heading: str | None,
    min_similarity: float,
) -> float:
    """Apply lightweight lexical exact-term boost only to semantically plausible chunks."""
    if not query_terms or cosine_score < max(0.30, min_similarity - 0.06):
        return cosine_score
    cand_haystack = f"{section_heading or ''} {candidate_text}".lower()
    cand_terms = _extract_lexical_terms(cand_haystack)
    if not cand_terms:
        return cosine_score
    matched = sum(1 for qt in query_terms if qt in cand_terms or (len(qt) >= 4 and qt in cand_haystack))
    if matched == 0:
        return cosine_score
    ratio = matched / float(len(query_terms))
    return min(1.0, cosine_score + 0.08 * ratio)


def select_relevant_chunks(
    search_result: VectorSearchResult,
    *,
    top_k: int,
    min_similarity: float,
    max_context_tokens: int | None = None,
    query: str | None = None,
) -> list[RetrievedChunk]:
    """Apply hybrid semantic+lexical ranking, threshold filtering, deduplication, and token budgeting.

    Never forces sub-threshold chunks into results just to satisfy `top_k`.
    Preserves true cosine `similarity_score` on returned `RetrievedChunk` entries.
    """
    effective_query = query if query is not None else getattr(search_result, "query", "")
    query_terms = _extract_lexical_terms(effective_query)

    scored_candidates: list[tuple[float, VectorCandidate]] = []
    for candidate in search_result.candidates:
        hybrid_score = _compute_hybrid_score(
            cosine_score=candidate.similarity_score,
            query_terms=query_terms,
            candidate_text=candidate.text,
            section_heading=candidate.section_heading,
            min_similarity=min_similarity,
        )
        scored_candidates.append((hybrid_score, candidate))

    scored_candidates.sort(
        key=lambda item: (item[0], item[1].similarity_score, -item[1].chunk_index),
        reverse=True,
    )

    accepted_raw: list[VectorCandidate] = []
    accepted: list[RetrievedChunk] = []
    used_tokens = 0
    limit_k = max(1, int(top_k))

    for hybrid_score, candidate in scored_candidates:
        if hybrid_score < min_similarity:
            continue
        if _is_redundant_overlap(candidate, accepted_raw):
            continue

        est_tokens = estimate_qwen_tokens(candidate.text)
        if max_context_tokens is not None and used_tokens + est_tokens > max_context_tokens:
            continue

        accepted_raw.append(candidate)
        accepted.append(
            RetrievedChunk(
                knowledge_base_id=candidate.knowledge_base_id,
                document_id=candidate.document_id,
                document_name=candidate.document_name,
                chunk_id=candidate.chunk_id,
                chunk_index=candidate.chunk_index,
                page_start=candidate.page_start,
                page_end=candidate.page_end,
                section_heading=candidate.section_heading,
                text=candidate.text,
                token_count=candidate.token_count,
                estimated_qwen_tokens=est_tokens,
                similarity_score=candidate.similarity_score,
            )
        )
        used_tokens += est_tokens
        if len(accepted) >= limit_k:
            break

    return accepted


def retrieve_for_knowledge_base_sync(
    db: Session,
    *,
    owner_id: UUID,
    knowledge_base_id: UUID,
    query: str,
    model_manager: ModelManager,
    settings: Settings,
    top_k: int | None = None,
    min_similarity: float | None = None,
    max_context_tokens: int | None = None,
    cache: KnowledgeCache | None = None,
) -> RetrievalResult:
    """Execute synchronous semantic retrieval scoped to one owned knowledge base."""
    t0 = time.perf_counter()
    eff_top_k = max(
        1,
        min(
            settings.RETRIEVAL_TOP_K_MAX,
            int(top_k if top_k is not None else settings.RETRIEVAL_TOP_K_DEFAULT),
        ),
    )
    eff_threshold = float(
        min_similarity
        if min_similarity is not None
        else settings.RETRIEVAL_SIMILARITY_THRESHOLD
    )
    candidate_k = max(eff_top_k, int(settings.RETRIEVAL_CANDIDATE_K))

    search_result = search_knowledge_base_vectors(
        db,
        owner_id=owner_id,
        knowledge_base_id=knowledge_base_id,
        query=query,
        candidate_k=candidate_k,
        model_manager=model_manager,
        settings=settings,
        cache=cache,
    )
    selected = select_relevant_chunks(
        search_result,
        top_k=eff_top_k,
        min_similarity=eff_threshold,
        max_context_tokens=max_context_tokens,
        query=query,
    )
    total_seconds = round(time.perf_counter() - t0, 4)

    return RetrievalResult(
        query=" ".join((query or "").split()).strip(),
        chunks=selected,
        filtering_latency_seconds=search_result.filtering_latency_seconds,
        embedding_latency_seconds=search_result.embedding_latency_seconds,
        search_latency_seconds=search_result.search_latency_seconds,
        total_retrieval_latency_seconds=total_seconds,
        candidate_chunk_count=search_result.candidate_chunk_count,
        selected_chunk_count=len(selected),
        retrieved_tokens_estimate=sum(c.estimated_qwen_tokens for c in selected),
        cache_hit=search_result.cache_hit,
    )


def retrieve_for_agent_sync(
    db: Session,
    *,
    owner_id: UUID,
    agent_id: UUID,
    query: str,
    model_manager: ModelManager,
    settings: Settings,
    top_k: int | None = None,
    min_similarity: float | None = None,
    max_context_tokens: int | None = None,
    cache: KnowledgeCache | None = None,
    require_active_agent: bool = True,
) -> RetrievalResult:
    """Execute synchronous semantic retrieval across all active KBs attached to an agent."""
    t0 = time.perf_counter()
    eff_top_k = max(
        1,
        min(
            settings.RETRIEVAL_TOP_K_MAX,
            int(top_k if top_k is not None else settings.RETRIEVAL_TOP_K_DEFAULT),
        ),
    )
    eff_threshold = float(
        min_similarity
        if min_similarity is not None
        else settings.RETRIEVAL_SIMILARITY_THRESHOLD
    )
    candidate_k = max(eff_top_k, int(settings.RETRIEVAL_CANDIDATE_K))

    search_result = search_agent_knowledge_vectors(
        db,
        owner_id=owner_id,
        agent_id=agent_id,
        query=query,
        candidate_k=candidate_k,
        model_manager=model_manager,
        settings=settings,
        cache=cache,
        require_active_agent=require_active_agent,
    )
    selected = select_relevant_chunks(
        search_result,
        top_k=eff_top_k,
        min_similarity=eff_threshold,
        max_context_tokens=max_context_tokens,
        query=query,
    )
    total_seconds = round(time.perf_counter() - t0, 4)

    return RetrievalResult(
        query=" ".join((query or "").split()).strip(),
        chunks=selected,
        filtering_latency_seconds=search_result.filtering_latency_seconds,
        embedding_latency_seconds=search_result.embedding_latency_seconds,
        search_latency_seconds=search_result.search_latency_seconds,
        total_retrieval_latency_seconds=total_seconds,
        candidate_chunk_count=search_result.candidate_chunk_count,
        selected_chunk_count=len(selected),
        retrieved_tokens_estimate=sum(c.estimated_qwen_tokens for c in selected),
        cache_hit=search_result.cache_hit,
    )


def _run_with_fresh_session(
    db_bind: Any,
    fn,
    **kwargs,
) -> RetrievalResult:
    session_factory = sessionmaker(
        bind=db_bind,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    db = session_factory()
    try:
        return fn(db, **kwargs)
    finally:
        db.close()


async def retrieve_for_knowledge_base_async(
    *,
    db_bind: Any,
    owner_id: UUID,
    knowledge_base_id: UUID,
    query: str,
    model_manager: ModelManager,
    settings: Settings,
    top_k: int | None = None,
    min_similarity: float | None = None,
    max_context_tokens: int | None = None,
    cache: KnowledgeCache | None = None,
) -> RetrievalResult:
    """Offload KB semantic retrieval off the event loop with bounded timeout."""
    active_cache = cache or get_shared_knowledge_cache(settings)
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                _run_with_fresh_session,
                db_bind,
                retrieve_for_knowledge_base_sync,
                owner_id=owner_id,
                knowledge_base_id=knowledge_base_id,
                query=query,
                model_manager=model_manager,
                settings=settings,
                top_k=top_k,
                min_similarity=min_similarity,
                max_context_tokens=max_context_tokens,
                cache=active_cache,
            ),
            timeout=float(settings.RETRIEVAL_TIMEOUT_SECONDS),
        )
    except TimeoutError as exc:
        raise RetrievalTimeoutError("Knowledge base retrieval timed out.") from exc


async def retrieve_for_agent_async(
    *,
    db_bind: Any,
    owner_id: UUID,
    agent_id: UUID,
    query: str,
    model_manager: ModelManager,
    settings: Settings,
    top_k: int | None = None,
    min_similarity: float | None = None,
    max_context_tokens: int | None = None,
    cache: KnowledgeCache | None = None,
    require_active_agent: bool = True,
) -> RetrievalResult:
    """Offload agent semantic retrieval off the event loop with bounded timeout."""
    active_cache = cache or get_shared_knowledge_cache(settings)
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(
                _run_with_fresh_session,
                db_bind,
                retrieve_for_agent_sync,
                owner_id=owner_id,
                agent_id=agent_id,
                query=query,
                model_manager=model_manager,
                settings=settings,
                top_k=top_k,
                min_similarity=min_similarity,
                max_context_tokens=max_context_tokens,
                cache=active_cache,
                require_active_agent=require_active_agent,
            ),
            timeout=float(settings.RETRIEVAL_TIMEOUT_SECONDS),
        )
    except TimeoutError as exc:
        raise RetrievalTimeoutError("Agent knowledge retrieval timed out.") from exc
