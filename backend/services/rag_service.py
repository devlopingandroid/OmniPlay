"""Reusable RAG orchestration layer combining policy, retrieval, and bounded context construction."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import json
import logging
import time
from typing import Any
from uuid import UUID

from sqlalchemy.orm import sessionmaker

from backend.core.config import Settings
from backend.schemas.rag import KnowledgeSource, RAGTelemetry
from backend.services.context_manager import (
    BuiltContext,
    ContextManager,
    apply_assistant_identity_boundary,
)
from backend.services.knowledge_cache import KnowledgeCache, get_shared_knowledge_cache
from backend.services.llm_service import AgentSnapshot
from backend.services.model_manager import ModelInitializationError, ModelManager
from backend.services.rag_context_builder import (
    build_rag_system_prompt,
    format_knowledge_evidence_block,
)
from backend.services.retrieval_policy import evaluate_retrieval_policy
from backend.services.retrieval_service import RetrievedChunk, retrieve_for_agent_sync
from backend.services.vector_search_service import (
    EmbeddingCompatibilityError,
    ExactSearchCapacityError,
    InvalidRetrievalQueryError,
    VectorSearchError,
    count_ready_agent_chunks,
)

logger = logging.getLogger("voice_ai_platform.rag_service")

_NO_EVIDENCE_REPLY = (
    "I couldn't find that information in the available knowledge base."
)
_RETRIEVAL_UNAVAILABLE_REPLY = (
    "I couldn't access the knowledge base right now to verify that information. "
    "Please try again shortly."
)


@dataclass(frozen=True)
class PreparedRAGTurn:
    """Output of optional RAG orchestration handed to chat/voice LLM callers."""

    built_context: BuiltContext
    sources: list[KnowledgeSource]
    telemetry: RAGTelemetry
    fallback_direct_response: str | None = None


def _truncate_snippet(text: str, limit: int = 180) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: limit - 3].rstrip()}..."


def _to_knowledge_sources(chunks: Sequence[RetrievedChunk]) -> list[KnowledgeSource]:
    return [
        KnowledgeSource(
            knowledge_base_id=chunk.knowledge_base_id,
            document_id=chunk.document_id,
            document_name=chunk.document_name,
            chunk_id=chunk.chunk_id,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            similarity_score=chunk.similarity_score,
            snippet=_truncate_snippet(chunk.text),
        )
        for chunk in chunks
    ]


def _sanitize_retrieval_error(exc: Exception) -> str:
    if isinstance(exc, EmbeddingCompatibilityError):
        return "Stored document vectors need reprocessing for the active embedding model."
    if isinstance(exc, ExactSearchCapacityError):
        return "Attached knowledge corpus exceeds exact vector search capacity."
    if isinstance(exc, ModelInitializationError):
        return "Local embedding engine is currently unavailable."
    if isinstance(exc, TimeoutError):
        return "Knowledge base retrieval timed out."
    if isinstance(exc, InvalidRetrievalQueryError):
        return "Query is invalid for knowledge retrieval."
    return f"Knowledge retrieval failed ({type(exc).__name__})."


def prepare_rag_turn_sync(
    *,
    db_bind: Any,
    owner_id: UUID | None,
    agent: AgentSnapshot,
    current_user_message: str,
    history_messages: Sequence[dict[str, str]],
    model_manager: ModelManager,
    settings: Settings,
    cache: KnowledgeCache | None = None,
) -> PreparedRAGTurn:
    """Evaluate retrieval policy, retrieve authorized chunks if eligible, and build bounded context."""
    ctx_manager = ContextManager(settings=settings)
    policy_name = (
        agent.knowledge_response_policy
        if agent.knowledge_response_policy in ("knowledge_only", "hybrid")
        else settings.RAG_DEFAULT_POLICY
    )
    rag_enabled = bool(getattr(agent, "rag_enabled", False))

    if not rag_enabled or owner_id is None:
        built = ctx_manager.build(
            system_prompt=apply_assistant_identity_boundary(agent.system_prompt),
            history_messages=history_messages,
            current_user_message=current_user_message,
            max_output_tokens=agent.max_tokens,
        )
        return PreparedRAGTurn(
            built_context=built,
            sources=[],
            telemetry=RAGTelemetry(
                rag_enabled=rag_enabled,
                policy=policy_name,  # type: ignore[arg-type]
                retrieval_executed=False,
                grounded=False,
                status="disabled",
            ),
        )

    session_factory = sessionmaker(
        bind=db_bind,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    t_filter0 = time.perf_counter()
    db = session_factory()
    try:
        ready_chunks = count_ready_agent_chunks(
            db,
            owner_id=owner_id,
            agent_id=agent.id,
        )
        initial_filter_s = round(time.perf_counter() - t_filter0, 4)

        decision = evaluate_retrieval_policy(
            rag_enabled=True,
            knowledge_response_policy=policy_name,
            ready_chunk_count=ready_chunks,
            current_user_message=current_user_message,
            history_messages=history_messages,
            max_query_chars=settings.RETRIEVAL_MAX_QUERY_CHARS,
        )

        # Short-circuit greetings cleanly without retrieval or hallucinated citations.
        if decision.reason == "skipped_greeting":
            t_ctx0 = time.perf_counter()
            built = ctx_manager.build(
                system_prompt=apply_assistant_identity_boundary(agent.system_prompt),
                history_messages=history_messages,
                current_user_message=current_user_message,
                max_output_tokens=agent.max_tokens,
            )
            ctx_build_s = round(time.perf_counter() - t_ctx0, 4)
            return PreparedRAGTurn(
                built_context=built,
                sources=[],
                telemetry=RAGTelemetry(
                    rag_enabled=True,
                    policy=policy_name,  # type: ignore[arg-type]
                    retrieval_executed=False,
                    grounded=False,
                    status="skipped_greeting",
                    retrieval_filtering_latency_seconds=initial_filter_s,
                    context_build_latency_seconds=ctx_build_s,
                    total_retrieval_latency_seconds=initial_filter_s,
                ),
            )

        # Knowledge-only agents without any active KB/ready docs still stay safely un-fabricated.
        if decision.reason == "skipped_no_knowledge_base":
            t_ctx0 = time.perf_counter()
            if policy_name == "knowledge_only":
                built = ctx_manager.build(
                    system_prompt=build_rag_system_prompt(
                        agent.system_prompt,
                        policy="knowledge_only",
                        has_knowledge_turn=True,
                    ),
                    history_messages=history_messages,
                    current_user_message=current_user_message,
                    max_output_tokens=agent.max_tokens,
                )
                ctx_build_s = round(time.perf_counter() - t_ctx0, 4)
                return PreparedRAGTurn(
                    built_context=built,
                    sources=[],
                    telemetry=RAGTelemetry(
                        rag_enabled=True,
                        policy="knowledge_only",
                        retrieval_executed=False,
                        grounded=False,
                        status="skipped_no_knowledge_base",
                        retrieval_filtering_latency_seconds=initial_filter_s,
                        context_build_latency_seconds=ctx_build_s,
                        total_retrieval_latency_seconds=initial_filter_s,
                    ),
                    fallback_direct_response=_NO_EVIDENCE_REPLY,
                )

            built = ctx_manager.build(
                system_prompt=apply_assistant_identity_boundary(agent.system_prompt),
                history_messages=history_messages,
                current_user_message=current_user_message,
                max_output_tokens=agent.max_tokens,
            )
            ctx_build_s = round(time.perf_counter() - t_ctx0, 4)
            return PreparedRAGTurn(
                built_context=built,
                sources=[],
                telemetry=RAGTelemetry(
                    rag_enabled=True,
                    policy="hybrid",
                    retrieval_executed=False,
                    grounded=False,
                    status="skipped_no_knowledge_base",
                    retrieval_filtering_latency_seconds=initial_filter_s,
                    context_build_latency_seconds=ctx_build_s,
                    total_retrieval_latency_seconds=initial_filter_s,
                ),
            )

        # Calculate safe available budget for retrieved evidence so Qwen context & recent turns fit.
        system_prompt_rag = build_rag_system_prompt(
            agent.system_prompt,
            policy=policy_name,
            has_knowledge_turn=True,
        )
        prompt_limit = (
            settings.LLM_CONTEXT_SIZE
            - agent.max_tokens
            - settings.CONTEXT_SAFETY_MARGIN_TOKENS
        )
        mandatory_cost = (
            ctx_manager.estimate_message_tokens("system", system_prompt_rag)
            + ctx_manager.estimate_message_tokens("user", current_user_message)
        )
        reserve_for_recent_turn = min(160, sum(
            ctx_manager.estimate_message_tokens(
                str(m.get("role", "user")), str(m.get("content", ""))
            )
            for m in history_messages[-2:]
        )) if history_messages else 0
        max_rag_space = max(0, prompt_limit - mandatory_cost - reserve_for_recent_turn)
        eff_rag_budget = min(
            int(getattr(agent, "rag_context_token_budget", settings.RETRIEVAL_CONTEXT_TOKEN_BUDGET)),
            max_rag_space if max_rag_space >= 80 else max(0, prompt_limit - mandatory_cost),
        )

        # Release any read transaction before invoking BGE query embedding & search.
        db.rollback()
        try:
            active_cache = cache or get_shared_knowledge_cache(settings)
            ret = retrieve_for_agent_sync(
                db,
                owner_id=owner_id,
                agent_id=agent.id,
                query=decision.retrieval_query,
                model_manager=model_manager,
                settings=settings,
                top_k=int(getattr(agent, "retrieval_top_k", settings.RETRIEVAL_TOP_K_DEFAULT)),
                min_similarity=float(
                    getattr(
                        agent,
                        "retrieval_min_similarity",
                        settings.RETRIEVAL_SIMILARITY_THRESHOLD,
                    )
                ),
                max_context_tokens=eff_rag_budget if eff_rag_budget > 0 else None,
                cache=active_cache,
                require_active_agent=True,
            )
        except (
            EmbeddingCompatibilityError,
            ExactSearchCapacityError,
            InvalidRetrievalQueryError,
            ModelInitializationError,
            VectorSearchError,
            TimeoutError,
        ) as exc:
            err_msg = _sanitize_retrieval_error(exc)
            logger.warning("RAG retrieval failed for agent=%s: %s", agent.id, err_msg)
            t_ctx0 = time.perf_counter()
            if policy_name == "knowledge_only":
                built = ctx_manager.build(
                    system_prompt=apply_assistant_identity_boundary(agent.system_prompt),
                    history_messages=history_messages,
                    current_user_message=current_user_message,
                    max_output_tokens=agent.max_tokens,
                )
                return PreparedRAGTurn(
                    built_context=built,
                    sources=[],
                    telemetry=RAGTelemetry(
                        rag_enabled=True,
                        policy="knowledge_only",
                        retrieval_executed=True,
                        grounded=False,
                        status="retrieval_failed",
                        retrieval_filtering_latency_seconds=initial_filter_s,
                        context_build_latency_seconds=round(time.perf_counter() - t_ctx0, 4),
                        total_retrieval_latency_seconds=round(time.perf_counter() - t_filter0, 4),
                        error=err_msg,
                    ),
                    fallback_direct_response=_RETRIEVAL_UNAVAILABLE_REPLY,
                )

            built = ctx_manager.build(
                system_prompt=apply_assistant_identity_boundary(agent.system_prompt),
                history_messages=history_messages,
                current_user_message=current_user_message,
                max_output_tokens=agent.max_tokens,
            )
            return PreparedRAGTurn(
                built_context=built,
                sources=[],
                telemetry=RAGTelemetry(
                    rag_enabled=True,
                    policy="hybrid",
                    retrieval_executed=True,
                    grounded=False,
                    status="retrieval_failed",
                    retrieval_filtering_latency_seconds=initial_filter_s,
                    context_build_latency_seconds=round(time.perf_counter() - t_ctx0, 4),
                    total_retrieval_latency_seconds=round(time.perf_counter() - t_filter0, 4),
                    error=err_msg,
                ),
            )
    finally:
        db.close()

    t_ctx0 = time.perf_counter()
    formatted = format_knowledge_evidence_block(
        ret.chunks,
        max_tokens=max(80, eff_rag_budget),
        empty_status_note="No relevant passages matched the user's question.",
    )
    included_sources = _to_knowledge_sources(formatted.included_chunks)
    has_evidence = len(included_sources) > 0

    built = ctx_manager.build(
        system_prompt=system_prompt_rag,
        history_messages=history_messages,
        current_user_message=current_user_message,
        knowledge_context=formatted.evidence_message,
        max_output_tokens=agent.max_tokens,
    )
    ctx_build_s = round(time.perf_counter() - t_ctx0, 4)

    return PreparedRAGTurn(
        built_context=built,
        sources=included_sources,
        telemetry=RAGTelemetry(
            rag_enabled=True,
            policy=policy_name,  # type: ignore[arg-type]
            retrieval_executed=True,
            grounded=has_evidence,
            status="grounded" if has_evidence else "no_relevant_knowledge",
            query_embedding_latency_seconds=ret.embedding_latency_seconds,
            vector_search_latency_seconds=ret.search_latency_seconds,
            retrieval_filtering_latency_seconds=ret.filtering_latency_seconds,
            context_build_latency_seconds=ctx_build_s,
            total_retrieval_latency_seconds=ret.total_retrieval_latency_seconds,
            candidate_chunk_count=ret.candidate_chunk_count,
            selected_chunk_count=len(included_sources),
            retrieved_context_tokens=built.retrieved_context_tokens,
            cache_hit=ret.cache_hit,
        ),
    )


def summarize_sources_header(sources: Sequence[KnowledgeSource], max_len: int = 240) -> str:
    """Format sanitized document names & page spans for compact HTTP response headers."""
    parts: list[str] = []
    for src in sources:
        if src.page_start is not None:
            if src.page_end is not None and src.page_end != src.page_start:
                parts.append(f"{src.document_name} (pp.{src.page_start}-{src.page_end})")
            else:
                parts.append(f"{src.document_name} (p.{src.page_start})")
        else:
            parts.append(src.document_name)
    joined = "; ".join(parts)
    return joined[:max_len]


def rag_http_headers_from_metrics(metrics: dict[str, Any]) -> dict[str, str]:
    """Build backward-compatible HTTP headers summarizing RAG retrieval timing and provenance."""
    headers: dict[str, str] = {
        "X-Retrieval-Latency-Seconds": f"{float(metrics.get('rag_latency_seconds', 0.0)):.4f}",
        "X-RAG-Grounded": "true" if metrics.get("rag_grounded") else "false",
        "X-RAG-Status": str(metrics.get("rag_status", "disabled")),
        "X-RAG-Source-Count": str(int(metrics.get("rag_source_count", 0))),
    }
    summary = str(metrics.get("rag_sources_summary") or "").strip()
    if summary:
        headers["X-RAG-Sources-Summary"] = summary
    return headers


def serialize_sources_for_db(sources: Sequence[KnowledgeSource] | None) -> str | None:
    """Serialize compact source provenance metadata without duplicating chunk text."""
    if not sources:
        return None
    compact = [
        {
            "knowledge_base_id": str(src.knowledge_base_id),
            "document_id": str(src.document_id),
            "document_name": src.document_name,
            "chunk_id": str(src.chunk_id),
            "page_start": src.page_start,
            "page_end": src.page_end,
            "similarity_score": src.similarity_score,
        }
        for src in sources
    ]
    return json.dumps(compact)


async def prepare_rag_turn_async(
    *,
    db_bind: Any,
    owner_id: UUID | None,
    agent: AgentSnapshot,
    current_user_message: str,
    history_messages: Sequence[dict[str, str]],
    model_manager: ModelManager,
    settings: Settings,
    cache: KnowledgeCache | None = None,
) -> PreparedRAGTurn:
    """Async non-blocking wrapper offloading RAG retrieval and context construction."""
    return await asyncio.to_thread(
        prepare_rag_turn_sync,
        db_bind=db_bind,
        owner_id=owner_id,
        agent=agent,
        current_user_message=current_user_message,
        history_messages=history_messages,
        model_manager=model_manager,
        settings=settings,
        cache=cache,
    )
