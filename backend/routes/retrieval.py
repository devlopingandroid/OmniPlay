"""REST API endpoints for authorized Phase 5.4 semantic vector retrieval."""

from __future__ import annotations

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.core.config import Settings, get_settings
from backend.core.database import get_db
from backend.core.dependencies import Principal, require_scopes
from backend.schemas.retrieval import (
    RetrievalMetrics,
    RetrievedChunkResult,
    SemanticSearchRequest,
    SemanticSearchResponse,
)
from backend.services.agent_service import AgentNotFoundError
from backend.services.knowledge_base_service import (
    KnowledgeBaseInactiveError,
    KnowledgeBaseNotFoundError,
)
from backend.services.knowledge_cache import get_shared_knowledge_cache
from backend.services.llm_service import InactiveAgentError
from backend.services.model_manager import (
    ModelInitializationError,
    ModelManager,
    get_model_manager,
)
from backend.services.retrieval_service import (
    RetrievalResult,
    RetrievalTimeoutError,
    retrieve_for_agent_async,
    retrieve_for_knowledge_base_async,
)
from backend.services.vector_search_service import (
    EmbeddingCompatibilityError,
    ExactSearchCapacityError,
    InvalidRetrievalQueryError,
    VectorSearchError,
)

logger = logging.getLogger("voice_ai_platform.routes.retrieval")

router = APIRouter(tags=["Knowledge Retrieval"])


def _to_search_response(res: RetrievalResult) -> SemanticSearchResponse:
    return SemanticSearchResponse(
        query=res.query,
        results=[
            RetrievedChunkResult(
                knowledge_base_id=chunk.knowledge_base_id,
                document_id=chunk.document_id,
                document_name=chunk.document_name,
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                section_heading=chunk.section_heading,
                text=chunk.text,
                similarity_score=chunk.similarity_score,
            )
            for chunk in res.chunks
        ],
        metrics=RetrievalMetrics(
            filtering_latency_seconds=res.filtering_latency_seconds,
            embedding_latency_seconds=res.embedding_latency_seconds,
            search_latency_seconds=res.search_latency_seconds,
            total_retrieval_latency_seconds=res.total_retrieval_latency_seconds,
            candidate_chunk_count=res.candidate_chunk_count,
            selected_chunk_count=res.selected_chunk_count,
            retrieved_tokens_estimate=res.retrieved_tokens_estimate,
            cache_hit=res.cache_hit,
        ),
    )


@router.post(
    "/knowledge-bases/{knowledge_base_id}/search",
    response_model=SemanticSearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Semantic search within an owned active Knowledge Base",
    description=(
        "Embeds the query locally via `BAAI/bge-small-en-v1.5`, restricts candidate vectors "
        "to `ready` documents inside the owned active knowledge base, ranks via exact cosine "
        "similarity, applies threshold and deduplication filters, and returns relevant chunks "
        "with measured latency telemetry."
    ),
)
async def search_knowledge_base_endpoint(
    knowledge_base_id: UUID,
    payload: SemanticSearchRequest,
    request: Request,
    principal: Principal = Depends(require_scopes("knowledge:read")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    model_manager: ModelManager = Depends(get_model_manager),
) -> SemanticSearchResponse:
    """Execute authorized semantic vector retrieval scoped to a single Knowledge Base."""
    db_bind = db.get_bind()
    db.rollback()
    db.close()

    cache = getattr(request.app.state, "knowledge_cache", None) or get_shared_knowledge_cache(settings)
    try:
        result = await retrieve_for_knowledge_base_async(
            db_bind=db_bind,
            owner_id=principal.user_id,
            knowledge_base_id=knowledge_base_id,
            query=payload.query,
            model_manager=model_manager,
            settings=settings,
            top_k=payload.top_k,
            min_similarity=payload.min_similarity,
            cache=cache,
        )
    except KnowledgeBaseNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found.",
        ) from exc
    except (KnowledgeBaseInactiveError, InvalidRetrievalQueryError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (EmbeddingCompatibilityError, ExactSearchCapacityError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ModelInitializationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except RetrievalTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Semantic retrieval timed out.",
        ) from exc
    except VectorSearchError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Semantic retrieval failed due to an internal error.",
        ) from exc

    return _to_search_response(result)


@router.post(
    "/agents/{agent_id}/knowledge/search",
    response_model=SemanticSearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Semantic search across all active Knowledge Bases attached to an Agent",
)
async def search_agent_knowledge_endpoint(
    agent_id: UUID,
    payload: SemanticSearchRequest,
    request: Request,
    principal: Principal = Depends(require_scopes("agents:read", "knowledge:read")),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    model_manager: ModelManager = Depends(get_model_manager),
) -> SemanticSearchResponse:
    """Execute authorized semantic retrieval across an agent's active attached KBs."""
    db_bind = db.get_bind()
    db.rollback()
    db.close()

    cache = getattr(request.app.state, "knowledge_cache", None) or get_shared_knowledge_cache(settings)
    try:
        result = await retrieve_for_agent_async(
            db_bind=db_bind,
            owner_id=principal.user_id,
            agent_id=agent_id,
            query=payload.query,
            model_manager=model_manager,
            settings=settings,
            top_k=payload.top_k,
            min_similarity=payload.min_similarity,
            cache=cache,
        )
    except AgentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found.",
        ) from exc
    except (InactiveAgentError, InvalidRetrievalQueryError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (EmbeddingCompatibilityError, ExactSearchCapacityError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ModelInitializationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except RetrievalTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Semantic retrieval timed out.",
        ) from exc
    except VectorSearchError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Semantic retrieval failed due to an internal error.",
        ) from exc

    return _to_search_response(result)
