"""REST API endpoints for managing knowledge bases and agent associations."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.core.dependencies import Principal, require_scopes
from backend.schemas.knowledge_base import (
    AgentKnowledgeBaseAttachRequest,
    AgentKnowledgeBaseListResponse,
    KnowledgeBaseCreate,
    KnowledgeBaseListResponse,
    KnowledgeBaseResponse,
    KnowledgeBaseUpdate,
)
from backend.services import knowledge_base_service as kb_service
from backend.services.agent_service import AgentNotFoundError, AgentServiceError
from backend.services.knowledge_base_service import (
    KnowledgeBaseConflictError,
    KnowledgeBaseError,
    KnowledgeBaseInactiveError,
    KnowledgeBaseNotFoundError,
)

router = APIRouter(tags=["Knowledge Bases"])


@router.post(
    "/knowledge-bases",
    response_model=KnowledgeBaseResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a Knowledge Base",
    description=(
        "Create an owner-scoped knowledge base container for uploaded documents "
        "and future RAG retrieval."
    ),
)
def create_knowledge_base_endpoint(
    payload: KnowledgeBaseCreate,
    principal: Principal = Depends(require_scopes("knowledge:write")),
    db: Session = Depends(get_db),
) -> KnowledgeBaseResponse:
    """Create a new Knowledge Base owned by the authenticated principal."""
    try:
        kb = kb_service.create_knowledge_base(
            db,
            owner_id=principal.user_id,
            payload=payload,
        )
    except KnowledgeBaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create knowledge base.",
        ) from exc
    return KnowledgeBaseResponse.model_validate(kb)


@router.get(
    "/knowledge-bases",
    response_model=KnowledgeBaseListResponse,
    status_code=status.HTTP_200_OK,
    summary="List owned Knowledge Bases",
)
def list_knowledge_bases_endpoint(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    search: str | None = Query(default=None, min_length=1, max_length=120),
    is_active: bool | None = Query(default=None),
    include_inactive: bool = Query(default=False),
    principal: Principal = Depends(require_scopes("knowledge:read")),
    db: Session = Depends(get_db),
) -> KnowledgeBaseListResponse:
    """List knowledge bases owned by the authenticated user in deterministic order."""
    try:
        items, total = kb_service.list_knowledge_bases(
            db,
            owner_id=principal.user_id,
            limit=limit,
            offset=offset,
            search=search,
            is_active=is_active,
            include_inactive=include_inactive,
        )
    except KnowledgeBaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list knowledge bases.",
        ) from exc

    return KnowledgeBaseListResponse(
        items=[KnowledgeBaseResponse.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/knowledge-bases/{knowledge_base_id}",
    response_model=KnowledgeBaseResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve a Knowledge Base by UUID",
)
def get_knowledge_base_endpoint(
    knowledge_base_id: UUID,
    principal: Principal = Depends(require_scopes("knowledge:read")),
    db: Session = Depends(get_db),
) -> KnowledgeBaseResponse:
    """Retrieve metadata for a single owner-scoped knowledge base."""
    try:
        kb = kb_service.get_knowledge_base(
            db,
            knowledge_base_id,
            owner_id=principal.user_id,
        )
    except KnowledgeBaseNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found.",
        ) from exc
    except KnowledgeBaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve knowledge base.",
        ) from exc
    return KnowledgeBaseResponse.model_validate(kb)


@router.patch(
    "/knowledge-bases/{knowledge_base_id}",
    response_model=KnowledgeBaseResponse,
    status_code=status.HTTP_200_OK,
    summary="Partially update a Knowledge Base",
    description=(
        "Update name, description, or reactivate a deactivated knowledge base "
        "by sending `{\"is_active\": true}`."
    ),
)
def update_knowledge_base_endpoint(
    knowledge_base_id: UUID,
    payload: KnowledgeBaseUpdate,
    principal: Principal = Depends(require_scopes("knowledge:write")),
    db: Session = Depends(get_db),
) -> KnowledgeBaseResponse:
    """Partially update an owned knowledge base."""
    try:
        kb = kb_service.update_knowledge_base(
            db,
            knowledge_base_id,
            payload,
            owner_id=principal.user_id,
        )
    except KnowledgeBaseNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found.",
        ) from exc
    except KnowledgeBaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update knowledge base.",
        ) from exc
    return KnowledgeBaseResponse.model_validate(kb)


@router.delete(
    "/knowledge-bases/{knowledge_base_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Deactivate a Knowledge Base (reversible)",
    description=(
        "Reversibly deactivate a knowledge base by setting `is_active = false` "
        "idempotently. Historical documents remain intact and can be re-enabled via PATCH."
    ),
)
def delete_knowledge_base_endpoint(
    knowledge_base_id: UUID,
    principal: Principal = Depends(require_scopes("knowledge:write")),
    db: Session = Depends(get_db),
) -> Response:
    """Deactivate an owned knowledge base cleanly."""
    try:
        kb_service.deactivate_knowledge_base(
            db,
            knowledge_base_id,
            owner_id=principal.user_id,
        )
    except KnowledgeBaseNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found.",
        ) from exc
    except KnowledgeBaseError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to deactivate knowledge base.",
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/agents/{agent_id}/knowledge-bases",
    response_model=KnowledgeBaseResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Attach a Knowledge Base to an Agent",
)
def attach_agent_knowledge_base_endpoint(
    agent_id: UUID,
    payload: AgentKnowledgeBaseAttachRequest,
    principal: Principal = Depends(require_scopes("agents:write", "knowledge:read")),
    db: Session = Depends(get_db),
) -> KnowledgeBaseResponse:
    """Associate an active same-owner knowledge base with an active agent."""
    try:
        kb_service.attach_knowledge_base_to_agent(
            db,
            agent_id=agent_id,
            kb_id=payload.knowledge_base_id,
            owner_id=principal.user_id,
        )
        kb = kb_service.get_knowledge_base(
            db,
            payload.knowledge_base_id,
            owner_id=principal.user_id,
        )
    except (AgentNotFoundError, KnowledgeBaseNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except KnowledgeBaseInactiveError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except KnowledgeBaseConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (AgentServiceError, KnowledgeBaseError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to attach knowledge base to agent.",
        ) from exc

    return KnowledgeBaseResponse.model_validate(kb)


@router.get(
    "/agents/{agent_id}/knowledge-bases",
    response_model=AgentKnowledgeBaseListResponse,
    status_code=status.HTTP_200_OK,
    summary="List Knowledge Bases attached to an Agent",
)
def list_agent_knowledge_bases_endpoint(
    agent_id: UUID,
    principal: Principal = Depends(require_scopes("agents:read", "knowledge:read")),
    db: Session = Depends(get_db),
) -> AgentKnowledgeBaseListResponse:
    """List knowledge bases linked to an owner's agent."""
    try:
        kbs = kb_service.list_agent_knowledge_bases(
            db,
            agent_id=agent_id,
            owner_id=principal.user_id,
        )
    except AgentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Agent not found.",
        ) from exc
    except (AgentServiceError, KnowledgeBaseError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve agent knowledge bases.",
        ) from exc

    return AgentKnowledgeBaseListResponse(
        agent_id=agent_id,
        items=[KnowledgeBaseResponse.model_validate(item) for item in kbs],
        total=len(kbs),
    )


@router.delete(
    "/agents/{agent_id}/knowledge-bases/{knowledge_base_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Detach a Knowledge Base from an Agent",
)
def detach_agent_knowledge_base_endpoint(
    agent_id: UUID,
    knowledge_base_id: UUID,
    principal: Principal = Depends(require_scopes("agents:write", "knowledge:read")),
    db: Session = Depends(get_db),
) -> Response:
    """Remove an existing association between an agent and a knowledge base."""
    try:
        kb_service.detach_knowledge_base_from_agent(
            db,
            agent_id=agent_id,
            kb_id=knowledge_base_id,
            owner_id=principal.user_id,
        )
    except (AgentNotFoundError, KnowledgeBaseNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (AgentServiceError, KnowledgeBaseError) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to detach knowledge base from agent.",
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
